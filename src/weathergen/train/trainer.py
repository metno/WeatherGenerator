# ruff: noqa: T201

# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.
import contextlib
import copy
import logging
import time
from math import sqrt

import numpy as np
import torch
import tqdm
from omegaconf import OmegaConf, open_dict

# FSDP2
from torch.distributed.tensor import DTensor, distribute_tensor

import weathergen.common.config as config
from weathergen.common.config import Config
from weathergen.datasets.multi_stream_data_sampler import MultiStreamDataSampler
from weathergen.model.ema import EMAModel
from weathergen.model.latent_flow import (
    STATS_FILENAME,
    check_consistency,
    check_loaded,
    check_trainable,
    flow_provenance,
    latent_flow_target,
    stats_candidates,
)
from weathergen.model.model_interface import (
    init_model_and_shard,
    set_frozen_eval,
)
from weathergen.model.param_summary import log_parameter_summary
from weathergen.train.collapse_monitor import CollapseMonitor
from weathergen.train.flow_monitor import FlowMonitor
from weathergen.train.jepa_monitor import JepaMonitor
from weathergen.train.latent_decoder import attach_latent_decoder
from weathergen.train.loss_calculator import LossCalculator
from weathergen.train.lr_scheduler import LearningRateScheduler, optimizer_param_groups
from weathergen.train.target_and_aux_ssl_teacher import EMATeacher
from weathergen.train.target_and_aux_utils import get_target_aux_calculator
from weathergen.train.trainer_base import TrainerBase
from weathergen.train.utils import (
    TRAIN,
    VAL,
    NoOpGradScaler,
    Stage,
    cfg_keys_to_filter,
    extract_batch_metadata,
    filter_config_by_enabled,
    get_active_stage_config,
    get_batch_size_from_config,
    get_target_idxs_from_cfg,
)
from weathergen.utils.distributed import is_root
from weathergen.utils.performance import NullThroughputTracker, ThroughputTracker, nvtx_range
from weathergen.utils.train_logger import TrainLogger, prepare_losses_for_logging
from weathergen.utils.utils import get_dtype
from weathergen.utils.validation_io import write_output

logger = logging.getLogger(__name__)

# cfg_keys_to_filter = ["losses", "model_input", "target_input"]


class Trainer(TrainerBase):
    def __init__(self, train_logging: Config):
        TrainerBase.__init__(self)

        self.train_logging = train_logging

        self.data_loader: torch.utils.data.DataLoader | None = None
        self.data_loader_validation: torch.utils.data.DataLoader | None = None
        self.dataset: MultiStreamDataSampler | None = None
        self.dataset_val: MultiStreamDataSampler | None = None
        self.device: torch.device = None
        self.ema_model = None
        self.grad_scaler: torch.amp.GradScaler | NoOpGradScaler = NoOpGradScaler()
        self.last_grad_norm = None
        self._skipped_steps = 0
        self.loss_calculator: LossCalculator | None = None
        self.loss_calculator_val: LossCalculator | None = None
        self.lr_scheduler: LearningRateScheduler | None = None
        self.model = None
        self.model_params = None
        self.optimizer: torch.optim.Optimizer | None = None
        self.t_start: float = 0
        self.target_and_aux_calculators = None
        self.target_and_aux_calculators_val = None
        self.validate_with_ema_cfg = None
        self.validate_with_ema: bool = False
        self.batch_size_per_gpu = -1
        self.batch_size_validation_per_gpu = -1
        self.batch_size_test_per_gpu = -1
        self.collapse_monitor: CollapseMonitor | None = None
        self.perf_tracker: ThroughputTracker | NullThroughputTracker = NullThroughputTracker()
        self.t_training_start: float = 0
        self.training_loop_annotation_context = contextlib.nullcontext

    def get_batch_size_total(self, batch_size_per_gpu) -> int:
        """
        Get total, effective batch size across all DDP ranks
        """
        return self.world_size_original * batch_size_per_gpu

    def init(self, cf: Config, devices):
        # pylint: disable=attribute-defined-outside-init
        self.cf = OmegaConf.merge(
            OmegaConf.create(
                {
                    "latent_noise_kl_weight": 0.0,
                    "latent_noise_gamma": 2.0,
                    "latent_noise_use_additive_noise": False,
                    "latent_noise_deterministic_latents": True,
                    "latent_noise_saturate_encodings": 5,
                }
            ),
            cf,
        )
        cf = self.cf

        self.freeze_modules = cf.get("freeze_modules", "")

        # get training config and remove disabled options (e.g. because of overrides)
        self.training_cfg = cf.get("training_config")
        self.training_cfg = filter_config_by_enabled(self.training_cfg, cfg_keys_to_filter)
        assert len(self.training_cfg.model_input.keys()) != 0, (
            "You probably have no loss term enabled"
        )

        # validation and test configs are training configs, updated by specified keys
        self.validation_cfg = get_active_stage_config(
            self.training_cfg, cf.get("validation_config", {}), cfg_keys_to_filter
        )
        # test cfg is derived from validation cfg with specified keys overwritten
        self.test_cfg = get_active_stage_config(
            self.validation_cfg, cf.get("test_config", {}), cfg_keys_to_filter
        )

        # batch sizes
        self.batch_size_per_gpu = get_batch_size_from_config(self.training_cfg)
        self.batch_size_validation_per_gpu = get_batch_size_from_config(self.validation_cfg)
        self.batch_size_test_per_gpu = get_batch_size_from_config(self.test_cfg)

        for mode, mode_cfg in zip(
            ["training_config", "validation_config", "test_config"],
            [self.training_cfg, self.validation_cfg, self.test_cfg],
            strict=True,
        ):
            config.validate_forecast_policy_and_steps(mode_cfg.get("forecast", {}), mode)

        self.mixed_precision_dtype = get_dtype(cf.mixed_precision_dtype)

        self.devices = devices

        # Get world_size of previous, to be continued run before
        # world_size gets overwritten by current setting during init_ddp()
        self.world_size_original = cf.get("world_size_original", cf.get("world_size", None))
        cf.world_size_original = self.world_size_original

        self.log_grad_norms = cf.train_logging.get("log_grad_norms", False)

        # create output directory
        if is_root():
            config.get_path_results(cf).mkdir(exist_ok=True, parents=True)
            config.get_path_model(cf).mkdir(exist_ok=True, parents=True)

        self.train_logger = TrainLogger(cf, config.get_path_results(self.cf))

        # Initialize collapse monitor for SSL training
        collapse_config = cf.train_logging.get("collapse_monitoring", {})
        self.collapse_monitor = CollapseMonitor(collapse_config, None)  # device set later in run()
        # [JEPA-MON] lines in the terminal / slurm log (train/jepa_monitor.py)
        self.jepa_monitor = JepaMonitor(cf)
        # [FLOW-MON] lines of the probabilistic latent downscaler (train/flow_monitor.py);
        # inactive without a `latent_flow` block
        self.flow_monitor = FlowMonitor(cf)

        if cf.train_logging.get("track_performance_metrics"):
            self.perf_tracker = ThroughputTracker(
                device=torch.device(self.devices[0]),
                warmup_steps=cf.train_logging.get("performance_tracking_warmup_steps", 2),
                batch_size_per_gpu=self.batch_size_per_gpu,
            )
        if cf.get("profiling", {}).get("nvtx_annotate", False):
            self.training_loop_annotation_context = nvtx_range

    def get_target_aux_calculators(self, mode_cfg):
        """
        Get target_aux_calculators for given mode_cfg
        """

        batch_size = get_batch_size_from_config(mode_cfg)

        # get target_aux calculators for different loss terms
        target_and_aux_calculators = {}
        for loss_name, loss_cfg in mode_cfg.losses.items():
            target_and_aux_calculators[loss_name] = get_target_aux_calculator(
                self.cf, loss_cfg, self.dataset, self.model, self.device, batch_size
            ).to_device(self.device)

        return target_and_aux_calculators

    def inference(self, cf, devices, run_id_contd, mini_epoch_contd):
        # general initalization
        self.init(cf, devices)

        cf = self.cf
        device_type = torch.accelerator.current_accelerator()
        self.device = torch.device(f"{device_type}:{cf.local_rank}")
        self.ema_model = None

        # create data loader
        # only one needed since we only run the validation code path
        self.dataset = MultiStreamDataSampler(
            cf,
            self.test_cfg,
            stage=VAL,
        )
        self.dataset_val = self.dataset

        # make sure number of loaders does not exceed requested samples
        loader_num_workers = min(self.test_cfg.samples_per_mini_epoch, cf.data_loading.num_workers)
        loader_params = {
            "batch_size": None,
            "batch_sampler": None,
            "shuffle": False,
            "num_workers": loader_num_workers,
            "pin_memory": cf.data_loading.get("memory_pinning", False),
            "persistent_workers": cf.data_loading.get("persistent_workers", False),
        }
        self.data_loader_validation = torch.utils.data.DataLoader(
            self.dataset, **loader_params, sampler=None
        )

        self.model, self.model_params = init_model_and_shard(
            cf,
            self.dataset,
            run_id_contd,
            mini_epoch_contd,
            self.test_cfg.training_mode,
            devices[0],
            cf.with_ddp,
            cf.with_fsdp,
        )

        # latent downscaler: decoder of a frozen run for the JEPA prediction (if configured)
        attach_latent_decoder(self.model, cf, self.dataset, self.device)

        # get target_aux calculators for different loss terms
        self.target_and_aux_calculators_val = self.get_target_aux_calculators(self.test_cfg)
        # a trained flow samples with the statistics of its training run (error if missing),
        # in a pipeline consistent with its source runs
        if self.latent_flow_module() is not None:
            for n in check_consistency(
                cf, lambda rid: config.load_run_config(rid, -1, model_path=None)
            ):
                logger.info(f"latent_flow: {n}")
            self.prepare_latent_flow_stats(allow_estimate=False, flow_source=str(run_id_contd))
        if is_root():
            log_parameter_summary(self.model, cf, self.target_and_aux_calculators_val)

        self.loss_calculator_val = LossCalculator(cf, self.test_cfg, VAL, device=self.devices[0])

        if is_root():
            config.save(self.cf, mini_epoch=0)

        logger.info(f"Starting inference with id={self.cf.general.run_id}.")

        # inference validation set
        self.validate(0, self.test_cfg, self.batch_size_test_per_gpu)
        logger.info(f"Finished inference run with id: {cf.general.run_id}")

        # Without this, NCCL's heartbeat monitor keeps polling a TCPStore whose server has
        # already gone away, and the ranks never exit.
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()

    def run(self, cf, devices, run_id_contd=None, mini_epoch_contd=None):
        # general initalization
        self.init(cf, devices)
        cf = self.cf

        device_type = torch.accelerator.current_accelerator()
        self.device = torch.device(f"{device_type}:{cf.local_rank}")

        # Update collapse monitor device
        self.collapse_monitor.device = self.device

        # create data loaders
        self.dataset = MultiStreamDataSampler(cf, self.training_cfg, stage=TRAIN)
        self.dataset_val = MultiStreamDataSampler(cf, self.validation_cfg, stage=VAL)

        loader_params = {
            "batch_size": None,
            "batch_sampler": None,
            "shuffle": False,
            "num_workers": cf.data_loading.num_workers,
        }
        self.data_loader = torch.utils.data.DataLoader(self.dataset, **loader_params, sampler=None)
        self.data_loader_validation = torch.utils.data.DataLoader(
            self.dataset_val, **loader_params, sampler=None
        )

        self.model, self.model_params = init_model_and_shard(
            cf,
            self.dataset,
            run_id_contd,
            mini_epoch_contd,
            self.training_cfg.training_mode,
            devices[0],
            cf.with_ddp,
            cf.with_fsdp,
        )

        validate_with_ema_cfg = self.validation_cfg.get("validate_with_ema")
        if validate_with_ema_cfg is not None:
            # if the config is specified and enabled not specified, then assume it is to be used
            self.validate_with_ema = validate_with_ema_cfg.get("enabled", True)
        else:
            self.validate_with_ema = False
        self.ema_model = None
        if self.validate_with_ema:
            meta_ema_model, _ = init_model_and_shard(
                cf,
                self.dataset,
                run_id_contd,
                mini_epoch_contd,
                cf.training_config.training_mode,
                devices[0],
                cf.with_ddp,
                cf.with_fsdp,
            )
            self.ema_model = EMAModel(
                self.model,
                meta_ema_model,
                halflife_steps=validate_with_ema_cfg.get("ema_halflife_in_thousands", 1e-3),
                rampup_ratio=validate_with_ema_cfg.get("ema_ramp_up_ratio", 0.09),
                is_model_sharded=(cf.with_ddp and cf.with_fsdp),
            )

        # latent downscaler: decoder of a frozen run for the JEPA prediction (if configured)
        attach_latent_decoder(self.model, cf, self.dataset, self.device)
        if self.ema_model is not None:
            attach_latent_decoder(self.ema_model.ema_model, cf, self.dataset, self.device)

        # get target_aux calculators for different loss terms
        self.target_and_aux_calculators = self.get_target_aux_calculators(self.training_cfg)
        self.target_and_aux_calculators_val = self.get_target_aux_calculators(self.validation_cfg)
        # resumed run: SSL EMA teachers continue from their saved state
        if run_id_contd is not None:
            self.restore_ssl_teachers(run_id_contd, mini_epoch_contd)

        # [PARAMS] parameter summary in the log (total / trainable per part; full-model counts
        # also with FSDP, where parameter shapes are the global ones)
        if is_root():
            log_parameter_summary(self.model, cf, self.target_and_aux_calculators)

        # https://www.cs.princeton.edu/~smalladi/blog/2024/01/22/SDEs-ScalingRules/
        # aiming for beta1=0.9 and beta2=0.95 following the MAE paper
        # https://arxiv.org/pdf/2111.06377
        kappa = self.get_batch_size_total(self.batch_size_per_gpu)
        # aiming for beta1 = 0.9 at one node, ie kappa=B=4
        beta1 = max(0.5, 1.0 - kappa * (1.0 - self.training_cfg.optimizer.adamw.beta1))
        # aiming for beta2 = 0.95 at one node, ie B=4
        beta2 = max(0.9, 1.0 - kappa * (1.0 - self.training_cfg.optimizer.adamw.beta2))
        eps = self.training_cfg.optimizer.adamw.get("eps", 2e-08) / np.sqrt(kappa)

        self.optimizer = torch.optim.AdamW(
            optimizer_param_groups(self.model, self.training_cfg.optimizer),
            lr=self.training_cfg.learning_rate_scheduling.lr_start,
            weight_decay=self.training_cfg.optimizer.weight_decay,
            betas=(beta1, beta2),
            eps=eps,
            fused=True,
        )
        if cf.get("training_config").get("optimizer").get("grad_scaling", True):
            self.grad_scaler = torch.amp.GradScaler("cuda")
        assert len(self.dataset) > 0, f"No data found in {self.dataset}"

        # lr is updated after each batch so account for this
        # TODO: conf should be read-only, do not modify the conf in flight
        len_ds = len(self.dataset)
        lr_steps = int((len_ds * self.training_cfg.num_mini_epochs) / self.batch_size_per_gpu)
        self.lr_scheduler = LearningRateScheduler(
            self.optimizer,
            self.batch_size_per_gpu,
            cf.world_size,
            cf.general.istep,
            lr_steps,
            self.training_cfg.learning_rate_scheduling,
        )

        if self.cf.general.istep > 0 and is_root():
            logger.info(f"Continuing run with learning rate: {self.lr_scheduler.get_lr()}")

        # Instantiate loss calculator modules to compute losses
        self.loss_calculator = LossCalculator(cf, self.training_cfg, TRAIN, device=self.device)
        val_cfg = self.validation_cfg
        self.loss_calculator_val = LossCalculator(cf, val_cfg, VAL, device=self.device)

        # recover mini_epoch when continuing run
        if self.world_size_original is None:
            mini_epoch_base = int(self.cf.general.istep / len(self.data_loader))
        else:
            len_per_rank = (
                max(1, len(self.dataset) // (self.world_size_original * self.batch_size_per_gpu))
            ) * self.batch_size_per_gpu
            mini_epoch_base = int(
                self.cf.general.istep
                / (
                    min(len_per_rank, self.training_cfg.samples_per_mini_epoch)
                    * self.world_size_original
                )
            )

        if is_root():
            config.save(self.cf, None)
            logger.info(config.format_cf(self.cf))

        self.jepa_monitor.log_setup(
            self.model, self.optimizer, self.target_and_aux_calculators, self.training_cfg
        )

        # probabilistic latent downscaler: checks, set-up report and statistics
        self.check_latent_flow_run(
            from_checkpoint=run_id_contd is not None
            or bool((cf.get("load_chkpt", None) or {}).get("run_id", None))
        )
        self.flow_monitor.log_setup(self.model, self.training_cfg)
        self.prepare_latent_flow_stats(flow_source=self.latent_flow_source(run_id_contd))

        # run validation before training if requested
        self.validate_before_training()

        # training loop
        self.t_training_start = time.time()

        for mini_epoch in range(mini_epoch_base, self.training_cfg.num_mini_epochs):
            if is_root():
                logger.info(
                    f"Mini_epoch {mini_epoch} of {self.training_cfg.num_mini_epochs}: train."
                )
            self.train(mini_epoch)

            if is_root():
                logger.info(
                    f"Mini_epoch {mini_epoch} of {self.training_cfg.num_mini_epochs}: validate."
                )
            self.validate(mini_epoch, self.validation_cfg, self.batch_size_validation_per_gpu)

            if is_root():
                logger.info(
                    f"Mini_epoch {mini_epoch} of {self.training_cfg.num_mini_epochs}: save_model."
                )
            self.save_model(mini_epoch)

        # log final model
        self.save_model(self.training_cfg.num_mini_epochs)

        # Without this, NCCL's heartbeat monitor keeps polling a TCPStore whose server has
        # already gone away, and the ranks never exit.
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()

    def _has_ema(self) -> bool:
        """Validation EMA or an SSL EMA teacher (updated after optimizer steps)."""
        if self.validate_with_ema:
            return True
        calcs = list((self.target_and_aux_calculators or {}).values())
        calcs += list((self.target_and_aux_calculators_val or {}).values())
        return any(isinstance(c, EMATeacher) for c in calcs)

    def _grad_scale(self) -> float | None:
        """Current loss scale of an enabled GradScaler, None otherwise."""
        gs = self.grad_scaler
        if isinstance(gs, torch.amp.GradScaler) and gs.is_enabled():
            return float(gs.get_scale())
        return None

    def ssl_teacher_files(self, run_id: str, mini_epoch: int | None, name=None) -> dict:
        """{loss name: checkpoint file of its SSL EMA teacher} for a run / mini-epoch."""
        tag = "latest" if mini_epoch is None or mini_epoch == -1 else f"chkpt{mini_epoch:05d}"
        tag += ("_" + name) if name is not None else ""
        base = config.get_path_model(self.cf, run_id=run_id)
        return {
            loss: base / f"{run_id}_{tag}_ssl_teacher_{loss}.chkpt"
            for loss, c in (self.target_and_aux_calculators or {}).items()
            if isinstance(c, EMATeacher)
        }

    @staticmethod
    def _plain_key(key: str) -> str:
        return key.replace("module.", "").replace("_orig_mod.", "")

    def save_ssl_teachers(self, mini_epoch: int, name=None) -> None:
        """
        SSL EMA teacher state next to the student checkpoint. Collective with FSDP (full
        tensors are gathered on all ranks), written by the root rank.
        """
        files = self.ssl_teacher_files(self.cf.general.run_id, mini_epoch, name)
        for loss, path in files.items():
            teacher = self.target_and_aux_calculators[loss]
            full = {}
            for key, val in teacher.ema_model.ema_model.state_dict().items():
                val = val.full_tensor() if isinstance(val, DTensor) else val
                if is_root():
                    full[self._plain_key(key)] = val.detach().cpu()
            if not is_root():
                continue
            state = {
                "state_dict": full,
                "istep": int(self.cf.general.istep),
                "batch_size": int(teacher.batch_size),
            }
            tmp = path.with_name(path.stem + "_tmp.chkpt")
            torch.save(state, tmp)
            tmp.replace(path)
            logger.info(f"Saved SSL EMA teacher {loss} to {path}")

    def restore_ssl_teachers(self, run_id: str, mini_epoch: int | None) -> None:
        """
        Resumed run: the SSL EMA teachers continue from their saved averages (and are not
        re-initialised from the student). Only when continuing a run (run_id_contd), never for
        a new run initialised from pretrained weights. All ranks read the file.
        """
        for loss, path in self.ssl_teacher_files(str(run_id), mini_epoch).items():
            teacher = self.target_and_aux_calculators[loss]
            if not path.exists():
                if is_root():
                    logger.warning(
                        f"SSL EMA teacher {loss}: no teacher state {path.name} (checkpoint of "
                        "an older code version): the teacher restarts from the student weights"
                    )
                continue
            state = torch.load(path, map_location="cpu", weights_only=True)
            saved = state["state_dict"]
            ema = teacher.ema_model.ema_model
            target = {self._plain_key(k): v for k, v in ema.state_dict().items()}
            missing = sorted(set(target) - set(saved))
            unexpected = sorted(set(saved) - set(target))
            if missing or unexpected:
                raise RuntimeError(
                    f"SSL EMA teacher {loss}: {path.name} does not match the teacher "
                    f"(missing {missing[:5]}, unexpected {unexpected[:5]})"
                )
            with torch.no_grad():
                for key, val in target.items():
                    src = saved[key]
                    if tuple(src.shape) != tuple(val.shape):
                        raise RuntimeError(
                            f"SSL EMA teacher {loss}: {key} has shape {tuple(src.shape)} in "
                            f"{path.name}, {tuple(val.shape)} in the teacher"
                        )
                    if isinstance(val, DTensor):
                        src = distribute_tensor(
                            src.to(val.device, val.dtype), val.device_mesh, val.placements
                        )
                        val.copy_(src)
                    else:
                        val.copy_(src.to(val.device, val.dtype))
            for p in ema.parameters():
                p.requires_grad = False
            ema.eval()
            if is_root():
                logger.info(
                    f"SSL EMA teacher {loss}: restored from {path.name} (saved at istep "
                    f"{state.get('istep')}, resuming at istep {self.cf.general.istep})"
                )

    def latent_flow_module(self):
        """The latent flow head (model/latent_flow.py) of the model, or None."""
        base = getattr(self.model, "module", self.model)
        return getattr(base, "latent_flow", None)

    def compute_targets(self, calculators, mode_cfg, batch) -> dict:
        """Targets / aux outputs of every loss term (target-aux calculators)."""
        targets_and_auxs = {}
        for loss_name, target_aux in calculators.items():
            target_idxs = get_target_idxs_from_cfg(mode_cfg, loss_name)
            targets_and_auxs[loss_name] = target_aux.compute(
                self.cf.general.istep,
                batch.get_target_samples(target_idxs),
                self.model_params,
                self.model,
            )
        return targets_and_auxs

    def latent_flow_source(self, run_id_contd=None) -> str | None:
        """
        Run a TRAINED flow comes from (its statistics are required, never re-estimated):
        the continued run, load_chkpt, the inference run (from_run_id) or the init_from
        source that actually provided latent_flow.* weights. None: a new flow.
        """
        cf = self.cf
        if run_id_contd is not None:
            return str(run_id_contd)
        lc = (cf.get("load_chkpt", None) or {}).get("run_id", None)
        if lc:
            return str(lc)
        from weathergen.model import model_interface

        report = model_interface.INIT_FROM_REPORT or {}
        runs = {
            r for k, r in (report.get("loaded", {}) or {}).items() if k.startswith("latent_flow.")
        }
        if runs:
            assert len(runs) == 1, f"latent_flow: flow weights from several runs {sorted(runs)}"
            return runs.pop()
        return None

    def _ckpt_fingerprint(self, run_id, mini_epoch) -> str | None:
        from weathergen.model.model_interface import _checkpoint_file

        try:
            f = _checkpoint_file(self.cf, str(run_id), -1 if mini_epoch is None else mini_epoch)
            st = f.stat()
            return f"{f.name}:{st.st_size}:{int(st.st_mtime)}"
        except Exception:  # noqa: BLE001  (no file: run not available here)
            return None

    def prepare_latent_flow_stats(
        self, allow_estimate: bool = True, flow_source: str | None = None
    ) -> None:
        """
        Statistics of the latent flow (mu, s, conditioning statistics, cell mask):
        loaded from the first statistics file found (latent_flow.stats_file, this run, the
        continued / inference / load_chkpt run, stats_from_run, the init_from source of
        latent_flow.*), checked against this pipeline (geometry, AE / JEPA checkpoints,
        lineage of a trained flow). Estimated (stats.dataset) only for a NEW flow; a trained
        flow (flow_source) without its statistics is an error. Always stored next to this
        run's checkpoints.
        """
        flow = self.latent_flow_module()
        if flow is None:
            return
        cf = self.cf
        scfg = flow.cfg["stats"]
        prov = flow_provenance(cf, self._ckpt_fingerprint)
        expect = dict(prov)
        if flow_source:
            expect["flow_source"] = flow_source
        candidates = stats_candidates(cf, lambda rid: config.get_path_model(cf, run_id=rid))
        found = next(((p, why) for p, why in candidates if p.exists()), None)
        if found is not None:
            flow.load_stats(found[0], expect=expect)
            if is_root():
                logger.info(f"latent_flow: statistics from {found[1]}: {found[0]}")
            num_samples = None
        else:
            searched = ", ".join(str(p) for p, _ in candidates) or "-"
            if flow_source is not None:
                raise RuntimeError(
                    f"latent_flow: the flow of run {flow_source} needs the statistics it was "
                    f"trained with; none found (searched: {searched}). Re-estimating would "
                    "change its coordinate system."
                )
            if not (allow_estimate and scfg.get("estimate", True)):
                raise RuntimeError(
                    f"latent_flow: no statistics found (searched: {searched}) and no estimate "
                    "allowed here (inference / stats.estimate: false)"
                )
            num_samples = self.estimate_latent_flow_stats(flow, scfg, prov)
        # the run is self-contained: its statistics next to its checkpoints
        run_id = cf.general.run_id
        flow.save_stats(config.get_path_model(cf) / STATS_FILENAME, run_id=run_id)
        explicit = flow.cfg.get("stats_file", None)
        if explicit and found is None:
            flow.save_stats(explicit, run_id=run_id)
        if getattr(self, "ema_model", None) is not None:
            ema = self.ema_model.ema_model
            ema_flow = getattr(getattr(ema, "module", ema), "latent_flow", None)
            if ema_flow is not None:
                ema_flow.copy_stats_from(flow)
        self.flow_monitor.log_stats(flow, num_samples)

    def estimate_latent_flow_stats(self, flow, scfg, prov) -> int:
        """Statistics pass over `stats.dataset`; returns the number of samples (all ranks)."""
        cf = self.cf
        if scfg["dataset"] == "training":
            loader, calcs, mode_cfg = (
                self.data_loader,
                self.target_and_aux_calculators,
                self.training_cfg,
            )
            batch_size = self.batch_size_per_gpu
        else:
            loader, mode_cfg = self.calibration_loader(scfg)
            calcs = self.target_and_aux_calculators_val
            batch_size = self.batch_size_validation_per_gpu
        if calcs is None or not any("Teacher" in type(c).__name__ for c in calcs.values()):
            raise RuntimeError(
                f"latent_flow: no frozen teacher in the {scfg['dataset']} config: the "
                "statistics cannot be estimated"
            )
        if is_root():
            logger.info(f"latent_flow: estimating the statistics on the {scfg['dataset']} set")
        self.model.eval()
        flow.collecting_stats = True
        seen = 0
        try:
            with torch.no_grad():
                for batch in iter(loader):
                    batch.to_device(self.device)
                    with torch.autocast(
                        device_type=f"cuda:{cf.local_rank}",
                        dtype=self.mixed_precision_dtype,
                        enabled=cf.with_mixed_precision,
                    ):
                        targets_and_auxs = self.compute_targets(calcs, mode_cfg, batch)
                        ft = latent_flow_target(
                            targets_and_auxs, extract_batch_metadata(batch), flow.level
                        )
                        if ft is None:
                            raise RuntimeError("latent_flow: no teacher latent for statistics")
                        self.model(self.model_params, batch.get_source_samples(), flow_target=ft)
                    seen += batch_size
                    if seen >= scfg["num_samples"]:
                        break
        finally:
            flow.collecting_stats = False
        total = seen * int(cf.world_size or 1)
        info = {k: v for k, v in prov.items() if v is not None}
        info.update({"dataset": scfg["dataset"], "flow_run": cf.general.run_id})
        summary = flow.finalize_stats(info)
        if is_root():
            logger.info(
                f"latent_flow: statistics from {seen} {scfg['dataset']} samples per rank x "
                f"{cf.world_size} ranks: {summary}"
            )
        self.model.train()
        return total

    def calibration_loader(self, scfg):
        """
        Data loader over the independent calibration period of the statistics
        (latent_flow.stats.calibration): the validation set-up (masking, teacher) on other
        dates. Overlap with the validation / test periods is an error, overlap with the
        training period a warning (smaller residuals).
        """
        from weathergen.common.config import _sanitize_start_end_time_keys, str_to_datetime64

        cal = scfg.get("calibration", None) or {}
        if not cal.get("start_date") or not cal.get("end_date"):
            raise ValueError(
                "latent_flow.stats.dataset calibration needs stats.calibration.start_date / "
                "end_date (a period outside training, validation and test)"
            )
        t0, t1 = str_to_datetime64(cal["start_date"]), str_to_datetime64(cal["end_date"])
        assert t0 < t1, "latent_flow: calibration start_date must be before end_date"

        def overlaps(mode_cfg):
            if mode_cfg is None or mode_cfg.get("start_date", None) is None:
                return False
            a = str_to_datetime64(mode_cfg.start_date)
            b = str_to_datetime64(mode_cfg.end_date)
            return a <= t1 and t0 <= b

        for name, mcfg in (
            ("validation", self.validation_cfg),
            ("test", getattr(self, "test_cfg", None)),
        ):
            if overlaps(mcfg):
                raise ValueError(
                    f"latent_flow: the calibration period {t0} - {t1} overlaps the {name} "
                    "period: CARRA2 targets of evaluation dates would enter the statistics"
                )
        if overlaps(self.training_cfg):
            logger.warning(
                "latent_flow: the calibration period overlaps the training period (smaller "
                "residuals of the fitted predictor there)"
            )
        mode_cfg = copy.deepcopy(self.validation_cfg)
        with open_dict(mode_cfg):
            mode_cfg.start_date = cal["start_date"]
            mode_cfg.end_date = cal["end_date"]
            mode_cfg.samples_per_mini_epoch = int(cal.get("samples_per_mini_epoch", 2000))
            mode_cfg.shuffle = True
            _sanitize_start_end_time_keys(mode_cfg)
        dataset = MultiStreamDataSampler(self.cf, mode_cfg, stage=VAL)
        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=None,
            batch_sampler=None,
            shuffle=False,
            num_workers=self.cf.data_loading.num_workers,
            sampler=None,
        )
        return loader, mode_cfg

    def check_latent_flow_run(self, from_checkpoint: bool) -> None:
        """Trainable / loaded parameters and consistency with the source runs."""
        if self.latent_flow_module() is None:
            return
        cf = self.cf
        check_trainable(self.model, cf)
        if not from_checkpoint:
            from weathergen.model import model_interface

            check_loaded(self.model, cf, model_interface.INIT_FROM_REPORT)
        notes = check_consistency(cf, lambda rid: config.load_run_config(rid, -1, model_path=None))
        if is_root():
            for n in notes:
                logger.info(f"latent_flow: {n}")

    def validate_before_training(self):
        """
        Perform validation before training (eg. to check validation pipeline or data normalization)
        if config parameters are set accordingly
        """

        # validate once at the beginning as reference
        if self.validation_cfg.get("validate_before_training", None) is not None:
            validate_before_training = self.validation_cfg.get("validate_before_training")
            batch_size = self.batch_size_validation_per_gpu
            if type(validate_before_training) is bool:
                if validate_before_training:
                    self.validate(-1, self.validation_cfg, batch_size)
            elif type(validate_before_training) is int:
                if validate_before_training > 0:
                    cfg = copy.deepcopy(self.validation_cfg)
                    cfg.samples_per_mini_epoch = validate_before_training
                    self.validate(-1, cfg, batch_size)
            else:
                assert False, "validate_before_training must be integer or boolean."

    def train(self, mini_epoch):
        """
        Perform training for one epoch
        """

        cf = self.cf
        self.model.train()

        # frozen modules in eval mode (dropout off), see model_interface.set_frozen_eval
        set_frozen_eval(self.model, cf)

        dataset_iter = iter(self.data_loader)

        self.optimizer.zero_grad()

        # training loop
        self.t_start = time.time()
        for bidx, batch in enumerate(dataset_iter):
            with self.training_loop_annotation_context(f"batch_{bidx}"):
                if cf.data_loading.get("memory_pinning", False):
                    # pin memory for faster CPU-GPU transfer
                    batch = batch.pin_memory()

                batch.to_device(self.device)

                with torch.autocast(
                    device_type=f"cuda:{cf.local_rank}",
                    dtype=self.mixed_precision_dtype,
                    enabled=cf.with_mixed_precision,
                ):
                    flow = self.latent_flow_module()
                    if flow is None:
                        preds = self.model(
                            model_params=self.model_params,
                            batch=batch.get_source_samples(),
                        )

                        targets_and_auxs = {}
                        for loss_name, target_aux in self.target_and_aux_calculators.items():
                            # find targets for this target-aux calculator
                            target_idxs = get_target_idxs_from_cfg(self.training_cfg, loss_name)
                            # apply target-aux calculator
                            targets_and_auxs[loss_name] = target_aux.compute(
                                self.cf.general.istep,
                                batch.get_target_samples(target_idxs),
                                self.model_params,
                                self.model,
                            )
                    else:
                        # latent flow: the frozen teacher's latent Z is an input of the
                        # forward pass (residual Z - Z_hat), so the targets come first
                        targets_and_auxs = self.compute_targets(
                            self.target_and_aux_calculators, self.training_cfg, batch
                        )
                        preds = self.model(
                            model_params=self.model_params,
                            batch=batch.get_source_samples(),
                            flow_target=latent_flow_target(
                                targets_and_auxs, extract_batch_metadata(batch), flow.level
                            ),
                        )

                metadata = extract_batch_metadata(batch)
                loss = self.loss_calculator.compute_loss(
                    preds=preds,
                    targets_and_aux=targets_and_auxs,
                    metadata=metadata,
                    istep=self.cf.general.istep,
                )

                # TODO re-enable this, need to think on how to make it compatible with
                # student-teacher training
                # if cf.latent_noise_kl_weight > 0.0:
                #     kl = torch.cat([posterior.kl() for posterior in output.latent["posteriors"]])
                #     loss_values.loss += cf.latent_noise_kl_weight * kl.mean()

                [
                    target_aux.update_state_pre_backward(self.cf.general.istep, batch, self.model)
                    for _, target_aux in self.target_and_aux_calculators.items()
                ]
                [
                    target_aux.update_state_pre_backward(self.cf.general.istep, batch, self.model)
                    for _, target_aux in self.target_and_aux_calculators_val.items()
                ]

                # backward pass
                self.optimizer.zero_grad()
                self.grad_scaler.scale(loss).backward()

                # gradient clipping
                self.grad_scaler.unscale_(self.optimizer)
                total_norm = torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), max_norm=self.training_cfg.optimizer.grad_clip
                )

                # [JEPA-MON]: latent statistics, teacher, gradients per block, frozen weights
                self.jepa_monitor.on_train_step(
                    self.cf.general.istep,
                    preds,
                    targets_and_auxs,
                    metadata,
                    loss,
                    self.model,
                    self.optimizer,
                    self.target_and_aux_calculators,
                    ema_step=self.get_batch_size_total(self.batch_size_per_gpu)
                    * self.cf.general.istep,
                )
                # [FLOW-MON]: Flow Matching skill, residuals, flow weights / gradients
                self.flow_monitor.on_train_step(self.cf.general.istep, preds, self.model, loss)

                # log gradient norms
                if self.log_grad_norms:
                    if bidx % self.train_logging.terminal == 0:
                        self.last_grad_norm = self._get_tensor_item(total_norm)
                    if bidx % self.train_logging.metrics == 0:
                        self._log_instant_grad_norms(TRAIN)

                # optimizer step. With EMA models (SSL EMA teacher, validation EMA), the
                # scale of the GradScaler shows whether the step was taken (it skips the
                # step and lowers the scale on non-finite gradients): EMAs follow taken
                # steps only
                scale_before = self._grad_scale() if self._has_ema() else None
                self.grad_scaler.step(self.optimizer)
                self.grad_scaler.update()
                step_taken = scale_before is None or self._grad_scale() >= scale_before
                if not step_taken:
                    self._skipped_steps += 1
                    logger.warning(
                        f"istep={self.cf.general.istep}: optimizer step skipped (non-finite "
                        f"gradients, {self._skipped_steps} so far): EMA models not updated"
                    )

                # update learning rate
                self.lr_scheduler.step()

                batch_size_total = self.get_batch_size_total(self.batch_size_per_gpu)
                step = batch_size_total * self.cf.general.istep

                if step_taken:
                    [
                        target_aux.update_state_post_opt_step(step, batch, self.model)
                        for _, target_aux in self.target_and_aux_calculators.items()
                    ]
                    [
                        target_aux.update_state_post_opt_step(step, batch, self.model)
                        for _, target_aux in self.target_and_aux_calculators_val.items()
                    ]

            # EMA update
            if self.validate_with_ema and step_taken:
                self.ema_model.update(self.cf.general.istep * batch_size_total, batch_size_total)

            self.perf_tracker.step(
                batch,
                self.cf.general.istep,
                log_fn=lambda m: self.train_logger.log_metrics(
                    TRAIN, m, step=self.cf.general.istep
                ),
            )
            # Compute collapse monitoring metrics
            if self.collapse_monitor.should_compute(self.cf.general.istep):
                self.collapse_monitor._compute_collapse_metrics(
                    self.cf,
                    batch_size_total,
                    self.target_and_aux_calculators,
                    preds,
                    targets_and_auxs,
                )

            self._log_terminal(bidx, mini_epoch, TRAIN)
            if bidx % self.train_logging.metrics == 0:
                self._log(TRAIN)
                # Log collapse metrics
                if self.collapse_monitor.should_log(self.cf.general.istep):
                    self._log_collapse_metrics(TRAIN)

            # save model checkpoint (with designation _latest)
            if bidx % self.train_logging.checkpoint == 0 and bidx > 0:
                self.save_model(-1)

            self.cf.general.istep += 1

        self.dataset.advance()

    def validate(self, mini_epoch, mode_cfg, batch_size):
        """
        Perform validation / test computation as specified by mode_cfg
        """

        cf = self.cf
        self.model.eval()

        dataset_val_iter = iter(self.data_loader_validation)

        num_samples_write = mode_cfg.get("output", {}).get("num_samples", 0) * batch_size

        with torch.no_grad():
            # print progress bar but only in interactive mode, i.e. when without ddp
            with tqdm.tqdm(
                total=len(self.data_loader_validation), disable=self.cf.with_ddp
            ) as pbar:
                for bidx, batch in enumerate(dataset_val_iter):
                    batch.to_device(self.device)

                    # evaluate model
                    with torch.autocast(
                        device_type=f"cuda:{cf.local_rank}",
                        dtype=self.mixed_precision_dtype,
                        enabled=cf.with_mixed_precision,
                    ):
                        flow = self.latent_flow_module()
                        if flow is not None:
                            # latent flow: teacher latent first (input of the forward pass)
                            targets_and_auxs = self.compute_targets(
                                self.target_and_aux_calculators_val, mode_cfg, batch
                            )
                            flow_target = latent_flow_target(
                                targets_and_auxs, extract_batch_metadata(batch), flow.level
                            )
                            fwd = (
                                self.model
                                if self.ema_model is None
                                else self.ema_model.forward_eval
                            )
                            preds = fwd(
                                self.model_params,
                                batch.get_source_samples(),
                                flow_target=flow_target,
                            )
                        elif self.ema_model is None:
                            preds = self.model(
                                self.model_params,
                                batch.get_source_samples(),
                            )
                        else:
                            preds = self.ema_model.forward_eval(
                                self.model_params,
                                batch.get_source_samples(),
                            )

                        if flow is None:
                            targets_and_auxs = {}
                            for (
                                loss_name,
                                target_aux,
                            ) in self.target_and_aux_calculators_val.items():
                                target_idxs = get_target_idxs_from_cfg(mode_cfg, loss_name)
                                targets_and_auxs[loss_name] = target_aux.compute(
                                    self.cf.general.istep,
                                    batch.get_target_samples(target_idxs),
                                    self.model_params,
                                    self.model,
                                )

                    self.flow_monitor.on_val_batch(bidx, preds)

                    _ = self.loss_calculator_val.compute_loss(
                        preds=preds,
                        targets_and_aux=targets_and_auxs,
                        metadata=extract_batch_metadata(batch),
                        istep=self.cf.general.istep,
                    )

                    # log output
                    if bidx < num_samples_write:
                        # denormalization function for data
                        denormalize_data_fct = (
                            (lambda x0, x1: x1)
                            if mode_cfg.get("output", {}).get("normalized_samples", False)
                            else self.dataset_val.denormalize_target_channels
                        )
                        # write output
                        write_output(
                            self.cf,
                            mode_cfg,
                            batch_size,
                            mini_epoch,
                            bidx,
                            denormalize_data_fct,
                            batch,
                            preds,
                            targets_and_auxs,
                        )

                    pbar.update(batch_size)

                    if (bidx * batch_size) > mode_cfg.samples_per_mini_epoch:
                        break

                self._log_terminal(0, mini_epoch, VAL)
                self._log(VAL)

        # avoid that there is a systematic bias in the validation subset
        self.dataset_val.advance()

    def _get_full_model_state_dict(self):
        maybe_sharded_sd = (
            self.model.state_dict() if self.ema_model is None else self.ema_model.state_dict()
        )
        if self.cf.with_ddp and self.cf.with_fsdp:
            cpu_state_dict = {}
            for param_name, sharded_param in maybe_sharded_sd.items():
                full_param = sharded_param.full_tensor()
                if is_root():
                    cpu_state_dict[param_name] = full_param.cpu()
                else:
                    del full_param
            return cpu_state_dict
        else:
            return maybe_sharded_sd

    def _get_full_optimizer_state_dict(self):
        is_rank_zero = is_root()
        sharded_sd = self.optimizer.state_dict()
        sharded_state = sharded_sd["state"]
        full_state = {}
        for group_id, sharded_group in sharded_state.items():
            group_state = {}
            for attr, sharded_tensor in sharded_group.items():
                if isinstance(sharded_tensor, DTensor):
                    # "exp_avg" in AdamW is `DTensor`
                    full_tensor = sharded_tensor.full_tensor()
                else:
                    # "step" in AdamW is plain tensor
                    full_tensor = sharded_tensor
                if is_rank_zero:
                    group_state[attr] = full_tensor.cpu()
                else:
                    del full_tensor
            if is_rank_zero:
                full_state[group_id] = group_state
            else:
                del group_state
        if is_rank_zero:
            return {
                "param_groups": sharded_sd["param_groups"],
                "state": full_state,
            }
        else:
            return {}

    def save_model(self, mini_epoch: int, name=None):
        # Saving at mini_epoch == max_mini_epoch means that we are saving the latest checkpoint.
        max_mini_epoch = self.training_cfg.num_mini_epochs
        assert mini_epoch <= max_mini_epoch, (mini_epoch, max_mini_epoch)
        model_state_dict = self._get_full_model_state_dict()

        if is_root():
            filename = "".join(
                [
                    self.cf.general.run_id,
                    "_",
                    "latest" if mini_epoch == -1 else f"chkpt{mini_epoch:05d}",
                    ("_" + name) if name is not None else "",
                ]
            )
            base_path = config.get_path_model(self.cf)
            file_out = base_path / (filename + ".chkpt")
            file_tmp = base_path / (filename + "_tmp.chkpt")
            # save temp file (slow)
            torch.save(model_state_dict, file_tmp)
            # move file (which is changing the link in the file system and very fast)
            file_tmp.replace(file_out)
            if is_root():
                logger.info(f"Saved model to {file_out}")

            # save config
            config.save(self.cf, mini_epoch)
        self.save_ssl_teachers(mini_epoch, name)

    def _log(self, stage: Stage):
        """
        Logs training or validation metrics.

        Args:
            stage: Stage Is it's VAL, logs are treated as validation logs.
                        If TRAIN, logs are treated as training logs

        Notes:
            - This method only executes logging on the main process (rank 0).
            - After logging, historical loss and standard deviation records are cleared.
        """
        loss_calculator = self.loss_calculator_val if stage == VAL else self.loss_calculator
        avg_loss, losses_all, stddev_all = prepare_losses_for_logging(
            loss_calculator.loss_hist,
            loss_calculator.losses_unweighted_hist,
            loss_calculator.stddev_unweighted_hist,
        )

        samples = self.cf.general.istep * self.get_batch_size_total(self.batch_size_per_gpu)

        if is_root():
            # plain logger
            if stage == VAL:
                self.train_logger.add_logs(stage, samples, losses_all, stddev_all)

            elif self.cf.general.istep >= 0:
                elapsed_time = time.time() - self.t_training_start
                self.train_logger.add_logs(
                    stage,
                    samples,
                    losses_all,
                    stddev_all,
                    avg_loss=avg_loss,
                    lr=self.lr_scheduler.get_lr(),
                    elapsed_training_time_seconds=elapsed_time,
                )

        loss_calculator.loss_hist = []
        loss_calculator.losses_unweighted_hist = []
        loss_calculator.stddev_unweighted_hist = []

    def _get_tensor_item(self, tensor):
        """
        When using FSDP2, tensor is a DTensor and we need full_tensor().item() instead of .item(),
        see here: https://gist.github.com/Kai-46/a9835ef3f36e76d06afee6c11f388144
        """
        return tensor.full_tensor().item() if isinstance(tensor, DTensor) else tensor.item()

    def _log_instant_grad_norms(self, stage: Stage):
        """
        Log instantaneous grad norms, we do not average because of the cost and because we want to
        measure the actual values.
        """
        grad_norms = {"grad_norm.total": self.last_grad_norm}
        for name, param in self.model.named_parameters():
            if param.grad is not None:
                grad_norms["grad_norm." + name] = self._get_tensor_item(
                    param.grad.norm() / sqrt(param.numel())
                )

        if is_root():
            self.train_logger.log_metrics(stage, grad_norms)

    def _log_terminal(self, bidx: int, mini_epoch: int, stage: Stage):
        print_freq = self.train_logging.terminal
        if bidx % print_freq == 0 and bidx > 0 or stage == VAL:
            # compute from last iteration
            loss_calculator = self.loss_calculator_val if stage == VAL else self.loss_calculator
            avg_loss, losses_all, _ = prepare_losses_for_logging(
                loss_calculator.loss_hist,
                loss_calculator.losses_unweighted_hist,
                loss_calculator.stddev_unweighted_hist,
            )

            self.jepa_monitor.log_loss_breakdown(
                "val" if stage == VAL else "train", self.cf.general.istep, losses_all
            )
            self.flow_monitor.log_losses(
                "val" if stage == VAL else "train", self.cf.general.istep, losses_all
            )

            if is_root():
                if stage == VAL:
                    logger.info(
                        f"""validation ({self.cf.general.run_id}) : {mini_epoch:03d} : 
                        {np.nanmean(avg_loss)}"""
                    )

                elif stage == TRAIN:
                    # samples per sec
                    dt = time.time() - self.t_start
                    len_dataset = len(self.data_loader) // self.batch_size_per_gpu
                    pstr = (
                        f"{mini_epoch:03d} : {bidx:05d}/{len_dataset:05d} : "
                        + f"{self.cf.general.istep:06d} : loss = {np.nanmean(avg_loss):.4E} "
                        + f"(lr={self.lr_scheduler.get_lr():.2E}, "
                    )
                    if self.log_grad_norms:
                        pstr += f"gradient norm={self.last_grad_norm:.3f}, "
                    pstr += f"s/sec={(print_freq * self.batch_size_per_gpu) / dt:.3f})"
                    logger.info(pstr)
                    logger.info("\t")

                for key, value in losses_all.items():
                    if key.endswith("avg"):
                        val = np.nan if np.isnan(value).all() else f"{np.nanmean(value):0.4E}"
                        logger.info(
                            f"{key} : {val} \t",
                        )
                logger.info("\n")

            self.t_start = time.time()

    def _log_collapse_metrics(self, stage: Stage) -> None:
        """
        Log cached collapse monitoring metrics.
        """
        metrics = self.collapse_monitor.get_cached_metrics()
        if metrics and is_root():
            metrics["num_samples"] = self.cf.general.istep
            self.train_logger.log_metrics(stage, metrics)
