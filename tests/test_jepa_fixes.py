"""
Regression tests of the JEPA fixes: validated student -> teacher correspondence, strict
teacher loading, no-supervision detection, EMA teacher checkpointing, EMA updates only after
taken optimizer steps, and the independent calibration period of the flow statistics.
"""

import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from torch import nn

try:  # pragma: no cover
    import flash_attn  # noqa: F401
except ImportError:  # pragma: no cover  (GPU-only; stub for the CPU tests)
    _fa = types.ModuleType("flash_attn")

    def _flash_attn_func(q, k, v, softcap=0.0, dropout_p=0.0, **kwargs):
        o = torch.nn.functional.scaled_dot_product_attention(
            q.transpose(1, 2).float(), k.transpose(1, 2).float(), v.transpose(1, 2).float()
        )
        return o.transpose(1, 2).to(q.dtype)

    _fa.flash_attn_func = _flash_attn_func
    _fa.flash_attn_varlen_func = None
    sys.modules["flash_attn"] = _fa

import weathergen.train.trainer as trainer_mod  # noqa: E402
from weathergen.model.latent_flow import latent_flow_cfg  # noqa: E402
from weathergen.train.loss_modules.loss_module_ssl import LossLatentSSLStudentTeacher  # noqa: E402
from weathergen.train.target_and_aux_ssl_teacher import EMATeacher  # noqa: E402
from weathergen.train.teacher_utils import load_encoder_from_checkpoint  # noqa: E402
from weathergen.train.trainer import Trainer  # noqa: E402
from weathergen.train.utils import student_teacher_indices  # noqa: E402

# ---------------------------------------------------------------- correspondence


def test_student_teacher_indices_valid():
    s2t = np.array([0, 0, 1], dtype=np.int32)
    t2s = [[0, 1], [2]]
    assert student_teacher_indices(s2t, [0, 1, 2], 2, t2s) == [0, 0, 1]
    assert student_teacher_indices(s2t, [2], 2) == [1]


@pytest.mark.parametrize(
    "s2t, t2s, match",
    [
        (np.array([-1, 0]), None, "outside"),  # default "no teacher" (was: last sample)
        (np.array([0, 2]), None, "outside"),  # out of range
        ([[0, 1], [0]], None, "correspondences"),  # several teachers
        ([[], [0]], None, "correspondences"),  # none
        (np.array([1, 0]), [[0], [1]], "belongs"),  # inconsistent back-reference
    ],
)
def test_student_teacher_indices_invalid(s2t, t2s, match):
    with pytest.raises(ValueError, match=match):
        student_teacher_indices(s2t, [0, 1], 2, t2s)


# ---------------------------------------------------------------- strict teacher loading


class _Enc(nn.Module):
    def __init__(self, streams=("era5",), extra=False):
        super().__init__()
        self.encoder = nn.Module()
        self.encoder.embed_engine = nn.Module()
        self.encoder.embed_engine.embeds = nn.ModuleDict({s: nn.Linear(2, 2) for s in streams})
        self.encoder.blocks = nn.Linear(2, 2)
        if extra:
            self.encoder.extra = nn.Linear(2, 2)
        self.latent_pre_norm = nn.LayerNorm(2)
        self.head = nn.Linear(2, 2)  # not part of the encoder: never required


@pytest.fixture(autouse=True)
def _no_private_paths(monkeypatch, tmp_path):
    import weathergen.train.teacher_utils as tu

    monkeypatch.setattr(tu, "get_path_model", lambda *a, **k: tmp_path)


def _save_ckpt(tmp_path, model, run="RUN", ddp=False):
    (tmp_path / run).mkdir(exist_ok=True)
    sd = {("module." if ddp else "") + k: v for k, v in model.state_dict().items()}
    torch.save(sd, tmp_path / run / f"{run}_latest.chkpt")
    return OmegaConf.create({"model_path": str(tmp_path)})


def test_teacher_loading_exact_and_ddp_prefix(tmp_path):
    src = _Enc()
    cf = _save_ckpt(tmp_path, src, ddp=True)
    dst = _Enc()
    load_encoder_from_checkpoint(dst, cf, "RUN", -1, "cpu")
    assert torch.equal(dst.encoder.blocks.weight, src.encoder.blocks.weight)


def test_teacher_loading_missing_key_is_error(tmp_path):
    cf = _save_ckpt(tmp_path, _Enc())
    with pytest.raises(RuntimeError, match="missing"):
        load_encoder_from_checkpoint(_Enc(extra=True), cf, "RUN", -1, "cpu")
    # intentionally excluded component
    load_encoder_from_checkpoint(
        _Enc(extra=True), cf, "RUN", -1, "cpu", allow_missing=[r"encoder\.extra\."]
    )


def test_teacher_loading_unexpected_key(tmp_path):
    cf = _save_ckpt(tmp_path, _Enc(extra=True))
    with pytest.raises(RuntimeError, match="unexpected"):
        load_encoder_from_checkpoint(_Enc(), cf, "RUN", -1, "cpu")
    # embedders of streams the teacher does not encode are fine
    cf = _save_ckpt(tmp_path, _Enc(streams=("era5", "seviri")))
    load_encoder_from_checkpoint(_Enc(streams=("era5",)), cf, "RUN", -1, "cpu")


# ---------------------------------------------------------------- no supervision


def _ssl_tracker(max_batches):
    loss = LossLatentSSLStudentTeacher.__new__(LossLatentSSLStudentTeacher)
    loss.max_unsupervised_batches = max_batches
    loss._unsupervised_run = 0
    loss._warned_unsupervised = False
    return loss


def test_no_supervision_detection():
    loss = _ssl_tracker(3)
    loss._track_supervision(False, True, 0)
    loss._track_supervision(False, True, 1)
    loss._track_supervision(True, True, 2)  # resets the run
    loss._track_supervision(False, True, 3)
    loss._track_supervision(False, True, 4)
    for i in range(10):  # frozen student: never an error
        loss._track_supervision(False, False, 5 + i)
    loss._track_supervision(False, True, 20)
    loss._track_supervision(False, True, 21)
    with pytest.raises(RuntimeError, match="without supervision"):
        loss._track_supervision(False, True, 22)


# ---------------------------------------------------------------- EMA after taken steps


def test_grad_scale_detects_skipped_step():
    fake = SimpleNamespace(grad_scaler=torch.amp.GradScaler("cpu", init_scale=2.0**10))
    if not fake.grad_scaler.is_enabled():
        pytest.skip("GradScaler disabled on this device")
    w = nn.Parameter(torch.ones(2))
    opt = torch.optim.SGD([w], lr=0.1)
    for finite in (False, True):
        before = Trainer._grad_scale(fake)
        opt.zero_grad()
        fake.grad_scaler.scale(w.sum()).backward()
        if not finite:
            w.grad[0] = float("inf")
        w_before = w.detach().clone()
        fake.grad_scaler.step(opt)
        fake.grad_scaler.update()
        assert (Trainer._grad_scale(fake) >= before) == finite
        assert torch.equal(w.detach(), w_before) != finite
    # no scaler: every step counts
    fake = SimpleNamespace(grad_scaler=trainer_mod.NoOpGradScaler())
    assert Trainer._grad_scale(fake) is None


def test_has_ema():
    teacher = EMATeacher.__new__(EMATeacher)
    fake = SimpleNamespace(
        validate_with_ema=False,
        target_and_aux_calculators={"jepa": object()},
        target_and_aux_calculators_val={},
    )
    assert not Trainer._has_ema(fake)
    fake.target_and_aux_calculators["jepa"] = teacher
    assert Trainer._has_ema(fake)


# ---------------------------------------------------------------- EMA teacher checkpoint


class _Ema(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(3, 3)
        self.register_buffer("count", torch.zeros(1))


def _fake_trainer(tmp_path, monkeypatch, run="RUN", istep=7):
    monkeypatch.setattr(trainer_mod.config, "get_path_model", lambda cf, run_id=None: tmp_path)
    teacher = EMATeacher.__new__(EMATeacher)
    teacher.ema_model = SimpleNamespace(ema_model=_Ema())
    teacher.batch_size = 4
    fake = SimpleNamespace(
        cf=SimpleNamespace(general=SimpleNamespace(run_id=run, istep=istep)),
        target_and_aux_calculators={"jepa": teacher},
    )
    for name in ("ssl_teacher_files", "save_ssl_teachers", "restore_ssl_teachers"):
        setattr(fake, name, getattr(Trainer, name).__get__(fake))
    fake._plain_key = Trainer._plain_key
    return fake, teacher


def test_ema_teacher_save_restore(tmp_path, monkeypatch):
    fake, teacher = _fake_trainer(tmp_path, monkeypatch)
    with torch.no_grad():
        teacher.ema_model.ema_model.count.fill_(5.0)
    saved = {k: v.clone() for k, v in teacher.ema_model.ema_model.state_dict().items()}
    fake.save_ssl_teachers(-1)
    fake.save_ssl_teachers(3)
    assert (tmp_path / "RUN_latest_ssl_teacher_jepa.chkpt").exists()
    assert (tmp_path / "RUN_chkpt00003_ssl_teacher_jepa.chkpt").exists()

    # resumed run: fresh teacher (re-initialised from the student) gets the saved average
    fake2, teacher2 = _fake_trainer(tmp_path, monkeypatch)
    fake2.restore_ssl_teachers("RUN", -1)
    for k, v in teacher2.ema_model.ema_model.state_dict().items():
        assert torch.equal(v, saved[k]), k
    assert not any(p.requires_grad for p in teacher2.ema_model.ema_model.parameters())
    assert not teacher2.ema_model.ema_model.training


def test_ema_teacher_restore_missing_file_and_mismatch(tmp_path, monkeypatch):
    fake, teacher = _fake_trainer(tmp_path, monkeypatch)
    before = teacher.ema_model.ema_model.lin.weight.clone()
    fake.restore_ssl_teachers("RUN", -1)  # older checkpoint without teacher: warning only
    assert torch.equal(teacher.ema_model.ema_model.lin.weight, before)

    torch.save(
        {"state_dict": {"lin.weight": torch.zeros(3, 3)}, "istep": 1},
        tmp_path / "RUN_latest_ssl_teacher_jepa.chkpt",
    )
    with pytest.raises(RuntimeError, match="does not match"):
        fake.restore_ssl_teachers("RUN", -1)


# ---------------------------------------------------------------- calibration statistics


def test_stats_dataset_validation_rejected():
    with pytest.raises(ValueError):
        latent_flow_cfg(
            OmegaConf.create({"latent_flow": {"enabled": True, "stats": {"dataset": "validation"}}})
        )
    cfg = latent_flow_cfg(
        OmegaConf.create({"latent_flow": {"enabled": True, "stats": {"dataset": "training"}}})
    )
    assert cfg["stats"]["dataset"] == "training"


def _cal_trainer():
    fake = SimpleNamespace(
        validation_cfg=OmegaConf.create(
            {"start_date": "2023-10-01T00:00", "end_date": "2023-12-31T00:00"}
        ),
        training_cfg=OmegaConf.create(
            {"start_date": "2014-01-01T00:00", "end_date": "2022-12-31T00:00"}
        ),
    )
    fake.calibration_loader = Trainer.calibration_loader.__get__(fake)
    return fake


@pytest.mark.parametrize(
    "cal, match",
    [
        ({}, "start_date"),
        ({"start_date": "2023-11-01T00:00", "end_date": "2024-01-31T00:00"}, "validation"),
    ],
)
def test_calibration_period_checks(cal, match):
    with pytest.raises(ValueError, match=match):
        _cal_trainer().calibration_loader({"calibration": cal})
