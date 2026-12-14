# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

from __future__ import annotations

import logging
import re
from pathlib import Path

import torch
import torch.nn as nn

from weathergen.common.config import get_path_model
from weathergen.model.engines import (
    IdentityEngine,
    LatentPredictionHeadIdentity,
    LatentPredictionHeadMLP,
    LatentPredictionHeadTransformer,
)
from weathergen.model.latent_predictor import jepa_multilevel_cfg

logger = logging.getLogger(__name__)


def _create_teacher_heads(
    name: str, head_type: str, dim_embed: int, loss_conf, cf=None
) -> nn.Module:
    """Create a latent prediction head for a given SSL loss type.

    Mirrors Model._create_latent_pred_head() logic with per-loss-type token settings:
        iBOT: use_class_token=True, use_patch_token=True
        DINO: use_class_token=True, use_patch_token=False
    """
    if name == "iBOT":
        use_class_token, use_patch_token = True, True
    elif name == "DINO":
        use_class_token, use_patch_token = True, False
    else:
        raise ValueError(f"_create_teacher_heads does not support loss type {name!r}")

    if head_type == "mlp":
        return LatentPredictionHeadMLP(
            f"{name}-head", dim_embed, loss_conf, use_class_token, use_patch_token
        )
    elif head_type == "transformer":
        if cf is None:
            raise ValueError("LatentPredictionHeadTransformer requires a global config (cf)")
        return LatentPredictionHeadTransformer(
            cf, f"{name}-head", dim_embed, loss_conf, use_class_token, use_patch_token
        )
    elif head_type == "identity":
        return LatentPredictionHeadIdentity()
    else:
        raise ValueError(f"Unknown latent prediction head type {head_type!r}")


def prepare_encoder_teacher(model: nn.Module, training_cfg, override_cfg) -> None:
    """Strip a model to encoder-only and create fresh SSL latent heads.

    Modifies model in-place:
    1. Removes forecast_engine, decoders, pred_heads, embed_target_coords
    2. Ensures latent_pre_norm exists
    3. Creates fresh latent_heads based on the student's SSL loss config
    """
    # Strip non-encoder components
    teacher_dim_embed = override_cfg.ae_global_dim_embed
    encoder = getattr(model, "encoder", None)
    if encoder is not None and getattr(encoder, "dims_embed", None) is not None:
        # multi-resolution latent: latent size of the finest level
        teacher_dim_embed = encoder.dims_embed[model.healpix_level]
    # the teacher target is the encoder output: no forecast step (an identity engine, as
    # Model.forward always runs one forecast step) and no forecast cascade
    model.forecast_engine = IdentityEngine()
    if getattr(model, "_forecast_per_level", None) is not None:
        # multi-resolution latent: forecast engines of the coarser levels
        model._forecast_per_level = None
    if hasattr(model, "forecast_cascade"):
        model.forecast_cascade = None
    model.embed_target_coords = nn.ModuleDict()
    model.target_token_engines = nn.ModuleDict()
    model.pred_heads = nn.ModuleDict()

    # Ensure latent_pre_norm exists (teacher may not have had SSL training)
    if model.latent_pre_norm is None:
        model.latent_pre_norm = nn.LayerNorm(teacher_dim_embed)

    # multi-level JEPA (head multilevel_transformer): the teacher returns one target per
    # configured latent level it has (see Model.predict_latent_multilevel)
    ssl_ml = jepa_multilevel_cfg(training_cfg)
    if hasattr(model, "ssl_ml"):
        model.ssl_ml = ssl_ml
    if (
        ssl_ml is not None
        and encoder is not None
        and getattr(model, "latent_pre_norm_levels", None) is None
    ):
        model.latent_pre_norm_levels = nn.ModuleDict(
            {
                str(lvl): nn.LayerNorm(d)
                for lvl, d in encoder.dims_embed.items()
                if lvl != model.healpix_level
            }
        )

    # Create fresh latent heads from student's SSL config
    model.latent_heads = nn.ModuleDict()
    ssl_losses = [
        v for v in training_cfg.losses.values() if v.type == "LossLatentSSLStudentTeacher"
    ]
    for ssl_loss in ssl_losses:
        for name, conf in ssl_loss.loss_fcts.items():
            if name == "JEPA":
                model.latent_heads[name] = LatentPredictionHeadIdentity()
            elif name in ("iBOT", "DINO"):
                head_type = conf.get("head", "mlp").lower()
                model.latent_heads[name] = _create_teacher_heads(
                    name, head_type, teacher_dim_embed, conf
                )
            else:
                logger.warning(f"Unknown SSL loss type {name!r} in teacher setup, skipping.")


def load_encoder_from_checkpoint(
    model: nn.Module,
    cf,
    teacher_run_id: str,
    teacher_mini_epoch: int | None,
    device: torch.device | str,
    allow_missing: list[str] | None = None,
) -> None:
    """Load only encoder weights from a checkpoint into a model.

    Filters checkpoint to encoder.* and latent_pre_norm* keys only and loads them. Every
    encoder.* / latent_pre_norm* parameter and persistent buffer of the model must come from
    the checkpoint (a missing one would stay randomly initialised in a frozen teacher):
    missing keys are an error unless they match a regex in `allow_missing` (components
    intentionally not loaded). Encoder keys of the checkpoint the model does not have are an
    error too (architecture mismatch), except the embedders of streams the model does not
    encode (the teacher is built on a subset of the run's streams). Shape mismatches raise
    in load_state_dict. Moves the model to the given device afterwards.
    """
    model_path = cf.get("model_path", None)
    base = Path(model_path) if model_path else Path(get_path_model(run_id=teacher_run_id))
    path_run = base if base.name == teacher_run_id else base / teacher_run_id
    mini_epoch_id = (
        f"chkpt{teacher_mini_epoch:05d}"
        if teacher_mini_epoch is not None and teacher_mini_epoch != -1
        else "latest"
    )
    filename = f"{teacher_run_id}_{mini_epoch_id}.chkpt"

    params = torch.load(path_run / filename, map_location="cpu", mmap=True, weights_only=True)

    # Filter to encoder + latent_pre_norm only
    prefixes = ("encoder.", "latent_pre_norm")
    encoder_params = {
        k.removeprefix("module."): v
        for k, v in params.items()
        if k.removeprefix("module.").startswith(prefixes)
    }

    mkeys, ukeys = model.load_state_dict(encoder_params, strict=False)
    model.to(device)

    allow = [re.compile(p) for p in (allow_missing or [])]
    missing = [k for k in mkeys if k.startswith(prefixes) and not any(p.match(k) for p in allow)]
    embed_prefix = "encoder.embed_engine.embeds."
    model_embeds = {
        k[len(embed_prefix) :].split(".")[0]
        for k in model.state_dict()
        if k.startswith(embed_prefix)
    }
    unexpected = [
        k
        for k in ukeys
        if k.startswith(prefixes)
        and not (
            k.startswith(embed_prefix) and k[len(embed_prefix) :].split(".")[0] not in model_embeds
        )
    ]
    if missing or unexpected:
        raise RuntimeError(
            f"Teacher: encoder checkpoint {filename} does not match the teacher encoder: "
            f"{len(missing)} missing (e.g. {missing[:6]}), {len(unexpected)} unexpected "
            f"(e.g. {unexpected[:6]}). A partly loaded frozen teacher would stay partly "
            "random; list intentionally excluded parameters in allow_missing_keys."
        )

    logging.info(f"Teacher: Loaded encoder weights from checkpoint {filename}")
    if mkeys:
        logger.info(f"Number of missing keys (allowed / non-encoder): {len(mkeys)}")
        logger.debug(f"Missing keys: {mkeys}")
    if ukeys:
        logger.info(f"Number of unused keys: {len(ukeys)}")
        logger.debug(f"Unused keys: {ukeys}")
    if not mkeys and not ukeys:
        logger.info("All keys in checkpoint matched successfully.")
