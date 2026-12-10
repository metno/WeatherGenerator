# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""
Probabilistic latent downscaler: conditional Flow Matching on latent residuals.

Pipeline (CARRA2 downscaler, stages 1-2 unchanged):

    Z     = E_C(Y)                       frozen CARRA2 autoencoder encoder (FrozenTeacher)
    Z_hat = P(S(X))                      frozen JEPA student S + predictor P (ERA5 + satellites)
    R     = (Z - Z_hat - mu) / s         standardised latent residual, per latent channel;
                                         mu, s from the statistics pass (an independent
                                         calibration period, `stats.dataset`)
    R_t   = (1 - t) eps + t R            eps ~ N(0, I), t in [0, 1] (0 = noise, 1 = data)
    L_FM  = E || v(R_t, t | Z_hat, H) - (R - eps) ||^2   (cells with CARRA2 data)

Sampling (one member per eps):  dR/dt = v(R, t | Z_hat, H), t: 0 -> 1 (Heun),
    Z^(m) = Z_hat + mu + s * R_1^(m),   Y^(m) = D_C(Z^(m)).

H are the student's own latent tokens of the same level (optional extra conditioning).

Velocity network (ConditionalVelocityTransformer), on the cells of one latent level:
    token_i = W_x R_t,i + W_c std(Z_hat_i) [+ W_h std(H_i)] + geo(cell centre i)
              std = per-channel standardisation with fixed statistics (cond_norm)
    L x DiT block: adaLN-Zero (time, optionally + per-cell conditioning) around
                   self-attention [+ cross-attention to the conditioning tokens] + MLP
    output: adaLN-Zero final layer, zero-initialised Linear -> D
The zero-initialised output makes the untrained model sample Z_hat + mu + s * eps: the
baseline every trained flow must beat.

Static cell mask: cells that (almost) never have CARRA2 data in the statistics pass
(`stats.cell_mask_threshold`, e.g. padding cells of the domain) are excluded as attention
keys and get R = 0 (Z = Z_hat + mu) in training AND sampling. The mask is part of the
statistics, so sampling never needs the CARRA2 target.

Statistics (mu, s, conditioning statistics, cell mask) are stored next to the run's
checkpoints (`<model dir>/<run_id>/latent_flow_stats.npz`, with provenance) and found from
there by later runs (continued runs, inference, stage 4 via init_from / stats_from_run);
a trained flow without its statistics is an error, never a silent mu = 0, s = 1.

`prediction: x` (ablation): the network outputs the clean residual R_hat and the velocity
is v = (R_hat - R_t) / max(1 - t, c); the loss stays the velocity MSE.

Config: top-level `latent_flow` block (see config/latent_downscaling/). Absent or
`enabled: false`: nothing of this module is created or called.
"""

from __future__ import annotations

import copy
import datetime
import hashlib
import json
import logging
import math
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from numpy.typing import NDArray
from torch.utils.checkpoint import checkpoint

from weathergen.model.latent_predictor import GeoFourierCode
from weathergen.model.norms import modulate

logger = logging.getLogger(__name__)

STATS_FILENAME = "latent_flow_stats.npz"
STATS_VERSION = 2

LATENT_FLOW_DEFAULTS: dict = {
    "enabled": False,
    # latent level of the residual (default: finest latent level)
    "level": None,
    # optional explicit statistics file: read if it exists, written after an estimate.
    # The statistics are always also stored in the run's model directory.
    "stats_file": None,
    # optional run id whose statistics to use (default: the init_from source of
    # latent_flow.*, or the run continued / used for inference)
    "stats_from_run": None,
    "stats": {
        # estimate the statistics before training when no statistics are found
        "estimate": True,
        # dataset of the estimate (CARRA2 targets enter the statistics, so never the
        # validation / test data):
        #   calibration: an independent period (`calibration` below), held out from the JEPA
        #                training (realistic residual sizes) and from validation / test
        #   training   : the training period (residuals of the fitted predictor are smaller
        #                than on unseen data: the ensemble tends to be under-dispersive)
        "dataset": "calibration",
        "calibration": {"start_date": None, "end_date": None, "samples_per_mini_epoch": 2000},
        # samples per rank; capped by the dataset of one rank
        # (samples_per_mini_epoch of that dataset / world size)
        "num_samples": 2000,
        "min_std": 1.0e-4,  # floor of s (latent units)
        # cells with CARRA2 data in less than this fraction of the samples are masked
        "cell_mask_threshold": 0.5,
        # error if the statistics come from another autoencoder / JEPA run
        "check_provenance": True,
    },
    # condition on the student's own latent tokens H (in addition to Z_hat)
    "condition_on_student": True,
    # normalisation of the conditioning Z_hat / H:
    #   standardize: per channel with fixed dataset statistics (from the stats pass): keeps
    #                the magnitude differences between cells (intensity) and the latent's
    #                physical scale
    #   layernorm  : per token over the channels (removes each cell's mean and norm)
    "cond_norm": "standardize",
    "net": {
        "dim": 2048,  # internal width W (>= latent size D: no low-rank velocity field)
        "num_blocks": 3,
        "num_heads": 16,
        "mlp_hidden_factor": 2,
        "spatial_adaln": False,  # adaLN from t + per-cell conditioning (else t only)
        "cross_attention": True,  # cross-attention to the conditioning tokens
        "geo_num_freqs": 8,
        "geo_max_freq": 256.0,
        "dropout_rate": 0.0,
        "checkpoint": True,  # activation checkpointing per block (training)
    },
    "prediction": "velocity",  # velocity | x
    "x_pred_min_one_minus_t": 0.05,
    "time_sampling": {"type": "logit_normal", "mean": 0.0, "std": 1.0},  # | uniform
    # training: Gaussian noise (std, in units of the normalised Z_hat) on the conditioning
    "cond_noise_std": 0.0,
    "sampler": {
        "method": "heun",  # heun | euler
        "num_steps": 16,
        "num_members": 8,  # validation / inference members (0: no sampling)
        "member_chunk": 8,  # members integrated together (memory)
    },
    "decode": {
        # decode the members to physical space (validation / inference)
        "enabled": True,
        # also in training steps (decoder fine-tuning on generated latents)
        "during_training": False,
        "num_members_train": 2,
    },
}


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def _plain(x):
    try:
        from omegaconf import OmegaConf

        if OmegaConf.is_config(x):
            return OmegaConf.to_container(x, resolve=True)
    except ImportError:  # pragma: no cover
        pass
    return x


def latent_flow_cfg(cf) -> dict | None:
    """The `latent_flow` block with defaults, or None if absent / disabled."""
    lf = cf.get("latent_flow", None) if cf is not None else None
    if not lf or not lf.get("enabled", False):
        return None
    cfg = _merge(LATENT_FLOW_DEFAULTS, dict(_plain(lf)))
    assert cfg["prediction"] in ("velocity", "x"), f"latent_flow.prediction {cfg['prediction']}"
    assert cfg["cond_norm"] in ("standardize", "layernorm"), f"cond_norm {cfg['cond_norm']}"
    assert cfg["time_sampling"]["type"] in ("logit_normal", "uniform")
    assert cfg["sampler"]["method"] in ("heun", "euler")
    ds = cfg["stats"]["dataset"]
    if ds not in ("calibration", "training"):
        raise ValueError(
            f"latent_flow.stats.dataset {ds!r}: use calibration (independent period) or "
            "training; validation / test data must not enter the statistics"
        )
    return cfg


def _zero_linear(lin: nn.Linear) -> nn.Linear:
    """Zero-initialised Linear; the flag keeps it zero in reinit_parameters (FSDP/meta)."""
    nn.init.zeros_(lin.weight)
    if lin.bias is not None:
        nn.init.zeros_(lin.bias)
    lin._wg_zero_init = True
    return lin


def _set_buffer(module: nn.Module, name: str, val: torch.Tensor) -> None:
    """Set a registered buffer: in place if possible (DDP keeps references to the module's
    buffers), else re-assigned (meta device after FSDP construction, or a new size)."""
    buf = getattr(module, name)
    if (
        buf.device == val.device
        and buf.device.type != "meta"
        and buf.shape == val.shape
        and buf.dtype == val.dtype
    ):
        buf.copy_(val)
    else:
        setattr(module, name, val)


class TimestepEmbedder(nn.Module):
    """Sinusoidal embedding of t in [0, 1] (DiT style, t scaled by 1000) + MLP."""

    def __init__(self, dim: int, freq_dim: int = 256):
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.freq_dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half
        )
        args = (1000.0 * t.float()).unsqueeze(-1) * freqs
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        return self.mlp(emb.to(self.mlp[0].weight.dtype))


class _Attention(nn.Module):
    """Multi-head (self- or cross-) attention with qk-norm, torch SDPA (flash on GPU)."""

    def __init__(self, dim: int, num_heads: int, dropout_rate: float = 0.0):
        super().__init__()
        assert dim % num_heads == 0, f"latent_flow: dim {dim} not divisible by {num_heads}"
        self.num_heads, self.head_dim = num_heads, dim // num_heads
        self.q = nn.Linear(dim, dim, bias=False)
        self.kv = nn.Linear(dim, 2 * dim, bias=False)
        self.q_norm = nn.LayerNorm(self.head_dim, elementwise_affine=False, eps=1e-6)
        self.k_norm = nn.LayerNorm(self.head_dim, elementwise_affine=False, eps=1e-6)
        self.proj = nn.Linear(dim, dim)
        self.dropout_rate = dropout_rate

    def forward(self, x, kv=None, key_mask=None) -> torch.Tensor:
        """key_mask: (N_kv,) bool, True = attend (None: all keys)."""
        b, n, d = x.shape
        src = x if kv is None else kv
        q = self.q(x).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        k, v = self.kv(src).view(b, src.shape[1], 2, self.num_heads, self.head_dim).unbind(2)
        k, v = k.transpose(1, 2), v.transpose(1, 2)
        q, k = self.q_norm(q).to(v.dtype), self.k_norm(k).to(v.dtype)
        mask = None if key_mask is None else key_mask.view(1, 1, 1, -1)
        o = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, dropout_p=self.dropout_rate if self.training else 0.0
        )
        return self.proj(o.transpose(1, 2).reshape(b, n, d))


class FlowBlock(nn.Module):
    """DiT block with adaLN-Zero: self-attention [+ cross-attention] + MLP."""

    def __init__(self, dim, num_heads, mlp_hidden_factor, cross_attention, dropout_rate):
        super().__init__()
        self.cross_attention = cross_attention
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.attn = _Attention(dim, num_heads, dropout_rate)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        hidden = int(mlp_hidden_factor * dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(approximate="tanh"),
            nn.Dropout(dropout_rate) if dropout_rate > 0 else nn.Identity(),
            nn.Linear(hidden, dim),
        )
        self.num_mod = 9 if cross_attention else 6
        if cross_attention:
            self.norm_x = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
            self.xattn = _Attention(dim, num_heads, dropout_rate)
        self.ada = nn.Sequential(nn.SiLU(), _zero_linear(nn.Linear(dim, self.num_mod * dim)))

    def forward(self, x, c, kv=None, key_mask=None):
        mods = self.ada(c)
        if mods.dim() == 2:
            mods = mods.unsqueeze(1)
        m = mods.chunk(self.num_mod, dim=-1)
        x = x + m[2] * self.attn(modulate(self.norm1(x), m[0], m[1]), key_mask=key_mask)
        if self.cross_attention:
            x = x + m[8] * self.xattn(modulate(self.norm_x(x), m[6], m[7]), kv, key_mask)
        x = x + m[5] * self.mlp(modulate(self.norm2(x), m[3], m[4]))
        return x


class ConditionalVelocityTransformer(nn.Module):
    """Velocity (or clean-residual) network on the N cells of one latent level."""

    def __init__(
        self,
        dim_latent: int,
        dim_student: int,
        cells_xyz: NDArray,
        net: dict,
        cond_norm: str = "standardize",
    ):
        super().__init__()
        w = int(net["dim"])
        self.dim_latent, self.dim_student = dim_latent, dim_student
        # conditioning normalisation: fixed per-channel statistics (set_cond_stats), with the
        # per-token LayerNorm as fallback while no statistics are available
        self.cond_norm = cond_norm
        self.cond_stats_ready = False
        self._cond_np: dict | None = None
        self.register_buffer("pred_mean", torch.zeros(dim_latent), persistent=False)
        self.register_buffer("pred_std", torch.ones(dim_latent), persistent=False)
        self.register_buffer("student_mean", torch.zeros(max(dim_student, 1)), persistent=False)
        self.register_buffer("student_std", torch.ones(max(dim_student, 1)), persistent=False)
        self.in_state = nn.Linear(dim_latent, w)
        self.norm_pred = nn.LayerNorm(dim_latent, elementwise_affine=False, eps=1e-6)
        self.in_pred = nn.Linear(dim_latent, w)
        if dim_student > 0:
            self.norm_student = nn.LayerNorm(dim_student, elementwise_affine=False, eps=1e-6)
            self.in_student = nn.Linear(dim_student, w)
        self.geo = GeoFourierCode(w, net["geo_num_freqs"], net["geo_max_freq"])
        self._xyz_np = np.asarray(cells_xyz, dtype=np.float32)
        self.register_buffer("xyz", torch.as_tensor(self._xyz_np), persistent=False)
        self.time_embed = TimestepEmbedder(w)
        self.spatial_adaln = bool(net["spatial_adaln"])
        if self.spatial_adaln:
            self.cond_to_ada = nn.Linear(w, w)
        self.cross_attention = bool(net["cross_attention"])
        self.blocks = nn.ModuleList(
            FlowBlock(
                w,
                net["num_heads"],
                net["mlp_hidden_factor"],
                self.cross_attention,
                net["dropout_rate"],
            )
            for _ in range(int(net["num_blocks"]))
        )
        self.norm_out = nn.LayerNorm(w, elementwise_affine=False, eps=1e-6)
        self.ada_out = nn.Sequential(nn.SiLU(), _zero_linear(nn.Linear(w, 2 * w)))
        self.proj_out = _zero_linear(nn.Linear(w, dim_latent))
        self.use_checkpoint = bool(net["checkpoint"])

    def rebuild_buffers(self, device) -> None:
        self.xyz = torch.as_tensor(self._xyz_np, device=device)
        self.geo.rebuild_buffers(device)
        self.set_cond_stats(self._cond_np, device)

    def set_cond_stats(self, cond_np: dict | None, device=None) -> None:
        """Per-channel mean / std of Z_hat (`pred`) and H (`student`), numpy arrays."""
        self._cond_np = cond_np
        device = self.pred_mean.device if device is None else device
        vals = {
            "pred_mean": torch.zeros(self.dim_latent),
            "pred_std": torch.ones(self.dim_latent),
            "student_mean": torch.zeros(max(self.dim_student, 1)),
            "student_std": torch.ones(max(self.dim_student, 1)),
        }
        if cond_np is not None:
            vals["pred_mean"], vals["pred_std"] = (torch.as_tensor(a) for a in cond_np["pred"])
            if self.dim_student > 0 and cond_np.get("student") is not None:
                vals["student_mean"], vals["student_std"] = (
                    torch.as_tensor(a) for a in cond_np["student"]
                )
        for name, val in vals.items():
            _set_buffer(self, name, val.to(device=device, dtype=torch.float32))
        self.cond_stats_ready = cond_np is not None and (
            self.dim_student == 0 or cond_np.get("student") is not None
        )

    def _normalise_cond(self, x, kind: str):
        if self.cond_norm == "standardize" and self.cond_stats_ready:
            m = self.pred_mean if kind == "pred" else self.student_mean
            sd = self.pred_std if kind == "pred" else self.student_std
            return (x.float() - m) / sd
        norm = self.norm_pred if kind == "pred" else self.norm_student
        return norm(x.float())

    def conditioning(self, y_hat, h=None, cond_noise_std: float = 0.0):
        """Per-cell conditioning embedding (B, N, W), fixed along the ODE."""
        yn = self._normalise_cond(y_hat, "pred")
        if cond_noise_std > 0.0 and self.training:
            yn = yn + cond_noise_std * torch.randn_like(yn)
        c = self.in_pred(yn.to(self.in_pred.weight.dtype))
        if self.dim_student > 0:
            assert h is not None, "latent_flow: student tokens missing (condition_on_student)"
            hn = self._normalise_cond(h, "student").to(self.in_student.weight.dtype)
            c = c + self.in_student(hn)
        return c + self.geo(self.xyz).to(c.dtype).unsqueeze(0)

    def forward(
        self, x_t, t, y_hat=None, h=None, cond=None, cond_noise_std: float = 0.0, key_mask=None
    ):
        """
        x_t : (B, N, D) noisy normalised residual;  t : (B,) in [0, 1]
        y_hat, h : (B, N, D), (B, N, D_h) conditioning, or `cond` = conditioning(y_hat, h)
        key_mask : (N,) bool, cells usable as attention keys (None: all)
        Returns (B, N, D): velocity (or clean residual with prediction x).
        """
        if cond is None:
            cond = self.conditioning(y_hat, h, cond_noise_std)
        x = self.in_state(x_t.to(self.in_state.weight.dtype)) + cond
        temb = self.time_embed(t)  # (B, W)
        c = temb.unsqueeze(1) + self.cond_to_ada(cond) if self.spatial_adaln else temb
        kv = cond if self.cross_attention else None
        for block in self.blocks:
            if self.use_checkpoint and self.training and torch.is_grad_enabled():
                x = checkpoint(block, x, c, kv, key_mask, use_reentrant=False)
            else:
                x = block(x, c, kv, key_mask)
        mods = self.ada_out(c)
        if mods.dim() == 2:
            mods = mods.unsqueeze(1)
        shift, scale = mods.chunk(2, dim=-1)
        return self.proj_out(modulate(self.norm_out(x), shift, scale))


PROVENANCE_KEYS = ("ae_run", "ae_ckpt", "jepa_run", "jepa_ckpt")


def cells_hash(level: int, cell_ids) -> str:
    """Hash of the level and the ordered global (nested) HEALPix ids of the cells."""
    ids = np.ascontiguousarray(np.asarray(cell_ids, dtype=np.int64))
    h = hashlib.sha256(f"hl{int(level)}:".encode() + ids.tobytes())
    return h.hexdigest()[:20]


def fair_crps(members: torch.Tensor, truth: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """
    Fair (unbiased) CRPS, members (B, M, N, D), truth (B, N, D), mask (B, N) bool.
    Mean over the masked cells and the channels.
    """
    m = members.shape[1]
    skill = (members - truth.unsqueeze(1)).abs().mean(1)
    spread = torch.zeros_like(skill)
    for i in range(m - 1):
        spread += (members[:, i : i + 1] - members[:, i + 1 :]).abs().sum(1)
    crps = skill - spread / (m * (m - 1)) if m > 1 else skill
    crps = crps.mean(-1)
    return crps[mask].mean() if mask.any() else crps.sum() * 0.0


class LatentFlowMatcher(nn.Module):
    """
    Residual normalisation, Flow Matching training terms, ODE sampling and the statistics
    of the latent downscaler. See the module docstring.
    """

    def __init__(
        self, cfg: dict, level: int, dim_latent: int, dim_student: int, cells_xyz, cell_ids=None
    ):
        super().__init__()
        self.cfg = cfg
        self.level = int(level)
        self.dim_latent = int(dim_latent)
        self.num_cells = int(len(cells_xyz))
        # identity and order of the HEALPix cells (global nested ids), checked against the
        # statistics file
        self.cells_hash = cells_hash(self.level, cell_ids) if cell_ids is not None else None
        self.net = ConditionalVelocityTransformer(
            dim_latent,
            dim_student if cfg["condition_on_student"] else 0,
            cells_xyz,
            cfg["net"],
            cond_norm=cfg["cond_norm"],
        )
        self.prediction = cfg["prediction"]
        self.min_one_minus_t = float(cfg["x_pred_min_one_minus_t"])
        # statistics: non-persistent buffers, set by load_stats / finalize_stats /
        # copy_stats_from (stored in a file next to the checkpoints, see the module doc)
        self._stats_np = None
        self._cell_mask_np: NDArray | None = None
        self.register_buffer("res_mean", torch.zeros(dim_latent), persistent=False)
        self.register_buffer("res_std", torch.ones(dim_latent), persistent=False)
        self.register_buffer(
            "cell_mask", torch.ones(self.num_cells, dtype=torch.bool), persistent=False
        )
        self._mask_all = True
        self.stats_ready = False
        self.stats_info: dict = {}
        self.collecting_stats = False
        self._acc = None

    # ------------------------------------------------------------------ statistics ----

    @property
    def needs_stats(self) -> bool:
        return not self.stats_ready

    def metadata(self) -> dict:
        """Geometry of this flow, checked against a statistics file."""
        return {
            "version": STATS_VERSION,
            "level": self.level,
            "dim_latent": self.dim_latent,
            "dim_student": self.net.dim_student,
            "num_cells": self.num_cells,
            "cells_hash": self.cells_hash,
        }

    def _set_stats(self, device) -> None:
        if self._stats_np is None:
            mean = torch.zeros(self.dim_latent, device=device)
            std = torch.ones(self.dim_latent, device=device)
        else:
            mean = torch.as_tensor(self._stats_np[0], device=device)
            std = torch.as_tensor(self._stats_np[1], device=device)
        for name, val in (("res_mean", mean), ("res_std", std)):
            _set_buffer(self, name, val)
        cm = (
            torch.ones(self.num_cells, dtype=torch.bool)
            if self._cell_mask_np is None
            else torch.as_tensor(self._cell_mask_np, dtype=torch.bool)
        )
        _set_buffer(self, "cell_mask", cm.to(device))
        self._mask_all = self._cell_mask_np is None or bool(self._cell_mask_np.all())

    def rebuild_buffers(self, device) -> None:
        """Non-persistent buffers after to_empty (FSDP / meta device)."""
        self.net.rebuild_buffers(device)
        self._set_stats(device)

    def _validate_stats(self, stats: dict) -> None:
        """Shapes, finiteness, positive standard deviations, at least one active cell."""
        d, ds, n = self.dim_latent, self.net.dim_student, self.num_cells
        errors = []

        def check(name, a, size, positive=False):
            a = np.asarray(a)
            if a.shape != (size,):
                errors.append(f"{name} has shape {a.shape}, expected ({size},)")
            elif not np.isfinite(a).all():
                errors.append(f"{name} has non-finite values")
            elif positive and not (a > 0).all():
                errors.append(f"{name} has values <= 0")

        check("mean", stats["mean"], d)
        check("std", stats["std"], d, positive=True)
        cm = stats.get("cell_mask")
        if cm is not None:
            cm = np.asarray(cm)
            if cm.shape != (n,):
                errors.append(f"cell_mask has shape {cm.shape}, expected ({n},)")
            elif not cm.astype(bool).any():
                errors.append("cell_mask has no active cell")
        cond = stats.get("cond")
        if cond is not None:
            check("pred_mean", cond["pred"][0], d)
            check("pred_std", cond["pred"][1], d, positive=True)
            if ds > 0 and cond.get("student") is not None:
                check("student_mean", cond["student"][0], ds)
                check("student_std", cond["student"][1], ds, positive=True)
        if errors:
            raise ValueError("latent_flow: invalid statistics: " + "; ".join(errors))

    def _apply_stats(self, stats: dict, info: dict) -> None:
        """Set validated statistics (named so as not to shadow nn.Module._apply)."""
        self._validate_stats(stats)
        self._stats_np = (stats["mean"], stats["std"])
        self._cell_mask_np = stats.get("cell_mask")
        self.stats_info = info
        device = self.res_mean.device
        self._set_stats(device)
        self.net.set_cond_stats(stats.get("cond"), device)
        self.stats_ready = True

    def export_stats(self) -> tuple[dict, dict]:
        assert self.stats_ready, "latent_flow: no statistics to export"
        stats = {
            "mean": self._stats_np[0],
            "std": self._stats_np[1],
            "cell_mask": self._cell_mask_np,
            "cond": self.net._cond_np,
        }
        return stats, dict(self.stats_info)

    def copy_stats_from(self, other: LatentFlowMatcher) -> None:
        """Statistics of another flow (e.g. the EMA copy)."""
        self._apply_stats(*other.export_stats())

    def load_stats(self, path, expect: dict | None = None) -> None:
        """
        Statistics from `path`. Geometry (level, sizes, cell identities / order) must
        match. With `stats.check_provenance`, the autoencoder / JEPA runs and checkpoints in
        `expect` must match the file's, and `expect["flow_source"]` (the run a trained flow
        comes from) must be in the file's lineage. Invalid values: error.
        """
        data = np.load(path)
        if "meta" not in data:
            raise ValueError(f"latent_flow: {path} has no metadata (not a statistics file?)")
        meta = json.loads(str(data["meta"]))
        mine = self.metadata()
        mean, std = data["mean"].astype(np.float32), data["std"].astype(np.float32)
        bad = {
            k: (meta.get(k), mine[k])
            for k in ("level", "dim_latent", "dim_student", "num_cells")
            if meta.get(k) is None or int(meta[k]) != int(mine[k])
        }
        if self.cells_hash is not None and meta.get("cells_hash") != self.cells_hash:
            bad["cells_hash"] = (meta.get("cells_hash"), self.cells_hash)
        if bad:
            raise ValueError(
                f"latent_flow: statistics {path} do not fit this flow ((file, flow)): {bad}"
            )
        if self.cfg["stats"]["check_provenance"] and expect:
            mism = {
                k: (meta.get(k), v)
                for k, v in expect.items()
                if k in PROVENANCE_KEYS and v and meta.get(k) and meta.get(k) != v
            }
            src = expect.get("flow_source")
            if src and src not in (meta.get("lineage") or []):
                mism["flow_source"] = (meta.get("lineage"), src)
            if mism:
                raise ValueError(
                    f"latent_flow: statistics {path} do not belong to this pipeline "
                    f"((file, this run)): {mism}; use the statistics of the trained flow, or "
                    "re-estimate them for a new flow (stats.check_provenance: false skips this)"
                )
        cond = None
        if "pred_mean" in data:
            cond = {
                "pred": (data["pred_mean"].astype(np.float32), data["pred_std"].astype(np.float32)),
                "student": (
                    (
                        data["student_mean"].astype(np.float32),
                        data["student_std"].astype(np.float32),
                    )
                    if "student_mean" in data
                    else None
                ),
            }
        stats = {
            "mean": mean,
            "std": std,
            "cell_mask": data["cell_mask"].astype(bool) if "cell_mask" in data else None,
            "cond": cond,
        }
        info = dict(meta)
        info["source"] = str(path)
        for k in ("explained_variance", "r2", "cell_valid_frac"):
            info[k] = data[k].astype(np.float32) if k in data else None
        self._apply_stats(stats, info)
        if self.cfg["cond_norm"] == "standardize" and not self.net.cond_stats_ready:
            logger.warning(
                f"latent_flow: {path} has no conditioning statistics: the conditioning falls "
                "back to LayerNorm. Re-estimate the statistics."
            )
        cm = stats["cell_mask"]
        logger.info(
            f"latent_flow: statistics from {path} (mean |mu| {np.abs(mean).mean():.4g}, "
            f"mean s {std.mean():.4g}, masked cells {0 if cm is None else int((~cm).sum())})"
        )

    def save_stats(self, path, run_id: str | None = None) -> None:
        """Write the statistics (root rank only); `run_id` is appended to the lineage."""
        if torch.distributed.is_initialized() and torch.distributed.get_rank() != 0:
            return
        stats, info = self.export_stats()
        arrays = {"mean": stats["mean"], "std": stats["std"]}
        if stats["cell_mask"] is not None:
            arrays["cell_mask"] = stats["cell_mask"]
        cond = stats["cond"]
        if cond is not None:
            arrays["pred_mean"], arrays["pred_std"] = cond["pred"]
            if cond.get("student") is not None:
                arrays["student_mean"], arrays["student_std"] = cond["student"]
        for k in ("explained_variance", "r2", "cell_valid_frac"):
            if info.get(k) is not None:
                arrays[k] = info[k]
        meta = {k: v for k, v in info.items() if not hasattr(v, "shape") and k != "source"}
        meta.update(self.metadata())
        if run_id:
            lineage = list(meta.get("lineage") or [])
            if not lineage or lineage[-1] != run_id:
                lineage.append(run_id)
            meta["lineage"] = lineage
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(str(path) + ".tmp.npz")
        np.savez(tmp, meta=np.array(json.dumps(meta)), **arrays)
        tmp.replace(path)

    def _acc_size(self) -> int:
        return 1 + 6 * self.dim_latent + 2 * self.net.dim_student + self.num_cells + 1

    @torch.no_grad()
    def accumulate_stats(self, z, y_hat, valid, h=None) -> None:
        """
        Running sums (float64), one flat vector: [n, r, r^2, z, z^2, Z_hat, Z_hat^2 (each D),
        H, H^2 (each D_h), valid count per cell (N), number of samples], r = z - Z_hat, all
        over the valid cells.
        """
        zz, yy = z.double()[valid], y_hat.double()[valid]
        r = zz - yy
        dev = r.device
        parts = [
            torch.tensor([float(r.shape[0])], dtype=torch.float64, device=dev),
            r.sum(0),
            (r * r).sum(0),
            zz.sum(0),
            (zz * zz).sum(0),
            yy.sum(0),
            (yy * yy).sum(0),
        ]
        if self.net.dim_student > 0:
            assert h is not None, "latent_flow: student tokens missing for the statistics"
            hh = h.double()[valid]
            parts += [hh.sum(0), (hh * hh).sum(0)]
        parts += [
            valid.double().sum(0).to(dev),
            torch.tensor([float(valid.shape[0])], dtype=torch.float64, device=dev),
        ]
        acc = torch.cat(parts)
        self._acc = acc if self._acc is None else self._acc + acc

    @torch.no_grad()
    def finalize_stats(self, info: dict | None = None) -> dict:
        """All-reduce the sums (every rank), set the statistics. Returns a summary."""
        if self._acc is None:
            # no valid cell on this rank: contribute zeros (every rank joins the all-reduce)
            self._acc = torch.zeros(
                self._acc_size(), dtype=torch.float64, device=self.res_mean.device
            )
        buf = self._acc
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(buf)
        self._acc = None
        n = buf[0]
        if float(n) == 0.0:
            raise RuntimeError("latent_flow: no valid cell for the residual statistics")
        n = n.clamp(min=1.0)
        d, ds, nc = self.dim_latent, self.net.dim_student, self.num_cells
        sums = buf[1 : 1 + 6 * d].view(6, d)
        off = 1 + 6 * d

        def _mean_std(s1, s2, floor):
            m = s1 / n
            return m, (s2 / n - m * m).clamp(min=0.0).sqrt().clamp(min=floor)

        min_std = float(self.cfg["stats"]["min_std"])
        mean, std = _mean_std(sums[0], sums[1], min_std)
        var_r = (sums[1] / n - mean * mean).clamp(min=0.0)
        var_z = (sums[3] / n - (sums[2] / n) ** 2).clamp(min=1e-12)
        # explained variance: 1 - Var(r) / Var(z) (bias not penalised);
        # R^2: 1 - E[r^2] / Var(z) (= 1 - MSE / Var: bias penalised)
        explained = 1.0 - var_r / var_z
        r2 = 1.0 - (sums[1] / n) / var_z
        pred_m, pred_s = _mean_std(sums[4], sums[5], 1e-6)
        cond = {"pred": (pred_m.float().cpu().numpy(), pred_s.float().cpu().numpy())}
        cond["student"] = None
        if ds > 0:
            hs = buf[off : off + 2 * ds].view(2, ds)
            st_m, st_s = _mean_std(hs[0], hs[1], 1e-6)
            cond["student"] = (st_m.float().cpu().numpy(), st_s.float().cpu().numpy())
            off += 2 * ds
        counts = buf[off : off + nc]
        n_samples = float(buf[off + nc].clamp(min=1.0))
        frac = (counts / n_samples).float().cpu().numpy()
        cell_mask = frac >= float(self.cfg["stats"]["cell_mask_threshold"])
        info = dict(info or {})
        info.update(
            {
                "num_cells_used": float(n),
                "num_samples": n_samples,
                "created": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
                "explained_variance": explained.float().cpu().numpy(),
                "r2": r2.float().cpu().numpy(),
                "cell_valid_frac": frac,
            }
        )
        stats = {
            "mean": mean.float().cpu().numpy(),
            "std": std.float().cpu().numpy(),
            "cell_mask": cell_mask,
            "cond": cond,
        }
        self._apply_stats(stats, info)
        return {
            "num_samples": n_samples,
            "num_cells_used": float(n),
            "mean_abs_mu": float(mean.abs().mean()),
            "mean_s": float(std.mean()),
            "explained_variance_median": float(explained.median()),
            "r2_median": float(r2.median()),
            "masked_cells": int((~cell_mask).sum()),
        }

    # ------------------------------------------------------------------ flow ----------

    def normalise(self, r: torch.Tensor) -> torch.Tensor:
        return (r.float() - self.res_mean) / self.res_std

    def key_mask(self):
        return None if self._mask_all else self.cell_mask

    def sample_time(self, n: int, device) -> torch.Tensor:
        ts = self.cfg["time_sampling"]
        if ts["type"] == "uniform":
            return torch.rand(n, device=device)
        return torch.sigmoid(ts["mean"] + ts["std"] * torch.randn(n, device=device))

    def velocity(self, x_t, t, cond) -> torch.Tensor:
        out = self.net(x_t, t, cond=cond, key_mask=self.key_mask()).float()
        if self.prediction == "x":
            denom = (1.0 - t.float()).clamp(min=self.min_one_minus_t).view(-1, 1, 1)
            return (out - x_t.float()) / denom
        return out

    def training_terms(self, z, y_hat, h, valid) -> dict:
        """Flow Matching regression pair for one batch (pred with grad, target without)."""
        assert self.stats_ready, "latent_flow: statistics missing (stats pass not run?)"
        valid = valid & self.cell_mask.unsqueeze(0)
        r = self.normalise(z.float() - y_hat.float())
        r = torch.where(valid.unsqueeze(-1), r, torch.zeros_like(r))  # no NaN off-domain
        eps = torch.randn_like(r)
        t = self.sample_time(r.shape[0], r.device)
        tt = t.view(-1, 1, 1)
        x_t = (1.0 - tt) * eps + tt * r
        cond = self.net.conditioning(y_hat, h, float(self.cfg["cond_noise_std"]))
        v_pred = self.velocity(x_t, t, cond)
        # monitoring (train/flow_monitor.py): moments of the normalised residual of this
        # batch; ~ (0, 1) if training residuals look like the statistics' residuals
        with torch.no_grad():
            sel = valid.unsqueeze(-1).expand_as(r)
            r_sel = r[sel]
            r_mom = torch.stack([r_sel.mean(), r_sel.std()]) if r_sel.numel() > 1 else None
        return {
            "v_pred": v_pred,
            "v_target": r - eps,
            "mask": valid,
            "t": t.detach(),
            "r_moments": r_mom,
        }

    @torch.no_grad()
    def sample(self, y_hat, h=None, num_members=None, num_steps=None) -> torch.Tensor:
        """
        Members of the normalised residual, (B, M, N, D) (integrated with the sampler of
        the config, members in chunks of `member_chunk`). Masked cells: R = 0.
        Needs only Z_hat (and H): no CARRA2 input.
        """
        assert self.stats_ready, "latent_flow: statistics missing: cannot sample"
        sc = self.cfg["sampler"]
        m_tot = int(num_members if num_members is not None else sc["num_members"])
        k_steps = int(num_steps if num_steps is not None else sc["num_steps"])
        chunk = max(1, int(sc["member_chunk"]))
        b, n, d = y_hat.shape
        ts = torch.linspace(0.0, 1.0, k_steps + 1, device=y_hat.device)
        out = []
        for m0 in range(0, m_tot, chunk):
            mc = min(chunk, m_tot - m0)
            yh = y_hat.repeat_interleave(mc, 0)
            hh = h.repeat_interleave(mc, 0) if h is not None else None
            cond = self.net.conditioning(yh, hh)  # once per chunk, fixed along the ODE
            x = torch.randn(b * mc, n, d, device=y_hat.device, dtype=torch.float32)
            for k in range(k_steps):
                t0, t1 = ts[k], ts[k + 1]
                dt = t1 - t0
                v0 = self.velocity(x, t0.expand(b * mc), cond)
                last_x = self.prediction == "x" and k == k_steps - 1
                if sc["method"] == "euler" or last_x:
                    x = x + dt * v0
                else:
                    x1 = x + dt * v0
                    v1 = self.velocity(x1, t1.expand(b * mc), cond)
                    x = x + 0.5 * dt * (v0 + v1)
            out.append(x.view(b, mc, n, d))
        r = torch.cat(out, dim=1)
        if not self._mask_all:
            r = torch.where(self.cell_mask.view(1, 1, -1, 1), r, torch.zeros_like(r))
        return r

    def to_latent(self, y_hat, r_members) -> torch.Tensor:
        """Z^(m) = Z_hat + mu + s * R^(m), (B, M, N, D)."""
        return y_hat.float().unsqueeze(1) + self.res_mean + self.res_std * r_members

    @torch.no_grad()
    def diagnostics(self, z, y_hat, valid, r_members) -> dict:
        """Latent-space scores in normalised units (validation): flow ensemble, the
        untrained-model baseline (Z_hat + mu + s eps) and the deterministic Z_hat + mu."""
        valid = valid & self.cell_mask.unsqueeze(0)
        r_true = self.normalise(z.float() - y_hat.float())
        r_true = torch.where(valid.unsqueeze(-1), r_true, torch.zeros_like(r_true))
        base = torch.randn_like(r_members)
        sel = valid.unsqueeze(-1).expand_as(r_true)
        return {
            "crps_flow": fair_crps(r_members, r_true, valid),
            "crps_gauss_baseline": fair_crps(base, r_true, valid),
            "mae_deterministic": r_true.abs()[sel].mean(),
            "rmse_ens_mean": ((r_members.mean(1) - r_true) ** 2)[sel].mean().sqrt(),
            "spread": r_members.std(1)[sel].mean(),
        }

    def decodes(self, training: bool) -> bool:
        """Whether this forward samples members and decodes them (replacing the
        deterministic decoding)."""
        if self.collecting_stats or not self.cfg["decode"]["enabled"]:
            return False
        if training:
            return bool(self.cfg["decode"]["during_training"])
        return int(self.cfg["sampler"]["num_members"]) > 0


def latent_flow_target(targets_and_auxs: dict, metadata, level: int):
    """
    (Z, valid) of the frozen CARRA2 teacher in the order of the student samples, or None.

    Z      : raw teacher latent at `level` (JEPA target_norm none), (B_student, N, D)
    valid  : (B_student, N) bool, cells with teacher input (CARRA2 data)
    """
    from weathergen.train.utils import student_teacher_indices

    source2target, output_info, target2source, _ = metadata
    for out in targets_and_auxs.values():
        lat = getattr(out, "latent", None)
        if not isinstance(lat, dict) or not isinstance(lat.get("JEPA", None), dict):
            continue
        if level not in lat["JEPA"]:
            continue
        z = lat["JEPA"][level]
        valid_all = lat.get("JEPA_valid", {}) or {}
        if level in valid_all:
            valid = valid_all[level]
        elif -1 in valid_all and len(valid_all) == 1:
            valid = valid_all[-1]
        else:
            valid = torch.ones(z.shape[:2], dtype=torch.bool, device=z.device)
        tidx = student_teacher_indices(
            source2target, range(len(output_info)), int(z.shape[0]), target2source
        )
        tidx_t = torch.as_tensor(tidx, device=z.device)
        return z.index_select(0, tidx_t), valid.to(z.device).index_select(0, tidx_t)
    return None


# ---------------------------------------------------------------------- run checks ----


def _losses(cf, mode: str = "training_config") -> dict:
    tc = cf.get(mode, None) or {}
    return dict(tc.get("losses", None) or {})


def trains_flow(cf) -> bool:
    """LossLatentFlow is a training loss (stage 3)."""
    return any(v.get("type", None) == "LossLatentFlow" for v in _losses(cf).values())


def _init_from_sources(cf) -> list[dict]:
    return [dict(_plain(s)) for s in (cf.get("init_from", None) or [])]


def _includes(src: dict, name: str) -> bool:
    inc = src.get("include") or [".*"]
    inc = [inc] if isinstance(inc, str) else list(inc)
    exc = src.get("exclude") or []
    exc = [exc] if isinstance(exc, str) else list(exc)
    return any(re.match(p, name) for p in inc) and not any(re.match(p, name) for p in exc)


def flow_provenance(cf, ckpt_fingerprint=None) -> dict:
    """
    Autoencoder and JEPA runs (and mini-epochs) this flow builds on. With
    ckpt_fingerprint(run_id, mini_epoch) -> str, also the exact checkpoint files
    (`ae_ckpt`, `jepa_ckpt`: name, size, modification time; -1 = latest is resolved to the
    file actually used).
    """
    ae, jepa = (None, -1), (None, -1)
    for mode in ("training_config", "validation_config"):
        for v in _losses(cf, mode).values():
            calc = v.get("target_and_aux_calc", None)
            if calc is not None and not isinstance(calc, str) and "FrozenTeacher" in calc:
                ft = calc["FrozenTeacher"]
                if ae[0] is None:
                    ae = (ft.get("teacher_run_id", None), ft.get("teacher_mini_epoch", -1))
    ld = cf.get("latent_decoder", None) or {}
    if ae[0] is None and ld.get("enabled", False):
        ae = (ld.get("run_id", None), ld.get("mini_epoch", -1))
    if ae[0] is None:
        for src in _init_from_sources(cf):
            inc = src.get("include") or []
            inc = [inc] if isinstance(inc, str) else list(inc)
            if any(str(p).lstrip("^").startswith("pred_heads") for p in inc):
                ae = (src.get("run_id", None), src.get("mini_epoch", -1))
                break
    la = cf.get("latent_adapter", None) or {}
    if la.get("enabled", False):
        jepa = (la.get("run_id", None), la.get("mini_epoch", -1))
    if jepa[0] is None:
        for src in _init_from_sources(cf):
            if _includes(src, "latent_heads.JEPA.head"):
                jepa = (src.get("run_id", None), src.get("mini_epoch", -1))
                break
    out = {
        "ae_run": ae[0],
        "ae_epoch": int(ae[1] if ae[1] is not None else -1),
        "jepa_run": jepa[0],
        "jepa_epoch": int(jepa[1] if jepa[1] is not None else -1),
    }
    if ckpt_fingerprint is not None:
        for k, (run, ep) in (("ae_ckpt", ae), ("jepa_ckpt", jepa)):
            out[k] = ckpt_fingerprint(run, ep) if run else None
    return out


def stats_candidates(cf, run_dir_fn) -> list[tuple[Path, str]]:
    """
    Statistics files to look for, in order: explicit stats_file, this run's model
    directory (continued run), the run continued / used for inference (from_run_id),
    stats_from_run, the init_from sources of latent_flow.*. run_dir_fn(run_id) -> Path.
    """
    lf = cf.latent_flow
    out: list[tuple[Path, str]] = []
    if lf.get("stats_file", None):
        out.append((Path(lf.stats_file), "stats_file"))
    runs = [(cf.general.get("run_id", None), "this run")]
    runs.append((cf.get("from_run_id", None), "from_run_id"))
    runs.append(((cf.get("load_chkpt", None) or {}).get("run_id", None), "load_chkpt"))
    runs.append((lf.get("stats_from_run", None), "stats_from_run"))
    for src in _init_from_sources(cf):
        if _includes(src, "latent_flow.net.proj_out.weight"):
            runs.append((src.get("run_id", None), "init_from (latent_flow)"))
    for run_id, why in runs:
        if not run_id:
            continue
        try:
            out.append((Path(run_dir_fn(str(run_id))) / STATS_FILENAME, f"{why} {run_id}"))
        except Exception as e:  # noqa: BLE001  (no model path for that run)
            logger.warning(f"latent_flow: no model directory for run {run_id} ({e!r})")
    return out


def check_trainable(model, cf) -> None:
    """Stage 3: only latent_flow.* trains; stage 4 (decoding in training): the flow is
    frozen and something else (the decoder) trains."""
    base = getattr(model, "module", model)
    cfg = latent_flow_cfg(cf)
    if cfg is None:
        return
    trainable = [n for n, p in base.named_parameters() if p.requires_grad]
    flow_tr = [n for n in trainable if n.startswith("latent_flow.")]
    other_tr = [n for n in trainable if not n.startswith("latent_flow.")]
    if trains_flow(cf):
        if not flow_tr:
            raise ValueError("latent_flow: LossLatentFlow in training but the flow is frozen")
        if other_tr:
            raise ValueError(
                f"latent_flow: flow training with {len(other_tr)} trainable parameters "
                f"outside latent_flow (e.g. {other_tr[:5]}); Z_hat would move under the flow. "
                "Freeze them (freeze_modules with freeze_match: path)."
            )
    elif cfg["decode"]["during_training"]:
        if flow_tr:
            raise ValueError(
                "latent_flow: decode.during_training with a trainable flow: the members are "
                "sampled without gradient, the flow would not train; freeze it"
            )
        if not other_tr:
            raise ValueError("latent_flow: decode.during_training but nothing trains")


def check_loaded(model, cf, init_from_report: dict | None) -> None:
    """
    With init_from: the frozen pretrained parts the flow relies on must come from a
    checkpoint (a frozen, freshly initialised part would stay random forever).
    """
    cfg = latent_flow_cfg(cf)
    if cfg is None or init_from_report is None:
        return
    base = getattr(model, "module", model)
    loaded = set(init_from_report.get("loaded", {}))
    streams = cf.get("streams", None) or {}
    teacher_only = {
        str(s)
        for s, si in streams.items()
        if (si or {}).get("ssl_view", "both") == "teacher" or (si or {}).get("diagnostic", False)
    }
    required = ["encoder."]
    if trains_flow(cf):
        required += ["latent_heads.JEPA.", "latent_pre_norm", "deep_ssl_fusion."]
    if cfg["decode"]["during_training"] or not trains_flow(cf):
        required += ["latent_flow."]
    decoded = []
    if base.latent_decoder is None and cfg["decode"]["enabled"]:
        decoded = [s for s in (base.pred_heads or {}).keys()]
        for s in decoded:
            required += [
                f"embed_target_coords.{s}.",
                f"target_token_engines.{s}.",
                f"pred_heads.{s}.",
            ]
    missing = []
    for n, _p in base.named_parameters():
        if not any(n.startswith(r) for r in required):
            continue
        if any(n.startswith(f"encoder.embed_engine.embeds.{s}.") for s in teacher_only):
            continue  # embedder of a stream the student never encodes
        if trains_flow(cf) and n.startswith("latent_flow."):
            continue  # trained here
        if n not in loaded:
            missing.append(n)
    if missing:
        raise ValueError(
            f"latent_flow: {len(missing)} required pretrained parameters were not loaded by "
            f"init_from (e.g. {missing[:8]}); check the include / exclude patterns"
        )


def _cascade(c) -> dict:
    """Cascade config with its defaults (absent / num_cycles 0 = inert)."""
    c = dict(_plain(c) or {})
    if int(c.get("num_cycles", 0) or 0) == 0:
        return {"num_cycles": 0}
    return {k: c.get(k) for k in sorted(c) if k != "zero_init"}


def check_consistency(cf, load_run_config_fn) -> list[str]:
    """
    Stage-2 / stage-3 / stage-4 consistency against the source runs' configs (latent levels,
    deep SSL, JEPA predictor, target_norm; flow architecture). Raises on a mismatch;
    returns notes. load_run_config_fn(run_id) -> config.
    """
    notes = []
    prov = flow_provenance(cf)
    cfg = latent_flow_cfg(cf)

    def jepa_conf(c):
        for v in _losses(c).values():
            if v.get("type", None) == "LossLatentSSLStudentTeacher":
                return dict(_plain(v.loss_fcts.get("JEPA", None) or {}))
        return {}

    keys = ("head", "num_blocks", "num_heads", "intermediate_dim", "residual", "levels")
    runs = [(prov["jepa_run"], "JEPA run")]
    flow_runs = [
        s.get("run_id")
        for s in _init_from_sources(cf)
        if _includes(s, "latent_flow.net.proj_out.weight")
    ]
    runs += [(r, "flow run") for r in flow_runs if r]
    for run_id, what in runs:
        if not run_id:
            continue
        try:
            rc = load_run_config_fn(run_id)
        except Exception as e:  # noqa: BLE001
            raise ValueError(
                f"latent_flow: the config of the {what} {run_id} cannot be read ({e!r}): the "
                "pipeline cannot be checked (model_path / run id?)"
            ) from e
        bad = {}

        def levels(c):
            out = []
            for lv in _plain(c.get("latent_levels", None)) or []:
                dom = dict(lv.get("domain", None) or {})
                out.append(
                    (
                        int(lv.get("level")),
                        dom.get("type"),
                        dom.get("points_file"),
                        int(dom.get("pad_rings", 0) or 0),
                        lv.get("dim_embed"),
                    )
                )
            return sorted(out, key=lambda x: x[0])

        if levels(cf) != levels(rc):
            bad["latent_levels"] = (levels(rc), levels(cf))
        # encoder architecture and normalisation (dropout rates may differ)
        enc_keys = sorted(
            {
                str(k)
                for c in (cf, rc)
                for k in c.keys()
                if str(k).startswith(("ae_", "pe_", "norm_", "qk_norm")) and "dropout" not in str(k)
            }
            | {"num_register_tokens", "num_class_tokens", "mlp_norm_eps", "fe_num_blocks"}
        )
        for k in enc_keys:
            a, b = _plain(cf.get(k, None)), _plain(rc.get(k, None))
            if a != b:
                bad[k] = (b, a)
        for k in ("latent_cascade", "forecast_cascade"):
            a, b = _cascade(cf.get(k, None)), _cascade(rc.get(k, None))
            if a != b:
                bad[k] = (b, a)
        ds_a = cf.training_config.get("deep_ssl", None) or {}
        ds_b = rc.training_config.get("deep_ssl", None) or {}
        for k, norm in (("enabled", bool), ("final_identity", bool), ("tap_after", list)):
            a, b = _plain(ds_a.get(k, None)), _plain(ds_b.get(k, None))
            a, b = norm(a or norm()), norm(b or norm())
            if a != b:
                bad[f"deep_ssl.{k}"] = (b, a)
        mine, theirs = jepa_conf(cf), jepa_conf(rc)
        if what == "JEPA run":
            if str(theirs.get("target_norm", "layernorm")).lower() != "none":
                bad["JEPA.target_norm"] = (theirs.get("target_norm", "layernorm"), "none")
            if mine:
                for k in keys:
                    if _plain(mine.get(k)) != _plain(theirs.get(k)):
                        bad[f"JEPA.{k}"] = (theirs.get(k), mine.get(k))
        if what == "flow run":
            theirs_f = latent_flow_cfg(rc)
            if theirs_f is None:
                # init_from source matching latent_flow.* by a broad pattern ('.*') that has
                # no flow (e.g. the JEPA run in stage 3): not a flow source
                if bad:
                    raise ValueError(
                        f"latent_flow: this run is inconsistent with run {run_id} "
                        f"((source, this run)): {bad}"
                    )
                continue
            for k in ("level", "net", "prediction", "cond_norm", "condition_on_student"):
                if theirs_f.get(k) != cfg.get(k):
                    bad[f"latent_flow.{k}"] = (theirs_f.get(k), cfg.get(k))
        if bad:
            raise ValueError(
                f"latent_flow: this run is inconsistent with the {what} {run_id} "
                f"((source, this run)): {bad}"
            )
        notes.append(f"{what} {run_id}: consistent")
    return notes
