# ruff: noqa: T201
# (C) Copyright 2025 WeatherGenerator contributors.

#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import functools
import logging
import math
import typing
import warnings

import astropy_healpix as hp
import astropy_healpix.healpy
import numpy as np
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from weathergen.common.config import Config
from weathergen.datasets.batch import ModelBatch
from weathergen.datasets.utils import healpix_verts_rots, r3tos2
from weathergen.model.encoder import EncoderModule
from weathergen.model.forecast_diag import ForecastLatentDiag
from weathergen.model.latent_cascade import LatentCascade
from weathergen.model.stochastic import NeighbourAttention, PointNoise
from weathergen.utils.step_timer import get_step_timer
from weathergen.model.positional_encoding import dec_rope_frame, dec_rope_project
from weathergen.model.engines import (
    BilinearDecoder,
    EnsPredictionHead,
    ForecastingEngine,
    IdentityEngine,
    LatentPredictionHeadIdentity,
    LatentPredictionHeadMLP,
    LatentPredictionHeadTransformer,
    LatentState,
    TargetPredictionEngine,
    TargetPredictionEngineClassic,
)
from weathergen.model.blocks import CrossAttentionBlock, SelfAttentionBlock
from weathergen.model.engines import EfficientBilinear
from weathergen.model.latent_cascade import _CrossAttn, _PairOperator
from weathergen.model.layers import MLP, NamedLinear
from weathergen.model.norms import AdaLayerNorm, AdaLayerNormLayer, RMSNorm
from weathergen.model.utils import get_num_parameters
from weathergen.utils.distributed import is_root
from weathergen.utils.utils import get_dtype, is_stream_forcing
from weathergen.datasets.domain import Domain
from weathergen.datasets.domain_pyramid import build_domain_pyramid

logger = logging.getLogger(__name__)

from weathergen.model.skip_log import log_skip  # noqa: E402

# R3 tail of the target coordinates (tokenizer_utils.NUM_GLOBAL_COORD_CHANNELS)
NUM_GLOBAL_COORD_CHANNELS_POU = 3



def fe_rope_coords(healpix_level: int, active_cells) -> torch.Tensor:
    """Cell-centre coordinates for the forecast engine's 2D RoPE, shape (ncells, 2) = (y, x).

    The rotary code uses angular frequencies from 1 down to 1e-4 per unit of position. With
    positions in radians, neighbouring cells (~0.004 rad apart at level 8) would differ by a
    rotation of ~0.2 degree and be indistinguishable. Here positions are in units of the cell
    size, so neighbours differ by ~1 rad at the fastest frequency and the slowest still span
    thousands of cells. Longitude is taken relative to the domain centre and wrapped to
    (-pi, pi], so there is no seam at 0E, and scaled by cos(centre latitude) so that east-west
    and north-south distances are comparable (equirectangular projection about the centre).
    """
    verts, _ = healpix_verts_rots(healpix_level, 0.5, 0.5)
    verts = verts[torch.from_numpy(np.asarray(active_cells))].to(torch.float64)
    ll = r3tos2(verts)
    lat, lon = ll[:, 0], ll[:, 1]
    lon_c = torch.atan2(torch.sin(lon).mean(), torch.cos(lon).mean())
    dlon = torch.remainder(lon - lon_c + torch.pi, 2 * torch.pi) - torch.pi
    lat_c = 0.5 * (lat.max() + lat.min())
    cell = math.sqrt(4.0 * math.pi / (12 * 4**healpix_level))  # mean cell size [rad]
    y = (lat - lat_c) / cell
    x = dlon * torch.cos(lat_c) / cell
    return torch.stack([y, x], dim=-1).to(torch.float32)

type StreamName = str


@torch.no_grad()
def _reinit_parameter(modules: dict[str, nn.Module], key: str, done_owners: set) -> bool:
    """
    Initialise ONE parameter (given by its state_dict key) exactly as the module
    constructors would. Returns False if the key does not belong to `modules`.

    Rules (applied to the module that owns the parameter, then overridden by its
    ancestors from the innermost to the outermost, i.e. the same order in which the
    nested constructors run):
      leaf default : nn.Linear / nn.LayerNorm / EfficientBilinear -> reset_parameters();
                     RMSNorm.weight -> 1
      AdaLayerNorm(zero_init=True)   : last aux Linear -> 0        (DiT zero init)
      AdaLayerNormLayer              : modulation Linear -> 0
      Self/CrossAttentionBlock       : all Linear -> xavier, bias 0; their
                                       AdaLayerNormLayer modulation Linear -> 0 again
      ForecastingEngine              : all Linear in fe_blocks -> N(0, 0.001)  (near-identity)
      LatentCascade _PairOperator    : linear down/up projections -> 0
      LatentCascade _CrossAttn       : output projection -> 0
      TargetPredictionEngine         : pos_embed -> 0
      EncoderModule                  : _q_cells_param_dict.<level> -> _build_q_cells(level)
    """
    owner_path, pname = key.rsplit(".", 1) if "." in key else ("", key)
    owner = modules.get(owner_path)
    if owner is None or not hasattr(owner, pname):
        return False
    param = getattr(owner, pname)

    # ---- leaf default (once per owning module) ----
    if owner_path not in done_owners:
        done_owners.add(owner_path)
        if isinstance(owner, nn.Linear | nn.LayerNorm | EfficientBilinear):
            owner.reset_parameters()
        elif isinstance(owner, RMSNorm):
            owner.weight.fill_(1.0)

    # ---- parameters that are not inside a leaf layer ----
    if isinstance(owner, TargetPredictionEngine) and pname == "pos_embed":
        param.zero_()
        return True
    if isinstance(owner, NeighbourAttention) and pname == "slot":
        param.zero_()
        return True
    if owner_path.endswith("_q_cells_param_dict"):
        enc = modules.get(owner_path.rsplit(".", 1)[0] if "." in owner_path else "")
        if isinstance(enc, EncoderModule):
            enc.reinit_q_cells(levels=[int(pname)])
            return True

    # ---- context overrides, innermost ancestor first, outermost last ----
    if not isinstance(owner, nn.Linear):
        return True
    parts = owner_path.split(".") if owner_path else []
    ancestors = [".".join(parts[:i]) for i in range(len(parts) - 1, -1, -1)]  # inner -> outer
    for apath in ancestors:
        anc = modules.get(apath)
        if anc is None:
            continue
        if isinstance(anc, AdaLayerNorm):
            if getattr(anc, "zero_init", False) and owner is anc.embed_aux[-1]:
                nn.init.zeros_(owner.weight)
                nn.init.zeros_(owner.bias)
        elif isinstance(anc, AdaLayerNormLayer):
            if owner is anc.adaLN_modulation[-1]:
                nn.init.zeros_(owner.weight)
                nn.init.zeros_(owner.bias)
        elif isinstance(anc, SelfAttentionBlock | CrossAttentionBlock):
            nn.init.xavier_uniform_(owner.weight)
            if owner.bias is not None:
                nn.init.constant_(owner.bias, 0)
            if anc.with_adanorm:
                for blk_name in ("mhsa_block", "cross_attn_block", "mlp_block"):
                    blk = getattr(anc, blk_name, None)
                    if isinstance(blk, AdaLayerNormLayer) and owner is blk.adaLN_modulation[-1]:
                        nn.init.zeros_(owner.weight)
                        nn.init.zeros_(owner.bias)
        elif isinstance(anc, ForecastingEngine):
            if owner_path.startswith(apath + ".fe_blocks." if apath else "fe_blocks."):
                if anc.cf.get("fe_init", "near_identity") == "default":
                    # PyTorch default Linear init (as ecmwf/develop ends up with under FSDP)
                    owner.reset_parameters()
                else:
                    nn.init.normal_(owner.weight, mean=0, std=0.001)
                    if owner.bias is not None:
                        nn.init.normal_(owner.bias, mean=0, std=0.001)
        elif isinstance(anc, _PairOperator):
            if anc.kind == "linear" and (owner is anc.down_proj or owner is anc.up_proj):
                nn.init.zeros_(owner.weight)
        elif isinstance(anc, _CrossAttn):
            if owner is anc.o_proj:
                nn.init.zeros_(owner.weight)
        elif isinstance(anc, PointNoise):
            if owner is anc.lin2:
                nn.init.zeros_(owner.weight)
                if owner.bias is not None:
                    nn.init.zeros_(owner.bias)
    return True


@torch.no_grad()
def reinit_parameters(root: nn.Module) -> None:
    """
    Re-create the initialisation the module constructors apply, for every parameter in
    `root` (rules: see _reinit_parameter).

    Needed when a model is built on the `meta` device (the FSDP path in
    init_model_and_shard): the constructors' initialisation then only ever existed on
    `meta`, and to_empty() allocates UNINITIALISED storage (zeros or garbage). Resetting
    only nn.Linear / nn.LayerNorm, as before, left several parameters uninitialised and
    overwrote the special initialisations with the default Linear init.

    All operations are in-place torch.nn.init / fill / copy calls, which also work on
    FSDP2 DTensor parameters.
    """
    modules = dict(root.named_modules())
    done: set = set()
    for key, _ in root.named_parameters():
        _reinit_parameter(modules, key, done)


@torch.no_grad()
def reinit_missing_parameters(model: nn.Module, missing_keys) -> None:
    """
    Initialise only the parameters in `missing_keys` (state_dict keys of `model` that
    were not in the loaded checkpoint), using the same constructor-equivalent rules as
    reinit_parameters(). Parameters loaded from the checkpoint are not touched.

    Typical case: continuing a forecast run from an autoencoder checkpoint trained with
    fe_num_blocks=0. The forecast engine's weights are then all missing and get the
    near-identity N(0, 0.001) init, which a per-Linear reset_parameters() would lose.
    """
    # remove_duplicate=False: aliased modules (e.g. forecast_engine ->
    # _forecast_per_level[<finest>]) appear in missing_keys under both names
    modules = dict(model.named_modules(remove_duplicate=False))
    done: set = set()
    done_params: set = set()
    for key in sorted(missing_keys):
        owner_path, pname = key.rsplit(".", 1) if "." in key else ("", key)
        owner = modules.get(owner_path)
        param = getattr(owner, pname, None) if owner is not None else None
        if param is not None and id(param) in done_params:
            continue  # same tensor already initialised under its other name
        if not _reinit_parameter(modules, key, done):
            logger.warning(f"reinit_missing_parameters: no parameter for missing key {key}")
        elif param is not None:
            done_params.add(id(param))


class ModelOutput:
    """
    Representation of model output
    """

    physical: list[dict[StreamName, torch.Tensor]]
    latent: list[dict[str, torch.Tensor | LatentState]]

    def __init__(self, len_output: int) -> None:
        self.physical = [{} for _ in range(len_output)]
        self.latent = [{} for _ in range(len_output)]

    def add_physical_prediction(
        self, fstep: int, stream_name: StreamName, pred: torch.Tensor
    ) -> None:
        self.physical[fstep][stream_name] = pred

    def add_latent_prediction(self, fstep: int, latent_name: str, pred: torch.Tensor) -> None:
        self.latent[fstep][latent_name] = pred

    def get_physical_prediction(
        self, fstep: int, stream_name: StreamName | None = None, sample_idx: int | None = None
    ):
        pred = self.physical[fstep]
        if stream_name is not None:
            pred = pred.get(stream_name, None)
            if sample_idx is not None:
                assert sample_idx < len(pred), "Invalid sample index."
                pred = pred[sample_idx]
        return pred

    def get_latent_prediction(self, fstep: int):
        return self.latent[fstep]


class ModelParams(torch.nn.Module):
    """Creation of query and embedding parameters of the model."""

    def __init__(self, cf, level: int | None = None, domain=None) -> None:
        super(ModelParams, self).__init__()

        self.cf = cf

        # Phase 2: build the (single-level) latent domain via the pyramid helper.
        # With no `latent_levels` in config this is bit-identical to
        # Domain.from_config(cf); it introduces the seam that later steps use to
        # add coarse/fine levels without re-plumbing every call site.
        # 3c-1: a ModelParams instance is built FOR ONE LEVEL. With no explicit
        # level/domain it defaults to the pyramid's finest -> byte-identical to
        # before. ModelParamsPyramid passes level+domain explicitly per level.
        self.domain_pyramid = build_domain_pyramid(cf)
        if level is None:
            level = self.domain_pyramid.finest
        if domain is None:
            domain = self.domain_pyramid.domain(level)
        self.healpix_level = level
        self.domain = domain
        self.num_healpix_cells = len(self.domain)
        self.dtype = get_dtype(cf.attention_dtype)

        # Positional embeddings
        self.max_tokens_local_per_cell = cf.get("ae_local_max_tokens_per_cell", 64)
        self.pe_embed = torch.nn.Parameter(
            torch.zeros(self.max_tokens_local_per_cell, cf.ae_local_dim_embed, dtype=self.dtype),
            requires_grad=False,
        )

        pe = torch.zeros(
            self.num_healpix_cells,
            cf.ae_local_num_queries,
            cf.ae_global_dim_embed,
            dtype=self.dtype,
        )
        self.pe_global = torch.nn.Parameter(pe, requires_grad=False)

        # RoPE coordinates
        self.rope_2D = cf.get("rope_2D", False)
        # rope_2D_coords: "radians" (original: lat/lon in radians, attention dtype) or
        # "cell" (same coordinates as fe_rope_2D: cell units, domain-centred, float32).
        self.rope_2D_coords = cf.get("rope_2D_coords", "radians")
        assert self.rope_2D_coords in ("radians", "cell"), (
            f"rope_2D_coords must be 'radians' or 'cell', got {self.rope_2D_coords}"
        )
        rope_dtype = torch.float32 if self.rope_2D_coords == "cell" else self.dtype
        if self.rope_2D:
            self.num_extra_tokens = cf.num_register_tokens + cf.num_class_tokens
            total_tokens = (
                self.num_healpix_cells + self.num_extra_tokens
            ) * cf.ae_local_num_queries
            self.register_buffer(
                "rope_coords",
                torch.zeros(
                    1,
                    total_tokens,
                    2,
                    dtype=rope_dtype,
                ),
            )
            self.register_buffer(
                "rope_cell_coords",
                torch.zeros(
                    self.num_healpix_cells,
                    2,
                    dtype=rope_dtype,
                ),
            )
        else:
            self.rope_coords = None
            self.rope_cell_coords = None

        # RoPE coordinates for the FORECAST ENGINE only (config fe_rope_2D: True), in units of
        # cells, relative to the domain centre (see fe_rope_coords). Kept in float32: in bf16
        # (attention_dtype) a coordinate of ~50 cells would only be resolved to ~0.25 cell.
        self.fe_rope_2D = bool(cf.get("fe_rope_2D", False))
        if self.fe_rope_2D:
            n_extra = cf.num_register_tokens + cf.num_class_tokens
            total_tokens_fe = (self.num_healpix_cells + n_extra) * cf.ae_local_num_queries
            self.register_buffer(
                "rope_coords_fe", torch.zeros(1, total_tokens_fe, 2, dtype=torch.float32)
            )
        else:
            self.rope_coords_fe = None

        # HEALPix neighbours, in compact (domain-local) indexing.
        # Out-of-domain neighbours fall back to self, exactly as healpix-corner
        # cells with no 8th neighbour already do.
        temp = self.domain.neighbours_compact()
        self.hp_nbours = torch.nn.Parameter(
            torch.empty((temp.shape[0], (temp.shape[1] + 1)), dtype=torch.int32),
            requires_grad=False,
        )

        self.q_cells_lens = torch.nn.Parameter(
            torch.ones(self.num_healpix_cells + 1, dtype=torch.int32), requires_grad=False
        )
        self.q_cells_lens.data[0] = 0

    def create(self, cf: Config) -> "ModelParams":
        self.reset_parameters(cf)
        return self

    def reset_parameters(self, cf: Config) -> "ModelParams":
        """Creates positional embedding for each grid point for each stream used after stream
        embedding, positional embedding for all stream assimilated cell-level local embedding,
        initializing queries for local-to-global adapters, HEALPix neighbourhood based parameter
        initializing for target prediction.

        Sinusoidal positional encoding: Harmonic positional encoding based upon sine and cosine for
            both per stream after stream embedding and per cell level for local assimilation.

        HEALPix neighbourhood structure: Determine the neighbors for each cell and initialize each
            with its own cell number as well as the cell numbers of its neighbors. If a cell has
            fewer than eight neighbors, use its own cell number to fill the remaining slots.

        Query len based parameter creation: Calculate parameters for the calculated token length at
            each cell after local assimilation.

        Args:
            cf : Configuration
        """

        # positional encodings

        dim_embed = cf.ae_local_dim_embed
        token_idx_bias = 16
        freq_bias = 8
        self.pe_embed.data.fill_(0.0)
        position = torch.arange(
            token_idx_bias,
            token_idx_bias + self.max_tokens_local_per_cell,
            device=self.pe_embed.device,
        ).unsqueeze(1)
        div = torch.exp(
            torch.arange(freq_bias, freq_bias + dim_embed, 2, device=self.pe_embed.device)
            * -(math.log(self.max_tokens_local_per_cell) / dim_embed),
        )
        self.pe_embed.data[:, 0::2] = torch.sin(position * div[: self.pe_embed[:, 0::2].shape[1]])
        self.pe_embed.data[:, 1::2] = torch.cos(position * div[: self.pe_embed[:, 1::2].shape[1]])

        dim_embed = cf.ae_global_dim_embed

        if self.rope_2D:
            # Precompute per-cell center coordinates (lat, lon in radians) for 2D RoPE.
            # Shape: (num_healpix_cells, ae_local_num_queries, 2)
            verts, _ = healpix_verts_rots(self.healpix_level, 0.5, 0.5)
#            print(f"A verts full: {tuple(verts.shape)}", flush=True)
            # TEMP -- remove after
#            ac = self.domain.active_cells
#            print(f"DOMAIN IN MODELPARAMS: n={len(ac)} range=[{ac.min()},{ac.max()}] "
#                  f"first5={ac[:5].tolist()} is_global={self.domain.is_global}", flush=True)
#            import weathergen.datasets.utils as _u
#            print(f"UTILS FROM: {_u.__file__}", flush=True)
            verts = verts[torch.from_numpy(self.domain.active_cells)]
#            print(f"B verts sub:  {tuple(verts.shape)}", flush=True)
            if self.rope_2D_coords == "cell":
                # same coordinates as fe_rope_2D (cell units, domain-centred, float32)
                coords = fe_rope_coords(self.healpix_level, self.domain.active_cells).to(
                    self.rope_coords.device
                )
            else:
                coords = r3tos2(verts.to(self.rope_coords.device)).to(self.rope_coords.dtype)
                coords[:, 1] = torch.remainder(coords[:, 1], 2 * torch.pi)
#            _lo = torch.rad2deg(coords[:, 1].float())
#            print(f"C coords:     {tuple(coords.shape)} lon=[{_lo.min():.1f}, {_lo.max():.1f}]", flush=True)
            # Per-cell coords for QueryAggregationEngine (no query expansion)
            self.rope_cell_coords.data.copy_(coords)
#            _lo2 = torch.rad2deg(self.rope_cell_coords[:, 1].float())
#            print(f"D buffer:     lon=[{_lo2.min():.1f}, {_lo2.max():.1f}]", flush=True)
            coords = coords.unsqueeze(1).repeat(1, cf.ae_local_num_queries, 1)
            coords_flat = coords.flatten(0, 1).unsqueeze(0)
            offset = self.num_extra_tokens * cf.ae_local_num_queries
            self.rope_coords.data.fill_(0.0)
            self.rope_coords.data[:, offset : offset + coords_flat.shape[1], :].copy_(coords_flat)
#            _c = self.rope_cell_coords.detach().cpu()
#            print(f"ROPE cell: n={_c.shape[0]} lat=[{torch.rad2deg(_c[:,0]).min():.1f}, "
#                  f"{torch.rad2deg(_c[:,0]).max():.1f}] lon=[{torch.rad2deg(_c[:,1]).min():.1f}, "
#                  f"{torch.rad2deg(_c[:,1]).max():.1f}]", flush=True)

        # pe_global: always initialized. RoPE handles relative position in Q/K, but pe_global
        # provides per-cell token identity which is critical for masked cells that have no
        # content from local assimilation. Without it, masked cells are identical and the
        # teacher representation (evaluated without dropout) collapses to low rank.
#        self.pe_global.data.fill_(0.0)
#        xs = 2.0 * np.pi * torch.arange(0, dim_embed, 2, device=self.pe_global.device) / dim_embed
#        self.pe_global.data[..., 0::2] = 0.5 * torch.sin(
#            torch.outer(8 * torch.arange(cf.ae_local_num_queries, device=self.pe_global.device), xs)
#        )
#        self.pe_global.data[..., 0::2] += (
#            torch.sin(
#                torch.outer(torch.arange(self.num_healpix_cells, device=self.pe_global.device), xs)
#            )
#            .unsqueeze(1)
#            .repeat((1, cf.ae_local_num_queries, 1))
#        )
#        self.pe_global.data[..., 1::2] = 0.5 * torch.cos(
#            torch.outer(8 * torch.arange(cf.ae_local_num_queries, device=self.pe_global.device), xs)
#        )
#        self.pe_global.data[..., 1::2] += (
#            torch.cos(
#                torch.outer(torch.arange(self.num_healpix_cells, device=self.pe_global.device), xs)
#            )
#            .unsqueeze(1)
#            .repeat((1, cf.ae_local_num_queries, 1))
#        )
        # pe_global: always initialized. RoPE handles relative position in Q/K, but pe_global
        # provides per-cell token identity which is critical for masked cells that have no
        # content from local assimilation. Without it, masked cells are identical and the
        # teacher representation (evaluated without dropout) collapses to low rank.
        #
        # The encoding is GEOGRAPHIC, not index-based. The previous version used
        # sin(c * xs_k) on the compact cell index c; because active_cells is sorted, c is
        # monotone in the global nested index and hence in the level-5 parent, so the
        # lowest-frequency components (period ~1024 in c) were near-constant within each
        # coarse parent and showed up as visible blocks in the latent. A multi-scale
        # sin/cos encoding of (lat, lon) is continuous across the sphere, has no
        # hierarchical seams, and still gives every cell a distinct code.
        self.pe_global.data.fill_(0.0)
        xs = 2.0 * np.pi * torch.arange(0, dim_embed, 2, device=self.pe_global.device) / dim_embed

        # --- query-identity term (unchanged) -----------------------------------
        # With ae_local_num_queries == 1 this is a constant; kept so that >1 still works.
        self.pe_global.data[..., 0::2] = 0.5 * torch.sin(
            torch.outer(8 * torch.arange(cf.ae_local_num_queries, device=self.pe_global.device), xs)
        )
        self.pe_global.data[..., 1::2] = 0.5 * torch.cos(
            torch.outer(8 * torch.arange(cf.ae_local_num_queries, device=self.pe_global.device), xs)
        )

        # --- geographic cell-identity term -------------------------------------
        # Cell centres in the codebase's convention. r3tos2 returns azimuth wrapped to
        # (-pi, pi] by atan2; remainder() unwraps it to [0, 2pi) so that a domain
        # straddling the wrap is continuous. Recomputed here rather than reused from the
        # rope_2D block above, because pe_global is initialised unconditionally while
        # that block is not.
        pe_verts, _ = healpix_verts_rots(self.healpix_level, 0.5, 0.5)
        pe_verts = pe_verts[torch.from_numpy(self.domain.active_cells)]
        pe_coords = r3tos2(pe_verts.to(self.pe_global.device)).to(torch.float32)
        pe_lat = pe_coords[:, 0]
        pe_lon = torch.remainder(pe_coords[:, 1], 2 * torch.pi)

        # GLOBAL normalisation to [0, 1]: portable across domains, so a checkpoint's PE
        # means the same thing for a regional and a global run. lat in [-pi/2, pi/2],
        # lon in [0, 2pi).
        u_lat = (pe_lat + torch.pi / 2) / torch.pi
        u_lon = pe_lon / (2 * torch.pi)

        # Geometric frequency ladder from 1 cycle per globe up to ~4 cycles per healpix
        # cell, so the finest scale resolves individual cells while the coarsest is
        # smooth over the sphere. dim_embed is split 4 ways: sin/cos x lat/lon.
        n_freq = dim_embed // 4
        cell_frac = (58.6 / (2**self.healpix_level)) / 360.0
        max_freq = 4.0 / cell_frac
        freqs = torch.exp(
            torch.linspace(
                0.0, float(np.log(max_freq)), n_freq, device=self.pe_global.device
            )
        )

        # Longitude wraps: u_lon jumps from ~1 back to 0 at azimuth 2pi -> 0 (geographic
        # +-180 deg). With a non-integer frequency f, sin(2 pi f u) differs on the two
        # sides of the jump, so two neighbouring cells across the dateline get unrelated
        # codes (a seam). Whole-number frequencies make every term periodic over 360 deg,
        # i.e. continuous across the dateline (as in upstream pe_global_latlon, #3082).
        # Opt-in: pe_global is not stored in checkpoints but recomputed at start-up, so
        # changing it would alter continued runs and inference of existing models. It
        # only matters for domains that touch +-180 deg (or global runs). Latitude does
        # not wrap and keeps the original frequencies.
        freqs_lon = freqs
        if cf.get("pe_global_lon_integer_freqs", False):
            freqs_lon = torch.clamp(torch.round(freqs), min=1.0)
        ang_lat = 2 * torch.pi * torch.outer(u_lat, freqs)
        ang_lon = 2 * torch.pi * torch.outer(u_lon, freqs_lon)
        pe_geo = torch.cat(
            [torch.sin(ang_lat), torch.cos(ang_lat), torch.sin(ang_lon), torch.cos(ang_lon)],
            dim=-1,
        )  # (num_healpix_cells, 4 * n_freq)

        assert pe_geo.shape[-1] == dim_embed, (
            f"geographic pe_global width {pe_geo.shape[-1]} != dim_embed {dim_embed}; "
            "ae_global_dim_embed must be divisible by 4."
        )

        self.pe_global.data += (
            pe_geo.to(self.pe_global.dtype).unsqueeze(1).repeat((1, cf.ae_local_num_queries, 1))
        )

        if self.fe_rope_2D:
            c = fe_rope_coords(self.healpix_level, self.domain.active_cells)  # (ncells, 2)
            c = c.to(self.rope_coords_fe.device).unsqueeze(1).repeat(1, cf.ae_local_num_queries, 1)
            offset = (cf.num_register_tokens + cf.num_class_tokens) * cf.ae_local_num_queries
            self.rope_coords_fe.fill_(0.0)
            self.rope_coords_fe[:, offset : offset + c.shape[0] * c.shape[1], :] = c.flatten(0, 1)

        # healpix neighborhood structure (compact indexing, see __init__)
        temp = self.domain.neighbours_compact()
        # nbors *and* self
        self.hp_nbours.data[:, 0] = torch.arange(temp.shape[0], device=self.hp_nbours.device)
        self.hp_nbours.data[:, 1:] = torch.from_numpy(temp).to(self.hp_nbours.device)

        # precompute for varlen attention
        self.q_cells_lens.data.fill_(1)
        self.q_cells_lens.data[0] = 0

        # ensure all params have grad set to False

        return


class ModelParamsPyramid(torch.nn.Module):
    """
    Holds one `ModelParams` per latent level (Step 3c-1).

    Each level's tables (pe_global, rope_coords, hp_nbours, q_cells_lens, ...) are
    sized to that level's Domain. This is the structural seam for multi-resolution
    encoding: the encoder (3c-2) will call `params_for(level)` to run that level's
    stack.

    3c-1 is INERT: this class is defined and unit-tested, but the live model path
    still constructs a single `ModelParams` exactly as before (see model_interface).
    `primary` returns the finest-level ModelParams, which for a single-level config
    is byte-identical to `ModelParams(cf).create(cf)`. 3c-2 will switch the live
    path to a ModelParamsPyramid and select per-level params.
    """

    def __init__(self, cf) -> None:
        super().__init__()
        self.cf = cf
        self.pyramid = build_domain_pyramid(cf)
        self.levels = self.pyramid.levels
        self._primary_level = self.pyramid.finest

        params = {}
        for lvl in self.levels:
            dom = self.pyramid.domain(lvl)
            params[str(lvl)] = ModelParams(cf, level=lvl, domain=dom).create(cf)
        self._params = torch.nn.ModuleDict(params)  # keys are str(level)

    def params_for(self, level: int) -> "ModelParams":
        """The ModelParams tables for a specific level."""
        return self._params[str(level)]

    @property
    def primary(self) -> "ModelParams":
        """The finest-level ModelParams (== single-latent behaviour)."""
        return self._params[str(self._primary_level)]

    def reset_parameters(self, cf) -> None:
        for lvl in self.levels:
            self._params[str(lvl)].reset_parameters(cf)

    def create(self, cf) -> "ModelParamsPyramid":
        return self

    def __getattr__(self, name):
        # nn.Module attrs (_params, cf, pyramid, levels, ...) resolve normally;
        # any other attribute delegates to the finest-level ModelParams so that
        # legacy `model_params.pe_global / .hp_nbours / .rope_coords / .pe_embed`
        # reads keep working unchanged. Coarse-level tables are reached explicitly
        # via params_for(level).
        try:
            return super().__getattr__(name)
        except AttributeError:
            params = super().__getattr__("_params")
            prim = params[str(self.__dict__["_primary_level"])]
            return getattr(prim, name)


class Model(torch.nn.Module):
    """WeatherGenerator model architecture

    WeatherGenerator consists of the following components:

    embeds: embedding networks: Stream specific embedding networks.

    ae_local_blocks: Local assimilation engine: transformer based network to combine different input
        streams per healpix cell.

    ae_adapter: Assimilation engine adapter: Adapter to transform local assimilation engine
        information to the global assimilation engine.

    ae_aggregation_blocks: Query aggregation engine: after the learnable queries are created per
        non-masked healpix cell, this engine combines information from all non-masked cells by
        using dense attention layers.

    ae_global_blocks: Global assimilation engine: Transformer network alternating between local and
        global attention based upon global attention density rate.

    fe_blocks: Forecasting engine: Transformer network using the output of global attention to
        advance the latent representation in time.

    embed_target_coords: Embedding networks for coordinates: Initializes embedding networks tailored
        for metadata embedded target coordinates. The architecture is either a linear layer or a
        multi-layer perceptron, determined by the configuration of the embedding target coordinate
        networks.

    pred_adapter_kv: Prediction adapter: Adapter to transform the global assimilation/forecasting
        engine output to the prediction engine. Uses an MLP if `cf.pred_adapter_kv` is True,
        otherwise it uses an identity function.

    target_token_engines: Prediction engine: Transformer based prediction network that generates
        output corresponding to target coordinates.

    pred_heads: Prediction head: Final layers using target token engines output for mapping target
        coordinates to its physical space.
    """

    def __init__(self, cf: Config, sources_size, targets_num_channels, targets_coords_size):
        """
        Args:
            cf : Configuration with model parameters
            sources_size : List of number of channels for models
            targets_num_channels : List with size of each output sample for coordinates target
                embedding
            targets_coords_size : List with size of each input sample for coordinates target
                embedding
        """
        super(Model, self).__init__()

        self.healpix_level = cf.healpix_level
        # Phase 2: single-level domain via the pyramid helper (see ModelParams).
        self.domain_pyramid = build_domain_pyramid(cf)
        self.num_healpix_cells = len(self.domain_pyramid.domain(self.domain_pyramid.finest))

        self.cf = cf
        self.dtype = get_dtype(self.cf.attention_dtype)
        self.sources_size = sources_size
        self.targets_num_channels = targets_num_channels
        self.targets_coords_size = targets_coords_size

        self.embed_target_coords = None
        self.encoder: EncoderModule | None = None
        self.forecast_engine: ForecastingEngine | IdentityEngine | None = None
        self.pred_heads = None
        self.q_cells: torch.Tensor | None = None
        self.streams: dict[str, typing.Any] = cf.streams
        self.target_token_engines = None

        assert cf.get("forecast", {}).get("att_dense_rate", 1.0) == 1.0, (
            "Local attention not adapted for register tokens"
        )
        self.num_register_tokens = cf.num_register_tokens
        self.latent_heads = None
        self.latent_pre_norm = None
        # auxiliary tokens
        self.class_token_idxs = list(
            range(cf.num_register_tokens, cf.num_register_tokens + cf.num_class_tokens)
        )
        self.register_token_idxs = list(range(cf.num_register_tokens))
        self.aux_token_idxs = list(range(cf.num_register_tokens + cf.num_class_tokens))
        self.num_aux_tokens = cf.num_register_tokens + cf.num_class_tokens

    def _create_latent_pred_head(
        self, global_cfg, name, loss_cfg, use_class_token, use_patch_token
    ):
        if loss_cfg["head"].lower() == "mlp":
            return LatentPredictionHeadMLP(
                name,
                global_cfg.ae_global_dim_embed,
                loss_cfg,
                use_class_token=use_class_token,
                use_patch_token=use_patch_token,
            )
        elif loss_cfg["head"].lower() == "transformer":
            return LatentPredictionHeadTransformer(
                global_cfg,
                name,
                global_cfg.ae_global_dim_embed,
                loss_cfg,
                use_class_token=use_class_token,
                use_patch_token=use_patch_token,
            )
        elif loss_cfg["head"].lower() == "identity":
            return LatentPredictionHeadIdentity()
        else:
            assert False, f"Unknown latent prediction head type {loss_cfg['head']}"

    def create(self) -> "Model":
        """Create each individual module of the model"""
        cf = self.cf

        self.encoder = EncoderModule(
            cf, self.sources_size, self.targets_num_channels, self.targets_coords_size
        )

        mode_cfg = cf.training_config
        if cf.fe_num_blocks > 0:
            # 3c-3c: one forecast engine PER LEVEL (separate weights -- coarse and
            # fine dynamics differ). self.forecast_engine aliases the finest so
            # existing single-level code / FSDP / param logging keep working.
            self._forecast_per_level = torch.nn.ModuleDict()
            for lvl in self.domain_pyramid.levels:
                n_cells_l = len(self.domain_pyramid.domain(lvl))
                self._forecast_per_level[str(lvl)] = ForecastingEngine(cf, mode_cfg, n_cells_l)
            self.forecast_engine = self._forecast_per_level[str(self.domain_pyramid.finest)]
        else:
            self._forecast_per_level = None
            self.forecast_engine = IdentityEngine()

        # 3c-3c: SECOND, independent latent cascade applied after each forecast
        # step (couples levels at every lead time). Own weights, own config.
        _fc_cfg = cf.get("forecast_cascade", {}) if hasattr(cf, "get") else {}
        self.forecast_cascade = LatentCascade(
            self.domain_pyramid,
            dim=cf.ae_global_dim_embed,
            num_queries=cf.ae_local_num_queries,
            num_aux=(cf.num_register_tokens + cf.num_class_tokens),
            num_cycles=_fc_cfg.get("num_cycles", 0),
            operator=_fc_cfg.get("operator", "none"),
            num_heads=_fc_cfg.get("num_heads", 8),
            down_ring=_fc_cfg.get("down_ring", False),
            down_rope=_fc_cfg.get("down_rope", False),
            down_rope_wavelengths=_fc_cfg.get("down_rope_wavelengths", [0.25, 8.0]),
            down_sigma=_fc_cfg.get("down_sigma", 0.0),
            up_rope=_fc_cfg.get("up_rope", False),
            up_rope_wavelengths=_fc_cfg.get("up_rope_wavelengths", [0.25, 4.0]),
        )

        # stochastic latent (ensemble members from noise); not built when disabled
        from weathergen.model.stochastic import LatentNoise, stochastic_enabled

        self.latent_noise = (
            LatentNoise(cf, self.domain_pyramid.finest) if stochastic_enabled(cf) else None
        )

        # embed coordinates yielding one query token for each target token
        dropout_rate = cf.embed_dropout_rate
        self.embed_target_coords = torch.nn.ModuleDict()
        self.target_token_engines = torch.nn.ModuleDict()
        self.pred_heads = torch.nn.ModuleDict()

        # determine stream names once so downstream components use consistent keys
        loss_terms = [
            v.type for _, v in cf.training_config.losses.items() if v.get("enabled", True)
        ]
        if cf.validation_config.get("losses"):
            loss_terms += [
                v.type for _, v in cf.validation_config.losses.items() if v.get("enabled", True)
            ]

        if "LossPhysical" in loss_terms:
            for i_stream, (stream_name, si) in enumerate(self.streams.items()):
                # skip decoder if channels are empty
                if is_stream_forcing(si):
                    continue

                # skip for the moment to ensure target embedding and tte exist (ordering of
                # cf.streams is random)
                if si.get("pred_spatial_shared") is None:
                    # extract and setup relevant parameters
                    etc = si["embed_target_coords"]
                    tr = si["target_readout"]
                    num_layers = tr["num_layers"]
                    tr_mlp_hidden_factor = (
                        tr["mlp_hidden_factor"] if "mlp_hidden_factor" in tr else 2
                    )
                    tr_dim_head_proj = tr["dim_head_proj"] if "dim_head_proj" in tr else None
                    softcap = tr["softcap"] if "softcap" in tr else 0.0

                    dims_embed = [
                        si["embed_target_coords"]["dim_embed"] for _ in range(num_layers + 1)
                    ]

                    if is_root():
                        logger.info("{} :: coord embed: :: {}".format(si["name"], dims_embed))

                    dim_coord_in = self.targets_coords_size[i_stream]

                    # embedding network for coordinates
                    if etc["net"] == "linear":
                        self.embed_target_coords[stream_name] = NamedLinear(
                            f"embed_target_coords_{stream_name}",
                            in_features=dim_coord_in,
                            out_features=dims_embed[0],
                            bias=False,
                        )
                    elif etc["net"] == "mlp":
                        self.embed_target_coords[stream_name] = MLP(
                            dim_coord_in,
                            dims_embed[0],
                            hidden_factor=8,
                            with_residual=False,
                            dropout_rate=dropout_rate,
                            norm_eps=self.cf.mlp_norm_eps,
                            name=f"embed_target_coords_{stream_name}",
                        )
                    else:
                        assert False

                    if cf.decoder_type == "Linear":
                        tte = BilinearDecoder(
                            stream_name,
                            dims_embed[0],
                            cf.ae_global_dim_embed,
                            self.targets_num_channels[i_stream],
                        )
                    else:
                        # target prediction engines
                        # By default, decoder_type == "PerceiverIOCoordConditioning"
                        # routes to TargetPredictionEngineClassic; any other
                        # decoder_type routes to TargetPredictionEngine (which
                        # dispatches internally on decoder_type).
                        # Setting use_target_prediction_engine: true in the config
                        # forces TargetPredictionEngine also for
                        # PerceiverIOCoordConditioning (OriginalPredictionBlock path).
                        use_tpe = cf.get("use_target_prediction_engine", False)
                        tte_version = (
                            TargetPredictionEngine
                            if (cf.decoder_type != "PerceiverIOCoordConditioning" or use_tpe)
                            else TargetPredictionEngineClassic
                        )
                        if is_root():
                            logger.info(
                                f"{stream_name}: target readout engine = "
                                f"{tte_version.__name__} (decoder_type={cf.decoder_type})"
                            )
                        tte = tte_version(
                            cf,
                            dims_embed,
                            dim_coord_in,
                            tr_dim_head_proj,
                            tr_mlp_hidden_factor,
                            softcap,
                            stream_config=si,
                        )

                    self.target_token_engines[stream_name] = tte

                    # ensemble prediction heads to provide probabilistic prediction
                    final_activation = si["pred_head"].get("final_activation", "Identity")
                    if is_root():
                        logger.debug(
                            f"{final_activation} activation of pred head of {si['name']} stream"
                        )
                    self.pred_heads[stream_name] = EnsPredictionHead(
                        dims_embed[-1],
                        self.targets_num_channels[i_stream],
                        si["pred_head"]["num_layers"],
                        si["pred_head"]["ens_size"],
                        norm_type=cf.norm_type,
                        final_activation=final_activation,
                        stream_name=stream_name,
                    )

            # iterate again to setup shared spatial pred heads if specified in config
            for i_stream, (stream_name, si) in enumerate(self.streams.items()):
                # skip decoder if channels are empty
                if is_stream_forcing(si):
                    continue

                pred_spatial_shared = si.get("pred_spatial_shared")
                if pred_spatial_shared is not None:
                    if pred_spatial_shared not in self.streams.keys():
                        msg = f"Stream {stream_name} has pred_spatial_shared={pred_spatial_shared}"
                        msg += " but no stream with that name found."
                        raise ValueError(msg)
                    if pred_spatial_shared == stream_name:
                        msg = f"Stream {stream_name} has pred_spatial_shared={pred_spatial_shared}"
                        msg += "but cannot share with itself."
                        raise ValueError(msg)
                    logger.debug(
                        f"{stream_name} shares spatial prediction head with {pred_spatial_shared}."
                    )

                    self.embed_target_coords[stream_name] = self.embed_target_coords[
                        pred_spatial_shared
                    ]
                    self.target_token_engines[stream_name] = self.target_token_engines[
                        pred_spatial_shared
                    ]

                    assert pred_spatial_shared in self.streams.keys()
                    si_other = self.streams[pred_spatial_shared]
                    dims_embed = [
                        si_other["embed_target_coords"]["dim_embed"] for _ in range(num_layers + 1)
                    ]

                    # ensemble prediction heads to provide probabilistic prediction
                    final_activation = si["pred_head"].get("final_activation", "Identity")
                    if is_root():
                        logger.debug(
                            f"{final_activation} activation of pred head of {si['name']} stream"
                        )
                    self.pred_heads[stream_name] = EnsPredictionHead(
                        dims_embed[-1],
                        self.targets_num_channels[i_stream],
                        si["pred_head"]["num_layers"],
                        si["pred_head"]["ens_size"],
                        norm_type=cf.norm_type,
                        final_activation=final_activation,
                        stream_name=stream_name,
                    )

        # point noise (stochastic.point_noise): needs the query width of the listed streams
        _ln = getattr(self, "latent_noise", None)
        if _ln is not None and _ln.point_noise_cfg is not None:
            _pn_streams = [str(v) for v in _ln.point_noise_cfg.get("streams", ["CARRA2"])]
            _dims = {
                int(self.streams[sn]["embed_target_coords"]["dim_embed"])
                for sn in _pn_streams if sn in self.streams
            }
            assert len(_dims) == 1, (
                f"stochastic.point_noise: streams {_pn_streams} must exist and share the query "
                f"width (found {_dims})"
            )
            _ln.build_point_noise(_dims.pop())

        # Latent heads for losses
        self.latent_heads = nn.ModuleDict()
        self.latent_pre_norm = nn.LayerNorm(cf.ae_global_dim_embed)

        ssl_losses_cfgs = [
            v
            for _, v in cf.training_config.losses.items()
            if v.type == "LossLatentSSLStudentTeacher" and v.get("enabled", True)
        ]

        # TODO: support multiple LossLatentSSLStudentTeacher terms
        assert len(ssl_losses_cfgs) <= 1, "To be implemented."
        for ssl_target_losses in ssl_losses_cfgs:
            self.latent_pre_norm = nn.LayerNorm(cf.ae_global_dim_embed)
            for loss, loss_conf in ssl_target_losses.loss_fcts.items():
                if loss == "iBOT":
                    self.latent_heads[loss] = self._create_latent_pred_head(
                        cf,
                        f"{loss}-head",
                        loss_conf,
                        use_class_token=True,
                        use_patch_token=True,
                    )
                elif loss == "JEPA":
                    self.latent_heads[loss] = self._create_latent_pred_head(
                        cf,
                        f"{loss}-head",
                        loss_conf,
                        use_class_token=False,
                        use_patch_token=True,
                    )
                elif loss == "DINO":
                    self.latent_heads[loss] = self._create_latent_pred_head(
                        cf,
                        f"{loss}-head",
                        loss_conf,
                        use_class_token=True,
                        use_patch_token=False,
                    )

        return self

    def reset_parameters(self):
        """
        Initialise all parameters as the constructors do. Called by init_model_and_shard
        after a meta-device (FSDP) construction; see reinit_parameters().
        """
        reinit_parameters(self)

    def print_num_parameters(self) -> None:
        """Print number of parameters for entire model and each module used to build the model"""

        num_params_embed = [
            get_num_parameters(self.encoder.embed_engine.embeds[name])
            for name in self.streams.keys()
        ]
        num_params_total = get_num_parameters(self)
        num_params_ae_local = get_num_parameters(self.encoder.ae_local_engine.ae_local_blocks)
        num_params_ae_global = get_num_parameters(self.encoder.ae_global_engine.ae_global_blocks)

        num_params_q_cells = (
            np.prod(self.encoder.q_cells.shape) if self.encoder.q_cells.requires_grad else 0
        )
        num_params_ae_adapter = get_num_parameters(self.encoder.ae_local_global_engine)

        num_params_ae_aggregation = get_num_parameters(
            self.encoder.ae_aggregation_engine.ae_aggregation_blocks
        )

        num_params_latent_heads = get_num_parameters(self.latent_heads)
        num_params_latent_heads += get_num_parameters(self.latent_pre_norm)

        num_params_fe = get_num_parameters(self.forecast_engine.fe_blocks)

        mdict = self.embed_target_coords
        num_params_embed_tcs = [
            get_num_parameters(mdict[name]) if mdict and name in mdict else 0
            for name in self.streams.keys()
        ]
        mdict = self.target_token_engines
        num_params_tte = [
            get_num_parameters(mdict[name]) if mdict and name in mdict else 0
            for name in self.streams.keys()
        ]
        mdict = self.pred_heads
        num_params_preds = [
            get_num_parameters(mdict[name]) if mdict and name in mdict else 0
            for name in self.streams.keys()
        ]

        print("-----------------")
        print(f"Total number of trainable parameters: {num_params_total:,}")
        print("Number of parameters:")
        print("  Embedding networks:")
        [
            print("    {} : {:,}".format(si["name"], np))
            for si, np in zip(self.streams.values(), num_params_embed, strict=False)
        ]
        print(f" Local assimilation engine: {num_params_ae_local:,}")
        print(f" Local-global adapter: {num_params_ae_adapter:,}")
        print(f" Learnable queries: {num_params_q_cells:,}")
        print(f" Query Aggregation engine: {num_params_ae_aggregation:,}")
        print(f" Global assimilation engine: {num_params_ae_global:,}")
        print(f" Latent prediction heads and pre-norm: {num_params_latent_heads:,}")
        print(f" Forecast engine: {num_params_fe:,}")
        if getattr(self, "latent_noise", None) is not None:
            n_noise = sum(p.numel() for p in self.latent_noise.parameters() if p.requires_grad)
            print(f" Stochastic latent (noise blocks): {n_noise:,}")
            if getattr(self.latent_noise, "point_noise", None) is not None:
                n_pn = sum(p.numel() for p in self.latent_noise.point_noise.parameters())
                print(f"   of which point noise: {n_pn:,}")
        print(" coordinate embedding, prediction networks and prediction heads:")
        zps = zip(
            self.streams.keys(),
            num_params_embed_tcs,
            num_params_tte,
            num_params_preds,
            strict=False,
        )
        for stream_name, np0, np1, np2 in zps:
            print(f"   {stream_name} : {np0:,} / {np1:,} / {np2:,}")
        print("-----------------")

    def tokens_to_latent_state(self, tokens_post_norm, tokens) -> LatentState:
        """
        Extract separate parts from global latent space representation and store in LatentState
        """
        toks_pn = tokens_post_norm
        return LatentState(
            register_tokens=toks_pn[:, self.register_token_idxs] if toks_pn is not None else None,
            class_token=toks_pn[:, self.class_token_idxs] if tokens_post_norm is not None else None,
            patch_tokens=toks_pn[:, self.num_aux_tokens :] if toks_pn is not None else None,
            z_pre_norm=tokens,
        )

    # ---------------------------------------------------------------- POU blend
    @staticmethod
    def _pou_tables_compute(
        healpix_level: int, active_cells: np.ndarray
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Candidate table for the partition-of-unity readout blend, for the ACTIVE
        cells of one domain (global NESTED indices, in compact order).

        Returns (both in GLOBAL nested indexing; rows are in COMPACT cell order)
        -------
        cand : torch.LongTensor (num_active, K)
            Column 0..8: the 1-ring of each cell (self first, then
            hp.neighbours order -- the same order as ModelParams.hp_nbours).
            Columns 9..: extra pixels that the HEALPix bilinear interpolation
            scheme can select for points inside the cell but that lie outside
            the 1-ring (only near polar / base-cell seams; at most 2 per cell,
            found by dense subsampling). Unused columns are padded with the cell
            itself (they receive zero weight).
        pools : torch.LongTensor (K, num_active, 9)
            pools[k, c] = the 1-ring of cand[c, k], i.e. the KV cell pool used
            when the readout is evaluated "as seen from" candidate k of cell c.

        Only the active cells are subsampled, so the cost scales with the domain
        rather than the sphere (the global version needed 12*4**hl*64 sub-points:
        ~50M at hl8).
        """
        import astropy.units as _u
        from astropy.coordinates import Latitude as _Lat
        from astropy.coordinates import Longitude as _Lon
        from astropy_healpix import bilinear_interpolation_weights as _bil

        hl = healpix_level
        nside = 2**hl
        active = np.asarray(active_cells, dtype=np.int64)
        n = len(active)

        def _ring(cells: np.ndarray) -> np.ndarray:
            """(len(cells), 9): self + 8 neighbours; missing (-1) -> self."""
            with warnings.catch_warnings(action="ignore"):
                nb = hp.neighbours(cells, nside, order="nested").transpose().astype(np.int64)
            nb = np.where(nb < 0, cells[:, None], nb)
            return np.hstack([cells[:, None], nb])

        ring1 = _ring(active)  # (n, 9)

        # dense subsampling of every active cell: its 4**sub NESTED children at
        # level hl+sub (the containing cell is then exactly child // 4**sub)
        sub = 3
        n_child = 4**sub
        child = (active[:, None] * n_child + np.arange(n_child)[None, :]).reshape(-1)
        containing = np.repeat(np.arange(n), n_child)  # compact index of parent
        lons, lats = hp.healpix_to_lonlat(child, 2 ** (hl + sub), dx=0.5, dy=0.5, order="nested")
        idx4, _ = _bil(
            _Lon(lons.rad, unit=_u.rad), _Lat(lats.rad, unit=_u.rad), nside=nside, order="nested"
        )
        idx4 = idx4.T.astype(np.int64)  # (num_children, 4)

        max_extra = 2
        cand = np.concatenate(
            [ring1, np.repeat(active.reshape(-1, 1), max_extra, axis=1)], axis=1
        )  # (n, 9 + max_extra), padded with self
        n_extra = np.zeros(n, dtype=np.int64)
        in_ring = (idx4[:, :, None] == ring1[containing][:, None, :]).any(-1)  # (children, 4)
        sel = ~in_ring.all(-1)
        for c, pix in zip(containing[sel], idx4[sel], strict=True):
            for p in pix:
                if p not in cand[c, : 9 + n_extra[c]] and n_extra[c] < max_extra:
                    cand[c, 9 + n_extra[c]] = p
                    n_extra[c] += 1

        K = cand.shape[1]
        pools = _ring(cand.T.reshape(-1)).reshape(K, n, 9)  # ring of every candidate
        return torch.from_numpy(cand), torch.from_numpy(pools)

    def _pou_tables(self, domain) -> tuple[torch.Tensor, torch.Tensor]:
        """Cached per (level, active cell set) wrapper of _pou_tables_compute."""
        cache = self.__dict__.setdefault("_pou_tables_cache", {})
        key = (domain.healpix_level, len(domain), hash(domain.active_cells.tobytes()))
        if key not in cache:
            cache[key] = self._pou_tables_compute(domain.healpix_level, domain.active_cells)
        return cache[key]

    @torch.no_grad()
    def _cell_pattern_diag(self, stream_name, pred, t_coords, tcs_lens, nbins: int = 8,
                           domain=None):
        """
        Diagnostic (config cell_pattern_diag: true, evaluation only): grid imprint of the
        healpix cells on the prediction. Per channel, with d = prediction - cell mean:

          planar   fraction of the within-cell variance explained by a plane fitted to
                   EACH cell (its own tilt). High values = the field inside a cell is
                   almost flat/linear ("faceting": structure only between cells).
          pattern  after removing each cell's plane: fraction of the remaining variance
                   that is a FIXED function of the position inside the cell (same in every
                   cell). Removing the plane first makes this insensitive to large-scale
                   gradients (e.g. z_500 decreasing polewards in every cell).
          edge     mean squared residual in the outer third of the cell (by distance from
                   the cell centre) divided by that in the inner third. Residuals of a
                   plane fit grow outwards for any curved field, so compare with the
                   autoencoder: a clearly larger ratio = extra structure at the cell edges.

          regional as `pattern`, but measured separately inside each coarser healpix cell
                   (config cell_pattern_region_level, default 5 = groups of 64 level-8
                   cells) and then averaged. Sees patterns whose sign/strength changes
                   from region to region (they cancel in `pattern`). Uses the average
                   product between DIFFERENT cells of a group, so unrelated cell-to-cell
                   variability does not count; small negative values are noise.

        Compare a forecast with the autoencoder (control) channel by channel.
        Prints [cellpat] lines.
        """
        x = pred.float().mean(0)                                   # (N, C) ensemble mean
        N, C = x.shape
        dev = x.device
        ncell = tcs_lens.numel() - 1
        cell = torch.repeat_interleave(torch.arange(ncell, device=dev), tcs_lens[1:].to(dev).long())
        if cell.numel() != N:
            return
        ones = torch.ones(N, device=dev)

        def cmean(v):                                               # per-cell mean, gathered
            sm = torch.zeros(ncell, *v.shape[1:], device=dev).index_add_(0, cell, v)
            return (sm / cnt.clamp(min=1).view(-1, *[1] * (v.dim() - 1)))[cell]

        cnt = torch.zeros(ncell, device=dev).index_add_(0, cell, ones)
        d = x - cmean(x)                                            # within-cell deviation
        # position inside the cell: tangent-plane offsets w.r.t. the centre vertex
        # (local block = channels [-102:-3]; centre vertex iv=4 -> zi=60..62, use y and z)
        yz = t_coords[:, -102:-3].float()[:, 61:63]
        yzc = yz - cmean(yz)
        yc, zc = yzc[:, 0:1], yzc[:, 1:2]
        # per-cell least-squares plane d ~ a*yc + b*zc (2x2 normal equations per cell)
        def csum(v):
            return torch.zeros(ncell, v.shape[1], device=dev).index_add_(0, cell, v)
        syy, szz, syz = csum(yc * yc), csum(zc * zc), csum(yc * zc)          # (ncell, 1)
        syd, szd = csum(yc * d), csum(zc * d)                                 # (ncell, C)
        det = syy * szz - syz * syz
        ok_cell = (cnt >= 12) & (det.squeeze(1) > 1e-12)
        det = torch.where(det.abs() > 1e-12, det, torch.ones_like(det))
        a = (szz * syd - syz * szd) / det
        b = (syy * szd - syz * syd) / det
        r = d - a[cell] * yc - b[cell] * zc                                   # residual
        ok = ok_cell[cell]
        if ok.sum() < 1000:
            return
        cell_ok = cell[ok]
        d, r, yzc, yz_ok = d[ok], r[ok], yzc[ok], yz[ok]
        n_ok = d.shape[0]
        var_d = (d**2).mean(0).clamp(min=1e-20)
        var_r = (r**2).mean(0).clamp(min=1e-20)
        planar = 1.0 - var_r / var_d
        # fixed in-cell pattern of the residual
        sub = yz_ok[torch.randperm(n_ok, device=dev)[: min(n_ok, 200000)]]
        qs = torch.linspace(0, 1, nbins + 1, device=dev)[1:-1]
        ey, ez = torch.quantile(sub[:, 0], qs), torch.quantile(sub[:, 1], qs)
        bidx = torch.bucketize(yz_ok[:, 0].contiguous(), ey) * nbins + torch.bucketize(
            yz_ok[:, 1].contiguous(), ez
        )
        nb = nbins * nbins
        bcnt = torch.zeros(nb, device=dev).index_add_(0, bidx, torch.ones(n_ok, device=dev))
        M = torch.zeros(nb, C, device=dev).index_add_(0, bidx, r) / bcnt.clamp(min=1).unsqueeze(1)
        pattern = (M**2 * bcnt.unsqueeze(1)).sum(0) / n_ok / var_r
        # the same inside each coarser cell (pairs of different cells of a region)
        regional = None
        rl = int(self.cf.get("cell_pattern_region_level", 5))
        if domain is not None and 0 <= rl < int(domain.healpix_level) and ncell % len(domain) == 0:
            nc = len(domain)
            par = torch.as_tensor(
                np.asarray(domain.active_cells, dtype=np.int64) >> (2 * (int(domain.healpix_level) - rl))
            )
            _, rinv = torch.unique(par, return_inverse=True)
            nreg1 = int(rinv.max()) + 1
            rinv = rinv.to(dev)
            cidx = torch.arange(ncell, device=dev)
            reg_of_cell = rinv[cidx % nc] + (cidx // nc) * nreg1          # regions per sample
            nreg = nreg1 * (ncell // nc)
            cb = cell_ok * nb + bidx
            rb_of_cb = (reg_of_cell.unsqueeze(1) * nb
                        + torch.arange(nb, device=dev).unsqueeze(0)).reshape(-1)
            n_cb = torch.zeros(ncell * nb, device=dev).index_add_(0, cb, torch.ones(n_ok, device=dev))
            n_rb = torch.zeros(nreg * nb, device=dev).index_add_(0, rb_of_cb, n_cb)
            n2_rb = torch.zeros(nreg * nb, device=dev).index_add_(0, rb_of_cb, n_cb**2)
            cells_in_reg = torch.zeros(nreg, device=dev).index_add_(
                0, reg_of_cell, ok_cell.float()
            ).repeat_interleave(nb)
            pairs = n_rb**2 - n2_rb
            use = (pairs > 0.5) & (cells_in_reg >= 8)
            wgt = n_rb * use.float()
            wgt = (wgt / wgt.sum().clamp(min=1.0)).unsqueeze(1)
            pairs = torch.where(use, pairs, torch.ones_like(pairs)).unsqueeze(1)
            s_cb = torch.zeros(ncell * nb, C, device=dev).index_add_(0, cb, r)
            S_rb = torch.zeros(nreg * nb, C, device=dev).index_add_(0, rb_of_cb, s_cb)
            Q_rb = torch.zeros(nreg * nb, C, device=dev).index_add_(0, rb_of_cb, s_cb**2)
            regional = (((S_rb**2 - Q_rb) / pairs) * wgt).sum(0) / var_r
        # residual energy near the cell edge vs near the cell centre
        rho = yzc.norm(dim=1)
        q1, q2 = torch.quantile(rho[torch.randperm(n_ok, device=dev)[: min(n_ok, 200000)]],
                                torch.tensor([1 / 3, 2 / 3], device=dev))
        edge = (r[rho >= q2] ** 2).mean(0) / (r[rho <= q1] ** 2).mean(0).clamp(min=1e-20)
        calls = self.__dict__.setdefault("_cellpat_calls", {})
        calls[stream_name] = calls.get(stream_name, 0) + 1
        if is_root() and (calls[stream_name] <= 4 or calls[stream_name] % 16 == 0):
            fmt = lambda v: " ".join(f"{t:.3f}" for t in v.tolist())  # noqa: E731
            print(
                f"[cellpat] {stream_name} planar=[{fmt(planar)}] | pattern=[{fmt(pattern)}] | "
                f"edge=[{fmt(edge)}]"
                + ("" if regional is None else f" | regional=[{fmt(regional)}]"),
                flush=True,
            )

    def _lcoords_off(self) -> bool:
        """True if the 99 cell-relative target-coordinate channels are zeroed
        (config decoder_cell_coords: false, or env WEATHERGEN_ABLATE_CELL_COORDS=1)."""
        from weathergen.datasets.tokenizer_utils import _ABLATE_CELL_COORDS

        return _ABLATE_CELL_COORDS or not bool(self.cf.get("decoder_cell_coords", True))

    def _dec_rope_tables(self, base_lvl: int, coarse_lvls, model_params) -> dict:
        """
        Static tables for the decoder's 2D RoPE (config decoder_rope_2D), cached.

        base_lvl: level whose cells are the stream's target cells (its 1-ring is read first).
        coarse_lvls: further (coarser) levels whose parent 1-ring is appended, in that order.

        Returns dict:
          frame     map frame (dec_rope_frame) of the base-level domain; units = base cells
          xy        (n, 2) map position of every base cell centre
          kv        (n, ring_total, 2) map positions of the latent cells in the KV pool of
                    base cell i, in the SAME order as the tokens: 9 * nq entries of the fine
                    1-ring (hp_nbours of the base level), then 9 per coarse level (1-ring of
                    the parent of i). Missing neighbours follow the hp_nbours convention
                    (replaced by the ring's centre cell); a missing parent (its tokens are
                    zeroed) gets the position of cell i itself.
        All positions are in ONE frame, so point - cell offsets are comparable across levels.
        """
        cache = self.__dict__.setdefault("_dec_rope_cache", {})
        key = (int(base_lvl), tuple(int(l) for l in coarse_lvls))
        if key not in cache:
            def _mp(lvl):
                return (model_params.params_for(lvl) if hasattr(model_params, "params_for")
                        else model_params)

            dom = self.domain_pyramid.domain(base_lvl)
            frame = dec_rope_frame(base_lvl, dom.active_cells)

            def _centres(lvl):
                d = self.domain_pyramid.domain(lvl)
                verts, _ = healpix_verts_rots(lvl, 0.5, 0.5)
                return dec_rope_project(verts[torch.from_numpy(np.asarray(d.active_cells))], frame)

            nq = int(self.cf.ae_local_num_queries)
            xy = _centres(base_lvl)                                          # (n, 2)
            nb = _mp(base_lvl).hp_nbours.detach().long().cpu()               # (n, 9)
            parts = [xy[nb].repeat_interleave(nq, dim=1)]                    # (n, 9*nq, 2)
            for lvl in coarse_lvls:
                if nq != 1:
                    raise NotImplementedError(
                        "decoder_rope_2D with multi-level decoding requires "
                        "ae_local_num_queries == 1"
                    )
                xy_c = _centres(lvl)
                nb_c = _mp(lvl).hp_nbours.detach().long().cpu()              # (nc, 9)
                poc = torch.as_tensor(
                    self.domain_pyramid.parent_of_child(lvl, base_lvl), dtype=torch.long
                )
                ring = xy_c[nb_c[poc.clamp(min=0)]]                          # (n, 9, 2)
                ring = torch.where((poc >= 0).view(-1, 1, 1), ring, xy.unsqueeze(1))
                parts.append(ring)
            cache[key] = dict(frame=frame, xy=xy, kv=torch.cat(parts, dim=1))
            if is_root():
                kv = cache[key]["kv"]
                off = (kv - xy.unsqueeze(1)).abs().amax()
                logger.info(
                    f"decoder_rope_2D: tables for base level {base_lvl} (+ levels "
                    f"{list(coarse_lvls)}): {xy.shape[0]} cells, {kv.shape[1]} latent tokens "
                    f"per cell, largest |offset| cell-to-token = {off:.2f} cells"
                )
        return cache[key]

    def _dec_rope_inputs(self, stream_name, t_coords, tcs_lens, batch_size, base_lvl,
                         coarse_lvls, model_params) -> dict:
        """
        Per-call inputs for the decoder's 2D RoPE:
          q      (N_points, 2) map position of every target point (from the unit-sphere
                 position in the last 3 target-coordinate channels)
          table  (n, ring_total, 2) see _dec_rope_tables()['kv'] (on the points' device)
        Checks once per stream that the points lie in the cells they are assigned to.
        """
        tab = self._dec_rope_tables(base_lvl, coarse_lvls, model_params)
        dev = t_coords.device
        p_r3 = t_coords[..., -NUM_GLOBAL_COORD_CHANNELS_POU:].to(torch.float32)
        q = dec_rope_project(p_r3, tab["frame"])
        dcache = self.__dict__.setdefault("_dec_rope_dev", {})
        dkey = (id(tab), str(dev))
        if dkey not in dcache:
            dcache[dkey] = dict(xy=tab["xy"].to(dev), kv=tab["kv"].to(dev))
        checked = self.__dict__.setdefault("_dec_rope_checked", set())
        if stream_name not in checked:
            checked.add(stream_name)
            if t_coords.dtype not in (torch.float32, torch.float64):
                logger.warning(
                    f"decoder_rope_2D ({stream_name}): target coordinates are {t_coords.dtype}; "
                    "point positions need float32 to resolve positions inside a cell"
                )
            norms = p_r3.norm(dim=-1)
            if not torch.allclose(norms, torch.ones_like(norms), atol=1e-2):
                raise ValueError(
                    "decoder_rope_2D needs the unit-sphere position of the target points in "
                    "the last 3 target-coordinate channels; found non-unit vectors."
                )
            n = dcache[dkey]["xy"].shape[0]
            lens = tcs_lens[1:].to(dev).long()
            if lens.numel() == batch_size * n and int(lens.sum()) == q.shape[0]:
                cell = torch.repeat_interleave(torch.arange(lens.numel(), device=dev), lens) % n
                dist = (q - dcache[dkey]["xy"][cell]).norm(dim=-1).max().item()
                if dist > 2.0:
                    raise ValueError(
                        f"decoder_rope_2D ({stream_name}): a target point is {dist:.2f} cells "
                        "away from the centre of the cell it is assigned to (expected < ~1). "
                        "Point positions and cell centres are not in the same frame."
                    )
                if is_root():
                    logger.info(
                        f"decoder_rope_2D ({stream_name}): largest distance point-to-own-cell "
                        f"centre = {dist:.2f} cells (frame check passed)"
                    )
            else:
                logger.warning(
                    f"decoder_rope_2D ({stream_name}): frame check skipped (target cells do "
                    f"not match base level: {lens.numel()} sequences vs {batch_size} x {n})"
                )
        return dict(q=q, table=dcache[dkey]["kv"])

    def _pou_geometry(self, domain):
        """
        Per-cell tables to recompute the 99 cell-relative target-coordinate channels of a
        point w.r.t. ANY cell of `domain` -- exactly as tokenizer_utils.get_target_coords_local
        does w.r.t. the containing cell. Built from the same Tokenizer tables (and the same
        z-score factors) as the data pipeline; cached per domain.

        Returns dict: rots (5, n, 3, 3), vls (n, 5, 12) [already normalized],
        nrots (8, n, 3, 3), factors (mean, std) or None.
        """
        cache = self.__dict__.setdefault("_pou_geometry_cache", {})
        key = (domain.healpix_level, len(domain), hash(domain.active_cells.tobytes()))
        if key not in cache:
            from weathergen.datasets.tokenizer import Tokenizer
            from weathergen.datasets.tokenizer_utils import normalize_lcoords
            from weathergen.datasets.utils import vecs_to_rots

            norm = bool(self.cf.get("normalize_target_lcoords", True))
            tok = Tokenizer(domain.healpix_level, domain, normalize_lcoords=norm)
            factors = tok.hpy_verts_diff_norm_factors
            rots = torch.stack([r.to(torch.float32) for r in tok.hpy_verts_rots_target])
            vls = normalize_lcoords(tok.hpy_verts_local_target.to(torch.float32), factors)
            nctrs = tok.hpy_nctrs_target.to(torch.float32)              # (8, n, 3)
            nrots = vecs_to_rots(nctrs.reshape(-1, 3)).to(torch.float32).reshape(
                nctrs.shape[0], nctrs.shape[1], 3, 3
            )
            cache[key] = dict(rots=rots, vls=vls, nrots=nrots, factors=factors)
        return cache[key]

    @staticmethod
    def _pou_local_channels(p_r3, cells, geo):
        """
        The 99 cell-relative channels (layout of get_target_coords_local, zi = 0..98) of
        points p_r3 (N, 3) w.r.t. cells (N,) (compact indices). All tensors on one device.
        """
        from weathergen.datasets.tokenizer_utils import normalize_lcoords

        ref = torch.tensor([1.0, 0.0, 0.0], device=p_r3.device, dtype=p_r3.dtype)
        fac = geo["factors"]
        if fac is not None:
            fac = (fac[0].to(p_r3.device), fac[1].to(p_r3.device))
        out = torch.zeros(p_r3.shape[0], 99, device=p_r3.device, dtype=p_r3.dtype)
        pv = p_r3.unsqueeze(-1)
        for iv in range(5):
            R = geo["rots"][iv][cells]                                   # (N, 3, 3)
            lc = ref - torch.bmm(R, pv).squeeze(-1)
            zi = iv * 15
            out[:, zi : zi + 3] = normalize_lcoords(lc, fac)
            out[:, zi + 3 : zi + 15] = geo["vls"][cells, iv]
        for ic in range(geo["nrots"].shape[0]):
            R = geo["nrots"][ic][cells]
            lc = ref - torch.bmm(R, pv).squeeze(-1)
            out[:, 75 + 3 * ic : 78 + 3 * ic] = normalize_lcoords(lc, fac)
        return out

    def _pou_decode_pairs(
        self, stream_name, pt_idx, k_idx, row_of_point, cand_c_dev, n, K, nbours_fine,
        coarse_dev, tokens_flat, t_coords, p_r3_dev, geo, n_loc, ring_total, embed, dev,
        rope=None,
    ):
        """
        Decode (point, candidate column) pairs in ONE decoder pass. Pairs are grouped by
        (latent row of the point's cell, candidate column); every group gets the KV pool of
        its candidate cell j (fine ring of j + parent ring of j) and its points get their
        cell-relative coordinates recomputed w.r.t. j. Returns (ens, P, C) in pair order.
        """
        _ABLATE_CELL_COORDS = self._lcoords_off()

        row_p = row_of_point[pt_idx]                                       # (P,) in [0, B*n)
        c_p = row_p % n
        j_p = cand_c_dev[c_p, k_idx]
        j_p = torch.where(j_p >= 0, j_p, c_p)
        key = row_p * K + k_idx
        key_s, order = torch.sort(key, stable=True)
        inv = torch.empty_like(order)
        inv[order] = torch.arange(order.numel(), device=dev)
        uniq, counts = torch.unique_consecutive(key_s, return_counts=True)
        G = uniq.numel()
        row_g, k_g = uniq // K, uniq % K
        c_g, b_g = row_g % n, row_g // n
        j_g = cand_c_dev[c_g, k_g]
        j_g = torch.where(j_g >= 0, j_g, c_g)
        idxs_g = (nbours_fine[j_g].to(dev).long() + (b_g * n).view(-1, 1)).flatten()
        coarse_args_g = []
        for cd in coarse_dev:
            par = cd["poc"][j_g]
            valid = (par >= 0).view(-1, 1, 1)
            rows = cd["nbours"][par.clamp(min=0)] + (b_g * cd["nc"]).view(-1, 1)
            coarse_args_g += [cd["tokens"], rows, valid]
        pt_s = pt_idx[order]
        t_s = t_coords[pt_s].clone()
        if not _ABLATE_CELL_COORDS:
            loc = self._pou_local_channels(p_r3_dev[pt_s], j_p[order], geo)
            t_s[..., -n_loc:-NUM_GLOBAL_COORD_CHANNELS_POU] = loc.to(t_s.dtype)
        lens_g = torch.full((G + 1,), fill_value=ring_total, dtype=torch.int32, device=dev)
        lens_g[0] = 0
        out_lens_g = torch.cat(
            [torch.zeros(1, dtype=torch.int32, device=dev), counts.to(torch.int32)]
        )

        # decoder RoPE: the point keeps its own map position; the keys get the positions of
        # the cells in the KV pool of the candidate cell j of their group
        rope_kw = {}
        if rope is not None:
            assert rope["table"].shape[1] == ring_total, (
                f"decoder_rope_2D: {rope['table'].shape[1]} token positions per cell, "
                f"but {ring_total} tokens"
            )
            rope_kw = dict(rope_q=rope["q"][pt_s], rope_kv=rope["table"][j_g].reshape(-1, 2))

        def _fwd(tokens_flat_, t_, idxs_, *ca_):
            toks_ = self._pou_build_kv(tokens_flat_, idxs_, ca_, G)
            out_ = self.target_token_engines[stream_name](
                latent=toks_,
                output=embed(t_),
                latent_lens=lens_g,
                output_lens=out_lens_g,
                coordinates=t_,
                **rope_kw,
            )
            return self.pred_heads[stream_name](out_)

        if self.cf.get("with_fsdp", False) and self.cf.get("with_ddp", False):
            pred_s = _fwd(tokens_flat, t_s, idxs_g, *coarse_args_g)
        else:
            pred_s = checkpoint(_fwd, tokens_flat, t_s, idxs_g, *coarse_args_g, use_reentrant=False)
        return pred_s[:, inv]

    @staticmethod
    def _pou_build_kv(tokens_flat, idxs_flat, coarse_args, num_cells_total):
        """
        KV pool for one pou candidate column: fine 1-ring (gathered with idxs_flat),
        followed, for every coarser decode level, by the 1-ring of the candidate's
        parent (coarse_args = [tokens_c (B*nc, D), rows (B*n, 9), valid (B*n,1,1)]*L),
        zeroed where there is no parent -- the same layout as the standard
        multi-level tokens_nbors. Returns (B*n*ring_total, D).
        """
        toks = tokens_flat[idxs_flat].flatten(0, 1)                 # (B*n*9*nq, D)
        if not coarse_args:
            return toks
        D = toks.shape[-1]
        parts = [toks.reshape(num_cells_total, -1, D)]              # (B*n, 9, D)
        for i in range(0, len(coarse_args), 3):
            tok_c, rows, valid = coarse_args[i], coarse_args[i + 1], coarse_args[i + 2]
            ring_c = tok_c[rows]                                     # (B*n, 9, D)
            parts.append(ring_c * valid.to(ring_c.dtype))
        return torch.cat(parts, dim=1).reshape(-1, D)

    def _pou_predict(
        self,
        stream_name: str,
        tc_tokens: torch.Tensor,
        t_coords: torch.Tensor,
        tcs_lens: torch.Tensor,
        tokens: torch.Tensor,
        s: list[int],
        batch_size: int,
        domain=None,
        coarse: list | None = None,
        nbours_fine: torch.Tensor | None = None,
        rope: dict | None = None,
    ) -> torch.Tensor:
        """
        Partition-of-unity readout blend removing healpix grid-imprint artifacts.

        Mechanism being fixed (hypothesis B, confirmed by the ablation run):
        the standard readout cross-attends only to the 9-cell pool of the
        containing cell c(p); the pool switches discretely at cell boundaries,
        which imprints the grid on the output.

        Construction
        ------------
        The HEALPix bilinear interpolation scheme assigns to every point p four
        pixels b_1..b_4(p) with weights lambda_1..lambda_4(p) >= 0 summing to 1
        that are CONTINUOUS functions of position over the whole sphere. We reuse
        these weights as the partition of unity:

            f(p) = sum_k  lambda_k(p) * f_{b_k(p)}(p)

        where f_j(p) is the existing readout evaluated with the KV pool centered
        on cell j (i.e. the 1-ring of j) instead of c(p). The pool contribution
        to f(p) is therefore continuous across every cell boundary.

        Regional domains
        ----------------
        Cells are addressed by COMPACT index (tokens, tcs_lens); the HEALPix
        tables are in GLOBAL index and are mapped through the domain:
          * a bilinear pixel that lies OUTSIDE the domain has no latent, so its
            weight is dropped and the remaining weights are renormalized
            (continuity is lost only along the domain edge);
          * a pool neighbour outside the domain is replaced by the pool's centre,
            the same convention as Domain.neighbours_compact() / hp_nbours.
        For the global domain both mappings are the identity.

        Implementation notes
        --------------------
        * One readout call per active candidate column k; the KV gather for
          column k mirrors the standard tokens_nbors construction, including the
          per-sample offset into the flattened (batch * cells) latent.
        * The bilinear weights are computed on CPU from the smooth unit-sphere
          position stored in the last 3 channels of t_coords.
        * Residual caveat: the cell-relative coordinate channels of t_coords
          still switch with c(p).

        Multi-level decoding (coarse != None)
        -------------------------------------
        For a stream that decodes from several levels, the standard readout uses, per
        fine cell c, the fine 1-ring of c followed by the 1-ring of c's parent at every
        coarser level (zeroed where c has no parent). Here every candidate j is
        evaluated "as seen from j": fine 1-ring of j + coarse 1-ring of parent(j), in
        the same order and with the same zeroing. For j = c this is exactly the
        standard KV pool. `coarse` is a list (one entry per coarser level, in decode
        order) of dicts: tokens (B*nc, D), nbours (nc, 9) compact, poc (n,) compact
        parent of every fine cell (-1 = none), nc. Requires ae_local_num_queries == 1.

        Consistent candidate decoding (current design)
        -----------------------------------------------
        Each candidate j is decoded EXACTLY as the model decodes a point that belongs
        to cell j: KV pool = hp_nbours[j] (the same fine 1-ring table as the standard
        readout) + the coarse 1-ring of parent(j) for multi-level streams, AND the 99
        cell-relative coordinate channels of the point recomputed w.r.t. cell j (same
        tables and z-score factors as tokenizer_utils.get_target_coords_local). For
        j = c(p) the input is bit-identical to the standard readout, so every candidate
        output is a valid model prediction and the blend is continuous across cell edges
        (the earlier version kept the channels of c(p), an input combination the
        decoder never saw, which made the edge jumps worse).

        Config:  pou_blend: true   (default false)
                 pou_blend_sharpness: p  (default 1 = bilinear weights; p > 1 narrows
                                          the blending to bands along cell edges)
                 pou_blend_mode: "own"   (diagnostic: must equal pou_blend: false)
                 pou_blend_diag: true    (evaluation: print how much the candidate
                                          decodings of a point disagree, [pou_diag] lines)
                 pou_blend_train: "blend" (default: full blend also in training, ~K passes)
                                  | "stochastic" (one candidate per point, drawn with prob. lam)
                                  | "sparse" (all pairs with lam >= pou_blend_min_weight,
                                    default 0.05, one pass, blended)  -- training only
        Cost:    <= 9 (+2 near seams) readout calls instead of 1 ("own": 1).
        """
        import astropy.units as _u
        from astropy.coordinates import Latitude as _Lat
        from astropy.coordinates import Longitude as _Lon
        from astropy_healpix import bilinear_interpolation_weights as _bil

        if domain is None:
            domain = self.domain_pyramid.domain(self.domain_pyramid.finest)
        n = len(domain)
        num_cells_total = batch_size * n
        dev = t_coords.device
        assert s[0] == batch_size and s[1] == n, (
            f"pou_blend: latent layout {s} does not match batch_size={batch_size}, "
            f"num_cells={n}"
        )

        # ---- smooth unit-sphere position of every target point -------------
        p_r3 = t_coords[..., -3:].to(torch.float32)
        norms = p_r3.norm(dim=-1)
        if not torch.allclose(norms, torch.ones_like(norms), atol=1e-2):
            raise ValueError(
                "pou_blend requires the smooth global R3 position in the last 3 "
                "channels of the target coordinates (tokenizer_utils patch with "
                "NUM_GLOBAL_COORD_CHANNELS). Found non-unit vectors instead."
            )

        # ---- containing COMPACT cell of every point (from the packed lens) --
        cell_of_point = torch.repeat_interleave(
            torch.arange(num_cells_total, device=dev), tcs_lens[1:].to(dev)
        )
        hp_cell = (cell_of_point % n).cpu()  # compact index within the domain

        # ---- bilinear pixels and weights (CPU, vectorized; GLOBAL indices) --
        # p_r3 is in the tokenizer's frame (phi = lon + 180 deg), which is the
        # frame ang2pix was called in, so atan2 gives the healpix longitude directly
        p_np = p_r3.detach().cpu().numpy()
        lon = np.arctan2(p_np[:, 1], p_np[:, 0])
        lat = np.arcsin(np.clip(p_np[:, 2], -1.0, 1.0))
        idx4, w4 = _bil(
            _Lon(lon, unit=_u.rad), _Lat(lat, unit=_u.rad), nside=2**domain.healpix_level,
            order="nested",
        )
        idx4 = torch.from_numpy(idx4.T.astype(np.int64))       # (N_pts, 4)
        w4 = torch.from_numpy(w4.T.astype(np.float32))         # (N_pts, 4)

        # ---- candidate table (rows in compact order, entries global) --------
        cand, pools = self._pou_tables(domain)                 # (n,K), (K,n,9)
        K = cand.shape[1]

        # global -> compact; -1 where the cell is outside the domain
        cand_c = torch.from_numpy(domain.to_compact_safe(cand.numpy()))     # (n, K)
        pools_c = torch.from_numpy(domain.to_compact_safe(pools.numpy()))   # (K, n, 9)
        # pool neighbours outside the domain -> pool centre (hp_nbours convention);
        # pools whose centre is itself outside the domain get zero weight below
        # and only need SOME valid index, so they fall back to the cell itself.
        own = torch.arange(n).view(n, 1).expand(n, 9)
        centre = pools_c[:, :, :1].expand(-1, -1, 9)                        # (K, n, 9)
        pools_c = torch.where(pools_c >= 0, pools_c, centre)
        pools_c = torch.where(pools_c >= 0, pools_c, own.unsqueeze(0))

        # ---- map bilinear pixels onto candidate-table columns ---------------
        cand_rows = cand[hp_cell]                              # (N_pts, K) global
        match = idx4.unsqueeze(-1) == cand_rows.unsqueeze(1)   # (N_pts, 4, K)
        found = match.any(-1)                                  # (N_pts, 4)
        col = match.to(torch.int64).argmax(-1)                 # (N_pts, 4)

        lam = torch.zeros(len(hp_cell), K, dtype=torch.float32)
        lam.scatter_add_(1, col, torch.where(found, w4, torch.zeros_like(w4)))
        n_missed = int((~found & (w4 > 1e-9)).sum())
        warned = self.__dict__.setdefault("_pou_warned", set())
        if n_missed > 0 and stream_name not in warned:
            warned.add(stream_name)
            logger.warning(
                f"pou_blend: {n_missed} bilinear pixel(s) missing from candidate "
                "table (domain edge); weights renormalized for the affected points. "
                "Reported once per stream."
            )
        # drop candidates outside the domain (no latent there)
        lam = lam * (cand_c[hp_cell] >= 0).to(lam.dtype)
        lam = lam / lam.sum(dim=-1, keepdim=True).clamp(min=1e-12)

        # pou_blend_mode: "blend" (default) or "own" (diagnostic: all weight on the
        # containing cell = candidate column 0; must reproduce pou_blend: false exactly)
        mode = self.cf.get("pou_blend_mode", "blend")
        if mode == "own":
            lam = torch.zeros_like(lam)
            lam[:, 0] = 1.0
        elif mode != "blend":
            raise ValueError(f"pou_blend_mode must be 'blend' or 'own', got {mode!r}")
        # pou_blend_sharpness p: lam^p, renormalized. Weights stay continuous (no jumps),
        # but blending is confined to a narrow band along cell edges, where a neighbour
        # cell's decoding barely extrapolates (the point is on its edge). p = 1: bilinear.
        sharp = float(self.cf.get("pou_blend_sharpness", 1.0))
        if mode == "blend" and sharp != 1.0:
            lam = lam.clamp(min=0.0) ** sharp
            lam = lam / lam.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        lam = lam.to(dev)

        # ---- one readout call per active candidate column --------------------
        tokens_flat = tokens.reshape(s).flatten(0, 1)          # (B*n, nq, D)
        coarse = coarse or []
        nq = s[2]
        if coarse and nq != 1:
            raise NotImplementedError(
                "pou_blend with multi-level decoding requires ae_local_num_queries == 1"
            )
        ring_total = 9 * nq + 9 * len(coarse)
        lens = torch.full(
            (num_cells_total + 1,), fill_value=ring_total, dtype=torch.int32, device=dev
        )
        lens[0] = 0
        # coarse levels: per-sample row offsets and parent tables on device
        coarse_dev = []
        for cl in coarse:
            nc = int(cl["nc"])
            coarse_dev.append(
                dict(
                    tokens=cl["tokens"],
                    nbours=cl["nbours"].to(dev).long(),
                    poc=cl["poc"].to(dev).long(),
                    b_off=(torch.arange(batch_size, device=dev) * nc).view(batch_size, 1, 1),
                    nc=nc,
                )
            )
        # per-sample offset into the flattened (B*n) latent rows
        b_off = (torch.arange(batch_size, device=dev) * n).view(batch_size, 1, 1)

        # consistent candidate decoding: fine ring of j from the SAME table as the
        # standard readout, coordinates recomputed w.r.t. j (see docstring)
        geo = self._pou_geometry(domain)
        geo = {k_: (v_.to(dev) if torch.is_tensor(v_) else v_) for k_, v_ in geo.items()}
        _ABLATE_CELL_COORDS = self._lcoords_off()
        if rope is not None:
            assert rope["table"].shape[1] == ring_total, (
                f"decoder_rope_2D: {rope['table'].shape[1]} token positions per cell, "
                f"but {ring_total} tokens"
            )
            assert nbours_fine is not None, "decoder_rope_2D with pou_blend needs nbours_fine"

        own_cells = torch.arange(n, device=dev)
        cand_c_dev = cand_c.to(dev)                                       # (n, K) compact
        cell_c_pt = (cell_of_point % n).to(dev)                           # (N_pts,) compact c(p)
        p_r3_dev = p_r3.to(dev)
        n_loc = 99 + NUM_GLOBAL_COORD_CHANNELS_POU                        # local + R3 tail
        if t_coords.shape[-1] < n_loc:
            raise ValueError("pou_blend: target coordinates too short for the 99 local channels")
        embed = self.embed_target_coords[stream_name]

        # ---- single-pass training modes ----------------------------------------------
        # pou_blend_train:
        #   "blend"      (default) full blend also in training: one decoder pass per
        #                candidate column over ALL points (memory ~K x the standard readout)
        #   "stochastic" every point decoded from ONE candidate drawn with probability lam
        #   "sparse"     every (point, candidate) pair with lam >= pou_blend_min_weight
        #                (weights renormalized; the largest is always kept), all pairs in
        #                ONE decoder pass, then blended per point: the blended objective at
        #                ~1.5-2.5x the standard readout cost
        # Every pair is decoded with fully consistent inputs (ring of j, parent ring of j,
        # coordinates w.r.t. j). Validation / inference (not training) use the full blend.
        train_mode = self.cf.get("pou_blend_train", "blend")
        if train_mode not in ("blend", "stochastic", "sparse"):
            raise ValueError(
                f"pou_blend_train must be 'blend', 'stochastic' or 'sparse', got {train_mode!r}"
            )
        if self.training and train_mode in ("stochastic", "sparse"):
            assert nbours_fine is not None, f"pou_blend_train {train_mode!r} needs nbours_fine"
            N_pts = lam.shape[0]
            pt_all = torch.arange(N_pts, device=dev)
            if train_mode == "stochastic":
                pt_idx = pt_all
                k_idx = torch.multinomial(lam, 1).squeeze(1)
                w_pair = None
            else:
                tau = float(self.cf.get("pou_blend_min_weight", 0.05))
                keep = lam >= tau
                keep[pt_all, lam.argmax(dim=1)] = True                       # never empty
                lam_s = lam * keep
                lam_s = lam_s / lam_s.sum(dim=1, keepdim=True).clamp(min=1e-12)
                pt_idx, k_idx = keep.nonzero(as_tuple=True)                   # (P,), (P,)
                w_pair = lam_s[pt_idx, k_idx]
            pred_pairs = self._pou_decode_pairs(
                stream_name, pt_idx, k_idx, cell_of_point.to(dev), cand_c_dev, n, K,
                nbours_fine, coarse_dev, tokens_flat, t_coords, p_r3_dev, geo, n_loc,
                ring_total, embed, dev, rope=rope,
            )                                                                 # (ens, P, C)
            if w_pair is None:
                return pred_pairs                                             # P == N, in order
            out = torch.zeros(
                pred_pairs.shape[0], N_pts, pred_pairs.shape[2],
                device=dev, dtype=pred_pairs.dtype,
            )
            out.index_add_(1, pt_idx, pred_pairs * w_pair.view(1, -1, 1).to(pred_pairs.dtype))
            return out

        pou_diag = bool(self.cf.get("pou_blend_diag", False)) and not self.training
        pred_sq = None
        pred_blend = None
        for k in range(K):
            lam_k = lam[:, k]
            if not (lam_k > 0).any():
                continue
            # candidate cell j of every target cell c (outside-domain -> c, weight is 0)
            j_k = torch.where(cand_c_dev[:, k] >= 0, cand_c_dev[:, k], own_cells)   # (n,)
            ring_k = nbours_fine[j_k] if nbours_fine is not None else pools_c[k].to(dev)
            idxs_k = (ring_k.to(dev).long().unsqueeze(0) + b_off).flatten(0, 1)    # (B*n, 9)

            coarse_args = []
            for cd in coarse_dev:
                par = cd["poc"][j_k]                                         # parent(j)
                valid = (par >= 0).repeat(batch_size).view(-1, 1, 1)
                rows = (cd["nbours"][par.clamp(min=0)].unsqueeze(0) + cd["b_off"]).flatten(0, 1)
                coarse_args += [cd["tokens"], rows, valid]

            # target coordinates of every point w.r.t. its candidate cell j
            t_coords_k = t_coords.clone()
            if not _ABLATE_CELL_COORDS:
                loc = self._pou_local_channels(p_r3_dev, j_k[cell_c_pt], geo)
                t_coords_k[..., -n_loc : -NUM_GLOBAL_COORD_CHANNELS_POU] = loc.to(t_coords.dtype)

            # decoder RoPE: keys get the positions of the cells in the KV pool of candidate j
            rope_kw = {}
            if rope is not None:
                rope_kw = dict(
                    rope_q=rope["q"],
                    rope_kv=rope["table"][j_k].repeat(batch_size, 1, 1).reshape(-1, 2),
                )

            def _slot_forward(tokens_flat_, t_coords_, idxs_flat_, *coarse_args_,
                              rope_kw_=rope_kw):
                # gather and query embedding INSIDE the checkpoint (recomputed at backward)
                toks_k_ = self._pou_build_kv(tokens_flat_, idxs_flat_, coarse_args_, num_cells_total)
                tc_tokens_ = embed(t_coords_)
                out_k_ = self.target_token_engines[stream_name](
                    latent=toks_k_,
                    output=tc_tokens_,
                    latent_lens=lens,
                    output_lens=tcs_lens,
                    coordinates=t_coords_,
                    **rope_kw_,
                )
                return self.pred_heads[stream_name](out_k_)

            # Under FSDP2 nested non-reentrant checkpointing is not supported
            # ("mixed torch.Tensor and DTensor"), so only checkpoint without FSDP.
            if self.cf.get("with_fsdp", False) and self.cf.get("with_ddp", False):
                pred_k = _slot_forward(tokens_flat, t_coords_k, idxs_k.flatten(), *coarse_args)
            else:
                pred_k = checkpoint(
                    _slot_forward,
                    tokens_flat,
                    t_coords_k,
                    idxs_k.flatten(),
                    *coarse_args,
                    use_reentrant=False,
                )                                               # (ens, N_pts, C)

            w_k = lam_k.view(1, -1, 1).to(pred_k.dtype)
            pred_blend = pred_k * w_k if pred_blend is None else pred_blend + pred_k * w_k
            if pou_diag:
                with torch.no_grad():
                    sq_k = pred_k.float() ** 2 * w_k.float()
                    pred_sq = sq_k if pred_sq is None else pred_sq + sq_k

        # pou_blend_diag: how much do the candidate decodings of a point disagree?
        #   disagreement = weighted RMS spread of the candidates around the blend,
        #   relative to the spatial std of the blended field (per channel, then averaged).
        #   ~0  -> all candidates give the same value: the weights (sharpness) cannot
        #          change the output; remaining artifacts are not edge discontinuities.
        #   large -> candidates differ: blending matters and sharpness changes the output.
        if pou_diag and pred_blend is not None:
            with torch.no_grad():
                pb = pred_blend.float()
                spread = (pred_sq - pb**2).clamp(min=0.0).mean(dim=(0, 1)).sqrt()   # (C,)
                field_std = pb.std(dim=1).mean(0).clamp(min=1e-12)                  # (C,)
                rel = spread / field_std
                n_eff = (1.0 / (lam**2).sum(dim=1).clamp(min=1e-12)).mean()
                top = lam.max(dim=1).values
                cnt = self.__dict__.setdefault("_pou_diag_calls", {})
                cnt[stream_name] = cnt.get(stream_name, 0) + 1
                if is_root() and (cnt[stream_name] <= 3 or cnt[stream_name] % 16 == 0):
                    print(
                        f"[pou_diag] {stream_name} sharpness={sharp:g} | candidates per point "
                        f"(effective)={n_eff:.2f} | points with top weight < 0.9: "
                        f"{100.0 * (top < 0.9).float().mean():.1f}% | disagreement / field std: "
                        f"mean={rel.mean():.4f} max channel={rel.max():.4f}",
                        flush=True,
                    )

        return pred_blend


    def forward(self, model_params: ModelParams, batch: ModelBatch) -> ModelOutput:
        """Forward pass of the model

        Tokens are processed through the model components, which were defined in the create method.
        Args:
            model_params : Query and embedding parameters
            batch
        Returns:
            A list containing all prediction results
        """

        output = ModelOutput(batch.get_output_len())

        tokens_by_level, posteriors_by_level = self.encoder(model_params, batch)
        # 3c-3a: encoder returns per-level dicts. Until the dual-level decoder
        # (3c-3b), consume the finest level only -> identical to single-latent.
        _finest = self.domain_pyramid.finest
        tokens = tokens_by_level[_finest]
        posteriors = posteriors_by_level[_finest]
        output.add_latent_prediction(0, "posteriors", posteriors)

        # recover batch dimension and collapse input-step dimension, PER LEVEL.
        # tokens (finest) drives the forecast engine as before; tokens_lvl holds
        # every level's collapsed latent for the multi-level decoder (3c-3b).
        def _collapse(t):
            sh = (len(batch), batch.get_num_source_steps(), *t.shape[1:])
            return t.reshape(sh).sum(axis=1)

        tokens_lvl = {lvl: _collapse(t) for lvl, t in tokens_by_level.items()}
        tokens = tokens_lvl[_finest]

        # Allow for pushforward trick
        p_fwd = self.cf.training_config.get("forecast", {}).get("pushforward", False)

        # opt-in diagnostics, evaluation only (see weathergen/model/forecast_diag.py):
        #   forecast_diag: True          -> log latent statistics before/after the forecast engine
        #   forecast_bypass_eval: True   -> skip the forecast engine and cascade in evaluation,
        #                                   i.e. decode the un-advanced latent (persistence baseline)
        fc_diag_on = (not self.training) and self.cf.get("forecast_diag", False)
        fc_bypass = (not self.training) and self.cf.get("forecast_bypass_eval", False)
        if self.training:
            self._fc_diag = None  # fresh statistics for the next validation epoch
        elif fc_diag_on and getattr(self, "_fc_diag", None) is None:
            self._fc_diag = ForecastLatentDiag(log=is_root())
            if is_root():
                print("[fcdiag] forecast_diag active (evaluation)", flush=True)
        if fc_bypass and is_root() and not getattr(self, "_fc_bypass_announced", False):
            print("[fcdiag] forecast_bypass_eval active: forecast engine skipped", flush=True)
            self._fc_bypass_announced = True

        # latent_blur_eval: a (0..1) -> EVALUATION-ONLY experiment: before decoding, replace
        # every latent cell token by (1 - a) * token + a * (average of other tokens).
        #   latent_blur_eval_mode: "neighbours" (default) average of the 8 neighbouring cells
        #                          "batch"      the same cell of another date (next sample of
        #                                       the batch, or the previous batch if the
        #                                       batch has one sample): average of two codes
        #   latent_blur_eval_levels: list of latent levels to blur (default: all)
        # Purpose: test whether "averaged" latents (as a forecast produces) make the decoder
        # draw a pattern repeated in every cell. Training is never affected.
        blur_a = 0.0 if self.training else float(self.cf.get("latent_blur_eval", 0.0) or 0.0)
        if blur_a > 0.0 and is_root() and not getattr(self, "_latent_blur_announced", False):
            print(
                f"[latent_blur] active in evaluation: a={blur_a} "
                f"mode={self.cf.get('latent_blur_eval_mode', 'neighbours')} "
                f"levels={self.cf.get('latent_blur_eval_levels', 'all')}",
                flush=True,
            )
            self._latent_blur_announced = True

        def _blur_latents(tlvl):
            if blur_a <= 0.0:
                return tlvl
            mode = self.cf.get("latent_blur_eval_mode", "neighbours")
            lvls = self.cf.get("latent_blur_eval_levels", None)
            out = {}
            for lvl, t in tlvl.items():
                if lvls is not None and int(lvl) not in [int(v) for v in lvls]:
                    out[lvl] = t
                    continue
                na = self.num_aux_tokens
                cells = t[:, na:]                                    # (B, ncells * nq, D)
                if mode == "batch":
                    # another date: the next sample of the batch, or, with one sample per
                    # batch, the sample of the PREVIOUS evaluation batch (kept in memory;
                    # the very first batch is left unchanged)
                    prev_store = self.__dict__.setdefault("_latent_blur_prev", {})
                    prev = prev_store.get(lvl)
                    prev_store[lvl] = cells[-1:].detach().clone()
                    if cells.shape[0] >= 2:
                        other = torch.roll(cells, shifts=1, dims=0)
                    elif prev is not None and prev.shape == cells.shape:
                        other = prev.to(cells.dtype)
                    else:
                        if is_root():
                            print("[latent_blur] first batch: no other date yet, latent "
                                  "left unchanged", flush=True)
                        out[lvl] = t
                        continue
                elif mode == "neighbours":
                    mp_l = (model_params.params_for(lvl)
                            if hasattr(model_params, "params_for") else model_params)
                    nb = mp_l.hp_nbours.long()                       # (ncells, 9), column 0 = self
                    nq = self.cf.ae_local_num_queries
                    c4 = cells.reshape(cells.shape[0], nb.shape[0], nq, cells.shape[-1])
                    other = c4[:, nb[:, 1:]].mean(dim=2).reshape(cells.shape).to(cells.dtype)
                else:
                    raise ValueError(f"latent_blur_eval_mode: unknown mode '{mode}'")
                mixed = (1.0 - blur_a) * cells + blur_a * other
                out[lvl] = torch.cat([t[:, :na], mixed], dim=1)
            return out

        def _forecast_all(tlvl, step):
            # advance each level's latent through ITS OWN forecast engine, then
            # couple levels with the forecast cascade. Single level + inert cascade
            # -> identical to the previous finest-only roll-out.
            if fc_bypass:
                return tlvl
            out = {}
            for lvl, t in tlvl.items():
                if self._forecast_per_level is not None:
                    eng = self._forecast_per_level[str(lvl)]
                    mp_l = (model_params.params_for(lvl)
                            if hasattr(model_params, "params_for") else model_params)
                else:
                    eng = self.forecast_engine
                    mp_l = model_params
                # fe_rope_2D: forecast-engine-only RoPE in cell units (see fe_rope_coords)
                rope = mp_l.rope_coords_fe if getattr(mp_l, "fe_rope_2D", False) else mp_l.rope_coords
                out[lvl] = eng(t, step, rope)
            out_c = self.forecast_cascade(out)
            if fc_diag_on:
                for lvl, t in tlvl.items():
                    mp_l = (model_params.params_for(lvl)
                            if hasattr(model_params, "params_for") else model_params)
                    eng = (self._forecast_per_level[str(lvl)]
                           if self._forecast_per_level is not None else self.forecast_engine)
                    self._fc_diag.update(
                        f"lvl{lvl}/step{step}", t, out_c[lvl], self.num_aux_tokens,
                        len(self.domain_pyramid.domain(lvl)), self.cf.ae_local_num_queries,
                        mp_l.hp_nbours, block_rel=getattr(eng, "last_block_rel", None),
                    )
            return out_c

        # roll-out in latent space, iterate and generate output over requested output steps
        def _rollout(tokens_lvl, output, with_latent=True):
            tokens = tokens_lvl[_finest]
            for step in batch.get_output_idxs():
                without_grad = p_fwd and self.training and step != max(batch.get_output_idxs())
                if without_grad:
                    # Pushforward mode: advance without grad; no decoding
                    tokens_lvl = _forecast_all(tokens_lvl, step)
                    tokens = tokens_lvl[_finest]
                    continue

                tokens_lvl = _forecast_all(tokens_lvl, step)
                tokens = tokens_lvl[_finest]
                # decoder predictions (fine streams read coarse+fine via tokens_lvl)
                # (latent_blur_eval: the blurred copy is decoded only, never rolled forward)
                tokens_dec = _blur_latents(tokens_lvl)
                output = self.predict_decoders(
                    model_params, step, tokens_dec[_finest], batch, output, tokens_lvl=tokens_dec
                )
                # latent predictions (raw and with SSL heads)
                if with_latent:
                    output = self.predict_latent(model_params, step, tokens, batch, output)
            return output

        _timer = get_step_timer()
        if _timer is not None:
            _timer.mark("encoder")

        noise = getattr(self, "latent_noise", None)
        if noise is None:
            return _rollout(tokens_lvl, output)

        # stochastic latent: the encoder ran once; every member gets its own noise, then the
        # forecast engine and the decoders. Members are stacked on the ensemble dimension
        # (dim 0) of every physical prediction: [members * ens_size, points, channels].
        from weathergen.model.encoder_diag import get_encoder_diag

        _diag = get_encoder_diag()
        noise.begin_forward()
        lvl_n = noise.level
        outs = []
        for m in range(noise.num_members()):
            tl_m = dict(tokens_lvl)
            tl_m[lvl_n] = noise(tokens_lvl[lvl_n], model_params, m)
            if _diag is not None and _diag.active:
                _diag.noise(lvl_n, tokens_lvl[lvl_n], tl_m[lvl_n], m,
                            len(self.domain_pyramid.domain(lvl_n)) * self.cf.ae_local_num_queries)
            out_m = output if m == 0 else ModelOutput(batch.get_output_len())
            outs.append(_rollout(tl_m, out_m, with_latent=(m == 0)))
            if _timer is not None:
                _timer.mark("members")
        output = outs[0]
        for fstep in range(len(output.physical)):
            for sname, pred0 in list(output.physical[fstep].items()):
                output.physical[fstep][sname] = tuple(
                    torch.cat([o.physical[fstep][sname][i] for o in outs], dim=0)
                    for i in range(len(pred0))
                )
        return output

    def predict_latent(
        self,
        model_params: ModelParams,
        step: int,
        tokens: torch.Tensor,
        batch: ModelBatch,
        output: ModelOutput,
    ) -> ModelOutput:
        """
        Compute latent predictions
        """

        # safe latent prediction
        tokens_post_norm = self.latent_pre_norm(tokens) if step == 0 else None
        latent_state = self.tokens_to_latent_state(tokens_post_norm, tokens)
        output.add_latent_prediction(step, "latent_state", latent_state)

        # latent predictions for SSL training
        for name, head in self.latent_heads.items():
            output.add_latent_prediction(step, name, head(latent_state))

        return output

    def predict_decoders(
        self,
        model_params: ModelParams,
        step: int,
        tokens: torch.Tensor,
        batch: ModelBatch,
        output: ModelOutput,
        tokens_lvl: dict | None = None,
    ) -> ModelOutput:
        """
        Compute decoder-based predictions

        Predict outputs at the specific target coordinates based on the input weather state and
        pre-training task and projects the latent space representation back to physical space.

        Args:
            model_params : Query and embedding parameters
            fstep : Number of forecast steps
            tokens : Tokens from global assimilation engine
            streams_data : Used to initialize target coordinates tokens and index information
                List of StreamData len(streams_data) == batch_size_per_gpu
            target_coords_idxs : Indices of target coordinates
        Returns:
            Prediction output tokens in physical representation for each target_coords.
        """
        # Empty dicts evaluate to False in python
        if not self.pred_heads:
            return output

        # remove register and class tokens (finest tokens, used as default)
        tokens = tokens[:, self.num_aux_tokens :]
        batch_size = len(batch)

        # 3c-3b: per-level 1-ring gather. `tokens_lvl` (if provided) maps level ->
        # collapsed latent for that level. Each stream reads the rings of the
        # levels in self.stream_decode_levels[stream] and concatenates them per
        # target cell. For a single-level config this reduces to the old single
        # gather with 9 neighbours per cell.
        if tokens_lvl is None:
            tokens_lvl = {self.domain_pyramid.finest: tokens}

        def _ring_for_level(lvl):
            """Return (nbors_flat, ncells, ring) for one level's collapsed latent."""
            mp_l = model_params.params_for(lvl) if hasattr(model_params, "params_for") else model_params
            toks_l = tokens_lvl[lvl][:, self.num_aux_tokens :] if lvl != self.domain_pyramid.finest else tokens
            ncells_l = len(self.domain_pyramid.domain(lvl))
            bs_l = toks_l.numel() // (ncells_l * self.cf.ae_local_num_queries * toks_l.shape[-1])
            sl = [bs_l, ncells_l, self.cf.ae_local_num_queries, toks_l.shape[-1]]
            b_off = (torch.arange(bs_l, device=mp_l.hp_nbours.device) * ncells_l).view(bs_l, 1, 1)
            idxs_l = (mp_l.hp_nbours.unsqueeze(0) + b_off).flatten(0, 1)
            ring = mp_l.hp_nbours.shape[1]  # self + neighbours (=9)
            nbors_l = toks_l.reshape(sl).flatten(0, 1)[idxs_l.flatten()].flatten(0, 1)
            return nbors_l, ncells_l, ring

        # Precompute the finest-level ring once (default / decode fallback).
        _finest = self.domain_pyramid.finest

        # pair with tokens from assimilation engine to obtain target tokens
        for stream_name in self.streams.keys():
            # levels this stream decodes from (3a); default to finest.
            dec_levels = getattr(self.encoder, "stream_decode_levels", {}).get(
                stream_name, [_finest]
            )

            # Build this stream's KV neighbour pool by concatenating each decode
            # level's 1-ring per cell. Single level -> identical to old behaviour.
            if len(dec_levels) == 1:
                nbors, ncells, ring = _ring_for_level(dec_levels[0])
                tokens_nbors = nbors
                tokens_nbors_lens = torch.full(
                    (batch_size * ncells + 1,), fill_value=ring,
                    dtype=torch.int32, device=nbors.device,
                )
                tokens_nbors_lens[0] = 0
            else:
                # multi-level: fine stream reads coarse+fine. The target cells are
                # the FINEST level's cells; each fine cell's coarse counterpart is
                # its parent. We concatenate, per fine cell, the fine ring and the
                # parent's coarse ring.
                nbors_f, ncells_f, ring_f = _ring_for_level(_finest)
                # reshape fine ring to (bs*ncells_f, ring_f, D)
                Df = nbors_f.shape[-1]
                nbors_f = nbors_f.reshape(batch_size * ncells_f, ring_f, Df)

                parts = [nbors_f]
                ring_total = ring_f
                
                for lvl in dec_levels:
                    if lvl == _finest:
                        continue
                    nbors_c, ncells_c, ring_c = _ring_for_level(lvl)
                    Dc = nbors_c.shape[-1]
                    nbors_c = nbors_c.reshape(batch_size * ncells_c, ring_c, Dc)
                    # map each fine cell -> its parent coarse compact index
                    poc = self.domain_pyramid.parent_of_child(lvl, _finest)  # (ncells_f,)
                    poc_t = torch.as_tensor(poc, device=nbors_c.device, dtype=torch.long)
                    # validity is defined by the map itself: -1 == unpaired fine cell
                    valid_cell = poc_t >= 0                         # (ncells_f,)
                    valid = valid_cell.repeat(batch_size)          # (bs*ncells_f,)
                    # per-batch offset into the flattened (bs*ncells_c) coarse rows
                    b_off = (torch.arange(batch_size, device=nbors_c.device)
                             .repeat_interleave(ncells_f) * ncells_c)
                    # clamp the PARENT COMPACT INDEX to [0, ncells_c-1] BEFORE adding
                    # the per-batch offset, so unpaired (-1) cells map to a valid row
                    # (row is then zeroed out below). This keeps every gather index in
                    # [0, bs*ncells_c) regardless of batch size.
                    parent_compact = torch.clamp(poc_t, min=0).repeat(batch_size)
                    parent_rows = parent_compact + b_off
                    coarse_ring = nbors_c[parent_rows]             # (bs*ncells_f, ring_c, D)
                    coarse_ring = coarse_ring * valid.view(-1, 1, 1).to(coarse_ring.dtype)
                    parts.append(coarse_ring)
                    ring_total += ring_c

                tokens_nbors = torch.cat(parts, dim=1).reshape(batch_size * ncells_f * ring_total, Df)
                tokens_nbors_lens = torch.full(
                    (batch_size * ncells_f + 1,), fill_value=ring_total,
                    dtype=torch.int32, device=tokens_nbors.device,
                )
                tokens_nbors_lens[0] = 0

            # extract target coords for current stream and fstep and convert to one tensor
            t_coords = [
                batch.samples[i_b].streams_data[stream_name].target_coords[step]
                for i_b in range(batch_size)
            ]
            t_coords_lens = [len(t) for t in t_coords]
            t_coords = torch.cat(t_coords)
            t_coords_full = t_coords            # with the cell-relative channels (diagnostics)
            if self._lcoords_off() and t_coords.shape[-1] >= 99 + NUM_GLOBAL_COORD_CHANNELS_POU:
                # decoder_cell_coords: false -> the decoder does not get the 99 cell-relative
                # channels (zeroed; tensor layout unchanged)
                t_coords = t_coords.clone()
                t_coords[..., -(99 + NUM_GLOBAL_COORD_CHANNELS_POU) : -NUM_GLOBAL_COORD_CHANNELS_POU] = 0.0

#            print(f"READOUT skip check: stream={stream_name} step={step} n_coords={len(t_coords)}", flush=True)
            if len(t_coords) == 0:
                log_skip("decoder", stream_name, "no target coords")
                continue

            # embed token coords
            tc_embed = self.embed_target_coords[stream_name]
            tc_tokens = checkpoint(tc_embed, t_coords, use_reentrant=False)

            # skip when coordinate embeddings yields nan (i.e. the coord embedding network diverged)
            if torch.isnan(tc_tokens).any():
                logger.warning(
                    (
                        f"Skipping prediction for {stream_name} because",
                        f" of {torch.isnan(tc_tokens).sum()} NaN in tc_tokens.",
                    )
                )
                log_skip("decoder", stream_name, "NaN in target coord embedding")
                pred = torch.tensor([], device=tc_tokens.device)

            # skip empty lengths
            elif tc_tokens.shape[0] == 0:
                log_skip("decoder", stream_name, "empty target coord embedding")
                pred = torch.tensor([], device=tc_tokens.device)

            else:
                # lens for varlen attention
                tcls = torch.cat(
                    [
                        sample.streams_data[stream_name].target_coords_lens[step]
                        for sample in batch.samples
                    ]
                )
                tcs_lens = torch.cat([torch.zeros(1, dtype=torch.int32, device=tcls.device), tcls])

                # stochastic.point_noise: per-point noise of the current member, added to the
                # query (zero-initialised network -> no change at initialisation)
                _ln = getattr(self, "latent_noise", None)
                if _ln is not None and _ln.point_noise is not None:
                    _lvl_pn = getattr(self.encoder, "stream_encode_level", {}).get(
                        stream_name, _finest
                    )
                    if _lvl_pn == _ln.level:
                        _term = _ln.point_term(
                            stream_name, t_coords_full, tcs_lens, batch_size,
                            self.domain_pyramid.domain(_lvl_pn),
                        )
                        if _term is not None:
                            tc_tokens = tc_tokens + _term.to(tc_tokens.dtype)

                # Target cells of this stream live at its ENCODE level (that is the
                # level it was tokenized at, so tcs_lens has one entry per cell of
                # that level). `s` is the latent layout at that level; it was
                # previously referenced here without ever being defined (NameError
                # for decoder_type "Linear" and for pou_blend).
                enc_lvl = getattr(self.encoder, "stream_encode_level", {}).get(
                    stream_name, _finest
                )
                toks_enc = (
                    tokens
                    if enc_lvl == _finest
                    else tokens_lvl[enc_lvl][:, self.num_aux_tokens :]
                )
                ncells_enc = len(self.domain_pyramid.domain(enc_lvl))
                s = [batch_size, ncells_enc, self.cf.ae_local_num_queries, toks_enc.shape[-1]]

                # decoder_rope_2D: map positions of the target points and of the latent
                # cells they read (same order as the KV pool: fine 1-ring, then the parent's
                # 1-ring at every coarser decode level)
                rope = None
                if self.cf.get("decoder_rope_2D", False) and self.cf.decoder_type != "Linear":
                    _base = _finest if len(dec_levels) != 1 else dec_levels[0]
                    _coarse_lvls = (
                        [lvl for lvl in dec_levels if lvl != _finest]
                        if len(dec_levels) != 1 else []
                    )
                    rope = self._dec_rope_inputs(
                        stream_name, t_coords, tcs_lens, batch_size, _base, _coarse_lvls,
                        model_params,
                    )

                if self.cf.decoder_type == "Linear":
                    # one latent row per target cell (BilinearDecoder repeats row i
                    # tcs_lens[i+1] times)
                    lin_latent = toks_enc.reshape(-1, s[-1])  # collapse batch and token dims
                    assert lin_latent.shape[0] == batch_size * ncells_enc, (
                        "decoder_type 'Linear' needs one latent token per cell "
                        f"(ae_local_num_queries == 1); got {lin_latent.shape[0]} rows for "
                        f"{batch_size * ncells_enc} cells"
                    )
                    pred = self.target_token_engines[stream_name](
                        tc_tokens,
                        lin_latent,
                        tcs_lens,
                    ).unsqueeze(0)  # add ensemble dim: shape is then [1, preds_per_coord, channels]

                elif self.cf.get("pou_blend", False):
                    # Partition-of-unity readout blend: evaluates the readout
                    # under the (up to 4) HEALPix bilinear-interpolation pixels
                    # of each target point and combines with the bilinear
                    # weights, which are continuous across cell boundaries by
                    # construction. Removes the grid-imprint artifacts caused
                    # by the hard 9-cell pool switch at cell edges.
                    # Config: pou_blend: true  (no other parameters, no
                    # retraining required -- architecture is unchanged).
                    # pou_blend blends single-level 1-ring pools; a stream that also
                    # reads coarser levels would silently lose that context here.
                    coarse = []
                    if len(dec_levels) != 1:
                        # multi-level: each candidate cell also sees its parent's
                        # coarse 1-ring, as in the standard multi-level readout
                        if enc_lvl != _finest:
                            raise NotImplementedError(
                                f"pou_blend: stream {stream_name!r} encodes at level "
                                f"{enc_lvl} but decodes from {dec_levels}; multi-level "
                                "pou_blend needs the stream's target cells at the finest level."
                            )
                        for lvl in dec_levels:
                            if lvl == _finest:
                                continue
                            mp_c = (model_params.params_for(lvl)
                                    if hasattr(model_params, "params_for") else model_params)
                            nc = len(self.domain_pyramid.domain(lvl))
                            toks_c = tokens_lvl[lvl][:, self.num_aux_tokens :]
                            coarse.append(dict(
                                tokens=toks_c.reshape(batch_size * nc, toks_c.shape[-1]),
                                nbours=mp_c.hp_nbours,
                                poc=torch.as_tensor(
                                    self.domain_pyramid.parent_of_child(lvl, _finest),
                                    dtype=torch.long,
                                ),
                                nc=nc,
                            ))
                    pred = self._pou_predict(
                        stream_name=stream_name,
                        tc_tokens=tc_tokens,
                        t_coords=t_coords,
                        tcs_lens=tcs_lens,
                        tokens=toks_enc,
                        s=s,
                        batch_size=batch_size,
                        domain=self.domain_pyramid.domain(enc_lvl),
                        coarse=coarse,
                        nbours_fine=(model_params.params_for(enc_lvl)
                                     if hasattr(model_params, "params_for")
                                     else model_params).hp_nbours.long(),
                        rope=rope,
                    )

                else:
                    rope_kw = {}
                    if rope is not None:
                        assert rope["table"].shape[0] * rope["table"].shape[1] * batch_size == (
                            tokens_nbors.shape[0]
                        ), (
                            f"decoder_rope_2D ({stream_name}): {tokens_nbors.shape[0]} latent "
                            f"tokens but positions for {batch_size} x {tuple(rope['table'].shape[:2])}"
                        )
                        rope_kw = dict(
                            rope_q=rope["q"],
                            rope_kv=rope["table"].repeat(batch_size, 1, 1).reshape(-1, 2),
                        )
                    tc_tokens = self.target_token_engines[stream_name](
                        latent=tokens_nbors,
                        output=tc_tokens,
                        latent_lens=tokens_nbors_lens,
                        output_lens=tcs_lens,
                        coordinates=t_coords,
                        **rope_kw,
                    )

                    # final prediction head to map back to physical space
                    pred = self.pred_heads[stream_name](tc_tokens)

            # opt-in, evaluation only: is there a pattern repeated inside every cell?
            if (
                self.cf.get("cell_pattern_diag", False)
                and not self.training
                and pred.dim() == 3
                and pred.shape[1] == t_coords.shape[0]
                and pred.shape[1] > 0
            ):
                _lvl = getattr(self.encoder, "stream_encode_level", {}).get(
                    stream_name, self.domain_pyramid.finest
                )
                try:
                    _dom = self.domain_pyramid.domain(_lvl) if _lvl is not None else None
                except Exception:
                    _dom = None
                self._cell_pattern_diag(stream_name, pred, t_coords_full, tcs_lens, domain=_dom)

            # recover batch dimension (ragged, so as list)
            pred = torch.split(pred, t_coords_lens, dim=1)
            output.add_physical_prediction(step, stream_name, pred)

        return output
