import numpy as np
import pandas as pd
import torch
from astropy_healpix.healpy import ang2pix
from torch import Tensor

from weathergen.common.io import IOReaderData
from weathergen.datasets.utils import (
    locs_to_cell_coords_ctrs,
    locs_to_ctr_coords,
    r3tos2,
    s2tor3,
)

# smooth global position of a target point on the unit sphere (x, y, z), appended after the
# 99 cell-relative channels when `decoder_global_coords` is on (cristianl/metno-develop 272694d).
# Must stay in sync with MultiStreamDataSampler.get_targets_coords_size().
NUM_GLOBAL_COORD_CHANNELS = 3
DEFAULT_ABS_COORDS_NUM_FREQS = 10
CELL_POINT_NAMES = ("south_vertex", "east_vertex", "north_vertex", "west_vertex", "center")
VALID_ABS_COORDS = (False, True, "sincos_deg", "geoinfo", "r3", "r3_fourier")


def _parse_target_coords_cfg(target_coords_cfg: dict | None) -> tuple:
    """Validate and unpack per-stream ``target_coords`` config (aligned with upstream PR #3116)."""
    cfg = target_coords_cfg or {}
    abs_coords = cfg.get("abs_coords", False)
    if abs_coords not in VALID_ABS_COORDS:
        raise ValueError(
            f"target_coords.abs_coords must be one of {VALID_ABS_COORDS}, got {abs_coords!r}"
        )
    num_freqs = int(cfg.get("abs_coords_num_freqs", DEFAULT_ABS_COORDS_NUM_FREQS))
    if abs_coords == "r3_fourier" and num_freqs < 1:
        raise ValueError(f"target_coords.abs_coords_num_freqs must be >= 1, got {num_freqs}")

    lcfg = cfg.get("local_coords", {}) or {}
    ref_points = lcfg.get("relative_to_reference_point", "all")
    if ref_points is not False and ref_points != "all":
        ref_points = list(ref_points)
        unknown = [p for p in ref_points if p not in CELL_POINT_NAMES]
        if unknown:
            raise ValueError(
                f"target_coords.local_coords.relative_to_reference_point contains unknown "
                f"entries {unknown!r}; expected subset of {CELL_POINT_NAMES}"
            )
    cell_shape = bool(lcfg.get("cell_shape", True))
    rel_nbors = bool(lcfg.get("relative_to_nbors", True))
    normalization = lcfg.get("normalization", None)
    if normalization is not None:
        normalization = bool(normalization)
    return abs_coords, num_freqs, ref_points, cell_shape, rel_nbors, normalization


def compute_target_coords_size(
    geoinfo_size: int,
    target_coords_cfg: dict | None = None,
    global_coords: bool = False,
) -> int:
    """Return total decoder target coordinate channel count for a stream."""
    abs_coords, num_freqs, ref_points, cell_shape, rel_nbors, _ = _parse_target_coords_cfg(
        target_coords_cfg
    )
    # 1 (stream_id) + 5 (time encoding) + geoinfos
    size = 1 + 5 + geoinfo_size
    if abs_coords in (True, "sincos_deg"):
        size += 4
    elif abs_coords == "r3_fourier":
        size += 6 * num_freqs

    if ref_points == "all":
        size += 5 * 3
    elif ref_points is not False:
        size += 3 * len(ref_points)
    if cell_shape:
        size += 5 * (4 * 3)
    if rel_nbors:
        size += 8 * 3

    # unit-sphere R3 position always goes in the last 3 channels when enabled
    if global_coords or abs_coords in ("r3", "r3_fourier"):
        size += NUM_GLOBAL_COORD_CHANNELS
    return size


def _r3_fourier_features(target_coords_r3: torch.Tensor, num_freqs: int) -> torch.Tensor:
    """Smooth multi-frequency Fourier features of unit-sphere (x, y, z) coordinates."""
    freqs = 2.0 ** torch.arange(num_freqs, device=target_coords_r3.device, dtype=torch.float32)
    angles = target_coords_r3.float().unsqueeze(-1) * (freqs * np.pi)  # (N, 3, F)
    return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1).flatten(-2, -1)


# on some clusters our numpy version is pinned to be 1.x.x where the np.argsort does not
# the stable=True argument
numpy_argsort_args = {"stable": True} if int(np.__version__.split(".")[0]) >= 2 else {}


def theta_phi_to_standard_coords(coords):
    thetas = ((90.0 - coords[:, 0]) / 180.0) * np.pi
    phis = ((coords[:, 1] + 180.0) / 360.0) * 2.0 * np.pi

    return thetas, phis


def encode_times_source(times, time_win) -> torch.tensor:
    """Encode times in the format used for source

    Return:
        len(times) x 5
    """
    # assemble tensor as fed to the network, combining geoinfo and data
    fp32 = torch.float32
    dt = pd.to_datetime(times)
    dt_win = pd.to_datetime(time_win)
    dt_delta = dt - dt_win[0]
    year = np.atleast_1d(dt.year)
    dayofyear = np.atleast_1d(dt.dayofyear)
    minutes = np.atleast_1d(dt.hour * 60 + dt.minute)
    delta_seconds = np.atleast_1d(dt_delta.seconds)
    time_tensor = torch.cat(
        (
            torch.tensor(year, dtype=fp32).unsqueeze(1),
            torch.tensor(dayofyear, dtype=fp32).unsqueeze(1),
            torch.tensor(minutes, dtype=fp32).unsqueeze(1),
            torch.tensor(delta_seconds, dtype=fp32).unsqueeze(1),
            torch.tensor(delta_seconds, dtype=fp32).unsqueeze(1),
        ),
        1,
    )

    # normalize
    time_tensor[..., 0] /= 2100.0
    time_tensor[..., 1] = time_tensor[..., 1] / 365.0
    time_tensor[..., 2] = time_tensor[..., 2] / 1440.0
    time_tensor[..., 3] = np.sin(time_tensor[..., 3] / (12.0 * 3600.0) * 2.0 * np.pi)
    time_tensor[..., 4] = np.cos(time_tensor[..., 4] / (12.0 * 3600.0) * 2.0 * np.pi)

    return time_tensor


def encode_times_target(times, time_win) -> torch.tensor:
    """Encode times in the format used for target (relative time in window)

    Return:
        len(times) x 5
    """
    dt = pd.to_datetime(times)
    dt_win = pd.to_datetime(time_win)
    # for target only provide local time
    dt_delta = torch.tensor(np.atleast_1d((dt - dt_win[0]).seconds), dtype=torch.float32).unsqueeze(
        1
    )
    time_tensor = torch.cat(
        (
            dt_delta,
            dt_delta,
            dt_delta,
            dt_delta,
            dt_delta,
        ),
        1,
    )

    # normalize
    time_tensor[..., 0] = np.sin(time_tensor[..., 0] / (12.0 * 3600.0) * 2.0 * np.pi)
    time_tensor[..., 1] = np.cos(time_tensor[..., 1] / (12.0 * 3600.0) * 2.0 * np.pi)
    time_tensor[..., 2] = np.sin(time_tensor[..., 2] / (12.0 * 3600.0) * 2.0 * np.pi)
    time_tensor[..., 3] = np.cos(time_tensor[..., 3] / (12.0 * 3600.0) * 2.0 * np.pi)
    time_tensor[..., 4] = np.sin(time_tensor[..., 4] / (12.0 * 3600.0) * 2.0 * np.pi)

    # We add + 0.5 as for datasets with regular time steps we otherwise very often get 0 as the
    # first time and to prevent too many zeros in the input
    return time_tensor + 0.5


def hpy_cell_splits(coords: torch.tensor, hl: int, domain=None):
    """Compute healpix cell id for each coordinate on given level hl

    If a regional `domain` is given, points outside it are dropped and the returned
    list is indexed by COMPACT cell index (position in domain.active_cells), not by
    global nested index. The per-cell point indices always refer to the ORIGINAL
    (unfiltered) point numbering, since they are later used to index rdata arrays.

    Returns
      hpy_idxs_ord_split : list of per cell indices into thetas,phis,posr3
      thetas : thetas in rad
      phis : phis in rad
    """
    thetas, phis = theta_phi_to_standard_coords(coords)
    # healpix cells for all points (global nested indexing)
    hpy_idxs = ang2pix(2**hl, thetas, phis, nest=True)

    if domain is not None and not domain.is_global:
        # keep_idxs maps positions in the filtered arrays back to original point ids
        keep_idxs = np.flatnonzero(domain.inside_mask(hpy_idxs))
        hpy_idxs = domain.remap(hpy_idxs[keep_idxs])
        num_cells = len(domain)
    else:
        keep_idxs = None
        num_cells = 12 * 4**hl

    # extract information to split according to cells by first sorting and then finding split idxs
    hpy_idxs_ord = np.argsort(hpy_idxs, **numpy_argsort_args)
    splits = np.flatnonzero(np.diff(hpy_idxs[hpy_idxs_ord]))

    # extract per cell data
    hpy_idxs_ord_temp = np.split(hpy_idxs_ord, splits + 1)
    hpy_idxs_ord_split = [np.array([], dtype=np.int64) for _ in range(num_cells)]
    # TODO: split smarter (with a augmented splits list?) so that this loop is not needed
    if len(hpy_idxs) > 0:
        for b, x in zip(np.unique(hpy_idxs[hpy_idxs_ord]), hpy_idxs_ord_temp, strict=True):
            hpy_idxs_ord_split[b] = x if keep_idxs is None else keep_idxs[x]

    return (hpy_idxs_ord_split, thetas, phis)


def hpy_splits(
    coords: torch.Tensor,
    hl: int,
    token_size: int,
    pad_tokens: bool,
    offset_step: int = 0,
    domain=None,
) -> tuple[list[torch.Tensor], list[torch.Tensor], torch.Tensor]:
    """Compute healpix cell for each data point and splitting information per cell;
       when the token_size is exceeded then splitting based on lat is used;
       tokens can be padded

    Return :
        idxs_ord : flat list of indices (to data points) per healpix cell
        idxs_ord_lens : lens of lists per cell
        (so that data[idxs_ord].split( idxs_ord_lens) provides per cell data)
    """

    # list of data points per healpix cell
    (hpy_idxs_ord_split, thetas, phis) = hpy_cell_splits(coords, hl, domain)

    # if token_size is exceeed split based on latitude
    # TODO: split by hierarchically traversing healpix scheme
    thetas_sorted = [torch.argsort(thetas[idxs], stable=True) for idxs in hpy_idxs_ord_split]
    # remainder for padding to token size
    if pad_tokens:
        rem = [
            token_size - (len(idxs) % token_size if len(idxs) % token_size != 0 else token_size)
            for idxs in hpy_idxs_ord_split
        ]
    else:
        rem = np.zeros(len(hpy_idxs_ord_split), dtype=np.int32)

    # helper variables to split according to cells
    # pad to token size *and* offset by +1 to account for the index 0 that is added for the padding
    offset = (1 if pad_tokens else 0) + offset_step
    int32 = torch.int32
    idxs_ord = [
        list(
            torch.split(
                torch.cat(
                    (torch.from_numpy(np.take(idxs, ts) + offset), torch.zeros(r, dtype=int32))
                ),
                token_size,
            )
        )
        if len(idxs) > 0
        else []
        for idxs, ts, r in zip(hpy_idxs_ord_split, thetas_sorted, rem, strict=True)
    ]

    # extract length and flatten nested list
    idxs_ord_lens = [[len(a) for a in aa] for aa in idxs_ord]

    return idxs_ord, idxs_ord_lens


def tokenize_space(
    rdata,
    token_size,
    hl,
    pad_tokens=True,
    offset_step=0,
    domain=None,
):
    """Process one window into tokens"""

    # idx_ord_lens is length is number of tokens per healpix cell
    idxs_ord, idxs_ord_lens = hpy_splits(
        rdata.coords, hl, token_size, pad_tokens, offset_step, domain
    )

    return idxs_ord, idxs_ord_lens


def tokenize_spacetime(
    rdata,
    token_size,
    hl,
    pad_tokens=True,
    domain=None,
):
    """Tokenize respecting an intrinsic time step in the data, i.e. each time step is tokenized
    separately
    """

    num_healpix_cells = 12 * 4**hl if domain is None else len(domain)
    idxs_cells = [[] for _ in range(num_healpix_cells)]
    idxs_cells_lens = [[] for _ in range(num_healpix_cells)]

    offset_step = 0
    t_unique = np.unique(rdata.datetimes)
    for _, t in enumerate(t_unique):
        # data for current time step
        mask = t == rdata.datetimes
        rdata_cur = IOReaderData(
            rdata.coords[mask], rdata.geoinfos[mask], rdata.data[mask], rdata.datetimes[mask]
        )
        idxs_cur, idxs_cur_lens = tokenize_space(
            rdata_cur, token_size, hl, pad_tokens, offset_step, domain
        )

        # collect data for all time steps
        idxs_cells = [t + tc for t, tc in zip(idxs_cells, idxs_cur, strict=True)]
        idxs_cells_lens = [t + tc_l for t, tc_l in zip(idxs_cells_lens, idxs_cur_lens, strict=True)]
        offset_step += mask.sum()

    return idxs_cells, idxs_cells_lens


def tokenize_apply_mask_source(
    idxs_cells,
    idxs_cells_lens,
    mask_tokens,
    mask_channels,
    stream_id,
    rdata,
    time_win,
    hpy_verts_rots,
    enc_time,
):
    """
    Apply masking to the data.

    Conceptually, the data is a matrix with the rows corresponding to data points / tokens and
    the cols the channels. Thereby mask_tokens acts on the rows, grouped according to the tokens as
    specified in idxs_cells and mask_channels acts on the columns.

    """

    def return_empty(rdata, idxs_cells_lens):
        tokens_cells = [torch.tensor([])]
        tokens_per_cell = torch.zeros(len(idxs_cells_lens), dtype=torch.int32)
        return tokens_cells, tokens_per_cell

    # convert to token level, forgetting about cells
    idxs_tokens = [i for t in idxs_cells for i in t]
    idxs_lens = [i for t in idxs_cells_lens for i in t]

    # apply spatial masking on a per token level
    if mask_tokens is None:
        return return_empty(rdata, idxs_cells_lens)

    # filter tokens using mask to obtain flat per data point index list
    idxs_data = [t for t, m in zip(idxs_tokens, mask_tokens, strict=True) if m]

    if len(idxs_data) == 0:
        return return_empty(rdata, idxs_cells_lens)

    idxs_data = torch.cat(idxs_data)
    # filter list of token lens using mask and obtain flat list for splitting
    idxs_data_lens = torch.tensor([t for t, m in zip(idxs_lens, mask_tokens, strict=True) if m])

    # pad with zero at the begining of the conceptual 2D data tensor:
    # idxs_cells -> idxs_tokens -> idxs_data has been prepared so
    # that the zero-index is used to add the padding to the tokens to ensure fixed size
    times_enc = enc_time(rdata.datetimes, time_win)
    zeros_like = torch.zeros_like
    datetimes_enc_padded = torch.cat([zeros_like(times_enc[0]).unsqueeze(0), times_enc])
    geoinfos_padded = torch.cat([zeros_like(rdata.geoinfos[0]).unsqueeze(0), rdata.geoinfos])
    coords_padded = torch.cat([zeros_like(rdata.coords[0]).unsqueeze(0), rdata.coords])
    data_padded = torch.cat([zeros_like(rdata.data[0]).unsqueeze(0), rdata.data])

    # apply mask
    datetimes = datetimes_enc_padded[idxs_data]
    geoinfos = geoinfos_padded[idxs_data]
    coords = coords_padded[idxs_data]
    data = data_padded[idxs_data]

    if mask_channels is not None:
        assert False, "to be implemented"
        # data = data_padded[ : channel_mask]

    # local coords
    num_tokens_per_cell = [len(idxs) for idxs in idxs_cells_lens]
    mask_tokens_per_cell = torch.split(torch.from_numpy(mask_tokens), num_tokens_per_cell)
    tokens_per_cell = torch.tensor([t.sum() for t in mask_tokens_per_cell])
    masked_points_per_cell = torch.tensor(
        [
            torch.tensor([len(t) for t, m in zip(tt, mm, strict=False) if m]).sum()
            for tt, mm in zip(idxs_cells, mask_tokens_per_cell, strict=False)
        ]
    ).to(dtype=torch.int32)
    coords_local = get_source_coords_local(coords, hpy_verts_rots, masked_points_per_cell)

    # create tensor that contains all data
    stream_ids = torch.full([len(datetimes), 1], stream_id, dtype=torch.float32)
    tokens = torch.cat((stream_ids, datetimes, coords_local, geoinfos, data), 1)

    # split up tensor into tokens
    # TODO: idxs_data_lens is currently only defined when mask_tokens is not None
    idxs_data_lens = idxs_data_lens.tolist()
    tokens_cells = torch.split(tokens, idxs_data_lens)

    return tokens_cells, tokens_per_cell


def tokenize_apply_mask_target(
    stream_id,
    hl,
    idxs_cells,
    idxs_cells_lens,
    mask_tokens,
    mask_channels,
    rdata,
    time_win,
    hpy_verts_rots,
    hpy_verts_local,
    hpy_nctrs,
    enc_time,
    verts_diff_norm_factors=None,
    global_coords: bool = False,
    target_coords_cfg: dict | None = None,
):
    """
    Apply masking to the data.

    Conceptually, the data is a matrix with the rows corresponding to data points / tokens and
    the cols the channels. Thereby mask_tokens acts on the rows, grouped according to the tokens as
    specified in idxs_cells and mask_channels acts on the columns.

    """

    def return_empty(rdata, idxs_cells_lens):
        do = torch.zeros([0, rdata.data.shape[-1]])
        coords = torch.zeros([0, rdata.coords.shape[-1]])
        dt = np.array([], dtype=np.datetime64)
        masked_points_per_cell = torch.zeros(len(idxs_cells_lens), dtype=torch.int32)
        # data, datetimes, coords, coords_local, masked_points_per_cell
        return do, dt, coords, coords, masked_points_per_cell

    # convert to token level, forgetting about cells
    idxs_tokens = [i for t in idxs_cells for i in t]
    idxs_lens = [i for t in idxs_cells_lens for i in t]

    # apply spatial masking on a per token level
    if mask_tokens is None:
        return return_empty(rdata, idxs_cells_lens)

    # filter tokens using mask to obtain flat per data point index list
    idxs_data = [t for t, m in zip(idxs_tokens, mask_tokens, strict=True) if m]

    if len(idxs_data) == 0:
        return return_empty(rdata, idxs_cells_lens)

    idxs_data = torch.cat(idxs_data)

    # apply mask
    datetimes = np.atleast_1d(rdata.datetimes[idxs_data])
    datetimes_enc = enc_time(datetimes, time_win)
    geoinfos = rdata.geoinfos[idxs_data]
    coords = rdata.coords[idxs_data]
    data = rdata.data[idxs_data]

    if mask_channels is not None:
        assert False, "to be implemented"
        # data = data_padded[ : channel_mask]

    num_tokens_per_cell = [len(idxs) for idxs in idxs_cells_lens]
    mask_tokens_per_cell = torch.split(torch.from_numpy(mask_tokens), num_tokens_per_cell)
    masked_points_per_cell = torch.tensor(
        [
            torch.tensor([len(t) for t, m in zip(tt, mm, strict=False) if m]).sum()
            for tt, mm in zip(idxs_cells, mask_tokens_per_cell, strict=False)
        ]
    ).to(dtype=torch.int32)

    # compute encoding of target coordinates used in prediction network
    if torch.tensor(idxs_lens).sum() > 0:
        coords_local = get_target_coords_local(
            stream_id,
            hl,
            masked_points_per_cell,
            coords,
            geoinfos,
            datetimes_enc,
            hpy_verts_rots,
            hpy_verts_local,
            hpy_nctrs,
            verts_diff_norm_factors,
            global_coords=global_coords,
            target_coords_cfg=target_coords_cfg,
        )
        coords_local.requires_grad = False
    else:
        coords_local = torch.tensor([])

    return data, datetimes, coords, coords_local, masked_points_per_cell


def get_source_coords_local(
    coords: Tensor,
    hpy_verts_rots: Tensor,
    masked_points_per_cell,
) -> list[Tensor]:
    """Compute simple local coordinates for a set of 3D positions on the unit sphere."""

    # remove padding from coords
    posr3 = s2tor3(*theta_phi_to_standard_coords(coords))
    posr3[0, 0] = 0.0
    posr3[0, 1] = 0.0
    posr3[0, 2] = 0.0

    rots = torch.repeat_interleave(hpy_verts_rots, masked_points_per_cell, dim=0)
    # BMM only works for b x n x m and b x m x 1
    # adding a dummy dimension to posr3
    vec_rot = torch.bmm(rots, posr3.unsqueeze(-1)).squeeze(-1)
    vec_scaled = r3tos2(vec_rot).to(torch.float32)

    # TODO: vec_scaled are small -> should they be normalized/rescaled?

    return vec_scaled


def normalize_lcoords(lcoords: torch.Tensor, verts_diff_norm_factors) -> torch.Tensor:
    """z-score consecutive xyz triplets of local relative coords (shape <..., 3k>) with
    (mean, std) of shape [3]; returned unchanged if verts_diff_norm_factors is None."""
    if verts_diff_norm_factors is None:
        return lcoords
    mean, std = verts_diff_norm_factors
    shape = lcoords.shape
    lcoords = lcoords.reshape(*shape[:-1], -1, 3)
    lcoords = (lcoords - mean.to(lcoords.dtype)) / std.to(lcoords.dtype)
    return lcoords.reshape(shape)


def get_target_coords_local(
    stream_id,
    hlc,
    masked_points_per_cell,
    coords,
    target_geoinfos,
    target_times,
    verts_rots,
    verts_local,
    nctrs,
    verts_diff_norm_factors=None,
    global_coords: bool = False,
    target_coords_cfg: dict | None = None,
):
    """Generate target coordinates for the decoder.

    By default (``target_coords_cfg=None``), reproduces the legacy layout:
    ``[stream_id, target_times, target_geoinfos, 99 cell-relative channels, (optional R3)]``.
    When ``target_coords_cfg`` is provided (aligned with upstream PR #3116), absolute and local
    coordinate subsets can be toggled per stream; when ``global_coords`` is True or
    ``abs_coords`` is ``"r3"`` / ``"r3_fourier"``, the smooth unit-sphere position ``(x, y, z)``
    is always placed in the last 3 channels.
    """

    target_coords = s2tor3(*theta_phi_to_standard_coords(coords))
    tcs = torch.split(target_coords, masked_points_per_cell.tolist())

    if target_coords.shape[0] == 0:
        return torch.tensor([])

    assert len(verts_rots) == 5, "expected rotations for verts00, 10, 11, 01, mm"

    abs_coords, num_freqs, ref_points, cell_shape, rel_nbors, cfg_norm = _parse_target_coords_cfg(
        target_coords_cfg
    )
    # Per-stream normalization overrides global verts_diff_norm_factors when explicitly set
    norm_factors = None if cfg_norm is False else verts_diff_norm_factors

    ref = torch.tensor([1.0, 0.0, 0.0])
    use_legacy_layout = target_coords_cfg is None

    if use_legacy_layout:
        a = torch.zeros(
            [
                *target_coords.shape[:-1],
                1
                + target_geoinfos.shape[1]
                + target_times.shape[1]
                + 5 * (3 * 5)
                + 3 * 8
                + (NUM_GLOBAL_COORD_CHANNELS if global_coords else 0),
            ]
        )
        a[..., 0] = stream_id
        geoinfo_offset = 1
        a[..., geoinfo_offset : geoinfo_offset + target_times.shape[1]] = target_times
        geoinfo_offset += target_times.shape[1]
        a[..., geoinfo_offset : geoinfo_offset + target_geoinfos.shape[1]] = target_geoinfos
        geoinfo_offset += target_geoinfos.shape[1]

        tcs_lens = torch.tensor([tt.shape[0] for tt in tcs], dtype=torch.int32)
        tcs_lens_mask = tcs_lens > 0
        tcs_lens = tcs_lens[tcs_lens_mask]

        vls = torch.cat(
            [
                vl.repeat([tt, 1, 1])
                for tt, vl in zip(tcs_lens, verts_local[tcs_lens_mask], strict=False)
            ],
            0,
        )
        vls = vls.transpose(0, 1)

        nvl = vls.shape[-1]
        for iv, rots in enumerate(verts_rots):
            zi = iv * (3 + nvl)
            a[..., (geoinfo_offset + zi) : (geoinfo_offset + zi + 3)] = normalize_lcoords(
                ref - locs_to_cell_coords_ctrs(rots, tcs), norm_factors
            )
            zi += 3
            a[..., (geoinfo_offset + zi) : (geoinfo_offset + zi + nvl)] = normalize_lcoords(
                vls[iv], norm_factors
            )

        tcs_ctrs = torch.cat([ref - torch.cat(locs_to_ctr_coords(c, tcs)) for c in nctrs], -1)
        zi = 75
        a[..., (geoinfo_offset + zi) : (geoinfo_offset + zi + (3 * 8))] = normalize_lcoords(
            tcs_ctrs, norm_factors
        )

        if global_coords:
            zi = 99
            a[..., (geoinfo_offset + zi) : (geoinfo_offset + zi + NUM_GLOBAL_COORD_CHANNELS)] = (
                target_coords
            )

        return a

    # Configurable layout (PR #3116 schema + r3 / r3_fourier)
    n_pts = target_coords.shape[0]
    features = [
        torch.full((n_pts, 1), stream_id, dtype=torch.float32, device=target_times.device),
        target_times.to(torch.float32),
        target_geoinfos.to(torch.float32),
    ]

    if abs_coords in (True, "sincos_deg"):
        lat_lon = coords if abs_coords == "sincos_deg" else torch.deg2rad(coords)
        features.extend(
            [
                torch.sin(lat_lon[:, [0]]).to(torch.float32),
                torch.cos(lat_lon[:, [0]]).to(torch.float32),
                torch.sin(lat_lon[:, [1]]).to(torch.float32),
                torch.cos(lat_lon[:, [1]]).to(torch.float32),
            ]
        )
    elif abs_coords == "r3_fourier":
        features.append(_r3_fourier_features(target_coords, num_freqs))

    cell_points_rots = dict(zip(CELL_POINT_NAMES, verts_rots, strict=True))
    if ref_points is not False:
        rot_names = list(CELL_POINT_NAMES) if ref_points == "all" else ref_points
        for name in rot_names:
            lcoord = ref - locs_to_cell_coords_ctrs(cell_points_rots[name], tcs)
            features.append(normalize_lcoords(lcoord, norm_factors).to(torch.float32))

    if cell_shape:
        tcs_lens = torch.tensor([tt.shape[0] for tt in tcs], dtype=torch.int32)
        tcs_lens_mask = tcs_lens > 0
        tcs_lens = tcs_lens[tcs_lens_mask]
        vls = torch.cat(
            [
                vl.repeat([tt, 1, 1])
                for tt, vl in zip(tcs_lens, verts_local[tcs_lens_mask], strict=False)
            ],
            0,
        )
        features.append(normalize_lcoords(vls.flatten(1, 2), norm_factors).to(torch.float32))

    if rel_nbors:
        tcs_ctrs = torch.cat([ref - torch.cat(locs_to_ctr_coords(c, tcs)) for c in nctrs], -1)
        nbors_factors = (
            (2.0 * norm_factors[0], 2.0 * norm_factors[1]) if norm_factors is not None else None
        )
        features.append(normalize_lcoords(tcs_ctrs, nbors_factors).to(torch.float32))

    # Keep smooth unit-sphere (x, y, z) in the last 3 channels when requested
    if global_coords or abs_coords in ("r3", "r3_fourier"):
        features.append(target_coords.to(torch.float32))

    return torch.cat(features, dim=-1)
