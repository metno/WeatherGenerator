# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Unit tests for continuous target coordinates (PR #3116 schema) and radial-window decoding."""

import math
import sys
from types import ModuleType
from unittest.mock import patch

import astropy_healpix as hp
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from weathergen.datasets.tokenizer_utils import (  # noqa: E402
    NUM_GLOBAL_COORD_CHANNELS,
    compute_target_coords_size,
    get_target_coords_local,
)
from weathergen.datasets.utils import healpix_verts_rots  # noqa: E402

try:
    import flash_attn  # noqa: F401
except ImportError:
    _flash_attn_stub = ModuleType("flash_attn")
    _flash_attn_stub.flash_attn_func = None
    _flash_attn_stub.flash_attn_varlen_func = None
    with patch.dict(sys.modules, {"flash_attn": _flash_attn_stub}):
        from weathergen.model.attention import (
            MultiCrossAttentionHeadVarlen,
            compute_radial_window,
        )
else:
    from weathergen.model.attention import (
        MultiCrossAttentionHeadVarlen,
        compute_radial_window,
    )


def _dummy_tokenizer_tables(hl: int = 2):
    """Build minimal HEALPix vertex/rotation tables for get_target_coords_local tests."""
    verts00, rots00 = healpix_verts_rots(hl, 0.0, 0.0)
    verts10, rots10 = healpix_verts_rots(hl, 1.0, 0.0)
    verts11, rots11 = healpix_verts_rots(hl, 1.0, 1.0)
    verts01, rots01 = healpix_verts_rots(hl, 0.0, 1.0)
    vertsmm, rotsmm = healpix_verts_rots(hl, 0.5, 0.5)
    verts_rots = [r.float() for r in (rots00, rots10, rots11, rots01, rotsmm)]

    ref = torch.tensor([1.0, 0.0, 0.0])
    transforms = [
        ([verts10, verts11, verts01, vertsmm], rots00),
        ([verts00, verts11, verts01, vertsmm], rots10),
        ([verts00, verts10, verts01, vertsmm], rots11),
        ([verts00, verts10, verts11, vertsmm], rots01),
        ([verts00, verts10, verts11, verts01], rotsmm),
    ]
    verts_local = []
    for _verts, rot in transforms:
        v = torch.stack(_verts).transpose(0, 1)
        t1 = torch.bmm(rot, v.transpose(-1, -2)).transpose(-2, -1)
        verts_local.append((ref - t1).flatten(1, 2).float())
    verts_local = torch.stack(verts_local).transpose(0, 1)

    nside = 2**hl
    ncells = 12 * nside * nside
    nb = hp.neighbours(np.arange(ncells), nside=nside, order="nested")
    nb = np.where(nb < 0, np.arange(ncells)[None, :], nb)
    nctrs = [rotsmm[nb[i]].float() for i in range(8)]
    return verts_rots, verts_local, nctrs


@pytest.mark.parametrize(
    "cfg,global_coords",
    [
        (None, False),
        (None, True),
        (
            {
                "abs_coords": "r3_fourier",
                "abs_coords_num_freqs": 6,
                "local_coords": {
                    "relative_to_reference_point": False,
                    "cell_shape": False,
                    "relative_to_nbors": False,
                },
            },
            True,
        ),
        (
            {
                "abs_coords": True,
                "local_coords": {
                    "relative_to_reference_point": ["center"],
                    "cell_shape": False,
                    "relative_to_nbors": True,
                    "normalization": True,
                },
            },
            False,
        ),
    ],
)
def test_target_coords_size_matches_tensor(cfg, global_coords):
    hl = 2
    ncells = 12 * (2**hl) ** 2
    verts_rots, verts_local, nctrs = _dummy_tokenizer_tables(hl)
    counts = torch.zeros(ncells, dtype=torch.int32)
    counts[0] = 3
    counts[1] = 2
    n_pts = int(counts.sum())
    coords = torch.tensor(
        [[60.0, 10.0], [60.1, 10.2], [59.9, 9.8], [61.0, 11.0], [61.2, 11.1]],
        dtype=torch.float32,
    )
    geoinfos = torch.randn(n_pts, 4)
    times = torch.randn(n_pts, 5)
    norm_factors = (torch.zeros(3), torch.ones(3))

    out = get_target_coords_local(
        stream_id=2,
        hlc=hl,
        masked_points_per_cell=counts,
        coords=coords,
        target_geoinfos=geoinfos,
        target_times=times,
        verts_rots=verts_rots,
        verts_local=verts_local,
        nctrs=nctrs,
        verts_diff_norm_factors=norm_factors,
        global_coords=global_coords,
        target_coords_cfg=cfg,
    )
    expected = compute_target_coords_size(4, target_coords_cfg=cfg, global_coords=global_coords)
    assert out.shape == (n_pts, expected)
    if global_coords or (cfg and cfg.get("abs_coords") in ("r3", "r3_fourier")):
        norms = out[:, -NUM_GLOBAL_COORD_CHANNELS:].norm(dim=-1)
        assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)


@pytest.mark.parametrize("window", ["wendland", "cosine"])
def test_radial_window_endpoints(window):
    q = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0, 1.5])
    w = compute_radial_window(q, window)
    assert torch.isclose(w[0], torch.tensor(1.0))
    assert torch.isclose(w[4], torch.tensor(0.0), atol=1e-7)
    assert torch.isclose(w[5], torch.tensor(0.0), atol=1e-7)
    assert (w[:-1] >= w[1:]).all()


@pytest.mark.parametrize("window", ["wendland", "cosine"])
def test_radial_cross_attention_continuous_across_healpix_edge(window):
    """Two points separated by epsilon across an hl8 cell edge must decode almost identically."""
    torch.manual_seed(0)
    hl = 8
    nside = 2**hl
    ncells = 12 * nside * nside

    # Pick a MEPS-latitude cell A and one of its immediate edge-sharing neighbours B
    cell_a = int(
        hp.lonlat_to_healpix(
            10.0 * hp.core.u.deg, 60.0 * hp.core.u.deg, nside=nside, order="nested"
        )
    )
    nb_a = [int(x) for x in hp.neighbours(cell_a, nside=nside, order="nested") if x >= 0]
    cell_b = nb_a[0]
    nb_b = [int(x) for x in hp.neighbours(cell_b, nside=nside, order="nested") if x >= 0]

    ring_a = [cell_a] + nb_a
    ring_b = [cell_b] + nb_b
    # Pad both rings to 9 slots with self-fill (and mask duplicates, matching Model)
    while len(ring_a) < 9:
        ring_a.append(cell_a)
    while len(ring_b) < 9:
        ring_b.append(cell_b)

    # Compact local table over only the unique cells in ring_a U ring_b
    uniq = sorted(set(ring_a) | set(ring_b))
    to_local = {c: i for i, c in enumerate(uniq)}
    lon_u, lat_u = hp.healpix_to_lonlat(np.array(uniq), nside=nside, order="nested")
    theta_u = np.pi / 2.0 - lat_u.rad
    phi_u = lon_u.rad
    verts_u = torch.tensor(
        np.stack(
            [
                np.sin(theta_u) * np.cos(phi_u),
                np.sin(theta_u) * np.sin(phi_u),
                np.cos(theta_u),
            ],
            axis=-1,
        ),
        dtype=torch.float32,
    )

    rings = torch.tensor(
        [[to_local[c] for c in ring_a], [to_local[c] for c in ring_b]], dtype=torch.long
    )  # (2, 9)
    kv_valid = torch.ones((2, 9), dtype=torch.bool)
    kv_valid[:, 1:] = rings[:, 1:] != rings[:, :1]

    # Midpoint on the shared edge between A and B, perturbed by +/- eps
    va, vb = verts_u[to_local[cell_a]], verts_u[to_local[cell_b]]
    mid = va + vb
    mid = mid / mid.norm()
    tangent = vb - va
    tangent = tangent / tangent.norm()
    eps = 1e-5
    p1 = mid - eps * tangent
    p1 = p1 / p1.norm()
    p2 = mid + eps * tangent
    p2 = p2 / p2.norm()
    p_r3 = torch.stack([p1, p2], dim=0)  # (2, 3)

    # Same underlying latent state on uniq cells, read through A's vs B's 1-ring
    dim_q, dim_kv, num_heads = 32, 64, 4
    latents_u = torch.randn(len(uniq), dim_kv, requires_grad=True)
    x_kv = latents_u[rings].reshape(-1, dim_kv)
    kv_centres = verts_u[rings]  # (2, 9, 3)

    h_l = math.sqrt(4.0 * math.pi / ncells)
    kv_radii = torch.full((2, 9), 1.0 * h_l, dtype=torch.float32)
    seg_of_pt = torch.tensor([0, 1], dtype=torch.long)

    # Identical continuous query + continuous aux at p1 and p2 (difference only O(eps))
    q_base = torch.randn(1, dim_q)
    x_q = torch.cat([q_base, q_base], dim=0).requires_grad_(True)
    aux = p_r3.clone()

    attn = MultiCrossAttentionHeadVarlen(
        dim_embed_q=dim_q,
        dim_embed_kv=dim_kv,
        num_heads=num_heads,
        with_flash=False,
        dim_aux=3,
        attention_dtype=torch.float32,
        radial_window=window,
        radial_rel_pos=True,
        radial_chunk_size=1,  # also exercises chunking
    )
    out = attn(
        x_q,
        x_kv,
        ada_ln_aux=aux,
        kv_centres=kv_centres,
        kv_radii=kv_radii,
        kv_valid=kv_valid,
        seg_of_pt=seg_of_pt,
        p_r3=p_r3,
    )
    assert out.shape == (2, dim_q)
    assert torch.isfinite(out).all()
    # Crossing the hl8 boundary with different 1-rings produces an O(eps) change, not O(1)
    max_diff = (out[0] - out[1]).abs().max().item()
    assert max_diff < 5e-3, f"Unexpected boundary jump ({window}): max_diff={max_diff}"

    # Verify clean backward pass with no NaNs even though outer keys have log_w = -inf
    out.sum().backward()
    assert torch.isfinite(x_q.grad).all()
    assert torch.isfinite(latents_u.grad).all()
    for p in attn.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()


def test_radial_cross_attention_fallback_and_chunk_invariance():
    """All-outside-cutoff points fall back cleanly without NaNs, and chunking is exact."""
    torch.manual_seed(1)
    dim_q, dim_kv, num_heads = 16, 32, 4
    num_seg, k_max, n_pts = 3, 9, 7
    x_q = torch.randn(n_pts, dim_q)
    x_kv = torch.randn(num_seg * k_max, dim_kv)
    kv_centres = torch.randn(num_seg, k_max, 3)
    kv_centres = kv_centres / kv_centres.norm(dim=-1, keepdim=True)
    # Tiny radius forces fallback on every point
    kv_radii = torch.full((num_seg, k_max), 1e-4, dtype=torch.float32)
    kv_valid = torch.ones((num_seg, k_max), dtype=torch.bool)
    seg_of_pt = torch.tensor([0, 0, 1, 1, 1, 2, 2], dtype=torch.long)
    p_r3 = torch.randn(n_pts, 3)
    p_r3 = p_r3 / p_r3.norm(dim=-1, keepdim=True)

    attn = MultiCrossAttentionHeadVarlen(
        dim_embed_q=dim_q,
        dim_embed_kv=dim_kv,
        num_heads=num_heads,
        with_flash=False,
        attention_dtype=torch.float32,
        radial_window="wendland",
        radial_rel_pos=True,
        radial_chunk_size=1024,
    )
    out_full = attn(
        x_q,
        x_kv,
        kv_centres=kv_centres,
        kv_radii=kv_radii,
        kv_valid=kv_valid,
        seg_of_pt=seg_of_pt,
        p_r3=p_r3,
    )
    assert torch.isfinite(out_full).all()

    attn.radial_chunk_size = 2
    out_chunked = attn(
        x_q,
        x_kv,
        kv_centres=kv_centres,
        kv_radii=kv_radii,
        kv_valid=kv_valid,
        seg_of_pt=seg_of_pt,
        p_r3=p_r3,
    )
    assert torch.allclose(out_full, out_chunked, atol=1e-6)


def test_radial_cross_attention_longitude_equivariant():
    """Rotating (p, kv_centres) in longitude leaves radial cross-attention unchanged."""
    torch.manual_seed(2)
    dim_q, dim_kv, num_heads = 16, 32, 4
    x_q = torch.randn(4, dim_q)
    x_kv = torch.randn(9, dim_kv)
    p_r3 = torch.tensor(
        [[0.5, 0.2, 0.84], [0.48, 0.22, 0.85], [0.51, 0.19, 0.84], [0.49, 0.21, 0.85]],
        dtype=torch.float32,
    )
    p_r3 = p_r3 / p_r3.norm(dim=-1, keepdim=True)
    kv_centres = p_r3[0:1] + 0.03 * torch.randn(1, 9, 3)
    kv_centres = kv_centres / kv_centres.norm(dim=-1, keepdim=True)
    kv_radii = torch.full((1, 9), 0.15, dtype=torch.float32)
    kv_valid = torch.ones((1, 9), dtype=torch.bool)
    seg_of_pt = torch.zeros(4, dtype=torch.long)

    attn = MultiCrossAttentionHeadVarlen(
        dim_embed_q=dim_q,
        dim_embed_kv=dim_kv,
        num_heads=num_heads,
        with_flash=False,
        attention_dtype=torch.float32,
        radial_window="wendland",
        radial_rel_pos=True,
    )
    out0 = attn(
        x_q,
        x_kv,
        kv_centres=kv_centres,
        kv_radii=kv_radii,
        kv_valid=kv_valid,
        seg_of_pt=seg_of_pt,
        p_r3=p_r3,
    )

    # Rotate around the z-axis (pure longitude shift by 73 degrees)
    ang = math.radians(73.0)
    c, s = math.cos(ang), math.sin(ang)
    rot_z = torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float32)
    out1 = attn(
        x_q,
        x_kv,
        kv_centres=kv_centres @ rot_z.T,
        kv_radii=kv_radii,
        kv_valid=kv_valid,
        seg_of_pt=seg_of_pt,
        p_r3=p_r3 @ rot_z.T,
    )
    assert torch.allclose(out0, out1, atol=1e-5)


def test_radial_cross_attention_chunked_checkpoint_gradients_match():
    """Per-chunk checkpointing (nested under an outer block checkpoint) preserves gradients."""
    from torch.utils.checkpoint import checkpoint

    torch.manual_seed(3)
    dim_q, dim_kv, num_heads = 16, 32, 4
    num_seg, k_max, n_pts = 3, 9, 7
    base_q = torch.randn(n_pts, dim_q)
    base_kv = torch.randn(num_seg * k_max, dim_kv)
    kv_centres = torch.randn(num_seg, k_max, 3)
    kv_centres = kv_centres / kv_centres.norm(dim=-1, keepdim=True)
    kv_radii = torch.full((num_seg, k_max), 1.5, dtype=torch.float32)
    kv_valid = torch.ones((num_seg, k_max), dtype=torch.bool)
    seg_of_pt = torch.tensor([0, 0, 1, 1, 1, 2, 2], dtype=torch.long)
    p_r3 = kv_centres[seg_of_pt, 0] + 0.05 * torch.randn(n_pts, 3)
    p_r3 = p_r3 / p_r3.norm(dim=-1, keepdim=True)

    attn = MultiCrossAttentionHeadVarlen(
        dim_embed_q=dim_q,
        dim_embed_kv=dim_kv,
        num_heads=num_heads,
        with_flash=False,
        attention_dtype=torch.float32,
        radial_window="wendland",
        radial_rel_pos=True,
        radial_chunk_size=1024,
    )

    def _run(chunk_size: int):
        attn.radial_chunk_size = chunk_size
        attn.zero_grad(set_to_none=True)
        xq = base_q.clone().requires_grad_(True)
        xkv = base_kv.clone().requires_grad_(True)
        out = checkpoint(
            attn,
            xq,
            xkv,
            None,
            None,
            None,
            kv_centres,
            kv_radii,
            kv_valid,
            seg_of_pt,
            p_r3,
            use_reentrant=False,
        )
        out.square().sum().backward()
        p_grads = {
            name: p.grad.clone() for name, p in attn.named_parameters() if p.grad is not None
        }
        return out.detach(), xq.grad.clone(), xkv.grad.clone(), p_grads

    out_full, gq_full, gkv_full, gp_full = _run(chunk_size=1024)
    out_ckpt, gq_ckpt, gkv_ckpt, gp_ckpt = _run(chunk_size=2)

    assert torch.allclose(out_full, out_ckpt, atol=1e-6)
    assert torch.allclose(gq_full, gq_ckpt, atol=1e-5)
    assert torch.allclose(gkv_full, gkv_ckpt, atol=1e-5)
    assert gp_full.keys() == gp_ckpt.keys()
    for name in gp_full:
        assert torch.allclose(gp_full[name], gp_ckpt[name], atol=1e-5), name
