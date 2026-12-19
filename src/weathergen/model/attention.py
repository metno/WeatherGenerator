# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import math
from functools import partial

import torch
import torch.nn.functional as F
from flash_attn import flash_attn_func, flash_attn_varlen_func
from torch.nn.attention.flex_attention import create_block_mask, flex_attention
from torch.utils.checkpoint import checkpoint

from weathergen.model.norms import AdaLayerNorm, RMSNorm
from weathergen.model.positional_encoding import rotary_pos_emb_2d

"""
Attention blocks used by WeatherGenerator.

Some blocks optionally apply 2D RoPE. When enabled, the caller must provide per-token 2D
coordinates aligned with the token order (lat, lon in radians).
"""


class MultiSelfAttentionHeadVarlen(torch.nn.Module):
    def __init__(
        self,
        dim_embed,
        num_heads,
        dim_head_proj=None,
        dropout_rate=0.0,
        with_residual=True,
        with_qk_lnorm=True,
        with_flash=True,
        norm_type="LayerNorm",
        qk_norm_type=None,
        softcap=0.0,
        dim_aux=None,
        norm_eps=1e-5,
        attention_dtype=torch.bfloat16,
        with_2d_rope=False,
    ):
        super(MultiSelfAttentionHeadVarlen, self).__init__()

        self.num_heads = num_heads
        self.dropout_rate = dropout_rate
        self.with_flash = with_flash
        self.softcap = softcap
        self.with_residual = with_residual
        self.with_2d_rope = with_2d_rope

        assert dim_embed % num_heads == 0
        self.dim_head_proj = dim_embed // num_heads if dim_head_proj is None else dim_head_proj

        if norm_type == "LayerNorm":
            norm = partial(torch.nn.LayerNorm, elementwise_affine=False, eps=norm_eps)
        else:
            norm = RMSNorm

        if dim_aux is not None:
            self.lnorm = AdaLayerNorm(dim_embed, dim_aux, norm_eps=norm_eps)
        else:
            self.lnorm = norm(dim_embed, eps=norm_eps)
        self.proj_heads_q = torch.nn.Linear(dim_embed, num_heads * self.dim_head_proj, bias=False)
        self.proj_heads_k = torch.nn.Linear(dim_embed, num_heads * self.dim_head_proj, bias=False)
        self.proj_heads_v = torch.nn.Linear(dim_embed, num_heads * self.dim_head_proj, bias=False)
        self.proj_out = torch.nn.Linear(dim_embed, dim_embed, bias=False)
        self.dropout = (
            torch.nn.Dropout(p=dropout_rate) if dropout_rate > 0.0 else torch.nn.Identity()
        )

        qk_norm_type = qk_norm_type or norm_type
        if qk_norm_type == "LayerNorm":
            qk_norm = partial(torch.nn.LayerNorm, elementwise_affine=False, eps=norm_eps)
        else:
            qk_norm = RMSNorm
        lnorm = qk_norm if with_qk_lnorm else torch.nn.Identity
        self.lnorm_q = lnorm(self.dim_head_proj, eps=norm_eps)
        self.lnorm_k = lnorm(self.dim_head_proj, eps=norm_eps)

        self.dtype = attention_dtype

        assert with_flash, "Only flash attention supported at the moment"

    def forward(self, x, x_lens, ada_ln_aux=None, coords=None):
        if self.with_residual:
            x_in = x
        x = self.lnorm(x) if ada_ln_aux is None else self.lnorm(x, ada_ln_aux)

        # project onto heads and q,k,v and
        # ensure these are 4D tensors as required for flash attention
        s = [x.shape[0], self.num_heads, x.shape[-1] // self.num_heads]
        qs = self.lnorm_q(self.proj_heads_q(x).reshape(s)).to(self.dtype)
        ks = self.lnorm_k(self.proj_heads_k(x).reshape(s)).to(self.dtype)
        vs = self.proj_heads_v(x).reshape(s).to(self.dtype)

        if self.with_2d_rope:
            if coords is None:
                raise ValueError("coords must be provided when with_2d_rope=True")
            qs, ks = rotary_pos_emb_2d(qs, ks, coords, unsqueeze_dim=1)

        # set dropout rate according to training/eval mode as required by flash_attn
        dropout_rate = self.dropout_rate if self.training else 0.0

        cum_x_lens = torch.cumsum(x_lens, 0, dtype=torch.int32)
        # ordering of tensors (seq, heads, embed) (which differs from torch's flash attention implt)
        outs = flash_attn_varlen_func(
            qs,
            ks,
            vs,
            cum_x_lens,
            cum_x_lens,
            x_lens.max(),
            x_lens.max(),
            softcap=self.softcap,
            dropout_p=dropout_rate,
        )

        out = self.proj_out(outs.flatten(-2, -1).to(x.dtype))

        if self.with_residual:
            out = out + x_in

        return out


class MultiSelfAttentionHeadVarlenFlex(torch.nn.Module):
    def __init__(
        self,
        dim_embed,
        num_heads,
        dim_head_proj=None,
        dropout_rate=0.0,
        with_residual=True,
        with_qk_lnorm=True,
        with_flash=True,
        norm_type="LayerNorm",
        qk_norm_type=None,
        softcap=0.0,
        norm_eps=1e-5,
        attention_dtype=torch.bfloat16,
    ):
        super(MultiSelfAttentionHeadVarlenFlex, self).__init__()

        self.num_heads = num_heads
        self.with_flash = with_flash
        self.softcap = softcap
        self.with_residual = with_residual

        assert dim_embed % num_heads == 0
        self.dim_head_proj = dim_embed // num_heads if dim_head_proj is None else dim_head_proj

        if norm_type == "LayerNorm":
            norm = partial(torch.nn.LayerNorm, elementwise_affine=False, eps=norm_eps)
        else:
            norm = RMSNorm

        self.lnorm = norm(dim_embed, eps=norm_eps)
        self.proj_heads_q = torch.nn.Linear(dim_embed, num_heads * self.dim_head_proj, bias=False)
        self.proj_heads_k = torch.nn.Linear(dim_embed, num_heads * self.dim_head_proj, bias=False)
        self.proj_heads_v = torch.nn.Linear(dim_embed, num_heads * self.dim_head_proj, bias=False)
        self.proj_out = torch.nn.Linear(dim_embed, dim_embed, bias=False)
        self.dropout = (
            torch.nn.Dropout(p=dropout_rate) if dropout_rate > 0.0 else torch.nn.Identity()
        )

        qk_norm_type = qk_norm_type or norm_type
        if qk_norm_type == "LayerNorm":
            qk_norm = partial(torch.nn.LayerNorm, elementwise_affine=False, eps=norm_eps)
        else:
            qk_norm = RMSNorm
        lnorm = qk_norm if with_qk_lnorm else torch.nn.Identity
        self.lnorm_q = lnorm(self.dim_head_proj, eps=norm_eps)
        self.lnorm_k = lnorm(self.dim_head_proj, eps=norm_eps)
        self.dtype = attention_dtype

        assert with_flash, "Only flash attention supported at the moment"

        def att(qs, ks, vs, x_mask):
            def sparsity_mask(score, b, h, q_idx, kv_idx):
                return (q_idx // 16) == (kv_idx % 16)

            return flex_attention(qs, ks, vs, score_mod=sparsity_mask)

        self.compiled_flex_attention = torch.compile(att, dynamic=False)

    def forward(self, x, x_lens=None):
        if self.with_residual:
            x_in = x
        x = self.lnorm(x)

        # project onto heads and q,k,v and
        # ensure these are 4D tensors as required for flash attention
        s = [x.shape[0], 1, self.num_heads, -1]
        qs = self.lnorm_q(self.proj_heads_q(x).reshape(s)).to(self.dtype).permute([1, 2, 0, 3])
        ks = self.lnorm_k(self.proj_heads_k(x).reshape(s)).to(self.dtype).permute([1, 2, 0, 3])
        vs = self.proj_heads_v(x).reshape(s).to(self.dtype).permute([1, 2, 0, 3])

        outs = self.compiled_flex_attention(qs, ks, vs).transpose(1, 2).squeeze()

        out = self.dropout(self.proj_out(outs.flatten(-2, -1).to(x.dtype)))
        if self.with_residual:
            out = out + x_in

        return out


class MultiSelfAttentionHeadLocal(torch.nn.Module):
    def __init__(
        self,
        dim_embed,
        num_heads,
        qkv_len,
        block_factor,
        dim_head_proj=None,
        dropout_rate=0.0,
        with_residual=True,
        with_qk_lnorm=True,
        with_flash=True,
        norm_type="LayerNorm",
        qk_norm_type=None,
        softcap=0.0,
        dim_aux=None,
        norm_eps=1e-5,
        attention_dtype=torch.bfloat16,
        with_2d_rope=False,
    ):
        super(MultiSelfAttentionHeadLocal, self).__init__()

        self.num_heads = num_heads
        self.with_flash = with_flash
        self.softcap = softcap
        self.with_residual = with_residual
        self.with_2d_rope = with_2d_rope

        assert dim_embed % num_heads == 0
        self.dim_head_proj = dim_embed // num_heads if dim_head_proj is None else dim_head_proj

        if norm_type == "LayerNorm":
            norm = partial(torch.nn.LayerNorm, elementwise_affine=False, eps=norm_eps)
        else:
            norm = RMSNorm

        if dim_aux is not None:
            self.lnorm = AdaLayerNorm(dim_embed, dim_aux, norm_eps=norm_eps)
        else:
            self.lnorm = norm(dim_embed, eps=norm_eps)
        self.proj_heads_q = torch.nn.Linear(dim_embed, num_heads * self.dim_head_proj, bias=False)
        self.proj_heads_k = torch.nn.Linear(dim_embed, num_heads * self.dim_head_proj, bias=False)
        self.proj_heads_v = torch.nn.Linear(dim_embed, num_heads * self.dim_head_proj, bias=False)
        self.proj_out = torch.nn.Linear(dim_embed, dim_embed, bias=False)
        self.dropout = (
            torch.nn.Dropout(p=dropout_rate) if dropout_rate > 0.0 else torch.nn.Identity()
        )

        qk_norm_type = qk_norm_type or norm_type
        if qk_norm_type == "LayerNorm":
            qk_norm = partial(torch.nn.LayerNorm, elementwise_affine=False, eps=norm_eps)
        else:
            qk_norm = RMSNorm
        lnorm = qk_norm if with_qk_lnorm else torch.nn.Identity
        self.lnorm_q = lnorm(self.dim_head_proj, eps=norm_eps)
        self.lnorm_k = lnorm(self.dim_head_proj, eps=norm_eps)

        self.dtype = attention_dtype
        assert with_flash, "Only flash attention supported."

        # define block mask
        def mask_block_local(batch, head, idx_q, idx_kv):
            return (idx_q // block_factor) == (idx_kv // block_factor)

        self.block_mask = create_block_mask(
            mask_block_local, B=None, H=None, Q_LEN=qkv_len, KV_LEN=qkv_len
        )
        # compile for efficiency
        self.flex_attention = torch.compile(flex_attention, dynamic=False)

    def forward(self, x, coords=None, ada_ln_aux=None):
        if self.with_residual:
            x_in = x
        x = self.lnorm(x) if ada_ln_aux is None else self.lnorm(x, ada_ln_aux)

        # project onto heads
        s = [x.shape[0], x.shape[1], self.num_heads, -1]
        qs = self.lnorm_q(self.proj_heads_q(x).reshape(s)).to(self.dtype).permute([0, 2, 1, 3])
        ks = self.lnorm_k(self.proj_heads_k(x).reshape(s)).to(self.dtype).permute([0, 2, 1, 3])
        vs = self.proj_heads_v(x).reshape(s).to(self.dtype).permute([0, 2, 1, 3])

        if self.with_2d_rope:
            if coords is None:
                raise ValueError("coords must be provided when with_2d_rope=True")
            qs, ks = rotary_pos_emb_2d(qs, ks, coords, unsqueeze_dim=1)

        outs = self.flex_attention(qs, ks, vs, block_mask=self.block_mask).transpose(1, 2)

        out = self.proj_out(self.dropout(outs.flatten(-2, -1).to(x.dtype)))
        if self.with_residual:
            out = x_in + out

        return out


VALID_RADIAL_WINDOWS = ("wendland", "cosine")


def compute_radial_window(r_over_rad: torch.Tensor, window_type: str) -> torch.Tensor:
    """Compactly supported radial weight w(r/R) in [0, 1], vanishing smoothly at r/R >= 1."""
    q = r_over_rad.clamp(min=0.0, max=1.0)
    if window_type == "wendland":
        # Wendland C^2 kernel: w(1) = 0 and w'(1) = 0
        return ((1.0 - q) ** 4) * (4.0 * q + 1.0)
    if window_type == "cosine":
        return 0.5 * (1.0 + torch.cos(math.pi * q))
    raise ValueError(
        f"decoder_radial_window must be one of {VALID_RADIAL_WINDOWS}, got {window_type!r}"
    )


def _local_tangent_rel_pos(
    p_r3: torch.Tensor,
    kv_centres: torch.Tensor,
    rad_safe: torch.Tensor,
    r_over_rad: torch.Tensor,
) -> torch.Tensor:
    """Project (p - c_i) / R onto the smooth local (east, north) tangent frame at p_r3.

    Returns shape ``(C, K, 3)`` with ``(d_east, d_north, r / R)`` — longitude-equivariant and
    independent of HEALPix cell orientation.
    """
    p = p_r3.float()
    px, py, pz = p[:, 0], p[:, 1], p[:, 2]
    rho = torch.hypot(px, py)
    pole = rho < 1e-6
    rho_safe = torch.where(pole, torch.ones_like(rho), rho)
    e_east = torch.stack(
        [
            torch.where(pole, torch.zeros_like(px), -py / rho_safe),
            torch.where(pole, torch.ones_like(py), px / rho_safe),
            torch.zeros_like(pz),
        ],
        dim=-1,
    )
    e_north = torch.cross(p, e_east, dim=-1)
    diff = p.unsqueeze(1) - kv_centres.float()
    d_east = (diff * e_east.unsqueeze(1)).sum(dim=-1) / rad_safe
    d_north = (diff * e_north.unsqueeze(1)).sum(dim=-1) / rad_safe
    return torch.stack([d_east, d_north, r_over_rad.clamp(max=2.0)], dim=-1)


class MultiCrossAttentionHeadVarlen(torch.nn.Module):
    def __init__(
        self,
        dim_embed_q,
        dim_embed_kv,
        num_heads,
        dim_head_proj=None,
        dropout_rate=0.0,
        with_residual=True,
        with_qk_lnorm=True,
        with_flash=True,
        norm_type="LayerNorm",
        qk_norm_type=None,
        softcap=0.0,
        dim_aux=None,
        norm_eps=1e-5,
        attention_dtype=torch.bfloat16,
        radial_window: str | None = None,
        radial_rel_pos: bool = True,
        radial_chunk_size: int = 16384,
    ):
        super(MultiCrossAttentionHeadVarlen, self).__init__()

        self.num_heads = num_heads
        self.dropout_rate = dropout_rate
        self.with_residual = with_residual
        self.with_flash = with_flash
        self.softcap = softcap
        if radial_window is not None and radial_window not in VALID_RADIAL_WINDOWS:
            raise ValueError(
                f"radial_window must be None or one of {VALID_RADIAL_WINDOWS}, "
                f"got {radial_window!r}"
            )
        self.radial_window = radial_window
        self.radial_chunk_size = int(radial_chunk_size)

        if norm_type == "LayerNorm":
            norm = partial(torch.nn.LayerNorm, elementwise_affine=False, eps=norm_eps)
        else:
            norm = RMSNorm

        self.dim_head_proj = dim_embed_q // num_heads if dim_head_proj is None else dim_head_proj

        if dim_aux is not None:
            self.lnorm_in_q = AdaLayerNorm(dim_embed_q, dim_aux, norm_eps=norm_eps)
        else:
            self.lnorm_in_q = norm(dim_embed_q, eps=norm_eps)
        self.lnorm_in_kv = norm(dim_embed_kv, eps=norm_eps)

        self.proj_heads_q = torch.nn.Linear(dim_embed_q, num_heads * self.dim_head_proj, bias=False)
        self.proj_heads_k = torch.nn.Linear(
            dim_embed_kv, num_heads * self.dim_head_proj, bias=False
        )
        self.proj_heads_v = torch.nn.Linear(
            dim_embed_kv, num_heads * self.dim_head_proj, bias=False
        )

        self.proj_out = torch.nn.Linear(self.dim_head_proj * num_heads, dim_embed_q, bias=False)
        self.dropout = (
            torch.nn.Dropout(p=dropout_rate) if dropout_rate > 0.0 else torch.nn.Identity()
        )

        qk_norm_type = qk_norm_type or norm_type
        if qk_norm_type == "LayerNorm":
            qk_norm = partial(torch.nn.LayerNorm, elementwise_affine=False, eps=norm_eps)
        else:
            qk_norm = RMSNorm
        lnorm = qk_norm if with_qk_lnorm else torch.nn.Identity
        self.lnorm_q = lnorm(self.dim_head_proj, eps=norm_eps)
        self.lnorm_k = lnorm(self.dim_head_proj, eps=norm_eps)

        self.rel_pos_bias = None
        if self.radial_window is not None and radial_rel_pos:
            # Continuous local tangent-frame (d_east, d_north, r/R) bias per attention head
            self.rel_pos_bias = torch.nn.Sequential(
                torch.nn.Linear(3, 32),
                torch.nn.SiLU(),
                torch.nn.Linear(32, num_heads),
            )

        self.dtype = attention_dtype
        if self.radial_window is None:
            assert with_flash, "Only flash attention supported at the moment"

    def _radial_chunk(
        self,
        q_c: torch.Tensor,
        ks_seg: torch.Tensor,
        vs_seg: torch.Tensor,
        seg: torch.Tensor,
        p: torch.Tensor,
        kv_centres: torch.Tensor,
        kv_radii: torch.Tensor,
        kv_valid: torch.Tensor,
        scale: float,
        dropout_rate: float,
    ) -> torch.Tensor:
        c = kv_centres[seg]
        rad = kv_radii[seg]
        valid = kv_valid[seg]

        # Geometry in fp32 even under bf16 autocast (bf16 rounding ~25 km at hl8)
        with torch.autocast(device_type=p.device.type, enabled=False):
            diff = p.float().unsqueeze(1) - c.float()  # (C, K, 3)
            dist = torch.linalg.norm(diff, dim=-1)  # (C, K)
            rad_safe = rad.float().clamp(min=1e-8)
            r_over_rad = dist / rad_safe
            w = compute_radial_window(r_over_rad, self.radial_window)

            active = valid & (dist < rad_safe)
            has_active = active.any(dim=-1, keepdim=True)
            if not has_active.all():
                nearest = torch.where(valid, dist, torch.full_like(dist, float("inf"))).argmin(
                    dim=-1, keepdim=True
                )
                fallback = torch.zeros_like(active).scatter_(1, nearest, True)
                active = torch.where(has_active, active, fallback)
                w = torch.where(
                    has_active,
                    w,
                    torch.where(fallback, torch.ones_like(w), torch.zeros_like(w)),
                )
            log_w = torch.where(
                active,
                torch.log(w.clamp(min=1e-12)),
                torch.full_like(w, float("-inf")),
            )

        k_c = ks_seg[seg]
        v_c = vs_seg[seg]
        logits = torch.einsum("chd,ckhd->chk", q_c.float(), k_c.float()) * scale
        if self.softcap > 0.0:
            logits = self.softcap * torch.tanh(logits / self.softcap)

        if self.rel_pos_bias is not None:
            with torch.autocast(device_type=p.device.type, enabled=False):
                rel_in = _local_tangent_rel_pos(p, c, rad_safe, r_over_rad)
            bias = (
                self.rel_pos_bias(rel_in.to(self.rel_pos_bias[0].weight.dtype))
                .float()
                .transpose(1, 2)
            )
            logits = logits + bias

        logits = logits + log_w.unsqueeze(1)
        attn = torch.softmax(logits, dim=-1)
        if dropout_rate > 0.0:
            attn = F.dropout(attn, p=dropout_rate, training=True)
        return torch.einsum("chk,ckhd->chd", attn.to(v_c.dtype), v_c)

    def _forward_radial(
        self,
        qs: torch.Tensor,
        ks: torch.Tensor,
        vs: torch.Tensor,
        kv_centres: torch.Tensor,
        kv_radii: torch.Tensor,
        kv_valid: torch.Tensor,
        seg_of_pt: torch.Tensor,
        p_r3: torch.Tensor,
        dropout_rate: float,
    ) -> torch.Tensor:
        """Exact chunked cross-attention over the local 1-ring with compact radial windowing."""
        num_seg, k_max = kv_valid.shape
        ks_seg = ks.reshape(num_seg, k_max, self.num_heads, self.dim_head_proj)
        vs_seg = vs.reshape(num_seg, k_max, self.num_heads, self.dim_head_proj)

        n_pts = qs.shape[0]
        scale = 1.0 / math.sqrt(self.dim_head_proj)
        outs_chunks = []

        # Checkpoint each chunk when autograd is enabled (e.g. during recomputation of an outer
        # block checkpoint) so gathered per-point K/V and logits do not accumulate across chunks.
        use_ckpt = torch.is_grad_enabled() and n_pts > self.radial_chunk_size
        for i0 in range(0, n_pts, self.radial_chunk_size):
            i1 = min(i0 + self.radial_chunk_size, n_pts)
            q_c = qs[i0:i1]
            seg = seg_of_pt[i0:i1]
            p = p_r3[i0:i1]
            if use_ckpt:
                out_c = checkpoint(
                    self._radial_chunk,
                    q_c,
                    ks_seg,
                    vs_seg,
                    seg,
                    p,
                    kv_centres,
                    kv_radii,
                    kv_valid,
                    scale,
                    dropout_rate,
                    use_reentrant=False,
                )
            else:
                out_c = self._radial_chunk(
                    q_c,
                    ks_seg,
                    vs_seg,
                    seg,
                    p,
                    kv_centres,
                    kv_radii,
                    kv_valid,
                    scale,
                    dropout_rate,
                )
            outs_chunks.append(out_c)

        return torch.cat(outs_chunks, dim=0)

    def forward(
        self,
        x_q,
        x_kv,
        x_q_lens=None,
        x_kv_lens=None,
        ada_ln_aux=None,
        kv_centres=None,
        kv_radii=None,
        kv_valid=None,
        seg_of_pt=None,
        p_r3=None,
    ):
        if self.with_residual:
            x_q_in = x_q
        x_q = self.lnorm_in_q(x_q) if ada_ln_aux is None else self.lnorm_in_q(x_q, ada_ln_aux)
        x_kv = self.lnorm_in_kv(x_kv)

        # project onto heads and q,k,v and
        # ensure these are 4D tensors as required for flash attention
        s = [x_q.shape[0], self.num_heads, self.dim_head_proj]
        qs = self.lnorm_q(self.proj_heads_q(x_q).reshape(s)).to(self.dtype)
        s = [x_kv.shape[0], self.num_heads, self.dim_head_proj]
        ks = self.lnorm_k(self.proj_heads_k(x_kv).reshape(s)).to(self.dtype)
        vs = self.proj_heads_v(x_kv).reshape(s).to(self.dtype)

        # set dropout rate according to training/eval mode as required by flash_attn
        dropout_rate = self.dropout_rate if self.training else 0.0

        if self.radial_window is not None:
            if kv_centres is None or kv_radii is None or kv_valid is None or p_r3 is None:
                raise ValueError(
                    "MultiCrossAttentionHeadVarlen with radial_window requires "
                    "kv_centres, kv_radii, kv_valid, seg_of_pt, and p_r3."
                )
            outs = self._forward_radial(
                qs, ks, vs, kv_centres, kv_radii, kv_valid, seg_of_pt, p_r3, dropout_rate
            )
        elif x_kv_lens is not None:
            cum_x_q_lens = torch.cumsum(x_q_lens, 0, dtype=torch.int32)
            cum_x_kv_lens = torch.cumsum(x_kv_lens, 0, dtype=torch.int32)
            outs = flash_attn_varlen_func(
                qs,
                ks,
                vs,
                cum_x_q_lens,
                cum_x_kv_lens,
                x_q_lens.max(),
                x_kv_lens.max(),
                softcap=self.softcap,
                dropout_p=dropout_rate,
            )
        else:
            assert False

        outs = self.proj_out(outs.flatten(-2, -1).to(x_q.dtype))
        if self.with_residual:
            outs = x_q_in + outs

        return outs


class MultiCrossAttentionHeadVarlenSlicedQ(torch.nn.Module):
    def __init__(
        self,
        dim_embed_q,
        dim_embed_kv,
        num_slices_q,
        num_heads,
        dim_head_proj=None,
        dropout_rate=0.0,
        with_residual=True,
        with_qk_lnorm=True,
        with_flash=True,
        norm_type="LayerNorm",
        qk_norm_type=None,
        softcap=0.0,
        dim_aux=None,
        norm_eps=1e-5,
        attention_dtype=torch.bfloat16,
    ):
        super(MultiCrossAttentionHeadVarlenSlicedQ, self).__init__()

        self.num_slices_q = num_slices_q
        self.num_heads = num_heads
        self.dropout_rate = dropout_rate
        self.with_residual = with_residual
        self.with_flash = with_flash
        self.softcap = softcap

        if norm_type == "LayerNorm":
            norm = partial(torch.nn.LayerNorm, elementwise_affine=False, eps=norm_eps)
        else:
            norm = RMSNorm

        self.dim_head_proj = dim_embed_q // num_heads if dim_head_proj is None else dim_head_proj

        if dim_aux is not None:
            self.lnorm_in_q = AdaLayerNorm(dim_embed_q, dim_aux, norm_eps=norm_eps)
        else:
            self.lnorm_in_q = norm(dim_embed_q, eps=norm_eps)
        self.lnorm_in_kv = norm(dim_embed_kv, eps=norm_eps)

        assert num_heads % num_slices_q == 0
        num_heads_r = num_heads
        self.proj_heads_q = torch.nn.ModuleList()
        for _ in range(num_slices_q):
            self.proj_heads_q.append(
                torch.nn.Linear(dim_embed_q, num_heads_r * self.dim_head_proj, bias=False)
            )
        self.proj_heads_k = torch.nn.Linear(
            dim_embed_kv, num_heads_r * self.dim_head_proj, bias=False
        )
        self.proj_heads_v = torch.nn.Linear(
            dim_embed_kv, num_heads_r * self.dim_head_proj, bias=False
        )

        self.proj_out = torch.nn.Linear(self.dim_head_proj * num_heads, dim_embed_q, bias=False)
        self.dropout = (
            torch.nn.Dropout(p=dropout_rate) if dropout_rate > 0.0 else torch.nn.Identity()
        )

        qk_norm_type = qk_norm_type or norm_type
        if qk_norm_type == "LayerNorm":
            qk_norm = partial(torch.nn.LayerNorm, elementwise_affine=False, eps=norm_eps)
        else:
            qk_norm = RMSNorm
        lnorm = qk_norm if with_qk_lnorm else torch.nn.Identity
        self.lnorm_q = lnorm(self.dim_head_proj, eps=norm_eps)
        self.lnorm_k = lnorm(self.dim_head_proj, eps=norm_eps)

        self.dtype = attention_dtype
        assert with_flash, "Only flash attention supported at the moment"

    def forward(self, x_q, x_kv, x_q_lens=None, x_kv_lens=None, ada_ln_aux=None):
        if self.with_residual:
            x_q_in = x_q
        x_q = self.lnorm_in_q(x_q) if ada_ln_aux is None else self.lnorm_in_q(x_q, ada_ln_aux)
        x_kv = self.lnorm_in_kv(x_kv)

        # project onto heads and q,k,v and
        # ensure these are 4D tensors as required for flash attention
        s = [x_q.shape[0], self.num_heads, self.dim_head_proj]
        qs = [
            self.lnorm_q(head_proj(x_q_i).reshape(s)).to(self.dtype)
            for head_proj, x_q_i in zip(self.proj_heads_q, x_q.transpose(1, 0), strict=False)
        ]
        s = [x_kv.shape[0], self.num_heads, self.dim_head_proj]
        ks = self.lnorm_k(self.proj_heads_k(x_kv).reshape(s)).to(self.dtype)
        vs = self.proj_heads_v(x_kv).reshape(s).to(self.dtype)

        # set dropout rate according to training/eval mode as required by flash_attn
        dropout_rate = self.dropout_rate if self.training else 0.0

        cum_x_q_lens = torch.cumsum(x_q_lens, 0, dtype=torch.int32)
        cum_x_kv_lens = torch.cumsum(x_kv_lens, 0, dtype=torch.int32)
        outs = []
        for _i, qs_i in enumerate(qs):
            outs += [
                flash_attn_varlen_func(
                    qs_i,
                    ks,
                    vs,
                    cum_x_q_lens,
                    cum_x_kv_lens,
                    x_q_lens.max(),
                    x_kv_lens.max(),
                    softcap=self.softcap,
                    dropout_p=dropout_rate,
                )
            ]

        outs = self.proj_out(torch.stack(outs).transpose(1, 0).flatten(-2, -1).to(x_q.dtype))
        if self.with_residual:
            outs = x_q_in + outs.reshape(x_q_in.shape)

        return outs


class MultiSelfAttentionHead(torch.nn.Module):
    def __init__(
        self,
        dim_embed,
        num_heads,
        dim_head_proj=None,
        dropout_rate=0.0,
        with_residual=True,
        with_qk_lnorm=True,
        with_flash=True,
        softcap=0.0,
        norm_type="LayerNorm",
        qk_norm_type=None,
        dim_aux=None,
        norm_eps=1e-5,
        attention_dtype=torch.bfloat16,
        with_2d_rope=False,
    ):
        super(MultiSelfAttentionHead, self).__init__()

        self.num_heads = num_heads
        self.with_flash = with_flash
        self.softcap = softcap
        self.dropout_rate = dropout_rate
        self.with_residual = with_residual
        self.with_2d_rope = with_2d_rope

        assert dim_embed % num_heads == 0
        self.dim_head_proj = dim_embed // num_heads if dim_head_proj is None else dim_head_proj

        if norm_type == "LayerNorm":
            norm = partial(torch.nn.LayerNorm, elementwise_affine=False, eps=norm_eps)
        else:
            norm = RMSNorm

        if dim_aux is not None:
            self.lnorm = AdaLayerNorm(dim_embed, dim_aux, norm_eps=norm_eps)
        else:
            self.lnorm = norm(dim_embed, eps=norm_eps)
        self.proj_heads_q = torch.nn.Linear(dim_embed, num_heads * self.dim_head_proj, bias=False)
        self.proj_heads_k = torch.nn.Linear(dim_embed, num_heads * self.dim_head_proj, bias=False)
        self.proj_heads_v = torch.nn.Linear(dim_embed, num_heads * self.dim_head_proj, bias=False)
        self.proj_out = torch.nn.Linear(dim_embed, dim_embed, bias=False)
        self.dropout = (
            torch.nn.Dropout(p=dropout_rate) if dropout_rate > 0.0 else torch.nn.Identity()
        )

        qk_norm_type = qk_norm_type or norm_type
        if qk_norm_type == "LayerNorm":
            qk_norm = partial(torch.nn.LayerNorm, elementwise_affine=False, eps=norm_eps)
        else:
            qk_norm = RMSNorm
        lnorm = qk_norm if with_qk_lnorm else torch.nn.Identity
        self.lnorm_q = lnorm(self.dim_head_proj, eps=norm_eps)
        self.lnorm_k = lnorm(self.dim_head_proj, eps=norm_eps)

        self.dtype = attention_dtype
        if with_flash:
            self.att = torch.nn.functional.scaled_dot_product_attention
        else:
            self.att = self.attention
            self.softmax = torch.nn.Softmax(dim=-1)

    def forward(self, x, coords=None, ada_ln_aux=None):
        if self.with_residual:
            x_in = x
        x = self.lnorm(x) if ada_ln_aux is None else self.lnorm(x, ada_ln_aux)

        # project onto heads and q,k,v and
        # ensure these are 4D tensors as required for flash attention
        s = [*([x.shape[0], 1] if len(x.shape) == 2 else x.shape[:-1]), self.num_heads, -1]
        qs = self.lnorm_q(self.proj_heads_q(x).reshape(s)).to(self.dtype)
        ks = self.lnorm_k(self.proj_heads_k(x).reshape(s)).to(self.dtype)
        vs = self.proj_heads_v(x).reshape(s).to(self.dtype)

        if self.with_2d_rope:
            if coords is None:
                raise ValueError("coords must be provided when with_2d_rope=True")
            qs, ks = rotary_pos_emb_2d(qs, ks, coords, unsqueeze_dim=2)

        # set dropout rate according to training/eval mode as required by flash_attn
        dropout_rate = self.dropout_rate if self.training else 0.0

        # ordering of tensors (seq, heads, embed) (which differs from torch's flash attention implt)
        outs = flash_attn_func(qs, ks, vs, softcap=self.softcap, dropout_p=dropout_rate)

        out = self.proj_out(outs.flatten(-2, -1).to(x.dtype))
        if self.with_residual:
            out = out + x_in

        return out


class MultiCrossAttentionHead(torch.nn.Module):
    def __init__(
        self,
        dim_embed_q,
        dim_embed_kv,
        num_heads,
        dim_head_proj=None,
        dropout_rate=0.0,
        with_residual=True,
        with_qk_lnorm=True,
        with_flash=True,
        norm_type="LayerNorm",
        qk_norm_type=None,
        norm_eps=1e-5,
        attention_dtype=torch.bfloat16,
    ):
        super(MultiCrossAttentionHead, self).__init__()

        self.num_heads = num_heads
        self.with_residual = with_residual
        self.with_flash = with_flash

        if norm_type == "LayerNorm":
            norm = partial(torch.nn.LayerNorm, elementwise_affine=False, eps=norm_eps)
        else:
            norm = RMSNorm

        assert dim_embed_q % num_heads == 0
        self.dim_head_proj = dim_embed_q // num_heads if dim_head_proj is None else dim_head_proj

        self.lnorm_in_q = norm(dim_embed_q, eps=norm_eps)
        self.lnorm_in_kv = norm(dim_embed_kv, eps=norm_eps)

        self.proj_heads_q = torch.nn.Linear(dim_embed_q, num_heads * self.dim_head_proj, bias=False)
        self.proj_heads_k = torch.nn.Linear(
            dim_embed_kv, num_heads * self.dim_head_proj, bias=False
        )
        self.proj_heads_v = torch.nn.Linear(
            dim_embed_kv, num_heads * self.dim_head_proj, bias=False
        )

        self.proj_out = torch.nn.Linear(self.dim_head_proj * num_heads, dim_embed_q, bias=False)
        self.dropout = (
            torch.nn.Dropout(p=dropout_rate) if dropout_rate > 0.0 else torch.nn.Identity()
        )

        qk_norm_type = qk_norm_type or norm_type
        if qk_norm_type == "LayerNorm":
            qk_norm = partial(torch.nn.LayerNorm, elementwise_affine=False, eps=norm_eps)
        else:
            qk_norm = RMSNorm
        lnorm = qk_norm if with_qk_lnorm else torch.nn.Identity
        self.lnorm_q = lnorm(self.dim_head_proj, eps=norm_eps)
        self.lnorm_k = lnorm(self.dim_head_proj, eps=norm_eps)

        self.dtype = attention_dtype
        self.att = torch.nn.functional.scaled_dot_product_attention
        self.softmax = torch.nn.Softmax(dim=-1)

    #########################################
    def forward(self, x_q, x_kv):
        if self.with_residual:
            x_q_in = x_q
        x_q, x_kv = self.lnorm_in_q(x_q), self.lnorm_in_kv(x_kv)

        # project onto heads and q,k,v and
        # ensure these are 4D tensors as required for flash attention
        s = [x_q.shape[0], -1, self.num_heads, self.dim_head_proj]
        qs = self.lnorm_q(self.proj_heads_q(x_q).reshape(s)).to(self.dtype).transpose(-3, -2)
        s = [x_kv.shape[0], -1, self.num_heads, self.dim_head_proj]
        ks = self.lnorm_k(self.proj_heads_k(x_kv).reshape(s)).to(self.dtype).transpose(-3, -2)
        vs = self.proj_heads_v(x_kv).reshape(s).to(self.dtype).transpose(-3, -2)

        # correct ordering of tensors with seq dimension second but last is critical
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.FLASH_ATTENTION):
            outs = self.att(qs, ks, vs).transpose(2, 1)

        outs = self.dropout(self.proj_out(outs.flatten(-2, -1).to(x_q.dtype)))
        if self.with_residual:
            outs = x_q_in + outs

        return outs
