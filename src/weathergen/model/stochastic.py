# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""
Stochastic latent: ensemble members from noise injected into one latent level.

The encoder runs once. For every member m the latent of `stochastic.level` (default the
finest level) goes through a few small blocks whose LayerNorms are conditioned on noise
(AdaLayerNorm, zero-initialised scale / shift / gate, as DiT). The rest of the model (cascade
already applied, forecast engine, decoders) then runs on that member's latent. The members are
stacked along the existing ensemble dimension of the predictions: [members, points, channels].

Noise, two ways (the amplitude of its effect on the latent is learned and starts at zero):

  smooth (recommended, `noise_scales_km`): for every scale, `noise_dim` numbers of white
      N(0, 1) noise per cell of `stochastic.level`, smoothed by k passes of averaging over the
      1-ring (the cell and its 8 neighbours), then rescaled to unit variance. One pass has a
      spread of sqrt(2/3) cells per direction, so k passes give a Gaussian-like smoothing with
      sigma = cell * sqrt(2 k / 3). The scale in km is taken as 2 sigma (the width of a blob):
          k = round(1.5 * (scale_km / 2 / cell_km)^2)
      e.g. hl8 (cell 25.5 km): 50 km -> 1 pass (still nearly independent from cell to cell:
      avoid), 80 km -> 4, 120 km -> 8, 160 km -> 15, 200 km -> 23 passes.
      No blocks: the noise is continuous from cell to cell.

  blocks (first version, `noise_levels`): one draw per parent cell at every level in
      `noise_levels` (HEALPix nested ordering: parent id = id >> 2 (level - parent level)),
      shared by all its children, plus `smooth_passes` neighbour averages. Leaves a mosaic of
      parent cells (~100 km squares for hl6) in the members; kept for old runs.

With the same number of scales, both give the same noise size per cell (noise_dim x scales),
so a checkpoint trained with one can be continued with the other.

Config (all optional except enabled):

    stochastic:
      enabled: True
      level: 8                 # latent level that receives the noise (default: finest)
      noise_scales_km: [80, 160]   # smooth noise (recommended); overrides noise_levels
      noise_levels: [6, 7]     # block noise (first version): parent levels
      noise_dim: 8             # numbers per scale
      smooth_passes: 1         # block noise only: neighbour averaging passes
      num_blocks: 1            # noise-conditioned blocks
      att_dim: 512             # inner width of the neighbour attention
      att_heads: 8
      mlp_hidden_factor: 1
      members_train: 2
      members_val: 8
      seed: 1234
      weight_decay: 0.0        # weight decay for the noise blocks (trainer param group)

Point noise (optional, `point_noise:` inside `stochastic:`; off by default). Besides the latent,
every output point p of the listed streams gets a noise vector zeta(p) = [coarse ; fine] that
enters the decoder through a small zero-initialised network added to the point's query:
    h0(p) <- h0(p) + W2 GELU(W1 zeta(p) + b1) + b2,     W2 = 0, b2 = 0 at initialisation
  coarse: the member's cell noise z (the same draw that perturbs the latent), interpolated to p
          with the HEALPix bilinear weights (continuous across cell borders), per channel
          rescaled to unit variance over the points.
  fine:   fine_channels random-wave fields, each sqrt(2/K) sum_k cos(2 pi u_k . x(p) / l_k +
          phi_k) with K = fine_waves, directions u_k uniform, wavelengths l_k log-uniform in
          fine_scales_km, phases uniform; x(p) = position in km on the plane tangent to the
          domain centre. Unit variance, isotropic, no cell structure.
  use_coarse / use_fine switch the two parts off (zeros) without changing the parameters, e.g.
  at inference to see what each part does. See claude/wg_point_noise_design_2026-12-15.md.

    stochastic:
      point_noise:
        enabled: True
        streams: [CARRA2]
        use_coarse: True
        use_fine: True
        fine_channels: 8
        fine_waves: 64
        fine_scales_km: [5, 40]
        hidden: 256

FSDP / meta device: the constructor creates parameters only (no tensor computation); the
parent index maps are built at the first forward call on the device of the latent and kept in
a plain Python dict (never in the state_dict). Every rank runs the same number of members.
With `enabled: False` (or no `stochastic` block) the module is not built and the model is
unchanged.
"""

import math

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from weathergen.model.norms import AdaLayerNorm

_R_EARTH_KM = 6371.0


def _cfg(cf):
    sc = cf.get("stochastic", None) if hasattr(cf, "get") else None
    return sc if sc is not None else {}


def stochastic_enabled(cf) -> bool:
    return bool(_cfg(cf).get("enabled", False))


class NeighbourAttention(torch.nn.Module):
    """Each cell attends to its 1-ring (itself + 8 neighbours, hp_nbours order)."""

    def __init__(self, dim, inner, heads, norm_eps=1e-5):
        super().__init__()
        assert inner % heads == 0
        self.heads = heads
        self.dh = inner // heads
        self.norm_eps = norm_eps
        self.proj_q = torch.nn.Linear(dim, inner, bias=False)
        self.proj_k = torch.nn.Linear(dim, inner, bias=False)
        self.proj_v = torch.nn.Linear(dim, inner, bias=False)
        self.proj_out = torch.nn.Linear(inner, dim, bias=False)
        # one learned key offset per neighbour slot (direction); zero at init
        self.slot = torch.nn.Parameter(torch.empty(9, inner))
        torch.nn.init.zeros_(self.slot)

    def forward(self, x, nb):
        # x: (B, N, D), nb: (N, 9) long, compact indices
        B, N, _ = x.shape
        H, dh = self.heads, self.dh
        q = self.proj_q(x).view(B, N, H, dh)
        k = (self.proj_k(x)[:, nb] + self.slot).view(B, N, 9, H, dh)
        v = self.proj_v(x)[:, nb].view(B, N, 9, H, dh)
        q = F.layer_norm(q, (dh,), eps=self.norm_eps)
        k = F.layer_norm(k, (dh,), eps=self.norm_eps)
        att = torch.einsum("bnhd,bnshd->bnhs", q, k) / math.sqrt(dh)
        att = att.softmax(dim=-1)
        out = torch.einsum("bnhs,bnshd->bnhd", att, v).reshape(B, N, H * dh)
        return self.proj_out(out)


class NoiseBlock(torch.nn.Module):
    """x <- x + g1 * att(LN_z(x));  x <- x + g2 * mlp(LN_z(x)); g, scale, shift from z (zero init)."""

    def __init__(self, dim, z_dim, att_dim, att_heads, mlp_hidden, norm_eps=1e-5):
        super().__init__()
        self.norm_att = AdaLayerNorm(dim, z_dim, norm_eps=norm_eps, zero_init=True, with_gate=True)
        self.att = NeighbourAttention(dim, att_dim, att_heads, norm_eps=norm_eps)
        self.norm_mlp = AdaLayerNorm(dim, z_dim, norm_eps=norm_eps, zero_init=True, with_gate=True)
        self.mlp = torch.nn.Sequential(
            torch.nn.Linear(dim, mlp_hidden), torch.nn.GELU(), torch.nn.Linear(mlp_hidden, dim)
        )

    def forward(self, x, z, nb):
        h, g = self.norm_att(x, z)
        x = x + g * self.att(h, nb)
        h, g = self.norm_mlp(x, z)
        x = x + g * self.mlp(h)
        return x


class PointNoise(torch.nn.Module):
    """
    Noise at the output points (see the module docstring): builds zeta(p) and maps it to an
    additive term of the decoder query, W2 GELU(W1 zeta + b1) + b2 with W2 = b2 = 0 at init.
    Plain nn.Linear layers (FSDP root group: unsharded during the whole model forward).
    """

    def __init__(self, pc: dict, z_dim_coarse: int, dim_out: int):
        super().__init__()
        self.streams = [str(v) for v in pc.get("streams", ["CARRA2"])]
        self.use_coarse = bool(pc.get("use_coarse", True))
        self.use_fine = bool(pc.get("use_fine", True))
        self.z_dim_coarse = int(z_dim_coarse)
        self.fine_channels = int(pc.get("fine_channels", 8))
        self.fine_waves = int(pc.get("fine_waves", 64))
        sk = pc.get("fine_scales_km", [5.0, 40.0])
        self.fine_scales_km = (float(sk[0]), float(sk[1]))
        assert 0.0 < self.fine_scales_km[0] <= self.fine_scales_km[1]
        hidden = int(pc.get("hidden", 256))
        self.d_in = self.z_dim_coarse + self.fine_channels
        self.lin1 = torch.nn.Linear(self.d_in, hidden)
        self.act = torch.nn.GELU()
        self.lin2 = torch.nn.Linear(hidden, int(dim_out))
        torch.nn.init.zeros_(self.lin2.weight)   # also re-applied by model._reinit_parameter
        torch.nn.init.zeros_(self.lin2.bias)
        # runtime caches (plain dicts, never in the state_dict)
        self._interp = {}
        self._plane = {}
        self._reported = set()

    def applies(self, stream_name) -> bool:
        return (self.use_coarse or self.use_fine) and str(stream_name) in self.streams

    @staticmethod
    def _key(stream_name, p_r3, n):
        P = p_r3.shape[0]
        sub = p_r3[:: max(1, P // 997)].double()
        return (str(stream_name), P, n, round(float(sub.sum()), 6), round(float(sub[:, 0].abs().sum()), 6))

    @torch.no_grad()
    def bilinear(self, stream_name, p_r3, cell_of_point, domain):
        """(P, 4) compact cell index (>= 0) and (P, 4) weights (sum 1) of every point."""
        n = len(domain)
        key = self._key(stream_name, p_r3, n)
        hit = self._interp.get(key)
        if hit is not None and hit[0].device == p_r3.device:
            return hit
        import astropy.units as _u
        from astropy.coordinates import Latitude as _Lat
        from astropy.coordinates import Longitude as _Lon
        from astropy_healpix import bilinear_interpolation_weights as _bil

        p = p_r3.detach().double().cpu().numpy()
        lon = np.arctan2(p[:, 1], p[:, 0])          # tokenizer frame, as in model._pou_predict
        lat = np.arcsin(np.clip(p[:, 2], -1.0, 1.0))
        idx4, w4 = _bil(_Lon(lon, unit=_u.rad), _Lat(lat, unit=_u.rad),
                        nside=2**domain.healpix_level, order="nested")
        comp = domain.to_compact_safe(idx4.T.astype(np.int64))          # (P, 4), -1 outside
        w = np.where(comp >= 0, w4.T, 0.0)
        own = (cell_of_point % n).detach().cpu().numpy()
        wsum = w.sum(axis=1, keepdims=True)
        none = wsum[:, 0] <= 1e-12                      # all four pixels outside the domain
        w = w / np.maximum(wsum, 1e-12)
        comp = np.where(comp >= 0, comp, own[:, None])
        if none.any():
            w[none] = 0.0
            w[none, 0] = 1.0
            comp[none, 0] = own[none]
        out = (torch.as_tensor(comp, dtype=torch.long, device=p_r3.device),
               torch.as_tensor(w, dtype=torch.float32, device=p_r3.device))
        self._interp = {key: out}                       # keep one entry per call shape
        return out

    @torch.no_grad()
    def plane_km(self, stream_name, p_r3):
        """(P, 2) position in km on the plane tangent to the (fixed) centre of the points."""
        key = self._key(stream_name, p_r3, 0)
        hit = self._plane.get(key)
        if hit is not None and hit.device == p_r3.device:
            return hit
        p = p_r3.double()
        c = p.mean(dim=0)
        c = c / c.norm()
        zhat = torch.tensor([0.0, 0.0, 1.0], dtype=p.dtype, device=p.device)
        e1 = torch.linalg.cross(zhat, c)
        if float(e1.norm()) < 1e-6:                     # centre at a pole
            e1 = torch.tensor([1.0, 0.0, 0.0], dtype=p.dtype, device=p.device)
        e1 = e1 / e1.norm()
        e2 = torch.linalg.cross(c, e1)
        xy = (_R_EARTH_KM * torch.stack([p @ e1, p @ e2], dim=-1)).float()
        self._plane = {key: xy}
        return xy

    @torch.no_grad()
    def coarse(self, z, cell_of_point, idx4, w4):
        """z: (B, n, Dc) cell noise -> (P, Dc), unit variance per channel."""
        B, n, Dc = z.shape
        zf = z.reshape(B * n, Dc).float()
        base = (cell_of_point // n) * n
        out = torch.zeros(cell_of_point.shape[0], Dc, device=z.device, dtype=torch.float32)
        for k in range(4):
            out += w4[:, k : k + 1] * zf[base + idx4[:, k]]
        out = out - out.mean(dim=0, keepdim=True)
        return out / out.std(dim=0, keepdim=True).clamp(min=1e-6)

    @torch.no_grad()
    def fine(self, xy, gen):
        """xy: (P, 2) km -> (P, Df) random-wave fields (unit variance, isotropic)."""
        Df, K = self.fine_channels, self.fine_waves
        dev = xy.device
        theta = 2.0 * math.pi * torch.rand(Df, K, generator=gen, device=dev)
        lo, hi = math.log(self.fine_scales_km[0]), math.log(self.fine_scales_km[1])
        ell = torch.exp(lo + (hi - lo) * torch.rand(Df, K, generator=gen, device=dev))
        phi = 2.0 * math.pi * torch.rand(Df, K, generator=gen, device=dev)
        kx = 2.0 * math.pi * torch.cos(theta) / ell                       # (Df, K) rad/km
        ky = 2.0 * math.pi * torch.sin(theta) / ell
        out = torch.zeros(xy.shape[0], Df, device=dev, dtype=torch.float32)
        for k in range(K):
            out += torch.cos(xy[:, :1] * kx[:, k] + xy[:, 1:2] * ky[:, k] + phi[:, k])
        return out * math.sqrt(2.0 / K)

    def forward(self, zeta):
        return self.lin2(self.act(self.lin1(zeta)))


class LatentNoise(torch.nn.Module):
    def __init__(self, cf, level: int):
        super().__init__()
        sc = _cfg(cf)
        self.level = int(sc.get("level", level))
        self.noise_levels = [int(v) for v in sc.get("noise_levels", [6, 7])]
        assert all(lv <= self.level for lv in self.noise_levels), (
            f"stochastic.noise_levels {self.noise_levels} must be <= level {self.level}"
        )
        self.noise_dim = int(sc.get("noise_dim", 8))
        self.smooth_passes = int(sc.get("smooth_passes", 1))
        # smooth noise: scales in km -> number of neighbour-averaging passes (python only)
        scales = sc.get("noise_scales_km", None)
        self.noise_scales_km = [float(v) for v in scales] if scales else []
        self.cell_km = math.sqrt(4.0 * math.pi * 6371.0**2 / (12 * 4**self.level))
        self.scale_passes = [
            max(0, int(round(1.5 * (km / 2.0 / self.cell_km) ** 2))) for km in self.noise_scales_km
        ]
        self._reported = False
        self.members_train = int(sc.get("members_train", 2))
        self.members_val = int(sc.get("members_val", 8))
        self.seed = int(sc.get("seed", 1234))
        self.num_queries = int(cf.ae_local_num_queries)
        assert self.num_queries == 1, "stochastic latent: only ae_local_num_queries = 1"
        self.num_aux = int(cf.num_register_tokens + cf.num_class_tokens)
        dim = int(cf.ae_global_dim_embed)
        n_scales = len(self.noise_scales_km) if self.noise_scales_km else len(self.noise_levels)
        self.z_dim = self.noise_dim * n_scales
        hidden = int(sc.get("mlp_hidden_factor", 1) * dim)
        self.blocks = torch.nn.ModuleList(
            [
                NoiseBlock(dim, self.z_dim, int(sc.get("att_dim", 512)),
                           int(sc.get("att_heads", 8)), hidden, norm_eps=cf.get("norm_eps", 1e-5))
                for _ in range(int(sc.get("num_blocks", 1)))
            ]
        )
        # point noise: built by the model once the decoders exist (needs the query width)
        pc = sc.get("point_noise", None) or {}
        self.point_noise_cfg = dict(pc) if bool(pc.get("enabled", False)) else None
        self.point_noise = None
        # runtime state (not parameters, not in the state_dict)
        self._cur_member = 0
        self._cur_z = None
        self._cur_seed = 0
        self._maps = {}
        self._train_calls = 0
        self._eval_calls = 0
        self._was_training = True

    def build_point_noise(self, dim_out: int):
        """Called by the model constructor after the decoders (dim_out = query width)."""
        if self.point_noise_cfg is not None:
            self.point_noise = PointNoise(self.point_noise_cfg, self.z_dim, dim_out)

    def point_term(self, stream_name, t_coords, tcs_lens, batch_size, domain):
        """
        Additive query term (P, D) of the current member for the points of `stream_name`, or
        None when point noise does not apply. t_coords: (P, C) with the unit-sphere position
        in the last 3 channels; tcs_lens: (B * n + 1,) points per cell (leading 0); domain:
        the latent domain at self.level (the cells the points belong to).
        """
        pn = self.point_noise
        if pn is None or not pn.applies(stream_name) or self._cur_z is None:
            return None
        n = len(domain)
        lens = tcs_lens[1:]
        if lens.numel() != batch_size * n or self._cur_z.shape[1] != n:
            if stream_name not in pn._reported:
                pn._reported.add(stream_name)
                print(f"[point noise] {stream_name}: points not grouped by the hl{self.level} "
                      "cells of the noise; skipped", flush=True)
            return None
        dev = t_coords.device
        P = t_coords.shape[0]
        p_r3 = t_coords[:, -3:].float()
        cell_of_point = torch.repeat_interleave(
            torch.arange(batch_size * n, device=dev), lens.to(dev).long()
        )
        parts = []
        with torch.no_grad():
            if pn.use_coarse:
                idx4, w4 = pn.bilinear(stream_name, p_r3, cell_of_point, domain)
                parts.append(pn.coarse(self._cur_z, cell_of_point, idx4, w4))
            else:
                parts.append(torch.zeros(P, pn.z_dim_coarse, device=dev))
            if pn.use_fine:
                gen = torch.Generator(device=dev)
                gen.manual_seed(int((self._cur_seed * 31 + 424_243) % (2**62)))
                parts.append(pn.fine(pn.plane_km(stream_name, p_r3), gen))
            else:
                parts.append(torch.zeros(P, pn.fine_channels, device=dev))
            zeta = torch.cat(parts, dim=-1)
        term = pn(zeta.to(pn.lin1.weight.dtype))
        if not self.training and self._eval_calls == 1 and self._cur_member == 0:
            rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
            if rank == 0:
                rms = float(term.detach().float().pow(2).mean().sqrt())
                print(f"[point noise] {stream_name}: {P} points, zeta {tuple(zeta.shape)}, "
                      f"rms of query term {rms:.4g} (coarse {pn.use_coarse}, fine {pn.use_fine})",
                      flush=True)
        return term

    def num_members(self) -> int:
        return self.members_train if self.training else self.members_val

    # ------------------------------------------------------------------ noise
    def _parent_maps(self, cells: np.ndarray, device):
        key = (str(device), cells.shape[0], int(cells[0]), int(cells[-1]))
        maps = self._maps.get(key)
        if maps is None:
            maps = []
            for lv in self.noise_levels:
                parent = cells.astype(np.int64) >> (2 * (self.level - lv))
                uniq, inv = np.unique(parent, return_inverse=True)
                maps.append((len(uniq), torch.as_tensor(inv, dtype=torch.long, device=device)))
            self._maps[key] = maps
        return maps

    def begin_forward(self):
        """Call once per model forward (before member 0): advances the seed counter."""
        if self.training:
            self._train_calls += 1
            self._was_training = True
        else:
            if self._was_training:
                self._eval_calls = 0  # every validation sees the same noise
            self._was_training = False
            self._eval_calls += 1

    def draw(self, batch_size, cells, nb, member, device):
        rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
        calls = self._train_calls if self.training else self._eval_calls
        mode = 0 if self.training else 1
        s = (self.seed * 1_000_003 + rank * 7_919 + mode * 104_729 + calls * 9_973 + member) % (2**62)
        self._cur_seed = int(s)
        gen = torch.Generator(device=device)
        gen.manual_seed(int(s))
        if self.noise_scales_km:
            return self._draw_smooth(batch_size, cells.shape[0], nb, gen, device)
        zs = []
        for n_par, inv in self._parent_maps(cells, device):
            zp = torch.randn(batch_size, n_par, self.noise_dim, generator=gen, device=device)
            zs.append(zp[:, inv])
        z = torch.cat(zs, dim=-1)                                     # (B, N, z_dim)
        for _ in range(self.smooth_passes):
            z = z[:, nb].mean(dim=2)
        if self.smooth_passes > 0:
            z = z / z.std(dim=1, keepdim=True).clamp(min=1e-6)       # back to unit variance
        return z

    def _draw_smooth(self, batch_size, n_cells, nb, gen, device):
        if not self._reported:
            self._reported = True
            rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
            if rank == 0:
                txt = ", ".join(f"{km:.0f} km -> {k} passes"
                                for km, k in zip(self.noise_scales_km, self.scale_passes))
                print(f"[stochastic] smooth noise on hl{self.level} cells "
                      f"({self.cell_km:.1f} km): {txt}", flush=True)
        zs = []
        for k in self.scale_passes:
            z = torch.randn(batch_size, n_cells, self.noise_dim, generator=gen, device=device)
            for _ in range(k):
                z = z[:, nb].mean(dim=2)
            if k > 0:
                z = z - z.mean(dim=1, keepdim=True)
                z = z / z.std(dim=1, keepdim=True).clamp(min=1e-6)
            zs.append(z)
        return torch.cat(zs, dim=-1)                                  # (B, N, z_dim)

    # ---------------------------------------------------------------- forward
    def forward(self, tokens, model_params, member: int):
        """tokens: (B, num_aux + N, D) latent of self.level -> same shape, member `member`."""
        mp = model_params.params_for(self.level) if hasattr(model_params, "params_for") else model_params
        nb = mp.hp_nbours.long()
        cells = np.asarray(mp.domain.active_cells)
        na = self.num_aux
        x = tokens[:, na:]
        z = self.draw(x.shape[0], cells, nb, member, x.device).to(x.dtype)
        # kept for the point noise of this member (decoders run right after this call)
        self._cur_member = int(member)
        self._cur_z = z.detach()
        for blk in self.blocks:
            x = blk(x, z, nb)
        return torch.cat([tokens[:, :na], x], dim=1) if na > 0 else x
