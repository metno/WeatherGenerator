"""Per-level diagnostic of the Haar CRPS and Haar MSE losses on an inference / validation output.

For every channel and every Haar level l it prints:
  s_l        RMS of the target detail coefficients (LH, HL, HH) at level l, over valid
             positions: the typical size of the coefficients at that scale
  crps       the level loss L_l exactly as in global_haar_wavelet_reshape_varweighted_crps
             (inverse-variance weighted mean over positions, mean over the 3 bands)
  share      L_l / sum_l L_l: the share of each level in the CRPS loss as it is now
  share_n    the same share if each level were divided by s_l (proposed level_norm)
  mse        the level loss M_l of global_haar_wavelet_reshape_varweighted (Haar MSE of the
             ensemble mean, same weights), mean over the 3 bands
  mshare     M_l / sum_l M_l: the share of each level in the Haar MSE as it is now
  mshare_n   the same share if each level were divided by s_l**2 (proposed level_norm)
  flat_w     fraction of valid positions where the target detail energy is < eps, i.e.
             where the weight w = 1/(energy + eps) is ~flat (no relative weighting)
  energy     RMS of the member coefficients / s_l (1 = members as energetic as the target)
  spr/skl    spread / skill of the coefficients: sqrt(unbiased ensemble variance) /
             sqrt(E/(E+1) * mean (ens. mean - target)^2); about 1 for a calibrated ensemble

Second table: the large scales, after Gaussian smoothing with standard deviation sigma_km
(normalised smoothing with the valid mask, scored cells as in global_smooth_crps):
  crps_s     the global_smooth_crps value at that sigma (sigma 25 km = the e06 loss term)
  spr/skl    spread / skill of the smoothed fields (same definition as above);
             > 1: members differ more than their error (over-dispersed), < 1: too similar
  spread     RMS difference between members / RMS of the smoothed target anomaly
  error      RMS error of the smoothed ensemble mean / RMS of the smoothed target anomaly

Third table: direction check. The three Haar detail bands of one 2x2 block are
  dx  ((a+c)-(b+d))/2: change along x (grid columns); large for streaks parallel to y
  dy  ((a+b)-(c+d))/2: change along y (grid rows);    large for streaks parallel to x
  dd  ((a+d)-(b+c))/2: diagonal (checkerboard) change
For every level it prints, per band, the energy RMS(members) / RMS(target), and
  x/y_t      RMS(dx) / RMS(dy) of the target: its own anisotropy (1 = no preferred direction)
  x/y_p      the same for the members
  aniso      x/y_p / x/y_t: > 1 the prediction has too much change along x (streaks along y,
             "vertical" streaks on a map with y up), < 1 too much change along y
  d/xy_p     RMS(dd) / RMS(dx, dy) of the members over the same of the target (> 1: checkerboard)

Fourth table: correlation length (streaks). Each field is high-passed (minus its Gaussian
smoothing with sigma = --hp-km, normalised with the valid mask), then the correlation r(k)
between points k grid steps apart is computed along x, y and the two diagonals (d+ = +x+y,
d- = +x-y), over pairs of valid points, pooled over samples (and members):
  target     the target
  member     each member
  error      member - target
  mem_diff   member 1 - member 2 (the structure added by the noise)
It prints r(k) (mean over channels) and, per channel, the e-folding length in km (first
distance where r < 1/e) per direction. Streaks show as a long length in one direction
compared with the target; the direction tells whether they follow the grid axes (x, y)
or the diagonals (as HEALPix diamond cells may on this grid).

Values are normalised per channel with the dataset statistics (mean, stdev), as the loss
sees them. No random offset (as in validation).

Usage (from the repository root, on a login or compute node):
  uv run --offline python scripts/metno_checks/diag_haar_crps_levels.py RUN_ID \
      [--mini-epoch 0] [--rank 0] [--samples 8] [--stream CARRA2] \
      [--template .../carra2_rhombus_template.npz] \
      [--stats /e/data1/slmet/CARRA2/carra2-nordic-2016-2025-6h-v1.zarr] \
      [--levels 5] [--eps 0.1] [--alpha 0.95]
"""

import argparse
import math

import numpy as np
import torch

import weathergen.train.loss_modules.loss_functions as lf
from weathergen.common.config import get_model_results
from weathergen.common.io import zarrio_reader

p = argparse.ArgumentParser()
p.add_argument("run_id")
p.add_argument("--mini-epoch", type=int, default=0)
p.add_argument("--rank", type=int, default=0)
p.add_argument("--fstep", type=int, default=None, help="forecast step (default: first)")
p.add_argument("--samples", type=int, default=8, help="number of samples to use (0 = all)")
p.add_argument("--stream", default="CARRA2")
p.add_argument("--template", default="/e/home/jusers/lussana1/jupiter/templates/carra2_rhombus_template.npz")
p.add_argument("--stats", default="/e/data1/slmet/CARRA2/carra2-nordic-2016-2025-6h-v1.zarr",
               help="anemoi dataset with the normalisation statistics ('' = per-sample target std)")
p.add_argument("--levels", type=int, default=5)
p.add_argument("--eps", type=float, default=0.1)
p.add_argument("--alpha", type=float, default=0.95)
p.add_argument("--smooth-km", type=float, nargs="+", default=[25.0, 50.0, 100.0],
               help="Gaussian sigmas (km) for the large-scale table")
p.add_argument("--grid-km", type=float, default=2.5)
p.add_argument("--min-coverage", type=float, default=0.5)
p.add_argument("--hp-km", type=float, default=25.0,
               help="Gaussian sigma (km) of the high-pass for the correlation-length table")
args = p.parse_args()
L, eps, alpha = args.levels, args.eps, args.alpha


def haar(F):
    a, b, c, d = F[..., 0::2, 0::2], F[..., 0::2, 1::2], F[..., 1::2, 0::2], F[..., 1::2, 1::2]
    return (a + b + c + d) / 2, ((a + c) - (b + d)) / 2, ((a + b) - (c + d)) / 2, ((a + d) - (b + c)) / 2


def load_stats(path, channels):
    if not path:
        return None
    try:
        from anemoi.datasets import open_dataset
        ds = open_dataset(path)
        idx = [ds.variables.index(ch) for ch in channels]
        return np.asarray(ds.statistics["mean"])[idx], np.asarray(ds.statistics["stdev"])[idx]
    except Exception as e:  # noqa: BLE001
        print(f"WARNING: could not read statistics from {path} ({e}); "
              f"using the per-sample target mean/std instead")
        return None


fname = get_model_results(args.run_id, args.mini_epoch, args.rank)
print(f"results: {fname}")


def _owner():
    pass


_owner.__name__ = "diag_haar_crps_levels"
tmpl, (ny, nx) = lf._load_haar_template(_owner, args.template, args.stream, "diag")
assert tmpl is not None, f"cannot read template {args.template}"

LAGS = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32]
DIRS = {"x": (0, 1), "y": (1, 0), "d+": (1, 1), "d-": (1, -1)}   # (step in y, step in x)


def _pairs(A, k, dy, dx):
    """(a, b): A at points p and p + k*(dy, dx), over the overlapping part of the grid."""
    oy, ox = dy * k, dx * k
    ny_, nx_ = A.shape[-2], A.shape[-1]
    ya, yb = slice(0, ny_ - oy), slice(oy, ny_)
    xa, xb = (slice(0, nx_ - ox), slice(ox, nx_)) if ox >= 0 else (slice(-ox, nx_), slice(0, nx_ + ox))
    return A[..., ya, xa], A[..., yb, xb]


def corr_sums(A, V):
    """A: (..., C, ny, nx) high-passed field (0 where invalid); V: (C, ny, nx) valid mask (0/1).
    Returns sums (num, saa, sbb) of shape (C, len(DIRS), len(LAGS))."""
    C_ = V.shape[0]
    out = torch.zeros(3, C_, len(DIRS), len(LAGS), dtype=torch.double)
    lead = tuple(range(A.dim() - 3))
    for di, (dy, dx) in enumerate(DIRS.values()):
        for ki, k in enumerate(LAGS):
            a, b = _pairs(A, k, dy, dx)
            va, vb = _pairs(V, k, dy, dx)
            m = va * vb
            for j, t in enumerate([a * b, a * a, b * b]):
                t = (t * m).sum((-2, -1))
                out[j, :, di, ki] += t.sum(lead) if lead else t
    return out


def highpass(F, V, sig):
    den = lf._gaussian_blur_2d(V, sig).clamp(min=1e-6)
    return (F - lf._gaussian_blur_2d(F * V, sig) / den) * V


acc_c = None  # correlation sums per field
acc = None  # accumulated sums per (channel, level)
acc_s = None  # large-scale (smoothed) sums per (channel, sigma)
n_smooth = 0
n_used = 0
with zarrio_reader(fname) as zio:
    samples = sorted(int(s) for s in zio.samples)
    if args.samples > 0:
        samples = samples[: args.samples]
    fstep = args.fstep if args.fstep is not None else sorted(int(f) for f in zio.forecast_steps)[0]
    stats = None
    for s in samples:
        item = zio.get_data(s, args.stream, fstep)
        if item.target is None or item.prediction is None:
            continue
        y = np.asarray(item.target.data, dtype=np.float64)          # (P, C)
        x = np.asarray(item.prediction.data, dtype=np.float64)      # (P, C, E)
        if y.shape[0] == 0:
            continue
        chans = list(item.target.channels)
        coords = torch.tensor(np.asarray(item.target.coords), dtype=torch.float32)
        if stats is None and n_used == 0:
            stats = load_stats(args.stats, chans)
            print(f"channels: {chans}; members: {x.shape[2]}; samples: {len(samples)}; "
                  f"normalisation: {'dataset statistics' if stats is not None else 'per-sample'}")
        if stats is not None:
            mu, sd = stats
        else:
            mu, sd = np.nanmean(y, 0), np.nanstd(y, 0)
        y = (y - mu) / sd
        x = (x - mu[None, :, None]) / sd[None, :, None]
        P, C = y.shape
        E = x.shape[2]
        yt = torch.from_numpy(y)
        xt = torch.from_numpy(x).permute(2, 0, 1)                    # (E, P, C)

        # regrid exactly as the loss (nearest, valid mask, members := target on invalid)
        nan_t = torch.isnan(yt)
        tgt = torch.where(nan_t, torch.zeros_like(yt), yt)
        prd = torch.where(nan_t.unsqueeze(0), torch.zeros_like(xt), xt)
        p_cols = prd.permute(1, 0, 2).reshape(P, E * C).float()
        t_cols = tgt.repeat(1, E).float()
        nan_ind = nan_t.float()
        t_flat, p_flat, valid_cell, empty = lf._reshape_regrid_to_grid(
            torch.cat([t_cols, nan_ind], 1), torch.cat([p_cols, nan_ind], 1), coords, tmpl,
            ny, nx, E * C + C, torch.device("cpu"), stream_name=args.stream, _report_owner=_owner)
        if empty:
            print(f"sample {s}: template does not cover the data; skipped")
            continue
        Y = t_flat[:, :C].reshape(ny, nx, C).permute(2, 0, 1).double()
        X = p_flat[:, : E * C].reshape(ny, nx, E, C).permute(2, 3, 0, 1).double()
        nan_g = t_flat[:, E * C:].reshape(ny, nx, C).permute(2, 0, 1) > 0
        valid = valid_cell.view(1, ny, nx) & ~nan_g
        X = torch.where(valid.unsqueeze(0), X, Y.unsqueeze(0))

        # ---- correlation length of the fine-scale part (streaks) ----
        vv_c = valid.double()
        sig_hp = args.hp_km / args.grid_km
        Th = highpass(Y, vv_c, sig_hp)
        Ph = highpass(X, vv_c.unsqueeze(0), sig_hp)
        fields = {"target": Th, "member": Ph, "error": Ph - Th.unsqueeze(0)}
        if E > 1:
            fields["mem_diff"] = Ph[0] - Ph[1]
        if acc_c is None:
            acc_c = {k: 0.0 for k in fields}
        for k_, A_ in fields.items():
            acc_c[k_] = acc_c[k_] + corr_sums(A_, vv_c)

        # ---- large scales: Gaussian-smoothed fields (as global_smooth_crps) ----
        if E > 1:
            if acc_s is None:
                acc_s = {k: torch.zeros(C, len(args.smooth_km), dtype=torch.double)
                         for k in ["crps", "spr", "skl", "d2", "e2", "a2", "n"]}
            vv = valid.double()
            gE_s = alpha / (E * (E - 1)) + (1 - alpha) / E**2
            for si, skm in enumerate(args.smooth_km):
                sig = skm / args.grid_km
                den = lf._gaussian_blur_2d(vv, sig)
                St = lf._gaussian_blur_2d(Y * vv, sig) / den.clamp(min=1e-6)
                Sx = lf._gaussian_blur_2d(X * vv.unsqueeze(0), sig) / den.clamp(min=1e-6).unsqueeze(0)
                msk = (vv > 0) & (den >= args.min_coverage)
                mf = msk.double()
                nm = mf.sum((1, 2)).clamp(min=2.0)
                mu = (St * mf).sum((1, 2)) / nm
                a2 = (((St - mu.view(C, 1, 1)) ** 2) * mf).sum((1, 2)) / (nm - 1)
                cr = (Sx - St.unsqueeze(0)).abs().mean(0)
                for i in range(E - 1):
                    cr = cr - gE_s * (Sx[i].unsqueeze(0) - Sx[i + 1:]).abs().sum(0)
                acc_s["crps"][:, si] += (cr * mf).sum((1, 2)) / nm / a2.sqrt().clamp(min=1e-6)
                acc_s["spr"][:, si] += (Sx.var(0, unbiased=True) * mf).sum((1, 2))
                acc_s["skl"][:, si] += (((Sx.mean(0) - St) ** 2) * mf).sum((1, 2)) * E / (E + 1)
                acc_s["d2"][:, si] += (((Sx[0] - Sx[1]) ** 2) * mf).sum((1, 2))
                acc_s["e2"][:, si] += (((Sx.mean(0) - St) ** 2) * mf).sum((1, 2))
                acc_s["a2"][:, si] += a2 * mf.sum((1, 2))
                acc_s["n"][:, si] += mf.sum((1, 2))
            n_smooth += 1

        f = 2**L
        Ny, Nx = math.ceil(ny / f) * f, math.ceil(nx / f) * f
        Yp = torch.zeros(C, Ny, Nx, dtype=torch.double)
        Yp[:, :ny, :nx] = Y
        Xp = torch.zeros(E, C, Ny, Nx, dtype=torch.double)
        Xp[..., :ny, :nx] = X
        Vp = torch.zeros(C, Ny, Nx, dtype=torch.double)
        Vp[:, :ny, :nx] = valid.double()

        if acc is None:
            keys = ["crps", "mse", "s2", "nv", "flat", "xe2", "spr", "skl"]
            acc = {k: torch.zeros(C, L, dtype=torch.double) for k in keys}
            acc["s2b"] = torch.zeros(C, L, 3, dtype=torch.double)   # per band (dx, dy, dd)
            acc["xe2b"] = torch.zeros(C, L, 3, dtype=torch.double)
        gE = alpha / (E * (E - 1)) + (1 - alpha) / E**2 if E > 1 else 0.0
        Yl, Xl, Vl = Yp, Xp, Vp
        for lvl in range(L):
            YLL, *Yb = haar(Yl)
            XLL, *Xb = haar(Xl)
            # a coefficient is "valid" if its whole 2x2 block of the previous level is valid
            vb = torch.minimum(torch.minimum(Vl[..., 0::2, 0::2], Vl[..., 0::2, 1::2]),
                               torch.minimum(Vl[..., 1::2, 0::2], Vl[..., 1::2, 1::2]))
            en = Yb[0] ** 2 + Yb[1] ** 2 + Yb[2] ** 2
            w = 1.0 / (en + eps)
            Ll = 0.0
            Ml = 0.0
            for bi, (yb, xb) in enumerate(zip(Yb, Xb)):
                Ml = Ml + (w * (xb.mean(0) - yb) ** 2).sum((1, 2)) / w.sum((1, 2))
                crps = (xb - yb).abs().mean(0)
                for i in range(E - 1):
                    crps = crps - gE * (xb[i].unsqueeze(0) - xb[i + 1:]).abs().sum(0)
                Ll = Ll + (w * crps).sum((1, 2)) / w.sum((1, 2))
                acc["s2"][:, lvl] += (vb * yb**2).sum((1, 2))
                acc["xe2"][:, lvl] += (vb * (xb**2).mean(0)).sum((1, 2))
                acc["s2b"][:, lvl, bi] += (vb * yb**2).sum((1, 2))
                acc["xe2b"][:, lvl, bi] += (vb * (xb**2).mean(0)).sum((1, 2))
                if E > 1:
                    acc["spr"][:, lvl] += (vb * xb.var(0, unbiased=True)).sum((1, 2))
                    acc["skl"][:, lvl] += (vb * (xb.mean(0) - yb) ** 2).sum((1, 2)) * E / (E + 1)
            acc["crps"][:, lvl] += Ll / 3
            acc["mse"][:, lvl] += Ml / 3
            acc["nv"][:, lvl] += 3 * vb.sum((1, 2))
            acc["flat"][:, lvl] += (vb * (en < eps)).sum((1, 2))
            Yl, Xl, Vl = YLL, XLL, vb
        n_used += 1

assert n_used > 0, "no usable samples"
crps = acc["crps"] / n_used
s_l = (acc["s2"] / acc["nv"]).sqrt()
share = crps / crps.sum(1, keepdim=True)
cn = crps / s_l
share_n = cn / cn.sum(1, keepdim=True)
mse = acc["mse"] / n_used
mshare = mse / mse.sum(1, keepdim=True)
mn = mse / s_l**2
mshare_n = mn / mn.sum(1, keepdim=True)
flat = acc["flat"] / (acc["nv"] / 3)
energy = (acc["xe2"] / acc["nv"]).sqrt() / s_l
ratio = (acc["spr"] / acc["skl"].clamp(min=1e-30)).sqrt()

km = [f"{2.5 * 2**l:g}-{2.5 * 2**(l + 1):g} km" for l in range(L)]
print(f"\n{n_used} samples, levels: " + ", ".join(f"L{l} {km[l]}" for l in range(L)))
cols = ["s_l", "crps", "share", "share_n", "mse", "mshare", "mshare_n", "flat_w", "energy", "spr/skl"]
for c, ch in enumerate(chans):
    print(f"\n{ch}")
    print("  level " + "".join(f"{h:>10}" for h in cols))
    for lvl in range(L):
        vals = [s_l[c, lvl], crps[c, lvl], share[c, lvl], share_n[c, lvl], mse[c, lvl],
                mshare[c, lvl], mshare_n[c, lvl], flat[c, lvl],
                energy[c, lvl], ratio[c, lvl]]
        print(f"  L{lvl}    " + "".join(f"{float(v):10.4f}" for v in vals))

print("\nmean over channels")
print("  level " + "".join(f"{h:>10}" for h in cols))
for lvl in range(L):
    vals = [s_l[:, lvl].mean(), crps[:, lvl].mean(), share[:, lvl].mean(), share_n[:, lvl].mean(),
            mse[:, lvl].mean(), mshare[:, lvl].mean(), mshare_n[:, lvl].mean(),
            flat[:, lvl].mean(), energy[:, lvl].mean(), ratio[:, lvl].mean()]
    print(f"  L{lvl}    " + "".join(f"{float(v):10.4f}" for v in vals))
print("\nshare / mshare: share of each level in the Haar CRPS / Haar MSE now; "
      "share_n / mshare_n: if each level were divided by s_l / s_l**2")

# ---- direction check (per Haar band) ----
tb = acc["s2b"].sqrt()                     # RMS target per band (common factor cancels)
pb = acc["xe2b"].sqrt()                    # RMS members per band
eb = pb / tb.clamp(min=1e-30)              # energy per band
xy_t = tb[..., 0] / tb[..., 1].clamp(min=1e-30)
xy_p = pb[..., 0] / pb[..., 1].clamp(min=1e-30)
aniso = xy_p / xy_t.clamp(min=1e-30)
dxy_t = tb[..., 2] / ((tb[..., 0] ** 2 + tb[..., 1] ** 2) / 2).sqrt().clamp(min=1e-30)
dxy_p = pb[..., 2] / ((pb[..., 0] ** 2 + pb[..., 1] ** 2) / 2).sqrt().clamp(min=1e-30)
dchk = dxy_p / dxy_t.clamp(min=1e-30)
cols_d = ["e_dx", "e_dy", "e_dd", "x/y_t", "x/y_p", "aniso", "d/xy_p"]
print("\nDirection check (Haar bands dx: change along x, dy: change along y, dd: diagonal)")
for c, ch in enumerate(chans):
    print(f"\n{ch}")
    print("  level " + "".join(f"{h:>10}" for h in cols_d))
    for lvl in range(L):
        vals = [eb[c, lvl, 0], eb[c, lvl, 1], eb[c, lvl, 2], xy_t[c, lvl], xy_p[c, lvl],
                aniso[c, lvl], dchk[c, lvl]]
        print(f"  L{lvl}    " + "".join(f"{float(v):10.4f}" for v in vals))
print("\nmean over channels")
print("  level " + "".join(f"{h:>10}" for h in cols_d))
for lvl in range(L):
    vals = [eb[:, lvl, 0].mean(), eb[:, lvl, 1].mean(), eb[:, lvl, 2].mean(), xy_t[:, lvl].mean(),
            xy_p[:, lvl].mean(), aniso[:, lvl].mean(), dchk[:, lvl].mean()]
    print(f"  L{lvl}    " + "".join(f"{float(v):10.4f}" for v in vals))
print("\naniso > 1: too much change along x (streaks along y, vertical on the map); < 1: along y.")
print("Check the sign once on a map: streaks along the map's vertical should give aniso > 1.")

# ---- correlation length ----
def efold_km(r, diag):
    """First distance (km) where r < 1/e, linear interpolation between lags."""
    step = args.grid_km * (math.sqrt(2.0) if diag else 1.0)
    thr = math.exp(-1.0)
    prev_k, prev_r = 0, 1.0
    for k, rk in zip(LAGS, r):
        rk = float(rk)
        if rk < thr:
            kk = prev_k + (prev_r - thr) / max(prev_r - rk, 1e-12) * (k - prev_k)
            return kk * step
        prev_k, prev_r = k, rk
    return float("inf")


if acc_c is not None:
    rr = {k: v[0] / (v[1] * v[2]).sqrt().clamp(min=1e-30) for k, v in acc_c.items()}  # (C, D, K)
    dnames = list(DIRS)
    print(f"\nCorrelation of the fine-scale part (minus Gaussian smoothing, sigma {args.hp_km:g} km); "
          f"lags in grid steps ({args.grid_km:g} km; x sqrt(2) on diagonals)")
    print("\nmean over channels: r(k)")
    for k_, r_ in rr.items():
        print(f"\n  {k_}")
        print("    dir  " + "".join(f"{k:>7d}" for k in LAGS))
        for di, dn in enumerate(dnames):
            print(f"    {dn:<4} " + "".join(f"{float(v):7.3f}" for v in r_[:, di].mean(0)))
    print("\ne-folding length (km) per direction; ratio = longest / shortest direction")
    hdr = "".join(f"{d:>8}" for d in dnames) + f"{'ratio':>8}"
    for c, ch in enumerate(chans):
        print(f"\n{ch}")
        print("  field     " + hdr)
        for k_, r_ in rr.items():
            ls = [efold_km(r_[c, di], dn.startswith("d")) for di, dn in enumerate(dnames)]
            ratio = max(ls) / max(min(ls), 1e-12)
            print(f"  {k_:<9} " + "".join(f"{v:8.1f}" for v in ls) + f"{ratio:8.2f}")
    print("\nStreaks: member / mem_diff / error lengths much longer than the target's in one")
    print("direction (ratio well above the target's). inf: r stays above 1/e up to the largest lag.")

if acc_s is not None and n_smooth > 0:
    ks = args.smooth_km
    crps_s = acc_s["crps"] / n_smooth
    r_s = (acc_s["spr"] / acc_s["skl"].clamp(min=1e-30)).sqrt()
    sp_s = (acc_s["d2"] / acc_s["a2"].clamp(min=1e-30)).sqrt()
    er_s = (acc_s["e2"] / acc_s["a2"].clamp(min=1e-30)).sqrt()
    cols_s = ["crps_s", "spr/skl", "spread", "error"]
    print(f"\nLarge scales (Gaussian smoothing, sigma in km; {n_smooth} samples)")
    for c, ch in enumerate(chans):
        print(f"\n{ch}")
        print("  sigma   " + "".join(f"{h:>10}" for h in cols_s))
        for si, skm in enumerate(ks):
            vals = [crps_s[c, si], r_s[c, si], sp_s[c, si], er_s[c, si]]
            print(f"  {skm:5.0f}   " + "".join(f"{float(v):10.4f}" for v in vals))
    print("\nmean over channels")
    print("  sigma   " + "".join(f"{h:>10}" for h in cols_s))
    for si, skm in enumerate(ks):
        vals = [crps_s[:, si].mean(), r_s[:, si].mean(), sp_s[:, si].mean(), er_s[:, si].mean()]
        print(f"  {skm:5.0f}   " + "".join(f"{float(v):10.4f}" for v in vals))
    print("\nspr/skl > 1: members differ more than their error (over-dispersed); < 1: too similar.")
    print("spread / error: RMS member difference / RMS ensemble-mean error, both relative to the")
    print("RMS of the smoothed target anomaly.")
elif acc_s is None:
    print("\n(one member only: no large-scale spread table)")
