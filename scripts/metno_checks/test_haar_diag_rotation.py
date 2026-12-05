"""diag_bands and haar_random_rotation in the Haar CRPS (and rotation in the Haar MSE), CPU.
Usage: python test_haar_diag_rotation.py <repo> [commit_before]
  (commit_before = the commit BEFORE this change, e.g. ae0f64a)
  1) options off: identical to the code before the change (both losses, training and
     validation mode, with a hole in the domain)
  2) diag_bands: target with streaks along one grid diagonal; members with streaks along
     the SAME diagonal vs along the OTHER one. The axis bands alone score the two cases
     about the same (they cannot see the diagonal); with diag_bands the wrong orientation
     costs clearly more
  3) haar_random_rotation: target with streaks at 30 degrees; members at 30 degrees vs at
     150 degrees (the mirror image, invisible to the axis bands). Averaged over training
     steps, the rotation makes the wrong orientation cost clearly more
  4) rotation helper: angle 0 returns the grid unchanged; the rotated valid area matches
     the original area; invalid cells (hole) stay loss-neutral (finite loss)
  5) validation mode (no gradients): no rotation (equal to the option off); training
     mode: finite, gradients flow to the members (both losses)
Runs on CPU without the weathergen package (loads loss_functions.py from the repo)."""
import importlib.util
import math
import random
import subprocess
import sys
import types

import numpy as np
import torch

repo = sys.argv[1]
commit = sys.argv[2] if len(sys.argv) > 2 else "HEAD"
path = f"{repo}/src/weathergen/train/loss_modules/loss_functions.py"
spec = importlib.util.spec_from_file_location("lf_new", path)
lf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lf)
src = subprocess.run(["git", "-C", repo, "show", f"{commit}:src/weathergen/train/loss_modules/loss_functions.py"],
                     capture_output=True, text=True, check=True).stdout
old = types.ModuleType("lf_old")
old.__file__ = path
exec(compile(src, "old_loss_functions.py", "exec"), old.__dict__)

ok = True


def check(name, cond, info=""):
    global ok
    print(f"{'PASS' if cond else 'FAIL'}  {name}  {info}")
    ok = ok and bool(cond)


ny, nx, L = 128, 120, 4
lat = np.linspace(55.0, 70.0, ny)[:, None].repeat(nx, 1)
lon = np.linspace(0.0, 30.0, nx)[None, :].repeat(ny, 0)
tmpl = "/tmp/tmpl_diag_rotation.npz"
np.savez(tmpl, lat=lat.ravel(), lon=lon.ravel(), ny=ny, nx=nx)
coords = torch.tensor(np.stack([lat.ravel(), lon.ravel()], 1), dtype=torch.float32)
I, J = torch.meshgrid(torch.arange(ny, dtype=torch.float32), torch.arange(nx, dtype=torch.float32),
                      indexing="ij")


def streaks(angle_deg, seed, amp=1.0):
    """Field constant along the direction angle_deg (x = column, y = row), random profile
    across it with wavelengths 6..24 grid steps (continuous, exact for any angle)."""
    g = torch.Generator().manual_seed(seed)
    a = math.radians(angle_deg)
    s = -math.sin(a) * J + math.cos(a) * I          # coordinate across the streaks
    f = torch.zeros(ny, nx)
    for _ in range(12):
        lam = 6.0 + 18.0 * torch.rand(1, generator=g).item()
        ph = 2 * math.pi * torch.rand(1, generator=g).item()
        f = f + torch.randn(1, generator=g).item() * torch.cos(2 * math.pi * s / lam + ph)
    return amp * f / f.std()


def as_inputs(T, Ms):
    return T.reshape(-1, 1), torch.stack([m.reshape(-1, 1) for m in Ms])


CRPS = dict(template_path=tmpl, num_levels=L, var_weight_epsilon=0.1, crps_alpha=0.95,
            level_norm=True, haar_random_shift=True)
MSE = dict(template_path=tmpl, num_levels=L, var_weight_epsilon=0.1, level_norm=True,
           haar_random_shift=True)


def crps(fn_mod, T, Ms, **kw):
    t, p = as_inputs(T, Ms)
    return fn_mod.global_haar_wavelet_reshape_varweighted_crps(t, p, coords, None, None, **{**CRPS, **kw})[0]


def mse(fn_mod, T, Ms, **kw):
    t, p = as_inputs(T, Ms)
    return fn_mod.global_haar_wavelet_reshape_varweighted(t, p, coords, None, None, **{**MSE, **kw})[0]


# ---- 1) options off: identical to the old code ----
torch.manual_seed(0)
T = streaks(20, 1) + 0.3 * torch.randn(ny, nx)
Ms = [T + 0.5 * streaks(60, 2 + m) for m in range(2)]
keep = ~((lat.ravel() > 66) & (lon.ravel() > 22))                     # hole in the domain
th, ph_ = T.reshape(-1, 1)[keep], torch.stack([m.reshape(-1, 1) for m in Ms])[:, keep]
ch = coords[torch.from_numpy(keep)]
for mode in ("train", "val"):
    with torch.set_grad_enabled(mode == "train"):
        for name, kw in (("crps", CRPS), ("mse", MSE)):
            fn_new = getattr(lf, "global_haar_wavelet_reshape_varweighted" + ("_crps" if name == "crps" else ""))
            fn_old = getattr(old, "global_haar_wavelet_reshape_varweighted" + ("_crps" if name == "crps" else ""))
            for tt, pp, cc, tag in ((T.reshape(-1, 1), torch.stack([m.reshape(-1, 1) for m in Ms]), coords, "full"),
                                    (th, ph_, ch, "hole")):
                random.seed(5)
                a = fn_new(tt, pp, cc, None, None, **kw)[0]
                random.seed(5)
                b = fn_old(tt, pp, cc, None, None, **kw)[0]
                check(f"1 off = old ({name}, {mode}, {tag})", torch.allclose(a, b, rtol=0, atol=0),
                      f"{a.item():.8f} vs {b.item():.8f}")

# ---- 2) diag_bands: right vs wrong diagonal ----
def ratio(kw, ang_t, ang_right, ang_wrong, seeds=range(8), train=False):
    r, w = [], []
    with torch.set_grad_enabled(train):
        for sd in seeds:
            T = streaks(ang_t, 100 + sd)
            right = [streaks(ang_right, 200 + 10 * sd + m) for m in range(2)]
            wrong = [streaks(ang_wrong, 200 + 10 * sd + m) for m in range(2)]
            random.seed(sd)
            r.append(crps(lf, T, right, **kw).item())
            random.seed(sd)
            w.append(crps(lf, T, wrong, **kw).item())
    return float(np.mean(w) / np.mean(r))


r_axis = ratio({}, 45, 45, 135)
r_diag = ratio({"diag_bands": True}, 45, 45, 135)
check("2 axis bands barely see the diagonal (wrong/right ~ 1)", abs(r_axis - 1) < 0.1, f"{r_axis:.3f}")
check("2 diag_bands: wrong diagonal costs more", r_diag > r_axis + 0.15, f"{r_diag:.3f} vs {r_axis:.3f}")

# ---- 3) random rotation: 30 vs 150 degrees (mirror images) ----
r_norot = ratio({}, 30, 30, 150, seeds=range(16), train=True)
r_rot = ratio({"haar_random_rotation": 1.0}, 30, 30, 150, seeds=range(16), train=True)
check("3 axis bands, no rotation: mirror orientation ~ same cost", abs(r_norot - 1) < 0.1, f"{r_norot:.3f}")
check("3 random rotation: wrong orientation costs more", r_rot > r_norot + 0.1, f"{r_rot:.3f} vs {r_norot:.3f}")
r_both = ratio({"diag_bands": True, "haar_random_rotation": 0.5}, 30, 30, 150, seeds=range(16), train=True)
r_dg30 = ratio({"diag_bands": True}, 30, 30, 150, seeds=range(16), train=True)
print(f"      (info, 30 vs 150 deg: diag_bands only {r_dg30:.3f}; diag_bands + rotation 0.5 {r_both:.3f})")

# ---- 4) rotation helper ----
f = torch.randn(2, 3, ny, nx)
v = torch.ones(3, ny, nx, dtype=torch.bool)
(f0,), v0 = lf._rotate_grids([f], v, 0.0)
check("4 angle 0: unchanged", f0.shape == f.shape and torch.allclose(f0, f, atol=1e-4) and bool(v0.all()),
      f"max diff {float((f0 - f).abs().max()):.2e}")
(_,), vr = lf._rotate_grids([f], v, math.radians(33))
area = vr[0].sum().item() / (ny * nx)
check("4 rotated valid area ~ original (edge cells lost only)", 0.95 < area <= 1.0, f"{area:.3f}")
vh = v.clone()
vh[:, 40:60, 50:70] = False
(_,), vrh = lf._rotate_grids([f], vh, math.radians(33))
area_h = vrh[0].sum().item() / vh[0].sum().item()
check("4 hole: rotated valid area ~ original", 0.93 < area_h <= 1.0, f"{area_h:.3f}")
with torch.enable_grad():
    random.seed(1)
    th_g = th.clone()
    lh = lf.global_haar_wavelet_reshape_varweighted_crps(th_g, ph_, ch, None, None,
                                                         **{**CRPS, "haar_random_rotation": 1.0})[0]
    random.seed(1)
    l0 = lf.global_haar_wavelet_reshape_varweighted_crps(th_g, ph_, ch, None, None, **CRPS)[0]
check("4 hole + rotation: finite, same size as without", bool(torch.isfinite(lh)) and 0.5 < lh.item() / l0.item() < 2.0,
      f"{lh.item():.4f} vs {l0.item():.4f}")

# ---- 5) validation: no rotation; training: gradients ----
T = streaks(20, 7)
Ms = [streaks(70, 8 + m) for m in range(2)]
with torch.no_grad():
    a = crps(lf, T, Ms, diag_bands=False, haar_random_rotation=1.0)
    b = crps(lf, T, Ms)
    c = mse(lf, T, Ms, haar_random_rotation=1.0)
    d = mse(lf, T, Ms)
check("5 validation: rotation off (crps)", torch.equal(a, b), f"{a.item():.6f} vs {b.item():.6f}")
check("5 validation: rotation off (mse)", torch.equal(c, d), f"{c.item():.6f} vs {d.item():.6f}")
for name, fn, kw in (("crps", crps, {"diag_bands": True, "haar_random_rotation": 1.0}),
                     ("mse", mse, {"haar_random_rotation": 1.0})):
    Mg = [m.clone().requires_grad_(True) for m in Ms]
    with torch.enable_grad():
        random.seed(3)
        loss = fn(lf, T, Mg, **kw)
        loss.backward()
    g = sum(float(m.grad.abs().sum()) for m in Mg)
    check(f"5 training ({name}): finite loss, gradients flow", bool(torch.isfinite(loss)) and g > 0,
          f"loss {loss.item():.4f}, |grad| {g:.3e}")

print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
sys.exit(0 if ok else 1)
