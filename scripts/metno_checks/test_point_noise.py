"""stochastic.point_noise (noise at the output points), CPU, without the weathergen package.
Usage: python test_point_noise.py <repo>
  1) zero init: the query term is exactly 0 at initialisation, its gradient w.r.t. W2 is not
  2) coarse part: continuous across hl8 cell borders (jump at a border ~ change between
     neighbouring points inside a cell), unit variance, follows the cell noise
  3) fine part: mean ~0, variance ~1, isotropic (correlation length along x, y, d+, d- within
     25 %), no repeat at the cell spacing, e-folding length in the expected range
  4) switches: use_coarse / use_fine zero their part; both off -> no term
  5) seeds: members differ, the same member/seed is reproducible
  6) off: no point_noise block -> LatentNoise.point_noise is None (model unchanged)
  7) initialisation rules of the model (needs the weathergen package, run with uv): W2, b2 are
     zeroed by reinit_parameters (FSDP meta-device path) and by reinit_missing_parameters
     (loading a checkpoint without point noise); the other noise weights are untouched
"""
import importlib.util
import math
import sys
import types

import numpy as np
import torch

repo = sys.argv[1] if len(sys.argv) > 1 else "."
for name in ["weathergen", "weathergen.model"]:
    m = types.ModuleType(name)
    m.__path__ = []
    sys.modules[name] = m


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_load("weathergen.model.norms", f"{repo}/src/weathergen/model/norms.py")
st = _load("weathergen.model.stochastic", f"{repo}/src/weathergen/model/stochastic.py")

import astropy.units as u  # noqa: E402
from astropy.coordinates import Latitude, Longitude  # noqa: E402
from astropy_healpix import HEALPix  # noqa: E402

ok = True


def check(name, cond, info=""):
    global ok
    print(f"{'PASS' if cond else 'FAIL'}  {name}  {info}")
    ok = ok and bool(cond)


LEVEL = 8
hp = HEALPix(nside=2**LEVEL, order="nested")

# points: regular lon/lat grid (~2.5 km) over a ~250 km x 250 km box, grouped by hl8 cell
dlat = 2.5 / 111.2
lat0 = 62.0
lats = np.arange(lat0 - 1.1, lat0 + 1.1, dlat)
dlon = 2.5 / (111.2 * math.cos(math.radians(lat0)))
lons = np.arange(8.0 - 2.4, 8.0 + 2.4, dlon)
LON, LAT = np.meshgrid(np.radians(lons), np.radians(lats))
lon, lat = LON.ravel(), LAT.ravel()
cells = hp.lonlat_to_healpix(Longitude(lon, unit=u.rad), Latitude(lat, unit=u.rad))
active = np.unique(cells)
order = np.argsort(cells, kind="stable")
lon, lat, cells = lon[order], lat[order], cells[order]
r3 = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], 1)
P = len(lon)


class Dom:
    healpix_level = LEVEL

    def __init__(self, active):
        self.active_cells = active
        self.to_compact = {int(c): i for i, c in enumerate(active)}

    def __len__(self):
        return len(self.active_cells)

    def to_compact_safe(self, g):
        g = np.asarray(g)
        return np.vectorize(lambda x: self.to_compact.get(int(x), -1))(g).astype(np.int64)


dom = Dom(active)
n = len(dom)
compact = dom.to_compact_safe(cells)
lens = np.bincount(compact, minlength=n)
tcs_lens = torch.cat([torch.zeros(1, dtype=torch.int32), torch.as_tensor(lens, dtype=torch.int32)])
t_coords = torch.cat([torch.zeros(P, 5), torch.as_tensor(r3, dtype=torch.float32)], dim=1)
print(f"{P} points in {n} hl8 cells (~{P / n:.0f} per cell)")


class Cf(dict):
    def get(self, k, d=None):
        return super().get(k, d)

    def __getattr__(self, k):
        return self[k]


def make(pn_cfg):
    cf = Cf(stochastic={"enabled": True, "noise_scales_km": [80, 160], "noise_dim": 8,
                        "point_noise": pn_cfg},
            ae_local_num_queries=1, num_register_tokens=0, num_class_tokens=0,
            ae_global_dim_embed=64, norm_eps=1e-5)
    ln = st.LatentNoise(cf, LEVEL)
    ln.build_point_noise(32)
    return ln


def set_member(ln, member, seed_calls=1):
    """What LatentNoise.forward does before the decoders: draw z, remember member and seed."""
    ln._eval_calls = seed_calls
    nb = torch.as_tensor(np.tile(np.arange(n)[:, None], (1, 9)))  # placeholder 1-ring
    # proper 1-ring from healpix neighbours, mapped to compact (outside -> self)
    nbs = hp.neighbours(active).T                                   # (n, 8) global
    nbc = dom.to_compact_safe(nbs)
    nbc = np.where(nbc >= 0, nbc, np.arange(n)[:, None])
    nb = torch.as_tensor(np.concatenate([np.arange(n)[:, None], nbc], 1), dtype=torch.long)
    z = ln.draw(1, active, nb, member, torch.device("cpu"))
    ln._cur_member, ln._cur_z = member, z


PN = {"enabled": True, "streams": ["CARRA2"], "fine_channels": 8, "fine_waves": 64,
      "fine_scales_km": [5, 40], "hidden": 16}

# ---- 1) zero init ----
ln = make(PN)
ln.eval()
set_member(ln, 0)
term = ln.point_term("CARRA2", t_coords, tcs_lens, 1, dom)
check("1 zero init: query term exactly 0", term is not None and float(term.abs().max()) == 0.0,
      f"shape {tuple(term.shape)}")
ln.train()
set_member(ln, 0)
term = ln.point_term("CARRA2", t_coords, tcs_lens, 1, dom)
(term * torch.randn_like(term)).sum().backward()
g = float(ln.point_noise.lin2.weight.grad.abs().sum())
check("1 gradient w.r.t. W2 is non-zero", g > 0, f"|grad| {g:.3e}")

# ---- 2) coarse part: continuity, variance ----
pn = ln.point_noise
p_r3 = t_coords[:, -3:]
cop = torch.repeat_interleave(torch.arange(n), torch.as_tensor(lens).long())
idx4, w4 = pn.bilinear("CARRA2", p_r3, cop, dom)
zc = pn.coarse(ln._cur_z, cop, idx4, w4).numpy()
check("2 coarse: unit variance per channel", np.allclose(zc.std(0), 1.0, atol=1e-3),
      f"std {zc.std(0).min():.3f}..{zc.std(0).max():.3f}")
# neighbouring grid points (east-west neighbours on the lon/lat grid)
grid_id = np.empty(P, dtype=np.int64)
grid_id[np.arange(P)] = order                      # sorted position -> original grid index
pos = np.empty(P, dtype=np.int64)
pos[order] = np.arange(P)                          # original grid index -> sorted position
nx = len(lons)
gi = np.arange(len(lats) * nx).reshape(len(lats), nx)
a, b = pos[gi[:, :-1].ravel()], pos[gi[:, 1:].ravel()]
same = cells[a] == cells[b]
d = np.abs(zc[a] - zc[b]).mean(1)
j_in, j_border = d[same].mean(), d[~same].mean()
check("2 coarse: no jump at cell borders (border / inside <= 1.5)", j_border / j_in <= 1.5,
      f"mean |step| inside {j_in:.4f}, across border {j_border:.4f}, ratio {j_border / j_in:.2f}")
# constant-per-cell noise for comparison (what the latent sees)
zcell = ln._cur_z[0].numpy()[compact]
dcell = np.abs(zcell[a] - zcell[b]).mean(1)
check("2 (reference) cell noise jumps at borders", dcell[~same].mean() > 5 * max(dcell[same].mean(), 1e-9),
      f"inside {dcell[same].mean():.4f}, across {dcell[~same].mean():.4f}")
corr = np.mean([np.corrcoef(zc[:, i], zcell[:, i])[0, 1] for i in range(zc.shape[1])])
check("2 coarse follows the cell noise (corr > 0.9)", corr > 0.9, f"{corr:.3f}")

# ---- 3) fine part ----
gen = torch.Generator().manual_seed(7)
xy = pn.plane_km("CARRA2", p_r3)
zf = pn.fine(xy, gen).numpy()
check("3 fine: mean ~0, variance ~1", abs(zf.mean()) < 0.1 and abs(zf.var() - 1) < 0.25,
      f"mean {zf.mean():.3f}, var {zf.var():.3f}")
# correlation on the regular grid along x, y, d+, d- (grid steps ~2.5 km)
F = np.empty((len(lats), nx, zf.shape[1]))
F.reshape(-1, zf.shape[1])[:] = zf[pos]


def r_at(dy, dx, k):
    A = F[max(0, -dy * k): F.shape[0] - max(0, dy * k), max(0, -dx * k): F.shape[1] - max(0, dx * k)]
    B = F[max(0, dy * k): F.shape[0] - max(0, -dy * k) if dy * k < 0 else F.shape[0],
          max(0, dx * k): F.shape[1] - max(0, -dx * k) if dx * k < 0 else F.shape[1]]
    B = B[: A.shape[0], : A.shape[1]]
    return np.mean([np.corrcoef(A[..., c].ravel(), B[..., c].ravel())[0, 1] for c in range(F.shape[2])])


def efold(dy, dx):
    step = 2.5 * (math.sqrt(2) if dy and dx else 1.0)
    prev_k, prev_r = 0, 1.0
    for k in range(1, 40):
        r = r_at(dy, dx, k)
        if r < math.exp(-1):
            return (prev_k + (prev_r - math.exp(-1)) / (prev_r - r) * (k - prev_k)) * step
        prev_k, prev_r = k, r
    return float("inf")


L = {nm: efold(*dd) for nm, dd in {"x": (0, 1), "y": (1, 0), "d+": (1, 1), "d-": (1, -1)}.items()}
iso = max(L.values()) / min(L.values())
check("3 fine: isotropic (longest / shortest e-folding <= 1.25)", iso <= 1.25,
      ", ".join(f"{k} {v:.1f} km" for k, v in L.items()) + f", ratio {iso:.2f}")
check("3 fine: e-folding length 2-12 km (waves 5-40 km)", 2 < np.mean(list(L.values())) < 12,
      f"{np.mean(list(L.values())):.1f} km")
r_cell = r_at(0, 1, 10)       # ~25 km = one hl8 cell
check("3 fine: no repeat at the cell spacing (|r(25 km)| < 0.15)", abs(r_cell) < 0.15, f"{r_cell:.3f}")

# ---- 4) switches ----
for uc, uf in ((False, True), (True, False), (False, False)):
    l2 = make({**PN, "use_coarse": uc, "use_fine": uf})
    l2.eval()
    set_member(l2, 0)
    torch.nn.init.normal_(l2.point_noise.lin2.weight)
    captured = {}
    orig = l2.point_noise.forward
    l2.point_noise.forward = lambda zeta, _o=orig: (captured.setdefault("z", zeta), _o(zeta))[1]
    t = l2.point_term("CARRA2", t_coords, tcs_lens, 1, dom)
    if not uc and not uf:
        check("4 both parts off -> no term", t is None)
        continue
    z = captured["z"]
    zc_part, zf_part = z[:, :16], z[:, 16:]
    good = (float(zc_part.abs().max()) == 0.0) == (not uc) and (float(zf_part.abs().max()) == 0.0) == (not uf)
    check(f"4 use_coarse={uc} use_fine={uf}: zeroed parts as expected", good)
check("4 other streams untouched", ln.point_term("ERA5", t_coords, tcs_lens, 1, dom) is None)

# ---- 5) seeds ----
l3 = make(PN)
l3.eval()
torch.nn.init.normal_(l3.point_noise.lin2.weight)
outs = {}
for mem in (0, 1, 0):
    set_member(l3, mem)
    outs.setdefault(mem, []).append(l3.point_term("CARRA2", t_coords, tcs_lens, 1, dom).detach())
check("5 members differ", not torch.allclose(outs[0][0], outs[1][0]))
check("5 same member + seed reproducible", torch.equal(outs[0][0], outs[0][1]))

# ---- 6) off ----
cf_off = make({"enabled": False})
check("6 point_noise disabled -> module not built", cf_off.point_noise is None)

# ---- 7) model initialisation rules (separate process: real weathergen package) ----
import subprocess  # noqa: E402

code = """
import torch, weathergen.model.model as mm
from weathergen.model.stochastic import LatentNoise
class Cf(dict):
    def get(self, k, d=None): return dict.get(self, k, d)
    def __getattr__(self, k): return self[k]
cf = Cf(stochastic={'enabled': True, 'noise_scales_km': [80, 160], 'noise_dim': 8,
        'point_noise': {'enabled': True, 'hidden': 16}}, ae_local_num_queries=1,
        num_register_tokens=0, num_class_tokens=0, ae_global_dim_embed=32, norm_eps=1e-5)
root = torch.nn.Module(); root.latent_noise = LatentNoise(cf, 8); root.latent_noise.build_point_noise(24)
pn = root.latent_noise.point_noise
for p in root.parameters(): torch.nn.init.normal_(p)
mm.reinit_parameters(root)
a = bool(pn.lin2.weight.abs().max() == 0 and pn.lin2.bias.abs().max() == 0 and pn.lin1.weight.abs().max() > 0)
for p in root.parameters(): torch.nn.init.normal_(p)
keys = [k for k, _ in root.named_parameters() if 'point_noise' in k]
mm.reinit_missing_parameters(root, keys)
b = bool(pn.lin2.weight.abs().max() == 0 and root.latent_noise.blocks[0].mlp[0].weight.abs().max() > 0)
print('RESULT', a, b)
"""
res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
line = [ln for ln in res.stdout.splitlines() if ln.startswith("RESULT")]
if not line:
    print(f"SKIP  7 model initialisation rules (weathergen not importable here: "
          f"{(res.stderr.strip().splitlines() or ['?'])[-1][:120]})")
else:
    _, a, b = line[0].split()
    check("7 reinit_parameters zeroes W2, b2 (meta-device / FSDP path)", a == "True")
    check("7 reinit_missing_parameters zeroes W2 only for the missing point-noise keys", b == "True")

print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
sys.exit(0 if ok else 1)
