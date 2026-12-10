# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""
Terminal (slurm log) monitoring of the probabilistic latent downscaler (Flow Matching on
latent residuals, model/latent_flow.py). Companion of train/jepa_monitor.py.

Every line starts with ``[FLOW-MON]`` (warnings: ``[FLOW-MON][WARN]``):

    grep FLOW-MON slurm-<jobid>.out             # everything
    grep 'FLOW-MON\\]\\[WARN' slurm-<jobid>.out  # only what needs a look

Output:

1. ``setup``  once: flow config (level, latent size D, width, blocks, prediction, time
   sampling, sampler, decoding), conditioning, the decoder that decodes the members,
   parameters of the flow (trainable / frozen) and of the rest of the model, residual
   statistics (file or to be estimated), consistency checks (JEPA distance / target_norm,
   width vs D, decoder fine-tuning settings).
2. ``stats``  once, after the residual statistics: mean |mu| / s (bias of Z_hat relative to
   its error), s range and channels at the floor, R^2 of the predictor per channel
   (median, channels with R^2 < 0: Z_hat worse than the channel mean), cells used.
3. ``batch0`` once, first training batch: shapes, valid-cell fraction, t range, finite
   checks of the regression pair.
4. ``step``   every ``every`` steps (training, accumulated over all steps since the last
   report, rank 0):
     - FM loss and its skill vs the untrained model (v = 0: loss = E|R - eps|^2 ~ 2);
       skill < 1 = the network learned something; per t-quarter (t ~ 0 noise end,
       t ~ 1 data end): where the flow learns;
     - cos(v_pred, v) and rms(v_pred) / rms(v) (scale of the predicted velocity);
     - training residual moments mean / std of R (validation statistics give 0 / 1):
       std < 1 = training residuals smaller than validation ones (predictor fits the
       training years better: the flow will be under-dispersive);
     - adaLN gate / output weight norms (zero-initialised: they must grow), grad norm
       per flow part;
     - decoder fine-tuning (no FM pair, decoded ensemble in training): member spread.
5. ``val``    at every validation: latent scores in residual units
       crps_flow vs crps_gauss_baseline (untrained model) vs mae_deterministic (Z_hat + mu),
       ensemble-mean RMSE, spread and the spread / skill ratio (1 = calibrated), the gains
       in %, the best validation so far; physical CRPS / ensemble-mean MSE per stream
       and channel; first validation batch: decoded ensemble shape, finite check, member
       spread per channel.

Config (optional), ``train_logging.flow_monitor``:

    flow_monitor:
      enabled: true
      every: 100        # steps between `step` reports (default: train_logging.terminal)

Active only if the model has a latent flow. Only rank 0 prints and nothing communicates
across ranks (FSDP: numbers of the rank-0 shard). A failure inside the monitor is reported
once and never stops training.
"""

from __future__ import annotations

import functools
import logging
import math

import numpy as np
import torch

from weathergen.utils.distributed import is_root

logger = logging.getLogger(__name__)

PREFIX = "[FLOW-MON]"
_failed: set[str] = set()
_FLOW_KEYS = (
    "FM",
    "FM_t_lo",
    "FM_t_hi",
    "crps_flow",
    "crps_gauss_baseline",
    "mae_deterministic",
    "rmse_ens_mean",
    "spread",
)


def _safe(fn):
    """Monitoring must never break training: log the first failure of each method."""

    @functools.wraps(fn)
    def wrapper(self, *args, **kwargs):
        if not self.enabled:
            return None
        try:
            return fn(self, *args, **kwargs)
        except Exception as e:  # noqa: BLE001
            if fn.__name__ not in _failed:
                _failed.add(fn.__name__)
                logger.warning(f"{PREFIX}[WARN] monitor {fn.__name__} failed ({e!r}); skipped")
            return None

    return wrapper


def _fmt(x) -> str:
    if x is None:
        return "-"
    if isinstance(x, float | np.floating):
        if not math.isfinite(x):
            return str(x)
        return f"{x:.3g}" if abs(x) >= 1e-3 or x == 0.0 else f"{x:.2e}"
    return str(x)


def _local(t: torch.Tensor) -> torch.Tensor:
    return t.to_local() if hasattr(t, "to_local") else t


def _flow_of(model):
    base = getattr(model, "module", model)
    return getattr(base, "latent_flow", None)


def _flow_part(name: str) -> str:
    """Part of a latent_flow parameter: blocks.<k>, in_state, in_pred, ..."""
    parts = name.removeprefix("module.").split(".")
    if len(parts) > 3 and parts[2] == "blocks":
        return f"blocks.{parts[3]}"
    return parts[2] if len(parts) > 2 else parts[-1]


class FlowMonitor:
    """See module docstring. One instance per trainer."""

    def __init__(self, cf):
        from weathergen.model.latent_flow import latent_flow_cfg

        mcfg = cf.train_logging.get("flow_monitor", None) or {}
        self.cf = cf
        self.flow_cfg = latent_flow_cfg(cf)
        self.enabled = bool(mcfg.get("enabled", True)) and self.flow_cfg is not None
        self.every = int(mcfg.get("every", cf.train_logging.get("terminal", 100)) or 100)
        self._batch0_done = False
        self._val_batch0_done = False
        self._buf: list[torch.Tensor] = []  # per sample: t, err, base, cos, rms_p, rms_t
        self._rmom: list[torch.Tensor] = []
        self._dec_spread: list[torch.Tensor] = []
        self._n_reports = 0
        self._val_hist: list[float] = []
        self._warned: set[str] = set()
        self._pending: list[str] = []

    # ------------------------------------------------------------------ output ----

    def _info(self, msg: str) -> None:
        """Print a report, then the warnings raised while building it (in that order)."""
        for line in msg.split("\n"):
            logger.info(f"{PREFIX} {line}")
        pending, self._pending = self._pending, []
        for w in pending:
            logger.warning(f"{PREFIX}[WARN] {w}")

    def _warn(self, msg: str, key: str | None = None) -> None:
        """Warn (once per key when a key is given); emitted after the current report."""
        if key is not None:
            if key in self._warned:
                return
            self._warned.add(key)
        self._pending.append(msg)

    def _flush(self) -> None:
        pending, self._pending = self._pending, []
        for w in pending:
            logger.warning(f"{PREFIX}[WARN] {w}")

    # ------------------------------------------------------------------ setup -----

    @_safe
    def log_setup(self, model, training_cfg) -> None:
        """Once, after model and optimizer exist (all ranks call it)."""
        if not is_root():
            return
        flow = _flow_of(model)
        if flow is None:
            self._warn("latent_flow configured but the model has no flow head")
            return
        c = flow.cfg
        net = c["net"]
        lines = ["----- setup (probabilistic latent downscaler) -----"]
        lines.append(
            f"level hl{flow.level}: cells N={flow.net.xyz.shape[0]}, latent size D="
            f"{flow.dim_latent}, conditioning Z_hat"
            + (f" + student tokens (size {flow.net.dim_student})" if flow.net.dim_student else "")
        )
        lines.append(
            f"net: width {net['dim']}, blocks {net['num_blocks']}, heads {net['num_heads']}, "
            f"mlp x{net['mlp_hidden_factor']}, spatial_adaln={net['spatial_adaln']}, "
            f"cross_attention={net['cross_attention']}, checkpoint={net['checkpoint']}"
        )
        ts = c["time_sampling"]
        lines.append(
            f"prediction={c['prediction']}, time sampling {ts['type']}"
            + (f"(mean {ts['mean']}, std {ts['std']})" if ts["type"] == "logit_normal" else "")
            + f", cond_noise_std={c['cond_noise_std']}"
        )
        sc, dc = c["sampler"], c["decode"]
        base = getattr(model, "module", model)
        decoder = (
            "frozen latent_decoder (other run)"
            if getattr(base, "latent_decoder", None) is not None
            else "the model's own decoders"
        )
        lines.append(
            f"sampler {sc['method']} {sc['num_steps']} steps ({_nfe(c)} evaluations / member), "
            f"{sc['num_members']} members (chunks of {sc['member_chunk']}); decode="
            f"{dc['enabled']} with {decoder}; in training: {dc['during_training']}"
            + (f" ({dc['num_members_train']} members)" if dc["during_training"] else "")
        )
        n_tr = sum(p.numel() for p in flow.parameters() if p.requires_grad)
        n_fr = sum(p.numel() for p in flow.parameters() if not p.requires_grad)
        rest_tr = sum(
            p.numel()
            for n, p in base.named_parameters()
            if p.requires_grad and not n.startswith("latent_flow.")
        )
        lines.append(
            f"parameters: flow trainable {n_tr:,} / frozen {n_fr:,}; rest of the model "
            f"trainable {rest_tr:,}"
        )
        lines += self._stats_setup_lines(flow)
        self._info("\n".join(lines))

        # consistency checks
        fm_training = any(
            v.get("type", None) == "LossLatentFlow" for v in training_cfg.losses.values()
        )
        if fm_training and n_tr == 0:
            self._warn("LossLatentFlow in training but the flow head is frozen", key="frozen")
        if fm_training and rest_tr > 0:
            self._warn(
                f"flow training with {rest_tr:,} trainable parameters outside latent_flow: "
                "Z_hat (the residual's reference) moves while the flow learns it",
                key="rest_trainable",
            )
        if c["prediction"] == "velocity" and int(net["dim"]) < flow.dim_latent:
            self._warn(
                f"width {net['dim']} < latent size {flow.dim_latent} with velocity prediction:"
                " the net must reproduce full-rank noise through a bottleneck; consider "
                "prediction: x",
                key="width",
            )
        for v in training_cfg.losses.values():
            jepa = (v.get("loss_fcts", None) or {}).get("JEPA", None)
            if v.get("type", None) == "LossLatentSSLStudentTeacher" and jepa is not None:
                if str(jepa.get("distance", "l1")).lower() != "mse":
                    self._warn(
                        "JEPA distance is not mse: Z_hat is a per-channel median, the residual "
                        "is not centred (mu absorbs the offset only on average)",
                        key="l1",
                    )
        if dc["during_training"] and int(dc["num_members_train"]) < 2:
            self._warn("decode.num_members_train < 2: kernel CRPS needs >= 2", key="m2")
        if not fm_training and not dc["during_training"]:
            self._warn(
                "neither LossLatentFlow nor decode.during_training: the flow is not used in "
                "training steps (evaluation-only run?)",
                key="unused",
            )
        self._flush()

    def _stats_setup_lines(self, flow) -> list[str]:
        if not flow.stats_ready:
            est = flow.cfg["stats"].get("estimate", True)
            return [
                "statistics: not loaded yet; looked up from the stats file / run directories, "
                + (f"else estimated on the {flow.cfg['stats']['dataset']} set" if est else "")
            ]
        return [f"statistics: from {flow.stats_info.get('source', '?')}"] + self._stats_lines(flow)

    def _stats_lines(self, flow) -> list[str]:
        mean, std = flow._stats_np
        info = flow.stats_info
        lines = []
        prov = ", ".join(
            f"{k}={info.get(k)}"
            for k in ("ae_run", "ae_ckpt", "jepa_run", "jepa_ckpt", "dataset", "lineage", "created")
            if info.get(k)
        )
        if prov:
            lines.append(f"  provenance: {prov}")
        floor = float(flow.cfg["stats"]["min_std"])
        n_floor = int((std <= floor * (1 + 1e-6)).sum())
        q = np.quantile(std, [0.0, 0.5, 1.0])
        bias = float(np.median(np.abs(mean) / np.maximum(std, 1e-12)))
        lines.append(
            f"  s (latent units): min {_fmt(q[0])}, median {_fmt(q[1])}, max {_fmt(q[2])}; "
            f"channels at the floor {n_floor}/{len(std)}; median |mu|/s {_fmt(bias)}"
        )
        if n_floor > 0:
            self._warn(
                f"{n_floor} latent channels have s at the floor (constant residual: dead "
                "channels of the autoencoder latent?)",
                key="floor",
            )
        if bias > 0.5:
            self._warn(
                f"median |mu|/s = {bias:.2f}: Z_hat is biased relative to its error (mu "
                "corrects it; check the JEPA run / the statistics period)",
                key="bias",
            )
        ev, r2 = info.get("explained_variance", None), info.get("r2", None)
        if ev is not None and r2 is not None:
            lines.append(
                f"  Z_hat per channel: explained variance median {_fmt(float(np.median(ev)))}, "
                f"R^2 (bias penalised) median {_fmt(float(np.median(r2)))}, 10% quantile "
                f"{_fmt(float(np.quantile(r2, 0.1)))}, channels with R^2 < 0 "
                f"{int((r2 < 0).sum())}/{len(r2)}"
            )
            if int((r2 < 0).sum()) > 0.1 * len(r2):
                self._warn(
                    f"{int((r2 < 0).sum())} channels with R^2 < 0: Z_hat is worse than the "
                    "channel mean there",
                    key="r2neg",
                )
        cm = flow._cell_mask_np
        if cm is not None:
            frac = info.get("cell_valid_frac", None)
            lines.append(
                f"  cell mask: {int(cm.sum())}/{len(cm)} cells used, {int((~cm).sum())} "
                f"masked (CARRA2 data in < {flow.cfg['stats']['cell_mask_threshold']} of "
                "the samples)"
                + (f"; mean data fraction {_fmt(float(np.mean(frac)))}" if frac is not None else "")
            )
            if (~cm).sum() > 0.2 * len(cm):
                self._warn(
                    f"{int((~cm).sum())} of {len(cm)} cells masked: domain / data mismatch?",
                    key="mask",
                )
        net = flow.net
        if flow.cfg["cond_norm"] == "standardize":
            if net.cond_stats_ready and net._cond_np is not None:
                ps = net._cond_np["pred"][1]
                lines.append(
                    f"  conditioning standardised per channel (fixed stats): std of Z_hat "
                    f"min {_fmt(float(ps.min()))}, median {_fmt(float(np.median(ps)))}, max "
                    f"{_fmt(float(ps.max()))}; ratio s / std(Z_hat) median "
                    f"{_fmt(float(np.median(std / ps)))}"
                )
            else:
                self._warn(
                    "cond_norm standardize without conditioning statistics: LayerNorm fallback "
                    "(re-estimate the statistics)",
                    key="condnorm",
                )
        else:
            lines.append("  conditioning: per-token LayerNorm (cond_norm: layernorm)")
        n_samples = info.get("num_samples", None)
        if n_samples:
            lines.append(f"  estimated from {n_samples:,.0f} samples")
        return lines

    @_safe
    def log_stats(self, flow, num_samples: int | None) -> None:
        """After the statistics were loaded or estimated (all ranks call it)."""
        if not is_root():
            return
        head = (
            f"----- statistics estimated: {num_samples} samples -----"
            if num_samples is not None
            else f"----- statistics loaded: {flow.stats_info.get('source', '?')} -----"
        )
        self._info("\n".join([head, *self._stats_lines(flow)]))
        if num_samples is not None and num_samples < 200:
            self._warn(
                f"statistics from {num_samples} samples only: raise samples_per_mini_epoch "
                "of the statistics dataset for the flow run",
                key="few",
            )
        self._flush()

    # ------------------------------------------------------------------ training --

    @_safe
    def on_train_step(self, istep: int, preds, model, loss) -> None:
        """After backward / clipping, before the optimizer step (all ranks call it)."""
        if not is_root():
            return
        lat = preds.latent[0] if preds.latent else {}
        terms = lat.get("latent_flow", None) or {}
        if "v_pred" in terms:
            self._accumulate(terms)
            if not self._batch0_done:
                self._batch0_done = True
                self._log_batch0(terms)
        else:
            self._accumulate_decoded(preds)
        if istep % self.every != 0:
            return
        self._report(istep, model, loss)

    def _accumulate(self, terms) -> None:
        with torch.no_grad():
            vp, vt = terms["v_pred"].detach().float(), terms["v_target"].detach().float()
            m = terms["mask"].to(vp.device)
            mf = m.to(vp.dtype)
            cnt = mf.sum(-1).clamp(min=1.0)
            err = (((vp - vt) ** 2).mean(-1) * mf).sum(-1) / cnt
            base = ((vt**2).mean(-1) * mf).sum(-1) / cnt
            dot = ((vp * vt).sum(-1) * mf).sum(-1)
            pp = ((vp * vp).sum(-1) * mf).sum(-1)
            tt = ((vt * vt).sum(-1) * mf).sum(-1)
            cos = dot / (pp.sqrt() * tt.sqrt()).clamp(min=1e-12)
            ok = (m.sum(-1) > 0).to(vp.dtype)
            self._buf.append(
                torch.stack(
                    [terms["t"].float().to(vp.device), err, base, cos, pp.sqrt(), tt.sqrt(), ok],
                    dim=-1,
                )
            )
            if terms.get("r_moments", None) is not None:
                self._rmom.append(terms["r_moments"].detach().float())

    def _accumulate_decoded(self, preds) -> None:
        """Decoder fine-tuning: spread of the decoded training ensemble."""
        phys = preds.physical[0] if preds.physical else {}
        for per_sample in phys.values():
            for x in per_sample or []:
                if x is not None and x.dim() == 3 and x.shape[0] > 1 and x.shape[1] > 0:
                    with torch.no_grad():
                        self._dec_spread.append(x.detach().float().std(0).mean().reshape(1))
                    return

    def _log_batch0(self, terms) -> None:
        vp, vt, m, t = terms["v_pred"], terms["v_target"], terms["mask"], terms["t"]
        lines = ["----- first training batch -----"]
        lines.append(
            f"v_pred {tuple(vp.shape)} {vp.dtype}, v_target {tuple(vt.shape)}, valid cells "
            f"{_fmt(float(m.float().mean()))}, t in [{_fmt(float(t.min()))}, "
            f"{_fmt(float(t.max()))}]"
        )
        rm = terms.get("r_moments", None)
        if rm is not None:
            lines.append(
                f"normalised residual R of this batch: mean {_fmt(float(rm[0]))}, std "
                f"{_fmt(float(rm[1]))} (validation statistics: 0 / 1)"
            )
        for name, x in (("v_pred", vp), ("v_target", vt)):
            if not torch.isfinite(x[m]).all():
                self._warn(f"first batch: non-finite values in {name} at valid cells")
        if float(m.float().mean()) < 0.5:
            self._warn(f"first batch: only {float(m.float().mean()):.2f} of the cells valid")
        self._info("\n".join(lines))

    def _report(self, istep, model, loss) -> None:
        self._n_reports += 1
        self._flush()  # warnings of earlier steps (e.g. first batch) are not held back
        lines = [f"----- step {istep} -----"]
        if not torch.isfinite(loss.detach()).all():
            self._warn(f"istep={istep}: loss is {loss.item()} (NaN/Inf)")
        if self._buf:
            a = torch.cat(self._buf).cpu().numpy()
            self._buf = []
            a = a[a[:, 6] > 0]
            lines += self._fm_lines(a, istep)
        if self._rmom:
            rm = torch.stack(self._rmom).cpu().numpy()
            self._rmom = []
            mu, sd = float(rm[:, 0].mean()), float(rm[:, 1].mean())
            lines.append(
                f"training residual R: mean {_fmt(mu)}, std {_fmt(sd)} over {len(rm)} batches "
                "(validation statistics: 0 / 1)"
            )
            if sd < 0.8:
                self._warn(
                    f"training residual std {sd:.2f} < 1: Z_hat fits the training years better "
                    "than the validation years; the flow learns a too narrow spread (try "
                    "cond_noise_std > 0, or a less overfitted JEPA checkpoint)",
                    key="rstd_lo",
                )
            elif sd > 1.25:
                self._warn(
                    f"training residual std {sd:.2f} > 1: training residuals larger than the "
                    "validation residuals (stats from another period / run?)",
                    key="rstd_hi",
                )
            if abs(mu) > 0.25:
                self._warn(
                    f"training residual mean {mu:.2f}: offset between training and validation "
                    "residuals",
                    key="rmean",
                )
        if self._dec_spread:
            sp = float(torch.cat(self._dec_spread).mean())
            self._dec_spread = []
            lines.append(f"decoded training ensemble: mean member spread {_fmt(sp)}")
            if sp == 0.0:
                self._warn("decoded training members are identical (no spread)", key="nospread")
        lines += self._weight_lines(model)
        self._info("\n".join(lines))

    def _fm_lines(self, a, istep) -> list[str]:
        if len(a) == 0:
            return ["FM: no samples with valid cells since the last report"]
        t, err, base, cos, rp, rt = (a[:, i] for i in range(6))
        fm, b = float(err.mean()), float(base.mean())
        skill = fm / b if b > 0 else math.nan
        lines = [
            f"FM loss {_fmt(fm)} | untrained model (v=0) {_fmt(b)} | skill {_fmt(skill)} "
            f"(< 1: learned) | {len(a)} samples"
        ]
        bins = []
        for lo, hi in ((0.0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.01)):
            sel = (t >= lo) & (t < hi)
            if sel.any():
                bins.append(
                    f"[{lo:.2f},{min(hi, 1.0):.2f}) {_fmt(float(err[sel].mean()))}/"
                    f"{_fmt(float(base[sel].mean()))} n={int(sel.sum())}"
                )
        lines.append("FM / v=0 per t quarter (t~0 noise end, t~1 data end): " + "  ".join(bins))
        ratio = float(rp.mean() / max(rt.mean(), 1e-12))
        lines.append(f"cos(v_pred, v) {_fmt(float(cos.mean()))}, rms(v_pred)/rms(v) {_fmt(ratio)}")
        if not math.isfinite(fm):
            self._warn(f"istep={istep}: FM loss is {fm}")
        if self._n_reports >= 5 and skill > 0.98:
            self._warn(
                f"istep={istep}: FM skill {skill:.3f} ~ 1 after {self._n_reports} reports: the "
                "flow has learned (almost) nothing beyond v=0 (lr? frozen? conditioning?)",
                key="noskill",
            )
        if ratio > 3.0:
            self._warn(f"istep={istep}: rms(v_pred)/rms(v) = {ratio:.2f} (exploding velocity)")
        return lines

    def _weight_lines(self, model) -> list[str]:
        base = getattr(model, "module", model)
        flow = _flow_of(model)
        if flow is None:
            return []
        gates = []
        for i, blk in enumerate(flow.net.blocks):
            gates.append(f"{i}:{_fmt(float(_local(blk.ada[1].weight.detach()).float().norm()))}")
        out_norm = float(_local(flow.net.proj_out.weight.detach()).float().norm())
        lines = [
            f"adaLN-Zero modulation |W| per block {' '.join(gates)}; output |W| {_fmt(out_norm)}"
        ]
        if (
            self._n_reports >= 2
            and out_norm == 0.0
            and any(p.requires_grad for p in flow.parameters())
        ):
            self._warn("flow output layer still zero: no update reached it", key="out0")
        sq: dict[str, float] = {}
        for n, p in base.named_parameters():
            if not n.startswith("latent_flow.") or p.grad is None:
                continue
            part = _flow_part(n)
            sq[part] = sq.get(part, 0.0) + float(_local(p.grad.detach()).float().pow(2).sum())
        if sq:
            items = [f"{k}={_fmt(math.sqrt(v))}" for k, v in sorted(sq.items())]
            lines.append("flow grad norm per part:")
            for i in range(0, len(items), 5):
                lines.append("  " + "  ".join(items[i : i + 5]))
            bad = [k for k, v in sq.items() if not math.isfinite(v)]
            if bad:
                self._warn(f"non-finite flow gradients in {bad}")
        return lines

    # ------------------------------------------------------------------ validation --

    @_safe
    def on_val_batch(self, bidx: int, preds) -> None:
        """First batch of every validation: the decoded ensemble (all ranks call it)."""
        if not is_root() or bidx != 0:
            return
        phys = preds.physical[0] if preds.physical else {}
        lines = []
        for stream, per_sample in phys.items():
            xs = [x for x in (per_sample or []) if x is not None and x.dim() == 3]
            if not xs or xs[0].shape[1] == 0:
                continue
            x = xs[0].detach().float()
            finite = bool(torch.isfinite(x).all())
            spread = x.std(0).mean(0) if x.shape[0] > 1 else torch.zeros(x.shape[-1])
            desc = " ".join(_fmt(float(v)) for v in spread[:12].cpu())
            lines.append(
                f"{stream}: ensemble {tuple(x.shape)} (members, points, channels), finite="
                f"{finite}, member spread per channel (normalised units) {desc}"
            )
            if not finite:
                self._warn(f"validation: non-finite values in the decoded {stream} ensemble")
            if x.shape[0] > 1 and float(spread.max()) == 0.0:
                self._warn(f"validation: decoded {stream} members are identical")
        if lines:
            self._info("\n".join(["----- validation, first batch -----", *lines]))
        self._flush()

    @_safe
    def log_losses(self, stage: str, istep: int, losses_all: dict) -> None:
        """At every terminal log (train) and validation, DDP-averaged (root only)."""
        if not is_root():
            return
        flow_vals: dict[str, float] = {}
        phys: dict[str, dict[str, list[str]]] = {}
        for key, vals in losses_all.items():
            parts = key.split(".")
            arr = np.asarray(vals, dtype=np.float64)
            val = float(np.nanmean(arr)) if arr.size and not np.isnan(arr).all() else math.nan
            if parts[0] == "LossLatentFlow" and parts[-1] in _FLOW_KEYS:
                flow_vals[parts[-1]] = val
            elif (
                stage == "val"
                and parts[0] == "LossPhysical"
                and len(parts) >= 5
                and parts[3] in ("kernel_crps", "mse")
            ):
                phys.setdefault(f"{parts[1]} {parts[3]}", {}).setdefault("ch", []).append(
                    f"{parts[4]}={_fmt(val)}"
                )
        lines = []
        if flow_vals:
            lines.append(
                f"{stage} istep={istep} FM={_fmt(flow_vals.get('FM'))} "
                f"(t<0.5 {_fmt(flow_vals.get('FM_t_lo'))}, t>=0.5 "
                f"{_fmt(flow_vals.get('FM_t_hi'))})"
            )
        if stage == "val" and "crps_flow" in flow_vals:
            lines += self._val_score_lines(istep, flow_vals)
        for name, d in phys.items():
            lines.append(f"{stage} {name}: " + " ".join(d["ch"]))
        if lines:
            self._info("\n".join(lines))
        self._flush()

    def _val_score_lines(self, istep, v) -> list[str]:
        crps, base, det = v["crps_flow"], v.get("crps_gauss_baseline"), v.get("mae_deterministic")
        rmse, spread = v.get("rmse_ens_mean"), v.get("spread")
        m = int(self.flow_cfg["sampler"]["num_members"])
        lines = [
            f"latent CRPS (residual units): flow {_fmt(crps)} | gaussian baseline "
            f"{_fmt(base)} | deterministic Z_hat+mu {_fmt(det)}"
        ]
        gains = []
        if base:
            gains.append(f"vs baseline {100 * (1 - crps / base):+.1f}%")
        if det:
            gains.append(f"vs deterministic {100 * (1 - crps / det):+.1f}%")
        if gains:
            lines.append("CRPS gain " + ", ".join(gains))
        if rmse and spread is not None and m > 1:
            ratio = spread / rmse * math.sqrt((m + 1) / m)
            lines.append(
                f"ensemble-mean RMSE {_fmt(rmse)}, spread {_fmt(spread)}, spread/skill "
                f"{_fmt(ratio)} (1 = calibrated, < 1 under-, > 1 over-dispersive)"
            )
            if ratio < 0.7:
                self._warn(
                    f"val istep={istep}: under-dispersive ensemble (spread/skill {ratio:.2f})"
                )
            elif ratio > 1.3:
                self._warn(
                    f"val istep={istep}: over-dispersive ensemble (spread/skill {ratio:.2f})"
                )
        if base and crps >= base:
            self._warn(
                f"val istep={istep}: flow CRPS {crps:.4g} >= gaussian baseline {base:.4g} "
                "(the flow is not better than its untrained initialisation)"
            )
        prev_best = min(self._val_hist) if self._val_hist else None
        self._val_hist.append(crps)
        lines.append(
            f"validations {len(self._val_hist)}, best flow CRPS {_fmt(min(self._val_hist))}"
            + (f", change vs previous {_fmt(crps - self._val_hist[-2])}" if prev_best else "")
        )
        return lines


def _nfe(cfg) -> int:
    """Network evaluations per member (Heun: 2 per step, last step Euler for x-prediction)."""
    k = int(cfg["sampler"]["num_steps"])
    if cfg["sampler"]["method"] == "euler":
        return k
    return 2 * k - (1 if cfg["prediction"] == "x" else 0)
