"""Discharge workflow: cache original regional tokens, train, and forecast.

Run with --help, or with prepare/train/predict --help for individual commands.
"""

import argparse
import copy
import json
import logging
import os
from pathlib import Path

import numpy as np
import torch
from weathergen.latent_decoder.discharge import (
    DischargeHead,
    DischargeStore,
    features,
    regional_cells,
    regional_tokens,
)
from weathergen.latent_decoder.latents import STEP, open_latents

LOGGER = logging.getLogger(__name__)
VERSION = 2


def atomic_npz(path, **arrays):
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez(stream, **arrays)
    os.replace(temporary, path)


def load_npz(path, keys=None):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in (data.files if keys is None else keys)}


def atomic_checkpoint(path, checkpoint):
    temporary = path.with_suffix(".tmp")
    torch.save(checkpoint, temporary)
    os.replace(temporary, path)


def prepare(args):
    cache = Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)
    obs = DischargeStore(args.obs)
    lat = open_latents(args.latents)
    start = np.datetime64(args.first, "s")
    end = np.datetime64(args.last, "s")
    bases = lat.bases[(lat.bases >= start) & (lat.bases <= end)][:: args.stride]
    if args.max_inits is not None:
        bases = bases[: args.max_inits]
    if len(bases) == 0:
        raise ValueError("no latent initializations in the requested range")
    spec_path = cache / "spec.npz"
    settings = {
        "version": np.array(VERSION),
        "latents": np.array(str(Path(args.latents).resolve())),
        "obs": np.array(str(Path(args.obs).resolve())),
        "steps": np.array(args.steps),
        "min_hours": np.array(args.min_hours),
    }
    if spec_path.exists():
        spec = load_npz(spec_path)
        if any(k not in spec or not np.array_equal(spec[k], v) for k, v in settings.items()):
            raise ValueError("cache settings differ; use a different cache directory")
    else:
        catalogue = obs.catalogue()
        cells, nbours = regional_cells(catalogue)
        first_tokens = regional_tokens(lat, bases[0], args.steps[0], cells)
        spec = {
            **settings,
            "catalogue": catalogue,
            "cells": cells,
            "nbours": nbours,
            "dim_latent": np.array(first_tokens.shape[1]),
        }
        atomic_npz(spec_path, **spec)
    LOGGER.info(
        "%d inits, %d steps, %d basins; extraction is I/O-bound",
        len(bases),
        len(args.steps),
        len(spec["catalogue"]),
    )
    for i, base in enumerate(bases):
        path = cache / f"{base.astype(np.int64)}.npz"
        if path.exists():
            saved = load_npz(path)
            if (
                saved["tokens"].shape
                != (
                    len(args.steps),
                    len(spec["cells"]),
                    int(spec["dim_latent"]),
                )
                or saved["tokens"].dtype != np.float32
                or not np.array_equal(saved["base"], base.astype(np.int64))
            ):
                raise ValueError(f"invalid cached state: {path}")
            continue
        tokens, targets, counts = [], [], []
        for step in args.steps:
            tokens.append(regional_tokens(lat, base, step, spec["cells"]))
            q, n = obs.targets(
                base + STEP * step,
                base + STEP * (step + 1),
                spec["catalogue"],
                args.min_hours,
            )
            targets.append(q)
            counts.append(n)
        atomic_npz(
            path,
            base=np.array(base.astype(np.int64)),
            tokens=np.stack(tokens),
            targets=np.array(targets),
            counts=np.array(counts),
        )
        LOGGER.info(
            "cached %d/%d: %s (%d valid targets)",
            i + 1,
            len(bases),
            base,
            np.isfinite(targets).sum(),
        )


def split_paths(cache, ranges, steps):
    """Keep entire init trajectories inside disjoint half-open verification periods."""
    bounds = [(np.datetime64(a, "s"), np.datetime64(b, "s")) for a, b in ranges]
    if any(a >= b for a, b in bounds):
        raise ValueError("split start must precede its exclusive end")
    for i, (a, b) in enumerate(bounds):
        for c, d in bounds[i + 1 :]:
            if max(a, c) < min(b, d):
                raise ValueError("train/validation/test periods overlap")
    groups = [[] for _ in bounds]
    for path in sorted(cache.glob("*.npz")):
        if path.stem == "spec":
            continue
        base = np.datetime64(int(path.stem), "s")
        for group, (first, end) in zip(groups, bounds, strict=True):
            if first <= base and base + STEP * (max(steps) + 1) <= end:
                group.append(path)
    for name, group in zip(["train", "validation", "test"], groups, strict=True):
        if not group:
            raise ValueError(f"no cached initializations inside the {name} period")
    return groups


def arrays(path, spec):
    data = load_npz(path)
    x = features(
        np.datetime64(int(data["base"]), "s"),
        spec["steps"],
        spec["catalogue"],
    )
    return data["tokens"], x, data["targets"]


def training_stats(paths, spec):
    sx = sx2 = None
    nx = 0
    nb = len(spec["catalogue"])
    sy, sy2, nq = np.zeros(nb), np.zeros(nb), np.zeros(nb, dtype=np.int64)
    for path in paths:
        data = load_npz(path, ["base", "targets"])
        q = data["targets"]
        x = features(np.datetime64(int(data["base"]), "s"), spec["steps"], spec["catalogue"])
        valid = np.isfinite(q)
        selected = x[valid].astype(np.float64)
        if len(selected) == 0:
            continue
        if sx is None:
            sx, sx2 = np.zeros(x.shape[-1]), np.zeros(x.shape[-1])
        sx += selected.sum(axis=0)
        sx2 += (selected**2).sum(axis=0)
        nx += len(selected)
        y = np.log1p(np.where(valid, q, 0)).astype(np.float64)
        sy += y.sum(axis=0)
        sy2 += (y**2).sum(axis=0)
        nq += valid.sum(axis=0)
    if nx == 0:
        raise ValueError("no complete, finite discharge targets in the training split")
    mean = sx / nx
    scale = np.sqrt(np.maximum(sx2 / nx - mean**2, 1e-6))
    global_mean = sy.sum() / nq.sum()
    global_std = np.sqrt(max(sy2.sum() / nq.sum() - global_mean**2, 1e-4))
    ymean = np.divide(sy, nq, out=np.full(nb, global_mean), where=nq > 0)
    var = np.divide(sy2, nq, out=np.full(nb, global_std**2 + global_mean**2), where=nq > 0)
    yscale = np.sqrt(np.maximum(var - ymean**2, 1e-4))
    if (nq == 0).any():
        LOGGER.warning(
            "%d basins have no training targets; using global target scaling. "
            "Their predictions are spatial transfer, not calibrated basin forecasts.",
            (nq == 0).sum(),
        )
    return {
        "xmean": mean.astype(np.float32),
        "xscale": scale.astype(np.float32),
        "ymean": ymean.astype(np.float32),
        "yscale": yscale.astype(np.float32),
        "train_counts": nq,
    }


def normalized(x, stats):
    return torch.from_numpy(((x - stats["xmean"]) / stats["xscale"]).astype(np.float32))


def model_inputs(tokens, x, spec, stats, device):
    """Offset regional cell indices so each target sees tokens from its own state only."""
    offsets = np.arange(len(tokens))[:, None, None] * tokens.shape[1]
    nbours = (spec["nbours"][None] + offsets).reshape(-1, 9)
    return (
        torch.from_numpy(tokens.reshape(-1, tokens.shape[-1])).to(device),
        torch.from_numpy(nbours).to(device),
        normalized(x, stats).reshape(-1, x.shape[-1]).to(device),
    )


def physical_prediction(head, tokens, x, spec, stats):
    predictions = []
    with torch.no_grad():
        device = next(head.parameters()).device
        for first in range(0, len(tokens), 4):
            batch = model_inputs(
                tokens[first : first + 4], x[first : first + 4], spec, stats, device
            )
            predictions.append(head(*batch).cpu().numpy().reshape(-1, len(spec["catalogue"])))
    logq = np.concatenate(predictions) * stats["yscale"] + stats["ymean"]
    q = np.maximum(np.expm1(logq.astype(np.float64)), 0)
    if not np.isfinite(q).all() or (q > np.finfo(np.float32).max).any():
        raise ValueError("discharge prediction is non-finite or exceeds float32 range")
    return q


def evaluate(head, paths, spec, stats, output=None):
    """Streaming lead/basin scores, avoiding a multi-year predictions array in RAM."""
    shape = (len(spec["steps"]), len(spec["catalogue"]))
    count = np.zeros(shape, dtype=np.int64)
    sse, sae, sy, sy2, baseline_sse = [np.zeros(shape) for _ in range(5)]
    log_sse, log_count = 0.0, 0
    baseline = np.expm1(stats["ymean"])
    for path in paths:
        tokens, x, q = arrays(path, spec)
        q = q.astype(np.float64)
        pred = physical_prediction(head, tokens, x, spec, stats)
        valid = np.isfinite(q)
        error = np.where(valid, pred - q, 0)
        count += valid
        sse += error**2
        sae += np.abs(error)
        sy += np.where(valid, q, 0)
        sy2 += np.where(valid, q**2, 0)
        baseline_sse += np.where(valid, (q - baseline) ** 2, 0)
        errlog = (np.log1p(pred) - np.log1p(np.where(valid, q, 0))) / stats["yscale"]
        log_sse += (errlog[valid] ** 2).sum()
        log_count += valid.sum()
        if output is not None:
            atomic_npz(
                output / path.name,
                base=load_npz(path)["base"],
                steps=spec["steps"],
                prediction=pred.astype(np.float32),
                observation=q,
            )
    if log_count == 0:
        raise ValueError("evaluation split contains no complete discharge targets")
    scores = {}
    for j, k in enumerate(spec["steps"]):
        n = count[j].sum()
        total_variance = sy2[j] - np.divide(
            sy[j] ** 2, count[j], out=np.zeros(shape[1]), where=count[j] > 0
        )
        eligible = (count[j] >= 2) & (total_variance > 1e-10)
        nse = 1 - sse[j, eligible] / total_variance[eligible]
        scores[str(k)] = {
            "window_start_hours": int(k) * 6,
            "window_end_hours": (int(k) + 1) * 6,
            "n": int(n),
            "rmse_m3s": float(np.sqrt(sse[j].sum() / n)) if n else None,
            "mae_m3s": float(sae[j].sum() / n) if n else None,
            "training_logmean_rmse_m3s": (float(np.sqrt(baseline_sse[j].sum() / n)) if n else None),
            "median_basin_nse": float(np.median(nse)) if len(nse) else None,
            "nse_basins": int(eligible.sum()),
        }
    per_basin = {
        "count": count,
        "squared_error": sse,
        "absolute_error": sae,
        "observed_sum": sy,
        "observed_squared_sum": sy2,
        "baseline_squared_error": baseline_sse,
    }
    return float(log_sse / log_count), scores, per_basin


def train(args):
    cache, out = Path(args.cache), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "head.pt").exists() or (out / "latest.pt").exists():
        raise ValueError("output already contains a checkpoint; choose a fresh directory")
    spec = load_npz(cache / "spec.npz")
    if int(spec["version"]) != VERSION:
        raise ValueError("unsupported cache version")
    groups = split_paths(cache, [args.train, args.val, args.test], spec["steps"])
    LOGGER.info("train/validation/test inits: %s", [len(p) for p in groups])
    resume = getattr(args, "resume", None)
    checkpoint = None
    split_inits = [[p.name for p in group] for group in groups]
    if resume is not None:
        # As for prediction, only load trusted checkpoints containing numpy arrays.
        checkpoint = torch.load(resume, map_location="cpu", weights_only=False)
        if checkpoint["version"] != VERSION:
            raise ValueError("unsupported checkpoint version")
        saved_spec = checkpoint["spec"]
        if saved_spec.keys() != spec.keys() or any(
            not np.array_equal(spec[key], saved_spec[key]) for key in spec
        ):
            raise ValueError("resume checkpoint cache specification differs")
        for key in ["train", "val", "test", "hidden", "lr", "batch_size", "seed", "patience"]:
            if getattr(args, key) != checkpoint["args"][key]:
                raise ValueError(f"resume setting differs: {key}")
        if Path(checkpoint["args"]["cache"]).resolve() != cache.resolve():
            raise ValueError("resume cache path differs")
        state = checkpoint.get("training")
        if state is not None and state["split_inits"] != split_inits:
            raise ValueError("resume initialization membership differs")
    stats = checkpoint["stats"] if checkpoint is not None else training_stats(groups[0], spec)
    _, x0, _ = arrays(groups[0][0], spec)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable; use a CUDA-enabled PyTorch on a GPU node")
    head = DischargeHead(x0.shape[-1], args.hidden, int(spec["dim_latent"])).to(device)
    LOGGER.info(
        "%s head: %d trainable parameters", device, sum(p.numel() for p in head.parameters())
    )
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr)
    best_loss, best, stale = np.inf, None, 0
    history = []
    first_epoch = 0
    if checkpoint is not None:
        head.load_state_dict(checkpoint["head"])
        state = checkpoint.get("training")
        if state is None:
            first_epoch = checkpoint["best_epoch"]
            LOGGER.warning(
                "Legacy checkpoint: continuing from best epoch %d with a NEW optimizer "
                "and random sequence; later epochs and optimizer state were not saved.",
                first_epoch,
            )
            head.eval()
            best_loss, _, _ = evaluate(head, groups[1], spec, stats)
            best = copy.deepcopy(head.state_dict())
            best_epoch = first_epoch
        else:
            first_epoch = state["epoch"]
            opt.load_state_dict(state["optimizer"])
            rng.bit_generator.state = state["numpy_rng"]
            torch.set_rng_state(state["torch_rng"])
            if device.type == "cuda" and state["cuda_rng"] is not None:
                torch.cuda.set_rng_state_all(state["cuda_rng"])
            best_loss, best, stale = state["best_loss"], state["best"], state["stale"]
            best_epoch, history = checkpoint["best_epoch"], state["history"]
        if args.epochs < first_epoch:
            raise ValueError("--epochs is the total epoch limit; it precedes the saved epoch")
        LOGGER.info("continuing after epoch %d toward %d total epochs", first_epoch, args.epochs)
        atomic_checkpoint(
            out / "head.pt",
            {**checkpoint, "head": best, "best_epoch": best_epoch, "training": None},
        )
    no_early_stopping = getattr(args, "no_early_stopping", False)
    if no_early_stopping:
        LOGGER.info("early stopping disabled; training toward %d total epochs", args.epochs)
    for epoch in range(first_epoch, args.epochs):
        if not no_early_stopping and stale >= args.patience:
            LOGGER.info("early stopping patience already exhausted")
            break
        head.train()
        loss_sum, n = 0.0, 0
        for index in rng.permutation(len(groups[0])):
            tokens, x, q = arrays(groups[0][index], spec)
            valid = np.isfinite(q)
            y = (np.log1p(np.where(valid, q, 0)) - stats["ymean"]) / stats["yscale"]
            order = rng.permutation(len(tokens))
            states_per_batch = max(1, args.batch_size // len(spec["catalogue"]))
            for first in range(0, len(order), states_per_batch):
                pick = order[first : first + states_per_batch]
                mask = torch.from_numpy(valid[pick].reshape(-1)).to(device)
                n_valid = int(mask.sum())
                if n_valid == 0:
                    continue
                batch = model_inputs(tokens[pick], x[pick], spec, stats, device)
                yt = torch.from_numpy(y[pick].astype(np.float32).reshape(-1)).to(device)
                loss = ((head(*batch)[mask] - yt[mask]) ** 2).mean()
                if not torch.isfinite(loss):
                    raise ValueError("non-finite training loss")
                opt.zero_grad()
                loss.backward()
                opt.step()
                loss_sum += loss.item() * n_valid
                n += n_valid
        head.eval()
        val_loss, _, _ = evaluate(head, groups[1], spec, stats)
        history.append({"epoch": epoch + 1, "train_loss": loss_sum / n, "val_loss": val_loss})
        LOGGER.info("epoch %d train %.5f validation %.5f", epoch + 1, loss_sum / n, val_loss)
        if val_loss < best_loss:
            best_loss, best, stale = val_loss, copy.deepcopy(head.state_dict()), 0
            best_epoch = epoch + 1
            atomic_checkpoint(
                out / "head.pt",
                {
                    "version": VERSION,
                    "head": best,
                    "n_features": x0.shape[-1],
                    "hidden": args.hidden,
                    "spec": spec,
                    "stats": stats,
                    "args": vars(args),
                    "best_epoch": epoch + 1,
                },
            )
        else:
            stale += 1
        atomic_checkpoint(
            out / "latest.pt",
            {
                "version": VERSION,
                "head": head.state_dict(),
                "n_features": x0.shape[-1],
                "hidden": args.hidden,
                "spec": spec,
                "stats": stats,
                "args": vars(args),
                "best_epoch": best_epoch,
                "training": {
                    "epoch": epoch + 1,
                    "optimizer": opt.state_dict(),
                    "numpy_rng": rng.bit_generator.state,
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
                    "best_loss": best_loss,
                    "best": best,
                    "stale": stale,
                    "history": history,
                    "split_inits": split_inits,
                },
            },
        )
    head.load_state_dict(best)
    report = {"history": history, "resumed_from": resume, "splits": {}}
    for name, paths in zip(["validation", "test"], groups[1:], strict=True):
        prediction_dir = out / f"{name}_predictions"
        prediction_dir.mkdir(exist_ok=True)
        loss, scores, basin_scores = evaluate(head, paths, spec, stats, prediction_dir)
        report["splits"][name] = {"standardized_log_mse": loss, "by_step": scores}
        atomic_npz(
            out / f"{name}_basin_scores.npz",
            catalogue=spec["catalogue"],
            steps=spec["steps"],
            train_counts=stats["train_counts"],
            **basin_scores,
        )
    (out / "scores.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    (out / "split_inits.json").write_text(
        json.dumps(
            {
                name: [str(np.datetime64(int(p.stem), "s")) for p in group]
                for name, group in zip(["train", "validation", "test"], groups, strict=True)
            },
            indent=2,
        )
    )
    atomic_npz(out / "catalogue.npz", catalogue=spec["catalogue"])


def predict(args):
    # Only load checkpoints you trust; this file also contains numpy preprocessing arrays.
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if checkpoint["version"] != VERSION:
        raise ValueError("unsupported checkpoint version")
    spec, stats = checkpoint["spec"], checkpoint["stats"]
    head = DischargeHead(checkpoint["n_features"], checkpoint["hidden"], int(spec["dim_latent"]))
    head.load_state_dict(checkpoint["head"])
    head.eval()
    lat = open_latents(args.latents)
    base = np.datetime64(args.base, "s")
    tokens = np.stack([regional_tokens(lat, base, int(k), spec["cells"]) for k in spec["steps"]])
    x = features(base, spec["steps"], spec["catalogue"])
    pred = physical_prediction(head, tokens, x, spec, stats)
    path = Path(args.out)
    if path.exists():
        raise ValueError(f"prediction output already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_npz(
        path,
        base=np.array(base.astype(np.int64)),
        steps=spec["steps"],
        valid_start=(base + STEP * spec["steps"]).astype("datetime64[s]").astype(np.int64),
        valid_end=(base + STEP * (spec["steps"] + 1)).astype("datetime64[s]").astype(np.int64),
        lat=spec["catalogue"][:, 0],
        lon=spec["catalogue"][:, 1],
        train_counts=stats["train_counts"],
        discharge_m3s=pred.astype(np.float32),
    )


def positive_int(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=positive_int, default=4, help="CPU threads (default: 4)")
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare", help="cache original regional tokens and discharge targets")
    for name in ["latents", "obs", "cache"]:
        prep.add_argument(name)
    prep.add_argument("--first", default="2016-09-01T00")
    prep.add_argument("--last", default="2024-12-31T18")
    prep.add_argument("--steps", nargs="+", type=int, default=list(range(1, 41)))
    prep.add_argument("--stride", type=positive_int, default=4, help="every nth init; 4 is daily")
    prep.add_argument("--max-inits", type=positive_int, help="limit for extraction smoke tests")
    prep.add_argument("--min-hours", type=int, choices=range(1, 7), default=6)
    prep.set_defaults(run=prepare)
    fit = sub.add_parser("train", help="train compact head; select epoch using validation only")
    fit.add_argument("cache")
    fit.add_argument("out")
    fit.add_argument("--train", nargs=2, default=["2016-09-01", "2023-01-01"])
    fit.add_argument("--val", nargs=2, default=["2023-01-01", "2024-01-01"])
    fit.add_argument("--test", nargs=2, default=["2024-01-01", "2025-01-01"])
    fit.add_argument("--epochs", type=positive_int, default=20)
    fit.add_argument(
        "--resume",
        help="trusted latest.pt (full state) or legacy head.pt (weights only); use a fresh OUT",
    )
    fit.add_argument("--patience", type=positive_int, default=4)
    fit.add_argument(
        "--no-early-stopping",
        action="store_true",
        help="train to --epochs even without validation improvement; retain the best head.pt",
    )
    fit.add_argument(
        "--batch-size",
        type=positive_int,
        default=1024,
        help="target budget; batches contain whole forecast states",
    )
    fit.add_argument("--hidden", type=positive_int, default=64)
    fit.add_argument("--lr", type=float, default=1e-3)
    fit.add_argument("--seed", type=int, default=0)
    fit.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    fit.set_defaults(run=train)
    forecast = sub.add_parser("predict", help="forecast from stored latents without observations")
    for name in ["checkpoint", "latents", "base", "out"]:
        forecast.add_argument(name)
    forecast.set_defaults(run=predict)
    args = parser.parse_args()
    if args.command == "prepare":
        if sorted(set(args.steps)) != args.steps or min(args.steps) < 1 or max(args.steps) > 40:
            parser.error("--steps must be unique, increasing forecast steps in 1..40")
    if args.command == "train" and (not np.isfinite(args.lr) or args.lr <= 0):
        parser.error("--lr must be positive and finite")
    if args.command == "train" and args.hidden % 4:
        parser.error("--hidden must be divisible by 4 (attention heads)")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    torch.set_num_threads(args.threads)
    # Do not serialize argparse's bound dispatch function into the checkpoint.
    run = args.run
    del args.run
    run(args)


if __name__ == "__main__":
    main()
