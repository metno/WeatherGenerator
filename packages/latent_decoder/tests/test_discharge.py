import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import zarr
from weathergen.latent_decoder import geometry
from weathergen.latent_decoder.discharge import (
    CHANNEL,
    PHYSICAL,
    DischargeHead,
    DischargeStore,
    features,
    regional_cells,
    regional_tokens,
)
from weathergen.latent_decoder.latents import N_CELLS, STEP, open_latents
from weathergen.latent_decoder.train_discharge import (
    atomic_npz,
    evaluate,
    load_npz,
    model_inputs,
    predict,
    prepare,
    split_paths,
    train,
    training_stats,
)
from zarr.storage import ZipStore


@pytest.fixture
def obs_store(tmp_path):
    path = tmp_path / "obs.zarr"
    z = zarr.open_group(path, mode="w")
    z.attrs["basin_ids"] = ["unmapped-a", "unmapped-b"]
    start = np.datetime64("2016-09-01T00", "ns")
    times = start + np.repeat(np.arange(13), 2) * np.timedelta64(1, "h")
    catalogue = np.array(
        [[60, 10, 100, 500, 20, 2, 0], [62, 12, 200, 400, 10, 3, 1]], dtype=np.float32
    )
    values = np.column_stack([np.tile(catalogue, (13, 1)), np.arange(26)])
    data = z.create_array("data", data=values.astype(np.float32))
    data.attrs["colnames"] = ["lat", "lon", *PHYSICAL, CHANNEL]
    z.create_array("dates", data=times[:, None])
    z.create_array("idx_201609010000_1", data=np.minimum(np.arange(15) * 2, 26))
    return DischargeStore(path), catalogue, start


def test_observation_index_epoch_and_boundaries(obs_store):
    store, _, start = obs_store
    result = store.window(start, start + STEP)
    np.testing.assert_array_equal(
        result["times"], start + np.repeat(np.arange(6), 2) * np.timedelta64(1, "h")
    )
    assert len(store.window(start - STEP, start)["times"]) == 0
    assert len(store.window(start + STEP * 100, start + STEP * 101)["times"]) == 0
    assert len(store.window(start - STEP * 2, start - STEP)["times"]) == 0
    later = store.window(start + STEP, start + STEP * 2)
    assert later["times"].min() == start + STEP
    assert later["times"].max() < start + STEP * 2


def test_discharge_means_require_complete_hours(obs_store):
    store, catalogue, start = obs_store
    np.testing.assert_array_equal(store.catalogue(), catalogue)
    q, n = store.targets(start, start + STEP, catalogue)
    np.testing.assert_allclose(q, [5, 6])
    np.testing.assert_array_equal(n, [6, 6])
    z = zarr.open_group(store.path, mode="r+")
    z["data"][0, -1] = -1
    q, n = store.targets(start, start + STEP, catalogue)
    assert np.isnan(q[0]) and n[0] == 5
    assert q[1] == 6
    q, _ = store.targets(start, start + STEP, catalogue, min_hours=5)
    assert q[0] == 6


def test_uncatalogued_basin_is_an_error(obs_store):
    store, catalogue, start = obs_store
    with pytest.raises(ValueError, match="uncatalogued"):
        store.targets(start, start + STEP, catalogue[:1])


def test_original_regional_tokens_and_features(obs_store):
    _, catalogue, _ = obs_store
    cells, nbours = regional_cells(catalogue)
    expected_cells = geometry.neighbours()[geometry.cell_of(catalogue[:, 0], catalogue[:, 1])]
    np.testing.assert_array_equal(cells[nbours], expected_cells)
    original = np.arange(len(cells) * 2048, dtype=np.float32).reshape(len(cells), 2048) - 100

    class Latents:
        def read_tokens(self, base, k, cells):
            return original.copy(), (base + STEP * k, base + STEP * (k + 1))

    base = np.datetime64("2024-02-29", "s")
    tokens = np.stack([regional_tokens(Latents(), base, k, cells) for k in [1, 40]])
    assert tokens.shape == (2, len(cells), 2048)
    np.testing.assert_array_equal(tokens[0], original)
    x = features(base, [1, 40], catalogue)
    assert x.shape == (2, 2, 19) and np.isfinite(x).all()
    np.testing.assert_allclose(x[:, 0, -2], [1 / 40, 1])


def test_prepare_preserves_all_original_channels(tmp_path, obs_store, monkeypatch):
    obs, catalogue, start = obs_store
    cells, _ = regional_cells(catalogue)
    original = np.random.default_rng(42).standard_normal((len(cells), 2048)).astype(np.float32)

    class Latents:
        bases = np.array([start.astype("datetime64[s]")])

        def read_tokens(self, base, k, selected):
            np.testing.assert_array_equal(selected, cells)
            return original.copy(), (base + STEP * k, base + STEP * (k + 1))

    monkeypatch.setattr(
        "weathergen.latent_decoder.train_discharge.open_latents", lambda _: Latents()
    )
    monkeypatch.setattr("weathergen.latent_decoder.train_discharge.DischargeStore", lambda _: obs)
    cache = tmp_path / "original-cache"
    args = argparse.Namespace(
        cache=str(cache),
        obs=obs.path,
        latents=str(tmp_path / "latents"),
        first=str(start),
        last=str(start),
        max_inits=1,
        stride=4,
        steps=[1, 2],
        min_hours=6,
    )
    prepare(args)
    spec = load_npz(cache / "spec.npz")
    assert int(spec["version"]) == 2 and int(spec["dim_latent"]) == 2048
    assert "projection" not in spec
    path = cache / f"{start.astype('datetime64[s]').astype(np.int64)}.npz"
    data = load_npz(path)
    assert data["tokens"].shape == (2, len(cells), 2048)
    assert data["tokens"].dtype == np.float32
    for step in data["tokens"]:
        np.testing.assert_array_equal(step, original)
    prepare(args)
    np.testing.assert_array_equal(load_npz(path)["tokens"], data["tokens"])


def test_raw_regional_reader_and_duplicate_year_preference(tmp_path):
    base = "2024-01-01T00:00:00"
    for year in ["2023", "2024"]:
        run = tmp_path / year / "run"
        run.mkdir(parents=True)
        (run / "MANIFEST.json").write_text(json.dumps({"inits": {"rank.zip": [base]}}))
        with ZipStore(run / "rank.zip", mode="w") as store:
            z = zarr.open_group(store, mode="w")
            step = z.create_group("0/latent/1")
            data = np.arange(N_CELLS * 8, dtype=np.float32).reshape(N_CELLS, 8, 1)
            step.create_array("prediction/data", data=data)
            step.create_array("register_tokens", data=np.ones((2, 8), dtype=np.float32))
    lat = open_latents(tmp_path)
    assert lat._where[np.datetime64(base, "s")][0].parent.parent.name == "2024"
    cells = np.array([4, 7, 100])
    tokens, window = lat.read_tokens(base, 1, cells)
    full = lat.state(base, 1)
    np.testing.assert_array_equal(tokens, full.tokens[cells])
    assert window == full.window


def test_split_purges_full_trajectory(tmp_path):
    for base in ["2022-12-01", "2022-12-30", "2023-01-01", "2023-12-31", "2024-01-01"]:
        (tmp_path / f"{np.datetime64(base, 's').astype(np.int64)}.npz").touch()
    groups = split_paths(
        tmp_path, [("2016", "2023"), ("2023", "2024"), ("2024", "2025")], np.arange(1, 41)
    )
    assert [len(g) for g in groups] == [1, 1, 1]
    with pytest.raises(ValueError, match="overlap"):
        split_paths(tmp_path, [("2016", "2024"), ("2023", "2024"), ("2024", "2025")], [1])


def make_cache(tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    catalogue = np.array(
        [[60, 10, 100, 500, 20, 2, 0], [62, 12, 200, 400, 10, 3, 1]], dtype=np.float32
    )
    cells, nbours = regional_cells(catalogue)
    spec = {
        "version": np.array(2),
        "catalogue": catalogue,
        "steps": np.array([1, 40]),
        "cells": cells,
        "nbours": nbours,
        "dim_latent": np.array(8),
    }
    atomic_npz(cache / "spec.npz", **spec)
    paths = []
    rng = np.random.default_rng(42)
    for year in [2022, 2023, 2024]:
        path = cache / f"{np.datetime64(str(year), 's').astype(np.int64)}.npz"
        q = np.array([[1, 4], [3, 8]], dtype=np.float32) * (year - 2021)
        atomic_npz(
            path,
            base=np.array(np.datetime64(str(year), "s").astype(np.int64)),
            tokens=rng.standard_normal((2, len(cells), 8)).astype(np.float32),
            targets=q,
        )
        paths.append(path)
    return cache, spec, paths


def test_attention_batches_keep_states_separate(tmp_path):
    _, spec, paths = make_cache(tmp_path)
    data = load_npz(paths[0])
    tokens = data["tokens"]
    x = features(np.datetime64("2022-01-01", "s"), spec["steps"], spec["catalogue"])
    stats = {"xmean": np.zeros(19, np.float32), "xscale": np.ones(19, np.float32)}
    flat_tokens, nbours, xf = model_inputs(tokens, x, spec, stats, torch.device("cpu"))
    assert xf.shape == (4, 19)
    gathered = flat_tokens[nbours].reshape(2, 2, 9, 8).numpy()
    for state in range(2):
        np.testing.assert_array_equal(gathered[state], tokens[state][spec["nbours"]])
    head = DischargeHead(19, hidden=8, dim_latent=8)
    predictions = head(flat_tokens, nbours, xf)
    assert predictions.shape == (4,)
    predictions.square().mean().backward()
    assert head.latent_proj.weight.grad is not None
    assert head.latent_proj.weight.grad.abs().sum() > 0


def test_stats_use_only_training_targets(tmp_path):
    _, spec, paths = make_cache(tmp_path)
    stats = training_stats(paths[:1], spec)
    np.testing.assert_allclose(stats["ymean"], np.log1p([[1, 4], [3, 8]]).mean(axis=0))
    np.testing.assert_array_equal(stats["train_counts"], [2, 2])
    data = load_npz(paths[1])
    data["targets"][:] = 1e5
    atomic_npz(paths[1], **data)
    for key, value in stats.items():
        np.testing.assert_array_equal(training_stats(paths[:1], spec)[key], value)


def test_train_and_forecast_without_observations(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    cache, spec, paths = make_cache(tmp_path)
    out = tmp_path / "model"
    train(
        argparse.Namespace(
            device="cpu",
            cache=str(cache),
            out=str(out),
            train=["2016", "2023"],
            val=["2023", "2024"],
            test=["2024", "2025"],
            epochs=2,
            seed=0,
            hidden=8,
            lr=1e-3,
            batch_size=2,
            patience=2,
        )
    )
    ckpt = torch.load(out / "head.pt", weights_only=False)
    report = json.loads((out / "scores.json").read_text())
    assert set(report["splits"]["test"]["by_step"]) == {"1", "40"}
    assert report["splits"]["test"]["by_step"]["1"]["n"] == 2
    assert ckpt["best_epoch"] in [1, 2]
    head = DischargeHead(ckpt["n_features"], ckpt["hidden"], int(spec["dim_latent"]))
    head.load_state_dict(ckpt["head"])
    _, _, metrics = evaluate(head, paths[2:], spec, ckpt["stats"])
    assert metrics["count"].sum() == 4
    pred = load_npz(next((out / "test_predictions").glob("*.npz")))
    q = pred["observation"]
    expected_rmse = np.sqrt(((q[0] - pred["prediction"][0]) ** 2).mean())
    assert report["splits"]["test"]["by_step"]["1"]["rmse_m3s"] == pytest.approx(expected_rmse)

    class Latents:
        def read_tokens(self, base, k, cells):
            return np.ones((len(cells), 8), np.float32), (base + STEP * k, base + STEP * (k + 1))

    monkeypatch.setattr(
        "weathergen.latent_decoder.train_discharge.open_latents", lambda _: Latents()
    )
    forecast = tmp_path / "forecast.npz"
    predict(
        argparse.Namespace(
            checkpoint=str(out / "head.pt"), latents="unused", base="2025-01-01", out=str(forecast)
        )
    )
    result = load_npz(forecast)
    assert result["discharge_m3s"].shape == (2, 2)
    assert np.isfinite(result["discharge_m3s"]).all()
    assert (result["discharge_m3s"] >= 0).all()
    np.testing.assert_array_equal(result["valid_end"] - result["valid_start"], 21600)


@pytest.mark.parametrize("phase", ["prepare", "train", "predict"])
def test_slurm_dispatch_without_submission(tmp_path, phase):
    root = Path(__file__).resolve().parents[3]
    script = root / "submit_gpu_job.sh"
    if not script.exists():
        pytest.skip("repository batch wrapper not distributed with installed package")
    for name in ["srun", "nvidia-smi", "decoder-python"]:
        executable = tmp_path / name
        executable.write_text('#!/bin/bash\nset -eu\nprintf "%s\\n" "$0" "$@"\n')
        executable.chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{tmp_path}:{os.environ['PATH']}",
        "SLURM_SUBMIT_DIR": str(root),
        "SLURM_CPUS_PER_TASK": "8",
        "DECODER_PYTHON": str(tmp_path / "decoder-python"),
    }
    result = subprocess.run(
        ["bash", str(script), phase, "input with spaces", "output"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "\n--ntasks=1\n" in result.stdout
    assert "\n--threads\n8\n" in result.stdout
    assert f"\n{phase}\ninput with spaces\noutput\n" in result.stdout
    assert ("\n--device\ncuda\n" in result.stdout) == (phase == "train")
    invalid = subprocess.run(
        ["bash", str(script), "invalid"], env=env, capture_output=True, text=True, check=False
    )
    assert invalid.returncode == 2 and "Unknown phase" in invalid.stderr


def test_resume_matches_uninterrupted_training(tmp_path):
    torch.set_num_threads(1)
    cache, _, _ = make_cache(tmp_path)
    args = argparse.Namespace(
        device="cpu",
        cache=str(cache),
        out=str(tmp_path / "uninterrupted"),
        train=["2016", "2023"],
        val=["2023", "2024"],
        test=["2024", "2025"],
        epochs=3,
        seed=0,
        hidden=8,
        lr=1e-3,
        batch_size=2,
        patience=4,
        resume=None,
    )
    train(args)
    expected = torch.load(Path(args.out) / "latest.pt", weights_only=False)
    args.out, args.epochs = str(tmp_path / "interrupted"), 1
    train(args)
    args.resume = str(Path(args.out) / "latest.pt")
    args.out, args.epochs = str(tmp_path / "resumed"), 3
    train(args)
    actual = torch.load(Path(args.out) / "latest.pt", weights_only=False)
    assert actual["training"]["epoch"] == 3
    assert actual["training"]["history"] == expected["training"]["history"]
    assert actual["training"]["stale"] == expected["training"]["stale"]
    for key in expected["head"]:
        torch.testing.assert_close(actual["head"][key], expected["head"][key], rtol=0, atol=0)
    assert (Path(args.out) / "scores.json").exists()

    args.out = str(tmp_path / "incompatible")
    args.lr *= 2
    with pytest.raises(ValueError, match="resume setting differs: lr"):
        train(args)
    args.lr /= 2
    args.out = str(tmp_path / "changed-cache")
    extra = cache / f"{np.datetime64('2022-02-01', 's').astype(np.int64)}.npz"
    extra.touch()
    with pytest.raises(ValueError, match="initialization membership differs"):
        train(args)


@pytest.mark.parametrize("no_early_stopping", [False, True])
def test_resume_with_exhausted_patience(tmp_path, monkeypatch, no_early_stopping):
    torch.set_num_threads(1)
    cache, _, _ = make_cache(tmp_path)
    args = argparse.Namespace(
        device="cpu",
        cache=str(cache),
        out=str(tmp_path / "original"),
        train=["2016", "2023"],
        val=["2023", "2024"],
        test=["2024", "2025"],
        epochs=2,
        seed=0,
        hidden=8,
        lr=1e-3,
        batch_size=2,
        patience=1,
    )
    real_evaluate = evaluate

    def constant_validation(*positional, **kwargs):
        _, scores, basin_scores = real_evaluate(*positional, **kwargs)
        return 1.0, scores, basin_scores

    monkeypatch.setattr("weathergen.latent_decoder.train_discharge.evaluate", constant_validation)
    train(args)
    original = torch.load(Path(args.out) / "latest.pt", weights_only=False)
    assert original["training"]["epoch"] == 2
    assert original["training"]["stale"] == 1
    args.resume = str(Path(args.out) / "latest.pt")
    args.out, args.epochs = str(tmp_path / "continued"), 4
    args.no_early_stopping = no_early_stopping
    train(args)
    best = torch.load(Path(args.out) / "head.pt", weights_only=False)
    assert best["best_epoch"] == original["best_epoch"] == 1
    for key in original["training"]["best"]:
        torch.testing.assert_close(best["head"][key], original["training"]["best"][key])
    if no_early_stopping:
        latest = torch.load(Path(args.out) / "latest.pt", weights_only=False)
        assert latest["training"]["epoch"] == 4
        assert latest["training"]["stale"] == 3
        assert [row["epoch"] for row in latest["training"]["history"]] == [1, 2, 3, 4]
        assert latest["training"]["optimizer"]["state"][0]["step"].item() > (
            original["training"]["optimizer"]["state"][0]["step"].item()
        )
    else:
        assert not (Path(args.out) / "latest.pt").exists()
    assert (Path(args.out) / "scores.json").exists()


def test_legacy_resume_preserves_best_and_warns(tmp_path, caplog, monkeypatch):
    torch.set_num_threads(1)
    cache, _, _ = make_cache(tmp_path)
    args = argparse.Namespace(
        device="cpu",
        cache=str(cache),
        out=str(tmp_path / "original"),
        train=["2016", "2023"],
        val=["2023", "2024"],
        test=["2024", "2025"],
        epochs=1,
        seed=0,
        hidden=8,
        lr=1e-3,
        batch_size=2,
        patience=4,
    )
    train(args)
    original = torch.load(Path(args.out) / "head.pt", weights_only=False)
    args.resume = str(Path(args.out) / "head.pt")
    args.out, args.epochs = str(tmp_path / "continued"), 2
    real_evaluate = evaluate
    calls = []

    def worse_validation(*positional, **kwargs):
        loss, scores, basin_scores = real_evaluate(*positional, **kwargs)
        calls.append(loss)
        return (loss if len(calls) == 1 else loss + 100), scores, basin_scores

    monkeypatch.setattr("weathergen.latent_decoder.train_discharge.evaluate", worse_validation)
    train(args)
    assert "NEW optimizer" in caplog.text
    best = torch.load(Path(args.out) / "head.pt", weights_only=False)
    latest = torch.load(Path(args.out) / "latest.pt", weights_only=False)
    assert best["best_epoch"] == original["best_epoch"] == 1
    for key in original["head"]:
        torch.testing.assert_close(best["head"][key], original["head"][key], rtol=0, atol=0)
    assert latest["training"]["epoch"] == 2
    report = json.loads((Path(args.out) / "scores.json").read_text())
    assert [entry["epoch"] for entry in report["history"]] == [2]
    assert report["resumed_from"] == args.resume


@pytest.mark.parametrize(
    ("index", "first", "last"),
    [
        (0, "2016-09-01T00", "2016-09-30T18"),
        (3, "2016-12-01T00", "2016-12-31T18"),
        (88, "2024-01-01T00", "2024-01-31T18"),
        (99, "2024-12-01T00", "2024-12-31T18"),
    ],
)
def test_monthly_cache_batch_bounds(tmp_path, index, first, last):
    root = Path(__file__).resolve().parents[3]
    script = root / "submit_discharge_prepare.sh"
    if not script.exists():
        pytest.skip("repository batch wrapper not distributed with installed package")
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "spec.npz").touch()
    executable = tmp_path / "srun"
    executable.write_text('#!/bin/bash\nset -eu\nprintf "%s\\n" "$@"\n')
    executable.chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{tmp_path}:{os.environ['PATH']}",
        "SLURM_SUBMIT_DIR": str(root),
        "SLURM_ARRAY_TASK_ID": str(index),
        "SLURM_CPUS_PER_TASK": "2",
        "DECODER_PYTHON": sys.executable,
    }
    result = subprocess.run(
        ["bash", str(script), "latents", "obs", str(cache)],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert f"\n--first\n{first}\n--last\n{last}\n--stride\n4\n" in result.stdout
    env["SLURM_ARRAY_TASK_ID"] = "100"
    invalid = subprocess.run(
        ["bash", str(script), "latents", "obs", str(cache)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert invalid.returncode != 0 and "0..99" in invalid.stderr
