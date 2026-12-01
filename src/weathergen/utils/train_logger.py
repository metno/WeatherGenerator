# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import datetime
import json
import logging
import math
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import torch

import weathergen.common.config as config

# from weathergen.train.trainer import cfg_keys_to_filter
from weathergen.train.utils import Stage, flatten_dict
from weathergen.utils.distributed import ddp_average
from weathergen.utils.metrics import get_train_metrics_path, read_metrics_file

_weathergen_timestamp = "weathergen.timestamp"
_weathergen_reltime = "weathergen.reltime"
_weathergen_time = "weathergen.time"

_logger = logging.getLogger(__name__)

RunId = str


@dataclass
class Metrics:
    run_id: RunId
    stage: Stage
    train: pl.DataFrame
    val: pl.DataFrame
    system: pl.DataFrame

    def by_mode(self, s: str) -> pl.DataFrame:
        match s:
            case "train":
                return self.train
            case "val":
                return self.val
            case "system":
                return self.system
            case _:
                raise ValueError(f"Unknown mode {s}. Use 'train', 'val' or 'system'.")


class TrainLogger:
    #######################################
    def __init__(self, cf, path_run: Path) -> None:
        self.cf = cf
        self.path_run = path_run

    def log_metrics(self, stage: Stage, metrics: dict[str, float], step: int | None = None) -> None:
        """
        Log metrics to a file.
        For now, just scalar values are expected. There is no check.
        """
        ## Clean all the metrics to convert to float.
        #  Any other type (numpy etc.) will trigger a serialization error.
        clean_metrics = {
            _weathergen_timestamp: time.time_ns() // 1_000_000,
            _weathergen_time: int(datetime.datetime.now().strftime("%Y%m%d%H%M%S")),
            "stage": stage,
        }
        if step is not None:
            clean_metrics["weathergen.step"] = step
        for key, value in metrics.items():
            v = float(value)
            if math.isnan(v) or math.isinf(v):
                v = str(v)
            clean_metrics[key] = v

        # TODO: performance: we repeatedly open the file for each call. Better for multiprocessing
        # but we can probably do better and rely for example on the logging module.

        metrics_path = get_train_metrics_path(
            base_path=config.get_path_run(self.cf), run_id=self.cf.general.run_id
        )
        with open(metrics_path, "ab") as f:
            s = json.dumps(clean_metrics) + "\n"
            f.write(s.encode("utf-8"))

    #######################################
    def add_logs(
        self,
        stage: Stage,
        samples: int,
        losses_all: dict,
        stddev_all: dict,
        avg_loss: list[float] = None,
        lr: float = None,
        elapsed_training_time_seconds: float | None = None,
    ) -> None:
        """
        Log training or validation data.
        """
        metrics: dict[str, float] = dict(num_samples=samples)

        if stage == "train":
            val = np.nan if np.isnan(avg_loss).all() else np.nanmean(avg_loss)
            metrics["loss_avg_mean"] = val
            metrics["learning_rate"] = lr
            metrics["num_samples"] = int(samples)
            if elapsed_training_time_seconds is not None:
                metrics["elapsed_training_time_seconds"] = elapsed_training_time_seconds
                metrics["average_samples_per_second"] = (
                    samples / elapsed_training_time_seconds
                    if elapsed_training_time_seconds > 0
                    else 0
                )

        for key, value in losses_all.items():
            val = np.nan if np.isnan(value).all() else np.nanmean(value)
            metrics[key] = val

        for key, value in stddev_all.items():
            val = np.nan if np.isnan(value).all() else np.nanmean(value)
            metrics[key] = val

        self.log_metrics(stage, metrics)

    #######################################
    @staticmethod
    def read(
        run_id: str,
        model_path: str = None,
        mini_epoch: int | None = None,
        cols_patterns: list[str] | None = None,
    ) -> Metrics:
        """
        Read data for run_id
        """

        # Load config from given model_path if provided, otherwise use path from private config
        if model_path:
            cf = config.load_run_config(run_id=run_id, mini_epoch=mini_epoch, model_path=model_path)
        else:
            cf = config.load_merge_configs(
                private_home=None, from_run_id=run_id, mini_epoch=mini_epoch
            )
        run_id = cf.general.run_id

        result_dir_base = config.get_path_run(cf)

        # define cols for training
        cols1 = [_weathergen_timestamp, "num_samples", "loss_avg_mean", "learning_rate"]
        cols1_patterns = ["loss_avg"] + cols_patterns

        metrics_train = read_metrics(cf, run_id, "train", cols1, cols1_patterns, result_dir_base)

        # define cols for validation
        cols2 = [_weathergen_timestamp, "num_samples"]
        cols2_patterns = ["loss_avg"] + cols_patterns

        metrics_val = read_metrics(cf, run_id, "val", cols2, cols2_patterns, result_dir_base)

        return Metrics(run_id, "train", metrics_train, metrics_val, None)


def read_metrics(
    cf: config.Config,
    run_id: RunId | None,
    stage: Stage | None,
    cols: list[str] | None,
    cols_patterns: list[str] | None,
    results_path: Path,
) -> pl.DataFrame:
    """
    Read metrics for run_id

    stage: stage to load ("train", "val" or empty). If None, all stages are loaded.
    cols: list of columns to load. If None, all columns are loaded.
    run_id: run_id to load. If None, the run_id form the config is used.
    """

    assert cols is None or cols, "cols must be non empty or None"
    if run_id is None:
        run_id = cf.general.run_id
    assert run_id, "run_id must be provided"

    metrics_path = get_train_metrics_path(base_path=results_path, run_id=run_id)
    # TODO: this should be a config option
    df = read_metrics_file(metrics_path)

    if cols_patterns is not None:
        for col_pattern in cols_patterns:
            cols += [col for col in df.columns if col_pattern in col]

    if stage is not None:
        df = df.filter(pl.col("stage") == stage)
    df = df.drop("stage")
    df = clean_df(df, cols)
    return df


def clean_df(df, columns: list[str] | None):
    """
    Selects the required data from the dataframe, and ensures thath all columns are numeric.
    """
    # Convert all string columns to float. type == str they contained nan/inf values
    for k, v in df.schema.items():
        if v == pl.String:
            df = df.with_columns(df[k].cast(pl.Float64).alias(k))

    # Convert timestamp column to date
    df = df.with_columns(
        pl.from_epoch(df[_weathergen_timestamp], time_unit="ms").alias(_weathergen_timestamp)
    )
    df = df.with_columns(
        (df[_weathergen_timestamp] - df[_weathergen_timestamp].min()).alias(_weathergen_reltime)
    )

    if columns:
        columns = list(set(columns))  # remove duplicates
        # Backwards compatibility of "loss_avg_mean" (old) and "loss_avg_0_mean" (new) metric name
        if "loss_avg_mean" not in df.columns:
            idcs = [i for i in range(len(columns)) if columns[i] == "loss_avg_mean"]
            if len(idcs) > 0:
                columns[idcs[0]] = "loss_avg_0_mean"
        df = df.select(columns)
        # Remove all rows where all columns are null
        df = df.filter(~pl.all_horizontal(pl.col(c).is_null() for c in columns))

    return df


def clean_name(s: str) -> str:
    """
    Remove all characters from a string except letters, digits, and underscores.

    Args:
        s (str): The input string.

    Returns:
        str: A new string containing only alphanumeric characters and underscores,
             in the same order and capitalization as they appeared in the input.
    """
    return "".join(c for c in s if c.isalnum() or c == "-" or c == "_")


def _clean_stream_name(stream_name: str) -> str:
    return stream_name.replace(",", "").replace("/", "_").replace(" ", "_") + ", "


def _key_loss(st_name: str, lf_name: str) -> str:
    st_name = clean_name(st_name)
    return f"LossPhysical.{st_name}.{lf_name}.avg"


def _key_loss_chn(st_name: str, lf_name: str, ch_name: str) -> str:
    st_name = clean_name(st_name)
    return f"stream.{st_name}.loss_{lf_name}.loss_{ch_name}"


def _key_stddev(st_name: str) -> str:
    st_name = clean_name(st_name)
    return f"stream.{st_name}.stddev_avg"


def prepare_losses_for_logging(
    loss_hist: list,
    losses_unweighted_hist: list[dict],
    stddev_unweighted_hist: list[dict],
) -> tuple[list, dict, dict]:
    """
    Aggregates across ranks loss and standard deviation data for logging.

    Returns:
        real_loss (list): List of ddp-averaged scaler losses used for backpropagation.
        losses_all (dict): Dictionary mapping each stream name to its
            per-channel loss tensor.
        stddev_all (dict): Dictionary mapping each stream name to its
            per-channel standard deviation tensor.
    """

    real_loss = [ddp_average(loss).item() for loss in loss_hist]

    losses_all = defaultdict(list)
    stddev_all = defaultdict(list)

    # One all_reduce per key: every rank must reduce the SAME keys in the SAME order, or a
    # rank with fewer keys runs ahead into the next step and training deadlocks. The keys
    # are therefore agreed across ranks first; a key missing on a rank (or None) is reduced
    # as NaN there.
    flat_losses = sync_keys_across_ranks([flatten_dict(d) for d in losses_unweighted_hist])
    for flat in flat_losses:
        for key, value in flat.items():
            value = _as_tensor(value)
            losses_all[key].append(ddp_average(value).item())

    flat_stddev = sync_keys_across_ranks([flatten_dict(d) for d in stddev_unweighted_hist])
    for flat in flat_stddev:
        for key, value in flat.items():
            # every rank reduces every key (None -> NaN); as before, a spread that is
            # undefined (NaN after the reduction) is not logged
            reduced = ddp_average(_as_tensor(value)).item()
            if not math.isnan(reduced):
                stddev_all[key].append(reduced)

    return real_loss, losses_all, stddev_all


def _default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def _as_tensor(value) -> torch.Tensor:
    """Scalar (float, None or tensor) -> tensor on the reduction device (None -> NaN)."""
    if torch.is_tensor(value):
        return value
    if value is None:
        value = float("nan")
    return torch.tensor(float(value), device=_default_device())


def sync_keys_across_ranks(flat_hist: list[dict]) -> list[dict]:
    """
    Make the keys of every history entry identical on all ranks (same keys, same order).

    flat_hist: one flat dict (key -> scalar) per logged step on this rank.
    Returns the same entries with the union of the keys of all ranks, in an order that is
    identical on every rank; keys this rank lacks get the value None (reduced as NaN).
    Without torch.distributed (single process) the input is returned unchanged.
    """
    if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
        return flat_hist
    local_keys = [list(d.keys()) for d in flat_hist]
    gathered: list = [None] * torch.distributed.get_world_size()
    torch.distributed.all_gather_object(gathered, local_keys)
    n_hist = max(len(k) for k in gathered)
    out = []
    for i in range(n_hist):
        keys: list = []
        seen: set = set()
        for rank_keys in gathered:  # rank order: identical result on every rank
            for k in rank_keys[i] if i < len(rank_keys) else []:
                if k not in seen:
                    seen.add(k)
                    keys.append(k)
        local = flat_hist[i] if i < len(flat_hist) else {}
        out.append({k: local.get(k, None) for k in keys})
    return out
