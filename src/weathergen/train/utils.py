# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import copy
import json
from typing import Literal

import numpy as np
import torch
from omegaconf import OmegaConf

from weathergen.common import config
from weathergen.common.config import Config, merge_configs

# Run stages
Stage = Literal["train", "val", "test"]
TRAIN: Stage = "train"
VAL: Stage = "val"
TEST: Stage = "test"

# keys to filter using enabled: True/False
cfg_keys_to_filter = ["losses", "model_input", "target_input"]


# TODO: remove this definition, it should directly using common.
get_run_id = config.get_run_id


def str_to_tensor(modelid):
    return torch.tensor([ord(c) for c in modelid], dtype=torch.int32)


def tensor_to_str(tensor):
    return "".join([chr(x) for x in tensor])


def json_to_dict(fname):
    with open(fname) as f:
        json_str = f.readlines()
    return json.loads("".join([s.replace("\n", "") for s in json_str]))


def flatten_dict(d, parent_key="", sep="."):
    """
    Flattens a nested dictionary, keeping lists of scalar values intact.

    :param d: The dictionary to flatten.
    :param parent_key: The base key for recursion (used internally).
    :param sep: The separator to join keys.
    :return: The flattened dictionary.
    """
    items = []
    for k, v in d.items():
        # Construct the new key
        new_key = parent_key + sep + k if parent_key else k

        # 1. Handle Dictionaries (Recursion)
        if isinstance(v, dict):
            # Recursively flatten nested dictionaries
            items.extend(flatten_dict(v, new_key, sep=sep).items())

        # 2. Handle Lists
        elif isinstance(v, list):
            # Check if the list contains non-scalar/non-empty values (i.e., nested dicts/lists)
            # A value is considered a scalar if it's NOT a dict or a list.
            is_scalar_list = all(not isinstance(item, (dict | list)) for item in v)

            if is_scalar_list:
                # Requirement: Keep lists of scalar values as is
                items.append((new_key, v))
            else:
                # If the list contains nested dicts/lists, we must iterate and flatten them
                for i, item in enumerate(v):
                    index_key = new_key + sep + str(i)
                    if isinstance(item, dict):
                        # Recursively flatten the dictionary inside the list
                        items.extend(flatten_dict(item, index_key, sep=sep).items())
                    elif isinstance(item, list):
                        # Treat list within a list as a scalar list *at that level*
                        # and append it (to avoid overly complex list indexing)
                        items.append((index_key, item))
                    else:
                        # Append the scalar item
                        items.append((index_key, item))

        # 3. Handle Scalar Values
        else:
            # Append all other scalar values (str, int, float, bool, None, etc.)
            items.append((new_key, v))

    return dict(items)


def unflatten_dict(d, separator="."):
    """
    Unflattens a dictionary where nested keys were joined by a separator.

    :param d: The flattened dictionary.
    :param separator: The delimiter used to join nested keys.
    :return: The unflattened dictionary.
    """
    unflattened = {}
    for key, value in d.items():
        # Split the key into its components
        parts = key.split(separator)

        # Start at the root of the unflattened dictionary
        current_level = unflattened

        # Iterate over all parts of the key except the last one
        for part in parts[:-1]:
            # If the part is not a key in the current level, create a new dictionary
            if part not in current_level:
                current_level[part] = {}

            # Move down to the next level
            current_level = current_level[part]

        # Set the value for the final, innermost key
        current_level[parts[-1]] = value

    return unflattened


def select_sample_metadata(sample):
    """
    Metadata of one sample used by the latent (SSL) losses.

    Every stream has its own SampleMetaData. With a multi-resolution latent the masks of the
    streams have the cell count of the stream's latent level, so the metadata of a stream at
    the finest level (longest mask) is taken: the single-level SSL heads act on the finest
    level. With a mask plan, every stream carries the same plan (masks of all levels).
    """
    metas = list(sample.meta_info.values())
    with_mask = [m for m in metas if getattr(m, "mask", None) is not None]
    if len(with_mask) == 0:
        return metas[0]
    return max(with_mask, key=lambda m: m.mask.shape[0])


def student_teacher_indices(source2target, sidx, num_teacher: int, target2source=None):
    """
    Teacher sample index of every student sample in `sidx`, validated: exactly one
    correspondence per student, 0 <= index < num_teacher (the default -1 = "no teacher"
    would otherwise silently select the last teacher sample), and, if `target2source` is
    given, the teacher sample must list the student as its source (same atmospheric sample).
    """
    tidx = []
    for i in sidx:
        a = np.asarray(source2target[i]).reshape(-1)
        if a.size != 1:
            raise ValueError(
                f"student sample {i}: {a.size} teacher correspondences ({a.tolist()}), "
                "exactly one required"
            )
        t = int(a[0])
        if not 0 <= t < num_teacher:
            raise ValueError(
                f"student sample {i}: teacher index {t} outside [0, {num_teacher}) "
                "(no teacher view for this sample: check target_source_correspondence)"
            )
        if target2source is not None:
            back = np.asarray(target2source[t]).reshape(-1).tolist()
            if back and i not in back:
                raise ValueError(
                    f"student sample {i} -> teacher {t}, but teacher {t} belongs to {back}"
                )
        tidx.append(t)
    return tidx


def extract_batch_metadata(batch):
    return (
        batch.source2target_matching_idxs,
        [select_sample_metadata(sample) for sample in batch.source_samples.get_samples()],
        batch.target2source_matching_idxs,
        [select_sample_metadata(sample) for sample in batch.target_samples.get_samples()],
    )


def get_batch_size_from_config(config: Config) -> int:
    """
    Determine batch size from training/validation/test config by parsing num_samples
    """

    num_samples = 0
    for _, source_cfg in config.model_input.items():
        if source_cfg.get("enabled", True):
            num_samples += source_cfg.get("num_samples", 1)
    assert num_samples > 0, "Number of samples in source configs needs to greater than 0."

    return num_samples


def get_target_idxs_from_cfg(cfg, loss_name) -> list[int] | None:
    """
    Extract target idxs from training/validation/test config
    """

    tc = [v.get("target_source_correspondence") for _, v in cfg.losses[loss_name].loss_fcts.items()]
    tc = [list(t.keys()) for t in tc if t is not None]
    target_idxs = list(set([int(i) for t in tc for i in t])) if len(tc) > 0 else None

    return target_idxs


def get_active_stage_config(
    base_config: dict | OmegaConf, merge_config: dict | OmegaConf, keys_to_filter: list[str]
) -> dict | OmegaConf:
    """
    Combine a stage config with its predecessor and filter by enabled: False to obtain the
    final config that is used
    """

    result_cfg = merge_configs(base_config, merge_config)
    result_cfg = filter_config_by_enabled(result_cfg, keys_to_filter)

    return result_cfg


def filter_config_by_enabled(cfg: dict | OmegaConf, keys: list[str]):
    """
    Filtered disabled entries from config
    """

    cfg_out = copy.deepcopy(cfg)

    for key in keys:
        filtered = {}
        for k, v in cfg_out.get(key, {}).items():
            if v.get("enabled", True):
                filtered[k] = v
        cfg_out[key] = filtered

    return cfg_out


class NoOpGradScaler:
    """Drop-in replacement for torch.amp.GradScaler when gradient scaling is disabled."""

    def scale(self, loss):
        return loss

    def unscale_(self, optimizer):
        return None

    def step(self, optimizer):
        return optimizer.step()

    def update(self):
        return None
