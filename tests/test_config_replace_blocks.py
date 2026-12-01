# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.

"""Config saving with non-string keys, and `replace_blocks` in load_merge_configs."""

import json
import pathlib
import tempfile

import pytest
from omegaconf import OmegaConf

import weathergen.common.config as config

BASE = {
    "general": {"run_id": "abcd1234"},
    "training_config": {
        "losses": {"physical": {"type": "LossPhysical", "loss_fcts": {"mse": {}}}},
        "model_input": {"forecasting": {"masking_strategy": "forecast"}},
        "time_window_step": "06:00:00",
    },
}

SSL = {
    "training_config": {
        "losses": {
            "student-teacher": {
                "type": "LossLatentSSLStudentTeacher",
                "loss_fcts": {
                    "JEPA": {
                        "levels": {5: {"weight": 0.5}, 8: {"weight": 1.0}},
                        "target_source_correspondence": {0: {0: "subset"}},
                    }
                },
            }
        },
        "model_input": {"student": {"masking_strategy": "mask_plan"}},
        "target_input": {"teacher": {"masking_strategy": "mask_plan"}},
        "mask_plan": {"strategies": {"joint": {"levels": {5: "visible", 8: "follow:5"}}}},
    }
}

REPLACE = [
    "training_config.model_input",
    "training_config.target_input",
    "training_config.losses",
]


@pytest.fixture
def private_file():
    with tempfile.TemporaryDirectory() as d:
        p = pathlib.Path(d) / "private.yml"
        p.write_text(OmegaConf.to_yaml({"path_shared_working_dir": d}))
        yield p


def _load(private_file, base, *overwrites):
    return config.load_merge_configs(private_file, None, None, OmegaConf.create(base), *overwrites)


def test_strip_interpolation_int_keys():
    cf = OmegaConf.create(SSL)
    d = OmegaConf.to_container(config._strip_interpolation(cf))
    json.dumps(d)
    jepa = d["training_config"]["losses"]["student-teacher"]["loss_fcts"]["JEPA"]
    assert jepa["levels"] == {"5": {"weight": 0.5}, "8": {"weight": 1.0}}
    assert jepa["target_source_correspondence"] == {"0": {"0": "subset"}}


def test_strip_interpolation_still_skips_backup_keys():
    cf = OmegaConf.create({"a": 1, "_b": 2, "c": {3: "x"}})
    assert OmegaConf.to_container(config._strip_interpolation(cf)) == {"a": 1, "c": {"3": "x"}}


def test_without_replace_blocks_merge_unchanged(private_file):
    cf = _load(private_file, BASE, OmegaConf.create(SSL))
    assert list(cf.training_config.model_input) == ["forecasting", "student"]
    assert list(cf.training_config.losses) == ["physical", "student-teacher"]


def test_replace_blocks(private_file):
    cf = _load(private_file, BASE, OmegaConf.create({**SSL, "replace_blocks": REPLACE}))
    t = cf.training_config
    assert list(t.model_input) == ["student"]
    assert list(t.target_input) == ["teacher"]
    assert list(t.losses) == ["student-teacher"]
    # other keys are still merged
    assert "time_window_step" in t and "mask_plan" in t


def test_replace_blocks_unset_path_ignored(private_file):
    over = OmegaConf.create({**SSL, "replace_blocks": ["training_config.not_there"]})
    cf = _load(private_file, BASE, over)
    assert list(cf.training_config.model_input) == ["forecasting", "student"]


def test_save_and_continue_roundtrip(private_file):
    over = OmegaConf.create({**SSL, "replace_blocks": REPLACE})
    cf = _load(private_file, BASE, over)
    saved = json.loads(json.dumps(OmegaConf.to_container(config._strip_interpolation(cf))))
    # train_continue: the saved run config is the base, the same overwrite again on top
    cf2 = config.load_merge_configs(private_file, None, None, OmegaConf.create(saved), over)
    assert list(cf2.training_config.model_input) == ["student"]
    assert list(cf2.training_config.losses) == ["student-teacher"]
    json.dumps(OmegaConf.to_container(config._strip_interpolation(cf2)))
