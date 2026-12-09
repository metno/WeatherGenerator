import json

import numpy as np
import pytest

pytest.importorskip("dash")

from weathergen.latent_decoder.geometry import cell_centres, cell_of
from weathergen.latent_decoder.pick_cells import (
    CENTRES,
    LEVELS,
    REGIONS,
    clicked_cell,
    create_app,
    grid_centres,
)
from weathergen.latent_decoder.subset import read_cell_selection


@pytest.fixture(scope="module")
def app():
    return create_app()


def update(app, trigger, state, **changes):
    values = {
        "map.clickData": None,
        "map.selectedData": None,
        "tool.value": "pan",
        "undo.n_clicks": 0,
        "clear.n_clicks": 0,
        "region.value": "Europe",
        "level.value": state["level"],
        **changes,
    }
    key = next(key for key in app.callback_map if "map.figure" in key)
    callback = app.callback_map[key]
    response = app.server.test_client().post(
        "/_dash-update-component",
        json={
            "output": key,
            "outputs": [
                {"id": output.component_id, "property": output.component_property}
                for output in callback["output"]
            ],
            "inputs": [
                {**item, "value": values[f"{item['id']}.{item['property']}"]}
                for item in callback["inputs"]
            ],
            "state": [{"id": "selection", "property": "data", "value": state}],
            "changedPropIds": [trigger],
        },
    )
    assert response.status_code == 200, response.data
    return response.json["response"]


@pytest.mark.parametrize("level", LEVELS)
def test_grid_ids_at_each_level(level):
    lat, lon = grid_centres(level)
    assert len(lat) == len(lon) == 12 * 4**level
    ids = np.linspace(0, len(lat) - 1, 15, dtype=int)
    for cell in ids:
        event = {"xvals": [lon[cell]], "yvals": [lat[cell]]}
        assert clicked_cell(event, level) == cell
        if level:
            assert clicked_cell(event, level - 1) == cell // 4


def test_current_tokenizer_and_pacific_ids():
    for actual, expected in zip(grid_centres(5), cell_centres(), strict=True):
        np.testing.assert_allclose(actual, expected)
    normal = {"xvals": [-175], "yvals": [-20]}
    wrapped = {"xvals": [185], "yvals": [-20]}
    assert clicked_cell(normal) == clicked_cell(wrapped) == int(cell_of(-20, -175))
    lat, lon = grid_centres(3, wrap=True)
    assert np.all((lon >= 0) & (lon < 360))
    for cell in [0, 170, 767]:
        assert clicked_cell({"xvals": [lon[cell]], "yvals": [lat[cell]]}, 3) == cell


def test_level_change_clears_selection_and_history(app):
    state = {"ids": [5000], "history": [[[5000], False]], "level": 5, "wrap": False}
    result = update(app, "level.value", state, **{"level.value": 1})
    assert result["selection"]["data"] == {"ids": [], "history": [], "level": 1, "wrap": False}
    assert result["count"]["children"] == "0 cells kept"
    assert all(result[key]["disabled"] for key in ["undo", "clear", "download"])


def test_click_during_grid_change_cannot_mix_cell_ids(app):
    state = {"ids": [5000], "history": [[[5000], False]], "level": 5, "wrap": False}
    result = update(
        app,
        "map.clickData",
        state,
        **{
            "level.value": 1,
            "map.clickData": {"xvals": [10], "yvals": [60]},
        },
    )
    assert result["selection"]["data"]["ids"] == []
    assert result["selection"]["data"]["level"] == 1


@pytest.mark.parametrize("region", REGIONS)
def test_region_preserves_selection(app, region):
    state = {"ids": [100], "history": [[[100], False]], "level": 3, "wrap": False}
    result = update(app, "region.value", state, **{"region.value": region})
    assert result.get("selection", {}).get("data", state)["ids"] == [100]
    operations = result["map"]["figure"]["operations"]
    ranges = {
        tuple(op["location"]): op["params"]["value"]
        for op in operations
        if op["location"][-1] == "range"
    }
    assert ranges["layout", "xaxis", "range"] == REGIONS[region][0]
    assert ranges["layout", "yaxis", "range"] == REGIONS[region][1]


def test_pacific_region_keeps_undo_and_bulk_selection(app):
    state = {"ids": [100], "history": [[[100], False]], "level": 3, "wrap": False}
    result = update(app, "region.value", state, **{"region.value": "Oceania"})
    state = result["selection"]["data"]
    assert state["wrap"] is True
    result = update(app, "undo.n_clicks", state, **{"region.value": "Oceania", "undo.n_clicks": 1})
    state = result["selection"]["data"]
    assert state["ids"] == []
    result = update(
        app,
        "map.selectedData",
        state,
        **{
            "region.value": "Oceania",
            "tool.value": "select-add",
            "map.selectedData": {
                "points": [
                    {"curveNumber": CENTRES, "pointIndex": 20},
                    {"curveNumber": CENTRES, "pointIndex": 100},
                    {"curveNumber": 0, "pointIndex": 500},
                ]
            },
        },
    )
    assert result["selection"]["data"]["ids"] == [20, 100]


@pytest.mark.parametrize("level", [1, 5, 6])
def test_export_records_level_and_archive_compatibility(app, tmp_path, level):
    state = {"ids": [3, 7], "history": [], "level": level, "wrap": False}
    response = app.server.test_client().post(
        "/_dash-update-component",
        json={
            "output": "export.data",
            "outputs": {"id": "export", "property": "data"},
            "inputs": [{"id": "download", "property": "n_clicks", "value": 1}],
            "state": [{"id": "selection", "property": "data", "value": state}],
            "changedPropIds": ["download.n_clicks"],
        },
    )
    assert response.status_code == 200
    content = response.json["response"]["export"]["data"]["content"]
    assert json.loads(content)["nside"] == 2**level
    assert json.loads(content)["global_cell_ids"] == state["ids"]
    path = tmp_path / "cells.json"
    path.write_text(content)
    if level == 5:
        np.testing.assert_array_equal(read_cell_selection(path), state["ids"])
    else:
        with pytest.raises(ValueError, match="level-5"):
            read_cell_selection(path)
