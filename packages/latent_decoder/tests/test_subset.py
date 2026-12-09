import hashlib
import json
import zipfile

import numpy as np
import pytest
import zarr
from zarr.storage import ZipStore

from weathergen.latent_decoder.geometry import N_CELLS, cell_centres
from weathergen.latent_decoder.subset import (
    GRID,
    main,
    read_cell_selection,
    select_cells,
    subset_archive,
)


def test_boxes():
    lat, lon = cell_centres()
    cells = select_cells(58, 72, 4, 32)
    np.testing.assert_array_equal(
        cells, np.flatnonzero((lat >= 58) & (lat <= 72) & (lon >= 4) & (lon <= 32))
    )
    np.testing.assert_array_equal(select_cells(-90, 90, 170, -170), select_cells(-90, 90, 170, 190))
    np.testing.assert_array_equal(select_cells(-90, 90, -180, 180), np.arange(N_CELLS))
    np.testing.assert_array_equal(select_cells(-90, 90, 0, 360), np.arange(N_CELLS))
    cell = cells[0]
    np.testing.assert_array_equal(select_cells(lat[cell], lat[cell], lon[cell], lon[cell]), [cell])


@pytest.mark.parametrize(
    "bounds",
    [
        (-91, 90, 0, 10),
        (10, -10, 0, 10),
        (-90, 90, -181, 10),
        (-90, 90, 0, np.nan),
        (-90, 90, -180, 360),
        (0.01, 0.02, 0.01, 0.02),
    ],
)
def test_invalid_boxes(bounds):
    with pytest.raises(ValueError):
        select_cells(*bounds)


def make_archive(root):
    run = root / "2023" / "example"
    run.mkdir(parents=True)
    path = run / "rank.zip"
    data = np.arange(N_CELLS * 4, dtype=np.float32).reshape(N_CELLS, 4, 1)
    with ZipStore(path, mode="w") as store:
        group = zarr.open_group(store, mode="w", attributes={"model": "example"})
        for step in (0, 1):
            state = group.create_group(f"0/latent/{step}", attributes={"step": step})
            prediction = state.create_group(
                "prediction", attributes={"channels": ["a", "b", "c", "d"]}
            )
            prediction.create_array("data", data=data + step, chunks=(768, 2, 1))
            prediction.create_array(
                "coords", data=np.stack(cell_centres(), axis=1), chunks=(N_CELLS, 2)
            )
            prediction.create_array(
                "times",
                data=np.full(N_CELLS, np.datetime64("2023-01-01", "ns")),
                chunks=(N_CELLS,),
            )
            prediction.create_array(
                "geoinfo", shape=(N_CELLS, 0), chunks=(N_CELLS, 1), dtype="float32"
            )
            state.create_array("register_tokens", data=np.ones((64, 4)), chunks=(32, 4))
            if step == 0:
                state.create_array("class_token", shape=(0, 4), chunks=(1, 4), dtype="float32")
            state.create_array(
                "valid_interval",
                data=np.array([0, 6]).astype("datetime64[h]"),
                chunks=(2,),
            )
    (run / "metrics.json").write_text('{"loss": 1}\n')
    (run / "MANIFEST.json").write_text(
        json.dumps(
            {
                "run": "example",
                "model": "example",
                "files": {"rank.zip": {}, "metrics.json": {}},
                "inits": {"rank.zip": ["2023-01-01T00:00:00"]},
                "coords_fix": {"old": "checksum"},
            }
        )
    )
    return run


@pytest.mark.parametrize("single_run", [False, True])
@pytest.mark.parametrize("bounds", [(58, 72, 4, 32), (-90, 90, -180, 180), (-30, 30, 170, -170)])
def test_export(tmp_path, single_run, bounds):
    source = tmp_path / "source"
    run = make_archive(source)
    output = tmp_path / "subset"
    original_checksum = hashlib.sha256((run / "rank.zip").read_bytes()).hexdigest()
    cells = subset_archive(run if single_run else source, output, *bounds)
    result = output if single_run else output / "2023" / "example"
    with (
        ZipStore(run / "rank.zip", mode="r") as src_store,
        ZipStore(result / "rank.zip", mode="r") as dst_store,
    ):
        src, dst = zarr.open_group(src_store, mode="r"), zarr.open_group(dst_store, mode="r")
        assert dst.attrs["model"] == "example"
        assert dst.attrs["spatial_subset"]["global_cell_ids"] == cells.tolist()
        for path, original in src.members(max_depth=None):
            copied = dst[path]
            assert original.attrs.asdict() == copied.attrs.asdict()
            if not isinstance(original, zarr.Array):
                continue
            expected_metadata = original.metadata.to_dict()
            if "/prediction/" in path:
                expected_metadata["shape"] = (len(cells), *original.shape[1:])
                np.testing.assert_array_equal(copied[:], original.oindex[cells])
            else:
                np.testing.assert_array_equal(copied[:], original[:])
            assert copied.metadata.to_dict() == expected_metadata
    with zipfile.ZipFile(result / "rank.zip") as archive:
        assert len(archive.namelist()) == len(set(archive.namelist()))
    manifest = json.loads((result / "MANIFEST.json").read_text())
    assert "coords_fix" not in manifest
    for name, record in manifest["files"].items():
        data = (result / name).read_bytes()
        assert record == {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    assert (result / "metrics.json").read_bytes() == (run / "metrics.json").read_bytes()
    assert hashlib.sha256((run / "rank.zip").read_bytes()).hexdigest() == original_checksum
    with pytest.raises(FileExistsError):
        subset_archive(source, output, 58, 72, 4, 32)


def test_output_safety(tmp_path):
    source = tmp_path / "source"
    make_archive(source)
    with pytest.raises(ValueError, match="non-nested"):
        subset_archive(source, source / "subset", 58, 72, 4, 32)
    with pytest.raises(ValueError, match="no raw hindcast"):
        subset_archive(tmp_path / "missing", tmp_path / "output", 58, 72, 4, 32)


def test_cli(tmp_path):
    source = tmp_path / "source"
    make_archive(source)
    output = tmp_path / "subset"
    main(
        [
            str(source),
            str(output),
            "--south",
            "58",
            "--north",
            "72",
            "--west",
            "4",
            "--east",
            "32",
        ]
    )
    assert (output / "2023" / "example" / "MANIFEST.json").is_file()


def test_cli_explicit_cells(tmp_path):
    run = make_archive(tmp_path / "source")
    output = tmp_path / "subset"
    selection = tmp_path / "cells.json"
    ids = [374, 3, 374, N_CELLS - 1]
    expected = sorted(set(ids))
    selection.write_text(json.dumps({**GRID, "global_cell_ids": ids}))
    main([str(run), str(output), "--cells-file", str(selection)])
    with (
        ZipStore(run / "rank.zip", mode="r") as src_store,
        ZipStore(output / "rank.zip", mode="r") as dst_store,
    ):
        src, dst = zarr.open_group(src_store, mode="r"), zarr.open_group(dst_store, mode="r")
        assert dst.attrs["spatial_subset"]["global_cell_ids"] == expected
        path = "0/latent/0/prediction/data"
        np.testing.assert_array_equal(dst[path][:], src[path].oindex[expected])


@pytest.mark.parametrize(
    "overrides",
    [
        {"order": "ring"},
        {"tokenizer_longitude_shift_degrees": 0},
        {"global_cell_ids": []},
        {"global_cell_ids": [N_CELLS]},
        {"global_cell_ids": [True]},
        {"global_cell_ids": [1.0]},
    ],
)
def test_invalid_cell_selection(tmp_path, overrides):
    selection = tmp_path / "cells.json"
    selection.write_text(json.dumps({**GRID, "global_cell_ids": [1], **overrides}))
    with pytest.raises(ValueError):
        read_cell_selection(selection)
