"""Subset raw hindcast Zarr ZIPs by geographic bounds or explicit HEALPix token IDs."""

import argparse
import hashlib
import itertools
import json
import logging
import pathlib
import shutil
import tempfile
import zipfile
from datetime import UTC, datetime

import numpy as np
import zarr
from zarr.storage import ZipStore

from weathergen.latent_decoder.geometry import LON_SHIFT, N_CELLS, NSIDE, cell_centres

LOG = logging.getLogger(__name__)
GRID = {"nside": NSIDE, "order": "nested", "tokenizer_longitude_shift_degrees": LON_SHIFT}


def read_cell_selection(path):
    """Read a picker export; check its grid and return sorted, unique archive row IDs."""
    selection = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(selection, dict) or any(selection.get(k) != v for k, v in GRID.items()):
        raise ValueError("selection must use the WeatherGenerator level-5 nested tokenizer grid")
    ids = selection.get("global_cell_ids")
    if not isinstance(ids, list) or not ids:
        raise ValueError("selection must contain a nonempty global_cell_ids list")
    if any(type(cell) is not int or not 0 <= cell < N_CELLS for cell in ids):
        raise ValueError(f"global_cell_ids must be integers in [0, {N_CELLS - 1}]")
    return np.unique(np.asarray(ids, dtype=np.int64))


def select_cells(south, north, west, east):
    """Select centres within inclusive bounds, allowing dateline crossings."""
    bounds = np.asarray([south, north, west, east], dtype=float)
    if not np.isfinite(bounds).all():
        raise ValueError("box bounds must be finite")
    if not -90 <= south <= north <= 90:
        raise ValueError("require -90 <= south <= north <= 90")
    if not (-180 <= west <= 360 and -180 <= east <= 360):
        raise ValueError("longitudes must be in [-180, 360]")
    if abs(east - west) > 360:
        raise ValueError("longitude span cannot exceed 360 degrees")
    lat, lon = cell_centres()
    full_longitude = abs(east - west) == 360
    west, east = (west + 180) % 360 - 180, (east + 180) % 360 - 180
    longitude = (lon >= west) & (lon <= east)
    if west > east:
        longitude = (lon >= west) | (lon <= east)
    cells = np.flatnonzero((lat >= south) & (lat <= north) & (longitude | full_longitude))
    if not len(cells):
        raise ValueError("box contains no token centres; enlarge the box")
    return cells


def subset_zip(source, destination, cells, selection):
    """Subset spatial arrays without changing chunks or codecs."""
    lat, lon = cell_centres()
    spatial = []
    with zipfile.ZipFile(source) as src, zipfile.ZipFile(destination, "x") as dst:
        for name in src.namelist():
            if not name.endswith("zarr.json"):
                continue
            item = json.loads(src.read(name))
            if item.get("zarr_format") != 3:
                raise ValueError(f"{source}:{name}: expected Zarr v3")
            item.pop("consolidated_metadata", None)
            path = name.removesuffix("/zarr.json")
            if item["node_type"] == "array" and "/prediction/" in path:
                if not item["shape"] or item["shape"][0] != N_CELLS:
                    raise ValueError(f"{source}:{path}: unexpected spatial shape {item['shape']}")
                spatial.append(path)
                item["shape"][0] = len(cells)
            if name == "zarr.json":
                if "spatial_subset" in item["attributes"]:
                    raise ValueError(f"{source}: already a spatial subset")
                item["attributes"]["spatial_subset"] = {
                    **selection,
                    "global_cell_ids": cells.tolist(),
                    "latitude": lat[cells].tolist(),
                    "longitude": lon[cells].tolist(),
                }
            dst.writestr(name, json.dumps(item))
        if not any(path.endswith("/prediction/data") for path in spatial):
            raise ValueError(f"{source}: no raw hindcast prediction arrays")
        prefixes = tuple(f"{path}/" for path in spatial)
        for info in src.infolist():
            if info.filename.endswith("zarr.json") or info.filename.startswith(prefixes):
                continue
            with src.open(info) as reader, dst.open(info.filename, "w") as writer:
                shutil.copyfileobj(reader, writer)

    with ZipStore(source, mode="r") as src_store, ZipStore(destination, mode="a") as dst_store:
        for path in spatial:
            src_array = zarr.open_array(src_store, path=path, mode="r")
            dst_array = zarr.open_array(
                dst_store, path=path, mode="r+", config={"write_empty_chunks": True}
            )
            # ZIP entries must be written only once.
            slices_by_axis = (
                [slice(i, min(i + chunk, size)) for i in range(0, size, chunk)]
                for size, chunk in zip(dst_array.shape, dst_array.chunks, strict=True)
            )
            for slices in itertools.product(*slices_by_axis):
                dst_array[slices] = src_array.oindex[cells[slices[0]], *slices[1:]]


def file_record(path):
    with path.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"bytes": path.stat().st_size, "sha256": checksum}


def subset_archive(source, output, south, north, west, east):
    cells = select_cells(south, north, west, east)
    selection = {
        **GRID,
        "bounds": {"south": south, "north": north, "west": west, "east": east},
        "selection": "inclusive geographic token centres",
    }
    return _subset_archive(source, output, cells, selection)


def _subset_archive(source, output, cells, selection):
    """Subset an archive, year or run, publishing completed runs atomically."""
    source, output = pathlib.Path(source).resolve(), pathlib.Path(output).resolve()
    if source == output or source in output.parents or output in source.parents:
        raise ValueError("source and output must be separate, non-nested directories")
    manifests = sorted(
        path for depth in range(3) for path in source.glob("*/" * depth + "MANIFEST.json")
    )
    if not manifests:
        raise ValueError(f"{source}: no raw hindcast MANIFEST.json files found")
    output.mkdir(parents=True, exist_ok=False)
    LOG.info("Selected %d / %d cells across %d runs", len(cells), N_CELLS, len(manifests))
    for manifest_path in manifests:
        manifest = json.loads(manifest_path.read_text())
        relative = manifest_path.parent.relative_to(source)
        destination = output / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".subset-", dir=destination.parent) as temporary:
            stage = pathlib.Path(temporary)
            files = {}
            for name in manifest["files"]:
                if pathlib.Path(name).name != name or name in (".", "..", "MANIFEST.json"):
                    raise ValueError(f"{manifest_path}: invalid file name {name!r}")
                src, dst = manifest_path.parent / name, stage / name
                LOG.info("%s: %s", relative, name)
                if name in manifest["inits"]:
                    subset_zip(src, dst, cells, selection)
                else:
                    shutil.copyfile(src, dst)
                files[name] = file_record(dst)
            if not set(manifest["inits"]).issubset(files):
                raise ValueError(f"{manifest_path}: initialization ZIP missing from files")
            for key in ("moved_from", "mover_sha256", "coords_fix"):
                manifest.pop(key, None)
            manifest["files"] = files
            manifest["created"] = datetime.now(UTC).isoformat()
            manifest["source_manifest"] = {
                "path": str(manifest_path),
                "sha256": file_record(manifest_path)["sha256"],
            }
            manifest["spatial_subset"] = {**selection, "cell_count": len(cells)}
            (stage / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
            stage.rename(destination)
    return cells


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=pathlib.Path, help="raw archive, year, or run directory")
    parser.add_argument("output", type=pathlib.Path, help="new output directory (must not exist)")
    parser.add_argument(
        "--cells-file", type=pathlib.Path, help="JSON selection from the cell picker"
    )
    for bound in ("south", "north", "west", "east"):
        parser.add_argument(f"--{bound}", type=float)
    args = parser.parse_args(argv)
    bounds = (args.south, args.north, args.west, args.east)
    if args.cells_file is not None and any(bound is not None for bound in bounds):
        parser.error("--cells-file cannot be combined with geographic bounds")
    if args.cells_file is None and any(bound is None for bound in bounds):
        parser.error("provide --cells-file or all four bounds: --south --north --west --east")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        if args.cells_file is None:
            subset_archive(args.source, args.output, *bounds)
        else:
            cells = read_cell_selection(args.cells_file)
            selection = {**GRID, "selection": "explicit global cell IDs"}
            _subset_archive(args.source, args.output, cells, selection)
    except (ValueError, FileExistsError, FileNotFoundError) as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    main()
