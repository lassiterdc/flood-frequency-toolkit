"""Reduce one Rivanna analysis datatree to an independently verifiable peak-depth bundle."""

import argparse
import json
import math
import re
import subprocess
from contextlib import ExitStack
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import netCDF4
import numpy as np
import pandas as pd
import xarray as xr
import zarr

from .bundle import DEPTH_DIMS, DEPTH_FILE, EVENT_COLUMNS, EVENTS_FILE, MANIFEST_FILE, file_digest
from .config import EXPERIMENT_ROLES

_EVENT_ID = re.compile(r"year\.(\d+)_event_type\.([a-z]+)_event_id\.(\d+)")
_SOURCE_DEPTH = "max_flood_depth"
_GB = 10**9


def _source_identity(root, analysis_config: Path | None) -> tuple[str, str]:
    print(f"Datatree root attributes: {dict(root.attrs)!r}", flush=True)
    source = "datatree root analysis_id"
    if "analysis_id" in root.attrs:
        experiment = root.attrs["analysis_id"]
    elif analysis_config is not None:
        import yaml

        try:
            data = yaml.safe_load(analysis_config.read_text(encoding="utf-8"))
        except yaml.YAMLError as exc:
            raise ValueError(f"{analysis_config}: invalid analysis config: {exc}") from exc
        experiment = data.get("analysis_id") if isinstance(data, dict) else None
        source = f"{analysis_config} analysis_id"
    else:
        raise ValueError("missing datatree root analysis_id; provide --analysis-config")
    if not isinstance(experiment, str) or not experiment:
        raise ValueError(f"{source}: missing or invalid analysis_id")
    if experiment not in EXPERIMENT_ROLES:
        raise ValueError(f"{source}: unknown analysis_id {experiment!r}")
    role = EXPERIMENT_ROLES[experiment]
    print(f"Source identity: {experiment} ({role}) from {source}", flush=True)
    return experiment, role


def _read_events(event_ids: np.ndarray, event_index: Path) -> pd.DataFrame:
    indexes = ["year", "event_type", "event_id"]
    index = pd.read_csv(event_index, usecols=[*indexes, "event_start"], dtype={"event_start": str})
    index = index.set_index(indexes)["event_start"]
    rows = []
    for position, event_id in enumerate(event_ids):
        match = _EVENT_ID.fullmatch(event_id) if isinstance(event_id, str) else None
        if match is None:
            raise ValueError(f"event_id {event_id!r} does not match the datatree event key format")
        year, event_type, ordinal = match.groups()
        key = int(year), event_type, int(ordinal)
        if key not in index.index:
            raise ValueError(f"event_id {event_id!r} does not join {event_index}")
        witness = index.loc[key]
        if isinstance(witness, pd.Series):
            raise ValueError(f"event_id {event_id!r} matches multiple rows in {event_index}")
        try:
            calendar_year = pd.Timestamp(witness).year
            if pd.isna(calendar_year):
                raise ValueError("missing calendar year")
        except (TypeError, ValueError) as exc:
            raise ValueError(f"event_id {event_id!r} has invalid event_start {witness!r} in {event_index}") from exc
        rows.append((position, event_id, calendar_year, event_type, witness))
    return pd.DataFrame(rows, columns=EVENT_COLUMNS)


def _read_crs(dataset: xr.Dataset, root, family: str, group: str) -> str:
    depth = dataset[_SOURCE_DEPTH]
    mapping = depth.encoding.get("grid_mapping", "spatial_ref")
    if mapping in dataset.variables:
        attrs = dataset[mapping].attrs
        for key in ("spatial_ref", "crs_wkt", "epsg_code"):
            if attrs.get(key):
                return str(attrs[key])
    for attrs in (depth.attrs, dataset.attrs, root[f"{family}/triton"].attrs, root[family].attrs, root.attrs):
        if "crs" in attrs and attrs["crs"]:
            return str(attrs["crs"])
    raise ValueError(f"{group}: missing CRS")


def _group_depth(dataset: xr.Dataset, group: str) -> tuple[xr.DataArray, np.ndarray, np.ndarray, np.ndarray]:
    if _SOURCE_DEPTH not in dataset.data_vars:
        raise ValueError(f"{group}: missing variable {_SOURCE_DEPTH}")
    depth = dataset[_SOURCE_DEPTH]
    if "event_id" not in dataset or dataset["event_id"].ndim != 1:
        raise ValueError(f"{group}: missing one-dimensional event_id")
    (event_dim,) = dataset["event_id"].dims
    if depth.ndim != 3 or set(depth.dims) != {event_dim, "y", "x"}:
        raise ValueError(f"{group}: {_SOURCE_DEPTH} must use event_id, y and x dimensions")
    for axis in ("y", "x"):
        if axis not in depth.coords or depth.coords[axis].dims != (axis,):
            raise ValueError(f"{group}: missing one-dimensional grid coordinate {axis}")
    return depth, dataset["event_id"].values, depth.coords["y"].values, depth.coords["x"].values


def _write_depth(path: Path, depths: dict[str, xr.DataArray], y, x, size: int, crs: str) -> dict[str, int]:
    counts = {}
    with netCDF4.Dataset(path, "w") as target:
        target.crs = crs
        for dim, count in zip(DEPTH_DIMS, (len(depths), size, len(y), len(x)), strict=True):
            target.createDimension(dim, count)
        target.createVariable("family", str, ("family",))[:] = np.asarray(list(depths), dtype=object)
        target.createVariable("event", "i8", ("event",))[:] = np.arange(size)
        target.createVariable("y", y.dtype, ("y",))[:] = y
        target.createVariable("x", x.dtype, ("x",))[:] = x
        result = target.createVariable(
            "peak_depth", "f4", DEPTH_DIMS, zlib=True, chunksizes=(1, 1, min(256, len(y)), min(256, len(x)))
        )
        for family_index, (family, depth) in enumerate(depths.items()):
            event_dim = next(dim for dim in depth.dims if dim not in {"y", "x"})
            ordered_dims = (event_dim, "y", "x")
            source_chunks = depth.encoding["preferred_chunks"]
            starts = [range(0, depth.sizes[dim], source_chunks[dim]) for dim in ordered_dims]
            nonfinite = 0
            for start in product(*starts):
                region = tuple(slice(i, i + source_chunks[dim]) for i, dim in zip(start, ordered_dims, strict=True))
                # Slice before transposing so an xarray backend isn't asked to materialize the whole array.
                block = depth.isel(dict(zip(ordered_dims, region, strict=True))).transpose(*ordered_dims)
                values = np.asarray(block.values, dtype=np.float32)
                nonfinite += values.size - int(np.count_nonzero(np.isfinite(values)))
                result[(family_index, *region)] = values
            counts[family] = nonfinite
    return counts


def reduce_datatree(
    datatree: Path,
    event_index: Path,
    output_dir: Path,
    expected_families: tuple[str, ...],
    *,
    analysis_config: Path | None = None,
    max_footprint_gb: float = 20,
) -> Path:
    """Write one bundle after validating source metadata and bounding write size."""
    if not expected_families or len(set(expected_families)) != len(expected_families):
        raise ValueError("expected_families must contain distinct family names")
    if not math.isfinite(max_footprint_gb) or max_footprint_gb < 0:
        raise ValueError("--max-footprint-gb must be finite and non-negative")
    root = zarr.open_group(str(datatree), mode="r")
    experiment, role = _source_identity(root, analysis_config)
    groups = {family: f"{family}/triton/summary" for family in expected_families}
    for group in groups.values():
        if group not in root:
            raise ValueError(f"{datatree}: missing group {group}")
    families = set(root.group_keys())
    if families != groups.keys():
        raise ValueError(
            f"{datatree}: family set {sorted(families)} differs from expected_families {expected_families}"
        )
    with ExitStack() as stack:
        depths = {}
        event_ids = y = x = crs = None
        for family, group in groups.items():
            dataset = stack.enter_context(xr.open_zarr(datatree, group=group, chunks=None, decode_coords="all"))
            depth, group_events, group_y, group_x = _group_depth(dataset, group)
            group_crs = _read_crs(dataset, root, family, group)
            if event_ids is None:
                event_ids, y, x, crs = group_events, group_y, group_x, group_crs
                if not (event_ids.size and y.size and x.size):
                    raise ValueError(f"{group}: empty event_id or grid axis")
                if not pd.Index(event_ids).is_unique:
                    raise ValueError(f"{group}: duplicate event_id values")
            else:
                if not np.array_equal(group_events, event_ids):
                    raise ValueError(f"{group}: event_id order differs from {next(iter(groups.values()))}")
                for field, actual, expected in (("y", group_y, y), ("x", group_x, x), ("CRS", group_crs, crs)):
                    if not np.array_equal(actual, expected):
                        raise ValueError(f"{group}: grid {field} differs from {next(iter(groups.values()))}")
            depths[family] = depth

        # The staging files become the final bundle by rename; no second payload is written.
        depth_bytes = len(depths) * event_ids.size * y.size * x.size * np.dtype("float32").itemsize
        metadata_bytes = y.nbytes + x.nbytes + event_ids.nbytes
        estimate = (depth_bytes + metadata_bytes) / _GB
        print(f"Estimated footprint: {estimate:.6g} GB (scratch written and bundle; same files)", flush=True)
        if estimate > max_footprint_gb:
            raise ValueError(f"estimated footprint {estimate:.6g} GB exceeds --max-footprint-gb {max_footprint_gb:g}")

        events = _read_events(event_ids, event_index)
        commit = subprocess.check_output(
            ["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "HEAD"], text=True
        ).strip()
        output_dir.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output_dir) as temporary:
            staged = Path(temporary)
            counts = _write_depth(staged / DEPTH_FILE, depths, y, x, len(events), crs)
            events.to_csv(staged / EVENTS_FILE, index=False)
            manifest = {
                "datatree": str(datatree),
                "experiment": experiment,
                "driver_role": role,
                "groups": dict.fromkeys(groups.values(), [_SOURCE_DEPTH]),
                "grid": {"y": y.tolist(), "x": x.tolist(), "crs": crs},
                "event_ids": event_ids.tolist(),
                "script_commit": commit,
                "nonfinite_counts": counts,
                "sha256": {name: file_digest(staged / name) for name in (DEPTH_FILE, EVENTS_FILE)},
            }
            (staged / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            for name in (DEPTH_FILE, EVENTS_FILE, MANIFEST_FILE):
                (staged / name).replace(output_dir / name)
    return output_dir


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datatree", type=Path, required=True)
    parser.add_argument("--event-index", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-families", nargs="+", required=True)
    parser.add_argument("--analysis-config", type=Path)
    parser.add_argument("--max-footprint-gb", type=float, default=20)
    args = parser.parse_args(argv)
    try:
        reduce_datatree(
            args.datatree,
            args.event_index,
            args.output_dir,
            tuple(args.expected_families),
            analysis_config=args.analysis_config,
            max_footprint_gb=args.max_footprint_gb,
        )
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
