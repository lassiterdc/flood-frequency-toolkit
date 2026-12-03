"""Verify, open and pair reduced peak-depth bundles."""

import argparse
import hashlib
import json
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from .config import ProjectConfig, load_config

DEPTH_FILE = "peak_depth.nc"
EVENTS_FILE = "events.csv"
MANIFEST_FILE = "MANIFEST.json"
DEPTH_DIMS = ("family", "event", "y", "x")
EVENT_COLUMNS = ("event", "event_id", "year", "event_type", "event_start")


def file_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@dataclass(frozen=True)
class Bundle:
    path: Path
    peak_depth: xr.DataArray
    events: pd.DataFrame
    crs: str
    coverage_years: tuple[int, ...]

    @property
    def x(self) -> np.ndarray:
        return self.peak_depth.coords["x"].values

    @property
    def y(self) -> np.ndarray:
        return self.peak_depth.coords["y"].values


@contextmanager
def load_bundle(config: ProjectConfig):
    """Yield a verified bundle; its lazy peak depths remain open inside the context."""
    path = config.bundle_dir
    try:
        manifest = json.loads((path / MANIFEST_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"{path}: cannot read {MANIFEST_FILE}: {exc}") from exc
    if not isinstance(manifest, dict):
        raise ValueError(f"{path}: {MANIFEST_FILE} must be a mapping")
    for key, expected in (("experiment", config.expected_experiment), ("driver_role", config.expected_role)):
        if manifest.get(key) != expected:
            raise ValueError(f"{path}: {key} expected {expected!r}, found {manifest.get(key)!r}")
    digests = manifest.get("sha256")
    for filename in (DEPTH_FILE, EVENTS_FILE):
        if not isinstance(digests, dict) or filename not in digests:
            raise ValueError(f"{path}: missing {filename} sha256 in {MANIFEST_FILE}")
        if file_digest(path / filename) != digests[filename]:
            raise ValueError(f"{path}: {filename} sha256 does not match {MANIFEST_FILE}")

    events = pd.read_csv(
        path / EVENTS_FILE, dtype={"event_id": str, "event_type": str, "event_start": str}, keep_default_na=False
    )
    if tuple(events.columns) != EVENT_COLUMNS or not events["event_id"].is_unique:
        raise ValueError(f"{path}: {EVENTS_FILE} has invalid columns or duplicate event_id values")
    if not np.array_equal(events["event"], np.arange(len(events))):
        raise ValueError(f"{path}: {EVENTS_FILE} event positions must be consecutive starting at zero")
    if not pd.api.types.is_integer_dtype(events["year"]) or events["event_start"].eq("").any():
        raise ValueError(f"{path}: {EVENTS_FILE} has an invalid year or missing event_start witness")
    if manifest.get("event_ids") != events["event_id"].tolist():
        raise ValueError(f"{path}: {EVENTS_FILE} event_ids do not match {MANIFEST_FILE}")
    with xr.open_dataset(path / DEPTH_FILE, engine="netcdf4") as dataset:
        if "peak_depth" not in dataset or dataset["peak_depth"].dims != DEPTH_DIMS:
            raise ValueError(f"{path}: {DEPTH_FILE} must hold peak_depth with dimensions {DEPTH_DIMS}")
        depth = dataset["peak_depth"]
        if depth.dtype != np.dtype("float32") or any(dim not in depth.coords for dim in DEPTH_DIMS):
            raise ValueError(f"{path}: {DEPTH_FILE} must hold float32 peak_depth with all dimension coordinates")
        if not np.array_equal(depth.coords["event"], events["event"]):
            raise ValueError(f"{path}: {DEPTH_FILE} event positions do not match {EVENTS_FILE}")
        families = depth.coords["family"].values.tolist()
        if len(families) != len(config.expected_families) or set(families) != set(config.expected_families):
            raise ValueError(
                f"{path}: families {families!r} do not match expected_families {config.expected_families!r}"
            )
        grid = manifest.get("grid")
        if not isinstance(grid, dict):
            raise ValueError(f"{path}: missing grid in {MANIFEST_FILE}")
        for axis in ("y", "x"):
            if not np.array_equal(depth.coords[axis], grid.get(axis)):
                raise ValueError(f"{path}: {axis} coordinates do not match {MANIFEST_FILE}")
        crs = dataset.attrs.get("crs")
        if not isinstance(crs, str) or not crs or crs != grid.get("crs"):
            raise ValueError(f"{path}: CRS missing or does not match {MANIFEST_FILE}")
        yield Bundle(path, depth, events, crs, config.coverage_years)


def pair_events(reference: Bundle, other: Bundle) -> np.ndarray:
    """Validate cellwise pairing and return other's event positions in reference order."""
    pair = f"{reference.path} and {other.path}"
    for axis in ("y", "x"):
        if not np.array_equal(reference.peak_depth.coords[axis], other.peak_depth.coords[axis]):
            raise ValueError(f"{pair}: ordered {axis} coordinates differ")
    if reference.crs != other.crs:
        raise ValueError(f"{pair}: CRS differs")
    reference_events = reference.events.set_index("event_id")
    other_events = other.events.set_index("event_id")
    missing = reference_events.index.difference(other_events.index)
    extra = other_events.index.difference(reference_events.index)
    if len(missing) or len(extra):
        raise ValueError(f"{pair}: event_id sets differ (missing {missing.tolist()}, extra {extra.tolist()})")
    aligned = other_events.loc[reference_events.index]
    different = reference_events["event_start"] != aligned["event_start"]
    if different.any():
        event_id = different.idxmax()
        raise ValueError(f"{pair}: event_start witness differs for {event_id}")
    return aligned["event"].to_numpy()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", required=True, metavar="CONFIG")
    args = parser.parse_args(argv)
    try:
        with load_bundle(load_config(args.check)) as bundle:
            sizes = bundle.peak_depth.sizes
            families = ", ".join(bundle.peak_depth.coords["family"].values.tolist())
            in_roster = bundle.events["year"].isin(bundle.coverage_years).all()
            print(f"Events: {sizes['event']}; families: {families}; grid shape: {sizes['y']} × {sizes['x']}")
            print(f"CRS: {bundle.crs}; all event years in roster: {in_roster}")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
