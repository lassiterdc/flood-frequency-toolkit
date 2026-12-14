"""Verify and open reduced depth and network bundles, and pair depth events."""

import argparse
import hashlib
import json
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path

import netCDF4
import numpy as np
import pandas as pd
import xarray as xr
import zarr

from .config import ProjectConfig, load_config

DEPTH_FILE = "peak_depth.nc"
NETWORK_FILE = "network.nc"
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


def _load_manifest(config: ProjectConfig) -> dict:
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
    return manifest


def _check_digests(path: Path, manifest: dict, *filenames: str) -> None:
    digests = manifest.get("sha256")
    for filename in filenames:
        if not isinstance(digests, dict) or filename not in digests:
            raise ValueError(f"{path}: missing {filename} sha256 in {MANIFEST_FILE}")
        if file_digest(path / filename) != digests[filename]:
            raise ValueError(f"{path}: {filename} sha256 does not match {MANIFEST_FILE}")


def _load_events(path: Path, manifest: dict) -> pd.DataFrame:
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
    return events


@contextmanager
def load_bundle(config: ProjectConfig):
    """Yield a verified bundle; its lazy peak depths remain open inside the context."""
    path = config.bundle_dir
    manifest = _load_manifest(config)
    _check_digests(path, manifest, DEPTH_FILE, EVENTS_FILE)
    events = _load_events(path, manifest)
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
        # A bundle written before the surface reader carries no bindings; one that carries them names its families.
        bindings = manifest.get("family_bindings")
        if bindings is not None and (not isinstance(bindings, dict) or set(bindings) != set(families)):
            raise ValueError(f"{path}: family_bindings in {MANIFEST_FILE} do not name the families {families!r}")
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


@dataclass(frozen=True)
class NetworkBundle:
    path: Path
    families: tuple[str, ...]
    groups: dict[str, xr.Dataset]
    geometry: xr.Dataset
    events: pd.DataFrame
    coverage_years: tuple[int, ...]


def _open_network_group(stack, path, group):
    dataset = stack.enter_context(xr.open_dataset(path, group=group, engine="netcdf4", decode_cf=False))
    for name, dtype in json.loads(dataset.attrs.pop("numpy_string_dtypes", "{}")).items():
        if dataset[name].dtype != np.dtype(dtype):
            dataset[name] = dataset[name].astype(dtype, keep_attrs=True)
    return dataset.set_coords(
        [coord for coord in ("event_id", "link_id", "node_id", "subcatchment_id") if coord in dataset]
    )


@contextmanager
def load_network(config: ProjectConfig):
    """Yield verified network groups keyed by absolute netCDF group path."""
    path = config.bundle_dir
    manifest = _load_manifest(config)
    _check_digests(path, manifest, NETWORK_FILE, EVENTS_FILE)
    events = _load_events(path, manifest)
    info = manifest.get("network")
    if not isinstance(info, dict) or not isinstance(info.get("groups"), dict):
        raise ValueError(f"{path}: missing network groups in {MANIFEST_FILE}")
    expected = set(config.network_families)
    filename = path / NETWORK_FILE
    with netCDF4.Dataset(filename) as source:
        families = tuple(family for family in source.groups if family != "geometry")
        if set(families) != expected or info.get("families") != list(families):
            raise ValueError(
                f"{filename}: network families {families!r} do not match {config.network_families!r} and manifest"
            )
        group_names = {f"/{family}/{group}" for family in families for group in source.groups[family].groups}
        has_coupling = "tritonswmm" in families
        coupling_path = "/tritonswmm/swmm_node_coupling"
        wanted = set(info["groups"])
        if has_coupling:
            wanted.add(coupling_path)
        if group_names != wanted or "geometry" not in source.groups:
            raise ValueError(f"{filename}: network groups do not match {MANIFEST_FILE} or lack geometry")
    with ExitStack() as stack:
        datasets = {}
        event_ids = events["event_id"].to_numpy()
        for group in sorted(group_names):
            dataset = _open_network_group(stack, filename, group)
            if group != coupling_path:
                if set(dataset.variables) != set(info["groups"][group]):
                    raise ValueError(f"{filename}:{group}: variables do not match {MANIFEST_FILE}")
                if (
                    "event_id" not in dataset
                    or dataset["event_id"].dims != ("event",)
                    or not np.array_equal(dataset["event_id"], event_ids)
                ):
                    raise ValueError(f"{filename}:{group}: event_id order does not match {EVENTS_FILE}")
            datasets[group] = dataset
        geometry = _open_network_group(stack, filename, "/geometry")
        for element in ("link", "node"):
            if geometry.sizes.get(element) != info.get(f"{element}_count"):
                raise ValueError(f"{filename}: {element} count does not match {MANIFEST_FILE}")
        yield NetworkBundle(path, families, datasets, geometry, events, config.coverage_years)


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


def check_tree(config: ProjectConfig, tree: Path) -> None:
    """Match a local Zarr tree to the manifest without reading flood or SWMM results."""
    manifest = _load_manifest(config)
    depth_groups = manifest.get("groups")
    network = manifest.get("network", {})
    if not isinstance(depth_groups, dict) or not depth_groups or not isinstance(network, dict):
        raise ValueError(f"{config.bundle_dir}: invalid groups in {MANIFEST_FILE}")
    network_groups = network.get("groups", {})
    network_families = network.get("families", [])
    if not isinstance(network_groups, dict) or not isinstance(network_families, list):
        raise ValueError(f"{config.bundle_dir}: invalid network groups or families in {MANIFEST_FILE}")
    event_ids = manifest.get("event_ids")
    if not isinstance(event_ids, list) or not event_ids:
        raise ValueError(f"{config.bundle_dir}: invalid event_ids in {MANIFEST_FILE}")

    # Open live group metadata so that newer additions cannot be hidden by a stale consolidated index.
    root = zarr.open_group(str(tree), mode="r", use_consolidated=False)
    expected = {group.split("/", 1)[0] for group in depth_groups}.union(network_families)
    families = set(root.group_keys())
    if families != expected:
        raise ValueError(f"{tree}: family set {sorted(families)} does not match manifest {sorted(expected)}")
    analysis_id = root.attrs.get("analysis_id")
    if analysis_id != manifest["experiment"]:
        raise ValueError(f"{tree}: analysis_id {analysis_id!r} does not match manifest {manifest['experiment']!r}")
    for group in (*depth_groups, *(f"{group.lstrip('/')}/summary" for group in network_groups)):
        path = f"{group}/event_id"
        if path not in root:
            raise ValueError(f"{tree}: missing {path}")
        event = root[path]
        if (
            not isinstance(event, zarr.Array)
            or event.shape != (len(event_ids),)
            or not np.array_equal(event[:], event_ids)
        ):
            raise ValueError(f"{tree}: {path} order does not match manifest")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check", metavar="CONFIG")
    action.add_argument("--check-tree", nargs=2, metavar=("CONFIG", "TREE"))
    args = parser.parse_args(argv)
    try:
        if args.check_tree is not None:
            config_path, tree = args.check_tree
            check_tree(load_config(config_path), Path(tree))
            print(f"{tree}: family set, analysis_id and event_id order match the manifest")
            return
        config = load_config(args.check)
        with ExitStack() as stack:
            bundle = stack.enter_context(load_bundle(config))
            network = stack.enter_context(load_network(config)) if config.network_families else None
            sizes = bundle.peak_depth.sizes
            families = ", ".join(bundle.peak_depth.coords["family"].values.tolist())
            in_roster = bundle.events["year"].isin(bundle.coverage_years).all()
            print(f"Events: {sizes['event']}; families: {families}; grid shape: {sizes['y']} × {sizes['x']}")
            print(f"CRS: {bundle.crs}; all event years in roster: {in_roster}")
            if network is not None:
                links, nodes = (network.geometry.sizes[kind] for kind in ("link", "node"))
                print(f"Network families: {', '.join(network.families)}; links: {links}; nodes: {nodes}")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
