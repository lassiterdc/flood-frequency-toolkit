"""Reduce one Rivanna analysis datatree to a verified depth and network bundle."""

import argparse
import json
import math
import re
import subprocess
from collections.abc import Iterator
from contextlib import ExitStack
from dataclasses import dataclass
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory

import netCDF4
import numpy as np
import pandas as pd
import xarray as xr
import zarr

from .bundle import DEPTH_DIMS, DEPTH_FILE, EVENT_COLUMNS, EVENTS_FILE, MANIFEST_FILE, NETWORK_FILE, file_digest
from .config import MEMBER_PREFIX, RESOLUTION_ROLE, analysis_role, is_epsg_crs
from .swmm_geometry import read_geometry

_EVENT_ID = re.compile(r"year\.(\d+)_event_type\.([a-z]+)_event_id\.(\d+)")
_SOURCE_DEPTH = "max_flood_depth"
_GB = 10**9
_COUPLING_GROUP = "tritonswmm/swmm_node/timeseries"
_ELEMENT_IDS = ("link_id", "node_id", "subcatchment_id")
_MEMBER_COLUMNS = ("member_id", "threshold_m2", "conduits", "output_sha256", "input_sha256")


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
    role = analysis_role(experiment)
    if role is None:
        raise ValueError(f"{source}: unknown analysis_id {experiment!r}")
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


def _read_crs(dataset: xr.Dataset, root, family: str) -> str | None:
    depth = dataset.get(_SOURCE_DEPTH)
    mapping = depth.encoding.get("grid_mapping", "spatial_ref") if depth is not None else "spatial_ref"
    if mapping in dataset.variables:
        attrs = dataset[mapping].attrs
        for key in ("spatial_ref", "crs_wkt", "epsg_code"):
            if attrs.get(key):
                return str(attrs[key])
        if attrs.get("grid_mapping_name"):
            return str(attrs)
    candidates = [dataset.attrs, root[family].attrs, root.attrs]
    if depth is not None:
        candidates.insert(0, depth.attrs)
    if f"{family}/triton" in root:
        candidates.insert(-2, root[f"{family}/triton"].attrs)
    for attrs in candidates:
        if "crs" in attrs and attrs["crs"]:
            return str(attrs["crs"])
    return None


@dataclass(frozen=True)
class _Surface:
    family: str
    event_ids: np.ndarray
    y: np.ndarray
    x: np.ndarray
    depth: np.ndarray  # float32, (event, y, x)


def _surface_analysis(datatree: Path, system_config: Path):
    """The two attributes ``surface_fields`` reads of an analysis, for the analysis whose datatree this is.

    The terrain records sit in the datatree's directory, which is the analysis directory.
    """
    from types import SimpleNamespace

    from hhemt.config.loaders import load_system_config
    from hhemt.exceptions import ConfigurationError

    try:
        cfg_system = load_system_config(system_config)
    except ConfigurationError as exc:
        raise ValueError(f"{system_config}: {exc}") from exc
    return SimpleNamespace(
        _system=SimpleNamespace(cfg_system=cfg_system),
        analysis_paths=SimpleNamespace(analysis_dir=datatree.parent, analysis_datatree_zarr=datatree),
    )


def _surface_bindings() -> dict[str, tuple[str, str]]:
    """Datatree group label -> (adapter key, summary group) for every registered adapter with a surface.

    The label is the first path segment of the group ``hhemt.comparison`` reads the adapter's surface from, so it is
    derived and never tabulated. An adapter with no surface group (standalone SWMM) is no surface family.
    """
    from hhemt import comparison
    from hhemt.adapters import registry
    from hhemt.exceptions import ProcessingError

    bindings: dict[str, tuple[str, str]] = {}
    for key in registry.ADAPTER_MODULES:
        try:
            group = comparison._group_of(key).lstrip("/")
        except ProcessingError:
            continue
        label = group.split("/", 1)[0]
        if label in bindings:
            raise ValueError(f"adapters {bindings[label][0]!r} and {key!r} both write the group label {label!r}")
        bindings[label] = (key, group)
    return bindings


def _read_surfaces(analysis, datatree: Path, root, bindings, groups, crs: str) -> Iterator[_Surface]:
    """Yield each family's peak depth from the surface reader, checked against the first family's events and grid."""
    from hhemt import comparison
    from hhemt.exceptions import ProcessingError
    from hhemt.regrid import is_mesh_group

    reference = None
    for family, group in groups.items():
        key = bindings[family][0]
        with xr.open_zarr(datatree, group=group, chunks=None, decode_coords="all") as dataset:
            if "event_id" not in dataset or dataset["event_id"].ndim != 1:
                raise ValueError(f"{group}: missing one-dimensional event_id")
            event_ids = dataset["event_id"].values
            (event_dim,) = dataset["event_id"].dims
            if not is_mesh_group(group):
                group_crs = _read_crs(dataset, root, family)
                if group_crs is not None and group_crs != crs:
                    raise ValueError(f"{group}: recorded CRS {group_crs!r} differs from --crs {crs!r}")
        try:
            fields = comparison.surface_fields(analysis, key)
        except ProcessingError as exc:
            raise ValueError(f"{group}: the surface reader refused adapter {key!r}: {exc}") from exc
        depth = fields[_SOURCE_DEPTH]
        if depth.ndim != 3 or set(depth.dims) != {event_dim, "y", "x"}:
            raise ValueError(
                f"{group}: {_SOURCE_DEPTH} from the surface reader must use {event_dim}, y and x dimensions"
            )
        depth = depth.transpose(event_dim, "y", "x")
        if depth.sizes[event_dim] != event_ids.size:
            raise ValueError(
                f"{group}: the surface reader returned {depth.sizes[event_dim]} events "
                f"for {event_ids.size} event_id values"
            )
        y, x = depth["y"].values, depth["x"].values
        if reference is None:
            if not (event_ids.size and y.size and x.size):
                raise ValueError(f"{group}: empty event_id or grid axis")
            if not pd.Index(event_ids).is_unique:
                raise ValueError(f"{group}: duplicate event_id values")
            reference = (group, event_ids, y, x)
        else:
            if not np.array_equal(event_ids, reference[1]):
                raise ValueError(f"{group}: event_id order differs from {reference[0]}")
            for field, actual, expected in (("y", y, reference[2]), ("x", x, reference[3])):
                if not np.array_equal(actual, expected):
                    raise ValueError(f"{group}: grid {field} differs from {reference[0]}")
        yield _Surface(family, event_ids, y, x, np.asarray(depth.values, dtype=np.float32))


def _write_depth(
    path: Path, first: _Surface, rest: Iterator[_Surface], labels: tuple[str, ...], size: int, crs: str
) -> dict[str, int]:
    counts = {}
    y, x = first.y, first.x
    with netCDF4.Dataset(path, "w") as target:
        target.crs = crs
        for dim, count in zip(DEPTH_DIMS, (len(labels), size, len(y), len(x)), strict=True):
            target.createDimension(dim, count)
        target.createVariable("family", str, ("family",))[:] = np.asarray(list(labels), dtype=object)
        target.createVariable("event", "i8", ("event",))[:] = np.arange(size)
        target.createVariable("y", y.dtype.newbyteorder("="), ("y",))[:] = y
        target.createVariable("x", x.dtype.newbyteorder("="), ("x",))[:] = x
        result = target.createVariable(
            "peak_depth", "f4", DEPTH_DIMS, zlib=True, chunksizes=(1, 1, min(256, len(y)), min(256, len(x)))
        )
        # One family is held in memory at a time: the surface reader returns a loaded array.
        for family_index, surface in enumerate(chain([first], rest)):
            counts[surface.family] = surface.depth.size - int(np.count_nonzero(np.isfinite(surface.depth)))
            result[family_index] = surface.depth
    return counts


def _network_groups(root, families):
    groups = []
    for family in families:
        for required in ("swmm_link", "swmm_node"):
            group = f"{family}/{required}/summary"
            if group not in root:
                raise ValueError(f"missing group {group}")
        groups.extend(
            f"{family}/{name}/summary"
            for name in sorted(root[family].group_keys())
            if name not in {"triton", "performance", "surface", "mesh"} and f"{family}/{name}/summary" in root
        )
    return groups


def _array_bytes(array) -> int:
    return math.prod(array.shape) * array.dtype.itemsize


def _axis(dataset, name, group):
    if name not in dataset or dataset[name].ndim != 1:
        raise ValueError(f"{group}: missing one-dimensional {name}")
    return dataset[name]


def _write_variables(target, dataset):
    for dim, length in dataset.sizes.items():
        target.createDimension(dim, length)
    strings = {}
    for name, var in dataset.variables.items():
        attrs = dict(var.attrs)
        fill = attrs.pop("_FillValue", False)
        if var.dtype.kind in "UO":
            # NC_STRING represents Unicode losslessly but does not store a NumPy width.
            result = target.createVariable(name, str, var.dims)
            strings[name] = var.dtype.str
            values = var.values.astype(object, copy=False)
        else:
            dtype = var.dtype
            endian = {">": "big", "<": "little"}.get(dtype.byteorder, "native")
            result = target.createVariable(name, dtype, var.dims, endian=endian, zlib=True, fill_value=fill)
            values = var.values
        result.set_auto_maskandscale(False)
        result.setncatts(attrs)
        result[...] = values
    if strings:
        target.setncattr("numpy_string_dtypes", json.dumps(strings))
    coordinates = [name for name in ("event_id", *_ELEMENT_IDS) if name in dataset and name not in dataset.dims]
    if coordinates:
        target.setncattr("coordinates", " ".join(coordinates))


def _open_network_source(stack, datatree, group):
    return stack.enter_context(
        xr.open_zarr(datatree, group=group, chunks=None, decode_cf=False, create_default_indexes=False)
    )


def _network_data(stack, datatree, groups, families, event_ids):
    summaries = {}
    elements = {}
    for group in groups:
        family, name, _ = group.split("/")
        dataset = _open_network_source(stack, datatree, group)
        event = _axis(dataset, "event_id", group)
        if not np.array_equal(event.values, event_ids):
            raise ValueError(f"{group}: event_id order differs from the depth groups")
        dims = {event.dims[0]: "event"}
        for element in _ELEMENT_IDS:
            if name == f"swmm_{element.removesuffix('_id')}":
                _axis(dataset, element, group)
            if element not in dataset:
                continue
            ids = _axis(dataset, element, group)
            dims[ids.dims[0]] = element.removesuffix("_id")
            if name in {"swmm_link", "swmm_node"} or element == "subcatchment_id":
                if element in elements and not np.array_equal(ids.values, elements[element]):
                    raise ValueError(f"{group}: {element} differs across network families")
                elements[element] = ids.values
        summaries[f"/{family}/{name}"] = dataset.rename_dims({k: v for k, v in dims.items() if k != v})

    if "tritonswmm" in families:
        dataset = _open_network_source(stack, datatree, _COUPLING_GROUP)
        event = _axis(dataset, "event_id", _COUPLING_GROUP)
        node = _axis(dataset, "node_id", _COUPLING_GROUP)
        if not np.array_equal(event.values, event_ids):
            raise ValueError(f"{_COUPLING_GROUP}: event_id order differs from the depth groups")
        if not np.array_equal(node.values, elements["node_id"]):
            raise ValueError(f"{_COUPLING_GROUP}: node_id differs from the network summary")
        flag = dataset["is_coupling_node"].transpose(event.dims[0], node.dims[0]).values
        variation = np.argwhere(flag != flag[0])
        if variation.size:
            different, index = variation[0]
            raise ValueError(
                f"{_COUPLING_GROUP}: is_coupling_node varies for node {node.values[index]!r} "
                f"between events {event_ids[0]!r} and {event_ids[different]!r}"
            )
        summaries["/tritonswmm/swmm_node_coupling"] = xr.Dataset(
            {"coupling_node": ("node", flag[0])}, coords={"node_id": ("node", node.values)}
        )
    return summaries, elements


def _geometry_data(model, elements, hydro, spacing):
    geometry = read_geometry(model)
    links = elements["link_id"]
    nodes = elements["node_id"]
    subcatchments = elements.get("subcatchment_id", ())
    for kind, ids, coordinates in (
        ("node", nodes, geometry.nodes),
        ("link", links, geometry.links),
        ("subcatchment", subcatchments, geometry.polygons),
    ):
        for element in ids:
            if element not in coordinates:
                raise ValueError(f"{model}: missing {kind} geometry for {element!r}")
    if hydro is not None:
        for node, x, y in zip(
            hydro["node_id"].values, hydro["dem_x_coord"].values, hydro["dem_y_coord"].values, strict=True
        ):
            if node not in geometry.nodes:
                raise ValueError(f"{model}: missing node geometry for {node!r}")
            mx, my = geometry.nodes[node]
            if abs(x - mx) > spacing or abs(y - my) > spacing:
                raise ValueError(
                    f"{model}: node {node!r} differs from swmm_node_hydro DEM coordinates by more than one grid cell"
                )

    def points(ids, lookup):
        return [(element, x, y) for element in ids for x, y in lookup.get(element, ())]

    vertices = points(links, geometry.vertices)
    polygons = points(subcatchments, geometry.polygons)
    link_details = [geometry.links[link] for link in links]
    for _, start, end in link_details:
        for node in (start, end):
            if node not in geometry.nodes:
                raise ValueError(f"{model}: missing node geometry for link endpoint {node!r}")
    return xr.Dataset(
        {
            "node_x": ("node", [geometry.nodes[node][0] for node in nodes]),
            "node_y": ("node", [geometry.nodes[node][1] for node in nodes]),
            "link_kind": ("link", [kind for kind, _, _ in link_details]),
            "link_from": ("link", [start for _, start, _ in link_details]),
            "link_to": ("link", [end for _, _, end in link_details]),
            "vertex_link": ("vertex", np.array([element for element, _, _ in vertices], dtype=str)),
            "vertex_x": ("vertex", [x for _, x, _ in vertices]),
            "vertex_y": ("vertex", [y for _, _, y in vertices]),
            "polygon_subcatchment": ("polygon", np.array([element for element, _, _ in polygons], dtype=str)),
            "polygon_x": ("polygon", [x for _, x, _ in polygons]),
            "polygon_y": ("polygon", [y for _, _, y in polygons]),
        },
        coords={"node_id": ("node", nodes), "link_id": ("link", links)},
    )


def _write_network(path, summaries, geometry):
    with netCDF4.Dataset(path, "w") as target:
        for group, dataset in summaries.items():
            _write_variables(target.createGroup(group), dataset)
        _write_variables(target.createGroup("geometry"), geometry)


def _member_identity(variant_table: Path, member: str, swmm_model: Path) -> dict:
    """The manifest keys of one resolution member (DR-41), after its variant row and .inp digest agree.

    The row is the one whose member_id equals ``member``; the digest of ``swmm_model`` must equal that row's
    output_sha256, the pruned model's own digest. input_sha256 is the baseline model's and is recorded as
    lineage only, never compared.
    """
    table = pd.read_csv(variant_table, dtype=str, keep_default_na=False)
    if missing := [column for column in _MEMBER_COLUMNS if column not in table.columns]:
        raise ValueError(f"{variant_table}: missing columns {missing}")
    rows = table[table["member_id"] == member]
    if rows.empty:
        raise ValueError(f"{variant_table}: no row for member {member!r}")
    if len(rows) > 1:
        raise ValueError(f"{variant_table}: {len(rows)} rows for member {member!r}")
    row = rows.iloc[0]
    digest = file_digest(swmm_model)
    if digest != row["output_sha256"]:
        raise ValueError(
            f"{swmm_model}: sha256 {digest} differs from output_sha256 {row['output_sha256']} of member "
            f"{member!r} in {variant_table}"
        )
    try:
        threshold, conduits = float(row["threshold_m2"]), int(row["conduits"])
    except ValueError:
        raise ValueError(f"{variant_table}: member {member!r} has a non-numeric threshold_m2 or conduits") from None
    if not math.isfinite(threshold):
        raise ValueError(f"{variant_table}: member {member!r} has a non-finite threshold_m2")
    return {
        "member": member,
        "threshold_m2": threshold,
        "conduits": conduits,
        "output_sha256": row["output_sha256"],
        "input_sha256": row["input_sha256"],
    }


def _remove_if_empty(path: Path) -> None:
    try:
        path.rmdir()
    except OSError:
        pass  # a finished bundle fills the directory


def reduce_datatree(
    datatree: Path,
    event_index: Path,
    output_dir: Path,
    expected_families: tuple[str, ...],
    *,
    crs: str,
    analysis,
    network_families: tuple[str, ...] = (),
    swmm_model: Path | None = None,
    analysis_config: Path | None = None,
    max_footprint_gb: float = 20,
    member: str | None = None,
    variant_table: Path | None = None,
) -> Path:
    """Write one bundle after validating source metadata and bounding write size.

    Each of ``expected_families`` is a datatree group label, and its peak depth is read through
    ``hhemt.comparison.surface_fields(analysis, key)``, where ``analysis`` supplies the system config and the analysis
    paths that reader needs. The label-to-adapter-key binding is derived from the adapter registry and recorded in
    the manifest as ``family_bindings``. A failed surface read stops the reduction.
    """
    if not expected_families or len(set(expected_families)) != len(expected_families):
        raise ValueError("expected_families must contain distinct family names")
    if len(set(network_families)) != len(network_families):
        raise ValueError("network_families must contain distinct family names")
    if not is_epsg_crs(crs):
        raise ValueError(f"--crs: expected EPSG:digits, got {crs!r}")
    if network_families and (swmm_model is None or not swmm_model.is_absolute()):
        raise ValueError("network_families requires --swmm-model with an absolute path")
    if (member is None) != (variant_table is None):
        raise ValueError("--member and --variant-table must be given together")
    if member is not None and (swmm_model is None or not swmm_model.is_absolute()):
        raise ValueError("--member requires --swmm-model with an absolute path")
    if not math.isfinite(max_footprint_gb) or max_footprint_gb < 0:
        raise ValueError("--max-footprint-gb must be finite and non-negative")
    root = zarr.open_group(str(datatree), mode="r")
    experiment, role = _source_identity(root, analysis_config)
    identity = None
    if member is not None:
        if role != RESOLUTION_ROLE:
            raise ValueError(f"--member: refused for role {role!r}; only the {RESOLUTION_ROLE} role carries members")
        if experiment != f"{MEMBER_PREFIX}{member}":
            raise ValueError(
                f"--member {member!r}: the tree's analysis_id is {experiment!r}, not {MEMBER_PREFIX}{member}"
            )
        identity = _member_identity(variant_table, member, swmm_model)
    bindings = _surface_bindings()
    for family in expected_families:
        if family not in bindings:
            raise ValueError(
                f"expected_families label {family!r} matches no surface family; the surface labels are "
                f"{sorted(bindings)}"
            )
    groups = {family: bindings[family][1] for family in expected_families}
    for group in groups.values():
        if group not in root:
            raise ValueError(f"{datatree}: missing group {group}")
    families = set(root.group_keys())
    if families != set(expected_families).union(network_families):
        raise ValueError(
            f"{datatree}: family set {sorted(families)} differs from "
            f"expected_families {expected_families} plus network_families {network_families}"
        )
    network_groups = _network_groups(root, network_families)
    network_bytes = sum(_array_bytes(array) for group in network_groups for _, array in root[group].arrays())
    if "tritonswmm" in network_families:
        flag_path = f"{_COUPLING_GROUP}/is_coupling_node"
        if flag_path not in root:
            raise ValueError(f"{datatree}: missing variable {flag_path}")
        network_bytes += _array_bytes(root[flag_path])
    with ExitStack() as stack:
        surfaces = _read_surfaces(analysis, datatree, root, bindings, groups, crs)
        first = next(surfaces)
        event_ids, y, x = first.event_ids, first.y, first.x
        depth_bytes = len(groups) * first.depth.nbytes
        estimate = (depth_bytes + network_bytes) / _GB
        print(
            f"Estimated footprint: {estimate:.6g} GB ({depth_bytes} depth bytes; {network_bytes} network bytes)",
            flush=True,
        )
        if estimate > max_footprint_gb:
            raise ValueError(f"estimated footprint {estimate:.6g} GB exceeds --max-footprint-gb {max_footprint_gb:g}")

        if network_families:
            summaries, elements = _network_data(stack, datatree, network_groups, network_families, event_ids)
            spacing = max(float(np.abs(np.diff(axis)).max(initial=0)) for axis in (x, y))
            geometry = _geometry_data(swmm_model, elements, summaries.get("/tritonswmm/swmm_node_hydro"), spacing)

        events = _read_events(event_ids, event_index)
        commit = subprocess.check_output(
            ["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "HEAD"], text=True
        ).strip()
        # A later family's refusal surfaces while its depth is being written; a directory this call made is then removed.
        if not output_dir.exists():
            stack.callback(_remove_if_empty, output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output_dir) as temporary:
            staged = Path(temporary)
            counts = _write_depth(staged / DEPTH_FILE, first, surfaces, tuple(groups), len(events), crs)
            events.to_csv(staged / EVENTS_FILE, index=False)
            manifest = {
                "datatree": str(datatree),
                "experiment": experiment,
                "driver_role": role,
                "groups": dict.fromkeys(groups.values(), [_SOURCE_DEPTH]),
                "family_bindings": {family: bindings[family][0] for family in groups},
                "grid": {"y": y.tolist(), "x": x.tolist(), "crs": crs},
                "event_ids": event_ids.tolist(),
                "script_commit": commit,
                "nonfinite_counts": counts,
                "sha256": {name: file_digest(staged / name) for name in (DEPTH_FILE, EVENTS_FILE)},
            }
            if identity is not None:
                manifest.update(identity)
            if network_families:
                _write_network(staged / NETWORK_FILE, summaries, geometry)
                manifest["sha256"][NETWORK_FILE] = file_digest(staged / NETWORK_FILE)
                manifest["network"] = {
                    "families": list(network_families),
                    "groups": {
                        group: list(dataset.variables)
                        for group, dataset in summaries.items()
                        if group != "/tritonswmm/swmm_node_coupling"
                    },
                    "link_count": len(elements["link_id"]),
                    "node_count": len(elements["node_id"]),
                    "subcatchment_count": len(elements.get("subcatchment_id", ())),
                    "swmm_model": str(swmm_model),
                    "swmm_model_sha256": file_digest(swmm_model),
                }
            (staged / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            for name in (*manifest["sha256"], MANIFEST_FILE):
                (staged / name).replace(output_dir / name)
            if not network_families:
                (output_dir / NETWORK_FILE).unlink(missing_ok=True)
    return output_dir


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datatree", type=Path, required=True)
    parser.add_argument("--event-index", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-families", nargs="+", required=True)
    parser.add_argument("--crs", required=True, help="project CRS in EPSG:digits form")
    parser.add_argument("--network-families", nargs="*", default=())
    parser.add_argument("--swmm-model", type=Path)
    parser.add_argument("--analysis-config", type=Path)
    parser.add_argument(
        "--system-config",
        type=Path,
        required=True,
        help="the source analysis's hhemt system YAML; its prepared grid is the grid every surface is read on",
    )
    parser.add_argument("--max-footprint-gb", type=float, default=20)
    parser.add_argument("--member", help="resolution member key; requires --variant-table")
    parser.add_argument("--variant-table", type=Path, help="the campaign's variant_table.csv; requires --member")
    args = parser.parse_args(argv)
    try:
        reduce_datatree(
            args.datatree,
            args.event_index,
            args.output_dir,
            tuple(args.expected_families),
            crs=args.crs,
            analysis=_surface_analysis(args.datatree, args.system_config),
            network_families=tuple(args.network_families),
            swmm_model=args.swmm_model,
            analysis_config=args.analysis_config,
            max_footprint_gb=args.max_footprint_gb,
            member=args.member,
            variant_table=args.variant_table,
        )
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
