"""Q1 bottleneck metrics from the full local tree and the bundle (DR-26): head difference and duration proxy.

The raw layout read here is {family}/swmm_node/timeseries in one of DR-46's two layouts. Shared-axis (the real
trees): elapsed_s on (elapsed_s,), head on (event_iloc or event_id, node_id, elapsed_s), padding read from head.
Per-event: elapsed_s on (event_id, T) with trailing non-finite padding, head on (event_id, node_id, T). Head is
in metres. head_layout_problem states every layout condition (T51) and nothing else decides them.
"""

import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import xarray as xr
import zarr

from . import raw_tree
from .bootstrap import EventRecord, MemoryEnvelope, VenueDecisionRequired, bootstrap_columns
from .bundle import MANIFEST_FILE, NetworkBundle, file_digest, load_network
from .config import load_config
from .hazard import ContrastKey, FamilyHazard, Interval, return_period_axis
from .network import _RULES, Statistic

HEAD_UNITS = ("m", "meter", "metre", "meters", "metres")
_PRICED_ITEMSIZE = np.dtype("float64").itemsize
_BLOCK_LINKS = 64


def head_price(n_nodes: int, n_links: int, n_time: int) -> MemoryEnvelope:
    """One float64 event head plane (node, time) and the link difference buffer (link, time).

    The result array of events by links is not priced, as DR-26 states the price.
    """
    return MemoryEnvelope(n_nodes * n_time * _PRICED_ITEMSIZE, 0, n_links * n_time * _PRICED_ITEMSIZE)


def _group_path(family: str) -> str:
    return f"{family}/{raw_tree.TIMESERIES_GROUP}"


# T51's conditions, by row. head_layout_problem names the row and its condition in every reason.
CONDITIONS = {
    1: "the group and the arrays head, node_id, event_id and elapsed_s exist",
    2: "elapsed_s is on (elapsed_s,) for the shared-axis layout or on (event_id, T) for the per-event layout",
    3: "head's dimensions match the layout",
    4: "where the event dimension is event_iloc, the array event_iloc exists",
    5: "event_id, node_id and event_iloc are each on their own dimension",
    6: "the sizes of head, event_id, event_iloc, node_id and elapsed_s agree",
    7: "head has a float dtype",
    8: "event_id has a string dtype",
    9: "event_iloc equals 0, 1, ..., n-1 in order",
    10: "event_id has no duplicate",
    11: "node_id has no duplicate",
    12: "shared-axis elapsed_s is numeric, finite and strictly increasing",
    13: "per-event elapsed_s is float with trailing non-finite padding, a valid step and valid steps never decreasing",
    14: "head units, where recorded, are metres",
    15: "shared-axis: every step of every event is finite at every node or non-finite at every node",
    16: "shared-axis: each event's all-finite steps are a non-empty leading run",
    17: "event_id order equals the bound bundle's events.csv",
    18: "node_id covers every link_from and link_to of the bound bundle's geometry",
}
_SHARED, _PER_EVENT = "shared-axis", "per-event"


def _reason(family: str, row: int, detail: str) -> str:
    return f"{family}: T51 row {row} ({CONDITIONS[row]}): {detail}"


def _strings(array: zarr.Array) -> np.ndarray:
    return np.asarray(array[:]).astype(str)


def head_layout_problem(tree: str | Path, family: str) -> str | None:
    """None when the family's swmm_node/timeseries meets T51 rows 1 to 16, else the first failing row's reason.

    The group is never opened as one dataset. Rows 1 to 8 and 14 read zarr metadata alone, rows 9 to 13 the
    small id and time arrays, rows 15 and 16 head one event plane at a time.
    """
    return _layout_problem(tree, family, None)


def _layout_problem(tree: str | Path, family: str, before_planes) -> str | None:
    """head_layout_problem; before_planes(head.shape), if given, runs after rows 1 to 14 and before any plane read."""
    root = zarr.open_group(str(tree), mode="r", use_consolidated=False)
    path = _group_path(family)
    group = root[path] if path in root else None
    if not isinstance(group, zarr.Group):
        return _reason(family, 1, f"group {path} is absent")
    for name in raw_tree.HEAD_ARRAYS:
        if not isinstance(group.get(name), zarr.Array):
            return _reason(family, 1, f"array {path}/{name} is absent")
    head, elapsed, event_id, node_id = (group[name] for name in ("head", "elapsed_s", "event_id", "node_id"))
    elapsed_dims = raw_tree.array_dimensions(elapsed)
    if elapsed_dims == ("elapsed_s",):
        layout, event_dim, time_dim = _SHARED, None, "elapsed_s"
    elif len(elapsed_dims) == 2 and elapsed_dims[0] == "event_id":
        layout, event_dim, time_dim = _PER_EVENT, "event_id", elapsed_dims[1]
    else:
        return _reason(family, 2, f"elapsed_s is on dimensions {elapsed_dims}")
    head_dims = raw_tree.array_dimensions(head)
    if layout == _SHARED:
        event_dim = head_dims[0] if head_dims[:1] in (("event_iloc",), ("event_id",)) else None
        expected = (event_dim, "node_id", "elapsed_s")
    else:
        expected = ("event_id", "node_id", time_dim)
    if event_dim is None or head_dims != expected:
        return _reason(family, 3, f"the {layout} layout needs head on {expected}, found {head_dims}")
    iloc = group.get("event_iloc")
    if event_dim == "event_iloc" and not isinstance(iloc, zarr.Array):
        return _reason(family, 4, f"array {path}/event_iloc is absent")
    for array, name, dims in (
        (event_id, "event_id", (event_dim,)),
        (node_id, "node_id", ("node_id",)),
        *(((iloc, "event_iloc", ("event_iloc",)),) if event_dim == "event_iloc" else ()),
    ):
        if raw_tree.array_dimensions(array) != dims:
            return _reason(family, 5, f"{name} is on {raw_tree.array_dimensions(array)}, expected {dims}")
    n_events, n_nodes, n_time = head.shape
    if event_id.shape != (n_events,):
        return _reason(family, 6, f"event_id has shape {event_id.shape} but head holds {n_events} events")
    if event_dim == "event_iloc" and iloc.shape != (n_events,):
        return _reason(family, 6, f"event_iloc has shape {iloc.shape} but head holds {n_events} events")
    if node_id.shape != (n_nodes,):
        return _reason(family, 6, f"node_id has shape {node_id.shape} but head holds {n_nodes} nodes")
    expected_shape = (n_time,) if layout == _SHARED else (n_events, n_time)
    if elapsed.shape != expected_shape:
        return _reason(family, 6, f"elapsed_s has shape {elapsed.shape}, expected {expected_shape}")
    if head.dtype.kind != "f":
        return _reason(family, 7, f"head has dtype {head.dtype}, expected a float dtype")
    if event_id.dtype.kind not in "USOT":
        return _reason(family, 8, f"event_id has dtype {event_id.dtype}, expected a string dtype")
    if event_dim == "event_iloc" and not np.array_equal(np.asarray(iloc[:]), np.arange(n_events)):
        return _reason(family, 9, "event_iloc is not 0, 1, ..., n-1 in order")
    events = _strings(event_id)
    if len(set(events)) != len(events):
        return _reason(family, 10, "event_id has a duplicate")
    if len(set(_strings(node_id))) != n_nodes:
        return _reason(family, 11, "node_id has a duplicate")
    times = np.asarray(elapsed[:])
    if layout == _SHARED:
        if times.dtype.kind not in "iuf" or not np.isfinite(times).all() or (np.diff(times) <= 0).any():
            return _reason(family, 12, f"elapsed_s ({times.dtype}) is not finite and strictly increasing numbers")
    else:
        if times.dtype.kind != "f":
            return _reason(family, 13, f"elapsed_s has dtype {times.dtype}, expected a float dtype")
        valid = np.isfinite(times)
        if not valid.any():
            return _reason(family, 13, "elapsed_s marks every time step as padding")
        if (np.diff(valid.astype(np.int8), axis=1) > 0).any():
            return _reason(family, 13, "elapsed_s padding is not trailing")
        if (np.diff(times, axis=1)[valid[:, 1:] & valid[:, :-1]] < 0).any():
            return _reason(family, 13, "elapsed_s decreases over valid time steps")
    if (units := head.attrs.get("units")) is not None and str(units).lower() not in HEAD_UNITS:
        return _reason(family, 14, f"head units {units!r} are not metres")
    if layout == _PER_EVENT:
        return None
    if before_planes is not None:
        before_planes(head.shape)
    mixed = no_run = None
    for event in range(n_events):
        finite = np.isfinite(np.asarray(head[event]))
        whole = finite.all(axis=0)
        if mixed is None and (finite.any(axis=0) & ~whole).any():
            mixed = events[event]
        run = int(whole.sum())
        if no_run is None and (run == 0 or not whole[:run].all()):
            no_run = events[event]
    if mixed is not None:
        return _reason(family, 15, f"event {mixed!r} has a step finite at some nodes and non-finite at others")
    if no_run is not None:
        return _reason(family, 16, f"event {no_run!r} has no finite step or its finite steps are not a leading run")
    return None


def _bundle_problem(tree: str | Path, family: str, row: int, event_ids: np.ndarray, link_ends: set[str]) -> str | None:
    group = zarr.open_group(str(tree), mode="r", use_consolidated=False)[_group_path(family)]
    if row == 17:
        if not np.array_equal(_strings(group["event_id"]), event_ids):
            return _reason(family, 17, "the order differs from the bundle's events.csv")
    elif missing := sorted(link_ends - set(_strings(group["node_id"]))):
        return _reason(family, 18, f"node_id lacks {len(missing)} link end nodes, first {missing[0]!r}")
    return None


def check_heads(receipt: str | Path, tree: str | Path, *, config: str | Path) -> str:
    """Decide head_difference for the combined receipt and record it; an absent array is unavailable, not an error.

    config is the combined project file and the only source of the expected values. It is refused, writing
    nothing, unless its bundle's MANIFEST.json digest equals the receipt's manifest_sha256. The expected event
    order is that bundle's events.csv order; the link ends are every link_from and link_to of its geometry.
    Both of DR-46's layouts are read through head_layout_problem (T51 rows 1 to 16), then rows 17 and 18.
    """
    data = raw_tree.check_receipt(receipt, tree)
    if data["role"] != "combined":
        raise ValueError(f"{receipt}: --check-heads reads the combined role, not {data['role']!r}")
    project = load_config(config)
    manifest_sha256 = file_digest(project.bundle_dir / MANIFEST_FILE)
    if manifest_sha256 != data["manifest_sha256"]:
        raise ValueError(
            f"{config}: bundle {MANIFEST_FILE} digest {manifest_sha256} differs from the receipt's"
            f" manifest_sha256 {data['manifest_sha256']}"
        )
    with load_network(project) as network:
        event_ids = network.events["event_id"].to_numpy().astype(str)
        geometry = network.geometry
        link_ends = {*geometry["link_from"].to_numpy().astype(str), *geometry["link_to"].to_numpy().astype(str)}
    problem = next(
        filter(None, (head_layout_problem(tree, family) for family in raw_tree.HEAD_FAMILIES)),
        None,
    ) or next(
        filter(
            None,
            (
                _bundle_problem(tree, family, row, event_ids, link_ends)
                for row in (17, 18)
                for family in raw_tree.HEAD_FAMILIES
            ),
        ),
        None,
    )
    value = raw_tree.AVAILABLE if problem is None else f"{raw_tree.UNAVAILABLE_PREFIX} {' '.join(problem.split())}"
    raw_tree.record_head_difference(receipt, value)
    return value


def head_event_ids(tree: str | Path, family: str) -> np.ndarray:
    """The event_id order of a family's head arrays, which head_difference returns its rows in."""
    return _strings(zarr.open_group(str(tree), mode="r", use_consolidated=False)[_group_path(family)]["event_id"])


def head_difference(
    tree: str | Path,
    receipt: str | Path,
    family: str,
    link_from: Sequence[str],
    link_to: Sequence[str],
    *,
    memory_budget_bytes: int,
) -> np.ndarray:
    """Per event and link, the largest head at link_from minus head at link_to over valid steps (signed).

    Returns an (event, link) float64 array in the tree's event_id order; NaN where an event has no valid
    paired step. Padding never takes part and is never zero-filled. A step is valid in the per-event layout
    when its elapsed_s is finite, and in the shared-axis layout when it is in the event's leading run of steps
    finite at every node.
    """
    data = raw_tree.check_receipt(receipt, tree, digest=True)
    if data.get("head_difference") != raw_tree.AVAILABLE:
        raise ValueError(f"{receipt}: head_difference reads {data.get('head_difference')!r}, not available")
    return head_difference_from_tree(tree, family, link_from, link_to, memory_budget_bytes=memory_budget_bytes)


def head_difference_from_tree(
    tree: str | Path,
    family: str,
    link_from: Sequence[str],
    link_to: Sequence[str],
    *,
    memory_budget_bytes: int,
) -> np.ndarray:
    """head_difference from the family check onward, for a caller that has already bound the tree (DR-62).

    The combined role binds its tree by a receipt and calls this through head_difference; a resolution member
    is bound by the readiness record's head digests and calls it through resolution_store.member_head_difference.
    This function checks no receipt and no digest: the caller owns the identity of the tree.
    """
    if family not in raw_tree.HEAD_FAMILIES or len(link_from) != len(link_to):
        raise ValueError(f"family {family!r} or link ends are invalid: expected one of {raw_tree.HEAD_FAMILIES}")

    def price(shape):
        envelope = head_price(shape[1], len(link_from), shape[2])
        if envelope.total > memory_budget_bytes:
            raise VenueDecisionRequired(envelope, memory_budget_bytes)

    if (problem := _layout_problem(tree, family, price)) is not None:
        raise ValueError(f"{tree}: {problem}")
    group = zarr.open_group(str(tree), mode="r", use_consolidated=False)[_group_path(family)]
    head, elapsed = group["head"], group["elapsed_s"]
    shared = elapsed.ndim == 1
    times = np.asarray(elapsed[:])
    position = {node: index for index, node in enumerate(_strings(group["node_id"]))}
    ends = [np.asarray(link_from, dtype=str), np.asarray(link_to, dtype=str)]
    if missing := sorted({*ends[0], *ends[1]} - position.keys()):
        raise ValueError(f"{tree}: {family} node_id lacks link end node {missing[0]!r} ({len(missing)} missing)")
    first, second = (np.array([position[node] for node in end], dtype=np.intp) for end in ends)
    n_events, n_nodes, n_time = head.shape
    envelope = head_price(n_nodes, len(first), n_time)
    if envelope.total > memory_budget_bytes:
        raise VenueDecisionRequired(envelope, memory_budget_bytes)
    buffer = np.empty((len(first), n_time), dtype=np.float64)
    result = np.full((n_events, len(first)), np.nan)
    for event in range(n_events):
        plane = np.asarray(head[event], dtype=np.float64)
        if shared:
            valid = np.arange(n_time) < int(np.isfinite(plane).all(axis=0).sum())
        else:
            valid = np.isfinite(times[event])
        if not valid.any():
            continue
        np.take(plane, first, axis=0, out=buffer)
        for start in range(0, len(second), _BLOCK_LINKS):
            buffer[start : start + _BLOCK_LINKS] -= plane[second[start : start + _BLOCK_LINKS]]
        buffer[~np.isfinite(buffer)] = -np.inf
        buffer[:, ~valid] = -np.inf
        largest = buffer.max(axis=1)
        result[event] = np.where(np.isneginf(largest), np.nan, largest)
    return result


def head_difference_frequency(
    project: str,
    record: EventRecord,
    tight: np.ndarray,
    loose: np.ndarray,
    *,
    targets: Sequence[float],
    seed: int,
    n_samples: int,
    ci_alpha: float,
) -> tuple[dict[str, FamilyHazard], dict[ContrastKey, Interval]]:
    """Frequency of the per-link head difference, with the plain tight minus loose difference (no threshold).

    tight and loose are (event, link) arrays in record's event order. A link with any NaN event is outside the
    analysis domain and its point and bounds are NaN, as for any column of bootstrap_columns.
    """
    families = raw_tree.HEAD_FAMILIES
    return bootstrap_columns(
        dict(zip(families, (tight, loose), strict=True)),
        record,
        contrasts=[((project, families[0]), (project, families[1]))],
        targets=targets,
        seed=seed,
        n_samples=n_samples,
        ci_alpha=ci_alpha,
    )


def _group_values(group: xr.Dataset, kind: str, variable: str) -> np.ndarray:
    values = group[variable].to_numpy().astype(np.float64)
    if _RULES[Statistic(kind, variable)].absent == "zero":
        values[np.isnan(values)] = 0
    return values


def duration_proxy(network: NetworkBundle, family: str) -> np.ndarray:
    """(event, link) array: 1 where hours_full_both_ends > 0, the link_from node's hours_surcharged > 0 and the
    link_to node's hours_surcharged = 0, else 0; NaN where a value is absent after network.py's absent-row rule.
    """
    groups = {kind: network.groups.get(f"/{family}/swmm_{kind}") for kind in ("link", "node")}
    if any(group is None for group in groups.values()):
        raise ValueError(f"{network.path}: {family} lacks its swmm_link or swmm_node group")
    link_ids = groups["link"]["link_id"].to_numpy().astype(str)
    nodes = {node: index for index, node in enumerate(groups["node"]["node_id"].to_numpy().astype(str))}
    geometry = network.geometry
    ends = dict(
        zip(
            geometry["link_id"].to_numpy().astype(str),
            zip(geometry["link_from"].to_numpy().astype(str), geometry["link_to"].to_numpy().astype(str), strict=True),
            strict=True,
        )
    )
    full = _group_values(groups["link"], "link", "hours_full_both_ends")
    surcharged = _group_values(groups["node"], "node", "hours_surcharged")
    n_events = full.shape[0]
    upstream = np.full((n_events, len(link_ids)), np.nan)
    downstream = np.full((n_events, len(link_ids)), np.nan)
    for column, link in enumerate(link_ids):
        if link in ends and ends[link][0] in nodes and ends[link][1] in nodes:
            upstream[:, column] = surcharged[:, nodes[ends[link][0]]]
            downstream[:, column] = surcharged[:, nodes[ends[link][1]]]
    proxy = ((full > 0) & (upstream > 0) & (downstream == 0)).astype(np.float64)
    proxy[~(np.isfinite(full) & np.isfinite(upstream) & np.isfinite(downstream))] = np.nan
    return proxy


def proxy_minimum_return_period(proxy: np.ndarray, n_years: int) -> np.ndarray:
    """Per link, the return period of the least severe event for which the proxy holds, +inf when none does.

    This is the landed minimum-exceedance formula, return_period_axis(n, n_years)[n - k]. A link with any NaN
    event is NaN.
    """
    n_events = proxy.shape[0]
    count = np.nansum(proxy, axis=0).astype(np.intp)
    axis = np.append(return_period_axis(n_events, n_years), np.inf)
    result = axis[n_events - count]
    result[np.isnan(proxy).any(axis=0)] = np.nan
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-heads", nargs=2, required=True, metavar=("RECEIPT", "TREE"))
    parser.add_argument("--config", required=True, metavar="CONFIG", help="the combined project file (required)")
    args = parser.parse_args(argv)
    try:
        receipt, tree = args.check_heads
        print(f"{receipt}: head_difference: {check_heads(receipt, tree, config=args.config)}")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
