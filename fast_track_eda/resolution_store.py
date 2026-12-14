"""Read the SWMM-resolution store, decide its readiness and verify a committed readiness record (DR-40, DR-41, DR-46).

The store is one campaign directory, ``{store}/members/member_{id}/analysis_datatree.zarr`` per member. Every
check reads zarr metadata and small id and axis arrays, never a payload; the one array read in bulk is the head
plane that ``bottleneck.head_layout_problem`` reads for row R-c, one event at a time.

Rows of table T43 are decided here per member, and each outcome is ``"pass"`` or the reason it fails:

R-a  the depth group over the events CSV's event ids, one grid across members, the root identity and producer
     witnesses, and the member's .inp digest where its model is supplied;
R-b  the tritonswmm network summaries: the eight DR-25 statistics, T8 fates, element and event axes;
R-c  per family, ``bottleneck.head_layout_problem`` returns None (it decides the head metric and never gates);
R-d  the tritonswmm coupling exchange summaries and the member's coupling mask;
R-e  the swmm_only family with the R-b fields, the same events and the same element ids.

Full delivery is rows R-a, R-b, R-d and R-e passing for every declared member. Anything less is interim, and the
record lists what is missing. A duplicate member, or a root analysis_id that does not agree with its folder
name member_{id} (the diagnostic form included), is refused outright.
Row R-f (the cross-experiment bundles) concerns the notebook, not a member, and is not decided here.
"""

import argparse
import json
import re
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd
import zarr

from . import bottleneck
from .bundle import MANIFEST_FILE, file_digest, load_bundle, load_network
from .config import MEMBER_PREFIX, load_config
from .network import _RULES, Statistic
from .products import FULL_DELIVERY, INTERIM_LABEL, Q1_STATISTICS
from .raw_tree import array_digest, array_dimensions, head_array_paths

# The experiment the readiness record pins; a member's own analysis_id is member_{id} and is recorded per entry.
ANALYSIS_ID = "norfolk_observed_event_swmm_resolution_v0_3_0"
FAMILIES = ("tritonswmm", "swmm_only")
ROWS = ("R-a", "R-b", "R-c", "R-d", "R-e")
# Rows full delivery requires; R-c decides the head metric and the duration proxy stands in when it fails.
GATING_ROWS = ("R-a", "R-b", "R-d", "R-e")
PASS = "pass"
MISSING = "missing:"
INTERIM = "interim"
TREE = "analysis_datatree.zarr"
# The exchange summaries of R-d: both directions and net (volumes in m3), and the peaks of DR-25.
EXCHANGE_VARIABLES = (
    "coupling_exchange_volume_to_surface",
    "coupling_exchange_volume_to_network",
    "coupling_exchange_volume_net",
    "coupling_exchange_peak_to_surface",
    "coupling_exchange_peak_to_network",
)
_DEPTH = "tritonswmm/surface/summary"
_COUPLING = "tritonswmm/swmm_node/timeseries"
_ELEMENT_KINDS = {"link_id": "link", "node_id": "node", "subcatchment_id": "subcatchment"}
_IDENTITY = ("hhemt_producing_sha", "hhemt_producing_version")
# The groups whose per-event producer stamps must agree with the root's.
_STAMPED = (_DEPTH, "tritonswmm/swmm_node/summary", "swmm_only/swmm_node/summary")
_COMMIT = re.compile(r"[0-9a-f]{7,40}")


def _strings(array) -> np.ndarray:
    return np.asarray(array[:]).astype(str)


def _array(group, name):
    """The named array of a group, or None; a group that is itself absent gives None."""
    if group is None:
        return None
    member = group.get(name)
    return member if isinstance(member, zarr.Array) else None


def _group(root, path):
    member = root[path] if path in root else None
    return member if isinstance(member, zarr.Group) else None


def _floats(array) -> bool:
    return array.dtype.kind == "f"


# --- the declared cohort and the events ----------------------------------------------------------------


def declared_cohort(variant_table: str | Path) -> list[dict]:
    """The rows of variant_table.csv with in_sweep true, in table order, as {member_id, output_sha256}."""
    table = pd.read_csv(variant_table, dtype=str, keep_default_na=False)
    if missing := [name for name in ("member_id", "in_sweep", "output_sha256") if name not in table.columns]:
        raise ValueError(f"{variant_table}: missing columns {missing}")
    if duplicated := table["member_id"][table["member_id"].duplicated()].tolist():
        raise ValueError(f"{variant_table}: duplicate rows for member {duplicated[0]!r}")
    invalid = table[~table["in_sweep"].isin(("true", "false"))]
    if not invalid.empty:
        raise ValueError(f"{variant_table}: in_sweep of member {invalid['member_id'].iloc[0]!r} is not true or false")
    declared = table[table["in_sweep"] == "true"]
    if declared.empty:
        raise ValueError(f"{variant_table}: no row has in_sweep true")
    return [{"member_id": row.member_id, "output_sha256": row.output_sha256} for row in declared.itertuples()]


def _event_ids(events: str | Path) -> list[str]:
    table = pd.read_csv(events, dtype=str, keep_default_na=False)
    if "event_id" not in table.columns:
        raise ValueError(f"{events}: no event_id column")
    ids = table["event_id"].tolist()
    if not ids or len(set(ids)) != len(ids) or "" in ids:
        raise ValueError(f"{events}: event_id must hold one distinct, non-empty id per event")
    return ids


# --- the store layout ------------------------------------------------------------------------------------


def _member_trees(store: Path) -> dict[str, tuple[Path, str]]:
    """Every member directory that holds a tree, as {member id: (tree, root analysis_id)} (DR-52, OI-11 C).

    A member is keyed on both its folder name ``member_{id}`` and its root analysis_id, which the campaign
    writes as ``member_{id}``, and is refused unless the two agree. A root with no analysis_id, one that names
    another member, and the diagnostic form (the experiment name, with a member_id attribute) are refused.
    """
    found: dict[str, list[Path]] = {}
    for directory in sorted((store / "members").glob(f"{MEMBER_PREFIX}*")):
        tree = directory / TREE
        if not tree.is_dir():
            continue  # written when the member consolidates: not yet a member
        root = zarr.open_group(str(tree), mode="r", use_consolidated=False)
        analysis = root.attrs.get("analysis_id")
        if not isinstance(analysis, str) or not analysis:
            raise ValueError(f"{tree}: the root records no analysis_id")
        found.setdefault(analysis, []).append(directory)
    trees = {}
    for analysis, directories in found.items():
        if len(directories) > 1:
            names = ", ".join(directory.name for directory in directories)
            raise ValueError(f"{store}: duplicate member {analysis[len(MEMBER_PREFIX) :]!r} in {names}")
        directory = directories[0]
        if directory.name != analysis:
            form = " (the diagnostic form, which is no longer admitted)" if analysis == ANALYSIS_ID else ""
            raise ValueError(
                f"{directory}: the root analysis_id {analysis!r}{form} does not agree with the folder name "
                f"{directory.name!r}; both must read {MEMBER_PREFIX}{{id}}"
            )
        trees[analysis.removeprefix(MEMBER_PREFIX)] = (directory / TREE, analysis)
    return trees


# --- the rows ------------------------------------------------------------------------------------------


def _witness_problem(root) -> str | None:
    for name in _IDENTITY:
        value = root.attrs.get(name)
        if isinstance(value, str) and value:
            continue
        if root.attrs.get(f"{name}_divergent") is not None:
            return f"the root stamp {name} is divergent: a member store carries one producing stamp, not several"
        return f"the root attribute {name} is absent or not one string"
    for path in _STAMPED:
        group = _group(root, path)
        for name in _IDENTITY:
            if (array := _array(group, name)) is not None and set(_strings(array)) != {root.attrs[name]}:
                return f"{path}/{name} holds {sorted(set(_strings(array)))!r}, not the root's {root.attrs[name]!r}"
    return None


def _crs(root) -> str | None:
    """The CRS the depth group records, read as reduce.py reads it; None when it records none."""
    group = _group(root, _DEPTH)
    array = _array(group, "max_flood_depth")
    mapping = _array(group, str(array.attrs.get("grid_mapping", "spatial_ref"))) if array is not None else None
    if mapping is not None:
        for key in ("spatial_ref", "crs_wkt", "epsg_code"):
            if mapping.attrs.get(key):
                return str(mapping.attrs[key])
    for attrs in (array.attrs, group.attrs, root["tritonswmm/surface"].attrs, root["tritonswmm"].attrs, root.attrs):
        if attrs.get("crs"):
            return str(attrs["crs"])
    return None


def _depth(root, events: set[str]):
    """(problem, event ids in the depth group's order, grid) for the depth group of R-a."""
    group = _group(root, _DEPTH)
    depth, event = _array(group, "max_flood_depth"), _array(group, "event_id")
    if depth is None or event is None:
        return f"{_DEPTH} lacks max_flood_depth or event_id", None, None
    if event.ndim != 1:
        return f"{_DEPTH}/event_id is not one-dimensional", None, None
    event_dims = array_dimensions(event)
    if array_dimensions(depth) != (*event_dims, "y", "x") or not _floats(depth):
        return f"{_DEPTH}/max_flood_depth is not a float array on (event, y, x)", None, None
    axes = []
    for name, size in (("y", depth.shape[1]), ("x", depth.shape[2])):
        axis = _array(group, name)
        if axis is None or axis.shape != (size,):
            return f"{_DEPTH}/{name} is absent or does not match max_flood_depth", None, None
        axes.append(np.asarray(axis[:]))
    ids = _strings(event)
    if len(set(ids)) != len(ids) or event.shape != (depth.shape[0],):
        return f"{_DEPTH}/event_id has duplicates or does not match max_flood_depth", None, None
    if set(ids) != events:
        absent, extra = sorted(events - set(ids)), sorted(set(ids) - events)
        detail = f"lacks {len(absent)} (first {absent[0]!r})" if absent else f"holds {len(extra)} others"
        return f"the depth event_ids differ from the events CSV's {len(events)}: {detail}", None, None
    return None, ids, (axes[0], axes[1], _crs(root))


def _summary_groups(root, family: str) -> list[str]:
    """The network summary groups reduce.py reads for a family, in its order."""
    return [
        name
        for name in sorted(root[family].group_keys())
        if name not in {"triton", "performance", "surface", "mesh"} and f"{family}/{name}/summary" in root
    ]


def _elements(root, family: str) -> dict[str, np.ndarray]:
    return {
        ids: _strings(array)
        for name in ("swmm_link", "swmm_node")
        if (group := _group(root, f"{family}/{name}/summary")) is not None
        for ids in _ELEMENT_KINDS
        if (array := _array(group, ids)) is not None
    }


def _network_problem(root, family: str, depth_events: np.ndarray) -> str | None:
    """The first problem in a family's network summaries under R-b and R-e, else None."""
    names = _summary_groups(root, family)
    for required in ("swmm_link", "swmm_node"):
        if required not in names:
            return f"{family}/{required}/summary is absent"
    for name in names:
        path = f"{family}/{name}/summary"
        group = root[path]
        event = _array(group, "event_id")
        if event is None or event.ndim != 1:
            return f"{path}/event_id is absent or not one-dimensional"
        if not np.array_equal(_strings(event), depth_events):
            return f"{path}/event_id differs from the depth group's event_ids or their order"
        (event_dim,) = array_dimensions(event)
        for variable, array in group.arrays():
            dims = array_dimensions(array)
            if len(dims) != 2 or dims[0] != event_dim or dims[1] not in _ELEMENT_KINDS:
                continue
            kind = "node_hydro" if name == "swmm_node_hydro" and dims[1] == "node_id" else _ELEMENT_KINDS[dims[1]]
            rule = _RULES.get(Statistic(kind, variable))
            if rule is None:
                return f"{path}/{variable} has no fate in T8"
            if rule.fate != "excluded" and family not in rule.families:
                return f"T8 does not assign {path}/{variable} to {family}"
    for kind in ("link", "node"):
        group = root[f"{family}/swmm_{kind}/summary"]
        ids = _array(group, f"{kind}_id")
        if ids is None or ids.ndim != 1 or len(set(_strings(ids))) != ids.shape[0]:
            return f"{family}/swmm_{kind}/summary/{kind}_id is absent, not one-dimensional or not distinct"
        if not group.attrs.get("flow_units"):
            return f"{family}/swmm_{kind}/summary records no flow_units"
    for statistic in Q1_STATISTICS:
        group = root[f"{family}/swmm_{statistic.kind}/summary"]
        array = _array(group, statistic.variable)
        if array is None:
            return f"{family}/swmm_{statistic.kind}/summary lacks {statistic.variable}"
        event_dim = array_dimensions(group["event_id"])[0]
        if array_dimensions(array) != (event_dim, f"{statistic.kind}_id") or not _floats(array):
            return f"{family}/swmm_{statistic.kind}/summary/{statistic.variable} is not a float (event, element) array"
    return None


def _exchange_problem(root, depth_events: np.ndarray) -> str | None:
    """R-d: the five exchange summaries and the coupling mask, constant across events as reduce.py requires."""
    summary = _group(root, "tritonswmm/swmm_node/summary")
    if summary is None or _array(summary, "event_id") is None:
        return "tritonswmm/swmm_node/summary is absent or lacks event_id"
    for variable in EXCHANGE_VARIABLES:
        array = _array(summary, variable)
        event_dim = array_dimensions(summary["event_id"])[0]
        if array is None:
            return f"tritonswmm/swmm_node/summary lacks {variable}"
        if array_dimensions(array) != (event_dim, "node_id") or not _floats(array):
            return f"tritonswmm/swmm_node/summary/{variable} is not a float (event, node) array"
    series = _group(root, _COUPLING)
    flag, nodes, events = (_array(series, name) for name in ("is_coupling_node", "node_id", "event_id"))
    if flag is None or nodes is None or events is None:
        return f"{_COUPLING} lacks is_coupling_node, node_id or event_id"
    event_dim = array_dimensions(events)[0] if events.ndim == 1 else None
    if array_dimensions(flag) != (event_dim, "node_id"):
        return f"{_COUPLING}/is_coupling_node is not on (event, node)"
    if not np.array_equal(_strings(events), depth_events):
        return f"{_COUPLING}/event_id differs from the depth group's event_ids or their order"
    if not np.array_equal(_strings(nodes), _strings(summary["node_id"])):
        return f"{_COUPLING}/node_id differs from the network summary's node_id"
    values = np.asarray(flag[:])
    varying = np.argwhere(values != values[0])
    if varying.size:
        return f"{_COUPLING}/is_coupling_node varies for node {_strings(nodes)[varying[0][1]]!r} across events"
    return None


def _element_problem(root) -> str | None:
    """R-e beyond R-b: the swmm_only family holds the same element ids as tritonswmm."""
    tight, loose = _elements(root, "tritonswmm"), _elements(root, "swmm_only")
    for ids in ("link_id", "node_id"):
        if not np.array_equal(tight.get(ids, []), loose.get(ids, [])):
            return f"swmm_only {ids} differs from tritonswmm's"
    return None


def _evaluate(member: str, tree: Path, events: set[str], models: Mapping[str, Path], output_sha256: str):
    """One member's row outcomes and its grid; rows R-b to R-e that need a missing family say so."""
    root = zarr.open_group(str(tree), mode="r", use_consolidated=False)
    families = set(root.group_keys())
    present = [family for family in FAMILIES if family in families]
    rows: dict = dict.fromkeys(("R-a", "R-b", "R-d", "R-e"), PASS)
    rows["R-c"] = {}
    absent = {family: f"{MISSING} the {family} family is absent" for family in FAMILIES if family not in families}
    grid, depth_events = None, None
    if "tritonswmm" not in families:
        rows["R-a"] = rows["R-b"] = rows["R-d"] = absent["tritonswmm"]
    else:
        problem, depth_events, grid = _depth(root, events)
        if problem is None and (unexpected := sorted(families - set(FAMILIES))):
            problem = f"the root holds {unexpected[0]!r}, a family reduce.py refuses"
        problem = problem or _witness_problem(root)
        if problem is None and member in models and file_digest(models[member]) != output_sha256:
            problem = f"the sha256 of {models[member]} differs from the variant row's output_sha256"
        rows["R-a"] = problem or PASS
        if depth_events is not None:
            for row, check in (
                ("R-b", lambda: _network_problem(root, "tritonswmm", depth_events)),
                ("R-d", lambda: _exchange_problem(root, depth_events)),
            ):
                rows[row] = check() or PASS
    if "swmm_only" not in families:
        rows["R-e"] = absent["swmm_only"]
    elif depth_events is not None:
        rows["R-e"] = (
            _network_problem(root, "swmm_only", depth_events)
            or (_element_problem(root) if "tritonswmm" in families else None)
            or PASS
        )
    else:
        rows["R-e"] = "not decided: the depth group of R-a did not read"
    for family in FAMILIES:
        if family not in families:
            rows["R-c"][family] = absent[family]
        else:
            rows["R-c"][family] = bottleneck.head_layout_problem(tree, family) or PASS
    return rows, grid, present


# --- readiness -----------------------------------------------------------------------------------------


def readiness(
    store: str | Path,
    variant_table: str | Path,
    declared_commit: str,
    events: str | Path,
    *,
    manifests: str | Path | None = None,
    models: Mapping[str, str | Path] | None = None,
) -> dict:
    """Evaluate every row of T43 for every member of the declared cohort and return the readiness record.

    The cohort is the variant table's in_sweep rows; ``declared_commit`` is the campaign commit it was taken
    at and is recorded, not checked. ``events`` is the bundle-format events CSV whose event ids every member
    must hold. The record pins the variant table's and the events CSV's sha256 and lists, per present member,
    its member_id, output_sha256, the outcome of each row and, when ``manifests`` is given, the sha256 of the
    tracked ``{member}/MANIFEST.json`` copy. ``models`` maps a member to its .inp, whose digest R-a compares
    with the variant row's output_sha256; a member without one is checked at reduction, which refuses a model
    that differs.
    """
    store = Path(store)
    if not store.is_dir():
        raise ValueError(f"{store}: not a directory")
    if not _COMMIT.fullmatch(declared_commit):
        raise ValueError(f"declared commit {declared_commit!r} is not a lowercase hexadecimal sha")
    cohort = declared_cohort(variant_table)
    event_ids = _event_ids(events)
    trees = _member_trees(store)
    models = {member: Path(path) for member, path in (models or {}).items()}
    members, missing, grids = [], [], {}
    for declared in cohort:
        member = declared["member_id"]
        if member not in trees:
            missing.append(member)
            continue
        rows, grid, present = _evaluate(member, trees[member][0], set(event_ids), models, declared["output_sha256"])
        if grid is not None:
            grids[member] = grid
        for family in FAMILIES:
            if family not in present:
                missing.append(f"{member}:{family}")
        entry = {
            "member_id": member,
            "analysis_id": trees[member][1],
            "output_sha256": declared["output_sha256"],
            "manifest_sha256": None,
            "head_digests": _head_digests(trees[member][0], rows["R-c"]),
        }
        if manifests is not None and (tracked := Path(manifests) / member / MANIFEST_FILE).is_file():
            entry["manifest_sha256"] = file_digest(tracked)
        members.append({**entry, "rows": rows})
    _check_grids(members, grids)
    for entry in members:
        for row in GATING_ROWS:
            if entry["rows"][row] != PASS and not entry["rows"][row].startswith(MISSING):
                missing.append(f"{entry['member_id']}:{row}")
    declared_ids = {declared["member_id"] for declared in cohort}
    status = FULL_DELIVERY if not missing else INTERIM
    return {
        "status": status,
        "missing": missing,
        "analysis_id": ANALYSIS_ID,
        "variant_table_sha256": file_digest(Path(variant_table)),
        "declared_commit": declared_commit,
        "events_sha256": file_digest(Path(events)),
        "event_count": len(event_ids),
        "cohort": [declared["member_id"] for declared in cohort],
        "members": members,
        "extra_members": sorted(set(trees) - declared_ids),
    }


def _check_grids(members: list[dict], grids: dict) -> None:
    """Row R-a's one grid: y, x and the recorded CRS of every member equal the first member's that read."""
    reference = None
    for entry in members:
        grid = grids.get(entry["member_id"])
        if grid is None:
            continue
        if reference is None:
            reference = (entry["member_id"], grid)
            continue
        name, (y, x, crs) = reference
        differences = [
            f"the {axis} axis differs from member {name}'s"
            for axis, left, right in (("y", y, grid[0]), ("x", x, grid[1]))
            if not np.array_equal(left, right)
        ]
        if crs != grid[2]:
            differences.append(f"the recorded CRS {grid[2]!r} differs from member {name}'s {crs!r}")
        if differences and entry["rows"]["R-a"] == PASS:
            entry["rows"]["R-a"] = differences[0]


# --- head digests (DR-62) ------------------------------------------------------------------------------


def _family_paths(tree: Path, family: str) -> tuple[str, ...]:
    """The arrays a family's head digests cover: head, node_id, event_id, elapsed_s and, shared-axis, event_iloc."""
    return tuple(path for path in head_array_paths(tree) if path.startswith(f"{family}/"))


def _head_digests(tree: Path, rc: Mapping[str, str]) -> dict[str, dict[str, str]]:
    """{family: {array path: sha256}} for every head family whose R-c passes; a failing family has none."""
    return {
        family: {path: array_digest(tree, path) for path in _family_paths(tree, family)}
        for family in FAMILIES
        if rc.get(family) == PASS
    }


def _head_digest_problem(member: str, entry: Mapping, tree: Path, families=FAMILIES) -> str | None:
    """Why the record's head digests do not bind the member's tree, naming member, family and array; else None.

    Every family whose R-c reads pass in the record must hold a digest for every array of the family, and each
    must equal the digest of the tree on disk now.
    """
    recorded = entry.get("head_digests")
    rc = entry.get("rows", {}).get("R-c", {})
    for family in families:
        if rc.get(family) != PASS:
            continue
        if not isinstance(recorded, Mapping):
            return f"member {member}: the record has no head_digests, which R-c {family} pass requires"
        if not isinstance(recorded.get(family), Mapping):
            return f"member {member}: the record has no head_digests for family {family}"
        for path in _family_paths(tree, family):
            if path not in recorded[family]:
                return f"member {member}: the record's {family} head_digests lack array {path}"
            if recorded[family][path] != (actual := array_digest(tree, path)):
                return f"member {member}: {family} head array {path} has sha256 {actual}, not the record's"
    return None


def _member_tree(store: str | Path, member: str) -> Path:
    """The tree of one member at members/member_{member}, refused unless its root analysis_id is member_{member}."""
    directory = Path(store) / "members" / f"{MEMBER_PREFIX}{member}"
    tree = directory / TREE
    if not tree.is_dir():
        raise ValueError(f"{tree}: no member tree")
    analysis = zarr.open_group(str(tree), mode="r", use_consolidated=False).attrs.get("analysis_id")
    if analysis != f"{MEMBER_PREFIX}{member}":
        raise ValueError(f"{tree}: the root analysis_id is {analysis!r}, not {MEMBER_PREFIX}{member}")
    return tree


def member_head_difference(
    record: str | Path,
    store: str | Path,
    member: str,
    family: str,
    link_from,
    link_to,
    *,
    memory_budget_bytes: int,
):
    """A member's head difference, bound by the committed readiness record's head digests and no receipt (DR-62).

    Refused: a member outside the record's cohort, a family whose R-c does not read pass in the record, a store
    whose folder member_{member} holds another root analysis_id, a record without the head digests of every
    array of the family, and a head array that no longer digests to the record's. Then the landed body of
    bottleneck.head_difference reads the tree.
    """
    saved = json.loads(Path(record).read_text(encoding="utf-8"))
    if not isinstance(saved, dict) or member not in saved.get("cohort", ()):
        raise ValueError(f"{record}: member {member!r} is outside the record's cohort")
    entry = next((row for row in saved.get("members", ()) if row.get("member_id") == member), None)
    if entry is None:
        raise ValueError(f"{record}: the record holds no entry for member {member!r}")
    if family not in FAMILIES:
        raise ValueError(f"family {family!r} is not one of {FAMILIES}")
    if entry.get("rows", {}).get("R-c", {}).get(family) != PASS:
        raise ValueError(f"member {member}: R-c does not read pass for {family} in the record")
    tree = _member_tree(store, member)
    if (problem := _head_digest_problem(member, entry, tree, (family,))) is not None:
        raise ValueError(problem)
    return bottleneck.head_difference_from_tree(
        tree, family, link_from, link_to, memory_budget_bytes=memory_budget_bytes
    )


# --- the verifier --------------------------------------------------------------------------------------


def _record(path: str | Path) -> dict:
    try:
        record = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"verify-record: cannot read {path}: {exc}") from exc
    if not isinstance(record, dict) or not isinstance(record.get("members"), list):
        raise ValueError(f"verify-record: {path} is not a readiness record")
    return record


def _comparable(entry: Mapping) -> dict:
    keys = ("member_id", "analysis_id", "output_sha256", "head_digests", "rows")
    return {key: entry.get(key) for key in keys}


def verify_record(
    record: str | Path,
    *,
    store: str | Path,
    variant_table: str | Path,
    declared_commit: str,
    events: str | Path,
    manifests: str | Path,
    configs: list[str | Path],
) -> None:
    """Raise ValueError unless the committed record is a verified full delivery (DR-40, DR-62).

    It passes only when the record's pins equal the variant table's sha256, the events CSV's sha256 and the
    declared commit given here; every R-c pass holds the head digests of its arrays and they equal the store's; a
    fresh evaluation of the store reads full and its cohort, members and every row
    outcome equal the record's; and each declared member's config names it, its tracked manifest copy equals
    the MANIFEST.json under the config's bundle_dir, its sha256 equals the record's, the manifest's member and
    output_sha256 agree with the variant row, and the landed loaders open the bundle so its payload digests
    are checked.
    """
    saved = _record(record)
    # The head digests bind each member's tree to the record, and are checked first: a changed head chunk is named
    # by member, family and array here, before a fresh evaluation reads the damaged array for R-c.
    trees = _member_trees(Path(store))
    for entry in saved["members"]:
        if entry.get("member_id") in trees and (
            problem := _head_digest_problem(entry["member_id"], entry, trees[entry["member_id"]][0])
        ):
            raise ValueError(f"verify-record: {problem}")
    fresh = readiness(store, variant_table, declared_commit, events)
    held = {entry.get("member_id") for entry in saved["members"]}
    for member in fresh["cohort"]:
        if member not in held:
            raise ValueError(f"verify-record: declared member missing from record: {member}")
    for name, label in (
        ("variant_table_sha256", "variant table sha256"),
        ("events_sha256", "events CSV sha256"),
        ("declared_commit", "declared commit"),
    ):
        if saved.get(name) != fresh[name]:
            raise ValueError(f"verify-record: {label} {fresh[name]} differs from the record's {saved.get(name)}")
    if fresh["status"] != FULL_DELIVERY:
        raise ValueError(f"verify-record: the fresh evaluation reads {fresh['status']}: {', '.join(fresh['missing'])}")
    if saved.get("status") != FULL_DELIVERY:
        raise ValueError(f"verify-record: the record reads {saved.get('status')!r}, not {FULL_DELIVERY!r}")
    if saved.get("cohort") != fresh["cohort"]:
        raise ValueError(
            f"verify-record: the record's cohort {saved.get('cohort')} is not the declared {fresh['cohort']}"
        )
    recorded = {entry["member_id"]: entry for entry in saved["members"]}
    for entry in fresh["members"]:
        if _comparable(recorded[entry["member_id"]]) != _comparable(entry):
            raise ValueError(f"verify-record: member {entry['member_id']} differs from the fresh evaluation")
    by_member = {}
    for path in configs:
        config = load_config(path)
        if config.member in by_member:
            raise ValueError(f"verify-record: two configs name member {config.member}")
        by_member[config.member] = config
    rows = {declared["member_id"]: declared for declared in declared_cohort(variant_table)}
    for member in fresh["cohort"]:
        _verify_member(member, rows[member]["output_sha256"], recorded[member], by_member.get(member), manifests)


def _verify_member(member: str, output_sha256: str, entry: Mapping, config, manifests: str | Path) -> None:
    prefix = f"verify-record: member {member}"
    if config is None:
        raise ValueError(f"{prefix}: no config names it")
    tracked, placed = Path(manifests) / member / MANIFEST_FILE, config.bundle_dir / MANIFEST_FILE
    try:
        tracked_bytes, placed_bytes = tracked.read_bytes(), placed.read_bytes()
    except OSError as exc:
        raise ValueError(f"{prefix}: cannot read a manifest: {exc}") from exc
    if tracked_bytes != placed_bytes:
        raise ValueError(f"{prefix}: the tracked manifest differs from the MANIFEST.json under {config.bundle_dir}")
    if entry.get("manifest_sha256") != file_digest(tracked):
        raise ValueError(f"{prefix}: the manifest sha256 differs from the record's {entry.get('manifest_sha256')}")
    manifest = json.loads(tracked_bytes)
    if manifest.get("member") != member:
        raise ValueError(f"{prefix}: the manifest names member {manifest.get('member')!r}")
    if manifest.get("output_sha256") != output_sha256:
        raise ValueError(f"{prefix}: the manifest output_sha256 differs from the variant row's")
    try:
        with load_bundle(config), load_network(config):
            pass
    except (OSError, ValueError) as exc:
        raise ValueError(f"{prefix}: {exc}") from exc


# --- the command line ----------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--readiness", type=Path, metavar="STORE")
    mode.add_argument("--verify-record", type=Path, metavar="RECORD")
    parser.add_argument("--store", type=Path)
    parser.add_argument("--variant-table", type=Path)
    parser.add_argument("--declared-commit")
    parser.add_argument("--events", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--manifests", type=Path, help="tracked {member}/MANIFEST.json copies")
    parser.add_argument("--configs", type=Path, nargs="+")
    args = parser.parse_args(argv)
    # An option missing for the mode is an error (exit 1): exit 2 is reserved for an interim readiness.
    needed = (
        ("variant_table", "declared_commit", "events", "out")
        if args.readiness is not None
        else ("store", "variant_table", "declared_commit", "events", "manifests", "configs")
    )
    if absent := [name for name in needed if getattr(args, name) is None]:
        parser.exit(1, "missing " + ", ".join("--" + name.replace("_", "-") for name in absent) + "\n")
    if args.readiness is not None:
        try:
            record = readiness(
                args.readiness, args.variant_table, args.declared_commit, args.events, manifests=args.manifests
            )
            args.out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        except (OSError, ValueError) as exc:
            parser.exit(1, f"readiness: {exc}\n")
        if record["status"] == FULL_DELIVERY:
            print("readiness: full")
        else:
            print(f"readiness: {INTERIM_LABEL}: {', '.join(record['missing'])}")
            raise SystemExit(2)
        return
    try:
        verify_record(
            args.verify_record,
            store=args.store,
            variant_table=args.variant_table,
            declared_commit=args.declared_commit,
            events=args.events,
            manifests=args.manifests,
            configs=args.configs,
        )
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n" if str(exc).startswith("verify-record:") else f"verify-record: {exc}\n")
    print("verify-record: passed")


if __name__ == "__main__":
    main()
