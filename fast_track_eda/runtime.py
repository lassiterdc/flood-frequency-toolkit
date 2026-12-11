"""The computational cost of the simulations already run (DR-63 to DR-69): parsing, tables, summaries and figures.

Every input is a record a finished job wrote; nothing here runs a model or a Slurm job. The wall-time records and
preparation logs are copied whole under a tracked root laid out as

    {root}/MANIFEST.json, {root}/allocations.json, {root}/{four_model,resolution}/{walltime,prepare}/...

``check_manifest`` verifies the copies, ``parse_walltime`` and ``parse_prepare_log`` read one file each, and
``runtime_table`` and ``prepare_table`` join them to the allocation of each job kind (table T77) and refuse unless
every group holds exactly the expected events. A measured model job and a preparation step are kept apart (DR-66):
the observed last-attempt span bounds only the SWMM runs inside that attempt, so it is never stacked on a job's
bar, added to a job total or subtracted from another figure. ``triton_split`` closes a TRITON job's measured wall
time with its own coherent timers (DR-67). The figure functions draw plain tables and arrays, with no title or
caption (DR-48), and compute no statistic across groups (DR-68).
"""

import hashlib
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

import matplotlib as mpl
import numpy as np
import pandas as pd
import zarr
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties

from .figures import FIGURE_STYLE, figure_cell_id, model_or_member_label, panel_heading, plain_label, seat_legend_gap
from .notebook_check import scan_cells
from .products import ProductEntry
from .resolution import RankAgreement

MANIFEST_FILE = "MANIFEST.json"
ALLOCATIONS_FILE = "allocations.json"
CAMPAIGNS = ("four_model", "resolution")
CAMPAIGN_LABELS = {"four_model": "four-model campaign", "resolution": "resolution campaign"}
KINDS = ("walltime", "prepare")
MODEL_CONFIGURATIONS = {
    "four_model": ("swmm", "triton", "tritonloose", "tritonswmm"),
    "resolution": ("swmm", "tritonswmm"),
}
CONFIGURATION_LABELS = {
    "swmm": "SWMM",
    "triton": "TRITON",
    "tritonloose": "TRITON-loose",
    "tritonswmm": "TRITON-SWMM",
}
PREPARE = "prepare"
REFERENCE_MEMBER = "full"
SPLIT_PARTS = ("swmm_coupling", "rest_of_triton", "outside_timers")
SPLIT_LABELS = {
    "swmm_coupling": "SWMM coupling",
    "rest_of_triton": "Rest of TRITON",
    "outside_timers": "Outside TRITON's timers",
}
SECONDS_PER_HOUR = 3600.0

_EVENT = r"year\.(\d+)_event_type\.([a-z]+)_event_id\.(\d+)"
_WALLTIME_NAME = re.compile(
    rf"model_(swmm|triton|tritonloose|tritonswmm)(?:_member_([A-Za-z0-9]+))?_evt-{_EVENT}\.jsonl"
)
_PREPARE_FOUR_MODEL = re.compile(rf"prepare_evt-{_EVENT}\.log")
_PREPARE_RESOLUTION = re.compile(
    r"prepare_member_([A-Za-z0-9]+)_evt_year_(\d+)_event_type_([a-z]+)_event_id_(\d+)\.log"
)
_TIMESTAMP = re.compile(r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3}) ")
_TIMESTAMP_FORMAT = "%Y-%m-%d %H:%M:%S,%f"
_PREPARING = "Preparing scenario"
_PREPARED = "prepared successfully"
_GROUP = ["campaign", "configuration", "member"]
_SOURCE_RUN = "Run Complete"  # SWMM's own end-of-run line: one per SWMM source a preparation attempt ran
_CACHED = "already successfully created"

# what a preparation step's last attempt ran, from its log (G94Q1): a four-model attempt runs the hydrology-only source
# and the loosely coupled model's full SWMM source, and a log does not say which one it ran when it ran one of them
STAGE_BOTH, STAGE_ONE, STAGE_CACHED = "both", "one_unidentified", "cached"
STAGE_HYDROLOGY, STAGE_UNIDENTIFIED = "hydrology", "unidentified"
STAGE_LABELS = {
    STAGE_BOTH: "both SWMM sources ran",
    STAGE_HYDROLOGY: "hydrology source ran",
    STAGE_ONE: "one SWMM source ran, not identified",
    STAGE_CACHED: "no source ran, scenario cached",
    STAGE_UNIDENTIFIED: "sources not recorded",
}
LAST_ATTEMPT_SCOPE = (
    "the observed span of each step's last attempt; earlier attempts are not recorded and are not included"
)


def prepare_stage(campaign: str, runs: int, cached: bool) -> str:
    """What the last preparation attempt of ``campaign`` ran, from its count of SWMM runs and its cached marker.

    A resolution step holds one hydrology source by its producer and configuration. A four-model step that ran two
    sources ran both; one that ran a single source ran one the log does not name. Anything else is not recorded.
    """
    if cached:
        return STAGE_CACHED
    if campaign == "four_model" and runs == 2:
        return STAGE_BOTH
    if campaign == "four_model" and runs == 1:
        return STAGE_ONE
    if campaign == "resolution" and runs == 1:
        return STAGE_HYDROLOGY
    return STAGE_UNIDENTIFIED


# --- the copied records and their fingerprints (DR-64) -----------------------------------------------------


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _record_files(root: Path) -> set[str]:
    """The relative paths of every copied record under the campaign folders."""
    found = set()
    for campaign in CAMPAIGNS:
        for kind in KINDS:
            folder = root / campaign / kind
            if folder.is_dir():
                found.update(path.relative_to(root).as_posix() for path in folder.rglob("*") if path.is_file())
    return found


def check_manifest(root: str | Path) -> dict:
    """Recompute every copy's sha256 against MANIFEST.json; refuse a missing, extra or changed file by name.

    Returns the parsed manifest. A listed file is also refused when its byte count differs. The manifest and
    ``allocations.json`` are not records.
    """
    root = Path(root)
    try:
        manifest = json.loads((root / MANIFEST_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"{root}: cannot read {MANIFEST_FILE}: {exc}") from exc
    files = manifest.get("files") if isinstance(manifest, dict) else None
    if not isinstance(files, list) or not all(
        isinstance(row, dict) and {"path", "sha256", "bytes"} <= row.keys() for row in files
    ):
        raise ValueError(f"{root / MANIFEST_FILE}: expected a files list of path, sha256 and bytes")
    listed = [row["path"] for row in files]
    if len(set(listed)) != len(listed):
        raise ValueError(f"{root / MANIFEST_FILE}: a file is listed twice")
    for row in sorted(files, key=lambda row: row["path"]):
        path = root / row["path"]
        if not path.is_file():
            raise ValueError(f"{row['path']}: missing from the copy")
        if path.stat().st_size != row["bytes"] or _sha256(path) != row["sha256"]:
            raise ValueError(f"{row['path']}: changed since the copy (sha256 or bytes differ from the manifest)")
    if extra := sorted(_record_files(root) - set(listed)):
        raise ValueError(f"{extra[0]}: extra file the manifest does not list ({len(extra)} extra)")
    return manifest


def load_allocations(root: str | Path) -> dict[str, dict[str, tuple[int, int]]]:
    """Tasks and cpus_per_task per campaign and job kind (``prepare`` and each model), from allocations.json (T77)."""
    path = Path(root) / ALLOCATIONS_FILE
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"{path}: cannot read allocations: {exc}") from exc
    allocations = {}
    for campaign in CAMPAIGNS:
        kinds = (PREPARE, *MODEL_CONFIGURATIONS[campaign])
        rows = data.get(campaign) if isinstance(data, dict) else None
        if not isinstance(rows, dict) or set(kinds) - rows.keys():
            raise ValueError(f"{path}: {campaign} must give an allocation for {', '.join(kinds)}")
        allocations[campaign] = {}
        for kind in kinds:
            row = rows[kind]
            values = [row.get(name) if isinstance(row, dict) else None for name in ("tasks", "cpus_per_task")]
            if not all(isinstance(value, int) and not isinstance(value, bool) and value > 0 for value in values):
                raise ValueError(f"{path}: {campaign} {kind} needs positive integer tasks and cpus_per_task")
            allocations[campaign][kind] = (values[0], values[1])
    return allocations


# --- one record each (DR-65) ------------------------------------------------------------------------------


@dataclass(frozen=True)
class WalltimeRecord:
    """One model job: ``queue_s`` is waiting and is never counted as cost; ``wall_s`` is the one attempt's run."""

    model: str
    member: str
    event_id: str
    queue_s: float
    wall_s: float


def _event_id(year: str, event_type: str, ordinal: str) -> str:
    return f"year.{year}_event_type.{event_type}_event_id.{ordinal}"


def _number(value, name: str, path: Path, *, positive: bool) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not np.isfinite(value):
        raise ValueError(f"{path}: {name} {value!r} is not a finite number")
    if value < 0 or (positive and value == 0):
        raise ValueError(f"{path}: {name} {value!r} must be {'positive' if positive else 'not negative'}")
    return float(value)


def parse_walltime(path: str | Path) -> WalltimeRecord:
    """Read one wall-time file: exactly one queue_s line and exactly one attempt line (attempt 0, completed).

    The file name gives the model, the member (resolution campaign) and the event id. A file with another
    attempt, an incomplete attempt, a second line of either kind, an unknown line or no queue_s line is refused.
    """
    path = Path(path)
    match = _WALLTIME_NAME.fullmatch(path.name)
    if match is None:
        raise ValueError(
            f"{path}: the file name is not a model_{{model}}[_member_{{id}}]_evt-{{event}}.jsonl record name"
        )
    model, member, *event = match.groups()
    queue, attempts = [], []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except ValueError as exc:
            raise ValueError(f"{path}: line {number} is not JSON: {exc}") from exc
        if not isinstance(record, dict):
            raise ValueError(f"{path}: line {number} is not a mapping")
        if "queue_s" in record:
            queue.append(record)
        elif "attempt" in record:
            attempts.append(record)
        else:
            raise ValueError(f"{path}: line {number} holds neither queue_s nor an attempt")
    if len(queue) != 1:
        raise ValueError(f"{path}: expected exactly one queue_s line, found {len(queue)}")
    if len(attempts) != 1:
        raise ValueError(f"{path}: expected exactly one attempt line, found {len(attempts)}")
    attempt = attempts[0]
    if attempt["attempt"] != 0 or attempt.get("completed") is not True or "wall_s" not in attempt:
        raise ValueError(f"{path}: the attempt must be attempt 0, completed true, with wall_s")
    return WalltimeRecord(
        model,
        member or "",
        _event_id(*event),
        _number(queue[0]["queue_s"], "queue_s", path, positive=False),
        _number(attempt["wall_s"], "wall_s", path, positive=True),
    )


@dataclass(frozen=True)
class PrepareRecord:
    """One preparation step: the seconds from its 'Preparing scenario' line to its 'prepared successfully' line."""

    member: str
    event_id: str
    prepare_s: float
    runs: int = 0
    cached: bool = False


def parse_prepare_log(path: str | Path) -> PrepareRecord:
    """Read one preparation log; refuse one without exactly one of each marker line or with them reversed.

    The step's duration is the second timestamp minus the first. Four-model names read
    ``prepare_evt-year.{y}_event_type.{t}_event_id.{n}.log`` and resolution names
    ``prepare_member_{id}_evt_year_{y}_event_type_{t}_event_id_{n}.log``.
    """
    path = Path(path)
    if match := _PREPARE_FOUR_MODEL.fullmatch(path.name):
        member, event = "", _event_id(*match.groups())
    elif match := _PREPARE_RESOLUTION.fullmatch(path.name):
        member, event = match.group(1), _event_id(*match.groups()[1:])
    else:
        raise ValueError(f"{path}: the file name is not a four-model or resolution preparation log name")
    stamps = {_PREPARING: [], _PREPARED: []}
    for line in path.read_text(encoding="utf-8").splitlines():
        for marker, found in stamps.items():
            if marker in line:
                if (time := _TIMESTAMP.match(line)) is None:
                    raise ValueError(f"{path}: the {marker!r} line carries no timestamp")
                found.append(datetime.strptime(time.group(1), _TIMESTAMP_FORMAT))
    for marker, found in stamps.items():
        if len(found) != 1:
            raise ValueError(f"{path}: expected exactly one {marker!r} line, found {len(found)}")
    seconds = (stamps[_PREPARED][0] - stamps[_PREPARING][0]).total_seconds()
    if seconds < 0:
        raise ValueError(f"{path}: the {_PREPARED!r} line comes before the {_PREPARING!r} line")
    text = path.read_text(encoding="utf-8")
    return PrepareRecord(member, event, seconds, text.count(_SOURCE_RUN), _CACHED in text)


# --- the tables and their coverage (DR-65) ----------------------------------------------------------------


def _check_coverage(frame: pd.DataFrame, keys: list[str], events: Sequence[str], label: str) -> None:
    """Refuse unless every group holds exactly the given events, naming the first missing or extra one."""
    expected = list(events)
    if len(set(expected)) != len(expected):
        raise ValueError(f"{label}: the expected event ids hold a duplicate")
    for group, rows in frame.groupby(keys, sort=True):
        held = rows["event_id"]
        name = ", ".join(str(part) for part in (group if isinstance(group, tuple) else (group,)) if part != "")
        if held.duplicated().any():
            raise ValueError(f"{label}: {name}: event {held[held.duplicated()].iloc[0]!r} appears twice")
        if missing := [event for event in expected if event not in set(held)]:
            raise ValueError(f"{label}: {name}: event {missing[0]!r} is missing ({len(missing)} missing)")
        if extra := sorted(set(held) - set(expected)):
            raise ValueError(f"{label}: {name}: event {extra[0]!r} is not in the expected events ({len(extra)} extra)")


def _files(root: Path, campaign: str, kind: str, pattern: str) -> list[Path]:
    return sorted((root / campaign / kind).glob(pattern))


def runtime_table(root: str | Path, events: Sequence[str]) -> pd.DataFrame:
    """One row per (campaign, configuration, member, event): wall_s, queue_s, allocation and core-hours.

    ``core_hours`` is wall_s x tasks x cpus_per_task / 3600, the allocated cores held for the measured run; queue_s
    is kept and never counted. A campaign must hold exactly its configurations (T77), every member the same ones,
    and every group exactly the ``events``, else the first missing or extra event is named.
    """
    root = Path(root)
    allocations = load_allocations(root)
    rows = []
    for campaign in CAMPAIGNS:
        for path in _files(root, campaign, "walltime", "*.jsonl"):
            record = parse_walltime(path)
            if record.model not in MODEL_CONFIGURATIONS[campaign]:
                raise ValueError(f"{path}: model {record.model!r} does not belong to the {campaign} campaign")
            if (campaign == "resolution") != bool(record.member):
                raise ValueError(f"{path}: a member name belongs to resolution records only")
            tasks, cpus = allocations[campaign][record.model]
            rows.append(
                (campaign, record.model, record.member, record.event_id, record.wall_s, record.queue_s, tasks, cpus)
            )
    frame = pd.DataFrame(rows, columns=[*_GROUP, "event_id", "wall_s", "queue_s", "tasks", "cpus_per_task"])
    for campaign in CAMPAIGNS:
        held = frame[frame["campaign"] == campaign]
        members = sorted(set(held["member"])) or [""]
        for member in members:
            configurations = set(held.loc[held["member"] == member, "configuration"])
            if absent := sorted(set(MODEL_CONFIGURATIONS[campaign]) - configurations):
                raise ValueError(f"{campaign} {member or 'campaign'}: no wall-time records for {absent[0]!r}")
    _check_coverage(frame, _GROUP, events, "wall-time records")
    frame["core_hours"] = frame["wall_s"] * frame["tasks"] * frame["cpus_per_task"] / SECONDS_PER_HOUR
    return frame.sort_values([*_GROUP, "event_id"], ignore_index=True)


def prepare_table(root: str | Path, events: Sequence[str]) -> pd.DataFrame:
    """One row per preparation step (campaign, member, event): prepare_s and its core-hours at 1 task x 1 core.

    The step covers the SWMM hydrology-only run and, in the four-model campaign, the loosely coupled model's full
    SWMM run, so it bounds those runs from above (DR-66). Coverage is complete per group or the table is refused.
    """
    root = Path(root)
    allocations = load_allocations(root)
    rows = []
    for campaign in CAMPAIGNS:
        tasks, cpus = allocations[campaign][PREPARE]
        for path in _files(root, campaign, "prepare", "prepare_*.log"):
            record = parse_prepare_log(path)
            if (campaign == "resolution") != bool(record.member):
                raise ValueError(f"{path}: a member name belongs to resolution logs only")
            rows.append(
                (
                    campaign,
                    record.member,
                    record.event_id,
                    record.prepare_s,
                    tasks,
                    cpus,
                    record.runs,
                    prepare_stage(campaign, record.runs, record.cached),
                )
            )
    if not rows:
        raise ValueError(f"{root}: no preparation logs")
    frame = pd.DataFrame(
        rows,
        columns=["campaign", "member", "event_id", "prepare_s", "tasks", "cpus_per_task", "sources_run", "stage"],
    )
    for campaign in CAMPAIGNS:
        if campaign not in set(frame["campaign"]):
            raise ValueError(f"{campaign}: no preparation logs")
    _check_coverage(frame, ["campaign", "member"], events, "preparation logs")
    frame["core_hours"] = frame["prepare_s"] * frame["tasks"] * frame["cpus_per_task"] / SECONDS_PER_HOUR
    return frame.sort_values(["campaign", "member", "event_id"], ignore_index=True)


def coverage_counts(table: pd.DataFrame, prepare: pd.DataFrame) -> dict:
    """The count per group and the preparation steps per campaign, which the notebook prints and records."""
    groups = {group_label(table, *key): int(len(rows)) for key, rows in table.groupby(_GROUP, sort=True)}
    steps = {campaign: int((prepare["campaign"] == campaign).sum()) for campaign in CAMPAIGNS}
    return {"groups": groups, "prepare_steps": steps}


# --- groups, allocation labels and per-group statistics (DR-68) -------------------------------------------


def allocation_text(row_tasks: int, row_cpus: int) -> str:
    return f"requested {row_tasks} x {row_cpus} cores"


def _group_prefix(campaign: str, configuration: str, member: str) -> str:
    parts = [CONFIGURATION_LABELS[configuration], CAMPAIGN_LABELS[campaign]]
    if member:
        parts.append(model_or_member_label(member))
    return ", ".join(parts)


def group_label(table: pd.DataFrame, campaign: str, configuration: str, member: str) -> str:
    """The group's name by configuration, member, campaign and allocation, for example
    'SWMM alone, resolution campaign, 0.50 m², requested 4 x 2 cores'."""
    rows = table[
        (table["campaign"] == campaign) & (table["configuration"] == configuration) & (table["member"] == member)
    ]
    if rows.empty:
        raise ValueError(f"no rows for {campaign} {configuration} {member!r}")
    tasks, cpus = rows[["tasks", "cpus_per_task"]].iloc[0]
    return f"{_group_prefix(campaign, configuration, member)}, {allocation_text(int(tasks), int(cpus))}"


class GroupSpread(NamedTuple):
    """One group's own median and 10th to 90th percentile spread; no statistic is pooled across groups."""

    median: float
    low: float
    high: float
    total: float


def group_statistics(table: pd.DataFrame, column: str) -> dict[str, GroupSpread]:
    """Per-group median, spread and total of ``column``, in group order; every value comes from one group alone."""
    out = {}
    for key, rows in table.groupby(_GROUP, sort=True):
        values = rows[column].to_numpy(dtype=np.float64)
        low, median, high = np.percentile(values, [10, 50, 90])
        out[group_label(table, *key)] = GroupSpread(float(median), float(low), float(high), float(values.sum()))
    return out


def prepare_bound(prepare: pd.DataFrame, campaign: str) -> dict:
    """A campaign's observed last-attempt preparation spans: steps, median per step, seconds and core-hours (DR-66).

    The span bounds only SWMM runs inside that attempt. It is not complete historical spend and is kept as
    its own mark, never added to a measured job's total.
    """
    rows = prepare[prepare["campaign"] == campaign]
    if rows.empty:
        raise ValueError(f"{campaign}: no preparation steps")
    return {
        "steps": int(len(rows)),
        "median_s": float(rows["prepare_s"].median()),
        "total_s": float(rows["prepare_s"].sum()),
        "total_core_hours": float(rows["core_hours"].sum()),
        "allocation": allocation_text(int(rows["tasks"].iloc[0]), int(rows["cpus_per_task"].iloc[0])),
    }


# --- speed-up, TRITON's coherent time split and the fidelity terms ----------------------------------------


def speedup_table(table: pd.DataFrame, *, reference_member: str = REFERENCE_MEMBER) -> pd.DataFrame:
    """Per event, the resolution campaign's full-member wall_s divided by each member's, for TRITON-SWMM and SWMM alone.

    The ratio is the same in core-hours within one allocation. The reference member's own ratio is 1.
    """
    held = table[table["campaign"] == "resolution"]
    out = []
    for configuration in ("tritonswmm", "swmm"):
        rows = held[held["configuration"] == configuration]
        reference = rows[rows["member"] == reference_member].set_index("event_id")["wall_s"]
        if reference.empty:
            raise ValueError(f"resolution {configuration}: no records of the reference member {reference_member!r}")
        for member, member_rows in rows.groupby("member", sort=True):
            wall = member_rows.set_index("event_id")["wall_s"]
            ratio = (reference / wall.reindex(reference.index)).rename("speedup").reset_index()
            out.append(ratio.assign(configuration=configuration, member=member))
    return pd.concat(out, ignore_index=True)[["configuration", "member", "event_id", "speedup"]]


def triton_split(tree: str | Path, family: str, wall: Mapping[str, float]) -> pd.DataFrame:
    """TRITON's time split per event: SWMM coupling, the rest of TRITON and outside TRITON's timers (DR-67).

    Reads performance/summary of ``family`` (event_id, Total_coherent, SWMM_coherent, each at the rank that attains
    max(Total)). The three parts are SWMM_coherent, Total_coherent minus SWMM_coherent and the job's measured wall_s
    minus Total_coherent; they sum to wall_s. A part below zero is refused naming the event. ``wall`` maps each
    event id to its measured wall_s and must hold exactly the tree's events. Identity checks of the tree
    (raw_tree.check_receipt, the readiness record) belong to the caller.
    """
    root = zarr.open_group(str(tree), mode="r", use_consolidated=False)
    path = f"{family}/performance/summary"
    group = root[path] if path in root else None
    if not isinstance(group, zarr.Group):
        raise ValueError(f"{tree}: group {path} is absent")
    arrays = {}
    for name in ("event_id", "Total_coherent", "SWMM_coherent"):
        if not isinstance(group.get(name), zarr.Array):
            raise ValueError(f"{tree}: array {path}/{name} is absent")
        arrays[name] = np.asarray(group[name][:])
    events = arrays["event_id"].astype(str)
    if len(set(events)) != len(events) or set(events) != set(wall):
        first = repr(sorted(set(wall) ^ set(events))[0]) if set(wall) != set(events) else "a duplicate event id"
        raise ValueError(f"{tree}: {family} holds events that differ from the measured jobs (first: {first})")
    total = arrays["Total_coherent"].astype(np.float64)
    coupling = arrays["SWMM_coherent"].astype(np.float64)
    measured = np.array([wall[event] for event in events], dtype=np.float64)
    parts = pd.DataFrame(
        {
            "event_id": events,
            "swmm_coupling": coupling,
            "rest_of_triton": total - coupling,
            "outside_timers": measured - total,
        }
    )
    for part in SPLIT_PARTS:
        values = parts[part].to_numpy()
        if not np.isfinite(values).all() or (values < 0).any():
            event = parts["event_id"][~(np.isfinite(values) & (values >= 0))].iloc[0]
            raise ValueError(f"{tree}: {family}: event {event!r}: {part} is negative or not finite")
    return parts.sort_values("event_id", ignore_index=True)


class DepthFidelity(NamedTuple):
    """Per target, the median and the 90th percentile of the absolute member minus reference depth (metres)."""

    median: np.ndarray
    p90: np.ndarray
    cells: np.ndarray


def depth_fidelity(
    member_depth: np.ndarray, reference_depth: np.ndarray, study_area: np.ndarray, threshold: float
) -> DepthFidelity:
    """Depth fidelity of one member from its and the full member's X-year depths, (target, y, x) each.

    The cells are those of ``study_area`` where either depth reaches ``threshold``; a target with no such cell is NaN.
    """
    member, reference = np.asarray(member_depth, dtype=np.float64), np.asarray(reference_depth, dtype=np.float64)
    inside = np.asarray(study_area)
    if (
        member.shape != reference.shape
        or member.ndim != 3
        or inside.dtype != np.bool_
        or inside.shape != member.shape[1:]
    ):
        raise ValueError("depths must be two (target, y, x) arrays and the study area a boolean (y, x) array")
    median, p90, cells = [], [], []
    for plane_member, plane_reference in zip(member, reference, strict=True):
        chosen = inside & ((plane_member >= threshold) | (plane_reference >= threshold))
        difference = np.abs(plane_member - plane_reference)[chosen]
        difference = difference[np.isfinite(difference)]
        cells.append(difference.size)
        median.append(np.median(difference) if difference.size else np.nan)
        p90.append(np.percentile(difference, 90) if difference.size else np.nan)
    return DepthFidelity(np.array(median), np.array(p90), np.array(cells))


def bottleneck_fidelity(agreements: Sequence[RankAgreement]) -> tuple[np.ndarray, list[str | None]]:
    """Per target, the rank agreement (Spearman rho) and the reason where it is unavailable (a gap, never a number)."""
    values = np.array([np.nan if item.rho is None else item.rho for item in agreements], dtype=np.float64)
    return values, [item.reason if item.rho is None else None for item in agreements]


def member_core_hours(table: pd.DataFrame) -> dict[str, float]:
    """Each resolution member's median per-event TRITON-SWMM core-hours, the full member at its own cost."""
    rows = table[(table["campaign"] == "resolution") & (table["configuration"] == "tritonswmm")]
    return {str(member): float(group["core_hours"].median()) for member, group in rows.groupby("member", sort=True)}


# --- complete chains from the retained job and last-preparation records (G94Q1) ----------------------------

JOB_ONLY, BOUNDED, INCOMPLETE = "job_only", "bounded", "incomplete"
NEEDS_HYDROLOGY, NEEDS_FULL_SWMM = "hydrology", "full_swmm"
# the SWMM source each configuration's chain needs before its job; SWMM alone needs none
CHAIN_NEEDS = {"swmm": "", "triton": NEEDS_HYDROLOGY, "tritonswmm": NEEDS_HYDROLOGY, "tritonloose": NEEDS_FULL_SWMM}
# the preparation stages that put the needed source inside the step's measured span
_BOUNDING_STAGES = {NEEDS_HYDROLOGY: {STAGE_BOTH, STAGE_HYDROLOGY}, NEEDS_FULL_SWMM: {STAGE_BOTH}}
_CHAIN_COLUMNS = [
    *_GROUP,
    "event_id",
    "tasks",
    "cpus_per_task",
    "wall_s",
    "core_hours",
    "needs",
    "stage",
    "status",
    "prepare_s",
    "prepare_core_hours",
    "lower_s",
    "upper_s",
    "lower_core_hours",
    "upper_core_hours",
]


def chain_table(table: pd.DataFrame, prepare: pd.DataFrame) -> pd.DataFrame:
    """One row per (campaign, configuration, member, event): the chain from its needed SWMM source through its job.

    ``wall_s`` and ``core_hours`` stay the measured job's. SWMM alone needs no source: its chain is the job, status
    ``job_only``, lower and upper both the job. TRITON and TRITON-SWMM need the hydrology-only source and the loosely
    coupled model the full SWMM source; both sources live inside the event's last preparation step, whose span
    ``prepare_s`` bounds them. Where that attempt ran the needed source (``stage`` both, or hydrology in the
    resolution campaign) the chain is ``bounded``: it lies between the job (lower) and the job plus the span (upper),
    in wall time and, separately, in core-hours at the job's and the step's own allocations. Otherwise (one source not
    identified, none run, not recorded) the needed stage's time is unknown, the status is ``incomplete`` and the upper
    bounds are NaN: the stage is neither bounded by the span nor imputed as zero.

    The span is shared by every chain of one event, so bounds of different chains are never added to each other.
    """
    keys = ["campaign", "member", "event_id"]
    held = prepare[[*keys, "prepare_s", "core_hours", "stage"]].rename(columns={"core_hours": "prepare_core_hours"})
    frame = table.merge(held, on=keys, how="left", validate="many_to_one")
    frame["needs"] = frame["configuration"].map(CHAIN_NEEDS)
    absent = (frame["needs"] != "") & frame["stage"].isna()
    if absent.any():
        row = frame[absent].iloc[0]
        raise ValueError(f"no preparation step for {row['campaign']} {row['member']!r} event {row['event_id']!r}")
    frame["stage"] = frame["stage"].fillna("")
    bounded = np.array(
        [stage in _BOUNDING_STAGES.get(needs, ()) for needs, stage in zip(frame["needs"], frame["stage"], strict=True)]
    )
    job_only = (frame["needs"] == "").to_numpy()
    frame["status"] = np.where(job_only, JOB_ONLY, np.where(bounded, BOUNDED, INCOMPLETE))
    frame.loc[job_only, ["prepare_s", "prepare_core_hours"]] = np.nan
    frame.loc[job_only, "stage"] = ""  # SWMM alone has no preparation stage to be conditional on
    frame["lower_s"], frame["lower_core_hours"] = frame["wall_s"], frame["core_hours"]
    reached = job_only | bounded
    frame["upper_s"] = np.where(reached, frame["wall_s"] + frame["prepare_s"].fillna(0.0), np.nan)
    frame["upper_core_hours"] = np.where(reached, frame["core_hours"] + frame["prepare_core_hours"].fillna(0.0), np.nan)
    return frame[_CHAIN_COLUMNS].sort_values([*_GROUP, "event_id"], ignore_index=True)


def chain_summary(chain: pd.DataFrame) -> pd.DataFrame:
    """Per chain group and preparation stage: the event count, totals and per-event medians of the bounds.

    One row per (campaign, configuration, member, stage), in group order and then stage order, with the group's
    ``label``. Every figure is conditional on that stage and drawn from that group alone; an ``incomplete`` row
    has NaN upper bounds, and nothing is pooled across groups or ranked.
    """
    stage_rank = {stage: rank for rank, stage in enumerate(("", *STAGE_LABELS))}
    rows = []
    for (campaign, configuration, member, stage), group in chain.groupby([*_GROUP, "stage"], sort=True):
        measures = {}
        for name in ("lower_s", "upper_s", "lower_core_hours", "upper_core_hours"):
            measures[f"total_{name}"] = group[name].sum(min_count=1)
            measures[f"median_{name}"] = group[name].median()
        rows.append(
            {
                "campaign": campaign,
                "configuration": configuration,
                "member": member,
                "label": group_label(chain, campaign, configuration, member),
                "needs": group["needs"].iloc[0],
                "stage": stage,
                "status": group["status"].iloc[0],
                "events": int(len(group)),
                **measures,
            }
        )
    frame = pd.DataFrame(rows)
    order = frame.assign(rank=frame["stage"].map(stage_rank)).sort_values([*_GROUP, "rank"], kind="stable")
    return order.drop(columns="rank").reset_index(drop=True)


def prepare_spend(prepare: pd.DataFrame) -> dict[str, dict]:
    """Per campaign the last attempts' observed preparation spend and what each step's last attempt ran.

    ``span_s`` is the sum of the steps' last-attempt spans, the same measurement as ``prepare_bound``; it is not the
    spend of the study, which earlier attempts also made and no retained record holds. ``scope`` says so.
    """
    out = {}
    for campaign in CAMPAIGNS:
        rows = prepare[prepare["campaign"] == campaign]
        if rows.empty:
            continue
        stages = rows["stage"].value_counts()
        out[campaign] = {
            "steps": int(len(rows)),
            "span_s": float(rows["prepare_s"].sum()),
            "span_hours": float(rows["prepare_s"].sum() / SECONDS_PER_HOUR),
            "core_hours": float(rows["core_hours"].sum()),
            "allocation": allocation_text(int(rows["tasks"].iloc[0]), int(rows["cpus_per_task"].iloc[0])),
            "stages": {stage: int(stages.get(stage, 0)) for stage in STAGE_LABELS if stages.get(stage, 0)},
            "scope": LAST_ATTEMPT_SCOPE,
        }
    return out


# --- the figures (DR-68, T78) -----------------------------------------------------------------------------

WALL, CORE = "wall", "core"
_VIEWS = {
    WALL: ("wall_s", "Wall time per event (s)", "Accumulated wall time (h)"),
    CORE: (
        "core_hours",
        "Core-hours at requested allocation per event",
        "Accumulated core-hours at requested allocation",
    ),
}
CAMPAIGN_COLORS = {"four_model": "#1b9e77", "resolution": "#7570b3"}
ALLOCATION_MARKERS = ("o", "s", "^", "D", "v")
BOUND_HATCH = "//"
BOUND_COLOR = "#636363"
BAR_HEIGHT = 1.0  # one text line: a row is as tall as its label, so a bar is never thicker than its text


def _view(view: str) -> tuple[str, str, str]:
    if view not in _VIEWS:
        raise ValueError(f"view {view!r}: expected one of {tuple(_VIEWS)}")
    return _VIEWS[view]


def _cost_axis_label(quantity: str, row_labels: Iterable[str]) -> str:
    """Explain compact pruning thresholds without consuming horizontal plotting space."""
    if any(" m²," in name for name in row_labels):
        return f"{quantity}\nMember labels: minimum element area for pruning"
    return quantity


def _new_figure(label: str) -> tuple[Figure, object]:
    with mpl.rc_context(FIGURE_STYLE):  # tick and label text sizes are read when the axes are created
        fig = Figure(figsize=FIGURE_STYLE["figure.figsize"], layout="constrained")
        fig.set_label(label)
        return fig, fig.subplots()


ROW_GAP = 0.35  # blank text lines between two rows of a horizontal-bar figure
LINE_SPACING = 1.2  # matplotlib's default line spacing, in text sizes
FRAME_HEIGHT_INCHES = 1.5  # the value-axis label, its tick labels, the legend and the padding around them


def _row_figure(label: str, row_labels: Sequence[str]) -> tuple[Figure, object, np.ndarray]:
    """A figure with one horizontal row per label, the first row on top, and each row's centre on the value axes.

    A row is as tall as its label's lines plus a gap, so a label of two lines never touches its neighbours and the
    rows keep their labels' size however many there are. The figure is at least the house size, growing in height
    for the rows and in width for labels that would otherwise crowd out the value axis.
    """
    row_labels = [plain_label(label) for label in row_labels]
    house_width, house_height = FIGURE_STYLE["figure.figsize"]
    pitch = np.array([len(row.split("\n")) for row in row_labels], dtype=np.float64) + ROW_GAP
    edges = np.cumsum(pitch)
    line_inches = FIGURE_STYLE["ytick.labelsize"] * LINE_SPACING / 72
    with mpl.rc_context(FIGURE_STYLE):
        fig = Figure(figsize=(house_width, max(house_height, edges[-1] * line_inches + FRAME_HEIGHT_INCHES)))
        fig.set_layout_engine("constrained")
        FigureCanvasAgg(fig)
        renderer = fig.canvas.get_renderer()
        font = FontProperties(size=FIGURE_STYLE["ytick.labelsize"])
        label_width = max(
            renderer.get_text_width_height_descent(line, font, ismath=False)[0] / fig.dpi
            for label in row_labels
            for line in label.split("\n")
        )
        # Reserve at least half the house width for the value axis, independent of the label lengths.
        fig.set_figwidth(max(house_width, label_width + house_width / 2))
        fig.set_label(label)
        ax = fig.subplots()
        centres = edges - pitch / 2
        ax.set(yticks=centres, yticklabels=row_labels, ylim=(edges[-1], 0))
        return fig, ax, centres


def _spread(ax, y: float, spread: GroupSpread, color: str, marker: str, *, horizontal: bool = True) -> None:
    """One group's own median (marker) and 10th to 90th percentile line."""
    if horizontal:
        ax.hlines(y, spread.low, spread.high, color=color, linewidth=2)
        ax.plot(spread.median, y, marker=marker, color=color, markersize=8)
    else:
        ax.vlines(y, spread.low, spread.high, color=color, linewidth=2)
        ax.plot(y, spread.median, marker=marker, color=color, markersize=8)


def _strip(ax, y: float, values: np.ndarray, color: str, seed: int) -> None:
    jitter = np.random.default_rng(seed).uniform(-0.18, 0.18, len(values))
    ax.scatter(values, y + jitter, s=8, color=color, alpha=0.35, linewidths=0)


def per_event_cost_figure(table: pd.DataFrame, *, campaign: str, view: str) -> Figure:
    """Per-event cost of each group of one campaign: every event's value, with the group's own median and spread."""
    column, label, _ = _view(view)
    rows = table[table["campaign"] == campaign]
    if rows.empty:
        raise ValueError(f"{campaign}: no rows to draw")
    spreads = group_statistics(rows, column)
    fig, ax = _new_figure(f"Per-event cost, {CAMPAIGN_LABELS[campaign]}, {view} view")
    with mpl.rc_context(FIGURE_STYLE):
        for position, ((_key, group), (_name, spread)) in enumerate(
            zip(rows.groupby(_GROUP, sort=True), spreads.items(), strict=True)
        ):
            color = CAMPAIGN_COLORS[campaign]
            _strip(ax, position, group[column].to_numpy(), color, position)
            _spread(ax, position, spread, color, "o")
        ax.set(yticks=range(len(spreads)), yticklabels=list(spreads))
        ax.invert_yaxis()
        fig.supxlabel(_cost_axis_label(label, spreads))
    return fig


def all_configurations_figure(table: pd.DataFrame, *, view: str) -> Figure:
    """Every configuration and member of both campaigns on one axes (T78): one row per group, none pooled.

    Each group is named by campaign and allocation, coloured by campaign and marked by allocation, and drawn with its
    own median and spread. No statistic is taken across groups.
    """
    column, label, _ = _view(view)
    spreads = group_statistics(table, column)
    allocations = sorted({(int(t), int(c)) for t, c in table[["tasks", "cpus_per_task"]].drop_duplicates().to_numpy()})
    markers = {allocation: ALLOCATION_MARKERS[i % len(ALLOCATION_MARKERS)] for i, allocation in enumerate(allocations)}
    fig, ax = _new_figure(f"Per-event cost of every configuration and member, {view} view")
    with mpl.rc_context(FIGURE_STYLE):
        for position, ((key, group), (_name, spread)) in enumerate(
            zip(table.groupby(_GROUP, sort=True), spreads.items(), strict=True)
        ):
            allocation = (int(group["tasks"].iloc[0]), int(group["cpus_per_task"].iloc[0]))
            _spread(ax, position, spread, CAMPAIGN_COLORS[key[0]], markers[allocation])
        ax.set(yticks=range(len(spreads)), yticklabels=list(spreads))
        ax.invert_yaxis()
        fig.supxlabel(_cost_axis_label(label, spreads))
        handles = [
            mpl.lines.Line2D([], [], color=CAMPAIGN_COLORS[c], linewidth=2, label=CAMPAIGN_LABELS[c])
            for c in CAMPAIGNS
            if c in set(table["campaign"])
        ]
        handles += [
            mpl.lines.Line2D([], [], color="0.3", marker=m, linestyle="", label=allocation_text(*a))
            for a, m in markers.items()
        ]
        fig.legend(handles=handles, loc="outside upper center", ncols=len(handles))
        seat_legend_gap(fig, fig.axes[0])
    return fig


def accumulated_cost_figure(table: pd.DataFrame, prepare: pd.DataFrame, *, view: str) -> Figure:
    """Measured job totals per group, with one hatched last-attempt preparation mark per campaign (DR-66).

    A job bar is the sum of its measured jobs only. The observed preparation span has its own outlined,
    hatched bar; it is neither complete historical spend nor a bound on stages outside the observed attempt.
    It is never stacked on a job bar or added to a job total.
    """
    column, _, total_label = _view(view)
    divisor = SECONDS_PER_HOUR if view == WALL else 1.0
    spreads = group_statistics(table, column)
    jobs = [
        (name, spreads[name].total / divisor, CAMPAIGN_COLORS[key[0]])
        for key, name in zip(table.groupby(_GROUP, sort=True).groups, spreads, strict=True)
    ]
    bounds = []
    for campaign in CAMPAIGNS:
        if campaign not in set(prepare["campaign"]):
            continue
        bound = prepare_bound(prepare, campaign)
        value = (bound["total_s"] / SECONDS_PER_HOUR) if view == WALL else bound["total_core_hours"]
        name = (
            f"Preparation, {CAMPAIGN_LABELS[campaign]}, {bound['allocation']}:\n"
            f"Observed last-attempt span (median {bound['median_s']:,.0f} s over {bound['steps']} steps)"
        )
        bounds.append((name, value))
    names = [name for name, *_ in (*jobs, *bounds)]
    fig, ax, centres = _row_figure(f"Accumulated job cost and observed preparation spend, {view} view", names)
    with mpl.rc_context(FIGURE_STYLE):
        for centre, (_name, value, color) in zip(centres, jobs, strict=False):
            ax.barh(centre, value, height=BAR_HEIGHT, color=color)
        for centre, (_name, value) in zip(centres[len(jobs) :], bounds, strict=True):
            ax.barh(
                centre,
                value,
                height=BAR_HEIGHT,
                facecolor="none",
                edgecolor=BOUND_COLOR,
                hatch=BOUND_HATCH,
                linewidth=1.5,
            )
        fig.supxlabel(_cost_axis_label(total_label, names))
    return fig


SPEEDUP_MARKERS = {"tritonswmm": "o", "swmm": "s"}
SPEEDUP_COLORS = {"tritonswmm": CAMPAIGN_COLORS["resolution"], "swmm": "#d95f02"}


def speedup_figure(speedups: pd.DataFrame) -> Figure:
    """Per member, the per-event speed-up over the full network, for TRITON-SWMM and SWMM alone."""
    fig, ax = _new_figure("Speed-up of each member over the full network")
    markers, colors = SPEEDUP_MARKERS, SPEEDUP_COLORS
    members = sorted(set(speedups["member"]))
    with mpl.rc_context(FIGURE_STYLE):
        for configuration in markers:
            for position, member in enumerate(members):
                values = speedups[(speedups["configuration"] == configuration) & (speedups["member"] == member)][
                    "speedup"
                ].to_numpy()
                if not values.size:
                    continue
                low, median, high = np.percentile(values, [10, 50, 90])
                offset = position + (0.12 if configuration == "swmm" else -0.12)
                _spread(
                    ax,
                    offset,
                    GroupSpread(float(median), float(low), float(high), float(values.sum())),
                    colors[configuration],
                    markers[configuration],
                    horizontal=False,
                )
        ax.axhline(1.0, color="0.6", linewidth=1, zorder=0)
        ax.set(xticks=range(len(members)), xticklabels=[model_or_member_label(member) for member in members])
        handles = [
            mpl.lines.Line2D([], [], color=colors[c], marker=markers[c], label=CONFIGURATION_LABELS[c]) for c in markers
        ]
        fig.legend(handles=handles, loc="outside upper center", ncols=2)
        seat_legend_gap(fig, fig.axes[0])
        fig.supxlabel("Network pruning threshold")
        fig.supylabel("Speed-up over the full member (wall time ratio)")
    return fig


def speedup_bars_figure(speedups: pd.DataFrame) -> Figure:
    """The speed-up figure as grouped bars: per member, one bar per configuration at the median, with 10th to 90th
    percentile whiskers; the marker figure (``speedup_figure``) shows the same values and stays beside it (G96Q2)."""
    fig, ax = _new_figure("Speed-up of each member over the full network, bars")
    members = sorted(set(speedups["member"]))
    width = 0.38
    with mpl.rc_context(FIGURE_STYLE):
        for index, configuration in enumerate(SPEEDUP_MARKERS):
            positions, medians, lows, highs = [], [], [], []
            for position, member in enumerate(members):
                values = speedups[(speedups["configuration"] == configuration) & (speedups["member"] == member)][
                    "speedup"
                ].to_numpy()
                if not values.size:
                    continue
                low, median, high = np.percentile(values, [10, 50, 90])
                positions.append(position + (index - 0.5) * width)
                medians.append(median)
                lows.append(low)
                highs.append(high)
            ax.bar(
                positions,
                medians,
                width=width,
                color=SPEEDUP_COLORS[configuration],
                yerr=[np.subtract(medians, lows), np.subtract(highs, medians)],
                capsize=3,
                ecolor="0.2",
                label=CONFIGURATION_LABELS[configuration],
            )
        ax.axhline(1.0, color="0.6", linewidth=1, zorder=0)
        ax.set(xticks=range(len(members)), xticklabels=[model_or_member_label(member) for member in members])
        fig.legend(loc="outside upper center", ncols=2, handles=ax.get_legend_handles_labels()[0])
        seat_legend_gap(fig, fig.axes[0])
        fig.supxlabel("Network pruning threshold")
        fig.supylabel("Speed-up over the full member (wall time ratio)")
    return fig


def chain_bounds_figure(chain: pd.DataFrame, *, view: str) -> Figure:
    """Conditional chain bounds: per chain group and preparation stage, the median per-event job and job plus step.

    One row per (group, stage) of every chain that needs a preparation source, in group then stage order, never
    sorted by value. A bounded row is a line from the job alone (lower bound, filled marker) to the job plus the
    step's span (upper bound, bar end); an incomplete row has only its job as a lower bound (open marker), because the
    needed stage's time is unknown. SWMM alone is its job and stays in the job figures. The row's label names the
    stage it is conditional on and its event count; the two views differ in unit and allocation only.
    """
    _, label, _ = _view(view)
    suffix = "s" if view == WALL else "core_hours"
    summary = chain_summary(chain)
    summary = summary[summary["status"] != JOB_ONLY].reset_index(drop=True)
    if summary.empty:
        raise ValueError("no chain needs a preparation source")
    names = [f"{row.label}\n{STAGE_LABELS[row.stage]} ({row.events} events)" for row in summary.itertuples(index=False)]
    fig, ax, centres = _row_figure(f"Conditional chain bounds, {view} view", names)
    with mpl.rc_context(FIGURE_STYLE):
        for centre, row in zip(centres, summary.itertuples(index=False), strict=True):
            color = CAMPAIGN_COLORS[row.campaign]
            lower = getattr(row, f"median_lower_{suffix}")
            upper = getattr(row, f"median_upper_{suffix}")
            if row.status == BOUNDED:
                ax.hlines(centre, lower, upper, color=color, linewidth=2)
                ax.plot(upper, centre, marker="|", markersize=14, markeredgewidth=2, color=color)
                ax.plot(lower, centre, marker="o", markersize=8, color=color)
            else:
                ax.plot(lower, centre, marker="o", markersize=8, color=color, markerfacecolor="none")
        handles = [
            mpl.lines.Line2D([], [], color="0.3", marker="o", linestyle="", label="Lower: job"),
            mpl.lines.Line2D([], [], color="0.3", marker="|", markersize=14, linestyle="", label="Upper: job + span"),
            mpl.lines.Line2D(
                [], [], color="0.3", marker="o", markerfacecolor="none", linestyle="", label="Lower only: stage unknown"
            ),
        ]
        fig.legend(handles=handles, loc="outside upper center", ncols=len(handles))
        seat_legend_gap(fig, fig.axes[0])
        fig.supxlabel(_cost_axis_label(f"{label}, median over the events of the stage", names))
    return fig


def triton_split_figure(splits: Mapping[str, pd.DataFrame]) -> Figure:
    """The mean per-event split of TRITON's measured wall time into its three parts, one stacked bar per group (rows).

    The three means sum to the group's mean wall time, so each bar closes the measured wall time.
    """
    fig, ax, centres = _row_figure("TRITON time split", list(splits))
    colors = dict(zip(SPLIT_PARTS, ("#e7298a", "#66a61e", "#bdbdbd"), strict=True))
    with mpl.rc_context(FIGURE_STYLE):
        lefts = np.zeros(len(splits))
        for part in SPLIT_PARTS:
            means = np.array([frame[part].mean() for frame in splits.values()])
            ax.barh(centres, means, left=lefts, height=BAR_HEIGHT, color=colors[part], label=SPLIT_LABELS[part])
            lefts += means
        fig.supxlabel(_cost_axis_label("Mean wall time per event (s)", splits))
        handles, names = ax.get_legend_handles_labels()
        fig.legend(handles, names, loc="outside upper center", ncols=len(names))
        seat_legend_gap(fig, fig.axes[0])
    return fig


def cross_campaign_figure(table: pd.DataFrame) -> Figure:
    """Full-network TRITON-SWMM in core-hours in the two campaigns: variation between campaigns (DR-68).

    Only that configuration, at the full member, is compared across campaigns; each side keeps its own spread.
    """
    full = table[(table["configuration"] == "tritonswmm") & (table["member"].isin(["", REFERENCE_MEMBER]))]
    if set(full["campaign"]) != set(CAMPAIGNS):
        raise ValueError("full-network TRITON-SWMM must be present in both campaigns")
    spreads = group_statistics(full, "core_hours")
    fig, ax = _new_figure("Full-network TRITON-SWMM, variation between campaigns")
    with mpl.rc_context(FIGURE_STYLE):
        for position, ((key, group), (_name, spread)) in enumerate(
            zip(full.groupby(_GROUP, sort=True), spreads.items(), strict=True)
        ):
            _strip(ax, position, group["core_hours"].to_numpy(), CAMPAIGN_COLORS[key[0]], position)
            _spread(ax, position, spread, CAMPAIGN_COLORS[key[0]], "o")
        ax.set(yticks=range(len(spreads)), yticklabels=list(spreads))
        ax.invert_yaxis()
        fig.supxlabel("Core-hours per event at requested allocation (variation between campaigns)")
    return fig


# a label's candidate offsets from its point in points (dx, dy), nearest first: the label sits to the right of the
# point for dx > 0, to the left for dx < 0 and centred over it for dx == 0, centred on dy; one beyond _LEADER_FROM
# gets a leader line
_LEADER_FROM = 8
_LABEL_OFFSETS = tuple(
    sorted(
        (
            *((sign * dx, dy) for sign in (1, -1) for dx in (8, 30, 60, 100, 150) for dy in range(-150, 151, 5)),
            *((0, dy) for dy in range(-150, 151, 5) if abs(dy) >= _LEADER_FROM),
        ),
        key=lambda offset: (np.hypot(*offset), -offset[1], -offset[0]),
    )
)
_LEADER_WIDTH_POINTS = 0.8
_LEADER_CLEAR_PIXELS = 2.0  # the clear space kept between a leader line's drawn pixels and any other mark's
_OVER_BIN_PIXELS = 0.5  # a leader that must run over a mark of its blob is ranked by its run in bins of this length
_ANTIALIAS_PIXELS = 0.5  # the fringe a drawn line's edge shades beyond its width
_LEADER_APART_PIXELS = 4.0  # two leader lines' centre lines stay this far apart, so they read as two strokes
_LEADER_TEXT_PIXELS = 4.0  # a leader's centre line stays this far from any other label's text
# the looser (apart, text) leader bounds a panel with no placement under the full ones is retried at, in order
_LEADER_DEGRADE = ((3.0, 4.0), (3.0, 3.0), (2.0, 3.0), (2.0, 2.0))
_DEGRADE_RESTARTS = 6  # searches of the free places at a looser level that is not the last (the last: _PLACEMENT_RESTARTS)
_LEADER_PAD_POINTS = 2.0  # a drawn leader stops this far short of its point (shrinkB) and of its text (the pad)
_PLACEMENT_RESTARTS = 12  # searches of a panel's labels, each with twice the nodes of the last and its own order
_PREFERRED_RESTARTS = 4  # of those, the searches among the places that keep clear of a label's blob first
_TOUCHING_MARKS = 1.5  # marks whose centres are closer than this many mark half-sizes share one blob
_CLEARED_RANK = 1  # the highest rank of a place whose leader runs over no mark of its blob (``_Places.rank``)
_PLACEMENT_NODES = 300
_LABEL_GAP_PIXELS = 2.0  # the clear space kept between a label and anything else on the panel
GAP_COLOR = "#b2182b"
NOTES_WIDTH_SHARE = 0.96  # of the figure width, the widest a gap note is drawn
NOTES_PAD_INCHES = 0.2


class _Label(NamedTuple):
    text: str
    xy: tuple[float, float]
    transform: object
    color: str


def _wrapped(text: str, width: float, renderer, size: float) -> str:
    """``text`` broken at its spaces into lines each drawn at most ``width`` pixels wide (a long word keeps a line)."""
    font = FontProperties(family=FIGURE_STYLE["font.family"], size=size)

    def drawn(line: str) -> float:
        return renderer.get_text_width_height_descent(line, font, ismath=False)[0]

    lines: list[str] = []
    for paragraph in text.split("\n"):
        line = ""
        for word in paragraph.split(" "):
            candidate = f"{line} {word}" if line else word
            if line and drawn(candidate) > width:
                lines.append(line)
                line = word
            else:
                line = candidate
        lines.append(line)
    return "\n".join(lines)


class _Places(NamedTuple):
    """One label's clear places, one row each, nearest first: its offsets in points, text boxes and leader lines."""

    offsets: np.ndarray  # (n, 2) points from the label's point
    boxes: np.ndarray  # (n, 4) x0, y0, x1, y1 in pixels, grown by the gap
    leaders: np.ndarray  # (n, 4) x, y of the point, then of the text edge's middle, in pixels
    has_leader: np.ndarray  # (n,) False where the text sits beside its point
    rank: np.ndarray  # (n,) 0 where the leader clears every mark of its blob, 1 where it runs over none, else more


def _inside_boxes(segments: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """``[i, j]``: the length of segment i of ``segments`` inside box j of ``boxes``, -1 where it has no point there.

    A segment that only touches a box has length 0 there (Liang-Barsky clipping).
    """
    start = segments[:, None, 0:2]
    step = (segments[:, 2:4] - segments[:, 0:2])[:, None, :]
    low, high = boxes[None, :, 0:2], boxes[None, :, 2:4]
    parallel = step == 0
    with np.errstate(divide="ignore", invalid="ignore"):
        first, second = (low - start) / step, (high - start) / step
    near = np.where(parallel, -np.inf, np.minimum(first, second))
    far = np.where(parallel, np.inf, np.maximum(first, second))
    outside = parallel & ((start < low) | (start > high))
    enter = np.maximum(near.max(axis=2), 0.0)
    leave = np.minimum(far.min(axis=2), 1.0)
    length = (leave - enter) * np.hypot(step[..., 0], step[..., 1])
    return np.where((enter <= leave) & ~outside.any(axis=2), length, -1.0)


def _segments_cross_boxes(segments: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """``[i, j]``: segment i of ``segments`` has a point inside box j of ``boxes``."""
    return _inside_boxes(segments, boxes) >= 0


def _distance_to_boxes(segments: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """``[i, j]``: the distance between segment i of ``segments`` and box j of ``boxes``, 0 where they touch."""
    low, high = boxes[:, 0:2], boxes[:, 2:4]
    near = np.inf
    for end in (segments[:, 0:2], segments[:, 2:4]):  # a segment that stays outside is nearest at an end or a corner
        gap = np.maximum(np.maximum(low[None] - end[:, None], end[:, None] - high[None]), 0.0)
        near = np.minimum(near, np.hypot(gap[..., 0], gap[..., 1]))
    start, step = segments[:, None, 0:2], (segments[:, 2:4] - segments[:, 0:2])[:, None, :]
    length = (step**2).sum(axis=2)
    for corner in (low, high, np.stack([low[:, 0], high[:, 1]], axis=1), np.stack([high[:, 0], low[:, 1]], axis=1)):
        with np.errstate(divide="ignore", invalid="ignore"):
            share = np.clip(np.where(length == 0, 0.0, ((corner[None] - start) * step).sum(axis=2) / length), 0.0, 1.0)
        off = corner[None] - (start + step * share[..., None])
        near = np.minimum(near, np.hypot(off[..., 0], off[..., 1]))
    return np.where(_segments_cross_boxes(segments, boxes), 0.0, near)


def _point_to_segments(points: np.ndarray, segments: np.ndarray) -> np.ndarray:
    """``[k]``: the distance from point k of ``points`` to segment k of ``segments``."""
    start, step = segments[:, 0:2], segments[:, 2:4] - segments[:, 0:2]
    length = (step**2).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        share = np.clip(np.where(length == 0, 0.0, ((points - start) * step).sum(axis=1) / length), 0.0, 1.0)
    off = points - (start + step * share[:, None])
    return np.hypot(off[:, 0], off[:, 1])


def _segment_gaps(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """``[k]``: the distance between segment k of ``first`` and segment k of ``second``, 0 where they share a point."""

    def side(origin, target, point) -> np.ndarray:
        return (target[:, 0] - origin[:, 0]) * (point[:, 1] - origin[:, 1]) - (target[:, 1] - origin[:, 1]) * (
            point[:, 0] - origin[:, 0]
        )

    a, b, c, d = first[:, 0:2], first[:, 2:4], second[:, 0:2], second[:, 2:4]
    crossing = (side(a, b, c) * side(a, b, d) <= 0) & (side(c, d, a) * side(c, d, b) <= 0)
    near = np.minimum(
        np.minimum(_point_to_segments(a, second), _point_to_segments(b, second)),
        np.minimum(_point_to_segments(c, first), _point_to_segments(d, first)),
    )
    return np.where(crossing, 0.0, near)


def _bounds_near(first: np.ndarray, second: np.ndarray, reach: float) -> np.ndarray:
    """``[i, j]``: the bounds of segment i of ``first`` come within ``reach`` of the bounds of segment j of ``second``.

    Segments and boxes alike are ``(n, 4)`` rows of two corners (x, y, x, y); a pair that fails this is further
    apart than ``reach``.
    """
    near = np.ones((len(first), len(second)), dtype=bool)
    for axis in (0, 1):  # per axis, the two intervals widened by ``reach`` overlap
        low_first = np.minimum(first[:, axis], first[:, axis + 2])[:, None] - reach
        high_first = np.maximum(first[:, axis], first[:, axis + 2])[:, None] + reach
        low_second = np.minimum(second[:, axis], second[:, axis + 2])[None]
        high_second = np.maximum(second[:, axis], second[:, axis + 2])[None]
        near &= (low_first <= high_second) & (low_second <= high_first)
    return near


def _trimmed(leaders: np.ndarray, start_by: float, end_by: float = 0.0) -> np.ndarray:
    """``leaders`` with each line's start moved ``start_by`` and its end ``end_by`` pixels along it (a line shorter
    than the two is left as a point)."""
    step = leaders[:, 2:4] - leaders[:, 0:2]
    length = np.hypot(step[:, 0], step[:, 1])
    with np.errstate(divide="ignore", invalid="ignore"):
        unit = np.where(length[:, None] > 0, step / length[:, None], 0.0)
    first = np.minimum(start_by, length)
    last = np.maximum(length - end_by, first)
    return np.concatenate([leaders[:, 0:2] + unit * first[:, None], leaders[:, 0:2] + unit * last[:, None]], axis=1)


def _segments_near_boxes(segments: np.ndarray, boxes: np.ndarray, reach: float) -> np.ndarray:
    """``[k]``: segment k of ``segments`` is within ``reach`` of box k of ``boxes`` (or touches it)."""
    start, step = segments[:, 0:2], segments[:, 2:4] - segments[:, 0:2]
    low, high = boxes[:, 0:2], boxes[:, 2:4]
    parallel = step == 0
    with np.errstate(divide="ignore", invalid="ignore"):
        first, second = (low - start) / step, (high - start) / step
    near = np.where(parallel, -np.inf, np.minimum(first, second))
    far = np.where(parallel, np.inf, np.maximum(first, second))
    outside = (parallel & ((start < low) | (start > high))).any(axis=1)
    touches = (np.maximum(near.max(axis=1), 0.0) <= np.minimum(far.min(axis=1), 1.0)) & ~outside
    closest = np.inf  # a segment that stays outside is nearest at an end or a corner
    for end in (segments[:, 0:2], segments[:, 2:4]):
        gap = np.maximum(np.maximum(low - end, end - high), 0.0)
        closest = np.minimum(closest, np.hypot(gap[:, 0], gap[:, 1]))
    for corner in (low, high, np.stack([low[:, 0], high[:, 1]], axis=1), np.stack([high[:, 0], low[:, 1]], axis=1)):
        closest = np.minimum(closest, _point_to_segments(corner, segments))
    return touches | (closest < reach)


def _clear_pairs(
    one: _Places, other: _Places, shared: float, text_reach: float, pad: float, apart: float
) -> np.ndarray:
    """``[i, j]``: ``one``'s place i and ``other``'s place j keep clear of each other, text and leader line alike.

    A leader line, as drawn (``pad`` pixels short of the point and of its text), keeps ``text_reach`` (measured to
    the other label's box grown by the gap) from the other label and ``apart`` from the other's leader
    line along its whole length, except that where the two labels' points share a blob the lines are measured from
    ``shared`` pixels out of their points, where they leave it.
    """
    first, second = one.boxes, other.boxes
    clear = ~(
        (first[:, None, 0] < second[None, :, 2])
        & (second[None, :, 0] < first[:, None, 2])
        & (first[:, None, 1] < second[None, :, 3])
        & (second[None, :, 1] < first[:, None, 3])
    )
    both = one.has_leader[:, None] & other.has_leader[None, :]
    for lines, present, boxes, flip in (
        (_trimmed(one.leaders, pad, pad), one.has_leader, second, False),
        (_trimmed(other.leaders, pad, pad), other.has_leader, first, True),
    ):
        near = _bounds_near(lines, boxes, text_reach) & present[:, None] & (clear.T if flip else clear)
        rows, columns = np.nonzero(near)
        if not len(rows):
            continue
        hit = np.zeros(near.shape, dtype=bool)
        hit[rows, columns] = _segments_near_boxes(lines[rows], boxes[columns], text_reach)
        clear &= ~(hit.T if flip else hit)
    lines_one = _trimmed(one.leaders, max(shared, pad), pad)
    lines_other = _trimmed(other.leaders, max(shared, pad), pad)
    near = _bounds_near(lines_one, lines_other, apart) & both & clear
    rows, columns = np.nonzero(near)
    if len(rows):
        gap = _segment_gaps(lines_one[rows], lines_other[columns])
        clear[rows, columns] = gap >= apart
    return clear


class _Marks(NamedTuple):
    """The marks drawn on a panel, one row each, in pixels."""

    centres: np.ndarray  # (m, 2)
    halves: (
        np.ndarray
    )  # (m, 2) half extents: the marker's path at its size and its edge counted twice (a mitred corner)
    sizes: np.ndarray  # (m, 2) half extents of the marker's path alone
    radii: (
        np.ndarray
    )  # (m,) the radius of the largest disc about the centre that the drawn marker (edge included) covers


def _inradius(path) -> float:
    """The distance from the origin to the nearest point of ``path`` drawn as an outline (0 for a cross or a bar)."""
    nearest = np.inf
    for polygon in path.to_polygons(closed_only=False):
        start, end = polygon[:-1], polygon[1:]
        along = end - start
        length = (along**2).sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            share = np.clip(np.where(length == 0, 0.0, -(start * along).sum(axis=1) / length), 0.0, 1.0)
        nearest = min(nearest, float(np.hypot(*(start + along * share[:, None]).T).min()))
    return nearest


def _drawn_marks(ax, points: np.ndarray, to_pixels: float) -> _Marks:
    """The marks drawn on ``ax``, measured as drawn: each marker's path at its size and its edge.

    A label point that has no drawn mark is given the default marker's.
    """
    rows = []
    for line in ax.lines:
        marker = line.get_marker()
        if marker is None or str(marker).lower() in ("", " ", "none"):
            continue
        style = mpl.markers.MarkerStyle(marker, line.get_fillstyle())
        path = style.get_path().transformed(style.get_transform())
        extent = path.get_extents()
        scale = line.get_markersize() * to_pixels
        edge = line.get_markeredgewidth() * to_pixels
        size = np.maximum(np.abs(extent.p0), np.abs(extent.p1)) * scale
        radius = _inradius(path) * scale + edge / 2
        xy = np.asarray(line.get_xydata(), dtype=np.float64)
        rows += [
            (centre, size + edge, size, radius)
            for centre in line.get_transform().transform(xy[np.isfinite(xy).all(axis=1)])
        ]
    default_size = mpl.rcParams["lines.markersize"] / 2 * to_pixels
    default_edge = mpl.rcParams["lines.markeredgewidth"] * to_pixels
    drawn = np.array([row[0] for row in rows]).reshape(-1, 2)
    for point in points:
        if not len(drawn) or np.abs(drawn - point).max(axis=1).min() >= 0.5:
            rows.append(
                (
                    point,
                    np.full(2, default_size + default_edge),
                    np.full(2, default_size),
                    default_size + default_edge / 2,
                )
            )
    return _Marks(
        np.array([row[0] for row in rows]).reshape(-1, 2),
        np.array([row[1] for row in rows]).reshape(-1, 2),
        np.array([row[2] for row in rows]).reshape(-1, 2),
        np.array([row[3] for row in rows]),
    )


def _place_labels(fig: Figure, ax, labels: Sequence[_Label]) -> tuple[float, float]:
    """Annotate each label beside its point, at the nearest place that is clear of everything else on the panel.

    The layout must already be fixed (the caller draws it and sets no layout engine), so that a label drawn here
    cannot move an axes. The points never move. A label that cannot sit beside its point is moved out along a leader
    line. A place is clear when, with ``_LABEL_GAP_PIXELS`` kept free, the text lies inside the axes and touches no
    other label, no mark and no other label's leader line, and its own leader line touches no other label (its centre
    line keeps ``_LEADER_TEXT_PIXELS`` from every other label's text) and keeps ``_LEADER_APART_PIXELS`` between its
    centre line and every other leader's centre line along their whole length (two strokes, never one), except that
    leaders of labels whose points share a blob (below) are measured from where both have left it; it also keeps
    ``_LEADER_CLEAR_PIXELS`` of clear pixels from every mark that is not its own (the
    marks are measured as drawn: the marker's path, size and edge, and the leader's width). A mark within
    ``_TOUCHING_MARKS`` half-sizes of the label's own mark shares its blob: a leader starts inside the blob and is
    measured from where it leaves the own mark. A place whose leader also clears the blob's other marks by those
    pixels is preferred to every place whose leader does not run over one, and that to every place whose leader does,
    however much nearer; where every place of a label runs over one, the leader still clears every mark outside its
    blob. The measure is the drawn text's own extent, so the result holds at the figure's size and text size. The
    labels are placed by a depth-first search over their clear places, a label with few places left first and each
    label's preferred, nearest place first, restarted with a seeded order when it stalls, so the same panel always
    gets the same layout. A panel with no assignment under those bounds is retried at each looser (leader apart, leader
    to text) level of ``_LEADER_DEGRADE`` in turn, the foreign-mark clearance and the label overlap guarantees kept at
    every level, and the (apart, text) pixels of the level used are returned; a panel with none at the loosest level
    is refused.
    """
    if not labels:
        return (_LEADER_APART_PIXELS, _LEADER_TEXT_PIXELS)
    renderer = fig.canvas.get_renderer()
    to_pixels = fig.dpi / 72
    gap = _LABEL_GAP_PIXELS
    axes_box = ax.get_window_extent(renderer)
    points = np.array([label.transform.transform(label.xy) for label in labels])
    centres, halves, sizes, radii = _drawn_marks(ax, points, to_pixels)
    marks = np.concatenate([centres - halves - gap, centres + halves + gap], axis=1)
    leader_reach = _LEADER_CLEAR_PIXELS + _ANTIALIAS_PIXELS + _LEADER_WIDTH_POINTS * to_pixels / 2
    extents = np.concatenate([centres - halves, centres + halves], axis=1)
    leader_edge = _ANTIALIAS_PIXELS + _LEADER_WIDTH_POINTS * to_pixels / 2  # the pixels a leader shades about its line
    bare = np.concatenate([centres - halves - leader_edge, centres + halves + leader_edge], axis=1)
    offsets = np.array(_LABEL_OFFSETS, dtype=np.float64)
    places: list[_Places] = []
    for index, label in enumerate(labels):
        probe = ax.annotate(label.text, label.xy, xycoords=label.transform, textcoords="offset points", xytext=(0, 0))
        probe.update_positions(renderer)
        extent = mpl.text.Text.get_window_extent(probe, renderer)
        probe.remove()
        anchor = points[index] + offsets * to_pixels
        x0 = np.where(
            offsets[:, 0] == 0,
            anchor[:, 0] - extent.width / 2,
            np.where(offsets[:, 0] > 0, anchor[:, 0], anchor[:, 0] - extent.width),
        )
        boxes = np.stack(
            [
                x0 - gap,
                anchor[:, 1] - extent.height / 2 - gap,
                x0 + extent.width + gap,
                anchor[:, 1] + extent.height / 2 + gap,
            ],
            axis=1,
        )
        # the leader meets the text at the middle of the edge that faces the point
        beside = offsets[:, 0] != 0
        facing = np.stack(
            [
                np.where(beside, np.where(offsets[:, 0] > 0, x0, x0 + extent.width), x0 + extent.width / 2),
                np.where(beside, anchor[:, 1], anchor[:, 1] - np.sign(offsets[:, 1]) * extent.height / 2),
            ],
            axis=1,
        )
        has_leader = np.hypot(offsets[:, 0], offsets[:, 1]) > _LEADER_FROM
        leaders = np.concatenate([np.tile(points[index], (len(offsets), 1)), facing], axis=1)
        inside = (
            (axes_box.x0 <= boxes[:, 0])
            & (boxes[:, 2] <= axes_box.x1)
            & (axes_box.y0 <= boxes[:, 1])
            & (boxes[:, 3] <= axes_box.y1)
        )
        on_a_mark = (
            (boxes[:, None, 0] < marks[None, :, 2])
            & (marks[None, :, 0] < boxes[:, None, 2])
            & (boxes[:, None, 1] < marks[None, :, 3])
            & (marks[None, :, 1] < boxes[:, None, 3])
        ).any(axis=1)
        # the leader starts inside the label's own marks and is measured from where it leaves the discs they cover
        own = np.abs(centres - points[index]).max(axis=1) < 0.5
        step = leaders[:, 2:4] - leaders[:, 0:2]
        with np.errstate(divide="ignore", invalid="ignore"):
            leaves = radii[own].max() / np.hypot(step[:, 0], step[:, 1])
        started = leaders[:, 0:2] + step * np.minimum(leaves, 1.0)[:, None]
        outside = np.concatenate([started, leaders[:, 2:4]], axis=1)
        crossed = (_distance_to_boxes(outside, extents[~own]) < leader_reach) & has_leader[:, None]
        over = np.where(has_leader[:, None], _inside_boxes(outside, bare[~own]), -1.0)
        # a mark that overlaps the own mark is in its blob; a leader that leaves the blob clear of that mark, with the
        # clear pixels, is preferred, then one that at least does not run over it, then the one that runs over it least
        in_blob = np.hypot(*(centres[~own] - points[index]).T) < _TOUCHING_MARKS * sizes[own].max()
        run = np.maximum(over, 0.0).sum(axis=1)
        rank = np.where(~crossed.any(axis=1), 0, np.where(~(over >= 0).any(axis=1), 1, 2 + (run // _OVER_BIN_PIXELS)))
        clear_of_others = ~crossed[:, ~in_blob].any(axis=1)
        keep = np.flatnonzero(inside & ~on_a_mark & clear_of_others)
        keep = keep[np.argsort(rank[keep], kind="stable")]  # preferred places first, each nearest first
        places.append(_Places(offsets[keep], boxes[keep], leaders[keep], has_leader[keep], rank[keep]))
    count = len(labels)
    own_sizes = [sizes[np.abs(centres - point).max(axis=1) < 0.5].max() for point in points]
    own_radii = [radii[np.abs(centres - point).max(axis=1) < 0.5].max() for point in points]
    # the full contract first; a panel that has no placement under it is retried under the next looser leader bounds,
    # and refused only when the loosest level has none
    full = (_LEADER_APART_PIXELS, _LEADER_TEXT_PIXELS)
    levels = [full] + [
        level for level in _LEADER_DEGRADE if level[0] <= full[0] and level[1] <= full[1] and level != full
    ]
    chosen: dict[int, int] = {}
    clear: dict[tuple[int, int], np.ndarray] = {}

    def search(domains: dict[int, np.ndarray], budget: list[int], rng: np.random.Generator) -> bool:
        """Place a label with few places left, nearest place first, and keep the other labels' places clear of it.

        False when the places run out or the node ``budget`` does; the label is one of those within a quarter more
        places than the fewest, drawn by ``rng``, so that a restart explores another order.
        """
        if not domains:
            return True
        sizes = {index: int(mask.sum()) for index, mask in domains.items()}
        fewest = min(sizes.values())
        index = int(rng.choice([other for other, size in sizes.items() if size <= fewest * 1.25]))
        rest = {other: mask for other, mask in domains.items() if other != index}
        for place in np.flatnonzero(domains[index]):
            budget[0] -= 1
            if budget[0] < 0:
                return False
            narrowed = {
                other: mask & (clear[index, other][place] if index < other else clear[other, index][:, place])
                for other, mask in rest.items()
            }
            if all(mask.any() for mask in narrowed.values()):
                chosen[index] = int(place)
                if search(narrowed, budget, rng):
                    return True
                del chosen[index]
        return False

    free = {index: np.ones(len(place.offsets), dtype=bool) for index, place in enumerate(places)}
    # a label's preferred places are those whose leader does not run over a mark of its blob, when it has any
    preferred = {
        index: place.rank <= _CLEARED_RANK if (place.rank <= _CLEARED_RANK).any() else free[index]
        for index, place in enumerate(places)
    }
    for step, (leader_apart, leader_text_pixels) in enumerate(levels):
        last = step == len(levels) - 1

        def shared_blob(i: int, j: int, leader_apart=leader_apart) -> float:
            """The pixels out from their points where two labels' leaders may first be told apart: 0 unless the
            points share a blob."""
            apart = float(np.hypot(*(points[i] - points[j])))
            if apart < max(_TOUCHING_MARKS * max(own_sizes[i], own_sizes[j]), leader_apart):
                return apart + max(own_radii[i], own_radii[j]) + leader_edge
            return 0.0

        clear.clear()
        clear.update(
            {
                (i, j): _clear_pairs(
                    places[i],
                    places[j],
                    shared_blob(i, j),
                    leader_text_pixels - gap,  # a leader's centre line to the other label's box, grown by the gap
                    _LEADER_PAD_POINTS * to_pixels,
                    leader_apart,
                )
                for i in range(count)
                for j in range(i + 1, count)
            }
        )  # the pair matrix of labels i < j
        stages = [(free, _PLACEMENT_RESTARTS if last else _DEGRADE_RESTARTS)]
        if any((preferred[index] != free[index]).any() for index in free):
            stages.insert(0, (preferred, _PREFERRED_RESTARTS))
        found = False
        for domains, restarts in stages:
            for restart in range(restarts):
                chosen.clear()
                if search(domains, [_PLACEMENT_NODES * 2**restart], np.random.default_rng(restart)):
                    found = True
                    break
            if found:
                break
        if found:
            used = (leader_apart, leader_text_pixels)
            break
    else:
        raise ValueError("the labels have no assignment clear of one another, the marks and the leader lines")
    # a found assignment is clear but not near: move each label to its nearest place that stays clear of the others
    # (places are sorted nearest first), until none moves
    moved = True
    while moved:
        moved = False
        for index in range(count):
            allowed = np.ones(len(places[index].offsets), dtype=bool)
            for other, place in chosen.items():
                if other != index:
                    allowed &= clear[index, other][:, place] if index < other else clear[other, index][place]
            nearest = int(np.argmax(allowed))  # the chosen place is allowed, so some place is
            if nearest < chosen[index]:
                chosen[index], moved = nearest, True
    for index, place in chosen.items():
        label = labels[index]
        dx, dy = (float(v) for v in places[index].offsets[place])
        ax.annotate(
            label.text,
            label.xy,
            xycoords=label.transform,
            textcoords="offset points",
            xytext=(dx, dy),
            ha="center" if dx == 0 else "left" if dx > 0 else "right",
            va="center",
            color=label.color,
            arrowprops=(
                {
                    "arrowstyle": "-",
                    "color": label.color,
                    "linewidth": _LEADER_WIDTH_POINTS,
                    "shrinkA": 0,
                    "shrinkB": _LEADER_PAD_POINTS,
                    "relpos": (0.5, 0.0 if dy > 0 else 1.0) if dx == 0 else (0.0 if dx > 0 else 1.0, 0.5),
                }
                if places[index].has_leader[place]
                else None
            ),
            annotation_clip=False,
        )
    return used


def _gap_notes(
    fidelity: Mapping[str, Mapping[str, Sequence[float]]],
    gaps: Mapping[str, Mapping[str, Sequence[str | None]]],
    members: Sequence[str],
    targets: Sequence[float],
) -> list[str]:
    """One note per target and reason, naming every member whose fidelity is a gap there, in member order."""
    notes = []
    for index, target in enumerate(targets):
        by_reason: dict[str, list[str]] = {}
        for measure, by_member in fidelity.items():
            for member in members:
                if np.isfinite(np.asarray(by_member[member], dtype=np.float64)[index]):
                    continue
                reason = (gaps.get(measure, {}).get(member) or [None] * len(targets))[index] or "unavailable"
                if member not in by_reason.setdefault(reason, []):
                    by_reason[reason].append(member)
        notes += [
            f"{target:g}-year, {plain_label(reason)}: {', '.join(model_or_member_label(member) for member in named)}"
            for reason, named in by_reason.items()
        ]
    return notes


def cost_fidelity_figure(
    costs: Mapping[str, float],
    fidelity: Mapping[str, Mapping[str, Sequence[float]]],
    targets: Sequence[float],
    *,
    ylabel: str,
    gaps: Mapping[str, Mapping[str, Sequence[str | None]]] | None = None,
) -> Figure:
    """Fidelity against each member's median per-event TRITON-SWMM core-hours, one panel per return-period target.

    ``fidelity[measure][member]`` holds one value per target; NaN is a gap, drawn as a mark on the panel's lower edge
    with its reason from ``gaps[measure][member]`` beside it, never a number. The full member sits at its own cost.
    Every point stays at its value; labels that would coincide are moved apart along leader lines (``_place_labels``).
    A gap's mark carries its member's name, and its reason is written whole in notes under the panels, one per target
    and reason with every member it holds for, so a long reason never has to fit beside its mark.
    """
    members = list(costs)
    house_width, house_height = FIGURE_STYLE["figure.figsize"]
    fig = Figure(figsize=(house_width, house_height), layout="constrained")
    renderer = FigureCanvasAgg(fig).get_renderer()
    fig.set_label("Cost against fidelity")
    markers = dict(zip(fidelity, ALLOCATION_MARKERS, strict=False))
    gaps = gaps or {}
    notes = [
        _wrapped(note, NOTES_WIDTH_SHARE * house_width * fig.dpi, renderer, FIGURE_STYLE["font.size"])
        for note in _gap_notes(fidelity, gaps, members, targets)
    ]
    notes_inches = sum(len(note.split("\n")) for note in notes) * FIGURE_STYLE["font.size"] * LINE_SPACING / 72
    notes_inches += NOTES_PAD_INCHES if notes else 0.0
    fig.set_size_inches(house_width, house_height + notes_inches)
    share = notes_inches / fig.get_figheight()
    # the layout leaves the notes' strip free, and above it the room of the axis label drawn over that strip
    label_share = (
        (FIGURE_STYLE["axes.labelsize"] * LINE_SPACING / 72 + NOTES_PAD_INCHES) / fig.get_figheight() if notes else 0
    )
    fig.get_layout_engine().set(rect=(0, share + label_share, 1, 1 - share - label_share))
    if notes:
        fig.text(
            0.01, 0.005, "\n".join(notes), ha="left", va="bottom", color=GAP_COLOR, fontsize=FIGURE_STYLE["font.size"]
        )
    with mpl.rc_context(FIGURE_STYLE):
        axes = fig.subplots(1, len(targets), sharex=True, sharey=True, squeeze=False)[0]
        panel_labels = []
        for index, (ax, target) in enumerate(zip(axes, targets, strict=True)):
            labels: dict[tuple[str, tuple[float, float], bool], _Label] = {}  # one label per text at one point
            for measure, by_member in fidelity.items():
                display_name = plain_label(measure)
                for member in members:
                    value = np.asarray(by_member[member], dtype=np.float64)[index]
                    x = costs[member]
                    if np.isfinite(value):
                        ax.plot(x, value, marker=markers[measure], color="0.2", linestyle="", label=display_name)
                        labels.setdefault(
                            (member, (x, value), True),
                            _Label(model_or_member_label(member), (x, value), ax.transData, "0.2"),
                        )
                    else:
                        ax.plot(
                            x,
                            0,
                            marker="x",
                            color=GAP_COLOR,
                            linestyle="",
                            transform=ax.get_xaxis_transform(),
                            label=f"gap: {display_name}",
                        )
                        labels.setdefault(
                            (member, (x, 0), False),
                            _Label(model_or_member_label(member), (x, 0), ax.get_xaxis_transform(), GAP_COLOR),
                        )
            panel_labels.append((ax, list(labels.values())))
            panel_heading(ax, f"{target:g}-year")
        handles, names = axes[0].get_legend_handles_labels()
        unique = dict(zip(names, handles, strict=True))
        fig.legend(unique.values(), unique.keys(), loc="outside upper center", ncols=len(unique))
        seat_legend_gap(fig, fig.axes[0])
        fig.supxlabel(
            "Median per-event TRITON-SWMM core-hours at requested allocation",
            **({"y": share + 0.005} if notes else {}),
        )
        axes_pixels = (fig.get_figheight() - notes_inches) * fig.dpi
        fig.supylabel(_wrapped(plain_label(ylabel), 0.8 * axes_pixels, renderer, FIGURE_STYLE["axes.labelsize"]))
        fig.canvas.draw()  # the constrained layout settles on the axes alone, then stays as drawn
        fig.set_layout_engine("none")
        fig.leader_bounds = [_place_labels(fig, ax, labels) for ax, labels in panel_labels]
    return fig


# --- the notebook's products and their check (DR-68, DR-69, C40) -------------------------------------------

PRODUCT_VIEWS = (
    ("runtime-four-model", (WALL, CORE)),
    ("runtime-resolution", (WALL, CORE)),
    ("runtime-all-configurations", (WALL, CORE)),
    ("runtime-accumulated", (WALL, CORE)),
    ("runtime-chain-bounds", (WALL, CORE)),
    ("runtime-speedup", (WALL,)),
    ("runtime-speedup-bars", (WALL,)),
    ("runtime-triton-split", (WALL,)),
    ("runtime-cross-campaign", (CORE,)),
    ("runtime-depth-fidelity", (CORE,)),
    ("runtime-bottleneck-fidelity", (CORE,)),
)
_PROVENANCE_KEYS = (
    "manifest_sha256",
    "coverage",
    "receipt_check",
    "readiness_check",
    "notebook_03",
    "bundle_digests",
    "preparation_spend",
    "chain_summary",
)
_JOB_LAUNCHERS = re.compile(r"\b(sbatch|srun|squeue|scancel|snakemake|subprocess|os\.system|Popen)\b")


def runtime_notebook_products() -> tuple[ProductEntry, ...]:
    """The exact ordered products of notebook 05 (table T78): one image per product and view, keyed by view."""
    return tuple(
        ProductEntry(figure_cell_id(kind, (view,)), kind, (view,)) for kind, views in PRODUCT_VIEWS for view in views
    )


def _text(value) -> str:
    return "".join(value) if isinstance(value, list) else str(value)


def _nonnegative_number(value) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and np.isfinite(value) and value >= 0


def _stage_allowed(campaign: str, stage: str) -> bool:
    if campaign == "four_model":
        return stage in (STAGE_BOTH, STAGE_ONE, STAGE_CACHED, STAGE_UNIDENTIFIED)
    return campaign == "resolution" and stage in (STAGE_HYDROLOGY, STAGE_CACHED, STAGE_UNIDENTIFIED)


def _check_preparation_spend(spend, steps: Mapping[str, int]) -> None:
    if not isinstance(spend, dict) or spend.keys() != steps.keys():
        raise ValueError("Notebook 05: preparation_spend campaigns must match coverage.prepare_steps")
    for campaign, record in spend.items():
        label = f"Notebook 05: preparation_spend {campaign}"
        if not isinstance(record, dict) or record.get("scope") != LAST_ATTEMPT_SCOPE:
            raise ValueError(f"{label}: scope must identify the observed last attempts")
        count = record.get("steps")
        if type(count) is not int or count != steps[campaign]:
            raise ValueError(f"{label}: steps must match coverage.prepare_steps")
        stages = record.get("stages")
        if (
            not isinstance(stages, dict)
            or any(not _stage_allowed(campaign, stage) or type(n) is not int or n < 0 for stage, n in stages.items())
            or sum(stages.values()) != count
        ):
            raise ValueError(f"{label}: stage counts must match preparation steps")
        if not all(_nonnegative_number(record.get(key)) for key in ("span_s", "span_hours", "core_hours")):
            raise ValueError(f"{label}: spans must be finite and nonnegative")
        if not np.isclose(record["span_hours"], record["span_s"] / SECONDS_PER_HOUR):
            raise ValueError(f"{label}: span_hours must match span_s")


def _check_chain_summary(summary, groups: Mapping[str, int], spend: dict) -> None:
    if not isinstance(summary, list) or not summary:
        raise ValueError("Notebook 05: chain_summary must hold group/stage records")
    # The summary identifies groups independently of the human-readable coverage labels.
    labels = {}
    counts = {}
    stages_by_group = {}
    for row in summary:
        if not isinstance(row, dict):
            raise ValueError("Notebook 05: chain_summary must hold group/stage records")
        campaign, configuration, member, stage, label = (
            row.get(key) for key in ("campaign", "configuration", "member", "stage", "label")
        )
        if (
            not all(isinstance(value, str) for value in (campaign, configuration, member, stage, label))
            or campaign not in spend
            or configuration not in MODEL_CONFIGURATIONS.get(campaign, ())
            or label not in groups
        ):
            raise ValueError("Notebook 05: chain_summary has an unknown group")
        key = (campaign, configuration, member)
        prefix = _group_prefix(campaign, configuration, member)
        if not re.fullmatch(re.escape(prefix) + r", requested [1-9]\d* x [1-9]\d* cores", label):
            raise ValueError(f"Notebook 05: chain_summary group label disagrees with its identity: {label}")
        if labels.setdefault(key, label) != label:
            raise ValueError(f"Notebook 05: chain_summary group has inconsistent labels: {label}")
        stages = stages_by_group.setdefault(key, {})
        events = row.get("events")
        if type(events) is not int or events <= 0 or stage in stages:
            raise ValueError(f"Notebook 05: chain_summary invalid event count or duplicate group/stage: {label}")
        stages[stage] = events
        counts[label] = counts.get(label, 0) + events
        needs = CHAIN_NEEDS[configuration]
        if row.get("needs") != needs or (not needs and stage != "") or (needs and not _stage_allowed(campaign, stage)):
            raise ValueError(f"Notebook 05: chain_summary invalid needs or stage: {label}")
        status = JOB_ONLY if not needs else BOUNDED if stage in _BOUNDING_STAGES[needs] else INCOMPLETE
        if row.get("status") != status:
            raise ValueError(f"Notebook 05: chain_summary status disagrees with needs and stage: {label}")
        for measure in ("total", "median"):
            for unit in ("s", "core_hours"):
                lower_key, upper_key = f"{measure}_lower_{unit}", f"{measure}_upper_{unit}"
                lower, upper = row.get(lower_key), row.get(upper_key)
                if not _nonnegative_number(lower):
                    raise ValueError(f"Notebook 05: chain_summary {lower_key} must be finite and nonnegative: {label}")
                if status == INCOMPLETE:
                    if upper_key not in row or upper is not None:
                        raise ValueError(f"Notebook 05: chain_summary incomplete {upper_key} must be null: {label}")
                elif not _nonnegative_number(upper) or upper < lower or (status == JOB_ONLY and upper != lower):
                    raise ValueError(f"Notebook 05: chain_summary invalid {upper_key} for {status}: {label}")
    if counts != groups:
        raise ValueError("Notebook 05: chain_summary event counts must match coverage.groups")
    # Within a configuration, one chain needing preparation corresponds to one preparation step.
    # Compare each configuration independently; the shared preparation is never added across configurations.
    stage_totals = {}
    for (campaign, configuration, _member), stages in stages_by_group.items():
        if CHAIN_NEEDS[configuration]:
            total = stage_totals.setdefault((campaign, configuration), {})
            for stage, events in stages.items():
                total[stage] = total.get(stage, 0) + events
    for (campaign, configuration), counts in stage_totals.items():
        expected = {stage: count for stage, count in spend[campaign]["stages"].items() if count}
        if counts != expected:
            raise ValueError(
                f"Notebook 05: chain_summary stage counts disagree with preparation_spend: {campaign}/{configuration}"
            )


def check_cost_notebook(
    path: str | Path, *, expected_events: int = 71, prepare_steps: Mapping[str, int] | None = None
) -> None:
    """Raise ValueError unless the executed notebook 05 holds every T78 product and its provenance.

    Every product of ``runtime_notebook_products`` is one executed image cell with no other output, and no other
    ``runtime-`` figure cell exists. The provenance output (the first JSON output holding ``manifest_sha256``) records
    the manifest digest, ``coverage`` with ``expected_events`` per group and ``prepare_steps`` per campaign (71 and 426
    by default), ``receipt_check`` and ``readiness_check`` as "passed", notebook 03's parameter values, bundle
    digests, last-attempt preparation spend and conditional chain summary. The latter two are checked for internal
    consistency, not recomputed from raw logs. No code cell launches a model or a Slurm job.
    """
    steps = dict(prepare_steps or {"four_model": 71, "resolution": 426})
    cells = json.loads(Path(path).read_text(encoding="utf-8"))["cells"]
    scan = scan_cells(cells, "fast_track_eda_runtime_inventory")
    required = {entry.cell_id: entry for entry in runtime_notebook_products()}
    if missing := sorted(required.keys() - scan.figures.keys()):
        raise ValueError(f"Notebook 05: missing product image {required[missing[0]].kind} in cell {missing[0]}")
    if extra := sorted(cell for cell in scan.figures if cell.startswith("runtime-") and cell not in required):
        raise ValueError(f"Notebook 05: unexpected product cell {extra[0]}")
    if tuple(cell_id for cell_id in scan.figures if cell_id in required) != tuple(required):
        raise ValueError("Notebook 05: product cells are out of inventory order")
    for cell in cells:
        cell_id = cell.get("id")
        if cell_id in required and (len(cell["outputs"]) != 1 or scan.texts.get(cell_id)):
            raise ValueError(f"Notebook 05: product cell {cell_id} holds an output beside its image (DR-48)")
    for cell in cells:
        if cell["cell_type"] == "code" and (launch := _JOB_LAUNCHERS.search(_text(cell["source"]))):
            raise ValueError(f"Notebook 05: a cell launches a job or process ({launch.group(1)}); the study runs none")
    provenance = next(
        (
            payload
            for cell in cells
            if cell["cell_type"] == "code"
            for output in cell["outputs"]
            if isinstance(payload := output.get("data", {}).get("application/json"), dict)
            and "manifest_sha256" in payload
        ),
        None,
    )
    if provenance is None:
        raise ValueError("Notebook 05: missing provenance output holding manifest_sha256")
    if absent := [key for key in _PROVENANCE_KEYS if key not in provenance]:
        raise ValueError(f"Notebook 05: provenance lacks {absent[0]}")
    if not re.fullmatch(r"[0-9a-f]{64}", str(provenance["manifest_sha256"])):
        raise ValueError("Notebook 05: manifest_sha256 is not a sha256 digest")
    for key in ("receipt_check", "readiness_check"):
        if provenance[key] != "passed":
            raise ValueError(f"Notebook 05: {key} must be 'passed', got {provenance[key]!r}")
    coverage = provenance["coverage"]
    groups = coverage.get("groups") if isinstance(coverage, dict) else None
    if not isinstance(groups, dict) or not groups or any(count != expected_events for count in groups.values()):
        raise ValueError(f"Notebook 05: every group must hold {expected_events} events")
    if coverage.get("prepare_steps") != steps:
        raise ValueError(f"Notebook 05: prepare_steps must read {steps}, got {coverage.get('prepare_steps')!r}")
    if not isinstance(provenance["notebook_03"], dict) or not provenance["notebook_03"]:
        raise ValueError("Notebook 05: provenance lacks notebook 03's parameter values")
    digests = provenance["bundle_digests"]
    if (
        not isinstance(digests, dict)
        or not digests
        or not all(re.fullmatch(r"[0-9a-f]{64}", str(d)) for d in digests.values())
    ):
        raise ValueError("Notebook 05: bundle_digests must map each member bundle to its sha256 digest")
    _check_preparation_spend(provenance["preparation_spend"], steps)
    _check_chain_summary(provenance["chain_summary"], groups, provenance["preparation_spend"])
