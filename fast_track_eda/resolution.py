"""Compare SWMM-resolution members with the reference member by event id and element id (DR-42).

A member is one reduced bundle of the resolution store; the reference member (``full``) is the unpruned
network. Depth is paired cell by cell through ``bundle.pair_events``; network elements and links are joined
by id. An element the reference holds and the member lacks is reported as removed at this resolution, an
element held by both whose value is not finite in both is reported as having no valid result, and neither
is ever padded with zero or counted in a difference.

Every number here is a screening indicator of whether a coarser network points at the same places as the
full one. None of it tests the value of a mitigation.
"""

import tracemalloc
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import prod
from sys import getsizeof

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .bootstrap import (
    EventRecord,
    MemoryEnvelope,
    VenueDecisionRequired,
    _bootstrap_columns,
    _sample_ranks,
    draw_event_indices,
    shared_year_draws,
)
from .bundle import DEPTH_DIMS, DEPTH_FILE, EVENTS_FILE, Bundle, load_bundle, load_network, pair_events
from .config import ProjectConfig
from .exchange import _TIGHT_VARIABLES, domain_exchange_totals, exchange_return_periods
from .hazard import Interval, per_event_return_periods, select_xyear
from .network import _RULES, NetworkResult, Statistic

REMOVED = "removed at this resolution"
NO_VALID_RESULT = "no valid result"
HEAD = "head difference"
PROXY = "duration proxy"
HEAD_UNIT = "m"
PROXY_UNIT = "years"
# Status codes of a compared element, in the order a figure legend lists them.
COMPARED, REMOVED_CODE, NO_VALID_CODE = 0, 1, 2
STATUS_LABELS = {REMOVED_CODE: REMOVED, NO_VALID_CODE: NO_VALID_RESULT}
# DR-27's three exchange totals a member has on its own; the fourth needs the swmm_only family.
MEMBER_EXCHANGE_QUANTITIES = tuple(_TIGHT_VARIABLES)

_FLOAT = np.dtype("float32")
_FIXTURE_CELLS = 64


@dataclass(frozen=True)
class DepthComparison:
    """Member minus reference X-year depth on the shared grid.

    ``point`` holds the difference at every target; ``lower`` and ``upper`` hold its paired bootstrap bounds
    at the CI targets only. ``reference_depth`` and ``member_depth`` are the two X-year depths, kept so that
    a figure can hide cells below the flooding threshold and map where each member floods.
    """

    reference: str
    member: str
    targets: tuple[float, ...]
    ci_targets: tuple[float, ...]
    point: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    reference_depth: np.ndarray
    member_depth: np.ndarray
    x: np.ndarray
    y: np.ndarray
    crs: str
    coverage_years: tuple[int, ...]


@dataclass(frozen=True)
class DepthDifference:
    """Point difference of the X-year depths of two bundles of different experiments, with no interval."""

    reference: str
    other: str
    targets: tuple[float, ...]
    point: np.ndarray
    reference_depth: np.ndarray
    other_depth: np.ndarray
    x: np.ndarray
    y: np.ndarray
    crs: str
    coverage_years: tuple[int, ...]


def _targets(targets, ci_targets=()):
    targets, ci_targets = tuple(targets), tuple(ci_targets)
    if not targets or len(set(targets)) != len(targets) or any(not np.isfinite(t) or t <= 0 for t in targets):
        raise ValueError("Supply unique, positive finite return-period targets")
    if missing := [target for target in ci_targets if target not in targets]:
        raise ValueError(f"ci_targets {missing!r} are not among the targets {targets!r}")
    return targets, ci_targets


def _shape(config: ProjectConfig, family: str) -> tuple[int, int, int]:
    """Events and grid shape of a bundle's depth file, read without loading any depth."""
    import xarray as xr

    with xr.open_dataset(config.bundle_dir / DEPTH_FILE, engine="netcdf4", cache=False) as dataset:
        if "peak_depth" not in dataset or dataset["peak_depth"].dims != DEPTH_DIMS:
            raise ValueError(f"{config.bundle_dir}: {DEPTH_FILE} must hold peak_depth with dimensions {DEPTH_DIMS}")
        depth = dataset["peak_depth"]
        if family not in depth.coords["family"].values.tolist():
            raise ValueError(f"{config.bundle_dir}: {DEPTH_FILE} holds no family {family!r}")
        _, n_events, ny, nx = depth.shape
    if not (n_events and ny and nx):
        raise ValueError(f"{config.bundle_dir}: {DEPTH_FILE} needs events and a nonempty grid")
    return n_events, ny, nx


def _events(config: ProjectConfig) -> pd.DataFrame:
    return pd.read_csv(
        config.bundle_dir / EVENTS_FILE, usecols=["event_id", "year"], dtype={"event_id": str}, keep_default_na=False
    )


def _measured(function, width: int, fixture: int) -> int:
    """Peak bytes allocated by ``function`` on ``fixture`` columns, scaled to ``width`` columns."""
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        before, _ = tracemalloc.get_traced_memory()
        function()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        if not was_tracing:
            tracemalloc.stop()
    return ((peak - before) * width + fixture - 1) // fixture


def _tile_rows(nx: int, tile_cells: int) -> int:
    if tile_cells < 1:
        raise ValueError("tile_cells must be positive")
    return max(1, tile_cells // nx)


def _tile(bundle: Bundle, family: str, rows: slice, positions: np.ndarray | None) -> np.ndarray:
    """One block of grid rows as an (event, cell) float32 array, events in the order of ``positions``."""
    plane = bundle.peak_depth.sel(family=family).isel(y=rows)
    if positions is not None:
        plane = plane.isel(event=positions)
    return plane.to_numpy().reshape(plane.shape[0], -1)


def depth_envelope(
    n_events: int,
    grid_shape: tuple[int, int],
    targets: Sequence[float],
    ci_targets: Sequence[float],
    plan: tuple,
    n_years: int,
    ci_alpha: float,
    tile_cells: int,
) -> MemoryEnvelope:
    """Price a paired depth comparison before any depth is read.

    Resident inputs are the two member blocks of one tile, retained outputs the difference at every target
    and its bounds at the CI targets plus the two X-year depths, and the scratch is the peak of one bootstrap
    tile measured on a 64-column fixture and scaled to the tile width, beside the draw plan.
    """
    n_cells = prod(grid_shape)
    width = min(tile_cells, n_cells)
    fixture = min(width, _FIXTURE_CELLS)
    retained = n_cells * _FLOAT.itemsize * (3 * len(targets) + 2 * len(ci_targets))
    inputs = 2 * n_events * width * _FLOAT.itemsize
    zeros = {name: np.zeros((n_events, fixture), dtype=_FLOAT) for name in ("a", "b")}
    contrast = ((("p", "a"), ("p", "b")),)
    scratch = _measured(
        lambda: _bootstrap_columns(zeros, plan, n_years, contrast, tuple(targets), ci_alpha), width, fixture
    )
    schedules = getsizeof(plan) + sum(getsizeof(indices) + getsizeof(ranks) for indices, ranks in plan)
    return MemoryEnvelope(inputs, retained, scratch + schedules)


def compare_depth(
    reference: ProjectConfig,
    member: ProjectConfig,
    *,
    family: str = "tritonswmm",
    targets: Sequence[float],
    ci_targets: Sequence[float],
    seed: int,
    n_samples: int,
    ci_alpha: float,
    tile_cells: int,
    memory_budget_bytes: int,
) -> DepthComparison:
    """Member minus reference X-year depth per target, with paired intervals at the CI targets.

    The two bundles are paired by ``bundle.pair_events`` (same y, x, CRS and event ids, else refused naming
    the check). One draw plan over the shared coverage-year roster serves both members and every tile, so a
    bootstrap sample ranks the same years in each; ``bootstrap.bootstrap_columns`` supplies the ranks and
    the difference of each sample. Depth is read in blocks of whole grid rows and priced first: a total over
    ``memory_budget_bytes`` raises ``VenueDecisionRequired``, which names the budget.
    """
    targets, ci_targets = _targets(targets, ci_targets)
    if n_samples < 1 or not 0 < ci_alpha < 1:
        raise ValueError("n_samples must be positive and ci_alpha must be between zero and one")
    n_events, ny, nx = _shape(reference, family)
    other_events, *other_grid = _shape(member, family)
    if (n_events, ny, nx) != (other_events, *other_grid):
        raise ValueError(f"{reference.project} and {member.project}: depth shapes differ")
    record = EventRecord(reference.project, reference.coverage_years, _events(reference))
    other = EventRecord(member.project, member.coverage_years, _events(member))
    shared_year_draws(seed, 1, record, other)
    n_years = len(record.coverage_years)
    plan = _sample_ranks(draw_event_indices(record, seed, n_samples), n_years, targets)
    envelope = depth_envelope(n_events, (ny, nx), targets, ci_targets, plan, n_years, ci_alpha, tile_cells)
    if envelope.total > memory_budget_bytes:
        raise VenueDecisionRequired(envelope, memory_budget_bytes)

    ci_index = [targets.index(target) for target in ci_targets]
    rows = _tile_rows(nx, tile_cells)
    shape = (len(targets), ny, nx)
    point = np.empty(shape, dtype=_FLOAT)
    depths = {name: np.empty(shape, dtype=_FLOAT) for name in ("reference", "member")}
    lower = np.empty((len(ci_targets), ny, nx), dtype=_FLOAT)
    upper = np.empty_like(lower)
    contrast = (((member.project, "member"), (member.project, "reference")),)
    with load_bundle(reference) as left, load_bundle(member) as right:
        positions = pair_events(left, right)
        for start in range(0, ny, rows):
            block = slice(start, min(start + rows, ny))
            values = {"reference": _tile(left, family, block, None), "member": _tile(right, family, block, positions)}
            families, intervals = _bootstrap_columns(values, plan, n_years, contrast, targets, ci_alpha)
            interval = intervals[contrast[0]]
            point[:, block] = interval.point.reshape(len(targets), -1, nx)
            n_rows = block.stop - block.start  # explicit: -1 cannot infer a dimension when ci_targets is empty
            lower[:, block] = interval.lower[ci_index].reshape(len(ci_targets), n_rows, nx)
            upper[:, block] = interval.upper[ci_index].reshape(len(ci_targets), n_rows, nx)
            for name, result in families.items():
                depths[name][:, block] = result.point.reshape(len(targets), -1, nx)
        grid = (left.x.copy(), left.y.copy(), left.crs, tuple(sorted(left.coverage_years)))
    return DepthComparison(
        reference.project, member.project, targets, ci_targets, point, lower, upper, *depths.values(), *grid
    )


def _xyear(values: np.ndarray, n_years: int, targets: Sequence[float]) -> np.ndarray:
    """X-year depth of every column of an (event, cell) array; a cell with a non-finite event is NaN."""
    cells = np.array(values.T, order="C")
    invalid = ~np.isfinite(cells).all(axis=1)
    cells[invalid] = 0
    periods = per_event_return_periods(cells, n_years)
    result = np.stack([select_xyear(cells, periods, target)[0] for target in targets])
    result[:, invalid] = np.nan
    return result


def cross_experiment_difference(
    reference: ProjectConfig,
    other: ProjectConfig,
    *,
    reference_family: str,
    other_family: str,
    targets: Sequence[float],
    tile_cells: int,
    memory_budget_bytes: int,
) -> DepthDifference:
    """Other minus reference X-year depth, as a point difference, for bundles of two different experiments.

    Row R-f of table T43: the bundles must share their grid, CRS, event ids and coverage-year roster; a check
    that fails raises ``ValueError`` naming it, which the notebook shows as "unavailable: {check}". The
    difference never carries an interval, and a matching grid does not make it an infrastructure effect.
    """
    targets, _ = _targets(targets)
    n_events, ny, nx = _shape(reference, reference_family)
    if (n_events, ny, nx) != _shape(other, other_family):
        raise ValueError(f"{reference.project} and {other.project}: depth shapes differ")
    if set(reference.coverage_years) != set(other.coverage_years):
        raise ValueError(f"{reference.project} and {other.project}: coverage rosters differ")
    n_years = len(reference.coverage_years)
    width = min(tile_cells, ny * nx)
    fixture = min(width, _FIXTURE_CELLS)
    zeros = np.zeros((n_events, fixture), dtype=_FLOAT)
    retained = ny * nx * _FLOAT.itemsize * 3 * len(targets)
    scratch = _measured(lambda: _xyear(zeros, n_years, targets), width, fixture)
    envelope = MemoryEnvelope(2 * n_events * width * _FLOAT.itemsize, retained, scratch)
    if envelope.total > memory_budget_bytes:
        raise VenueDecisionRequired(envelope, memory_budget_bytes)

    rows = _tile_rows(nx, tile_cells)
    shape = (len(targets), ny, nx)
    left_depth, right_depth = np.empty(shape, dtype=_FLOAT), np.empty(shape, dtype=_FLOAT)
    with load_bundle(reference) as left, load_bundle(other) as right:
        positions = pair_events(left, right)
        for start in range(0, ny, rows):
            block = slice(start, min(start + rows, ny))
            left_depth[:, block] = _xyear(_tile(left, reference_family, block, None), n_years, targets).reshape(
                len(targets), -1, nx
            )
            right_depth[:, block] = _xyear(_tile(right, other_family, block, positions), n_years, targets).reshape(
                len(targets), -1, nx
            )
        grid = (left.x.copy(), left.y.copy(), left.crs, tuple(sorted(left.coverage_years)))
    return DepthDifference(
        reference.project, other.project, targets, right_depth - left_depth, left_depth, right_depth, *grid
    )


@dataclass(frozen=True)
class RankAgreement:
    """Spearman rank correlation of the shared elements, or the reason it is unavailable, never a number."""

    rho: float | None
    shared: int
    reason: str | None = None


def rank_agreement(reference: np.ndarray, member: np.ndarray) -> RankAgreement:
    """Spearman correlation between two aligned vectors of finite values, with their shared count.

    Fewer than three shared elements, or a vector whose values are all tied (a constant vector), is
    unavailable with the reason. It is a screening indicator of whether a coarser network points at the same
    elements, not a test of mitigation value.
    """
    reference, member = np.asarray(reference, dtype=np.float64), np.asarray(member, dtype=np.float64)
    shared = reference.size
    if shared < 3:
        return RankAgreement(None, shared, f"fewer than three shared elements ({shared})")
    if np.unique(reference).size == 1 or np.unique(member).size == 1:
        return RankAgreement(None, shared, "constant values: every shared element is tied")
    return RankAgreement(float(np.corrcoef(rankdata(reference), rankdata(member))[0, 1]), shared)


@dataclass(frozen=True)
class ElementComparison:
    """The member minus the reference on the reference's elements, one row per panel.

    ``status`` holds COMPARED, REMOVED_CODE or NO_VALID_CODE for each (panel, element); ``difference`` is
    finite only where compared. ``reference_values`` and ``member_values`` are the two inputs on the
    reference's element axis, the member's NaN where it lacks the element. ``rank`` holds one agreement per
    panel over the compared elements.
    """

    reference: str
    member: str
    panels: tuple
    element_ids: np.ndarray
    status: np.ndarray
    difference: np.ndarray
    reference_values: np.ndarray
    member_values: np.ndarray
    rank: tuple[RankAgreement, ...]


def _unique_ids(ids, label: str) -> np.ndarray:
    ids = np.asarray(ids).astype(str)
    if len(set(ids.tolist())) != ids.size:
        raise ValueError(f"{label}: duplicate element ids")
    return ids


def compare_elements(
    reference_ids,
    reference_values,
    member_ids,
    member_values,
    *,
    reference: str,
    member: str,
    panels: Sequence,
    reference_mask=None,
    member_mask=None,
) -> ElementComparison:
    """Join two (panel, element) arrays on element id and subtract; the member's elements must all be the reference's.

    A mask marks the elements that take part (a tight exchange mask, per member); an element outside its
    own member's mask has no valid result. An element absent from the member is removed, whatever the masks.
    """
    reference_ids = _unique_ids(reference_ids, reference)
    member_ids = _unique_ids(member_ids, member)
    reference_values = np.asarray(reference_values, dtype=np.float64)
    member_values = np.asarray(member_values, dtype=np.float64)
    panels = tuple(panels)
    for label, ids, values in ((reference, reference_ids, reference_values), (member, member_ids, member_values)):
        if values.shape != (len(panels), ids.size):
            raise ValueError(f"{label}: values have shape {values.shape} for {len(panels)} panels and {ids.size} ids")
    position = {element: index for index, element in enumerate(reference_ids.tolist())}
    if extra := [element for element in member_ids.tolist() if element not in position]:
        raise ValueError(f"{member}: element {extra[0]!r} is not an element of {reference} ({len(extra)} in all)")
    source = np.array([position[element] for element in member_ids.tolist()], dtype=np.intp)
    aligned = np.full(reference_values.shape, np.nan)
    aligned[:, source] = member_values
    present = np.zeros(reference_ids.size, dtype=bool)
    present[source] = True
    eligible = np.ones(reference_ids.size, dtype=bool)
    if reference_mask is not None:
        eligible &= np.asarray(reference_mask, dtype=bool)
    if member_mask is not None:
        member_eligible = np.zeros(reference_ids.size, dtype=bool)
        member_eligible[source] = np.asarray(member_mask, dtype=bool)
        eligible &= member_eligible
    compared = np.isfinite(reference_values) & np.isfinite(aligned) & eligible
    status = np.full(reference_values.shape, NO_VALID_CODE, dtype=np.int8)
    status[compared] = COMPARED
    status[:, ~present] = REMOVED_CODE
    difference = np.where(compared, aligned - reference_values, np.nan)
    rank = tuple(
        rank_agreement(reference_values[row, compared[row]], aligned[row, compared[row]]) for row in range(len(panels))
    )
    return ElementComparison(
        reference, member, panels, reference_ids, status, difference, reference_values, aligned, rank
    )


@dataclass(frozen=True)
class NetworkComparison(ElementComparison):
    family: str
    statistic: Statistic


def _coupling_mask(result: NetworkResult, project: str, size: int) -> np.ndarray:
    mask = result.projects[project].coupling_nodes
    if mask is None or mask.shape != (size,):
        raise ValueError(f"{project}: the tight coupling mask must cover its {size} nodes")
    return mask


def compare_network(
    reference: NetworkResult,
    member: NetworkResult,
    *,
    reference_project: str,
    member_project: str,
    family: str,
    statistic: Statistic,
) -> NetworkComparison:
    """Member minus reference X-year value of one statistic over the elements finite in both.

    The results are those of ``network.run_network`` for each member alone. An exchange statistic is
    compared only on the nodes each member's own tight coupling mask marks, so a pruned member's coupling
    set decides its exchange domain.
    """
    statistic = Statistic(*statistic)
    if reference.targets != member.targets:
        raise ValueError(f"{reference_project} and {member_project}: targets differ")
    arrays = []
    for result, project in ((reference, reference_project), (member, member_project)):
        key = (project, family, statistic)
        if key not in result.frequency:
            raise ValueError(f"{project}: no {family} frequency result for {statistic.variable}")
        arrays.append((result.element_ids[project, family, statistic.kind], result.frequency[key].point))
    masks = [None, None]
    if _RULES[statistic].absent == "exchange":
        masks = [
            _coupling_mask(result, project, len(ids))
            for (ids, _), result, project in zip(
                arrays, (reference, member), (reference_project, member_project), strict=True
            )
        ]
    (reference_ids, reference_values), (member_ids, member_values) = arrays
    comparison = compare_elements(
        reference_ids,
        reference_values,
        member_ids,
        member_values,
        reference=reference_project,
        member=member_project,
        panels=reference.targets,
        reference_mask=masks[0],
        member_mask=masks[1],
    )
    return NetworkComparison(**vars(comparison), family=family, statistic=statistic)


@dataclass(frozen=True)
class MetricValues:
    """One member's head difference or duration proxy in one family: (panel, link) values and their unit.

    A head difference has a panel per return-period target; the proxy has the one panel of its minimum
    exceedance return period.
    """

    metric: str
    unit: str
    link_ids: np.ndarray
    values: np.ndarray
    panels: tuple


@dataclass(frozen=True)
class SideMetrics:
    """What one member offers in one family: its proxy always, its head difference when row R-c passes."""

    proxy: MetricValues
    head: MetricValues | None = None


@dataclass(frozen=True)
class MetricComparison(ElementComparison):
    metric: str
    unit: str


def choose_metric(reference: SideMetrics, member: SideMetrics) -> str:
    """Head when both sides hold heads, else the proxy on both sides; the two are never mixed (DV-47)."""
    return HEAD if reference.head is not None and member.head is not None else PROXY


def compare_metric(
    reference: MetricValues, member: MetricValues, *, reference_name: str, member_name: str
) -> MetricComparison:
    """Member minus reference on one metric; a head difference against a proxy is refused."""
    if reference.metric != member.metric:
        raise ValueError(
            f"{reference_name} and {member_name}: mixed head and proxy comparison refused "
            f"({reference.metric!r} against {member.metric!r})"
        )
    if reference.panels != member.panels or reference.unit != member.unit:
        raise ValueError(f"{reference_name} and {member_name}: the {reference.metric} panels or units differ")
    comparison = compare_elements(
        reference.link_ids,
        reference.values,
        member.link_ids,
        member.values,
        reference=reference_name,
        member=member_name,
        panels=reference.panels,
    )
    return MetricComparison(**vars(comparison), metric=reference.metric, unit=reference.unit)


def compare_head_or_proxy(
    reference: SideMetrics, member: SideMetrics, *, reference_name: str, member_name: str
) -> MetricComparison:
    """Compare a pruned member with the reference on the metric ``choose_metric`` picks for the pair."""
    metric = choose_metric(reference, member)
    pick = (lambda side: side.head) if metric == HEAD else (lambda side: side.proxy)
    return compare_metric(pick(reference), pick(member), reference_name=reference_name, member_name=member_name)


def member_exchange_curves(
    members: Mapping[str, ProjectConfig], *, targets: Sequence[float], seed: int, n_samples: int, ci_alpha: float
) -> dict[str, dict[str, Interval]]:
    """Each member's domain-total exchange return periods over its own coupling nodes, quantity by member.

    ``domain_exchange_totals`` sums each member over the coupling set its own bundle flags, and the totals
    are compared across members as totals, never node by node. Every member ranks on the same seed.
    """
    curves: dict[str, dict[str, Interval]] = {name: {} for name in MEMBER_EXCHANGE_QUANTITIES}
    for member, config in members.items():
        totals = domain_exchange_totals(config)
        with load_network(config) as bundle:
            events = bundle.events[["event_id", "year"]]
        record = EventRecord(member, config.coverage_years, events)
        results = exchange_return_periods(totals, record, seed, n_samples, ci_alpha, targets)
        for quantity in MEMBER_EXCHANGE_QUANTITIES:
            curves[quantity][member] = results[quantity]
    return curves
