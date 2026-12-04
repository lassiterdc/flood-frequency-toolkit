"""Seeded, paired hazard bootstrap with a whole-run memory preflight."""

import tracemalloc
from collections.abc import Sequence
from dataclasses import dataclass
from math import prod
from sys import getsizeof

import numpy as np
import pandas as pd
import xarray as xr

from .bundle import DEPTH_DIMS, DEPTH_FILE, EVENTS_FILE, MANIFEST_FILE, file_digest, load_bundle
from .config import ProjectConfig
from .hazard import (
    ContrastKey,
    FamilyHazard,
    HazardResult,
    Interval,
    ProjectGrid,
    pack_ci_events,
    per_event_return_periods,
    return_period_axis,
    select_xyear,
)

_FLOAT = np.dtype("float32")
_INDEX = np.dtype("int32")


@dataclass(frozen=True)
class MemoryEnvelope:
    resident_inputs: int
    retained_outputs: int
    tile_scratch: int

    @property
    def total(self) -> int:
        return self.resident_inputs + self.retained_outputs + self.tile_scratch


class VenueDecisionRequired(RuntimeError):
    def __init__(self, envelope: MemoryEnvelope, memory_budget_bytes: int):
        self.envelope = envelope
        self.memory_budget_bytes = memory_budget_bytes
        super().__init__(
            f"Hazard run needs {envelope.total:,} bytes: resident inputs={envelope.resident_inputs:,}, "
            f"retained outputs={envelope.retained_outputs:,}, tile scratch={envelope.tile_scratch:,}; "
            f"budget={memory_budget_bytes:,} bytes. Decide where to run."
        )


@dataclass(frozen=True)
class EventRecord:
    """One bundle's exposure and its events in bundle order."""

    label: str
    coverage_years: tuple[int, ...]
    events: pd.DataFrame


def shared_year_draws(seed: int, n_samples: int, record: EventRecord, *paired: EventRecord) -> np.ndarray:
    """Draw the sorted coverage roster, adapted from c1_fpm_confidence_intervals_bootstrapping.py:114."""
    roster = sorted(record.coverage_years)
    reference = dict(zip(record.events["event_id"], record.events["year"], strict=True))
    for event, year in reference.items():
        if year not in roster:
            raise ValueError(f"{record.label}: event {event} has year {year} outside the coverage roster")
    for other in paired:
        label = f"{record.label} and {other.label}"
        difference = set(roster).symmetric_difference(other.coverage_years)
        if difference:
            raise ValueError(f"{label}: coverage rosters differ at year {min(difference)}")
        mapping = dict(zip(other.events["event_id"], other.events["year"], strict=True))
        for event in dict.fromkeys((*reference, *mapping)):
            if reference.get(event) != mapping.get(event):
                raise ValueError(
                    f"{label}: event {event} has different years ({reference.get(event)}, {mapping.get(event)})"
                )
    draws = np.empty((n_samples, len(roster)), dtype=np.int64)
    for sample in range(n_samples):
        draws[sample] = np.random.default_rng([seed, sample]).choice(roster, size=len(roster), replace=True)
    return draws


def draw_event_indices(record: EventRecord, seed: int, n_samples: int) -> tuple[np.ndarray, ...]:
    """Stack the event positions of each drawn year in draw order, including repeats."""
    draws = shared_year_draws(seed, n_samples, record)
    event_years = record.events["year"].to_numpy()
    by_year = {year: np.flatnonzero(event_years == year) for year in record.coverage_years}
    return tuple(np.concatenate([by_year[year] for year in draw]) for draw in draws)


def _sample_ranks(draws, n_years, targets):
    ranks = {0: np.empty(0, dtype=np.intp)}
    targets = np.asarray(targets)[:, None]
    for indices in draws:
        count = indices.size
        if count not in ranks:
            ranks[count] = np.abs(return_period_axis(count, n_years) - targets).argmin(axis=1)
    return tuple((indices, ranks[indices.size]) for indices in draws)


@dataclass(frozen=True)
class _ProjectPlan:
    config: ProjectConfig
    grid_shape: tuple[int, int]
    n_events: int
    input_bytes: int
    contrasts: tuple[ContrastKey, ...]
    # These sample-sized plans contain event indices/ranks, never grid depths.
    samples: tuple[tuple[np.ndarray, np.ndarray], ...]


def _plan_project(
    config: ProjectConfig,
    contrasts: tuple[ContrastKey, ...],
    targets: tuple[float, ...],
    seed: int,
    n_samples: int,
) -> _ProjectPlan:
    # Read only shapes and event metadata before the budget decision; load_bundle
    # verifies the manifest and hashes the full depth file after the decision.
    with xr.open_dataset(config.bundle_dir / DEPTH_FILE, engine="netcdf4", cache=False) as dataset:
        if "peak_depth" not in dataset or dataset["peak_depth"].dims != DEPTH_DIMS:
            raise ValueError(f"{config.bundle_dir}: {DEPTH_FILE} must hold peak_depth with dimensions {DEPTH_DIMS}")
        depth = dataset["peak_depth"]
        _, n_events, ny, nx = depth.shape
        input_bytes = depth.size * depth.dtype.itemsize
    if not (n_events and ny and nx):
        raise ValueError(f"{config.bundle_dir}: {DEPTH_FILE} needs events and a nonempty grid")
    events = pd.read_csv(
        config.bundle_dir / EVENTS_FILE, usecols=["event_id", "year"], dtype={"event_id": str}, keep_default_na=False
    )
    if len(events) != n_events:
        raise ValueError(f"{config.bundle_dir}: {DEPTH_FILE} and {EVENTS_FILE} have different event counts")
    record = EventRecord(config.project, config.coverage_years, events)
    samples = _sample_ranks(draw_event_indices(record, seed, n_samples), len(record.coverage_years), targets)
    return _ProjectPlan(config, (ny, nx), n_events, input_bytes, contrasts, tuple(samples))


def _interval(shape: tuple[int, ...]) -> Interval:
    return Interval(*(np.empty(shape, dtype=_FLOAT) for _ in range(3)))


def _allocate(names, contrast_keys, n_targets, column_shape, n_events):
    shape = (n_targets, *column_shape)
    families = {}
    for family in names:
        interval = _interval(shape)
        families[family] = FamilyHazard(
            interval.point,
            interval.lower,
            interval.upper,
            np.empty(shape, dtype=_INDEX),
            np.empty((*shape, (n_events + 7) // 8), dtype=np.uint8),
        )
    return families, {contrast: _interval(shape) for contrast in contrast_keys}


def _write_bounds(samples: np.ndarray, ci_alpha: float, point: np.ndarray, lower: np.ndarray, upper: np.ndarray):
    """Write the linear quantiles from legacy c2_fpm_confidence_intervals.py:46–47."""
    lower[:], upper[:] = np.quantile(samples, (ci_alpha / 2, 1 - ci_alpha / 2), axis=0, overwrite_input=True)
    invalid = ~np.isfinite(point)
    lower[invalid] = np.nan
    upper[invalid] = np.nan


def _sample_depths(depth: np.ndarray, indices: np.ndarray, ranks: np.ndarray, out: np.ndarray) -> None:
    """Sort one draw and keep exact target ranks, from legacy __utils.py:1186 (1291–1322)."""
    if not indices.size:
        out.fill(0)
        return
    ordered = np.take(depth, indices, axis=1)
    ordered.sort(axis=1)
    out[:] = ordered[:, ranks].T


def _interval_tile(interval: Interval, start: int, stop: int):
    return tuple(
        array.reshape(array.shape[0], -1)[:, start:stop] for array in (interval.point, interval.lower, interval.upper)
    )


def _family_tile(
    depth: np.ndarray,
    result: FamilyHazard,
    samples_plan: tuple[tuple[np.ndarray, np.ndarray], ...],
    n_years: int,
    targets: tuple[float, ...],
    start: int,
    stop: int,
) -> tuple[np.ndarray, np.ndarray]:
    cells = np.array(depth[:, start:stop].T, order="C")
    invalid = ~np.isfinite(cells).all(axis=1)
    cells[invalid] = 0
    periods = per_event_return_periods(cells, n_years)
    point = result.point.reshape(len(targets), -1)[:, start:stop]
    event_index = result.event_index.reshape(len(targets), -1)[:, start:stop]
    for target_index, target in enumerate(targets):
        point[target_index], event_index[target_index] = select_xyear(cells, periods, target)
    point[:, invalid] = np.nan
    event_index[:, invalid] = -1
    del periods
    samples = np.empty((len(samples_plan), len(targets), stop - start), dtype=_FLOAT)
    for sample, (indices, ranks) in enumerate(samples_plan):
        _sample_depths(cells, indices, ranks, samples[sample])
    return cells, samples


def _run_tile(
    depths: dict[str, np.ndarray],
    families: dict[str, FamilyHazard],
    contrasts: dict[ContrastKey, Interval],
    samples_plan: tuple[tuple[np.ndarray, np.ndarray], ...],
    n_years: int,
    targets: tuple[float, ...],
    ci_alpha: float,
    start: int,
    stop: int,
):
    tile = {
        name: _family_tile(depths[name], result, samples_plan, n_years, targets, start, stop)
        for name, result in families.items()
    }
    for ((_, left), (_, right)), result in contrasts.items():
        point, lower, upper = _interval_tile(result, start, stop)
        np.subtract(
            families[left].point.reshape(len(targets), -1)[:, start:stop],
            families[right].point.reshape(len(targets), -1)[:, start:stop],
            out=point,
        )
        _write_bounds(np.subtract(tile[left][1], tile[right][1]), ci_alpha, point, lower, upper)
    for name, result in families.items():
        depth, samples = tile.pop(name)
        point, lower, upper = _interval_tile(result, start, stop)
        _write_bounds(samples, ci_alpha, point, lower, upper)
        n_bytes = result.ci_mask.shape[-1]
        packed = result.ci_mask.reshape(len(targets), -1, n_bytes)[:, start:stop]
        # Compare event values at the stored bounds' precision.
        membership_values = depth.astype(_FLOAT, copy=False)
        for target_index in range(len(targets)):
            packed[target_index] = pack_ci_events(membership_values, lower[target_index], upper[target_index])


def _bootstrap_columns(values, samples_plan, n_years, contrasts, targets, ci_alpha):
    n_events, n_columns = next(iter(values.values())).shape
    families, intervals = _allocate(values, contrasts, len(targets), (n_columns,), n_events)
    _run_tile(values, families, intervals, samples_plan, n_years, targets, ci_alpha, 0, n_columns)
    return families, intervals


def bootstrap_columns(
    values: dict[str, np.ndarray],
    record: EventRecord,
    *,
    contrasts: Sequence[ContrastKey],
    targets: Sequence[float],
    seed: int,
    n_samples: int,
    ci_alpha: float,
) -> tuple[dict[str, FamilyHazard], dict[ContrastKey, Interval]]:
    """Bootstrap aligned (event, column) arrays with the same ranks as depth tiles."""
    n_years = len(record.coverage_years)
    ranks = _sample_ranks(draw_event_indices(record, seed, n_samples), n_years, targets)
    return _bootstrap_columns(values, ranks, n_years, contrasts, tuple(targets), ci_alpha)


def memory_envelope(
    plans: Sequence[_ProjectPlan], targets: tuple[float, ...], ci_alpha: float, tile_cells: int
) -> MemoryEnvelope:
    """Price all inputs and retained outputs and measure the largest live tile scratch."""
    retained = scratch = schedules = 0
    for plan in plans:
        n_cells = prod(plan.grid_shape)
        n_families = len(plan.config.expected_families)
        retained += (
            len(targets)
            * n_cells
            * (
                (n_families + len(plan.contrasts)) * (3 * _FLOAT.itemsize)
                + n_families * (_INDEX.itemsize + (plan.n_events + 7) // 8)
            )
        )
        schedules += getsizeof(plan.samples) + sum(getsizeof(sample) + getsizeof(sample[0]) for sample in plan.samples)
        schedules += sum(getsizeof(array) for array in {id(ranks): ranks for _, ranks in plan.samples}.values())
        width = min(tile_cells, n_cells)
        fixture_cells = min(width, 64)
        depths = {
            family: np.zeros((plan.n_events, fixture_cells), dtype=_FLOAT) for family in plan.config.expected_families
        }
        families, contrasts = _allocate(depths, plan.contrasts, len(targets), (1, fixture_cells), plan.n_events)
        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        try:
            tracemalloc.reset_peak()
            before, _ = tracemalloc.get_traced_memory()
            _run_tile(
                depths,
                families,
                contrasts,
                plan.samples,
                len(plan.config.coverage_years),
                targets,
                ci_alpha,
                0,
                fixture_cells,
            )
            _, peak = tracemalloc.get_traced_memory()
        finally:
            if not was_tracing:
                tracemalloc.stop()
        scaled = ((peak - before) * width + fixture_cells - 1) // fixture_cells
        scratch = max(scratch, scaled)
    return MemoryEnvelope(sum(plan.input_bytes for plan in plans), retained, scratch + schedules)


def run_hazard(
    projects: Sequence[ProjectConfig],
    *,
    contrasts: Sequence[ContrastKey],
    targets: Sequence[float],
    seed: int,
    n_samples: int,
    ci_alpha: float,
    tile_cells: int,
    memory_budget_bytes: int,
) -> HazardResult:
    """Run the tiled hazard bootstrap and signed, paired in-project contrasts.

    A contrast is ((project, left_family), (project, right_family)), left minus right.
    The display threshold is deliberately not an input to any hazard computation.
    """
    contrasts = tuple(dict.fromkeys(contrasts))
    keys = {config.project: config.expected_families for config in projects}
    if not keys or len(keys) != len(projects):
        raise ValueError("Supply at least one project, with a unique name for each project")
    for left, right in contrasts:
        if left[0] != right[0]:
            raise ValueError(f"Cross-project contrast refused: {left!r} minus {right!r}")
        for project, family in (left, right):
            if family not in keys.get(project, ()):
                raise ValueError(f"Unknown contrast family {(project, family)!r}")
    targets = tuple(targets)
    if (
        not targets
        or not all(np.isfinite(target) and target > 0 for target in targets)
        or len(set(targets)) != len(targets)
    ):
        raise ValueError("Supply unique, positive finite return-period targets")
    if n_samples < 1 or tile_cells < 1 or not 0 < ci_alpha < 1:
        raise ValueError("n_samples and tile_cells must be positive and ci_alpha must be between zero and one")
    plans = tuple(
        _plan_project(
            config, tuple(pair for pair in contrasts if pair[0][0] == config.project), targets, seed, n_samples
        )
        for config in projects
    )
    envelope = memory_envelope(plans, targets, ci_alpha, tile_cells)
    if envelope.total > memory_budget_bytes:
        raise VenueDecisionRequired(envelope, memory_budget_bytes)

    grids, all_depths, all_families, all_contrasts = {}, {}, {}, {}
    for plan in plans:
        config = plan.config
        with load_bundle(config) as bundle:
            grids[config.project] = ProjectGrid(
                bundle.events["event_id"].to_numpy(dtype=str),
                tuple(sorted(bundle.coverage_years)),
                bundle.x,
                bundle.y,
                bundle.crs,
                file_digest(bundle.path / MANIFEST_FILE),
            )
            depths = bundle.peak_depth.to_numpy().reshape(bundle.peak_depth.shape[0], plan.n_events, -1)
            all_depths[config.project] = dict(
                zip(bundle.peak_depth.coords["family"].values.tolist(), depths, strict=True)
            )
    for plan in plans:
        project = plan.config.project
        families, contrasts_for_project = _allocate(
            all_depths[project], plan.contrasts, len(targets), plan.grid_shape, plan.n_events
        )
        for start in range(0, prod(plan.grid_shape), tile_cells):
            stop = min(start + tile_cells, prod(plan.grid_shape))
            _run_tile(
                all_depths[project],
                families,
                contrasts_for_project,
                plan.samples,
                len(plan.config.coverage_years),
                targets,
                ci_alpha,
                start,
                stop,
            )
        all_families.update(((project, name), result) for name, result in families.items())
        all_contrasts.update(contrasts_for_project)
    return HazardResult(targets, seed, n_samples, ci_alpha, grids, all_families, all_contrasts)
