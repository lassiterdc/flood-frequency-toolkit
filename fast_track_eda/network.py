"""Return-period statistics, thresholds and paired comparisons for reduced SWMM networks."""

import json
import operator
import tracemalloc
from collections.abc import Sequence
from dataclasses import dataclass, field
from math import prod
from sys import getsizeof
from typing import NamedTuple

import netCDF4
import numpy as np
import pandas as pd
import xarray as xr

from .bootstrap import (
    EventRecord,
    MemoryEnvelope,
    VenueDecisionRequired,
    _bootstrap_columns,
    _sample_ranks,
    draw_event_indices,
)
from .bundle import EVENTS_FILE, NETWORK_FILE, load_network
from .config import ProjectConfig
from .hazard import ContrastKey, FamilyHazard, HazardResult, Interval, return_period_axis

_TIGHT, _LOOSE = "tritonswmm", "swmm_only"
_CONTRAST_LABEL = "tight minus loose framework (coupling plus engine)"
_PAIRED_LABEL = "cross-quantity: coupled exchange flow versus SWMM flooding"
_PAIRED_NOTE = (
    "The difference includes the coupling, the engine, and the definitions of the two quantities. "
    "The comparison covers only coupling nodes; stock SWMM also books overflow elsewhere."
)


class Statistic(NamedTuple):
    kind: str
    variable: str


class Threshold(NamedTuple):
    kind: str
    variable: str
    operator: str
    value: float
    coupling_nodes_only: bool


class PairedComparison(NamedTuple):
    tight: str
    loose: str
    loose_scale: float


class ThresholdPair(NamedTuple):
    family: str
    first: Threshold
    second: Threshold


@dataclass(frozen=True)
class _Rule:
    kind: str
    fate: str
    absent: str
    families: tuple[str, ...]


# T8: the fate is keyed by (element kind, variable), not by name alone.
_RULES: dict[Statistic, _Rule] = {}


def _rules(kind, variables, *, fate="frequency", absent="nan", families=(_TIGHT, _LOOSE)):
    rule = _Rule(kind, fate, absent, families)
    _RULES.update((Statistic(kind, name), rule) for name in variables.split())


_rules(
    "link",
    "max_flow flow_max link_depth_max link_volume_max max_over_full_depth max_over_full_flow "
    "max_velocity velocity_max normal_flow_limited_fraction inlet_control_fraction",
)
_rules(
    "link", "hours_full_both_ends hours_full_upstream hours_full_downstream hours_above_full_normal_flow", absent="zero"
)
_rules("link", "pump_energy pump_startups pump_total_volume pump_utilization pump_average_flow")
_rules(
    "link",
    "hours_capacity_limited capacity_last capacity_max capacity_setting_last capacity_setting_max "
    "conduit_lengthening_ratio flow_class_downstream_critical flow_class_downstream_dry flow_class_dry "
    "flow_class_subcritical flow_class_supercritical flow_class_upstream_critical flow_class_upstream_dry "
    "flow_last link_depth_last link_volume_last pump_off_curve_high pump_off_curve_low time_of_max_flow "
    "velocity_last type",
    fate="excluded",
)
_rules(
    "node",
    "depth_max head_max inflow_flow_max lateral_inflow_max lateral_inflow_vol max_depth max_hgl "
    "max_lateral_inflow max_total_inflow total_inflow_vol volume_max flooding_max average_depth",
)
_rules(
    "node",
    "hours_flooded max_flood_rate tot_flooded_vol max_ponded_depth hours_surcharged max_height_above_crown",
    absent="zero",
)
_rules(
    "node",
    "outfall_max_flow outfall_total_vol outfall_average_flow outfall_flow_frequency "
    "storage_max_fill storage_max_outflow storage_max_volume storage_average_fill storage_average_volume",
)
_rules("node", "smallest_depth_below_rim", fate="threshold", absent="no-exceedance")
_rules(
    "node",
    "depth_last flooding_last flow_balance_error flow_balance_error_volume head_last inflow_flow_last "
    "lateral_inflow_last storage_evaporation_loss storage_exfiltration_loss time_of_max_depth time_of_max_flood "
    "time_of_max_total_inflow time_of_storage_max_volume volume_last is_open_water_outfall type",
    fate="excluded",
)
_rules("node_hydro", "inflow_max total_inflow_volume", families=(_TIGHT,))
_rules("node_hydro", "time_of_inflow_max", fate="excluded")
_rules(
    "subcatchment",
    "peak_runoff total_runoff_volume total_runoff_depth runoff_coeff imperv_runoff perv_runoff total_runon",
    families=(_TIGHT,),
)
_rules("subcatchment", "total_infil total_evap total_precip", fate="excluded")
_rules(
    "node",
    "coupling_exchange_peak_to_surface coupling_exchange_peak_to_network "
    "coupling_exchange_volume_to_surface coupling_exchange_volume_to_network",
    absent="exchange",
    families=(_TIGHT,),
)
_rules(
    "node",
    "coupling_exchange_duration_to_surface coupling_exchange_volume_net",
    absent="exchange",
    families=(_TIGHT,),
)
_rules(
    "node",
    "coupling_exchange_time_of_peak_to_surface coupling_exchange_time_of_peak_to_network is_coupling_node",
    fate="excluded",
)

DEFAULT_STATISTICS = tuple(
    Statistic(kind, variable)
    for kind, variables in (
        ("link", "max_flow max_over_full_flow hours_full_both_ends max_velocity"),
        (
            "node",
            "hours_surcharged max_height_above_crown hours_flooded tot_flooded_vol "
            "coupling_exchange_peak_to_surface coupling_exchange_volume_to_surface",
        ),
    )
    for variable in variables.split()
)
DEFAULT_THRESHOLDS = (
    Threshold("link", "max_over_full_flow", ">", 1, False),
    Threshold("link", "hours_full_both_ends", ">", 0, False),
    Threshold("node", "hours_surcharged", ">", 0, False),
    Threshold("node", "hours_flooded", ">", 0, False),
    Threshold("node", "smallest_depth_below_rim", "<=", 0, True),
    Threshold("node", "coupling_exchange_peak_to_surface", ">", 0, True),
)
DEFAULT_PAIRED_COMPARISONS = (
    PairedComparison("coupling_exchange_volume_to_surface", "tot_flooded_vol", 1000),
    PairedComparison("coupling_exchange_peak_to_surface", "max_flood_rate", 1),
)
DEFAULT_THRESHOLD_PAIRS = (ThresholdPair(_TIGHT, *DEFAULT_THRESHOLDS[-2:]),)
_OPERATORS = {">": operator.gt, ">=": operator.ge, "<": operator.lt, "<=": operator.le}


@dataclass(frozen=True)
class AbsentItem:
    project: str
    collection: str
    item: Statistic | Threshold | PairedComparison | ThresholdPair
    variable: str


@dataclass(frozen=True)
class NetworkProject:
    event_ids: np.ndarray
    coverage_years: tuple[int, ...]
    families: tuple[str, ...]
    geometry: xr.Dataset
    coupling_nodes: np.ndarray | None


@dataclass(frozen=True)
class NetworkContrast(Interval):
    excludes_zero: np.ndarray
    label: str
    note: str = ""


# Class codes 0–3 correspond to the names below; -1 is outside the joint domain.
AGREEMENT_CLASSES = ("neither", "second only", "first only", "both")


@dataclass(frozen=True)
class ThresholdAgreement:
    classes: np.ndarray
    counts: dict[str, int]
    both_periods: np.ndarray


@dataclass
class NetworkResult:
    targets: tuple[float, ...]
    projects: dict[str, NetworkProject] = field(default_factory=dict)
    frequency: dict[tuple[str, str, Statistic], FamilyHazard] = field(default_factory=dict)
    element_ids: dict[tuple[str, str, str], np.ndarray] = field(default_factory=dict)
    statistics: dict[str, tuple[Statistic, ...]] = field(default_factory=dict)
    contrasts: dict[tuple[ContrastKey, Statistic], NetworkContrast] = field(default_factory=dict)
    thresholds: dict[tuple[str, str, Threshold], Interval] = field(default_factory=dict)
    threshold_contrasts: dict[tuple[ContrastKey, Threshold], ThresholdAgreement] = field(default_factory=dict)
    paired_comparisons: dict[tuple[str, PairedComparison], NetworkContrast] = field(default_factory=dict)
    threshold_pairs: dict[tuple[str, ThresholdPair], ThresholdAgreement] = field(default_factory=dict)
    absent: list[AbsentItem] = field(default_factory=list)


@dataclass(frozen=True)
class _Variable:
    group: str
    shape: tuple[int, int]
    nbytes: int


@dataclass(frozen=True)
class _Plan:
    config: ProjectConfig
    variables: dict[str, dict[Statistic, _Variable]]
    statistics: tuple[Statistic, ...]
    thresholds: dict[str, tuple[Threshold, ...]]
    comparisons: tuple[PairedComparison, ...]
    threshold_pairs: tuple[ThresholdPair, ...]
    contrasts: tuple[ContrastKey, ...]
    absent: list[AbsentItem]
    input_bytes: int
    retained_bytes: int
    event_count: int
    draws: tuple[np.ndarray, ...]
    ranks: tuple[tuple[np.ndarray, np.ndarray], ...]


def _metadata(config):
    variables = {family: {} for family in config.network_families}
    inputs = geometry_bytes = 0
    with netCDF4.Dataset(config.bundle_dir / NETWORK_FILE) as source:
        for family, table in variables.items():
            for group_name, group in source[family].groups.items():
                path = f"/{family}/{group_name}"
                strings = json.loads(getattr(group, "numpy_string_dtypes", "{}"))
                for name, variable in group.variables.items():
                    dims = variable.dimensions
                    if (
                        name in {"event_id", "link_id", "node_id", "subcatchment_id", "coupling_node"}
                        and len(dims) == 1
                    ):
                        inputs += _variable_bytes(variable, strings)
                    if len(dims) != 2 or dims[0] != "event" or dims[1] not in {"link", "node", "subcatchment"}:
                        continue
                    kind = "node_hydro" if group_name == "swmm_node_hydro" and dims[1] == "node" else dims[1]
                    statistic = Statistic(kind, name)
                    if statistic not in _RULES:
                        raise ValueError(f"{config.project}:{path}: {name} has no fate in T8")
                    if _RULES[statistic].fate != "excluded":
                        if family not in _RULES[statistic].families:
                            raise ValueError(f"{config.project}:{path}: T8 does not assign {name} to {family}")
                        table[statistic] = _Variable(path, variable.shape, _variable_bytes(variable, strings))
        geometry = source["geometry"]
        strings = json.loads(getattr(geometry, "numpy_string_dtypes", "{}"))
        geometry_bytes = sum(_variable_bytes(var, strings) for var in geometry.variables.values())
        inputs += geometry_bytes
        if _TIGHT in variables:
            geometry_bytes += source[_TIGHT]["swmm_node_coupling"]["coupling_node"].size
        # Element ids are retained once per family and element kind.
        axes = {
            (family, statistic.kind): (var.group, statistic.kind)
            for family, table in variables.items()
            for statistic, var in table.items()
        }
        for path, kind in axes.values():
            group = source[path]
            axis = group[f"{_dimension(kind)}_id"]
            geometry_bytes += _variable_bytes(axis, json.loads(getattr(group, "numpy_string_dtypes", "{}")))
    return variables, inputs, geometry_bytes


def _variable_bytes(variable, strings):
    dtype = np.dtype(strings.get(variable.name, variable.dtype))
    return prod(variable.shape) * dtype.itemsize


def _dimension(kind):
    return "node" if kind == "node_hydro" else kind


def _statistic(item):
    return Statistic(item.kind, item.variable)


def _rule(statistic, item, *, frequency=False):
    rule = _RULES.get(statistic)
    allowed = {"frequency"} if frequency else {"frequency", "threshold"}
    if rule is None or rule.fate not in allowed:
        raise ValueError(
            f"{item!r}: {statistic.variable!r} is not a T8 "
            f"{'frequency ' if frequency else ''}variable for {statistic.kind}"
        )
    return rule


def _plan(config, statistics, thresholds, contrasts, comparisons, threshold_pairs, seed, n_samples, targets):
    variables, inputs, retained = _metadata(config)
    project = config.project
    for pair in contrasts:
        for _, family in pair:
            if family not in variables:
                raise ValueError(f"{pair!r}: {project} lacks network family {family}")
    absent = []
    selected = []
    applied = {family: {} for family in variables}
    kept_comparisons, kept_pairs = [], []
    reads = {(family, key) for family, table in variables.items() for key in table if _RULES[key].fate == "frequency"}
    has_exchange = any(_RULES[key].absent == "exchange" for key in variables.get(_TIGHT, ()))

    def available(tag, item, family, key):
        if key in variables.get(family, {}):
            reads.add((family, key))
            return True
        if family == _TIGHT and _RULES[key].absent == "exchange" and not has_exchange:
            absent.append(AbsentItem(project, tag, item, key.variable))
            return False
        raise ValueError(f"{project}: {item!r} needs {key.variable!r} in {family}")

    for key in statistics:
        rule = _rule(key, key, frequency=True)
        families = tuple(family for family in variables if family in rule.families)
        if not families and rule.absent == "exchange":
            families = (_TIGHT,)
        present = False
        for family in families:
            present |= available("statistics", key, family, key)
        if present:
            selected.append(key)
    for item in thresholds:
        key = _statistic(item)
        rule = _rule(key, item)
        _validate_threshold(item)
        if item.coupling_nodes_only and _TIGHT not in variables:
            raise ValueError(f"{project}: {item!r} needs a tritonswmm network family for coupling nodes")
        for family in variables:
            if family in rule.families and available("thresholds", item, family, key):
                applied[family][item] = None
    for pair in comparisons:
        tight, loose = Statistic("node", pair.tight), Statistic("node", pair.loose)
        _rule(tight, pair, frequency=True)
        _rule(loose, pair, frequency=True)
        if pair not in DEFAULT_PAIRED_COMPARISONS:
            raise ValueError(f"{project}: {pair!r} is not a T15 cross-quantity comparison")
        if available("paired_comparisons", pair, _TIGHT, tight) and available(
            "paired_comparisons", pair, _LOOSE, loose
        ):
            kept_comparisons.append(pair)
    for pair in threshold_pairs:
        for item in (pair.first, pair.second):
            _rule(_statistic(item), pair)
            _validate_threshold(item)
        if pair not in DEFAULT_THRESHOLD_PAIRS:
            raise ValueError(f"{project}: {pair!r} is not a T16 threshold pair")
        # An absent exchange makes the whole pair inapplicable, including the proxy.
        if available("threshold_pairs", pair, pair.family, _statistic(pair.second)) and available(
            "threshold_pairs", pair, pair.family, _statistic(pair.first)
        ):
            kept_pairs.append(pair)
            applied[pair.family].update(dict.fromkeys((pair.first, pair.second)))

    events = pd.read_csv(
        config.bundle_dir / EVENTS_FILE, usecols=["event_id", "year"], dtype={"event_id": str}, keep_default_na=False
    )
    n_events = len(events)
    record = EventRecord(project, config.coverage_years, events)
    draws = draw_event_indices(record, seed, n_samples)
    n_targets = len(targets)
    retained += np.asarray(events["event_id"].tolist(), dtype=str).nbytes
    for family, key in reads:
        meta = variables[family][key]
        inputs += meta.nbytes
        if _RULES[key].fate == "frequency":
            retained += n_targets * meta.shape[1] * (16 + (n_events + 7) // 8)

    def width(family, key):
        return variables[family][key].shape[1]

    def agreement_bytes(n):
        return n * (1 + 2 * 8)  # int8 class plus up to two float64 periods per element

    for (_, left), (_, right) in contrasts:
        for key in variables[left].keys() & variables[right].keys():
            if _RULES[key].fate == "frequency":
                retained += n_targets * width(left, key) * 13  # three float32s and an excludes-zero bool
        for item in applied[left].keys() & applied[right].keys():
            retained += agreement_bytes(width(left, _statistic(item)))
    retained += sum(n_targets * width(_TIGHT, Statistic("node", pair.tight)) * 13 for pair in kept_comparisons)
    retained += sum(agreement_bytes(width(pair.family, _statistic(pair.first))) for pair in kept_pairs)
    retained += sum(24 * width(family, _statistic(item)) for family, items in applied.items() for item in items)
    return _Plan(
        config,
        variables,
        tuple(selected),
        {family: tuple(items) for family, items in applied.items()},
        tuple(kept_comparisons),
        tuple(kept_pairs),
        contrasts,
        absent,
        inputs,
        retained,
        n_events,
        draws,
        _sample_ranks(draws, len(config.coverage_years), targets),
    )


def _validate_threshold(item):
    if (
        item.operator not in _OPERATORS
        or not np.isfinite(item.value)
        or (item.coupling_nodes_only and item.kind != "node")
    ):
        raise ValueError(f"Invalid network threshold {item!r}")


def _prior_bytes(prior):
    if prior is None:
        return 0
    owners = (*prior.projects.values(), *prior.families.values(), *prior.contrasts.values())
    return sum(value.nbytes for owner in owners for value in vars(owner).values() if isinstance(value, np.ndarray))


def _scratch(plan, targets, ci_alpha):
    width = max((var.shape[1] for table in plan.variables.values() for var in table.values()), default=0)
    if not width:
        return 0
    columns = min(64, width)
    fixture = np.zeros((plan.event_count, columns), dtype="float64")
    draws, ranks = plan.draws, plan.ranks
    years = len(plan.config.coverage_years)
    pair = ((plan.config.project, _TIGHT), (plan.config.project, _LOOSE))
    contrasts = plan.contrasts or ((pair,) if plan.comparisons else ())
    values = {_TIGHT: fixture, _LOOSE: fixture} if contrasts else {_TIGHT: fixture}
    tracing = tracemalloc.is_tracing()
    if not tracing:
        tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        before, _ = tracemalloc.get_traced_memory()
        _measure_frequency(values, ranks, years, contrasts, targets, ci_alpha)
        if any(plan.thresholds.values()):
            _threshold(fixture, DEFAULT_THRESHOLDS[0], "nan", None, draws, years, ci_alpha)
        if plan.comparisons:
            _paired(
                fixture,
                fixture,
                np.ones(columns, dtype=bool),
                DEFAULT_PAIRED_COMPARISONS[0],
                pair,
                ranks,
                years,
                targets,
                ci_alpha,
            )
        _, peak = tracemalloc.get_traced_memory()
    finally:
        if not tracing:
            tracemalloc.stop()
    return ((peak - before) * width + columns - 1) // columns


def _read_variable(bundle, meta, key, coupling=None):
    values = bundle.groups[meta.group][key.variable].to_numpy()
    absent = _RULES[key].absent
    if absent == "zero":
        values[np.isnan(values)] = 0
    elif absent == "exchange":
        values[:, ~coupling] = np.nan
    return values


def _measure_frequency(values, ranks, years, contrasts, targets, ci_alpha):
    families, intervals = _bootstrap_columns(values, ranks, years, contrasts, targets, ci_alpha)
    for family, result in families.items():
        # Use the selected raw value: rounded float32 points need not equal the input.
        series = values[family]
        for indices in result.event_index:
            selected = np.take_along_axis(series, indices[None, :], axis=0)
            indices[np.count_nonzero(series == selected, axis=0) != 1] = -1
    return families, intervals


def _as_contrast(interval, label, note=""):
    return NetworkContrast(
        interval.point, interval.lower, interval.upper, (interval.lower > 0) | (interval.upper < 0), label, note
    )


def _paired(tight, loose, coupling, comparison, pair, ranks, years, targets, ci_alpha):
    # A positive unit conversion commutes with selecting an order statistic in every draw.
    loose = loose * comparison.loose_scale if comparison.loose_scale != 1 else loose
    _, intervals = _bootstrap_columns({_TIGHT: tight, _LOOSE: loose}, ranks, years, (pair,), targets, ci_alpha)
    interval = intervals[pair]
    for array in (interval.point, interval.lower, interval.upper):
        array[:, ~coupling] = np.nan
    return _as_contrast(interval, _PAIRED_LABEL, _PAIRED_NOTE)


def threshold_bounds(samples: np.ndarray, ci_alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """Order-statistic bounds preserve infinity for non-exceeding draws."""
    return (
        np.quantile(samples, ci_alpha / 2, axis=0, method="lower"),
        np.quantile(samples, 1 - ci_alpha / 2, axis=0, method="higher"),
    )


def _threshold(values, item, absent, coupling, draws, n_years, ci_alpha):
    valid = (~np.isinf(values) if absent == "no-exceedance" else np.isfinite(values)).all(axis=0)
    if item.coupling_nodes_only:
        valid &= coupling
    exceeded = _OPERATORS[item.operator](values, item.value)

    def periods(counts, n):
        if not n:
            return np.full(counts.shape, np.inf)
        # Append the no-exceedance result at index n, alongside the n ranks.
        axis = np.empty(n + 1)
        axis[:n] = return_period_axis(n, n_years)
        axis[n] = np.inf
        return axis[n - counts]

    point = periods(exceeded.sum(axis=0), len(exceeded))
    samples = np.empty((len(draws), values.shape[1]))
    for index, draw in enumerate(draws):
        samples[index] = periods(exceeded[draw].sum(axis=0), len(draw))
    lower, upper = threshold_bounds(samples, ci_alpha)
    for array in (point, lower, upper):
        array[~valid] = np.nan
    return Interval(point, lower, upper)


def _agreement(first, second, first_name, second_name):
    classes = (2 * np.isfinite(first) + np.isfinite(second)).astype(np.int8)
    classes[np.isnan(first) | np.isnan(second)] = -1
    labels = ("neither", f"{second_name} only", f"{first_name} only", "both")
    counts = dict(zip(labels, np.bincount(classes[classes >= 0], minlength=4).tolist(), strict=True))
    both = classes == 3
    return ThresholdAgreement(classes, counts, np.column_stack((first[both], second[both])))


def _run_project(result, plan, ci_alpha):
    project = plan.config.project
    years = len(plan.config.coverage_years)
    with load_network(plan.config) as bundle:
        coupling = None
        if _TIGHT in bundle.families:
            coupling = (
                bundle.groups[f"/{_TIGHT}/swmm_node_coupling"]["coupling_node"].to_numpy().astype(bool, copy=False)
            )
        ids = bundle.events["event_id"].to_numpy(dtype=str)
        result.projects[project] = NetworkProject(
            ids, bundle.coverage_years, bundle.families, bundle.geometry.load(), coupling
        )
        result.statistics[project] = plan.statistics
        result.absent.extend(plan.absent)
        frequencies = {}
        threshold_items = {}
        for family, table in plan.variables.items():
            for key, meta in table.items():
                if _RULES[key].fate == "frequency":
                    frequencies.setdefault(key, {})[family] = meta
            for item in plan.thresholds[family]:
                threshold_items.setdefault(_statistic(item), {}).setdefault(family, []).append(item)
        retained_for_pairs = {}
        needs_pair = {(_TIGHT, Statistic("node", pair.tight)) for pair in plan.comparisons} | {
            (_LOOSE, Statistic("node", pair.loose)) for pair in plan.comparisons
        }
        for key in dict.fromkeys((*frequencies, *threshold_items)):
            freq = frequencies.get(key, {})
            requested = threshold_items.get(key, {})
            values = {}
            for family in dict.fromkeys((*freq, *requested)):
                meta = plan.variables[family][key]
                axis = (project, family, key.kind)
                if axis not in result.element_ids:
                    result.element_ids[axis] = bundle.groups[meta.group][f"{_dimension(key.kind)}_id"].to_numpy()
                data = _read_variable(bundle, meta, key, coupling)
                if family in freq:
                    values[family] = data
                if (family, key) in needs_pair:
                    retained_for_pairs[family, key] = data
                for item in requested.get(family, ()):
                    result.thresholds[project, family, item] = _threshold(
                        data, item, _RULES[key].absent, coupling, plan.draws, years, ci_alpha
                    )
            if values:
                contrasts = tuple(pair for pair in plan.contrasts if all(family in values for _, family in pair))
                families, intervals = _measure_frequency(values, plan.ranks, years, contrasts, result.targets, ci_alpha)
                result.frequency.update(((project, family, key), value) for family, value in families.items())
                result.contrasts.update(
                    ((pair, key), _as_contrast(value, _CONTRAST_LABEL)) for pair, value in intervals.items()
                )
        for comparison in plan.comparisons:
            tight = retained_for_pairs[_TIGHT, Statistic("node", comparison.tight)]
            loose = retained_for_pairs[_LOOSE, Statistic("node", comparison.loose)]
            pair = ((project, _TIGHT), (project, _LOOSE))
            result.paired_comparisons[project, comparison] = _paired(
                tight, loose, coupling, comparison, pair, plan.ranks, years, result.targets, ci_alpha
            )
    for pair in plan.contrasts:
        (_, left), (_, right) = pair
        right_items = set(plan.thresholds[right])
        for item in plan.thresholds[left]:
            if item in right_items:
                result.threshold_contrasts[pair, item] = _agreement(
                    result.thresholds[project, left, item].point,
                    result.thresholds[project, right, item].point,
                    "tight",
                    "loose",
                )
    for pair in plan.threshold_pairs:
        result.threshold_pairs[project, pair] = _agreement(
            result.thresholds[project, pair.family, pair.first].point,
            result.thresholds[project, pair.family, pair.second].point,
            "proxy",
            "exchange",
        )


def run_network(
    projects: Sequence[ProjectConfig],
    *,
    prior: HazardResult | None,
    statistics: Sequence[Statistic],
    thresholds: Sequence[Threshold],
    contrasts: Sequence[ContrastKey],
    targets: Sequence[float],
    seed: int,
    n_samples: int,
    ci_alpha: float,
    memory_budget_bytes: int,
    paired_comparisons: Sequence[PairedComparison] = (),
    threshold_pairs: Sequence[ThresholdPair] = (),
) -> NetworkResult:
    """Compute all available T8 frequencies; statistics selects the subset to show."""
    keys = {config.project for config in projects}
    if not keys or len(keys) != len(projects):
        raise ValueError("Supply at least one project, with a unique name for each project")
    contrasts = tuple(dict.fromkeys(contrasts))
    for left, right in contrasts:
        if left[0] != right[0]:
            raise ValueError(f"Cross-project network contrast refused: {left!r} minus {right!r}")
        if left[0] not in keys or (left[1], right[1]) != (_TIGHT, _LOOSE):
            raise ValueError(
                "Network contrast must be tritonswmm minus swmm_only within a supplied project: "
                f"{left!r} minus {right!r}"
            )
    targets = tuple(targets)
    if not targets or len(set(targets)) != len(targets) or any(not np.isfinite(x) or x <= 0 for x in targets):
        raise ValueError("Supply unique, positive finite return-period targets")
    if n_samples < 1 or not 0 < ci_alpha < 1:
        raise ValueError("n_samples must be positive and ci_alpha must be between zero and one")
    statistics = tuple(dict.fromkeys(Statistic(*item) for item in statistics))
    thresholds = tuple(dict.fromkeys(Threshold(*item) for item in thresholds))
    paired_comparisons = tuple(dict.fromkeys(PairedComparison(*item) for item in paired_comparisons))
    threshold_pairs = tuple(
        dict.fromkeys(
            ThresholdPair(family, Threshold(*left), Threshold(*right)) for family, left, right in threshold_pairs
        )
    )
    plans = []
    for config in projects:
        project_contrasts = tuple(pair for pair in contrasts if pair[0][0] == config.project)
        if not config.network_families:
            if project_contrasts:
                raise ValueError(f"{config.project} lacks the network families for {project_contrasts!r}")
            for item in thresholds:
                if item.coupling_nodes_only:
                    raise ValueError(f"{config.project}: {item!r} needs a tritonswmm network family for coupling nodes")
            continue
        plans.append(
            _plan(
                config,
                statistics,
                thresholds,
                project_contrasts,
                paired_comparisons,
                threshold_pairs,
                seed,
                n_samples,
                targets,
            )
        )
    schedules = sum(
        getsizeof(plan.draws)
        + sum(map(getsizeof, plan.draws))
        + getsizeof(plan.ranks)
        + sum(map(getsizeof, plan.ranks))
        + sum(map(getsizeof, {id(rank): rank for _, rank in plan.ranks}.values()))
        for plan in plans
    )
    envelope = MemoryEnvelope(
        sum(plan.input_bytes for plan in plans),
        _prior_bytes(prior) + sum(plan.retained_bytes for plan in plans),
        schedules + max((_scratch(plan, targets, ci_alpha) for plan in plans), default=0),
    )
    if envelope.total > memory_budget_bytes:
        raise VenueDecisionRequired(envelope, memory_budget_bytes)
    result = NetworkResult(targets)
    for plan in plans:
        _run_project(result, plan, ci_alpha)
    return result


def network_xyear_event_ids(result, project, family, statistic, target):
    """Element-ordered event IDs; ties and out-of-domain elements have no event ID."""
    index = result.frequency[project, family, Statistic(*statistic)].event_index[result.targets.index(target)]
    return np.concatenate((result.projects[project].event_ids, [""]))[index]


def network_ci_event_ids(result, project, family, statistic, target, element):
    """The events in one element's CI, in events.csv order (element ID or positional index)."""
    statistic = Statistic(*statistic)
    if isinstance(element, str):
        axes = result.element_ids[project, family, statistic.kind]
        matches = np.flatnonzero(axes == element)
        if not matches.size:
            raise KeyError(element)
        element = matches.item()
    events = result.projects[project].event_ids
    packed = result.frequency[project, family, statistic].ci_mask[result.targets.index(target), element]
    return events[np.unpackbits(packed, count=len(events)).view(np.bool_)].tolist()
