"""Attribution of combined depths and network points to their pluvial and coastal drivers."""

import json
import math
from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field, fields, is_dataclass, replace

import netCDF4
import numpy as np
import pandas as pd

from .bootstrap import MemoryEnvelope, VenueDecisionRequired
from .bundle import DEPTH_FILE, EVENTS_FILE, MANIFEST_FILE, NETWORK_FILE, load_bundle, load_network, pair_events
from .config import ProjectConfig
from .hazard import HazardResult, depth_visible
from .network import _RULES, NetworkResult, Statistic, _read_variable, network_xyear_event_ids
from .products import (
    EXCEEDANCE_CLASSES,
    NEGATIVE_EVENT_COLUMNS,
    POPULATIONS,
    PopulationArray,
    SensitivitySet,
    VariantArray,
    population_arrays,
    population_bytes_per_cell,
    variant_arrays,
    variant_bytes_per_cell,
    variant_name,
)

_SPREADS = ("iqr", "mad", "std")
_COUPLING_GROUP = "/tritonswmm/swmm_node_coupling"
_COUPLING_VARIABLE = "coupling_node"

# T6 reason codes of the network point attribution; zero is an eligible point.
_EMPTY_ID = 1
_NONFINITE = 2
_ZERO_COMBINED = 3

# T6 codes of the any-map and the share-map.
_NOT_MARKED = 0
_MARKED = 1
_UNCLASSIFIED = 2
_OUTSIDE_DOMAIN = 3

# T6 codes of the driver map.
_NEITHER = 0
_PLUVIAL_ONLY = 1
_COASTAL_ONLY = 2
_BOTH = 3
_DRIVER_UNCLASSIFIED = 4
_DRIVER_OUTSIDE_DOMAIN = 5

# T6 codes of the point exceedance map (0 to 3 follow EXCEEDANCE_CLASSES) and of the dominance map.
_BELOW_THRESHOLD = 4
_PLUVIAL_DOMINANT = 0
_COASTAL_DOMINANT = 1
_COMPOUND_DOMINANT = 2
_TIE = 3

# DR-30: the fixed bins of the negative-compound histograms.
# DR-55: the codes of a multi-event population: 0 pluvial, 1 coastal, 2 combined and, in the share class, 3 tie. The
# light grey (no flooded event) is the code just above the last class of each array; 5 is the dark grey (outside).
_CLASS_NO_FLOOD = 4
# The population classification has three classes, so its light grey is code 3 (the landed multi_event_class_map
# refuses an in-domain code above 3); the share class has four classes (tie 3), so its light grey is 4.
_POPULATION_NO_FLOOD = 3
_CLASS_OUTSIDE = 5
# DR-54 (contract pin of chunk 1b.3): the class codes of event_classes. 0 pluvial, 1 coastal, 2 compound, 3 each alone
# (four-class array) or an exact tie (dominance array); the code just above the last class of an array marks a cell
# whose combined depth is below the threshold.
_EVENT_BELOW = (4, 3, 4)
# DR-57: the deeper single-driver run of a negative cell-event; 3 marks a cell that is not negative.
PLUVIAL_DEEPER = 0
COASTAL_DEEPER = 1
BOTH_DEEPER = 2
NOT_NEGATIVE = 3
# DR-55 (G57 Q1): the half widths of the two alternative populations, the developer's values.
POPULATION_ABS_BAND_M = 0.05
POPULATION_REL_BAND = 0.10

DEFICIT_BINS = 200
DEFICIT_RANGE_M = (-1.0, 0.0)
JOINT_BINS = 200
JOINT_RANGE_M = (0.0, 5.0)
_HISTOGRAM_BYTES = DEFICIT_BINS * 8 + JOINT_BINS * JOINT_BINS * 8

# Bytes of one retained float32 fraction triple.
_FRACTION_BYTES = 3 * 4
_REASON_BYTES = 1
# Read buffers, fraction buffers, the sort work buffer and the base eligibility mask; the CI masks follow.
_TILE_BYTES_PER_CELL_EVENT = 3 * 4 + 3 * 4 + 4 + 1


@dataclass(frozen=True)
class _Source:
    """The group attribute network._read_variable reads from its metadata argument."""

    group: str


@dataclass(frozen=True)
class FamilyAttribution:
    """Retained arrays of one depth family and target, each plane on the combined grid.

    ``point`` (three fraction planes), ``exceedance`` and ``dominance`` exist at every target. The
    CI products (``median``, ``spread``, ``eligible``, the three classification maps and ``variants``)
    exist only at the run's ci_targets and are None elsewhere. ``eligible`` and the three maps are the
    base scenario's entries of ``variants``, which holds every array of table T27 by the names
    ``products.variant_name`` gives.

    Every per-cell return-period product has no value where the cell's X-year combined depth is below the base
    flooding threshold (``hazard.depth_visible``): NaN for the fractions, 0 for a count and the unclassified or
    no-event code for a class. The exceedance class map (``exceedance``) is the one exception: it keeps its
    "both single-driver simulations below" class for a cell that floods in the combined run.
    """

    median: np.ndarray | None
    spread: np.ndarray | None
    point: np.ndarray
    eligible: np.ndarray | None
    any_map: np.ndarray | None
    share_map: np.ndarray | None
    driver_map: np.ndarray | None
    exceedance: np.ndarray | None = None
    dominance: np.ndarray | None = None
    variants: dict[str, np.ndarray] = field(default_factory=dict)
    populations: dict[str, "PopulationProducts"] = field(default_factory=dict)


@dataclass(frozen=True)
class PopulationProducts:
    """The multi-event products of one population at one CI target (DR-55), each plane on the combined grid.

    ``fractions`` are the pluvial, coastal and compound fractions of the summed depths (three float32 planes).
    ``classes`` holds the classification under each event rule of ``products.EVENT_RULES`` (three uint8 planes:
    0 pluvial when every flooded event takes pluvial, 1 coastal when every one takes coastal, 2 combined otherwise,
    3 no flooded event, 5 outside the domain, which no in-domain cell takes). ``dominance_share`` is the class most
    flooded events take under the dominance rule (0 to 2, 3 a tie, 4 no flooded event, 5 outside the domain) and
    ``count`` the unique events in the population.
    """

    fractions: np.ndarray
    classes: np.ndarray
    dominance_share: np.ndarray
    count: np.ndarray


@dataclass(frozen=True)
class NetworkAttribution:
    """Point fractions and reason codes of one required key, in combined element order."""

    fractions: np.ndarray
    reasons: np.ndarray


@dataclass(frozen=True)
class NegativeCompound:
    """DR-30 accumulators of one family over its attribution domain's flooded cell-events.

    ``counts[i]`` counts, per cell, the events whose deficit max(P, K) - C exceeds ``cutoffs[i]``
    (the exact reference zero first). ``deficit_histogram`` bins C - max(P, K) of the negative cases
    on DEFICIT_BINS fixed bins over DEFICIT_RANGE_M, values below the range in the first bin;
    ``joint_histogram`` bins C (rows) against max(P, K) (columns) on JOINT_BINS fixed bins over
    JOINT_RANGE_M, values above the range in the last bin. Iteration 82 (DR-57): ``deeper_pluvial`` and
    ``deeper_coastal`` count, per cell, the flooded events whose pluvial-only (coastal-only) run is deeper than
    the combined run, dtype ``numpy.min_scalar_type(N)``; ``event_type_counts`` holds, per entry of ``event_types``
    (the event_type values of events.csv, sorted), the int64 counts of ``products.NEGATIVE_EVENT_COLUMNS``. ``counts``
    and the per-cutoff table of DR-30 are unchanged.
    """

    cutoffs: tuple[float, ...]
    counts: np.ndarray
    distinct_events: np.ndarray
    deficit_histogram: np.ndarray
    joint_histogram: np.ndarray
    deeper_pluvial: np.ndarray | None = None
    deeper_coastal: np.ndarray | None = None
    event_types: tuple[str, ...] = ()
    event_type_counts: np.ndarray | None = None


@dataclass(frozen=True)
class AttributionResult:
    """Retained attribution arrays, domain masks, the negative-compound table and the absences."""

    targets: tuple[float, ...]
    families: dict[tuple[str, float], FamilyAttribution]
    domains: dict[str, np.ndarray]
    network: dict[tuple[str, Statistic, float], NetworkAttribution]
    absent: tuple[tuple[str, str, Statistic], ...]
    negative_compound: pd.DataFrame
    ci_targets: tuple[float, ...] = ()
    sensitivity: SensitivitySet | None = None
    negative: dict[str, NegativeCompound] = field(default_factory=dict)

    def ci_product(self, family: str, target: float, name: str) -> np.ndarray:
        """One CI product of a family at a target, by name; refused outside the run's ci_targets.

        ``name`` is ``median``, ``spread``, ``eligible``, ``any_map``, ``share_map``, ``driver_map`` or a key of
        the variants (DR-11: CI products exist only at ci_targets).
        """
        if target not in self.ci_targets:
            raise ValueError(
                f"CI product {name!r} of {family!r} was requested at target {target:g}, "
                f"which is outside ci_targets {self.ci_targets!r}"
            )
        entry = self.families[family, target]
        if name in entry.variants:
            return entry.variants[name]
        if name not in ("median", "spread", "eligible", "any_map", "share_map", "driver_map"):
            raise ValueError(f"Unknown CI product {name!r}")
        return getattr(entry, name)


@dataclass(frozen=True)
class _Layout:
    """Dimensions, chunk policy and priced quantities of one attribution run."""

    project: str
    targets: tuple[float, ...]
    ci_targets: tuple[float, ...]
    ci_positions: tuple[int, ...]
    sensitivity: SensitivitySet
    variants: tuple[VariantArray, ...]
    families: tuple[str, ...]
    n_events: int
    ny: int
    nx: int
    chunk: tuple[int, int]
    caches: tuple[int, ...]
    network_keys: tuple[tuple[str, Statistic, float], ...]
    network_groups: dict[tuple[str, Statistic], str]
    network_elements: dict[tuple[str, Statistic, float], int]
    largest_variable_bytes: int
    largest_elements: int
    absent: tuple[tuple[str, str, Statistic], ...]
    resident_bytes: int
    study_area: np.ndarray
    population_arrays: tuple[PopulationArray, ...]
    abs_band_m: float
    rel_band: float
    event_types: tuple[str, ...]
    event_type_index: np.ndarray


def _require_threshold(threshold) -> None:
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError(f"threshold must be finite and positive, got {threshold!r}")


def _require_spread(spread_statistic) -> None:
    if spread_statistic not in _SPREADS:
        raise ValueError(f"spread_statistic must be one of {', '.join(_SPREADS)}; got {spread_statistic!r}")


def fractions(c, p, k, *, threshold):
    """Pluvial, coastal and compound fractions of one or more units, NaN where undefined."""
    _require_threshold(threshold)
    combined = np.asarray(c, dtype=np.float32)
    pluvial = np.asarray(p, dtype=np.float32)
    coastal = np.asarray(k, dtype=np.float32)
    eligible = np.isfinite(combined) & np.isfinite(pluvial) & np.isfinite(coastal) & (combined >= threshold)
    return _divide(combined, pluvial, coastal, eligible)


def network_fractions(c, p, k):
    """Pluvial, coastal and compound fractions of network elements, NaN where undefined."""
    combined = np.asarray(c, dtype=np.float32)
    pluvial = np.asarray(p, dtype=np.float32)
    coastal = np.asarray(k, dtype=np.float32)
    eligible = np.isfinite(combined) & np.isfinite(pluvial) & np.isfinite(coastal) & (combined != 0)
    return _divide(combined, pluvial, coastal, eligible)


def _divide(combined, pluvial, coastal, eligible):
    """The three signed fractions of DR-6, unclipped, NaN outside the eligibility mask."""
    pluvial_fraction = np.full(combined.shape, np.nan, dtype=np.float32)
    coastal_fraction = np.full(combined.shape, np.nan, dtype=np.float32)
    compound_fraction = np.full(combined.shape, np.nan, dtype=np.float32)
    np.divide(pluvial, combined, out=pluvial_fraction, where=eligible)
    np.divide(coastal, combined, out=coastal_fraction, where=eligible)
    np.subtract(combined, np.maximum(pluvial, coastal), out=compound_fraction, where=eligible)
    np.divide(compound_fraction, combined, out=compound_fraction, where=eligible)
    return pluvial_fraction, coastal_fraction, compound_fraction


def _dominance_code(pluvial_fraction, coastal_fraction, compound_fraction) -> np.ndarray:
    """The dominance class of fraction planes: the largest fraction, a negative compound fraction never winning,
    an exact tie its own class (T6). Cells whose fractions are not finite carry no meaning; the caller masks them."""
    compound_rank = np.where(compound_fraction < 0, -np.inf, compound_fraction)
    ranked = np.stack((pluvial_fraction, coastal_fraction, compound_rank))
    tied = (ranked == ranked.max(axis=0)).sum(axis=0) > 1
    return np.where(tied, _TIE, ranked.argmax(axis=0)).astype(np.uint8)


def event_classes(combined, pluvial, coastal, threshold):
    """DR-54: the three class arrays of one event's depths, each uint8 on the shape of ``combined``.

    Returns ``(threshold_four, threshold_three, dominance)``. Threshold-based four classes: 0 pluvial when only the
    pluvial-only run reaches ``threshold``, 1 coastal when only the coastal-only run does, 2 compound when neither
    does, 3 each alone when both do. Threshold-based three classes (0, 1, 2) give each alone the class of the deeper
    single-driver run, pluvial (0) when the two depths are exactly equal. Dominance: the largest of the fractions P/C,
    K/C and (C - max(P, K))/C, a negative compound fraction never winning (0, 1, 2), an exact tie its own class 3.
    A cell whose combined depth is below ``threshold`` takes the code just above the last class of its array (4, 3 and
    4), the light grey. The attribution domain is the caller's mask: a cell with a non-finite depth is also given that
    code, and the caller replaces it.
    """
    _require_threshold(threshold)
    c, p, k = (np.asarray(array, dtype=np.float32) for array in (combined, pluvial, coastal))
    with np.errstate(invalid="ignore", divide="ignore"):
        flooded = np.isfinite(c) & np.isfinite(p) & np.isfinite(k) & (c >= threshold)
        pluvial_reaches, coastal_reaches = p >= threshold, k >= threshold
        four = np.select(
            (
                pluvial_reaches & ~coastal_reaches,
                coastal_reaches & ~pluvial_reaches,
                ~pluvial_reaches & ~coastal_reaches,
            ),
            (0, 1, 2),
            3,
        ).astype(np.uint8)
        deeper = np.where(k > p, 1, 0).astype(np.uint8)
        three = np.where(four == 3, deeper, four)
        safe = np.where(flooded, c, np.float32(1))
        dominance = _dominance_code(p / safe, k / safe, (c - np.maximum(p, k)) / safe)
    return tuple(
        np.where(flooded, array, np.uint8(below)).astype(np.uint8)
        for array, below in zip((four, three, dominance), _EVENT_BELOW, strict=True)
    )


def deeper_run_classes(combined, pluvial, coastal, threshold) -> np.ndarray:
    """DR-57: per cell of one event, which single-driver run is deeper than the combined run.

    0 when only the pluvial-only run is deeper, 1 when only the coastal-only run is deeper, 2 when both are, and 3
    for a cell that is not negative: the combined run is the deepest, its depth is below ``threshold`` or a depth is
    not finite. A cell is negative exactly when its class is 0, 1 or 2.
    """
    _require_threshold(threshold)
    c, p, k = (np.asarray(array, dtype=np.float32) for array in (combined, pluvial, coastal))
    with np.errstate(invalid="ignore"):
        flooded = np.isfinite(c) & np.isfinite(p) & np.isfinite(k) & (c >= threshold)
        pluvial_deeper, coastal_deeper = flooded & (p > c), flooded & (k > c)
    return np.select(
        (pluvial_deeper & coastal_deeper, pluvial_deeper, coastal_deeper),
        (BOTH_DEEPER, PLUVIAL_DEEPER, COASTAL_DEEPER),
        NOT_NEGATIVE,
    ).astype(np.uint8)


def population_band_masks(combined, reference, *, abs_band_m, rel_band, out=None) -> np.ndarray:
    """DR-55: the two alternative populations of every cell, (2, events, cells) booleans.

    ``combined`` is (events, cells) and ``reference`` the (cells,) X-year combined depth of each cell (NaN for a
    cell with no X-year event). Row 0 holds the events whose depth lies within plus or minus ``abs_band_m`` of the
    reference, row 1 those within plus or minus ``rel_band`` times it; both bounds are inclusive and compared in
    float64. ``out`` is an optional preallocated (2, events, cells) boolean array.
    """
    combined = np.asarray(combined)
    events, cells = combined.shape
    result = np.empty((2, events, cells), dtype=bool) if out is None else out[:, :, :cells]
    reference = np.asarray(reference, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        relative = rel_band * np.abs(reference)
        for event in range(events):
            distance = np.abs(combined[event].astype(np.float64) - reference)
            np.less_equal(distance, abs_band_m, out=result[0, event])
            np.less_equal(distance, relative, out=result[1, event])
    return result


def _merge_class(result: np.ndarray, event_class: np.ndarray, flooded: np.ndarray) -> None:
    """Fold one event's class into a population classification (DR-55), whatever the order of the events.

    ``result`` starts at 3 (no flooded event): every flooded event of class 0 keeps a pluvial population pluvial, one
    of class 1 keeps a coastal population coastal, and any other class (compound, each alone, tie) or a mix makes it 2.
    """
    pluvial = flooded & (event_class == 0)
    coastal = flooded & (event_class == 1)
    other = flooded & (event_class >= 2)
    empty = result == _POPULATION_NO_FLOOD
    result[pluvial] = np.where(empty[pluvial] | (result[pluvial] == 0), 0, 2)
    result[coastal] = np.where(empty[coastal] | (result[coastal] == 1), 1, 2)
    result[other] = 2


def _manifest(config: ProjectConfig) -> dict:
    path = config.bundle_dir / MANIFEST_FILE
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"{path}: cannot read {MANIFEST_FILE}: {exc}") from exc
    if not isinstance(manifest, dict):
        raise ValueError(f"{path}: {MANIFEST_FILE} must be a mapping")
    return manifest


def _depth_families(manifest: dict) -> tuple[str, ...]:
    groups = manifest.get("groups")
    if not isinstance(groups, dict) or not groups:
        raise ValueError(f"{MANIFEST_FILE}: missing depth groups")
    families = []
    for group in groups:
        family = group.split("/", 1)[0]
        if family not in families:
            families.append(family)
    return tuple(families)


def _network_families(manifest: dict) -> tuple[str, ...]:
    info = manifest.get("network")
    families = info.get("families") if isinstance(info, dict) else None
    return tuple(families) if isinstance(families, list) else ()


def _common(*sequences: Sequence[str]) -> tuple[str, ...]:
    """The names of the first sequence that every sequence holds, in first-sequence order."""
    first, *rest = sequences
    return tuple(name for name in first if all(name in sequence for sequence in rest))


def _dimension(kind: str) -> str:
    return "node" if kind == "node_hydro" else kind


def _group_of(manifest: dict, family: str, statistic: Statistic) -> str | None:
    """The manifest group holding a network variable for one family, or None when absent."""
    info = manifest.get("network")
    groups = info.get("groups") if isinstance(info, dict) else None
    if not isinstance(groups, dict) or statistic.kind not in {"link", "node"}:
        return None
    group = f"/{family}/swmm_{statistic.kind}"
    variables = groups.get(group)
    return group if isinstance(variables, list) and statistic.variable in variables else None


def required_network_keys(manifests, statistics, targets) -> tuple[tuple[str, Statistic, float], ...]:
    """The (family, statistic, target) keys the three bundles can attribute by point."""
    manifests = tuple(manifests)
    if len(manifests) != 3:
        raise ValueError(f"required_network_keys needs the three manifests, got {len(manifests)}")
    families = _common(*(_network_families(manifest) for manifest in manifests))
    keys = []
    for item in statistics:
        statistic = Statistic(*item)
        rule = _RULES.get(statistic)
        if rule is None or rule.fate != "frequency":
            continue
        for family in families:
            if family not in rule.families:
                continue
            if any(_group_of(manifest, family, statistic) is None for manifest in manifests):
                continue
            keys.extend((family, statistic, target) for target in targets)
    return tuple(keys)


def _absent_statistics(configs, manifests, statistics) -> tuple[tuple[str, str, Statistic], ...]:
    """Requested frequency statistics an X-year product is missing for, key by key."""
    families = _common(*(_network_families(manifest) for manifest in manifests))
    absent = []
    for item in statistics:
        statistic = Statistic(*item)
        rule = _RULES.get(statistic)
        if rule is None or rule.fate != "frequency":
            continue
        for family in families:
            if family not in rule.families:
                continue
            for config, manifest in zip(configs[1:], manifests[1:], strict=True):
                if _group_of(manifest, family, statistic) is None:
                    absent.append((config.project, family, statistic))
    return tuple(absent)


def _chunk_policy(configs: Sequence[ProjectConfig]) -> tuple[tuple[int, int], tuple[int, ...]]:
    """The shared chunk window and the reader cache sizes, refused when the bundles disagree."""
    windows = []
    caches = []
    for config in configs:
        path = config.bundle_dir / DEPTH_FILE
        with netCDF4.Dataset(path) as source:
            variable = source["peak_depth"]
            chunking = variable.chunking()
            chunks = tuple(variable.shape) if chunking == "contiguous" else tuple(chunking)
            windows.append((config, (int(chunks[2]), int(chunks[3]))))
            caches.append(int(variable.get_var_chunk_cache()[0]))
    reference = windows[0][1]
    for config, window in windows[1:]:
        if window != reference:
            raise ValueError(
                f"{config.project}: {DEPTH_FILE} chunk window {window} differs from "
                f"{windows[0][0].project}'s {reference}"
            )
    return reference, tuple(caches)


def _variable_bytes(variable) -> int:
    return int(math.prod(variable.shape)) * np.dtype(variable.dtype).itemsize


def _retained_bytes(value) -> int:
    """The payload bytes of every array a result object retains."""
    if isinstance(value, np.ndarray):
        return int(value.nbytes)
    if isinstance(value, dict):
        return sum(_retained_bytes(item) for item in value.values())
    if isinstance(value, (list, tuple, set)):
        return sum(_retained_bytes(item) for item in value)
    if is_dataclass(value) and not isinstance(value, type):
        return sum(_retained_bytes(getattr(value, item.name)) for item in fields(value))
    return 0


def _require_study_area(study_area, shape: tuple[int, int]) -> np.ndarray:
    """The study area as a (y, x) boolean array of the grid's shape, refused otherwise (DR-49)."""
    array = np.asarray(study_area)
    if array.dtype != np.bool_ or array.shape != shape:
        raise ValueError(
            f"study_area must be a boolean array of the grid's shape {shape}, "
            f"got {array.dtype} with shape {array.shape}"
        )
    return array


def _require_ci_targets(ci_targets, targets) -> tuple[tuple[float, ...], tuple[int, ...]]:
    ci_targets = tuple(ci_targets)
    if not ci_targets or len(set(ci_targets)) != len(ci_targets):
        raise ValueError(f"ci_targets must be non-empty and distinct, got {ci_targets!r}")
    missing = [target for target in ci_targets if target not in targets]
    if missing:
        raise ValueError(f"ci_targets {missing!r} are not hazard targets {tuple(targets)!r}")
    return ci_targets, tuple(targets.index(target) for target in ci_targets)


def _layout(
    combined: ProjectConfig,
    coastal: ProjectConfig,
    pluvial: ProjectConfig,
    hazard: HazardResult,
    network: NetworkResult | None,
    *,
    sensitivity: SensitivitySet,
    ci_targets,
    study_area,
    network_statistics,
    population_abs_band_m=POPULATION_ABS_BAND_M,
    population_rel_band=POPULATION_REL_BAND,
) -> _Layout:
    configs = (combined, coastal, pluvial)
    manifests = tuple(_manifest(config) for config in configs)
    families = _common(*(_depth_families(manifest) for manifest in manifests))
    if not families:
        raise ValueError("The three bundles share no depth family")
    for config, manifest in zip(configs[1:], manifests[1:], strict=True):
        if manifest.get("grid") != manifests[0].get("grid"):
            raise ValueError(f"{config.project}: grid or CRS differs from {combined.project}")
    targets = tuple(hazard.targets)
    ci_targets, ci_positions = _require_ci_targets(ci_targets, targets)
    grid = hazard.projects[combined.project]
    n_events = int(grid.event_ids.size)
    ny, nx = int(grid.y.size), int(grid.x.size)
    study_area = _require_study_area(study_area, (ny, nx))
    for name, band in (("population_abs_band_m", population_abs_band_m), ("population_rel_band", population_rel_band)):
        if not np.isfinite(band) or band <= 0:
            raise ValueError(f"{name} must be finite and positive, got {band!r}")
    event_types, event_type_index = _event_types(combined, n_events)
    chunk, caches = _chunk_policy(configs)
    keys = required_network_keys(manifests, network_statistics, targets)
    groups = {}
    sizes = {}
    elements = {}
    for family, statistic, target in keys:
        groups[family, statistic] = _group_of(manifests[0], family, statistic)
        entry = None if network is None else network.frequency.get((combined.project, family, statistic))
        if entry is None:
            raise ValueError(f"Required network key {(family, statistic)!r} is missing from network.frequency")
        sizes[family, statistic] = int(entry.event_index.shape[1])
        elements[family, statistic, target] = sizes[family, statistic]
    largest_variable = 0
    largest_elements = 0
    if groups:
        for config in configs:
            with netCDF4.Dataset(config.bundle_dir / NETWORK_FILE) as source:
                for (family, statistic), group in groups.items():
                    variable = source[group][statistic.variable]
                    size = _variable_bytes(variable)
                    if size > largest_variable:
                        largest_variable = size
                        largest_elements = sizes[family, statistic]
    resident = _retained_bytes(hazard) + (0 if network is None else _retained_bytes(network))
    return _Layout(
        project=combined.project,
        targets=targets,
        ci_targets=ci_targets,
        ci_positions=ci_positions,
        sensitivity=sensitivity,
        variants=variant_arrays(sensitivity, n_events),
        families=families,
        n_events=n_events,
        ny=ny,
        nx=nx,
        chunk=(min(chunk[0], ny), min(chunk[1], nx)),
        caches=caches,
        network_keys=keys,
        network_groups=groups,
        network_elements=elements,
        largest_variable_bytes=largest_variable,
        largest_elements=largest_elements,
        absent=_absent_statistics(configs, manifests, network_statistics),
        resident_bytes=resident,
        study_area=study_area,
        population_arrays=population_arrays(n_events),
        abs_band_m=float(population_abs_band_m),
        rel_band=float(population_rel_band),
        event_types=event_types,
        event_type_index=event_type_index,
    )


def _event_types(combined: ProjectConfig, n_events: int) -> tuple[tuple[str, ...], np.ndarray]:
    """The sorted event_type values of the combined bundle's events.csv and each event's index among them (DR-57)."""
    path = combined.bundle_dir / EVENTS_FILE
    try:
        types = pd.read_csv(path, usecols=["event_type"], dtype=str, keep_default_na=False)["event_type"]
    except (OSError, ValueError) as exc:
        raise ValueError(f"{path}: cannot read the event_type column: {exc}") from exc
    if len(types) != n_events:
        raise ValueError(f"{path}: {len(types)} events, but the hazard result holds {n_events}")
    labels = tuple(sorted(types.unique()))
    return labels, np.array([labels.index(value) for value in types], dtype=np.intp)


def _terms(layout: _Layout) -> dict[str, int]:
    """Every priced term of table T8, from dimensions and the reader's policy.

    The retained terms are the nbytes of the arrays ``_FamilyState`` allocates and the tile terms those
    of the buffers ``_Attribution`` preallocates, so the price and the allocation read one list
    (``products.variant_arrays`` for the sensitivity maps).
    """
    targets = len(layout.targets)
    ci = len(layout.ci_positions)
    families = len(layout.families)
    cells = layout.ny * layout.nx
    n_events = layout.n_events
    cutoffs = len(layout.sensitivity.cutoffs)
    count_bytes = np.min_scalar_type(n_events).itemsize
    row, column = layout.chunk
    window = row * column
    variant_bytes = variant_bytes_per_cell(layout.variants)
    population_cell = population_bytes_per_cell(layout.population_arrays)
    return {
        "retained hazard and network results": layout.resident_bytes,
        "network gather": 3 * 2 * layout.largest_variable_bytes + 3 * layout.largest_elements,
        "reader policy": sum(layout.caches) + 3 * (window * 4) + window * 4,
        "retained reductions": families * cells * (targets * _FRACTION_BYTES + ci * 2 * _FRACTION_BYTES),
        "domain masks": families * cells,
        "network outputs": sum(
            element_count * (_FRACTION_BYTES + _REASON_BYTES) for element_count in layout.network_elements.values()
        ),
        "sensitivity CI maps": variant_bytes * families * ci * cells,
        "point exceedance and dominance classes": 2 * targets * families * cells,
        "negative-compound count maps": cutoffs * families * cells * count_bytes,
        "negative-compound deeper-run count maps": 2 * families * cells * count_bytes,
        "negative-compound histograms": families * _HISTOGRAM_BYTES,
        "event-type counts": families * len(layout.event_types) * len(NEGATIVE_EVENT_COLUMNS) * 8,
        "multi-event population products": population_cell * families * ci * cells,
        "tile working set": window * n_events * (_TILE_BYTES_PER_CELL_EVENT + ci) + families * cutoffs * n_events,
        "variant tile scratch": variant_bytes * families * ci * window,
        "multi-event tile scratch": population_cell * families * ci * window + 2 * window * n_events + 3 * window * 8,
    }


def _price(layout: _Layout) -> MemoryEnvelope:
    """Price the run exactly as table T8 states, from dimensions and the reader's policy."""
    terms = _terms(layout)
    resident = terms["retained hazard and network results"] + terms["network gather"] + terms["reader policy"]
    retained = sum(
        terms[name]
        for name in (
            "retained reductions",
            "domain masks",
            "network outputs",
            "sensitivity CI maps",
            "point exceedance and dominance classes",
            "negative-compound count maps",
            "negative-compound deeper-run count maps",
            "negative-compound histograms",
            "event-type counts",
            "multi-event population products",
        )
    )
    scratch = terms["tile working set"] + terms["variant tile scratch"] + terms["multi-event tile scratch"]
    return MemoryEnvelope(resident, retained, scratch)


def _tiles(ny: int, nx: int, chunk: tuple[int, int]) -> tuple[tuple[int, int, int, int], ...]:
    """The chunk windows of a grid in row-major order, narrower at the last row and column."""
    row, column = chunk
    return tuple(
        (y0, x0, min(row, ny - y0), min(column, nx - x0)) for y0 in range(0, ny, row) for x0 in range(0, nx, column)
    )


def _take(sorted_values: np.ndarray, position: np.ndarray) -> np.ndarray:
    """Per-column entries of a column-sorted (event, cell) buffer, as float64."""
    return np.take_along_axis(sorted_values, position[None, :], axis=0)[0].astype(np.float64)


def _median(sorted_values: np.ndarray, count: np.ndarray) -> np.ndarray:
    """The median of each column's first count entries, interpolated on an even count, NaN when empty."""
    safe = np.maximum(count, 1)
    median = 0.5 * (_take(sorted_values, (safe - 1) // 2) + _take(sorted_values, safe // 2))
    median[count == 0] = np.nan
    return median


def _quantile(sorted_values: np.ndarray, count: np.ndarray, share: float) -> np.ndarray:
    """A linearly interpolated quantile of each column's first count entries."""
    safe = np.maximum(count, 1)
    position = share * (safe - 1)
    lower = np.floor(position).astype(np.intp)
    upper = np.minimum(lower + 1, safe - 1)
    weight = position - lower
    return _take(sorted_values, lower) * (1 - weight) + _take(sorted_values, upper) * weight


def _spread(sorted_values: np.ndarray, count: np.ndarray, median: np.ndarray, statistic: str) -> np.ndarray:
    """The spread of each column's first count entries; the buffer is scratch for mad."""
    if statistic == "iqr":
        spread = _quantile(sorted_values, count, 0.75) - _quantile(sorted_values, count, 0.25)
    elif statistic == "mad":
        sorted_values -= median.astype(np.float32)[None, :]
        np.abs(sorted_values, out=sorted_values)
        sorted_values.sort(axis=0)
        spread = _median(sorted_values, count)
    else:
        safe = np.maximum(count, 1)
        total = np.zeros(count.shape, dtype=np.float64)
        for event in range(sorted_values.shape[0]):
            total += np.where(event < count, sorted_values[event], 0.0)
        mean = total / safe
        squares = np.zeros(count.shape, dtype=np.float64)
        for event in range(sorted_values.shape[0]):
            squares += np.where(event < count, (sorted_values[event] - mean) ** 2, 0.0)
        spread = np.sqrt(squares / safe)
    spread[count == 0] = np.nan
    return spread


def _network_reasons(ids: np.ndarray, c: np.ndarray, p: np.ndarray, k: np.ndarray) -> np.ndarray:
    """T6 reason codes of the network point attribution, zero where the point is eligible."""
    reasons = np.zeros(ids.size, dtype=np.uint8)
    empty = ids == ""
    finite = np.isfinite(c) & np.isfinite(p) & np.isfinite(k)
    reasons[~empty & ~finite] = _NONFINITE
    reasons[~empty & finite & (c == 0)] = _ZERO_COMBINED
    reasons[empty] = _EMPTY_ID
    return reasons


def _element_positions(axis: np.ndarray, wanted: np.ndarray, label) -> list[int]:
    """Positions of wanted element ids on an axis, refused on a missing or duplicate id."""
    lookup = {}
    for position, identifier in enumerate(axis):
        if identifier in lookup:
            raise ValueError(f"{label}: duplicate element id {identifier!r}")
        lookup[identifier] = position
    positions = []
    for identifier in wanted:
        if identifier not in lookup:
            raise ValueError(f"{label}: element id {str(identifier)!r} is absent")
        positions.append(lookup[identifier])
    return positions


def _event_positions(events: np.ndarray, ids: np.ndarray, label, *, empty: int | None = None) -> list[int]:
    """Positions of wanted event ids in a bundle's event order, refused when one is absent."""
    lookup = {}
    for position, identifier in enumerate(events):
        if identifier in lookup:
            raise ValueError(f"{label}: duplicate event id {identifier!r}")
        lookup[identifier] = position
    positions = []
    for identifier in ids:
        if identifier == "" and empty is not None:
            positions.append(empty)
            continue
        if identifier not in lookup:
            raise ValueError(f"{label}: event id {str(identifier)!r} is absent")
        positions.append(lookup[identifier])
    return positions


def _coupling_mask(bundle, dataset, dimension: str) -> np.ndarray:
    """One bundle's own coupling flags on a variable's element axis, refused when misaligned."""
    coupling = bundle.groups[_COUPLING_GROUP]
    flags = np.asarray(coupling[_COUPLING_VARIABLE].to_numpy(), dtype=bool)
    coordinates = coupling["node_id"].to_numpy()
    ids = dataset[f"{dimension}_id"].to_numpy()
    return flags[_element_positions(coordinates, ids, f"{bundle.path}: {_COUPLING_GROUP}")]


class _FamilyState:
    """The retained arrays and the negative-compound accumulators of one family."""

    def __init__(self, layout: _Layout):
        targets = len(layout.targets)
        ci = len(layout.ci_positions)
        ny, nx = layout.ny, layout.nx
        cutoffs = len(layout.sensitivity.cutoffs)
        self.point = np.full((targets, 3, ny, nx), np.nan, dtype=np.float32)
        self.median = np.full((ci, 3, ny, nx), np.nan, dtype=np.float32)
        self.spread = np.full((ci, 3, ny, nx), np.nan, dtype=np.float32)
        self.exceedance = np.full((targets, ny, nx), _BELOW_THRESHOLD, dtype=np.uint8)
        self.dominance = np.full((targets, ny, nx), _BELOW_THRESHOLD, dtype=np.uint8)
        self.domain = np.zeros((ny, nx), dtype=bool)
        self.variants = {array.name: np.zeros((ci, ny, nx), dtype=array.dtype) for array in layout.variants}
        self.negative_counts = np.zeros((cutoffs, ny, nx), dtype=np.min_scalar_type(layout.n_events))
        self.negative_events = np.zeros((cutoffs, layout.n_events), dtype=bool)
        self.deeper_counts = np.zeros((2, ny, nx), dtype=np.min_scalar_type(layout.n_events))
        self.event_type_counts = np.zeros((len(layout.event_types), len(NEGATIVE_EVENT_COLUMNS)), dtype=np.int64)
        self.populations = {
            array.name: np.zeros((ci, ny, nx) if array.planes == 1 else (ci, array.planes, ny, nx), dtype=array.dtype)
            for array in layout.population_arrays
        }
        for name, array in self.populations.items():
            if name.endswith("|fractions"):
                array.fill(np.nan)
        self.deficit_histogram = np.zeros(DEFICIT_BINS, dtype=np.int64)
        self.joint_histogram = np.zeros((JOINT_BINS, JOINT_BINS), dtype=np.int64)


class _Buffers:
    """The preallocated tile buffers every window is read into and evaluated from."""

    def __init__(self, n_events: int, cells: int, ci: int):
        self.alternatives = np.empty((2, n_events, cells), dtype=bool)
        self.sums = np.empty((3, cells), dtype=np.float64)
        self.combined = np.empty((n_events, cells), dtype=np.float32)
        self.pluvial = np.empty((n_events, cells), dtype=np.float32)
        self.coastal = np.empty((n_events, cells), dtype=np.float32)
        self.fractions = tuple(np.empty((n_events, cells), dtype=np.float32) for _ in range(3))
        self.work = np.empty((n_events, cells), dtype=np.float32)
        self.eligible = np.empty((n_events, cells), dtype=bool)
        self.members = np.empty((ci, n_events, cells), dtype=np.uint8)


def _bin(values: np.ndarray, low: float, high: float, bins: int) -> np.ndarray:
    """Fixed-bin indices of values, those outside [low, high] in the first or last bin."""
    index = np.floor((values.astype(np.float64) - low) / (high - low) * bins).astype(np.intp)
    return np.clip(index, 0, bins - 1)


class _Attribution:
    """One streamed evaluation of the three bundles, one chunk window at a time."""

    def __init__(
        self,
        layout: _Layout,
        bundles,
        positions,
        readers,
        hazard: HazardResult,
        *,
        spread_statistic,
    ):
        self.layout = layout
        self.positions = positions
        self.variables = [reader["peak_depth"] for reader in readers]
        self.hazard = hazard
        self.spread_statistic = spread_statistic
        window = layout.chunk[0] * layout.chunk[1]
        self.buffers = _Buffers(layout.n_events, window, len(layout.ci_positions))
        self.scratch = {
            family: {
                array.name: np.zeros((len(layout.ci_positions), window), dtype=array.dtype) for array in layout.variants
            }
            for family in layout.families
        }
        self.population_scratch = {
            family: {
                array.name: np.zeros((len(layout.ci_positions), array.planes, window), dtype=array.dtype)
                for array in layout.population_arrays
            }
            for family in layout.families
        }
        self.tiles = _tiles(layout.ny, layout.nx, layout.chunk)
        self.indices = []
        for bundle in bundles:
            families = bundle.peak_depth.coords["family"].values.tolist()
            missing = [family for family in layout.families if family not in families]
            if missing:
                raise ValueError(f"{bundle.path}: no depth family {missing[0]!r}")
            self.indices.append({family: families.index(family) for family in layout.families})
        self.states = {family: _FamilyState(layout) for family in layout.families}

    def fill_tile(self, family: str, y0: int, x0: int, hh: int, ww: int) -> None:
        """Read one chunk window of a family and fold it into the retained arrays."""
        layout = self.layout
        cells = hh * ww
        buffers = self.buffers
        coastal_positions, pluvial_positions = self.positions
        family_indices = [indices[family] for indices in self.indices]
        for event in range(layout.n_events):
            buffers.combined[event, :cells] = _plane(self.variables[0], family_indices[0], event, y0, x0, hh, ww)
            buffers.coastal[event, :cells] = _plane(
                self.variables[1], family_indices[1], coastal_positions[event], y0, x0, hh, ww
            )
            buffers.pluvial[event, :cells] = _plane(
                self.variables[2], family_indices[2], pluvial_positions[event], y0, x0, hh, ww
            )
        state = self.states[family]
        window = (slice(y0, y0 + hh), slice(x0, x0 + ww))
        with np.errstate(invalid="ignore"):
            c, p, k = buffers.combined[:, :cells], buffers.pluvial[:, :cells], buffers.coastal[:, :cells]
            inside = layout.study_area[window].reshape(-1).copy()
            for event in range(layout.n_events):
                inside &= np.isfinite(c[event]) & np.isfinite(p[event]) & np.isfinite(k[event])
            state.domain[window] = inside.reshape(hh, ww)
            self._fractions_and_negative_compound(state, c, p, k, inside, window)
            self._points(state, family, c, p, k, inside, window)
            for slot in range(len(layout.ci_positions)):
                self._ci_products(state, family, slot, c, p, k, inside, window)

    def _fractions_and_negative_compound(self, state: _FamilyState, c, p, k, inside, window) -> None:
        """Fill the fraction and base eligibility buffers and accumulate the DR-30 negative-compound counts."""
        layout = self.layout
        sensitivity = layout.sensitivity
        base_threshold = sensitivity.flooding_threshold_m
        lowest = min(sensitivity.flooding_threshold_values)
        cells = c.shape[1]
        pluvial_fraction, coastal_fraction, compound_fraction = (plane[:, :cells] for plane in self.buffers.fractions)
        counts = state.negative_counts[:, window[0], window[1]]
        for event in range(layout.n_events):
            c_event, p_event, k_event = c[event], p[event], k[event]
            usable = inside & (c_event >= lowest)
            for plane in (pluvial_fraction, coastal_fraction, compound_fraction):
                plane[event] = np.nan
            np.divide(p_event, c_event, out=pluvial_fraction[event], where=usable)
            np.divide(k_event, c_event, out=coastal_fraction[event], where=usable)
            np.subtract(c_event, np.maximum(p_event, k_event), out=compound_fraction[event], where=usable)
            np.divide(compound_fraction[event], c_event, out=compound_fraction[event], where=usable)
            flooded = inside & (c_event >= base_threshold)
            self.buffers.eligible[event, :cells] = flooded
            deficit = np.maximum(p_event, k_event) - c_event
            for position, cutoff in enumerate(sensitivity.cutoffs):
                below = flooded & (deficit > cutoff)
                counts[position] += below.reshape(counts.shape[1:])
                if below.any():
                    state.negative_events[position, event] = True
            negative = flooded & (deficit > 0)
            self._deeper_runs(state, event, p_event, k_event, c_event, flooded, window)
            if negative.any():
                bins = _bin(-deficit[negative], *DEFICIT_RANGE_M, DEFICIT_BINS)
                np.add.at(state.deficit_histogram, bins, 1)
            if flooded.any():
                rows = _bin(c_event[flooded], *JOINT_RANGE_M, JOINT_BINS)
                columns = _bin(np.maximum(p_event, k_event)[flooded], *JOINT_RANGE_M, JOINT_BINS)
                np.add.at(state.joint_histogram.reshape(-1), rows * JOINT_BINS + columns, 1)

    def _deeper_runs(self, state: _FamilyState, event: int, p_event, k_event, c_event, flooded, window) -> None:
        """DR-57: the deeper-run count maps and the event-type counts of one event's flooded cells."""
        pluvial_deeper = flooded & (p_event > c_event)
        coastal_deeper = flooded & (k_event > c_event)
        shape = state.domain[window].shape
        state.deeper_counts[0, window[0], window[1]] += pluvial_deeper.reshape(shape)
        state.deeper_counts[1, window[0], window[1]] += coastal_deeper.reshape(shape)
        row = state.event_type_counts[self.layout.event_type_index[event]]
        row += (
            int(np.count_nonzero(pluvial_deeper & ~coastal_deeper)),
            int(np.count_nonzero(coastal_deeper & ~pluvial_deeper)),
            int(np.count_nonzero(pluvial_deeper & coastal_deeper)),
            int(np.count_nonzero(flooded)),
        )

    def _points(self, state: _FamilyState, family: str, c, p, k, inside, window) -> None:
        """The X-year event's fractions, exceedance class and dominance class at every target."""
        layout = self.layout
        threshold = layout.sensitivity.flooding_threshold_m
        cells = c.shape[1]
        hh, ww = state.domain[window].shape
        hazard = self.hazard.families[(layout.project, family)]
        fractions_at = tuple(plane[:, :cells] for plane in self.buffers.fractions)
        for position in range(len(layout.targets)):
            index = hazard.event_index[position][window].reshape(-1).astype(np.intp)
            usable = inside & (index >= 0) & (index < layout.n_events)
            safe = np.where(usable, index, 0)[None, :]

            def at(plane, safe=safe):
                return np.take_along_axis(plane, safe, axis=0)[0]

            flooded = usable & (at(c) >= threshold)
            values = [np.where(flooded, at(plane), np.float32(np.nan)) for plane in fractions_at]
            for slot, plane in enumerate(values):
                state.point[position, slot][window] = plane.reshape(hh, ww)
            code = (at(k) < threshold).astype(np.uint8) + 2 * (at(p) < threshold).astype(np.uint8)
            state.exceedance[position][window] = np.where(flooded, code, _BELOW_THRESHOLD).reshape(hh, ww)
            pluvial_fraction, coastal_fraction, compound_fraction = values
            winner = _dominance_code(pluvial_fraction, coastal_fraction, compound_fraction)
            state.dominance[position][window] = np.where(flooded, winner, _BELOW_THRESHOLD).reshape(hh, ww)

    def _reference(self, family: str, position: int, c, inside, window) -> np.ndarray:
        """The X-year combined depth of every cell of the tile at one target, NaN where it has no usable event."""
        hazard = self.hazard.families[(self.layout.project, family)]
        index = hazard.event_index[position][window].reshape(-1).astype(np.intp)
        usable = inside & (index >= 0) & (index < self.layout.n_events)
        return np.where(usable, np.take_along_axis(c, np.where(usable, index, 0)[None, :], axis=0)[0], np.nan)

    def _eligible(self, slot: int, c, inside, event: int, threshold: float) -> np.ndarray:
        """The CI events of one cell set that are flooded at a threshold, for one event.

        A cell whose X-year depth is below the base flooding threshold has no eligible event at any threshold:
        the sensitivity variants at other thresholds hide the same cells as the base.
        """
        member = self.buffers.members[slot, event, : c.shape[1]].view(np.bool_)
        return member & inside & self.shown & (c[event] >= threshold)

    def _hits(self, slot: int, c, inside, plane, threshold: float, level: float) -> np.ndarray:
        """Per cell, the eligible CI events at a flooding threshold whose fraction is at or above a level."""
        hits = np.zeros(c.shape[1], dtype=np.int64)
        for event in range(self.layout.n_events):
            hits += self._eligible(slot, c, inside, event, threshold) & (plane[event] >= level)
        return hits

    def _ci_products(self, state: _FamilyState, family: str, slot: int, c, p, k, inside, window) -> None:
        """The median, spread and every variant array of one CI target for the tile."""
        layout = self.layout
        cells = c.shape[1]
        hh, ww = state.domain[window].shape
        position = layout.ci_positions[slot]
        reference = self._reference(family, position, c, inside, window)
        self.shown = depth_visible(reference, layout.sensitivity.flooding_threshold_m)
        hazard = self.hazard.families[(layout.project, family)]
        packed = hazard.ci_mask[position][window].reshape(cells, -1)
        self.buffers.members[slot, :, :cells] = np.unpackbits(packed, axis=1, count=layout.n_events).T
        scratch = {name: array[slot, :cells] for name, array in self.scratch[family].items()}
        for array in scratch.values():
            array[:] = 0
        pluvial_fraction, coastal_fraction, compound_fraction = (plane[:, :cells] for plane in self.buffers.fractions)
        sensitivity = layout.sensitivity
        for threshold in sensitivity.flooding_threshold_values:
            eligible = scratch[variant_name("eligible", "flooding_threshold_m", threshold)]
            exceedance = {
                name: scratch[variant_name("exceedance", "flooding_threshold_m", threshold, name)]
                for name in EXCEEDANCE_CLASSES
            }
            for event in range(layout.n_events):
                member = self._eligible(slot, c, inside, event, threshold)
                coastal_below = k[event] < threshold
                pluvial_below = p[event] < threshold
                eligible += member
                exceedance["neither"] += member & ~coastal_below & ~pluvial_below
                exceedance["coastal_only"] += member & coastal_below & ~pluvial_below
                exceedance["pluvial_only"] += member & pluvial_below & ~coastal_below
                exceedance["both"] += member & coastal_below & pluvial_below
        for array in layout.variants:
            if array.kind not in ("any_map", "share_map", "driver_map"):
                continue
            scenario = array.scenario
            count = scratch[variant_name("eligible", "flooding_threshold_m", scenario.flooding_threshold_m)]
            denominator = np.maximum(count, 1)
            if array.kind == "driver_map":
                pluvial = self._hits(
                    slot, c, inside, pluvial_fraction, scenario.flooding_threshold_m, scenario.driver_threshold
                )
                coastal = self._hits(
                    slot, c, inside, coastal_fraction, scenario.flooding_threshold_m, scenario.driver_threshold
                )
                result = (
                    (pluvial / denominator >= scenario.driver_share) * _PLUVIAL_ONLY
                    + (coastal / denominator >= scenario.driver_share) * _COASTAL_ONLY
                ).astype(np.uint8)
                unclassified, outside = _DRIVER_UNCLASSIFIED, _DRIVER_OUTSIDE_DOMAIN
            else:
                marked = self._hits(
                    slot, c, inside, compound_fraction, scenario.flooding_threshold_m, scenario.compound_threshold
                )
                if array.kind == "any_map":
                    result = (marked > 0).astype(np.uint8)
                else:
                    result = (marked / denominator >= scenario.compound_share).astype(np.uint8)
                unclassified, outside = _UNCLASSIFIED, _OUTSIDE_DOMAIN
            result[count == 0] = unclassified
            result[~inside] = outside
            scratch[array.name][:] = result
        for name, values in scratch.items():
            state.variants[name][slot][window] = values.reshape(hh, ww)
        self._summarise(state, slot, scratch, inside, window)
        self._populations(state, family, slot, reference, c, p, k, inside, window)

    def _populations(self, state: _FamilyState, family: str, slot: int, reference, c, p, k, inside, window) -> None:
        """DR-55: the three populations of each cell at one CI target and the products on each.

        A cell whose X-year depth ``reference`` is below the base flooding threshold has no population: its count
        is 0 and its fractions and classes are the no-flooded-event values.
        """
        layout = self.layout
        cells = c.shape[1]
        threshold = layout.sensitivity.flooding_threshold_m
        alternatives = self.buffers.alternatives
        population_band_masks(c, reference, abs_band_m=layout.abs_band_m, rel_band=layout.rel_band, out=alternatives)
        members = self.buffers.members[slot, :, :cells].view(np.bool_)
        scratch = self.population_scratch[family]
        sums = self.buffers.sums[:, :cells]
        for population in POPULATIONS:
            mask = members if population == "ci" else alternatives[0 if population == "abs-band" else 1, :, :cells]
            fractions = scratch[f"{population}|fractions"][slot, :, :cells]
            classes = scratch[f"{population}|classes"][slot, :, :cells]
            share = scratch[f"{population}|dominance-share"][slot, 0, :cells]
            count = scratch[f"{population}|count"][slot, 0, :cells]
            count[:] = 0
            classes[:] = _POPULATION_NO_FLOOD
            tally = np.zeros((4, cells), dtype=np.int32)
            sums[:] = 0
            for event in range(layout.n_events):
                member = mask[event] & inside & self.shown
                count += member
                flooded = member & (c[event] >= threshold)
                if not flooded.any():
                    continue
                np.add(sums[0], c[event], out=sums[0], where=flooded)
                np.add(sums[1], p[event], out=sums[1], where=flooded)
                np.add(sums[2], k[event], out=sums[2], where=flooded)
                rule_classes = event_classes(c[event], p[event], k[event], threshold)
                for rule, event_class in enumerate(rule_classes):
                    _merge_class(classes[rule], event_class, flooded)
                for code in range(4):
                    tally[code] += flooded & (rule_classes[2] == code)
            any_flooded = sums[0] > 0
            safe = np.where(any_flooded, sums[0], 1.0)
            fractions[0] = np.where(any_flooded, sums[1] / safe, np.nan)
            fractions[1] = np.where(any_flooded, sums[2] / safe, np.nan)
            # The second sweep reuses the P sum for the summed compound numerator, the sum of C - max(P, K).
            sums[1] = 0
            for event in range(layout.n_events):
                flooded = mask[event] & inside & (c[event] >= threshold)
                np.add(sums[1], c[event] - np.maximum(p[event], k[event]), out=sums[1], where=flooded)
            fractions[2] = np.where(any_flooded, sums[1] / safe, np.nan)
            leaders = (tally == tally.max(axis=0)).sum(axis=0)
            share[:] = np.where(~any_flooded, _CLASS_NO_FLOOD, np.where(leaders > 1, _TIE, tally.argmax(axis=0)))
            classes[:, ~inside] = _CLASS_OUTSIDE
            share[~inside] = _CLASS_OUTSIDE
            fractions[:, ~inside] = np.nan
        for name, array in scratch.items():
            view = state.populations[name][slot][..., window[0], window[1]]
            view[...] = array[slot, :, :cells].reshape(view.shape)

    def _summarise(self, state: _FamilyState, slot: int, scratch, inside, window) -> None:
        """The median and spread of each fraction over the eligible CI events at the base threshold."""
        layout = self.layout
        cells = inside.size
        hh, ww = state.domain[window].shape
        count = scratch[variant_name("eligible", "flooding_threshold_m", layout.sensitivity.flooding_threshold_m)]
        count = count.astype(np.intp)
        members = self.buffers.members[slot, :, :cells]
        work = self.buffers.work[:, :cells]
        eligible = self.buffers.eligible[:, :cells]
        for index, plane in enumerate(self.buffers.fractions):
            plane = plane[:, :cells]
            for event in range(layout.n_events):
                work[event] = np.where(members[event].view(np.bool_) & eligible[event], plane[event], np.nan)
            work.sort(axis=0)
            median = _median(work, count)
            spread = _spread(work, count, median, self.spread_statistic)
            state.median[slot, index][window] = median.astype(np.float32).reshape(hh, ww)
            state.spread[slot, index][window] = spread.astype(np.float32).reshape(hh, ww)

    def evaluate(self) -> AttributionResult:
        """Stream every family and tile, then assemble the retained result."""
        layout = self.layout
        for family in layout.families:
            for y0, x0, hh, ww in self.tiles:
                self.fill_tile(family, y0, x0, hh, ww)
        families = {}
        domains = {}
        negative = {}
        rows = []
        cutoffs = layout.sensitivity.cutoffs
        for family in layout.families:
            state = self.states[family]
            domains[family] = state.domain
            for position, target in enumerate(layout.targets):
                slot = layout.ci_positions.index(position) if position in layout.ci_positions else None
                base = {}
                if slot is not None:
                    sensitivity = layout.sensitivity
                    base = {
                        "median": state.median[slot],
                        "spread": state.spread[slot],
                        "eligible": state.variants[
                            variant_name("eligible", "flooding_threshold_m", sensitivity.flooding_threshold_m)
                        ][slot],
                        "any_map": state.variants["any_map"][slot],
                        "share_map": state.variants["share_map"][slot],
                        "driver_map": state.variants["driver_map"][slot],
                        "variants": {name: array[slot] for name, array in state.variants.items()},
                        "populations": {
                            population: PopulationProducts(
                                fractions=state.populations[f"{population}|fractions"][slot],
                                classes=state.populations[f"{population}|classes"][slot],
                                dominance_share=state.populations[f"{population}|dominance-share"][slot],
                                count=state.populations[f"{population}|count"][slot],
                            )
                            for population in POPULATIONS
                        },
                    }
                families[family, target] = FamilyAttribution(
                    median=base.get("median"),
                    spread=base.get("spread"),
                    point=state.point[position],
                    eligible=base.get("eligible"),
                    any_map=base.get("any_map"),
                    share_map=base.get("share_map"),
                    driver_map=base.get("driver_map"),
                    exceedance=state.exceedance[position],
                    dominance=state.dominance[position],
                    variants=base.get("variants", {}),
                    populations=base.get("populations", {}),
                )
            negative[family] = NegativeCompound(
                cutoffs=cutoffs,
                counts=state.negative_counts,
                distinct_events=state.negative_events.sum(axis=1),
                deficit_histogram=state.deficit_histogram,
                joint_histogram=state.joint_histogram,
                deeper_pluvial=state.deeper_counts[0],
                deeper_coastal=state.deeper_counts[1],
                event_types=layout.event_types,
                event_type_counts=state.event_type_counts,
            )
            rows.append(
                _family_row(family, negative[family], cutoffs.index(layout.sensitivity.negative_compound_cutoff_m))
            )
        return AttributionResult(
            targets=layout.targets,
            families=families,
            domains=domains,
            network={},
            absent=layout.absent,
            negative_compound=pd.DataFrame(rows, columns=_TABLE_COLUMNS),
            ci_targets=layout.ci_targets,
            sensitivity=layout.sensitivity,
            negative=negative,
        )


_TABLE_COLUMNS = [
    "family",
    "group",
    "target",
    "cells",
    "distinct_events",
    "cell_events",
    "cells_cutoff",
    "distinct_events_cutoff",
    "cell_events_cutoff",
]


def _family_row(family: str, negative: NegativeCompound, cutoff: int) -> dict:
    """The DR-30 summary row of one family at the exact count (cutoff 0) and at the base cutoff."""
    return {
        "family": family,
        "group": "all",
        "target": float("nan"),
        "cells": int(np.count_nonzero(negative.counts[0])),
        "distinct_events": int(negative.distinct_events[0]),
        "cell_events": int(negative.counts[0].sum(dtype=np.int64)),
        "cells_cutoff": int(np.count_nonzero(negative.counts[cutoff])),
        "distinct_events_cutoff": int(negative.distinct_events[cutoff]),
        "cell_events_cutoff": int(negative.counts[cutoff].sum(dtype=np.int64)),
    }


def _plane(variable, family: int, event: int, y0: int, x0: int, hh: int, ww: int) -> np.ndarray:
    """One family-event plane of a tile window, raw float32 as the reducer wrote it."""
    plane = variable[family, event, y0 : y0 + hh, x0 : x0 + ww]
    return np.asarray(plane, dtype=np.float32).reshape(-1)


@contextmanager
def _attribute(layout: _Layout, configs, hazard: HazardResult, *, spread_statistic) -> Iterator[_Attribution]:
    """Open the three verified bundles and their tiled readers for one attribution pass."""
    with ExitStack() as stack:
        bundles = tuple(stack.enter_context(load_bundle(config)) for config in configs)
        first, second, third = bundles
        positions = (pair_events(first, second), pair_events(first, third))
        readers = tuple(stack.enter_context(netCDF4.Dataset(bundle.path / DEPTH_FILE)) for bundle in bundles)
        for reader in readers:
            reader["peak_depth"].set_auto_maskandscale(False)
        yield _Attribution(layout, bundles, positions, readers, hazard, spread_statistic=spread_statistic)


def _network_point_fractions(layout: _Layout, network: NetworkResult, configs) -> dict:
    """Attribute each required network key by its own element and X-year event ids."""
    results = {}
    if not layout.network_keys:
        return results
    with ExitStack() as stack:
        bundles = tuple(stack.enter_context(load_network(config)) for config in configs)
        for family, statistic, target in layout.network_keys:
            group = layout.network_groups[family, statistic]
            dimension = _dimension(statistic.kind)
            axes = [bundle.groups[group][f"{dimension}_id"].to_numpy() for bundle in bundles]
            positions = [
                _element_positions(axis, axes[0], bundle.path) for axis, bundle in zip(axes, bundles, strict=True)
            ]
            ids = network_xyear_event_ids(network, layout.project, family, statistic, target)
            values = []
            for bundle, axis_positions in zip(bundles, positions, strict=True):
                coupling = None
                if _RULES[statistic].absent == "exchange":
                    coupling = _coupling_mask(bundle, bundle.groups[group], dimension)
                data = _read_variable(bundle, _Source(group), statistic, coupling)
                events = _event_positions(bundle.events["event_id"].to_numpy(), ids, bundle.path, empty=0)
                values.append(data[events, axis_positions])
            combined, coastal, pluvial = values
            sampled = network_fractions(combined, pluvial, coastal)
            reasons = _network_reasons(ids, combined, pluvial, coastal)
            for plane in sampled:
                plane[reasons != 0] = np.nan
            results[family, statistic, target] = NetworkAttribution(np.stack(sampled), reasons)
    return results


def attribution_envelope(
    combined: ProjectConfig,
    coastal: ProjectConfig,
    pluvial: ProjectConfig,
    hazard: HazardResult,
    network: NetworkResult | None,
    *,
    sensitivity: SensitivitySet,
    ci_targets,
    study_area,
    network_statistics,
    population_abs_band_m=POPULATION_ABS_BAND_M,
    population_rel_band=POPULATION_REL_BAND,
) -> MemoryEnvelope:
    """Price an attribution run from dimensions and the reader's policy, before any payload read."""
    layout = _layout(
        combined,
        coastal,
        pluvial,
        hazard,
        network,
        sensitivity=sensitivity,
        ci_targets=ci_targets,
        study_area=study_area,
        network_statistics=network_statistics,
        population_abs_band_m=population_abs_band_m,
        population_rel_band=population_rel_band,
    )
    return _price(layout)


def run_attribution(
    combined: ProjectConfig,
    coastal: ProjectConfig,
    pluvial: ProjectConfig,
    hazard: HazardResult,
    network: NetworkResult | None,
    *,
    sensitivity: SensitivitySet,
    ci_targets,
    study_area,
    spread_statistic,
    network_statistics,
    memory_budget_bytes,
    population_abs_band_m=POPULATION_ABS_BAND_M,
    population_rel_band=POPULATION_REL_BAND,
) -> AttributionResult:
    """Stream the three bundles into the attribution arrays and the negative-compound accumulators.

    One pass evaluates, from the same per-event values, the point products at every hazard target and
    the CI products at ``ci_targets`` for every scenario of ``sensitivity`` (DR-29). The attribution domain is the
    cells finite in all three bundles and inside ``study_area``, a (y, x) boolean array of the grid's shape (DR-49).
    At each CI target the same pass computes the multi-event products of three populations per cell (DR-55): the
    events inside the bootstrap interval and those within ``population_abs_band_m`` or ``population_rel_band``
    times the X-year depth; and over all events the deeper-run count maps and event-type counts (DR-57).
    """
    _require_spread(spread_statistic)
    layout = _layout(
        combined,
        coastal,
        pluvial,
        hazard,
        network,
        sensitivity=sensitivity,
        ci_targets=ci_targets,
        study_area=study_area,
        network_statistics=network_statistics,
        population_abs_band_m=population_abs_band_m,
        population_rel_band=population_rel_band,
    )
    envelope = _price(layout)
    if envelope.total > memory_budget_bytes:
        raise VenueDecisionRequired(envelope, memory_budget_bytes)
    with _attribute(layout, (combined, coastal, pluvial), hazard, spread_statistic=spread_statistic) as attribution:
        result = attribution.evaluate()
    if layout.network_keys:
        network_attributions = _network_point_fractions(layout, network, (combined, coastal, pluvial))
        result = replace(result, network=network_attributions)
    return result


def event_fractions(
    combined: ProjectConfig,
    coastal: ProjectConfig,
    pluvial: ProjectConfig,
    family: str,
    cells,
    event_ids,
    *,
    threshold,
):
    """Exact per-event fractions of requested cells by the same arithmetic the stream uses.

    Returns {(y, x): (pluvial, coastal, compound)}, each plane in the order of event_ids.
    """
    _require_threshold(threshold)
    cells = tuple(cells)
    ids = np.asarray(tuple(event_ids), dtype=str)
    if ids.size and bool(np.any(ids == "")):
        raise ValueError("event_ids must name events of the bundles")
    with ExitStack() as stack:
        bundles = tuple(stack.enter_context(load_bundle(config)) for config in (combined, coastal, pluvial))
        first, second, third = bundles
        coastal_positions = pair_events(first, second)
        pluvial_positions = pair_events(first, third)
        readers = tuple(stack.enter_context(netCDF4.Dataset(bundle.path / DEPTH_FILE)) for bundle in bundles)
        for reader in readers:
            reader["peak_depth"].set_auto_maskandscale(False)
        indices = []
        for bundle in bundles:
            families = bundle.peak_depth.coords["family"].values.tolist()
            if family not in families:
                raise ValueError(f"{bundle.path}: no depth family {family!r}")
            indices.append(families.index(family))
        combined_events = _event_positions(first.events["event_id"].to_numpy(), ids, first.path)
        pairings = (
            combined_events,
            [coastal_positions[position] for position in combined_events],
            [pluvial_positions[position] for position in combined_events],
        )
        result = {}
        for y, x in cells:
            planes = []
            for reader, index, positions in zip(readers, indices, pairings, strict=True):
                plane = np.empty(len(ids), dtype=np.float32)
                for slot, position in enumerate(positions):
                    plane[slot] = np.asarray(reader["peak_depth"][index, position, y, x], dtype=np.float32)
                planes.append(plane)
            combined_plane, coastal_plane, pluvial_plane = planes
            result[y, x] = fractions(combined_plane, pluvial_plane, coastal_plane, threshold=threshold)
        return result
