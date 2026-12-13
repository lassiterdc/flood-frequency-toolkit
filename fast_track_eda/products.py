"""Sensitivity sets and required-product tables for the fast-track EDA notebooks (DR-29, DR-36, DR-37).

``SensitivitySet`` holds the T21 base values and three-value vectors. ``variant_arrays`` is the one
list of per-cell retained arrays (T27) from which ``attribution.run_attribution`` both allocates and
prices its sensitivity maps. ``attribution_notebook_products`` and ``hazard_notebook_products`` derive
the exact figure cells each notebook must carry (T5, T22 and T26) from the bundle manifests, the
notebook's parameters and the identity receipt, never from anything the notebook emits.
"""

import ast
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from .figures import figure_cell_id
from .network import (
    _RULES,
    DEFAULT_PAIRED_COMPARISONS,
    DEFAULT_STATISTICS,
    DEFAULT_THRESHOLD_PAIRS,
    DEFAULT_THRESHOLDS,
    PairedComparison,
    Statistic,
    Threshold,
    ThresholdPair,
)
from .network_figures import _network_maps, _tuples

_TIGHT, _LOOSE = "tritonswmm", "swmm_only"
# DR-58: the depth family of the loosely coupled model.
_LOOSE_DEPTH = "triton_loose"

# DR-37: the exchange statistics only notebook 01 requests, so check_agreement leaves them out.
NOTEBOOK_01_ONLY_STATISTICS = (
    Statistic("node", "coupling_exchange_peak_to_network"),
    Statistic("node", "coupling_exchange_volume_to_network"),
    Statistic("node", "coupling_exchange_duration_to_surface"),
    Statistic("node", "coupling_exchange_volume_net"),
)

# DR-39: every statistic notebook 01's approved products need (T40): the landed defaults, then DR-37's four.
NOTEBOOK_01_STATISTICS = (*DEFAULT_STATISTICS, *NOTEBOOK_01_ONLY_STATISTICS)

# DR-26: the eight bottleneck statistics of Q1.
Q1_STATISTICS = (
    Statistic("link", "max_flow"),
    Statistic("link", "max_over_full_flow"),
    Statistic("link", "hours_full_both_ends"),
    Statistic("link", "max_velocity"),
    Statistic("node", "hours_surcharged"),
    Statistic("node", "max_height_above_crown"),
    Statistic("node", "hours_flooded"),
    Statistic("node", "tot_flooded_vol"),
)

# DR-27: the six exchange statistics notebook 01 draws as X-year small multiples.
EXCHANGE_STATISTICS = (
    Statistic("node", "coupling_exchange_peak_to_surface"),
    Statistic("node", "coupling_exchange_volume_to_surface"),
    Statistic("node", "coupling_exchange_peak_to_network"),
    Statistic("node", "coupling_exchange_volume_to_network"),
    Statistic("node", "coupling_exchange_duration_to_surface"),
    Statistic("node", "coupling_exchange_volume_net"),
)

# T6 exceedance classes, in code order.
EXCEEDANCE_CLASSES = ("neither", "coastal_only", "pluvial_only", "both")
# The three maps whose variants T27 counts.
MAP_KINDS = ("any_map", "share_map", "driver_map")

# DR-53, DR-55: the three multi-event populations of a cell and CI target, the three event rules of DR-54
# (threshold four classes, threshold three classes, dominance) and the targets of every multi-event method (G57 Q3).
POPULATIONS = ("ci", "abs-band", "rel-band")
EVENT_RULES = ("threshold-four", "threshold-three", "dominance")
DRIVERS = ("pluvial", "coastal", "compound")  # the drivers of a cell's attribution, in the order of the fractions
MULTI_EVENT_TARGETS = (1.0, 2.0, 5.0)
# DR-57: the columns of the per-event-type counts of negative cell-events: only the pluvial-only run deeper than the
# combined run, only the coastal-only run deeper, both deeper, and the flooded cell-events they are shares of.
NEGATIVE_EVENT_COLUMNS = ("pluvial", "coastal", "both", "flooded")


class PopulationArray(NamedTuple):
    """One retained per-cell product of a multi-event population: its population, dtype and plane count (DR-55)."""

    name: str
    population: str
    product: str  # fractions, classes, dominance-share or count
    dtype: np.dtype
    planes: int


def population_arrays(n_events: int) -> tuple[PopulationArray, ...]:
    """DR-55, T8: per population the summed fractions (3 float32), the three rule classes (3 uint8), the dominance
    share class (uint8) and the unique-event count (``numpy.min_scalar_type(n_events)``), per cell, family and target.
    """
    arrays = []
    for population in POPULATIONS:
        for product, dtype, planes in (
            ("fractions", np.dtype(np.float32), 3),
            ("classes", np.dtype(np.uint8), len(EVENT_RULES)),
            ("dominance-share", np.dtype(np.uint8), 1),
            ("count", np.dtype(np.min_scalar_type(n_events)), 1),
        ):
            arrays.append(PopulationArray(f"{population}|{product}", population, product, dtype, planes))
    return tuple(arrays)


def population_bytes_per_cell(arrays: Sequence[PopulationArray]) -> int:
    """Bytes of every population array for one cell, family and CI target: 3 x (12 + 3 + 1 + itemsize)."""
    return sum(array.dtype.itemsize * array.planes for array in arrays)


@dataclass(frozen=True)
class ClassificationParameters:
    """Thresholds and shares behind the any-map, the share-map and the driver map."""

    compound_threshold: float
    compound_share: float
    driver_threshold: float
    driver_share: float


class Scenario(NamedTuple):
    """One evaluation of the classifications: a flooding threshold and the four classification values."""

    flooding_threshold_m: float
    compound_threshold: float
    compound_share: float
    driver_threshold: float
    driver_share: float


def _vector(name: str, base: float, values, *, positive: bool = False, share: bool = False) -> tuple[float, ...]:
    values = tuple(float(value) for value in values)
    if len(values) != 3 or len(set(values)) != 3:
        raise ValueError(f"{name} must hold exactly three distinct values, got {values!r}")
    if base not in values:
        raise ValueError(f"{name} must include its base value {base!r}, got {values!r}")
    for value in values:
        if not math.isfinite(value) or (positive and value <= 0) or (share and not 0 <= value <= 1):
            kind = "positive and finite" if positive else "between zero and one" if share else "finite"
            raise ValueError(f"{name} values must be {kind}, got {values!r}")
    return values


@dataclass(frozen=True)
class SensitivitySet:
    """The T21 base values and the three-value vector of each parameter, varied one at a time.

    ``classification`` holds the base compound and driver values; ``flooding_threshold_m`` and
    ``negative_compound_cutoff_m`` are the base flooding threshold and cutoff. Each ``*_values`` vector
    holds exactly three distinct finite values including its base. The flooding thresholds are
    positive, the shares lie between zero and one and the cutoffs are positive; the exact zero cutoff
    is always counted as the reference and never belongs to a vector.
    """

    classification: ClassificationParameters
    flooding_threshold_m: float
    negative_compound_cutoff_m: float
    compound_threshold_values: tuple[float, float, float]
    compound_share_values: tuple[float, float, float]
    driver_threshold_values: tuple[float, float, float]
    driver_share_values: tuple[float, float, float]
    flooding_threshold_values: tuple[float, float, float]
    negative_compound_cutoff_values: tuple[float, float, float]

    def __post_init__(self):
        base = self.classification
        checks = (
            ("compound_threshold_values", base.compound_threshold, {}),
            ("compound_share_values", base.compound_share, {"share": True}),
            ("driver_threshold_values", base.driver_threshold, {}),
            ("driver_share_values", base.driver_share, {"share": True}),
            ("flooding_threshold_values", self.flooding_threshold_m, {"positive": True}),
            ("negative_compound_cutoff_values", self.negative_compound_cutoff_m, {"positive": True}),
        )
        for name, value, options in checks:
            object.__setattr__(self, name, _vector(name, value, getattr(self, name), **options))

    @classmethod
    def t21(cls) -> "SensitivitySet":
        """The bases and alternatives of table T21."""
        return cls(
            ClassificationParameters(0.1, 0.25, 0.5, 0.5),
            0.01,
            0.01,
            (0.05, 0.1, 0.2),
            (0.1, 0.25, 0.5),
            (0.3, 0.5, 0.7),
            (0.25, 0.5, 0.75),
            (0.01, 0.03, 0.1),
            (0.001, 0.01, 0.03),
        )

    @property
    def base(self) -> Scenario:
        parameters = self.classification
        return Scenario(
            self.flooding_threshold_m,
            parameters.compound_threshold,
            parameters.compound_share,
            parameters.driver_threshold,
            parameters.driver_share,
        )

    @property
    def cutoffs(self) -> tuple[float, ...]:
        """The exact reference and then every vector cutoff, in the order the count maps carry them."""
        return (0.0, *self.negative_compound_cutoff_values)

    def alternatives(self, name: str) -> tuple[float, ...]:
        """A scenario parameter's vector values other than its base, in vector order."""
        base = getattr(self.base, name)
        return tuple(value for value in getattr(self, _VECTORS[name]) if value != base)


# The vector attribute of each scenario parameter.
_VECTORS = {
    "compound_threshold": "compound_threshold_values",
    "compound_share": "compound_share_values",
    "driver_threshold": "driver_threshold_values",
    "driver_share": "driver_share_values",
    "flooding_threshold_m": "flooding_threshold_values",
}


class VariantArray(NamedTuple):
    """One retained per-cell array of the sensitivity pass: its scenario, dtype and role."""

    name: str
    kind: str  # any_map, share_map, driver_map, eligible or exceedance
    scenario: Scenario
    varied: str | None  # the parameter this array varies from the base, None for the base scenario
    exceedance_class: str | None
    dtype: np.dtype


_VARIED = {
    "any_map": ("compound_threshold", "flooding_threshold_m"),
    "share_map": ("compound_threshold", "compound_share", "flooding_threshold_m"),
    "driver_map": ("driver_threshold", "driver_share", "flooding_threshold_m"),
}


def variant_name(kind: str, varied: str | None, value: float | None, exceedance_class: str | None = None) -> str:
    """The key of one variant array: the base map by its kind, the others by parameter and value."""
    if kind in MAP_KINDS:
        return kind if varied is None else f"{kind}|{varied}={value:g}"
    prefix = kind if exceedance_class is None else f"{kind}_{exceedance_class}"
    return f"{prefix}|flooding_threshold_m={value:g}"


def variant_arrays(sensitivity: SensitivitySet, n_events: int) -> tuple[VariantArray, ...]:
    """T27: the 19 uint8 categorical maps and 15 count maps per family and CI target, base maps once.

    Categorical maps follow the codes of T6. The count maps (eligible count and the four exclusive
    exceedance class counts at each flooding threshold) have dtype ``numpy.min_scalar_type(n_events)``.
    """
    base = sensitivity.base
    categorical = np.dtype(np.uint8)
    counts = np.dtype(np.min_scalar_type(n_events))
    arrays = []
    for kind, varied_names in _VARIED.items():
        arrays.append(VariantArray(variant_name(kind, None, None), kind, base, None, None, categorical))
        for varied in varied_names:
            for value in sensitivity.alternatives(varied):
                scenario = base._replace(**{varied: value})
                arrays.append(
                    VariantArray(variant_name(kind, varied, value), kind, scenario, varied, None, categorical)
                )
    for value in sensitivity.flooding_threshold_values:
        scenario = base._replace(flooding_threshold_m=value)
        varied = None if value == base.flooding_threshold_m else "flooding_threshold_m"
        arrays.append(
            VariantArray(
                variant_name("eligible", "flooding_threshold_m", value), "eligible", scenario, varied, None, counts
            )
        )
    for exceedance_class in EXCEEDANCE_CLASSES:
        for value in sensitivity.flooding_threshold_values:
            scenario = base._replace(flooding_threshold_m=value)
            varied = None if value == base.flooding_threshold_m else "flooding_threshold_m"
            name = variant_name("exceedance", "flooding_threshold_m", value, exceedance_class)
            arrays.append(VariantArray(name, "exceedance", scenario, varied, exceedance_class, counts))
    return tuple(arrays)


def variant_bytes_per_cell(arrays: Sequence[VariantArray]) -> int:
    """Bytes of every variant array for one cell, family and CI target: (19 + 15 x itemsize)."""
    return sum(array.dtype.itemsize for array in arrays)


class ProductEntry(NamedTuple):
    """One required notebook product.

    ``key`` is the subject tuple (for example ``(project, family)``); a product that belongs to one
    return period ends its key with that target as a float, and ``cell_id`` is
    ``figures.figure_cell_id(kind, subject, target)``. A figure carries no caption (DR-36, DR-48): the cell
    holds one image, and ``note`` is True only for the one figure whose caller passes a declared note
    (table T56), which may add one markdown output under the image.
    """

    cell_id: str
    kind: str
    key: tuple
    note: bool = False


_RENDERINGS = ("binned", "continuous")
_POINT_KINDS = ("attribution-point", "attribution-counterfactual", "attribution-depth-difference")
# DR-54: the event-based attribution kinds, per named event, family and rendering.
_EVENT_KINDS = ("attribution-event-fraction", "attribution-event-counterfactual", "attribution-event-depth-difference")
# DR-58: the five products of the loosely coupled subsection of notebook 01's q2 section.
LOOSE_KINDS = (
    "loose-flood-volume",
    "loose-peak-final-volume",
    "loose-node-flooding",
    "loose-outfall-continuity",
    "loose-depth-difference",
)
# DR-59: the player cell of notebook 04, one per named event.
TIMELAPSE_KIND = "timelapse-player"
# The six driver-attribution players of notebook 07, distinct from depth comparisons.
ATTRIBUTION_TIMELAPSE_KIND = "attribution-timelapse-player"
ATTRIBUTION_EVENT_LABELS = {
    "year.2_event_type.compound_event_id.1": "Isabel — 2003-09-17",
    "year.8_event_type.compound_event_id.1": "November 2009 nor'easter — 2009-11-11",
    "year.9_event_type.compound_event_id.1": "Irene — 2011-08-27",
    "year.11_event_type.compound_event_id.2": "Hermine — 2016-09-02",
    "year.11_event_type.compound_event_id.3": "Matthew — 2016-10-08",
    "year.14_event_type.surge_event_id.1": "Dorian — 2019-09-06",
}
# The two static event-summary figures of the decks: four volume lines per event, and the three-model event scatter.
EVENT_VOLUME_TIMESERIES_KIND = "event-volume-timeseries"
EVENT_SCATTER_KIND = "event-scatter"
EVENT_VOLUME_LAYOUTS = ("2x3", "3x2")  # rows by columns of the six-event volume figure
# DR-61: node statistics whose two models measure different quantities (P67): no companion figures.
_NO_COMPANION = ("hours_flooded", "tot_flooded_vol")
_SENSITIVITY_FIGURES = (
    ("compound_threshold", "any_map"),
    ("compound_threshold", "share_map"),
    ("compound_share", "share_map"),
    ("driver_threshold", "driver_map"),
    ("driver_share", "driver_map"),
)


# DR-45, T42: the product kinds of notebook 03.
RESOLUTION_KINDS = (
    "resolution-depth",
    *(f"resolution-difference-{rendering}" for rendering in _RENDERINGS),
    "resolution-ci-width",
    "resolution-flooded-in-one-only",
    "resolution-area-by-bin",
    "resolution-cross-difference",
    "resolution-cross-control",
    "resolution-network-value",
    "resolution-metric-value",
    "resolution-network-difference",
    "resolution-rank",
    "resolution-rank-disagreement",
    "resolution-rank-summary",
    "resolution-metric-difference",
    "resolution-metric-rank",
    "resolution-same-variable-difference",
    "resolution-exchange-totals",
    "resolution-provenance",
)

# G96–G100: the eight separate denominators of notebook 06, in the declared display order.
# Values are (measure, geographic unit layer); the road sources are never combined.
SPATIAL_EXPOSURE_LAYERS = {
    "vgin_building_footprints": ("area", "tiger_2020_blocks"),
    "vgin_parcels": ("area", "tiger_2020_blocks"),
    "vgin_road_centerlines": ("length", "tiger_2020_blocks"),
    "tiger_local_roads": ("length", "tiger_2020_blocks"),
    "tiger_secondary_roads": ("length", "tiger_2020_blocks"),
    "tiger_2020_blocks": ("area", "tiger_2020_blocks"),
    "tiger_2020_block_groups": ("area", "tiger_2020_block_groups"),
    "tiger_2020_tracts": ("area", "tiger_2020_tracts"),
}
SPATIAL_EXPOSURE_TABLE_KINDS = (
    "spatial-stratum-table",
    "exposure-layer-summary",
    "exposure-unit-summary",
    "exposure-event-totals",
    "exposure-frequency-table",
    "exposure-provenance",
)
SPATIAL_EXPOSURE_KINDS = (
    "spatial-depth-class",
    "spatial-distance-bands",
    "spatial-class-confusion",
    "spatial-stratum-statistics",
    "exposure-layer-shares",
    "exposure-layer-counts",
    "exposure-cover-sensitivity",
    "exposure-unit-map",
    "exposure-event-frequency",
    *SPATIAL_EXPOSURE_TABLE_KINDS,
)

# DR-40: the readiness status of full delivery, and the label an interim notebook's first markdown cell carries.
FULL_DELIVERY = "full"
INTERIM_LABEL = "interim: members or families missing"

# DR-39: the product kinds the two table functions emit, derived from the same constants that build them, and
# the network kinds network_figures._network_maps yields for the landed rows.
KINDS = frozenset(
    (
        *_POINT_KINDS,
        "attribution-exceedance",
        "attribution-dominance",
        *(f"attribution-fraction-panel-{rendering}" for rendering in _RENDERINGS),
        "attribution-median",
        "attribution-spread",
        *(f"attribution-sensitivity-{parameter}-{map_kind}" for parameter, map_kind in _SENSITIVITY_FIGURES),
        *(f"attribution-t-{map_kind}" for map_kind in ("eligible", *MAP_KINDS)),
        *(f"attribution-t-exceedance-{name}" for name in EXCEEDANCE_CLASSES),
        *_EVENT_KINDS,
        *(f"attribution-all-events-{driver}" for driver in DRIVERS),
        *(f"attribution-event-class-{rule}" for rule in EVENT_RULES),
        *(f"attribution-population-fraction-{population}" for population in POPULATIONS),
        *(f"attribution-population-class-{rule}-{population}" for rule in EVENT_RULES for population in POPULATIONS),
        *(f"attribution-population-dominance-{population}" for population in POPULATIONS),
        "attribution-event-id",
        "attribution-event-count",
        "attribution-negative-event",
        "attribution-negative-deeper",
        "attribution-negative-bars",
        *LOOSE_KINDS,
        TIMELAPSE_KIND,
        ATTRIBUTION_TIMELAPSE_KIND,
        EVENT_VOLUME_TIMESERIES_KIND,
        EVENT_SCATTER_KIND,
        "attribution-negative-histogram",
        "attribution-negative-joint",
        "attribution-negative-summary",
        "attribution-network-point",
        "binned",
        "continuous",
        "ci-width",
        *(f"contrast-{rendering}" for rendering in _RENDERINGS),
        "contrast-pair-binned",
        "contrast-pair-continuous",
        "flooded-in-one-only-pair",
        "area-by-bin",
        "network-value",
        "network-ci-width",
        "network-paired-comparison",
        "network-minimum-exceedance",
        "network-bounds",
        "network-threshold-comparison",
        "network-threshold-agreement",
        "network-magnitude",
        "network-same-variable-difference",
        "network-companion-scatter",
        "network-companion-summary",
        "head-difference",
        "head-difference-contrast",
        "duration-proxy",
        "duration-proxy-agreement",
        "duration-proxy-flooding",
        "exchange-magnitude",
        "exchange-domain-totals",
        *RESOLUTION_KINDS,
        *SPATIAL_EXPOSURE_KINDS,
    )
)

# DR-36: the cell id of each section heading of a notebook; each carries the record statement when the notebook
# shows a 10-year product. Notebook 01 holds Q1 and Q2, notebook 02 Q3 (DR-22); notebook 03's sections follow the
# question column of table T42.
SECTION_HEADINGS = {
    "01": ("q1", "q2"),
    "02": ("q3",),
    "03": ("hazard", "network", "exchange"),
    "06": ("spatial", "exposure", "event-frequency"),
}

# DR-39, T36: the parameter keys of each notebook, spelled as the landed parameters cells spell them.
_SENSITIVITY_PARAMETERS = (
    "threshold",
    "compound_threshold",
    "compound_share",
    "driver_threshold",
    "driver_share",
    "negative_compound_cutoff_m",
)
NOTEBOOK_01_PARAMETERS = (
    "projects",
    "contrasts",
    "targets",
    "network_statistics",
    "network_thresholds",
    "network_contrasts",
    "network_paired_comparisons",
    "network_threshold_pairs",
    "threshold",
    "threshold_values",
)
NOTEBOOK_02_PARAMETERS = (
    "combined_project",
    "coastal_project",
    "pluvial_project",
    "targets",
    "network_statistics",
    "spread_statistic",
    "ci_targets",
    "named_events",
    "population_abs_band_m",
    "population_rel_band",
    *_SENSITIVITY_PARAMETERS,
    *(f"{name}_values" for name in _SENSITIVITY_PARAMETERS),
)
NOTEBOOK_03_PARAMETERS = (
    "members",
    "reference_member",
    "targets",
    "ci_targets",
    "threshold",
    "threshold_values",
    "network_statistics",
    "memory_budget_bytes",
)
NOTEBOOK_04_PARAMETERS = ("named_events", "frame_step")
NOTEBOOK_07_PARAMETERS = ("named_events", "frame_step", "threshold", "boundary_weather", "boundary_windows", "boundary_sha256")
NOTEBOOK_06_PARAMETERS = (
    "members",
    "reference_member",
    "targets",
    "ci_targets",
    "depth_edges",
    "distance_edges_m",
    "sensitivity_distance_edges_m",
    "material_m",
    "thresholds",
    "cover_values",
    "map_threshold",
    "map_cover",
    "seed",
    "samples",
    "ci_alpha",
    "tile_cells",
    "memory_budget_bytes",
    "layer_ids",
    "unit_assignment",
)
_NOTEBOOK_PARAMETERS = {
    "01": NOTEBOOK_01_PARAMETERS,
    "02": NOTEBOOK_02_PARAMETERS,
    "03": NOTEBOOK_03_PARAMETERS,
    "04": NOTEBOOK_04_PARAMETERS,
    "06": NOTEBOOK_06_PARAMETERS,
    "07": NOTEBOOK_07_PARAMETERS,
}

# The approved named values a key may take instead of a literal.
PARAMETER_CONSTANTS = {
    "DEFAULT_STATISTICS": DEFAULT_STATISTICS,
    "DEFAULT_THRESHOLDS": DEFAULT_THRESHOLDS,
    "DEFAULT_PAIRED_COMPARISONS": DEFAULT_PAIRED_COMPARISONS,
    "DEFAULT_THRESHOLD_PAIRS": DEFAULT_THRESHOLD_PAIRS,
    "NOTEBOOK_01_STATISTICS": NOTEBOOK_01_STATISTICS,
}
_CONSTANT_KEYS = {
    "network_statistics": ("DEFAULT_STATISTICS", "NOTEBOOK_01_STATISTICS"),
    "network_thresholds": ("DEFAULT_THRESHOLDS",),
    "network_paired_comparisons": ("DEFAULT_PAIRED_COMPARISONS",),
    "network_threshold_pairs": ("DEFAULT_THRESHOLD_PAIRS",),
}


def _notebook_keys(notebook: str) -> tuple[str, ...]:
    if notebook not in _NOTEBOOK_PARAMETERS:
        raise ValueError(f"notebook must be one of {', '.join(_NOTEBOOK_PARAMETERS)}, got {notebook!r}")
    return _NOTEBOOK_PARAMETERS[notebook]


def _check_notebook_01_statistics(statistics) -> None:
    """Refuse a notebook 01 statistic set lacking a member of NOTEBOOK_01_STATISTICS, naming the first."""
    present = {Statistic(*item) for item in statistics}
    for member in NOTEBOOK_01_STATISTICS:
        if member not in present:
            raise ValueError(
                f"network_statistics lacks {member.variable} ({member.kind}), which notebook 01's approved "
                "products need; give NOTEBOOK_01_STATISTICS or a literal holding all its members"
            )


def _check_named_events(events) -> None:
    """Refuse a named_events value that is not the six distinct event ids of DR-54."""
    if not isinstance(events, (list, tuple)) or len(events) != 6 or len(set(events)) != 6:
        raise ValueError(f"named_events must hold the six distinct event ids of DR-54, got {events!r}")


def _finish(values: dict, notebook: str, combined_config) -> dict:
    keys = _notebook_keys(notebook)
    if missing := [key for key in keys if key not in values]:
        raise ValueError(f"The parameters of notebook {notebook} lack {', '.join(missing)}")
    mapping = {key: values[key] for key in keys}
    if notebook in ("01", "03"):
        _check_notebook_01_statistics(mapping["network_statistics"])
    if notebook in ("02", "04", "07"):
        _check_named_events(mapping["named_events"])
    if notebook == "07" and tuple(mapping["named_events"]) != tuple(ATTRIBUTION_EVENT_LABELS):
        raise ValueError("Notebook 07 named_events must be the six approved events in date order")
    if notebook not in ("04", "07"):
        mapping["coverage_years"] = tuple(combined_config.coverage_years)
    return mapping


def parameters_from_cell(source: str, notebook: str, combined_config) -> dict:
    """The parameter mapping of a notebook's one parameters cell, read as source (DR-39).

    A T36 key takes a literal by ``ast.literal_eval`` or a bare name of the key's approved constants by its
    value; a missing key or a key assigned anything else is refused by name, and assignments outside T36 are
    ignored. ``coverage_years`` is the combined config's, never the cell's.
    """
    keys = _notebook_keys(notebook)
    values = {}
    for node in ast.parse(source).body:
        if not (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)):
            continue
        name = node.targets[0].id
        if name not in keys:
            continue
        try:
            values[name] = ast.literal_eval(node.value)
        except ValueError:
            allowed = _CONSTANT_KEYS.get(name, ())
            if not (isinstance(node.value, ast.Name) and node.value.id in allowed):
                raise ValueError(
                    f"The parameter {name} must be a literal or one of {', '.join(allowed) or 'no named value'}; "
                    f"got {ast.unparse(node.value)}"
                ) from None
            values[name] = PARAMETER_CONSTANTS[node.value.id]
    return _finish(values, notebook, combined_config)


def parameters_from_namespace(namespace: Mapping, notebook: str, combined_config) -> dict:
    """The same mapping as parameters_from_cell, taken from an executed notebook's variables (DR-39)."""
    keys = _notebook_keys(notebook)
    return _finish({key: namespace[key] for key in keys if key in namespace}, notebook, combined_config)


class _Collector:
    """Accumulates ProductEntry values in order, refusing a repeated cell id or a kind outside KINDS."""

    def __init__(self):
        self.entries: list[ProductEntry] = []
        self._seen: set[str] = set()

    def add(self, kind: str, subject: tuple, target: float | None = None, *, note: bool = False) -> None:
        if kind not in KINDS:
            raise ValueError(f"Product kind {kind!r} is not in products.KINDS")
        cell_id = figure_cell_id(kind, subject, target)
        if cell_id in self._seen:
            raise ValueError(f"Duplicate product {kind} {subject!r} at {target!r}")
        self._seen.add(cell_id)
        key = subject if target is None else (*subject, float(target))
        self.entries.append(ProductEntry(cell_id, kind, key, note))


def _parameter(parameters: Mapping, name: str):
    if name not in parameters:
        raise ValueError(f"The parameters lack {name}")
    return parameters[name]


def attribution_notebook_products(manifests: Sequence[dict], parameters: Mapping) -> tuple[ProductEntry, ...]:
    """The exact ordered products of notebook 02 (T5), derived from the three manifests and the DR-39 mapping.

    ``manifests`` are the combined, coastal-only and pluvial-only bundle manifests. ``parameters`` is the
    mapping ``parameters_from_cell`` or ``parameters_from_namespace`` returns for notebook 02; its ``coverage_years``
    and the section headings carry the record statement (DR-36), so no entry has a caption.
    """
    from .attribution import _common, _depth_families, required_network_keys

    manifests = tuple(manifests)
    if len(manifests) != 3:
        raise ValueError(f"attribution_notebook_products needs the three manifests, got {len(manifests)}")
    project = _parameter(parameters, "combined_project")
    targets = tuple(_parameter(parameters, "targets"))
    ci_targets = tuple(_parameter(parameters, "ci_targets"))
    if missing := [target for target in ci_targets if target not in targets]:
        raise ValueError(f"ci_targets {missing!r} are not among the targets {targets!r}")
    if refused := [target for target in ci_targets if float(target) not in MULTI_EVENT_TARGETS]:
        raise ValueError(
            f"ci_targets {refused!r} are outside the multi-event targets {MULTI_EVENT_TARGETS!r} (G57 Q3, DR-55)"
        )
    named_events = tuple(_parameter(parameters, "named_events"))
    _check_named_events(named_events)
    statistics = _parameter(parameters, "network_statistics")
    families = [(project, family) for family in _common(*(_depth_families(manifest) for manifest in manifests))]
    collector = _Collector()
    # DR-53 group 1: event-based attribution and classification on the six named events (DR-54, DR-57).
    for driver in DRIVERS:
        collector.add(f"attribution-all-events-{driver}", ())
    for kind in _EVENT_KINDS:
        for family in families:
            for event in named_events:
                for rendering in _RENDERINGS:
                    collector.add(kind, (*family, event, rendering))
    for rule in EVENT_RULES:
        for family in families:
            for event in named_events:
                collector.add(f"attribution-event-class-{rule}", (*family, event))
    for family in families:
        for event in named_events:
            collector.add("attribution-negative-event", (*family, event))
    # DR-53 group 2: single-event per cell-hazard-level, at every hazard target.
    for kind in _POINT_KINDS:
        for family in families:
            for target in targets:
                for rendering in _RENDERINGS:
                    collector.add(kind, (*family, rendering), target)
    for kind in ("attribution-exceedance", "attribution-dominance"):
        for family in families:
            for target in targets:
                collector.add(kind, family, target)
    for family in families:
        for target in targets:
            collector.add("attribution-event-id", family, target)
    for rendering in _RENDERINGS:
        for family in families:
            collector.add(f"attribution-fraction-panel-{rendering}", family)
    # DR-53 group 3: multi-event per cell-hazard-level, at the ci_targets (DR-11, DR-55, DR-56).
    for family in families:
        for target in ci_targets:
            collector.add("attribution-event-count", family, target)
    for rendering in _RENDERINGS:
        for family in families:
            for target in ci_targets:
                collector.add("attribution-median", (*family, rendering), target)
    for family in families:
        for target in ci_targets:
            collector.add("attribution-spread", family, target)
    for population in POPULATIONS:
        for rendering in _RENDERINGS:
            for family in families:
                for target in ci_targets:
                    collector.add(f"attribution-population-fraction-{population}", (*family, rendering), target)
    for rule in EVENT_RULES:
        for population in POPULATIONS:
            for family in families:
                for target in ci_targets:
                    collector.add(f"attribution-population-class-{rule}-{population}", family, target)
    for population in POPULATIONS:
        for family in families:
            for target in ci_targets:
                collector.add(f"attribution-population-dominance-{population}", family, target)
    for parameter, map_kind in _SENSITIVITY_FIGURES:
        for family in families:
            for target in ci_targets:
                collector.add(f"attribution-sensitivity-{parameter}-{map_kind}", family, target)
    for map_kind in ("eligible", *MAP_KINDS):
        for family in families:
            for target in ci_targets:
                collector.add(f"attribution-t-{map_kind}", family, target)
    for exceedance_class in EXCEEDANCE_CLASSES:
        for family in families:
            for target in ci_targets:
                collector.add(f"attribution-t-exceedance-{exceedance_class}", family, target)
    # DR-57: the deeper-run count maps and bars beside the landed histograms and summary table.
    for kind in ("attribution-negative-deeper", "attribution-negative-bars"):
        for family in families:
            collector.add(kind, family)
    for kind in ("attribution-negative-histogram", "attribution-negative-joint"):
        for family in families:
            collector.add(kind, family)
    collector.add("attribution-negative-summary", (project,))
    for family, statistic, target in required_network_keys(manifests, statistics, targets):
        collector.add("attribution-network-point", (project, family, statistic.kind, statistic.variable), target)
    return tuple(collector.entries)


def _statistic_rows(manifest: dict, project: str, items) -> list[tuple]:
    """(project, family, Statistic) for every requested frequency statistic the manifest holds."""
    info = manifest.get("network") or {}
    groups = info.get("groups", {})
    rows = []
    for item in items:
        statistic = Statistic(*item)
        rule = _RULES.get(statistic)
        if rule is None or rule.fate != "frequency":
            continue
        rows.extend(
            (project, family, statistic)
            for family in info.get("families", ())
            if family in rule.families and statistic.variable in groups.get(f"/{family}/swmm_{statistic.kind}", ())
        )
    return rows


def _holds(manifest: dict, family: str, item) -> bool:
    groups = (manifest.get("network") or {}).get("groups", {})
    return item.variable in groups.get(f"/{family}/swmm_{item.kind}", ())


def _threshold_rows(manifest: dict, project: str, items) -> list[tuple]:
    info = manifest.get("network") or {}
    rows = []
    for item in items:
        threshold = Threshold(*item)
        rule = _RULES.get(Statistic(threshold.kind, threshold.variable))
        if rule is None or rule.fate not in {"frequency", "threshold"}:
            continue
        rows.extend(
            (project, family, threshold)
            for family in info.get("families", ())
            if family in rule.families and _holds(manifest, family, threshold)
        )
    return rows


def hazard_notebook_products(
    manifest: dict, parameters: Mapping, receipt: Mapping, outline: Mapping
) -> tuple[ProductEntry, ...]:
    """The exact ordered products of notebook 01: the retained landed products of T26 and those of T22.

    ``manifest`` is the combined bundle's, ``parameters`` the DR-39 mapping of notebook 01
    (``parameters_from_cell`` or ``parameters_from_namespace``), ``receipt`` the combined identity
    receipt whose ``head_difference`` field selects the head-difference products, and ``outline`` the
    OUTLINE.json mapping the figures are drawn with. The per-target contrast cells, the per-family area
    cells and the network contrast cells of the landed notebook are replaced and never required.
    """
    from .attribution import _depth_families

    missing = [name for name in ("path", "source", "label", "crs") if name not in outline]
    if missing:
        raise ValueError(f"OUTLINE.json lacks {', '.join(missing)}")
    head = receipt.get("head_difference")
    if not isinstance(head, str) or not (head == "available" or head.startswith("unavailable")):
        raise ValueError(f'The receipt head_difference must be "available" or "unavailable: ...", got {head!r}')
    project = tuple(_parameter(parameters, "projects"))[0]
    targets = tuple(_parameter(parameters, "targets"))
    contrasts = tuple(_tuples(pair) for pair in _parameter(parameters, "contrasts"))
    collector = _Collector()
    families_names = _depth_families(manifest)
    families = [(project, family) for family in families_names]
    for family in families:
        for target in targets:
            for kind in ("binned", "continuous", "ci-width"):
                collector.add(kind, family, target)
    for pair in contrasts:
        for rendering in _RENDERINGS:
            collector.add(f"contrast-{rendering}", pair)
    # T56: the two-row pair figures replace the per-contrast flooded-in-one-only maps; they need both Q2 contrasts.
    pair_contrasts = tuple(pair for pair in contrasts if pair[0][1] == _TIGHT)
    if len(pair_contrasts) >= 2:
        for rendering in _RENDERINGS:
            collector.add(f"contrast-pair-{rendering}", (project,))
        for target in targets:
            collector.add("flooded-in-one-only-pair", (project,), target)
    collector.add("area-by-bin", tuple(families))

    info = manifest.get("network")
    if not info:
        return tuple(collector.entries)
    network_families = tuple(info.get("families", ()))
    statistics = _statistic_rows(manifest, project, _parameter(parameters, "network_statistics"))
    available = {(family, statistic) for _, family, statistic in statistics}
    for statistic in Q1_STATISTICS:
        for family in network_families:
            if (family, statistic) in available:
                collector.add("network-magnitude", (project, family, tuple(statistic)))
    for statistic in Q1_STATISTICS:
        if all((family, statistic) in available for family in (_TIGHT, _LOOSE)):
            collector.add("network-same-variable-difference", (project, tuple(statistic)))
    # DR-61: node hours_flooded and tot_flooded_vol are different quantities in the two models (P67): no companion.
    companions = tuple(statistic for statistic in Q1_STATISTICS if statistic.variable not in _NO_COMPANION)
    for statistic in companions:
        if all((family, statistic) in available for family in (_TIGHT, _LOOSE)):
            collector.add("network-companion-scatter", (project, tuple(statistic)))
    for statistic in companions:
        if all((family, statistic) in available for family in (_TIGHT, _LOOSE)):
            collector.add("network-companion-summary", (project, tuple(statistic)))
    thresholds = _threshold_rows(manifest, project, _parameter(parameters, "network_thresholds"))
    held = {(family, threshold) for _, family, threshold in thresholds}
    threshold_contrasts = []
    for (_, left), (_, right) in (_tuples(pair) for pair in _parameter(parameters, "network_contrasts")):
        threshold_contrasts.extend(
            (project, left, right, threshold)
            for _, family, threshold in thresholds
            if family == left and (right, threshold) in held
        )
    paired = [
        (project, PairedComparison(*item))
        for item in _parameter(parameters, "network_paired_comparisons")
        if _holds(manifest, _TIGHT, Statistic("node", item[0])) and _holds(manifest, _LOOSE, Statistic("node", item[1]))
    ]
    pairs = []
    for family, first, second in _parameter(parameters, "network_threshold_pairs"):
        pair = ThresholdPair(family, Threshold(*first), Threshold(*second))
        if (
            family in network_families
            and _holds(manifest, family, pair.first)
            and _holds(manifest, family, pair.second)
        ):
            pairs.append((project, family, pair))
    inventory = {
        "statistics": statistics,
        "contrasts": [],
        "paired_comparisons": paired,
        "thresholds": thresholds,
        "threshold_contrasts": threshold_contrasts,
        "threshold_pairs": pairs,
        "targets": list(targets),
    }
    for spec in _network_maps(inventory):
        collector.add(spec.kind, _tuples(spec.key), spec.target)
    if head == "available":
        for family in (_TIGHT, _LOOSE):
            if family in network_families:
                collector.add("head-difference", (project, family))
        if {_TIGHT, _LOOSE} <= set(network_families):
            collector.add("head-difference-contrast", (project,))
    for family in network_families:
        collector.add("duration-proxy", (project, family))
    if {_TIGHT, _LOOSE} <= set(network_families):
        collector.add("duration-proxy-agreement", (project,))
        collector.add("duration-proxy-flooding", (project,))
    for statistic in EXCHANGE_STATISTICS:
        if (_TIGHT, statistic) in available:
            # The sign convention of net exchange is the one note under a figure (T56).
            collector.add(
                "exchange-magnitude",
                (project, _TIGHT, tuple(statistic)),
                note=statistic.variable == "coupling_exchange_volume_net",
            )
    if any((_TIGHT, statistic) in available for statistic in EXCHANGE_STATISTICS[:2]) and paired:
        collector.add("exchange-domain-totals", (project,))
    # DR-58: the loosely coupled subsection after the exchange products, whenever the manifest holds the family.
    if _LOOSE_DEPTH in families_names:
        for kind in LOOSE_KINDS:
            collector.add(kind, (project,))
    return tuple(collector.entries)


def timelapse_notebook_products(parameters: Mapping) -> tuple[ProductEntry, ...]:
    """The exact ordered products of notebook 04 (DR-59): one player cell per named event, keyed by its event id."""
    named_events = tuple(_parameter(parameters, "named_events"))
    _check_named_events(named_events)
    collector = _Collector()
    for event in named_events:
        collector.add(TIMELAPSE_KIND, (event,))
    return tuple(collector.entries)


def attribution_timelapse_notebook_products(parameters: Mapping) -> tuple[ProductEntry, ...]:
    """One stable driver-attribution player per approved named event in date order."""
    events = tuple(_parameter(parameters, "named_events"))
    if events != tuple(ATTRIBUTION_EVENT_LABELS):
        raise ValueError("Notebook 07 requires exactly the six approved named events in date order")
    collector = _Collector()
    for event in events:
        collector.add(ATTRIBUTION_TIMELAPSE_KIND, (event,))
    return tuple(collector.entries)


def event_summary_notebook_products(
    volume_layouts: Sequence[str] = (), *, scatter: bool = False
) -> tuple[ProductEntry, ...]:
    """The event-summary figure cells a deck notebook holds: one volume figure per layout, then the scatter.

    A volume figure is keyed by its layout (``"2x3"`` or ``"3x2"``, rows by columns) and is one id per layout; the
    event scatter, one figure of three model panels, has the empty key. At least one product is required.
    """
    layouts = tuple(volume_layouts)
    if unknown := [layout for layout in layouts if layout not in EVENT_VOLUME_LAYOUTS]:
        raise ValueError(f"volume layouts must be among {EVENT_VOLUME_LAYOUTS}, got {unknown!r}")
    if not layouts and not scatter:
        raise ValueError("give at least one volume layout or the scatter")
    collector = _Collector()
    for layout in layouts:
        collector.add(EVENT_VOLUME_TIMESERIES_KIND, (layout,))
    if scatter:
        collector.add(EVENT_SCATTER_KIND, ())
    return tuple(collector.entries)


def _member_rows(readiness: Mapping) -> dict[str, dict]:
    members = readiness.get("members")
    if not isinstance(members, Sequence) or not all(isinstance(row, Mapping) and "member_id" in row for row in members):
        raise ValueError("The readiness record must list its members, each with a member_id")
    rows = {row["member_id"]: row for row in members}
    if len(rows) != len(members):
        raise ValueError("The readiness record lists a member twice")
    return rows


def _passes_heads(row: Mapping, family: str) -> bool:
    """Row R-c of table T43: the member's head series pass in this family, as the readiness record states."""
    return row.get("rows", {}).get("R-c", {}).get(family) == "pass"


def resolution_notebook_products(
    manifests: Sequence[Mapping], readiness: Mapping, parameters: Mapping
) -> tuple[ProductEntry, ...]:
    """The exact ordered products of notebook 03 (DR-43, DR-44, table T42), for the members the readiness names.

    ``manifests`` holds one bundle manifest per member, each carrying the ``member`` key the reducer writes.
    ``readiness`` is the record: its ``members`` list names each declared member by ``member_id``, and
    ``rows`` of an entry gives row R-c per family (``{"R-c": {family: "pass" or the failing check}}``), which
    decides the head-or-proxy metric. ``parameters`` is the DR-39 mapping of notebook 03. Counts follow T42
    with M members, F network families, four targets and two CI targets; a product that cannot run on the
    data (the cross-experiment cells when row R-f fails) is still required, as an unavailable cell.
    """
    from .attribution import _common, _depth_families
    from .exchange import _TIGHT_VARIABLES
    from .resolution import HEAD, PROXY

    members = tuple(_parameter(parameters, "members"))
    reference = _parameter(parameters, "reference_member")
    rows = _member_rows(readiness)
    if len(set(members)) != len(members) or set(members) != rows.keys():
        raise ValueError(f"The members {members!r} differ from those the readiness record names {sorted(rows)!r}")
    if reference not in members:
        raise ValueError(f"reference_member {reference!r} is not one of the members {members!r}")
    by_member = {manifest.get("member"): manifest for manifest in manifests}
    if len(by_member) != len(manifests) or set(by_member) != set(members):
        raise ValueError(f"The manifests name members {sorted(map(str, by_member))!r}, expected {sorted(members)!r}")
    targets = tuple(_parameter(parameters, "targets"))
    ci_targets = tuple(_parameter(parameters, "ci_targets"))
    if missing := [target for target in ci_targets if target not in targets]:
        raise ValueError(f"ci_targets {missing!r} are not among the targets {targets!r}")
    requested = _parameter(parameters, "network_statistics")
    if _TIGHT not in _common(*(_depth_families(by_member[member]) for member in members)):
        raise ValueError(f"Every member needs the {_TIGHT} depth family")
    pruned = tuple(member for member in members if member != reference)
    families = {member: tuple((by_member[member].get("network") or {}).get("families", ())) for member in members}
    held = {
        member: {(family, statistic) for _, family, statistic in _statistic_rows(by_member[member], member, requested)}
        for member in members
    }
    q1 = Q1_STATISTICS

    collector = _Collector()
    for target in targets:
        collector.add("resolution-depth", (_TIGHT,), target)
    if pruned:
        for target in targets:
            for rendering in _RENDERINGS:
                collector.add(f"resolution-difference-{rendering}", (_TIGHT,), target)
        for target in ci_targets:
            collector.add("resolution-ci-width", (_TIGHT,), target)
        for member in pruned:
            for target in targets:
                collector.add("resolution-flooded-in-one-only", (_TIGHT, member), target)
    collector.add("resolution-area-by-bin", (_TIGHT,))
    for target in targets:
        collector.add("resolution-cross-difference", (_TIGHT,), target)
    collector.add("resolution-cross-control", (_TIGHT,))

    for member in members:
        for family in families[member]:
            for statistic in q1:
                if (family, statistic) in held[member]:
                    collector.add("resolution-network-value", (member, family, tuple(statistic)))
    for member in members:
        for family in families[member]:
            metric = HEAD if _passes_heads(rows[member], family) else PROXY
            collector.add("resolution-metric-value", (member, family, metric))
    for member in pruned:
        for family in families[member]:
            for statistic in q1:
                if (family, statistic) in held[member] and (family, statistic) in held[reference]:
                    collector.add("resolution-network-difference", (member, family, tuple(statistic)))
    for family in families[reference]:
        for statistic in q1:
            if (family, statistic) in held[reference] and any((family, statistic) in held[member] for member in pruned):
                collector.add("resolution-rank", (family, tuple(statistic)))
                collector.add("resolution-rank-disagreement", (family, tuple(statistic)))
    if any(entry.kind == "resolution-rank" for entry in collector.entries):
        collector.add("resolution-rank-summary", (reference,))
    for member in pruned:
        for family in families[member]:
            if family in families[reference]:
                heads = _passes_heads(rows[member], family) and _passes_heads(rows[reference], family)
                collector.add("resolution-metric-difference", (member, family, HEAD if heads else PROXY))
    for family in families[reference]:
        if any(family in families[member] for member in pruned):
            collector.add("resolution-metric-rank", (family,))
    for member in members:
        for statistic in q1:
            if all((family, statistic) in held[member] for family in (_TIGHT, _LOOSE)):
                collector.add("resolution-same-variable-difference", (member, tuple(statistic)))

    for quantity, variable in _TIGHT_VARIABLES.items():
        if all(_holds(by_member[member], _TIGHT, Statistic("node", variable)) for member in members):
            collector.add("resolution-exchange-totals", (quantity,))
    collector.add("resolution-provenance", (reference,))
    return tuple(collector.entries)


def spatial_exposure_notebook_products(
    manifests: Sequence[Mapping], readiness: Mapping, exposure_manifest: Mapping, parameters: Mapping
) -> tuple[ProductEntry, ...]:
    """Notebook 06's complete inventory, independent of its rendered cells or output witness.

    The full readiness record fixes the ordered cohort, and the eight staged layer denominators
    fix the unit and cover applicability. The manifest's mapping order is immaterial (JSON may
    have sorted keys); the declared layer order is not. Target-less products retain all targets.
    """
    from .attribution import _depth_families
    from .exposure_layers import CI_ALPHA, CI_TARGETS, COVERS, N_SAMPLES, POINT_TARGETS, SEED, THRESHOLDS_M
    from .spatial_eda import MATERIAL_DIFFERENCE_M

    members = tuple(_parameter(parameters, "members"))
    rows = _member_rows(readiness)
    if readiness.get("status") != FULL_DELIVERY or readiness.get("missing"):
        raise ValueError("Notebook 06 requires full readiness")
    if members != tuple(rows) or members != tuple(readiness.get("cohort", rows)) or len(members) < 2:
        raise ValueError("members must match the ordered cohort in the readiness record")
    reference = _parameter(parameters, "reference_member")
    if reference != "full" or reference not in members:
        raise ValueError("reference_member must be the full member")
    by_member = {manifest.get("member"): manifest for manifest in manifests}
    if len(by_member) != len(manifests) or set(by_member) != set(members):
        raise ValueError("The manifests must name exactly the readiness members")
    if any(_TIGHT not in _depth_families(by_member[member]) for member in members):
        raise ValueError(f"Every member needs the {_TIGHT} depth family")
    targets = tuple(_parameter(parameters, "targets"))
    ci_targets = tuple(_parameter(parameters, "ci_targets"))
    if targets != POINT_TARGETS or ci_targets != CI_TARGETS:
        raise ValueError(f"targets must be {POINT_TARGETS} and ci_targets must be {CI_TARGETS}")
    layers = tuple(_parameter(parameters, "layer_ids"))
    if layers != tuple(SPATIAL_EXPOSURE_LAYERS):
        raise ValueError("layer_ids must name the eight exposure layers in declared order")
    if not isinstance(exposure_manifest.get("layers"), Mapping) or set(exposure_manifest["layers"]) != set(layers):
        raise ValueError("The exposure manifest must name precisely the declared layers")
    thresholds = tuple(_parameter(parameters, "thresholds"))
    if thresholds != THRESHOLDS_M:
        raise ValueError(f"thresholds must be {THRESHOLDS_M}")
    covers = tuple(_parameter(parameters, "cover_values"))
    if covers != COVERS:
        raise ValueError(f"cover_values must be {COVERS}; centre applies only to polygon layers")
    primary_cover = _parameter(parameters, "map_cover")
    primary_threshold = _parameter(parameters, "map_threshold")
    if primary_cover != "f_min=0" or primary_threshold != THRESHOLDS_M[0]:
        raise ValueError("map_cover and map_threshold must be f_min=0 and 0.01 m")
    for name, length in (("depth_edges", 3), ("distance_edges_m", 4), ("sensitivity_distance_edges_m", 4)):
        edges = tuple(_parameter(parameters, name))
        if (
            len(edges) != length
            or not all(math.isfinite(edge) and edge > 0 for edge in edges)
            or not all(left < right for left, right in zip(edges[:-1], edges[1:], strict=True))
        ):
            raise ValueError(f"{name} must hold {length} strictly increasing positive finite edges")
    if tuple(parameters["distance_edges_m"]) == tuple(parameters["sensitivity_distance_edges_m"]):
        raise ValueError("sensitivity_distance_edges_m must differ from distance_edges_m")
    if parameters["depth_edges"][0] != primary_threshold:
        raise ValueError("depth_edges must start at the flooding threshold")
    for name, expected in (
        ("material_m", MATERIAL_DIFFERENCE_M),
        ("seed", SEED),
        ("samples", N_SAMPLES),
        ("ci_alpha", CI_ALPHA),
        ("unit_assignment", "split"),
    ):
        if _parameter(parameters, name) != expected:
            raise ValueError(f"{name} must be {expected!r}")
    for name in ("tile_cells", "memory_budget_bytes"):
        value = _parameter(parameters, name)
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer")

    pruned = tuple(member for member in members if member != reference)
    bands = ("base", "sensitivity")
    metrics = ("material", "crossing", "depth", "coverage")
    collector = _Collector()
    for member in pruned:
        for target in targets:
            collector.add("spatial-depth-class", (member,), target)
    for band in bands:
        for start in range(0, len(pruned), 3):
            collector.add("spatial-distance-bands", (band, *pruned[start : start + 3]))
    for member in pruned:
        for target in targets:
            collector.add("spatial-class-confusion", (member,), target)
    for member in pruned:
        for band in bands:
            for metric in metrics:
                for target in targets:
                    collector.add("spatial-stratum-statistics", (member, band, metric), target)
            collector.add("spatial-stratum-table", (member, band))

    for layer, (measure, unit) in SPATIAL_EXPOSURE_LAYERS.items():
        applicable_covers = ("f_min=0", "f_min=0.5", "centre") if measure == "area" else ("f_min=0", "f_min=0.5")
        for target in targets:
            collector.add("exposure-layer-shares", (layer, primary_cover), target)
        for cover in applicable_covers:
            for target in targets:
                collector.add("exposure-layer-counts", (layer, cover), target)
        for member in members:
            for target in targets:
                collector.add("exposure-cover-sensitivity", (layer, member), target)
                collector.add("exposure-unit-map", (layer, unit, member, primary_threshold, primary_cover), target)
        collector.add("exposure-layer-summary", (layer,))
        collector.add("exposure-unit-summary", (layer, unit))
    for layer in layers:
        for quantity in ("equivalent_count", "exposed_measure"):
            for threshold in thresholds:
                collector.add("exposure-event-frequency", (layer, quantity, threshold, primary_cover))
        collector.add("exposure-event-frequency", (layer, "valid_measure", primary_threshold, primary_cover))
        collector.add("exposure-event-totals", (layer,))
        collector.add("exposure-frequency-table", (layer,))
    collector.add("exposure-provenance", (reference,))
    return tuple(collector.entries)
