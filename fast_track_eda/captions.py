"""The plain words of notebook 06: member, cover, layer, band and header labels, its captions and its table text.

One wording table for the figures, the captions, the tables, the notebook checker and the decks, so a later ruling is
one edit. Data identifiers (member keys such as ``t0p05``, cover keys such as ``f_min=0`` and ``centre``, event ids,
snake_case column names) stay the keys of the products and frames; only the text a reader sees goes through here.
"""

import hashlib
from collections.abc import Mapping, Sequence

import pandas as pd

from . import exposure_layers as exposure
from . import spatial_eda as spatial
from .figures import model_or_member_label, plain_event_id
from .products import SPATIAL_EXPOSURE_LAYERS, ProductEntry

__all__ = [
    "BAND_WORDS",
    "EXPOSURE_NOTE",
    "HEADER_LABELS",
    "KIND_TEXT",
    "METRIC_WORDS",
    "PROVENANCE_EXEMPT_COLUMNS",
    "QUANTITY_NAMES",
    "SPATIAL_NOTE",
    "TECHNICAL_NOTE",
    "caption_cell_id",
    "class_labels",
    "cover_label",
    "cover_phrase",
    "header_label",
    "layer_label",
    "member_label",
    "member_labels",
    "plain_table",
    "spatial_exposure_caption",
]

SPATIAL_NOTE = (
    "Spatial statistics use study-area cell centers with finite depths in both members; unknown cells are counted "
    "separately. Class maps retain the finite class on each side. Full-member point depth classes and nearest-"
    "removed-link distance bands are fixed during the paired bootstrap. Intervals exclude classification "
    "uncertainty; strata with fewer than 100 valid cells are not interpreted. "
    "Light gray: unknown depth; dark gray: outside the study area. Differences describe model fidelity."
)
EXPOSURE_NOTE = (
    "Exposure of the present mapped stock to modeled peak depths; no vulnerability or consequence inference. "
    "Shares are ratios of summed exposed area or length to summed clipped area or length, not means of "
    "feature shares. Valid measure (finite depth) uses the same clipped denominator; missing depth is not dry. "
    "Weighted exposure includes every covered cell, including those whose centers are outside the study area. "
    "The any-cell rule counts the entire clipped measure of features with at least one qualifying wet cell; "
    "the weighted rule counts only the measure intersecting finite wet cells. A stricter cover exclusion is "
    "not evidence of dryness."
)
TECHNICAL_NOTE = "\n\n".join(
    (
        EXPOSURE_NOTE,
        exposure.LICENCE_STATEMENT,
        "Building footprint and parcel product dates (2026-08-11 and 2026-08-18) are reported service metadata, "
        "not independently verified vintages, construction dates or event-era stock. VGIN road centerlines were "
        "retrieved 2026-12-08; no per-feature date is available. Census polygons are 2020; TIGER roads are 2026. "
        "The modeled events are from 2001–2023.",
        "Footprints are model-derived and parcels are legal boundaries: their denominators are separate. "
        "Road centerlines have no width; the weighted road measure is length, sensitive to grid spacing. "
        "Minimum cell cover is area divided by cell area for polygons, length divided by cell width for lines. "
        "Threshold, any-touch versus center and minimum cell coverage are sensitivity choices. "
        "Use unit intersections (split), with largest overlap only as a labeled alternative. Show the clipped "
        "part of Census units, not whole-unit or demographic quantities; units under ten cells' area "
        "are not interpreted.",
        "VGIN item descriptions report CC0 1.0 but identity with the live-service downloads was not verified; "
        "the license of a published input product is unresolved. Research use only here; no raw inputs are published.",
    )
)

# Notebook 06's layer display names. Accept both the layer identifier and an
# already plain name; neither changes the identifier in the input results.
_LAYER_LABELS = {
    "vgin_building_footprints": "Building footprints",
    "vgin_parcels": "Parcels",
    "vgin_road_centerlines": "VGIN road centerlines",
    "tiger_local_roads": "TIGER local roads",
    "tiger_secondary_roads": "TIGER secondary roads",
    "tiger_2020_blocks": "Census blocks",
    "tiger_2020_block_groups": "Census block groups",
    "tiger_2020_tracts": "Census tracts",
}

# The cover rules' display words. The keys are the data keys of the exposure frames and of the product keys.
_COVER_LABELS = {
    "f_min=0": "Any covered cell",
    "f_min=0.5": "At least half cell cover",
    "centre": "Cell center in polygon",
}

BAND_WORDS = {"base": "base distance bands", "sensitivity": "sensitivity distance bands"}
METRIC_WORDS = {
    "depth": "signed depth difference",
    "crossing": "threshold crossing",
    "coverage": "valid coverage",
    "material": "material change",
}
# The exposure quantities as running prose (the figure axes name them through figures_exposure._quantity_label).
QUANTITY_NAMES = {
    "equivalent_count": "exposed equivalent count",
    "exposed_measure": "weighted exposed measure",
    "valid_measure": "finite valid measure",
}

# The introduction of each product kind: the one line above a kind's first product, and the tail of the table captions.
KIND_TEXT = {
    "spatial-depth-class": "Depth classes of each member and full network, including unknown.",
    "spatial-distance-bands": "Nearest removed-link distance bands in two batches per edge set.",
    "spatial-class-confusion": "Grouped counts of class agreement and disagreement.",
    "spatial-stratum-statistics": "Fixed strata: material changes, threshold crossings, signed depth and coverage.",
    "spatial-stratum-table": (
        "Complete aggregate stratum counts, area, statistics, interval bounds and interpretation."
    ),
    "exposure-layer-shares": "Ratios of summed exposed or finite measure to clipped measure.",
    "exposure-layer-counts": "Unpartitioned clipped feature counts and equivalent exposed counts.",
    "exposure-cover-sensitivity": (
        "Alternative applicable cover rules at every threshold; weighted rule is unchanged."
    ),
    "exposure-unit-map": "Derived clipped Census-unit shares; unknown or insufficient units are gray.",
    "exposure-layer-summary": (
        "All members, point targets, thresholds and covers; source features counted before splitting."
    ),
    "exposure-unit-summary": (
        "All members, point targets, thresholds and covers by clipped unit; counts are split pieces for stock "
        "layers, not unique source features."
    ),
    "exposure-event-frequency": (
        "Return periods of per-event totals and paired contrasts, distinct from exposure of cellwise X-year depth."
    ),
    "exposure-event-totals": (
        "All event, member, threshold and cover aggregate totals with signed member minus full network differences."
    ),
    "exposure-frequency-table": (
        "All quantities, thresholds and covers: event-total return periods and contrasts; intervals at 1/2 years, "
        "point only at 5/10 years."
    ),
    "exposure-provenance": (
        "Source retrieval, dates, hashes, grid and CRS transformation, aggregate counts and incidence diagnostics; "
        "no raw source rows."
    ),
}
_PROVENANCE_CAPTION = (
    "Pinned source and processing manifest, including unverified licensing and vintages. Aggregate diagnostics only."
)

# Table headers: the display text of every snake_case column of the five analysis tables.
HEADER_LABELS = {
    "member": "Member",
    "reference": "Reference",
    "target": "Target return period (years)",
    "ref_class": "Reference depth class",
    "band": "Distance band",
    "n_valid": "Valid cells",
    "n_invalid": "Invalid cells",
    "area_m2": "Area (m²)",
    "median_diff_m": "Median difference (m)",
    "mean_diff_m": "Mean difference (m)",
    "n_shallower": "Cells shallower",
    "n_deeper": "Cells deeper",
    "n_false_dry": "Cells falsely dry",
    "n_false_wet": "Cells falsely wet",
    "share_shallower": "Share shallower",
    "share_deeper": "Share deeper",
    "share_shallower_lower": "Share shallower (lower bound)",
    "share_shallower_upper": "Share shallower (upper bound)",
    "share_deeper_lower": "Share deeper (lower bound)",
    "share_deeper_upper": "Share deeper (upper bound)",
    "false_dry": "Falsely dry",
    "false_wet": "Falsely wet",
    "interval": "Interval",
    "interpreted": "Interpreted",
    "unit": "Unit",
    "threshold_m": "Threshold (m)",
    "cover": "Cell cover rule",
    "n_features": "Features",
    "n_exposed": "Features exposed",
    "n_not_exposed": "Features not exposed",
    "n_unknown": "Features unknown",
    "equivalent_count": "Equivalent feature count",
    "equivalent_exposed_count": "Equivalent exposed count",
    "measure_clipped": "Clipped measure",
    "exposed_measure_any_cell": "Exposed measure, any covered cell",
    "exposed_measure": "Exposed measure, weighted",
    "valid_measure": "Valid measure (finite depth)",
    "share_any_cell": "Share, any covered cell",
    "share_weighted": "Share, weighted",
    "valid_share": "Valid share",
    "interpret": "Interpretation",
    "unit_area_full_m2": "Unit area (m²)",
    "unit_area_clipped_m2": "Clipped unit area (m²)",
    "unit_clipped_fraction": "Clipped fraction of unit",
    "unit_unassigned_measure": "Unassigned measure",
    "event_position": "Event position",
    "group": "Event group",
    "event_id": "Event",
    "licence_statement": "License statement",
    "kind": "Quantity kind",
    "return_period_years": "Return period (years)",
    "point": "Point estimate",
    "lower": "Lower bound",
    "upper": "Upper bound",
    "quantity": "Quantity",
    "domain_centre_outside_weight_share": "Domain weight share on cells with center outside the study area",
    "unit_centre_outside_weight_share": "Unit weight share on cells with center outside the study area",
}
_DIFF_SUFFIX = "_diff"
# The provenance table's text columns that echo the pinned manifest keep the manifest's words, because rewording
# them changes ``exposure_inputs/manifest.json``, whose digest the notebook pins (a separate data-pin chunk would).
PROVENANCE_EXEMPT_COLUMNS = ("uncertainty_notes", "licence_statement", "transformation", "transformation_provenance")
_WORDS = {
    "sha256": "SHA-256",
    "url": "URL",
    "crs": "CRS",
    "gpkg": "GeoPackage",
    "geojson": "GeoJSON",
    "utc": "UTC",
    "wkid": "WKID",
    "id": "ID",
    "gis": "GIS",
}
_UNIT_SUFFIXES = {"m": "(m)", "m2": "(m²)"}


def _sentence(column: str) -> str:
    """Snake_case to sentence case with units, for columns that no table above names (the provenance table)."""
    words = column.split("_")
    unit = _UNIT_SUFFIXES.get(words[-1]) if len(words) > 1 else None
    if unit:
        words = words[:-1]
    text = " ".join(_WORDS.get(word, word) for word in words)
    text = text[0].upper() + text[1:]
    return f"{text} {unit}" if unit else text


def header_label(kind: str, column: str) -> str:
    """The display header of a column of the table of product ``kind`` (``Pruned member`` in the spatial table)."""
    if kind == "spatial-stratum-table" and column == "member":
        return "Pruned member"
    if column in HEADER_LABELS:
        return HEADER_LABELS[column]
    if column.endswith(_DIFF_SUFFIX) and column.removesuffix(_DIFF_SUFFIX) in HEADER_LABELS:
        base = HEADER_LABELS[column.removesuffix(_DIFF_SUFFIX)]
        return f"{base} difference (member minus full network)"
    return _sentence(column)


def member_label(member: str) -> str:
    """The display name of a member: ``t0p05`` reads ``0.05 m²``, ``full`` the full network."""
    return model_or_member_label(member.removeprefix("norfolk_resolution_"))


def member_labels(members) -> dict[str, str]:
    return {member: member_label(member) for member in members}


def layer_label(layer: str) -> str:
    return _LAYER_LABELS.get(layer, layer)


def cover_label(cover: str) -> str:
    """Explain the cover rule, including that the any-cell cover is not a threshold on the weighted share."""
    return _COVER_LABELS[cover]


def cover_phrase(cover: str) -> str:
    """The cover rule inside a sentence: ``cell center in polygon``."""
    label = cover_label(cover)
    return label[0].lower() + label[1:]


def class_labels(edges: Sequence[float], unit: str) -> tuple[str, ...]:
    """The class names a legend draws for the classes between ``edges``: ``< 10 m``, ``10 to < 25 m``, ``≥ 100 m``."""
    labels = [f"< {edges[0]:g} {unit}"]
    labels.extend(f"{lo:g} to < {hi:g} {unit}" for lo, hi in zip(edges[:-1], edges[1:], strict=True))
    labels.append(f"≥ {edges[-1]:g} {unit}")
    return tuple(labels)


def _joined(labels: Sequence[str]) -> str:
    return ", ".join(labels)


def _edge_list(edges: Sequence[float]) -> str:
    names = [f"{edge:g}" for edge in edges]
    return f"{', '.join(names[:-1])} and {names[-1]} m"


def _prose(label: str) -> str:
    return label[0].lower() + label[1:]


def caption_cell_id(entry: ProductEntry) -> str:
    """The id of the markdown caption cell above a product cell (the id the notebook gives it)."""
    return "text-" + hashlib.md5(entry.cell_id.encode()).hexdigest()[:16]


def spatial_exposure_caption(entry: ProductEntry, parameters: Mapping) -> str:
    """The plain-language caption of a notebook-06 product (a figure or a table), with no raw member or cover key.

    ``parameters`` is the notebook's parameter mapping: ``members``, ``reference_member``, ``ci_targets``,
    ``distance_edges_m`` and ``sensitivity_distance_edges_m`` are read.
    """
    kind, key = entry.kind, entry.key
    reference = _prose(member_label(parameters["reference_member"]))
    if kind == "spatial-distance-bands":
        band, *batch = key
        edges = parameters["distance_edges_m" if band == "base" else "sensitivity_distance_edges_m"]
        return (
            f"TRITON-SWMM: {_joined([member_label(m) for m in batch])} against {reference}; nearest removed-link "
            f"distances in {BAND_WORDS[band]} ({_edge_list(edges)}); study area only, outside dark gray."
        )
    if kind.startswith("spatial-"):
        member = member_label(key[0])
        if kind == "spatial-stratum-table":
            return (
                f"TRITON-SWMM: {member} minus {reference}, {BAND_WORDS[key[1]]}; complete study area strata including "
                "unknown cells, point results for all four targets and paired bootstrap material-share bounds at "
                "1/2 years."
            )
        target = key[-1]
        statistics = kind == "spatial-stratum-statistics"
        detail = f" {BAND_WORDS[key[1]]}, {METRIC_WORDS[key[2]]} metric." if statistics else ""
        interval = (
            " Paired bootstrap material-share bounds on fixed strata."
            if statistics and key[2] == "material" and target in parameters["ci_targets"]
            else " Point only."
        )
        return (
            f"TRITON-SWMM: {member} against {reference}, {target:g}-year point depths; study area cell centers, "
            f"unknown depth counted separately.{detail}{interval}"
        )
    if kind == "exposure-provenance":
        return _PROVENANCE_CAPTION
    layer = key[0]
    measure = SPATIAL_EXPOSURE_LAYERS[layer][0]
    members = _joined([member_label(m) for m in parameters["members"]])
    prefix = (
        f"TRITON-SWMM: {layer_label(layer)}, exposure of present mapped stock to modeled depth; clipped {measure} "
        "denominator, finite valid and unknown measure distinguished."
    )
    if kind == "exposure-event-frequency":
        _, quantity, threshold, cover = key
        return (
            f"{prefix} {members}; per-event {QUANTITY_NAMES[quantity]} return period, threshold {threshold:g} m, "
            f"{cover_phrase(cover)}; Paired bootstrap at 1/2 years, point only at 5/10 years; member minus "
            f"{reference} is fidelity difference."
        )
    if kind in ("exposure-layer-summary", "exposure-unit-summary", "exposure-event-totals", "exposure-frequency-table"):
        return f"{prefix} {members}. {KIND_TEXT[kind]}"
    target = key[-1]
    if kind == "exposure-unit-map":
        _, unit, member, threshold, cover, _ = key
        subject = (
            f"{member_label(member)}, {layer_label(unit)} aggregates; {threshold:g} m, {cover_phrase(cover)}; "
            "clipped units only, insufficient area not interpreted."
        )
    elif kind == "exposure-cover-sensitivity":
        covers = ["f_min=0", "f_min=0.5", *(["centre"] if measure == "area" else [])]
        subject = (
            f"{member_label(key[1])}; {_joined([cover_phrase(c) for c in covers])}, all four thresholds; "
            "stricter cover exclusion is not dryness."
        )
    else:
        tail = (
            "Unpartitioned feature counts, not-exposed by rule is not dry."
            if kind == "exposure-layer-counts"
            else "Any-cell and weighted shares, finite coverage."
        )
        subject = f"{members}; {cover_phrase(key[1])}, all four thresholds. {tail}"
    return f"{prefix} Cellwise {target:g}-year point depth map. {subject}"


def plain_table(
    kind: str,
    frame: pd.DataFrame,
    *,
    edges_m: Sequence[float] = spatial.DISTANCE_EDGES_M,
    depth_edges: Sequence[float] = spatial.DEPTH_EDGES,
) -> pd.DataFrame:
    """A copy of a notebook-06 table with plain headers and plain values, ready for ``to_html``.

    Member, reference and cover keys read as their labels, ``event_id`` as ``plain_event_id``, and the spatial
    table's band and reference class as the labels the figures draw (``edges_m`` and ``depth_edges`` are the edge
    sets of the table's band set), the exposure quantity as its ``QUANTITY_NAMES`` words, and the provenance table's
    layer ids as layer names. The provenance table keeps every other value except the one convention text that says
    ``centre``; its four manifest text columns (``PROVENANCE_EXEMPT_COLUMNS``) are untouched.
    """
    table = frame.copy()
    for column in ("member", "reference"):
        if column in table:
            table[column] = table[column].map(member_label)
    if "cover" in table:
        table["cover"] = table["cover"].map(cover_label)
    if "event_id" in table:
        table["event_id"] = table["event_id"].map(plain_event_id)
    if kind == "spatial-stratum-table":
        bands = class_labels(edges_m, "m")
        depth = {-1: "Unknown reference", **dict(enumerate(class_labels(depth_edges, "m")))}
        table["band"] = table["band"].map(dict(enumerate(bands)))
        table["ref_class"] = table["ref_class"].map(depth)
    if "quantity" in table:
        table["quantity"] = table["quantity"].map(lambda name: QUANTITY_NAMES[name].capitalize())
    for column in ("layer_id", "unit_layer"):
        if column in table:
            table[column] = table[column].map(layer_label)
    if "grid_edge_convention" in table:
        table["grid_edge_convention"] = table["grid_edge_convention"].str.replace("centre", "center")
    headers = [header_label(kind, column) for column in table.columns]
    if len(set(headers)) != len(headers):
        raise ValueError(f"The {kind} headers are not unique: {headers}")
    table.columns = headers
    return table
