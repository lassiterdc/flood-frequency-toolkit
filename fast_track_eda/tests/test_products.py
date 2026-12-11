"""The sensitivity set and the required-product tables of both notebooks."""

from collections import Counter
from dataclasses import replace
from types import SimpleNamespace

import pytest

from fast_track_eda.figures import figure_cell_id
from fast_track_eda.network import (
    _RULES,
    DEFAULT_PAIRED_COMPARISONS,
    DEFAULT_STATISTICS,
    DEFAULT_THRESHOLD_PAIRS,
    DEFAULT_THRESHOLDS,
)
from fast_track_eda.products import (
    EXCHANGE_STATISTICS,
    KINDS,
    LOOSE_KINDS,
    NOTEBOOK_01_ONLY_STATISTICS,
    NOTEBOOK_01_PARAMETERS,
    NOTEBOOK_01_STATISTICS,
    NOTEBOOK_02_PARAMETERS,
    NOTEBOOK_03_PARAMETERS,
    NOTEBOOK_04_PARAMETERS,
    NOTEBOOK_06_PARAMETERS,
    PARAMETER_CONSTANTS,
    Q1_STATISTICS,
    SPATIAL_EXPOSURE_TABLE_KINDS,
    ProductEntry,
    SensitivitySet,
    _Collector,
    attribution_notebook_products,
    ATTRIBUTION_EVENT_LABELS, attribution_timelapse_notebook_products, event_summary_notebook_products,
    hazard_notebook_products,
    parameters_from_cell,
    parameters_from_namespace,
    resolution_notebook_products,
    spatial_exposure_notebook_products,
    timelapse_notebook_products,
)

PROJECT = "norfolk_observed_combined"
TARGETS = (1, 2, 5, 10)
CI_TARGETS = (1, 2, 5)
NAMED_EVENTS = ("E1", "E2", "E3", "E4", "E5", "E6")
COVERAGE_YEARS = tuple(range(2001, 2019))
RECORD_YEARS = len(COVERAGE_YEARS)
TIGHT, LOOSE = "tritonswmm", "swmm_only"
OUTLINE = {"path": "outline.shp", "source": "estate", "label": "watershed", "crs": "EPSG:32147"}


def _kinds(entries):
    return Counter(entry.kind for entry in entries)


@pytest.mark.parametrize(
    ("name", "vector"),
    [
        ("compound_threshold_values", (0.05, 0.2, 0.3)),  # the base 0.1 is missing
        ("compound_threshold_values", (0.05, 0.1)),  # two values
        ("compound_threshold_values", (0.05, 0.1, 0.1)),  # a repeated value
        ("compound_share_values", (0.1, 0.25, 1.5)),  # a share above one
        ("flooding_threshold_values", (0.0, 0.01, 0.03)),  # a threshold that is not positive
        ("negative_compound_cutoff_values", (0.001, 0.01, float("inf"))),
        ("driver_share_values", (0.25, 0.5, 0.75, 0.9)),  # four values
    ],
)
def test_sensitivity_set_refuses_a_malformed_vector(name, vector):
    with pytest.raises(ValueError, match=name):
        replace(SensitivitySet.t21(), **{name: vector})


def test_sensitivity_set_refuses_a_base_outside_its_vector():
    with pytest.raises(ValueError, match="flooding_threshold_values.*base value"):
        replace(SensitivitySet.t21(), flooding_threshold_m=0.02)


def test_t21_alternatives_and_cutoffs():
    t21 = SensitivitySet.t21()
    assert t21.alternatives("compound_threshold") == (0.05, 0.2)
    assert t21.alternatives("flooding_threshold_m") == (0.03, 0.1)
    assert t21.cutoffs == (0.0, 0.001, 0.01, 0.03)


def test_notebook_01_only_statistics_are_tight_only_exchange_frequencies():
    assert {item.variable for item in NOTEBOOK_01_ONLY_STATISTICS} == {
        "coupling_exchange_peak_to_network",
        "coupling_exchange_volume_to_network",
        "coupling_exchange_duration_to_surface",
        "coupling_exchange_volume_net",
    }
    for item in (*Q1_STATISTICS, *EXCHANGE_STATISTICS, *NOTEBOOK_01_ONLY_STATISTICS):
        assert _RULES[item].fate == "frequency"
    for item in NOTEBOOK_01_ONLY_STATISTICS:
        rule = _RULES[item]
        assert (rule.absent, rule.families) == ("exchange", (TIGHT,))


def _network_groups(*, exchange):
    link = ["max_flow", "max_over_full_flow", "hours_full_both_ends", "max_velocity"]
    node = [
        "hours_surcharged",
        "max_height_above_crown",
        "hours_flooded",
        "tot_flooded_vol",
        "smallest_depth_below_rim",
        "max_flood_rate",
    ]
    groups = {f"/{family}/swmm_link": list(link) for family in (TIGHT, LOOSE)}
    groups |= {f"/{family}/swmm_node": list(node) for family in (TIGHT, LOOSE)}
    if exchange:
        groups[f"/{TIGHT}/swmm_node"] += [item.variable for item in EXCHANGE_STATISTICS]
    return groups


def _manifest(families, *, exchange=False):
    groups = {f"{family}/triton/summary": ["max_flood_depth"] for family in families}
    return {"groups": groups, "network": {"families": [TIGHT, LOOSE], "groups": _network_groups(exchange=exchange)}}


def _attribution_parameters(**changes):
    return {
        "combined_project": PROJECT,
        "targets": TARGETS,
        "ci_targets": CI_TARGETS,
        "named_events": NAMED_EVENTS,
        "network_statistics": (("link", "max_flow"), ("node", "hours_flooded")),
        "coverage_years": COVERAGE_YEARS,
    } | changes


def _attribution_entries(**changes):
    manifests = (
        _manifest((TIGHT, "triton_only", "triton_loose")),
        _manifest((TIGHT, "triton_only")),
        _manifest((TIGHT, "triton_only")),
    )
    return attribution_notebook_products(manifests, _attribution_parameters(**changes))


def test_attribution_products_count_table_t5_for_the_observed_families():
    entries = _attribution_entries()
    families, targets, ci, events = 2, len(TARGETS), len(CI_TARGETS), len(NAMED_EVENTS)
    network_keys = 2 * 2  # max_flow and hours_flooded in tritonswmm and swmm_only
    expected = {
        # Group 1 (DR-54, DR-57): the six named events, per family.
        "attribution-all-events-fraction": 1,
        "attribution-all-events-fraction-wide": 1,
        "attribution-event-fraction": families * events * 2,
        "attribution-event-counterfactual": families * events * 2,
        "attribution-event-depth-difference": families * events * 2,
        "attribution-negative-event": families * events,
        # Group 2: the X-year event of each cell, at every hazard target.
        "attribution-point": families * targets * 2,
        "attribution-counterfactual": families * targets * 2,
        "attribution-depth-difference": families * targets * 2,
        "attribution-exceedance": families * targets,
        "attribution-dominance": families * targets,
        "attribution-event-id": families * targets,
        "attribution-fraction-panel-binned": families,
        "attribution-fraction-panel-continuous": families,
        # Group 3: the multi-event methods, at the ci_targets.
        "attribution-event-count": families * ci,
        "attribution-median": families * ci * 2,
        "attribution-spread": families * ci,
        "attribution-sensitivity-compound_threshold-any_map": families * ci,
        "attribution-sensitivity-compound_threshold-share_map": families * ci,
        "attribution-sensitivity-compound_share-share_map": families * ci,
        "attribution-sensitivity-driver_threshold-driver_map": families * ci,
        "attribution-sensitivity-driver_share-driver_map": families * ci,
        "attribution-t-eligible": families * ci,
        "attribution-t-any_map": families * ci,
        "attribution-t-share_map": families * ci,
        "attribution-t-driver_map": families * ci,
        "attribution-t-exceedance-neither": families * ci,
        "attribution-t-exceedance-coastal_only": families * ci,
        "attribution-t-exceedance-pluvial_only": families * ci,
        "attribution-t-exceedance-both": families * ci,
        "attribution-negative-deeper": families,
        "attribution-negative-bars": families,
        "attribution-negative-histogram": families,
        "attribution-negative-joint": families,
        "attribution-negative-summary": 1,
        "attribution-network-point": network_keys * targets,
    }
    for rule in ("threshold-four", "threshold-three", "dominance"):
        expected[f"attribution-event-class-{rule}"] = families * events
    for population in ("ci", "abs-band", "rel-band"):
        expected[f"attribution-population-fraction-{population}"] = families * ci * 2
        expected[f"attribution-population-dominance-{population}"] = families * ci
        for rule in ("threshold-four", "threshold-three", "dominance"):
            expected[f"attribution-population-class-{rule}-{population}"] = families * ci
    assert _kinds(entries) == expected
    # T5's counts for two families: 72 event figures, 36 event classes, 36 population fractions, 72 classifications.
    assert sum(n for k, n in expected.items() if k.startswith("attribution-event-") and "class" not in k) == 72 + 8 + 6
    assert "attribution-negative-count" not in _kinds(entries)  # the cutoff count map is no required product
    assert len({entry.cell_id for entry in entries}) == len(entries)
    assert not any("triton_loose" in entry.key for entry in entries)  # only the combined ensemble holds it
    # DR-53's order: the event-based group, the single-event group, then the multi-event group.
    order = [entry.kind for entry in entries]
    assert order[:2] == ["attribution-all-events-fraction", "attribution-all-events-fraction-wide"]
    assert (
        order.index("attribution-event-fraction") < order.index("attribution-point") < order.index("attribution-median")
    )


def test_attribution_products_carry_no_caption_and_have_no_ten_year_ci_figure():
    entries = _attribution_entries()
    assert "caption" not in ProductEntry._fields  # DR-36: the record statement is in the section heading
    assert not any(entry.note for entry in entries)
    for entry in entries:
        if "sensitivity" in entry.kind or entry.kind == "attribution-median":
            assert entry.key[-1] in CI_TARGETS
    ten = [entry for entry in entries if entry.kind == "attribution-network-point" and entry.key[-1] == 10.0]
    assert ten
    point = next(entry for entry in entries if entry.kind == "attribution-point")
    assert point.cell_id == figure_cell_id("attribution-point", point.key[:-1], point.key[-1])
    # One fraction panel of each rendering per family, with no target of its own (T56).
    panels = [entry for entry in entries if entry.kind.startswith("attribution-fraction-panel")]
    assert [entry.key for entry in panels] == [(PROJECT, family) for family in ("tritonswmm", "triton_only")] * 2
    for kind in ("attribution-all-events-fraction", "attribution-all-events-fraction-wide"):
        assert [entry for entry in entries if entry.kind == kind] == [ProductEntry(figure_cell_id(kind, ()), kind, ())]


def test_attribution_products_refuse_a_ci_target_outside_the_targets():
    with pytest.raises(ValueError, match="ci_targets"):
        _attribution_entries(ci_targets=(1, 3))


def test_attribution_products_refuse_ten_years_as_a_multi_event_target_and_six_events_only():
    with pytest.raises(ValueError, match=r"ci_targets .*10.*multi-event"):
        _attribution_entries(ci_targets=(1, 2, 5, 10))
    with pytest.raises(ValueError, match="named_events"):
        _attribution_entries(named_events=NAMED_EVENTS[:5])
    with pytest.raises(ValueError, match="named_events"):
        _attribution_entries(named_events=("E1",) * 6)


def _hazard_parameters(**changes):
    contrasts = (
        ((PROJECT, TIGHT), (PROJECT, "triton_only")),
        ((PROJECT, TIGHT), (PROJECT, "triton_loose")),
        ((PROJECT, "triton_loose"), (PROJECT, "triton_only")),
    )
    return {
        "projects": (PROJECT,),
        "contrasts": contrasts,
        "targets": TARGETS,
        "network_statistics": (*Q1_STATISTICS, *EXCHANGE_STATISTICS),
        "network_thresholds": DEFAULT_THRESHOLDS,
        "network_contrasts": (((PROJECT, TIGHT), (PROJECT, LOOSE)),),
        "network_paired_comparisons": DEFAULT_PAIRED_COMPARISONS,
        "network_threshold_pairs": DEFAULT_THRESHOLD_PAIRS,
        "coverage_years": COVERAGE_YEARS,
    } | changes


def _hazard_entries(head="available", *, exchange=True):
    manifest = _manifest((TIGHT, "triton_only", "triton_loose"), exchange=exchange)
    return hazard_notebook_products(manifest, _hazard_parameters(), {"head_difference": head}, OUTLINE)


def test_hazard_products_count_table_t22_beside_the_retained_t26_products():
    kinds = _kinds(_hazard_entries())
    families, targets, contrasts = 3, len(TARGETS), 3
    statistics, exchange = len(Q1_STATISTICS), len(EXCHANGE_STATISTICS)
    network_families = 2
    # T26: the retained depth products and the landed network rows.
    assert kinds["binned"] == kinds["continuous"] == kinds["ci-width"] == families * targets
    rows = statistics * network_families + exchange
    assert kinds["network-value"] == kinds["network-ci-width"] == rows * targets
    assert kinds["network-paired-comparison"] == len(DEFAULT_PAIRED_COMPARISONS) * targets
    assert {"network-minimum-exceedance", "network-bounds"} <= set(kinds)
    # T22.
    assert kinds["contrast-binned"] == kinds["contrast-continuous"] == contrasts
    # T56: the two-row pair figures stand for the two Q2 contrasts beginning at tritonswmm.
    assert kinds["contrast-pair-binned"] == kinds["contrast-pair-continuous"] == 1
    assert kinds["flooded-in-one-only-pair"] == targets
    assert "flooded-in-one-only" not in kinds
    # DR-61: node hours_flooded and tot_flooded_vol are different quantities in the two models: no companion.
    assert kinds["network-companion-scatter"] == kinds["network-companion-summary"] == statistics - 2
    assert all(kind in kinds for kind in LOOSE_KINDS)
    assert kinds["area-by-bin"] == 1
    assert kinds["network-magnitude"] == statistics * network_families
    assert kinds["network-same-variable-difference"] == statistics
    assert kinds["head-difference"] == network_families
    assert kinds["head-difference-contrast"] == 1
    assert kinds["duration-proxy"] == network_families
    assert kinds["duration-proxy-agreement"] == kinds["duration-proxy-flooding"] == 1
    assert kinds["exchange-magnitude"] == exchange
    assert kinds["exchange-domain-totals"] == 1
    for replaced in ("contrast", "area", "network-contrast"):
        assert replaced not in kinds


def test_hazard_products_require_the_proxy_always_and_the_head_difference_only_when_available():
    available, unavailable = _kinds(_hazard_entries()), _kinds(_hazard_entries(head="unavailable: no heads"))
    difference = {key: available[key] - unavailable[key] for key in available if available[key] != unavailable[key]}
    assert difference == {"head-difference": 2, "head-difference-contrast": 1}
    assert unavailable["duration-proxy"] == available["duration-proxy"]


def test_hazard_products_skip_exchange_products_the_manifest_does_not_record():
    kinds = _kinds(_hazard_entries(exchange=False))
    assert not {"exchange-magnitude", "exchange-domain-totals", "network-paired-comparison"} & set(kinds)
    assert kinds["network-magnitude"] == len(Q1_STATISTICS) * 2


def test_hazard_products_carry_one_note_and_refuse_a_bad_receipt_or_outline():
    entries = _hazard_entries()
    noted = [entry for entry in entries if entry.note]
    # T56: the sign convention of net exchange is the one note under a figure.
    assert [(entry.kind, entry.key[-1]) for entry in noted] == [
        ("exchange-magnitude", ("node", "coupling_exchange_volume_net"))
    ]
    with pytest.raises(ValueError, match="head_difference"):
        _hazard_entries(head="maybe")
    with pytest.raises(ValueError, match="OUTLINE.json lacks label"):
        hazard_notebook_products(
            _manifest((TIGHT, "triton_only")),
            _hazard_parameters(),
            {"head_difference": "available"},
            {"path": "x", "source": "y", "crs": "EPSG:32147"},
        )


# ---------------------------------------------------------------- DR-39 and table T38

_CONTRASTS = (
    f'(("{PROJECT}", "tritonswmm"), ("{PROJECT}", "triton_only")),'
    f' (("{PROJECT}", "tritonswmm"), ("{PROJECT}", "triton_loose")),'
    f' (("{PROJECT}", "triton_loose"), ("{PROJECT}", "triton_only"))'
)
# The tagged parameters cell of notebook 01 at estate ecc3d87 with severe_depth and sensitivity_depth removed and
# the DR-39 additions (P1); keys are in landed order.
NB01 = {
    "projects": f'("{PROJECT}",)',
    "contrasts": f"({_CONTRASTS})",
    "threshold": "0.01  # m",
    "threshold_values": "(0.01, 0.03, 0.1)",
    "continuous_scale": '"log"',
    "targets": "(1, 2, 5, 10)  # years",
    "seed": "42",
    "samples": "500",
    "ci_alpha": "0.1",
    "tile_cells": "1024",
    "memory_budget_bytes": "2 * 1024**3",
    "network_statistics": "NOTEBOOK_01_STATISTICS",
    "network_thresholds": "DEFAULT_THRESHOLDS",
    "network_contrasts": f'((("{PROJECT}", "tritonswmm"), ("{PROJECT}", "swmm_only")),)',
    "network_paired_comparisons": "DEFAULT_PAIRED_COMPARISONS",
    "network_threshold_pairs": "DEFAULT_THRESHOLD_PAIRS",
}
# The tagged parameters cell of notebook 02 at ecc3d87 with phase removed and the DR-39 additions (P2).
NB02 = {
    "combined_project": f'"{PROJECT}"',
    "coastal_project": '"norfolk_observed_coastal_only"',
    "pluvial_project": '"norfolk_observed_pluvial_only"',
    "threshold": "0.01  # m, the flooding threshold of notebook 01",
    "targets": "(1, 2, 5, 10)  # years",
    "ci_targets": "(1, 2, 5)",
    "named_events": '("E1", "E2", "E3", "E4", "E5", "E6")',
    "population_abs_band_m": "0.05",
    "population_rel_band": "0.10",
    "seed": "42",
    "samples": "500",
    "ci_alpha": "0.1",
    "tile_cells": "1024",
    "memory_budget_bytes": "2 * 1024**3",
    "network_statistics": "DEFAULT_STATISTICS",
    "spread_statistic": '"iqr"  # "iqr", "mad" or "std"',
    "negative_compound_cutoff_m": "0.01  # m",
    "compound_threshold": "0.1",
    "compound_share": "0.25",
    "driver_threshold": "0.5",
    "driver_share": "0.5",
    "threshold_values": "(0.01, 0.03, 0.1)",
    "compound_threshold_values": "(0.05, 0.1, 0.2)",
    "compound_share_values": "(0.1, 0.25, 0.5)",
    "driver_threshold_values": "(0.3, 0.5, 0.7)",
    "driver_share_values": "(0.25, 0.5, 0.75)",
    "negative_compound_cutoff_m_values": "(0.001, 0.01, 0.03)",
}
CONFIG = SimpleNamespace(coverage_years=COVERAGE_YEARS)


def _cell(base, **changes):
    """The cell source of a fixture; a change of None removes the assignment."""
    lines = {**base, **changes}
    return "\n".join(f"{name} = {value}" for name, value in lines.items() if value is not None)


def _both(source, notebook):
    """The mapping of the cell read as source and of the same cell executed with the named values imported."""
    from_cell = parameters_from_cell(source, notebook, CONFIG)
    namespace = dict(PARAMETER_CONSTANTS)
    exec(source, namespace)  # noqa: S102 - the fixture's own assignments
    from_namespace = parameters_from_namespace(namespace, notebook, CONFIG)
    assert from_cell == from_namespace
    return from_cell


def _hazard_from(mapping):
    manifest = _manifest((TIGHT, "triton_only", "triton_loose"), exchange=True)
    return hazard_notebook_products(manifest, mapping, {"head_difference": "available"}, OUTLINE)


def _attribution_from(mapping):
    manifests = (
        _manifest((TIGHT, "triton_only", "triton_loose")),
        _manifest((TIGHT, "triton_only")),
        _manifest((TIGHT, "triton_only")),
    )
    return attribution_notebook_products(manifests, mapping)


def test_p1_notebook_01_cell_and_namespace_give_one_mapping_with_every_t36_key():
    mapping = _both(_cell(NB01), "01")
    assert set(mapping) == {*NOTEBOOK_01_PARAMETERS, "coverage_years"}
    assert mapping["network_statistics"] == NOTEBOOK_01_STATISTICS
    assert mapping["network_thresholds"] == DEFAULT_THRESHOLDS
    kinds = _kinds(_hazard_from(mapping))
    assert kinds["exchange-magnitude"] == len(NOTEBOOK_01_ONLY_STATISTICS) + 2  # the four of DR-37 and the two landed
    assert kinds["network-paired-comparison"] == len(DEFAULT_PAIRED_COMPARISONS) * len(TARGETS)
    assert {"network-minimum-exceedance", "network-threshold-agreement"} <= set(kinds)
    assert kinds["flooded-in-one-only-pair"] == len(TARGETS)


def test_p2_notebook_02_cell_and_namespace_give_one_mapping_with_ci_products_at_one_two_and_five_years():
    mapping = _both(_cell(NB02), "02")
    assert set(mapping) == {*NOTEBOOK_02_PARAMETERS, "coverage_years"}
    assert mapping["network_statistics"] == DEFAULT_STATISTICS
    entries = _attribution_from(mapping)
    ci_kinds = ("attribution-median", "attribution-spread", "attribution-t-eligible", "attribution-t-any_map")
    assert {entry.key[-1] for entry in entries if entry.kind in ci_kinds} == {1.0, 2.0, 5.0}


def test_p3_a_literal_of_the_fourteen_statistics_gives_the_mapping_of_p1():
    literal = repr(tuple(tuple(item) for item in NOTEBOOK_01_STATISTICS))
    assert _both(_cell(NB01, network_statistics=literal), "01") == _both(_cell(NB01), "01")


def test_n1_a_missing_key_is_refused_naming_it_by_both_readers():
    source = _cell(NB01, threshold_values=None)
    with pytest.raises(ValueError, match="threshold_values"):
        parameters_from_cell(source, "01", CONFIG)
    namespace = dict(PARAMETER_CONSTANTS)
    exec(source, namespace)  # noqa: S102
    with pytest.raises(ValueError, match="threshold_values"):
        parameters_from_namespace(namespace, "01", CONFIG)


def test_n2_the_default_statistics_lack_the_exchange_additions_in_notebook_01_only():
    source = _cell(NB01, network_statistics="DEFAULT_STATISTICS")
    with pytest.raises(ValueError, match="coupling_exchange_peak_to_network"):
        parameters_from_cell(source, "01", CONFIG)
    namespace = dict(PARAMETER_CONSTANTS)
    exec(source, namespace)  # noqa: S102
    with pytest.raises(ValueError, match="coupling_exchange_peak_to_network"):
        parameters_from_namespace(namespace, "01", CONFIG)
    assert parameters_from_cell(_cell(NB02, network_statistics="DEFAULT_STATISTICS"), "02", CONFIG)


def test_n3_an_unknown_name_is_refused_naming_the_key():
    source = _cell(NB01, network_thresholds="DEFAULT_PAIRED_COMPARISONS_TYPO")
    with pytest.raises(ValueError, match="network_thresholds"):
        parameters_from_cell(source, "01", CONFIG)
    with pytest.raises(NameError, match="DEFAULT_PAIRED_COMPARISONS_TYPO"):
        exec(source, dict(PARAMETER_CONSTANTS))  # noqa: S102
    # A real constant of another key is no more acceptable for this key.
    with pytest.raises(ValueError, match="network_thresholds"):
        parameters_from_cell(_cell(NB01, network_thresholds="DEFAULT_PAIRED_COMPARISONS"), "01", CONFIG)


def test_n4_a_roster_in_the_cell_is_ignored_for_the_combined_configs():
    mapping = _both(_cell(NB01, coverage_years="(2000, 2001)"), "01")
    assert mapping["coverage_years"] == COVERAGE_YEARS
    withdrawn = _cell(NB01, phase='"final"', severe_depth="0.1", sensitivity_depth="0.3")
    assert _both(withdrawn, "01") == mapping


def test_n5_a_missing_ci_targets_is_refused_naming_it_by_both_readers():
    source = _cell(NB02, ci_targets=None)
    with pytest.raises(ValueError, match="ci_targets"):
        parameters_from_cell(source, "02", CONFIG)
    namespace = dict(PARAMETER_CONSTANTS)
    exec(source, namespace)  # noqa: S102
    with pytest.raises(ValueError, match="ci_targets"):
        parameters_from_namespace(namespace, "02", CONFIG)


def test_n6_a_literal_without_max_flow_is_refused_naming_it_though_all_exchange_statistics_remain():
    kept = tuple(tuple(item) for item in NOTEBOOK_01_STATISTICS if item != ("link", "max_flow"))
    assert all(item in kept for item in map(tuple, NOTEBOOK_01_ONLY_STATISTICS))
    source = _cell(NB01, network_statistics=repr(kept))
    with pytest.raises(ValueError, match="max_flow"):
        parameters_from_cell(source, "01", CONFIG)
    namespace = dict(PARAMETER_CONSTANTS)
    exec(source, namespace)  # noqa: S102
    with pytest.raises(ValueError, match="max_flow"):
        parameters_from_namespace(namespace, "01", CONFIG)
    extra = repr((*(tuple(item) for item in NOTEBOOK_01_STATISTICS), ("node", "depth_max")))
    assert parameters_from_cell(_cell(NB01, network_statistics=extra), "01", CONFIG)  # a fifteenth is not refused


# The tagged parameters cell of notebook 04 (T36, DR-59).
NB04 = {"named_events": '("E1", "E2", "E3", "E4", "E5", "E6")', "frame_step": "6"}


def test_every_emitted_product_kind_is_in_kinds_and_a_kind_outside_it_is_refused():
    emitted = {entry.kind for entry in _hazard_from(_both(_cell(NB01), "01"))}
    emitted |= {entry.kind for entry in _attribution_from(_both(_cell(NB02), "02"))}
    emitted |= {entry.kind for entry in _resolution_from(_both(_cell(NB03), "03"))}
    emitted |= {entry.kind for entry in timelapse_notebook_products(_both(_cell(NB04), "04"))}
    emitted |= {entry.kind for entry in attribution_timelapse_notebook_products({"named_events": tuple(ATTRIBUTION_EVENT_LABELS)})}
    emitted |= {entry.kind for entry in event_summary_notebook_products(("2x3", "3x2"), scatter=True)}
    emitted |= {entry.kind for entry in spatial_exposure_notebook_products(*_spatial_exposure_inputs())}
    assert emitted == KINDS
    with pytest.raises(ValueError, match="KINDS"):
        _Collector().add("no-such-kind", (PROJECT,))


# --- DR-45, table T42: the resolution notebook's products ------------------------------------------------

# The tagged parameters cell of notebook 03 (T36).
NB03 = {
    "members": '("full", "t0p05")',
    "reference_member": '"full"',
    "targets": "(1, 2, 5, 10)  # years",
    "ci_targets": "(1, 2)",
    "threshold": "0.01  # m",
    "threshold_values": "(0.01, 0.03, 0.1)",
    "network_statistics": "NOTEBOOK_01_STATISTICS",
    "memory_budget_bytes": "2147483648  # 2 GiB, a literal (T36)",
}
MEMBER_NAMES = ("full", "t0p05", "t0p1", "t0p2", "t0p5", "t1p0")


def _resolution_inputs(count, *, heads=()):
    """Manifests, readiness record and parameters of ``count`` members; ``heads`` are (member, family) passing R-c."""
    members = MEMBER_NAMES[:count]
    manifests = [{**_manifest((TIGHT,), exchange=True), "member": member} for member in members]
    rows = [
        {
            "member_id": member,
            "manifest_sha256": "0" * 64,
            "rows": {"R-c": {family: "pass" for family in (TIGHT, LOOSE) if (member, family) in heads}},
        }
        for member in members
    ]
    readiness = {"status": "full", "members": rows, "missing": []}
    return manifests, readiness, _both(_cell(NB03, members=repr(members)), "03")


def _t42(members, *, families=2, targets=4, ci_targets=2):
    """Table T42's formulas in M members (M - 1 pruned), F families, four targets and two CI targets."""
    pruned = members - 1
    return {
        "resolution-depth": targets,
        "resolution-difference-binned": targets,
        "resolution-difference-continuous": targets,
        "resolution-ci-width": ci_targets,
        "resolution-flooded-in-one-only": pruned * targets,
        "resolution-area-by-bin": 1,
        "resolution-cross-difference": targets,
        "resolution-cross-control": 1,
        "resolution-network-value": members * families * 8,
        "resolution-metric-value": members * families,
        "resolution-network-difference": pruned * families * 8,
        "resolution-rank": families * 8,
        "resolution-rank-disagreement": families * 8,
        "resolution-rank-summary": 1,
        "resolution-metric-difference": pruned * families,
        "resolution-metric-rank": families,
        "resolution-same-variable-difference": members * 8,
        "resolution-exchange-totals": 3,
        "resolution-provenance": 1,
    }


def _resolution_from(mapping, count=2, *, heads=()):
    manifests, readiness, _ = _resolution_inputs(count, heads=heads)
    return resolution_notebook_products(manifests, readiness, mapping)


@pytest.mark.parametrize("count", [2, 6])
def test_resolution_products_counts_match_t42_at_two_and_six_members(count):
    manifests, readiness, parameters = _resolution_inputs(count)
    entries = resolution_notebook_products(manifests, readiness, parameters)
    assert _kinds(entries) == _t42(count)
    assert len({entry.cell_id for entry in entries}) == len(entries)
    assert {entry.kind for entry in entries} <= KINDS
    # No entry carries a caption or a note; the CI widths stop at the 2-year target.
    assert not any(entry.note for entry in entries)
    assert {entry.key[-1] for entry in entries if entry.kind == "resolution-ci-width"} <= {1.0, 2.0}
    point_keys = {entry.key for entry in entries if entry.kind == "resolution-rank"}
    bar_keys = {entry.key for entry in entries if entry.kind == "resolution-rank-disagreement"}
    assert point_keys == bar_keys == {(family, tuple(item)) for family in (TIGHT, LOOSE) for item in Q1_STATISTICS}
    assert [entry.key for entry in entries if entry.kind == "resolution-rank-summary"] == [("full",)]


def test_resolution_rank_products_require_a_shared_statistic_and_pruned_member():
    manifests, readiness, parameters = _resolution_inputs(2)
    manifests[1]["network"]["groups"][f"/{LOOSE}/swmm_node"].remove("hours_flooded")
    entries = resolution_notebook_products(manifests, readiness, parameters)
    missing = (LOOSE, ("node", "hours_flooded"))
    present = (TIGHT, ("node", "hours_flooded"))
    for kind in ("resolution-rank", "resolution-rank-disagreement"):
        keys = {entry.key for entry in entries if entry.kind == kind}
        assert missing not in keys and present in keys
    assert any(entry.kind == "resolution-rank-summary" for entry in entries)

    manifests, readiness, parameters = _resolution_inputs(1)
    entries = resolution_notebook_products(manifests, readiness, parameters)
    assert not any(entry.kind.startswith("resolution-rank") for entry in entries)


def test_resolution_products_key_the_metric_chosen_per_member_and_per_pair():
    heads = {("full", TIGHT), ("full", LOOSE), ("t0p05", TIGHT)}
    entries = _resolution_from(_resolution_inputs(2)[2], heads=heads)
    keys = {kind: {entry.key for entry in entries if entry.kind == kind} for kind in KINDS}
    assert keys["resolution-metric-value"] == {
        ("full", TIGHT, "head difference"),
        ("full", LOOSE, "head difference"),
        ("t0p05", TIGHT, "head difference"),
        ("t0p05", LOOSE, "duration proxy"),
    }
    # Full has heads in both families, the pruned member in one: a head pair in tritonswmm, a proxy pair in swmm_only.
    assert keys["resolution-metric-difference"] == {
        ("t0p05", TIGHT, "head difference"),
        ("t0p05", LOOSE, "duration proxy"),
    }
    proxy_everywhere = _resolution_from(_resolution_inputs(2)[2])
    changed = {entry.cell_id for entry in proxy_everywhere} ^ {entry.cell_id for entry in entries}
    assert changed  # the metric is part of the cell id, so a different choice is a different required cell


def test_resolution_products_refuse_members_that_disagree_with_the_readiness_record():
    manifests, readiness, parameters = _resolution_inputs(3)
    with pytest.raises(ValueError, match="differ from those the readiness record names"):
        resolution_notebook_products(manifests, readiness, {**parameters, "members": MEMBER_NAMES[:2]})
    with pytest.raises(ValueError, match="manifests name members"):
        resolution_notebook_products(manifests[:2], readiness, parameters)
    with pytest.raises(ValueError, match="reference_member 'other'"):
        resolution_notebook_products(manifests, readiness, {**parameters, "reference_member": "other"})
    with pytest.raises(ValueError, match="ci_targets"):
        resolution_notebook_products(manifests, readiness, {**parameters, "ci_targets": (1, 3)})


def test_notebook_03_parameters_are_read_through_both_readers_and_its_statistics_are_checked():
    mapping = _both(_cell(NB03), "03")
    assert set(mapping) == {*NOTEBOOK_03_PARAMETERS, "coverage_years"}
    assert mapping["members"] == ("full", "t0p05")
    kept = tuple(tuple(item) for item in NOTEBOOK_01_STATISTICS if item != ("link", "max_flow"))
    with pytest.raises(ValueError, match="max_flow"):
        parameters_from_cell(_cell(NB03, network_statistics=repr(kept)), "03", CONFIG)
    with pytest.raises(ValueError, match="lack members"):
        parameters_from_cell(_cell(NB03, members=None), "03", CONFIG)


def test_c29_notebook_01_no_flooding_companions_and_five_loose_kinds():
    entries = _hazard_entries()
    flooding = {"hours_flooded", "tot_flooded_vol"}
    # No companion scatter or domain summary of node hours_flooded or tot_flooded_vol (DR-61); the other six remain.
    for kind in ("network-companion-scatter", "network-companion-summary"):
        keys = [entry.key for entry in entries if entry.kind == kind]
        assert len(keys) == 6
        assert not any(key[1][1] in flooding for key in keys)
        assert {key[1][1] for key in keys} == {item.variable for item in Q1_STATISTICS} - flooding
    # Their per-family magnitude maps and difference figures stay (DR-25).
    for kind in ("network-magnitude", "network-same-variable-difference"):
        held = {
            entry.key[-1][1] if entry.kind == "network-same-variable-difference" else entry.key[2][1]
            for entry in entries
            if entry.kind == kind
        }
        assert flooding <= held
    # Five loose-coupling kinds follow the exchange products (DR-58), one cell each, ids beginning "loose-".
    loose = [entry for entry in entries if entry.kind in LOOSE_KINDS]
    assert [entry.kind for entry in loose] == list(LOOSE_KINDS) and len(LOOSE_KINDS) == 5
    assert all(entry.cell_id.startswith("loose-") for entry in loose)
    last_exchange = max(i for i, entry in enumerate(entries) if entry.kind.startswith("exchange-"))
    assert entries.index(loose[0]) > last_exchange
    # The subsection needs the loosely coupled family: a manifest without triton_loose has none.
    manifest = _manifest((TIGHT, "triton_only"), exchange=True)
    bare = hazard_notebook_products(manifest, _hazard_parameters(), {"head_difference": "available"}, OUTLINE)
    assert not [entry for entry in bare if entry.kind in LOOSE_KINDS]


def test_c29_notebook_04_parameters_and_player_cells():
    mapping = _both(_cell(NB04), "04")
    assert set(mapping) == set(NOTEBOOK_04_PARAMETERS) == {"named_events", "frame_step"}  # no coverage_years
    entries = timelapse_notebook_products(mapping)
    assert [entry.key for entry in entries] == [(event,) for event in NAMED_EVENTS]
    assert {entry.kind for entry in entries} == {"timelapse-player"}
    assert len({entry.cell_id for entry in entries}) == 6
    with pytest.raises(ValueError, match="frame_step"):
        parameters_from_cell(_cell(NB04, frame_step=None), "04", CONFIG)


# The eight agreed layer denominators, independently of the implementation mapping.
LAYERS_06 = (
    "vgin_building_footprints",
    "vgin_parcels",
    "vgin_road_centerlines",
    "tiger_local_roads",
    "tiger_secondary_roads",
    "tiger_2020_blocks",
    "tiger_2020_block_groups",
    "tiger_2020_tracts",
)
NB06 = {
    "members": repr(MEMBER_NAMES),
    "reference_member": "'full'",
    "targets": "(1, 2, 5, 10)",
    "ci_targets": "(1, 2)",
    "depth_edges": "(0.01, 0.1, 0.3)",
    "distance_edges_m": "(10, 25, 50, 100)",
    "sensitivity_distance_edges_m": "(5, 15, 30, 60)",
    "material_m": "0.1",
    "thresholds": "(0.01, 0.03, 0.1, 0.3)",
    "cover_values": "(0.0, 0.5, 'centre')",
    "map_threshold": "0.01",
    "map_cover": "'f_min=0'",
    "seed": "42",
    "samples": "500",
    "ci_alpha": "0.1",
    "tile_cells": "1024",
    "memory_budget_bytes": "2147483648",
    "layer_ids": repr(LAYERS_06),
    "unit_assignment": "'split'",
}


def _spatial_exposure_inputs(count=6):
    manifests, readiness, _ = _resolution_inputs(count)
    readiness["cohort"] = list(MEMBER_NAMES[:count])
    exposure = {"layers": {layer: {} for layer in reversed(LAYERS_06)}}  # manifest JSON order is immaterial
    parameters = _both(_cell(NB06, members=repr(MEMBER_NAMES[:count])), "06")
    return manifests, readiness, exposure, parameters


def test_spatial_exposure_inventory_has_exact_cartesian_counts_and_ids():
    entries = spatial_exposure_notebook_products(*_spatial_exposure_inputs())
    assert _kinds(entries) == {
        "spatial-depth-class": 20,
        "spatial-distance-bands": 4,
        "spatial-class-confusion": 20,
        "spatial-stratum-statistics": 160,
        "spatial-stratum-table": 10,
        "exposure-layer-shares": 32,
        "exposure-layer-counts": 84,
        "exposure-cover-sensitivity": 192,
        "exposure-unit-map": 192,
        "exposure-event-frequency": 72,
        "exposure-layer-summary": 8,
        "exposure-unit-summary": 8,
        "exposure-event-totals": 8,
        "exposure-frequency-table": 8,
        "exposure-provenance": 1,
    }
    assert len({entry.cell_id for entry in entries}) == len(entries)
    assert not any(entry.note for entry in entries)
    assert [entry.key for entry in entries if entry.kind == "spatial-distance-bands"] == [
        ("base", "t0p05", "t0p1", "t0p2"),
        ("base", "t0p5", "t1p0"),
        ("sensitivity", "t0p05", "t0p1", "t0p2"),
        ("sensitivity", "t0p5", "t1p0"),
    ]
    assert {entry.cell_id for entry in entries} >= {
        "spatial-depth-class-18f360e5033e5659844e",
        "spatial-distance-bands-a156d8e567a8e2b909f2",
        "spatial-stratum-statistics-34ee6ff2d03e92dc9119",
        "exposure-unit-map-7371170f88e91c276c93",
        "exposure-event-frequency-4f4014a005fcce50b931",
        "exposure-provenance-29bba9735735475b4593",
    }
    keys = {entry.key for entry in entries if entry.kind == "exposure-layer-counts"}
    assert keys == {
        (layer, cover, target)
        for layer in LAYERS_06
        for cover in (("f_min=0", "f_min=0.5") if "road" in layer else ("f_min=0", "f_min=0.5", "centre"))
        for target in TARGETS
    }
    maps = {entry.key for entry in entries if entry.kind == "exposure-unit-map"}
    assert maps == {
        (layer, layer if layer.startswith("tiger_2020_") else "tiger_2020_blocks", member, 0.01, "f_min=0", target)
        for layer in LAYERS_06
        for member in MEMBER_NAMES
        for target in TARGETS
    }
    frequencies = {entry.key for entry in entries if entry.kind == "exposure-event-frequency"}
    assert frequencies == {
        (layer, quantity, threshold, "f_min=0")
        for layer in LAYERS_06
        for quantity in ("equivalent_count", "exposed_measure", "valid_measure")
        for threshold in ((0.01,) if quantity == "valid_measure" else (0.01, 0.03, 0.1, 0.3))
    }
    assert {entry.kind for entry in entries if entry.kind in SPATIAL_EXPOSURE_TABLE_KINDS} == {
        "spatial-stratum-table",
        "exposure-layer-summary",
        "exposure-unit-summary",
        "exposure-event-totals",
        "exposure-frequency-table",
        "exposure-provenance",
    }


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("members", ("full", "t0p05")),
        ("members", MEMBER_NAMES[::-1]),
        ("reference_member", "t1p0"),
        ("targets", (1, 2, 5)),
        ("ci_targets", (1, 2, 5)),
        ("layer_ids", LAYERS_06[:-1]),
        ("thresholds", (0.01, 0.1, 0.3)),
        ("cover_values", (0.0, 0.5)),
        ("map_cover", "centre"),
        ("depth_edges", (0.01, 0.3, 0.1)),
        ("distance_edges_m", (10, 25, 25, 100)),
        ("sensitivity_distance_edges_m", (10, 25, 50, 100)),
        ("samples", 100),
        ("tile_cells", 0),
        ("unit_assignment", "largest-overlap"),
    ],
)
def test_spatial_exposure_inventory_refuses_wrong_parameters(key, value):
    manifests, readiness, exposure, parameters = _spatial_exposure_inputs()
    with pytest.raises(ValueError, match=key):
        spatial_exposure_notebook_products(manifests, readiness, exposure, {**parameters, key: value})


def test_spatial_exposure_inventory_does_not_drop_missing_inputs():
    manifests, readiness, exposure, parameters = _spatial_exposure_inputs()
    with pytest.raises(ValueError, match="manifests must name exactly"):
        spatial_exposure_notebook_products(manifests[:-1], readiness, exposure, parameters)
    with pytest.raises(ValueError, match="full readiness"):
        spatial_exposure_notebook_products(manifests, {**readiness, "status": "interim"}, exposure, parameters)
    del exposure["layers"][LAYERS_06[-1]]
    with pytest.raises(ValueError, match="exposure manifest"):
        spatial_exposure_notebook_products(manifests, readiness, exposure, parameters)
    assert set(parameters) == {*NOTEBOOK_06_PARAMETERS, "coverage_years"}
