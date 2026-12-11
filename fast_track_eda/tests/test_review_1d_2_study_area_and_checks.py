"""Independent review of chunk 1d.2 (C25): the study area, the water-in totals and the notebook checks.

The study-area oracle recomputes the domain, the retained arrays, the negative-compound counts, both histograms
and the summary table of DR-49 for each cell from the raw depths with plain numpy; it reads no expected number
back from the module under review. The exchange and notebook-check tests extend the coder's T59 arms with the
cases those arms leave open: a differently ordered subcatchment group, a group or variable that is absent, an
all-false mask, a mask across tile edges, a figure whose caption rides in the image's own output, and a 10-year
section statement that states another record length.
"""

from contextlib import contextmanager
from dataclasses import replace

import numpy as np
import pytest

from fast_track_eda import exchange
from fast_track_eda.attribution import attribution_envelope, run_attribution
from fast_track_eda.config import load_config
from fast_track_eda.exchange import QUANTITIES, domain_exchange_totals
from fast_track_eda.notebook_check import check_resolution_notebook
from fast_track_eda.products import SensitivitySet, variant_arrays
from fast_track_eda.tests.test_attribution import X, Y, _hazard, _run, _three
from fast_track_eda.tests.test_exchange import EVENTS, LOOSE, TIGHT, _write_fixture
from fast_track_eda.tests.test_figures import _output
from fast_track_eda.tests.test_notebook_check import (
    YEARS,
    _attribution_notebook,
    _cell_of,
    _check_attribution,
    _headings,
    _resolution_notebook,
    _save,
)
from fast_track_eda.tests.test_review_1d_1_attribution_exchange_products import (
    CI_TARGETS,
    FAMILY,
    IDS,
    N_EVENTS,
    TARGETS,
    _fixture,
    _oracle_cell,
)

T = SensitivitySet.t21()
EXCEEDANCE = ("neither", "coastal_only", "pluvial_only", "both")
DEFICIT_BINS, JOINT_BINS = 200, 200


# --- DR-49: the study area against a brute-force oracle ------------------------------------------------------


def _mask(seed):
    """A random boolean study area of the 2 x 3 grid with at least one cell in and one out, besides the NaN cell."""
    rng = np.random.default_rng(100 + seed)
    while True:
        mask = rng.random((len(Y), len(X))) < 0.6
        if mask[1:].any() and not mask[1:].all():
            return mask


def _run_masked(tmp_path, seed, mask, chunks=(1, 1, 1, 2)):
    combined, coastal, pluvial, members, index = _fixture(seed)
    configs = _three(tmp_path, {FAMILY: combined}, {FAMILY: coastal}, {FAMILY: pluvial}, event_ids=IDS, chunks=chunks)
    hazard = _hazard(FAMILY, index, members, targets=TARGETS, event_ids=IDS)
    result = _run(configs, hazard, sensitivity=T, ci_targets=CI_TARGETS, study_area=mask)
    return (combined, coastal, pluvial, members, index), result


@pytest.mark.parametrize("seed", [11, 12])
def test_a_study_area_across_tile_edges_gives_the_oracle_in_every_array(tmp_path, seed):
    mask = _mask(seed)
    # Chunks of 1 x 2 cells cut the three columns into a full and a one-cell window: the mask must follow the window.
    (combined, coastal, pluvial, members, _), result = _run_masked(tmp_path, seed, mask)
    finite = np.isfinite(combined).all(axis=0)
    domain = result.domains[FAMILY]
    assert domain.tolist() == (mask & finite).tolist()
    for target in CI_TARGETS:
        entry = result.families[FAMILY, target]
        position = TARGETS.index(target)
        for array in variant_arrays(T, N_EVENTS):
            got = entry.variants[array.name]
            for y in range(len(Y)):
                for x in range(len(X)):
                    if not domain[y, x]:
                        # Outside the study area a map holds its outside code and a count map holds nothing.
                        outside = {"any_map": 3, "share_map": 3, "driver_map": 5}.get(array.kind, 0)
                        assert got[y, x] == outside, (array.name, y, x)
                        continue
                    c, p, k = (plane[:, y, x].astype(np.float64) for plane in (combined, pluvial, coastal))
                    count, any_code, share_code, driver_code, tally = _oracle_cell(
                        c, p, k, members[position, y, x], array.scenario
                    )
                    expected = {"any_map": any_code, "share_map": share_code, "driver_map": driver_code}.get(
                        array.kind, count
                    )
                    if array.kind == "exceedance":
                        expected = int(tally[EXCEEDANCE.index(array.exceedance_class)])
                    assert got[y, x] == expected, (array.name, target, y, x)
        for plane in (entry.median, entry.spread, entry.point):
            assert np.isnan(plane[:, ~domain]).all()
    for target in TARGETS:
        entry = result.families[FAMILY, target]
        assert (entry.exceedance[~domain] == 4).all() and (entry.dominance[~domain] == 4).all()


@pytest.mark.parametrize("seed", [11, 12])
def test_the_study_area_restricts_the_counts_histograms_and_table_to_the_oracle(tmp_path, seed):
    mask = _mask(seed)
    (combined, coastal, pluvial, _, _), result = _run_masked(tmp_path, seed, mask)
    inside = mask & np.isfinite(combined).all(axis=0)
    t = T.flooding_threshold_m
    deficit = np.zeros(DEFICIT_BINS, dtype=np.int64)
    joint = np.zeros((JOINT_BINS, JOINT_BINS), dtype=np.int64)
    counts = np.zeros((len(T.cutoffs), len(Y), len(X)), dtype=np.int64)
    events_at = [set() for _ in T.cutoffs]
    for y, x in zip(*np.nonzero(inside), strict=True):
        c, p, k = combined[:, y, x], pluvial[:, y, x], coastal[:, y, x]
        peak = np.maximum(p, k)
        for event in np.nonzero(c >= t)[0]:
            gap = float(peak[event] - c[event])
            for slot, cutoff in enumerate(T.cutoffs):
                if gap > cutoff:
                    counts[slot, y, x] += 1
                    events_at[slot].add(event)
            if gap > 0:
                deficit[min(max(int(np.floor((-gap + 1.0) * DEFICIT_BINS)), 0), DEFICIT_BINS - 1)] += 1
            row = min(max(int(np.floor(float(c[event]) / 5.0 * JOINT_BINS)), 0), JOINT_BINS - 1)
            column = min(max(int(np.floor(float(peak[event]) / 5.0 * JOINT_BINS)), 0), JOINT_BINS - 1)
            joint[row, column] += 1
    negative = result.negative[FAMILY]
    np.testing.assert_array_equal(negative.counts, counts)
    np.testing.assert_array_equal(negative.deficit_histogram, deficit)
    np.testing.assert_array_equal(negative.joint_histogram, joint)
    row = result.negative_compound.iloc[0]
    base = T.cutoffs.index(T.negative_compound_cutoff_m)
    assert (row["cells"], row["cell_events"], row["distinct_events"]) == (
        np.count_nonzero(counts[0]),
        counts[0].sum(),
        len(events_at[0]),
    )
    assert (row["cells_cutoff"], row["cell_events_cutoff"], row["distinct_events_cutoff"]) == (
        np.count_nonzero(counts[base]),
        counts[base].sum(),
        len(events_at[base]),
    )


def test_a_study_area_leaves_the_cells_inside_as_the_whole_grid_has_them(tmp_path):
    seed = 13
    mask = _mask(seed)
    _, masked = _run_masked(tmp_path / "masked", seed, mask)
    _, whole = _run_masked(tmp_path / "whole", seed, np.ones((len(Y), len(X)), dtype=bool))
    inside = masked.domains[FAMILY]
    for target in TARGETS:
        before, after = whole.families[FAMILY, target], masked.families[FAMILY, target]
        np.testing.assert_array_equal(after.point[:, inside], before.point[:, inside])
        np.testing.assert_array_equal(after.exceedance[inside], before.exceedance[inside])
        np.testing.assert_array_equal(after.dominance[inside], before.dominance[inside])
        if target in CI_TARGETS:
            for name, plane in after.variants.items():
                np.testing.assert_array_equal(plane[inside], before.variants[name][inside])


def test_an_all_false_study_area_gives_an_empty_domain_and_empty_accumulators(tmp_path):
    _, result = _run_masked(tmp_path, 14, np.zeros((len(Y), len(X)), dtype=bool))
    assert not result.domains[FAMILY].any()
    negative = result.negative[FAMILY]
    assert not negative.counts.any() and not negative.deficit_histogram.any() and not negative.joint_histogram.any()
    row = result.negative_compound.iloc[0]
    assert (row["cells"], row["cell_events"], row["distinct_events"], row["cell_events_cutoff"]) == (0, 0, 0, 0)
    for target in CI_TARGETS:
        assert np.isnan(result.families[FAMILY, target].median).all()


def test_the_study_area_is_neither_changed_nor_retained_by_the_run(tmp_path):
    mask = _mask(15)
    before = mask.copy()
    _, result = _run_masked(tmp_path, 15, mask)
    np.testing.assert_array_equal(mask, before)
    assert not np.shares_memory(result.domains[FAMILY], mask)


def test_a_study_area_of_the_wrong_kind_is_refused_before_any_payload_is_read(tmp_path, monkeypatch):
    combined, coastal, pluvial, members, index = _fixture(16)
    configs = _three(tmp_path, {FAMILY: combined}, {FAMILY: coastal}, {FAMILY: pluvial}, event_ids=IDS)
    hazard = _hazard(FAMILY, index, members, targets=TARGETS, event_ids=IDS)
    from fast_track_eda import attribution

    def forbidden(*arguments, **keywords):
        raise AssertionError("a payload read happened before the study area was checked")

    monkeypatch.setattr(attribution, "_attribute", forbidden)
    shape = (len(Y), len(X))
    wrong = (
        None,
        np.ones(shape, dtype=np.uint8),
        np.ones(shape, dtype=float),
        np.ones((shape[0] + 1, shape[1]), dtype=bool),
        np.ones(shape[0] * shape[1], dtype=bool),
        [[True] * shape[1]] * shape[0] + [[True] * shape[1]],
    )
    for study_area in wrong:
        for function in (attribution_envelope, run_attribution):
            extra = {"spread_statistic": "iqr", "memory_budget_bytes": 10**12} if function is run_attribution else {}
            with pytest.raises(ValueError, match="study_area"):
                function(
                    *configs,
                    hazard,
                    None,
                    sensitivity=T,
                    ci_targets=CI_TARGETS,
                    study_area=study_area,
                    network_statistics=(),
                    **extra,
                )


def test_the_price_does_not_depend_on_the_study_area(tmp_path):
    combined, coastal, pluvial, members, index = _fixture(17)
    configs = _three(tmp_path, {FAMILY: combined}, {FAMILY: coastal}, {FAMILY: pluvial}, event_ids=IDS)
    hazard = _hazard(FAMILY, index, members, targets=TARGETS, event_ids=IDS)
    whole = np.ones((len(Y), len(X)), dtype=bool)
    kwargs = dict(sensitivity=T, ci_targets=CI_TARGETS, network_statistics=())
    first = attribution_envelope(*configs, hazard, None, study_area=whole, **kwargs)
    second = attribution_envelope(*configs, hazard, None, study_area=_mask(17), **kwargs)
    assert first == second  # the arrays are allocated for the whole grid, so the refusal bound stays the same


# --- DR-27, choice 42 A: the two water-in totals -------------------------------------------------------------


@pytest.fixture
def exchange_config(project_factory):
    def make(**options):
        config = replace(
            load_config(project_factory(network=True)),
            network_families=(TIGHT, LOOSE),
            coverage_years=(2001, 2003),
        )
        return _write_fixture(config, **options)

    return make


def _reordered(monkeypatch, group):
    """Store one group of the network bundle in the event order (E1, E0)."""
    real = exchange.load_network

    @contextmanager
    def patched(config):
        with real(config) as bundle:
            groups = dict(bundle.groups)
            groups[group] = groups[group].isel(event=[1, 0])
            yield replace(bundle, groups=groups)

    monkeypatch.setattr(exchange, "load_network", patched)


def test_the_coupled_water_in_joins_by_event_id_when_its_subcatchment_group_is_stored_in_another_order(
    exchange_config, monkeypatch
):
    # Joined by position the totals would read [60, 100].
    _reordered(monkeypatch, f"/{TIGHT}/swmm_subcatchment_hydro")
    totals = domain_exchange_totals(exchange_config())
    np.testing.assert_allclose(totals.water_in_tight, [100, 60])
    assert totals.event_ids.tolist() == list(EVENTS)


def test_a_subcatchment_group_missing_an_event_of_the_bundle_is_refused(exchange_config, monkeypatch):
    real = exchange.load_network

    @contextmanager
    def short(config):
        with real(config) as bundle:
            groups = dict(bundle.groups)
            groups[f"/{TIGHT}/swmm_subcatchment_hydro"] = groups[f"/{TIGHT}/swmm_subcatchment_hydro"].isel(event=[0])
            yield replace(bundle, groups=groups)

    monkeypatch.setattr(exchange, "load_network", short)
    with pytest.raises(ValueError, match="E1"):
        domain_exchange_totals(exchange_config())


@pytest.mark.parametrize(
    ("group", "variable"),
    [
        ("/tritonswmm/swmm_subcatchment_hydro", "total_runoff_volume"),
        ("/swmm_only/swmm_node", "lateral_inflow_vol"),
    ],
)
def test_a_bundle_without_the_water_in_variable_is_refused_naming_it(exchange_config, monkeypatch, group, variable):
    real = exchange.load_network

    @contextmanager
    def stripped(config):
        with real(config) as bundle:
            groups = dict(bundle.groups)
            groups[group] = groups[group].drop_vars(variable)
            yield replace(bundle, groups=groups)

    monkeypatch.setattr(exchange, "load_network", stripped)
    with pytest.raises(ValueError, match=variable):
        domain_exchange_totals(exchange_config())


def test_the_water_in_totals_are_not_restricted_to_the_coupling_cohort(exchange_config):
    # Node C is outside the cohort and carries 0.03 and 0.09 million litres of lateral inflow: they are in the total.
    totals = domain_exchange_totals(exchange_config())
    np.testing.assert_allclose(totals.water_in_loose - totals.swmm_overflow, [0, 100])
    assert totals.cohort == ("A", "B")


def test_the_two_water_in_quantities_are_labelled_as_the_water_entering_the_pipes():
    assert {"water_in_tight", "water_in_loose"} <= set(QUANTITIES)
    assert QUANTITIES["water_in_tight"] == (
        "TRITON-SWMM: producer-defined hydrology total (runoff from all subcatchments; proxy)"
    )
    assert QUANTITIES["water_in_loose"] == "SWMM: lateral inflow at all nodes"
    assert "lateral inflow" in QUANTITIES["water_in_loose"].lower()


# --- DR-36, DR-48: the notebook checks ------------------------------------------------------------------------


def test_a_caption_riding_in_the_images_own_output_is_refused(tmp_path):
    notebook = _attribution_notebook(tmp_path)
    figure = _cell_of(notebook, "attribution-point")
    figure["outputs"] = [_output(**{"image/png": "cG5n", "text/markdown": "tritonswmm - point attribution"})]
    with pytest.raises(ValueError, match="carries a text output"):
        _check_attribution(tmp_path, notebook)


def test_a_section_statement_naming_another_record_length_is_refused(tmp_path):
    notebook = _attribution_notebook(tmp_path)
    wrong = _headings("02", years=len(YEARS) + 7)[0]
    notebook["cells"] = [wrong if cell["id"] == "q3" else cell for cell in notebook["cells"]]
    with pytest.raises(ValueError, match="Section heading cell q3 lacks the record statement"):
        _check_attribution(tmp_path, notebook)


def test_the_statement_in_a_code_cell_of_the_same_id_is_not_a_section_heading(tmp_path):
    notebook = _attribution_notebook(tmp_path)
    heading = next(cell for cell in notebook["cells"] if cell["id"] == "q3")
    heading["cell_type"] = "code"
    heading["outputs"] = []
    heading["execution_count"] = 1
    with pytest.raises(ValueError, match="Missing section heading cell q3"):
        _check_attribution(tmp_path, notebook)


def test_a_resolution_notebook_without_the_exchange_heading_is_refused_by_name(tmp_path):
    notebook, readiness, _ = _resolution_notebook(tmp_path / "resolution")
    notebook["cells"] = [cell for cell in notebook["cells"] if cell["id"] != "exchange"]
    with pytest.raises(ValueError, match="Missing section heading cell exchange"):
        check_resolution_notebook(_save(tmp_path, "nb03.ipynb", notebook), readiness, tmp_path / "resolution")
