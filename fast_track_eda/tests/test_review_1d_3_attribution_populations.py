"""Independent review of chunk 1d.3 (C29): event classes, multi-event populations, deeper-run counts and the T8 price.

Every expected value below comes from the design text (DR-54, DR-55, DR-57, table T8 and the class layout that
chunk 1b.3 draws) worked with plain numpy and Python on the raw depths; none is read back from the module under
review. The class layout is: pluvial 0, coastal 1, compound 2; each alone 3 in the four-class array and an exact tie
3 in the dominance array; a cell with no class takes the code just above the last class of its array.
"""

import json
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from fast_track_eda import attribution, notebook_check
from fast_track_eda.attribution import deeper_run_classes, event_classes
from fast_track_eda.bundle import EVENTS_FILE, MANIFEST_FILE, file_digest
from fast_track_eda.notebook_check import check_timelapse_notebook
from fast_track_eda.products import (
    POPULATIONS,
    SensitivitySet,
    population_arrays,
    variant_arrays,
)
from fast_track_eda.tests.test_attribution import X, Y, _hazard, _run, _three
from fast_track_eda.tests.test_notebook_check import _nb04_notebook, _save

FAMILY = "triton_only"
N_EVENTS = 7
TARGETS = (1.0, 2.0, 5.0)
IDS = tuple(f"E{number}" for number in range(N_EVENTS))
TYPES = ("a", "b", "a", "c", "b", "a", "c")
T21 = SensitivitySet.t21()
BASE_T = T21.flooding_threshold_m


# --- DR-54: event_classes against a scalar oracle on binary-exact depths ----------------------------------------


def _oracle_classes(c, p, k, t):
    """The three class codes of one cell by the design text; depths are multiples of 1/16, so fractions are exact."""
    if not (np.isfinite([c, p, k]).all() and c >= t):
        return 4, 3, 4
    pluvial_reaches, coastal_reaches = p >= t, k >= t
    if pluvial_reaches and coastal_reaches:
        four, three = 3, (1 if k > p else 0)
    elif pluvial_reaches:
        four = three = 0
    elif coastal_reaches:
        four = three = 1
    else:
        four = three = 2
    fractions = [p / c, k / c, (c - max(p, k)) / c]
    ranked = [fractions[0], fractions[1], -np.inf if fractions[2] < 0 else fractions[2]]
    leaders = [index for index, value in enumerate(ranked) if value == max(ranked)]
    return four, three, (3 if len(leaders) > 1 else leaders[0])


DEPTHS = (0.0, 0.0625, 0.125, 0.25, 0.5, 1.0, 2.0, np.nan)


def test_event_classes_equal_the_scalar_oracle_on_every_depth_triple():
    threshold = 0.125
    grid = np.array([(c, p, k) for c in DEPTHS for p in DEPTHS for k in DEPTHS], dtype=np.float32)
    got = event_classes(grid[:, 0], grid[:, 1], grid[:, 2], threshold)
    want = np.array([_oracle_classes(*map(float, row), threshold) for row in grid], dtype=np.uint8).T
    assert all(array.dtype == np.uint8 and array.shape == (len(grid),) for array in got)
    for name, array, expected in zip(("four", "three", "dominance"), got, want, strict=True):
        mismatch = np.flatnonzero(array != expected)
        assert not mismatch.size, (name, grid[mismatch[0]].tolist(), array[mismatch[0]], expected[mismatch[0]])


def test_event_classes_keep_the_shape_of_a_two_dimensional_event():
    c = np.array([[2.0, 0.0], [1.0, 0.5]], dtype=np.float32)
    four, three, dominance = event_classes(c, c * 0.5, c * 0.25, 0.25)
    assert four.shape == three.shape == dominance.shape == (2, 2)
    assert four.tolist() == [[3, 4], [3, 0]]


def test_the_three_class_array_never_holds_the_each_alone_or_tie_code_and_the_no_class_codes_are_above_each_array():
    grid = np.array([(c, p, k) for c in DEPTHS for p in DEPTHS for k in DEPTHS], dtype=np.float32)
    four, three, dominance = event_classes(grid[:, 0], grid[:, 1], grid[:, 2], 0.125)
    flooded = np.isfinite(grid).all(axis=1) & (grid[:, 0] >= 0.125)
    assert set(three[flooded].tolist()) <= {0, 1, 2} and set(three[~flooded].tolist()) == {3}
    assert set(four[flooded].tolist()) <= {0, 1, 2, 3} and set(four[~flooded].tolist()) == {4}
    assert set(dominance[flooded].tolist()) <= {0, 1, 2, 3} and set(dominance[~flooded].tolist()) == {4}


def test_deeper_run_classes_equal_the_scalar_oracle():
    threshold = 0.125
    grid = np.array([(c, p, k) for c in DEPTHS for p in DEPTHS for k in DEPTHS], dtype=np.float32)
    got = deeper_run_classes(grid[:, 0], grid[:, 1], grid[:, 2], threshold)
    for row, code in zip(grid, got, strict=True):
        c, p, k = map(float, row)
        if not (np.isfinite([c, p, k]).all() and c >= threshold) or max(p, k) <= c:
            expected = 3
        else:
            expected = 2 if p > c and k > c else (0 if p > c else 1)
        assert code == expected, (c, p, k)
    assert got.dtype == np.uint8


# --- DR-55 and DR-57 against a per-cell oracle -----------------------------------------------------------------


def _fixture(seed):
    rng = np.random.default_rng(seed)
    shape = (N_EVENTS, len(Y), len(X))
    pluvial = rng.uniform(0, 0.4, shape).astype(np.float32)
    coastal = rng.uniform(0, 0.4, shape).astype(np.float32)
    combined = (np.maximum(pluvial, coastal) + rng.uniform(-0.1, 0.2, shape)).clip(0, None).astype(np.float32)
    combined[:, 0, 0] = np.nan
    combined[:, 1, 2] = 0.005  # a cell that never reaches the 0.01 m threshold
    members = rng.random((len(TARGETS), len(Y), len(X), N_EVENTS)) < 0.7
    index = rng.integers(0, N_EVENTS, (len(TARGETS), len(Y), len(X)))
    return combined, coastal, pluvial, members, index


def _retype(configs, types):
    """Give the combined bundle the event types of ``types`` and re-seal its manifest digest."""
    bundle = configs[0].bundle_dir
    events = pd.read_csv(bundle / EVENTS_FILE)
    events["event_type"] = list(types)
    events.to_csv(bundle / EVENTS_FILE, index=False)
    record = json.loads((bundle / MANIFEST_FILE).read_text())
    record["sha256"][EVENTS_FILE] = file_digest(bundle / EVENTS_FILE)
    (bundle / MANIFEST_FILE).write_text(json.dumps(record))


def _run_fixture(tmp_path, seed, **options):
    combined, coastal, pluvial, members, index = _fixture(seed)
    configs = _three(tmp_path, {FAMILY: combined}, {FAMILY: coastal}, {FAMILY: pluvial}, event_ids=IDS)
    _retype(configs, TYPES)
    hazard = _hazard(FAMILY, index, members, targets=TARGETS, event_ids=IDS)
    result = _run(configs, hazard, sensitivity=T21, ci_targets=TARGETS, **options)
    return (combined, coastal, pluvial, members, index), result


def _population_oracle(c, p, k, member, reference, name, t, abs_band, rel_band):
    """(count, fractions, rule classes, dominance share) of one cell's population, with None where no event floods.

    A cell whose X-year depth ``reference`` is not at or above ``t`` (NaN included) has no population at all.
    """
    if not reference >= t:
        return 0, None, None, None
    if name == "ci":
        chosen = member.copy()
    elif name == "abs-band":
        chosen = np.abs(c - reference) <= abs_band
    else:
        chosen = np.abs(c - reference) <= rel_band * abs(reference)
    count = int(chosen.sum())
    flooded = [event for event in np.flatnonzero(chosen) if c[event] >= t]
    if not flooded:
        return count, None, None, None
    sums = [sum(array[event] for event in flooded) for array in (c, p, k)]
    compound = sum(c[event] - max(p[event], k[event]) for event in flooded)
    fractions = (sums[1] / sums[0], sums[2] / sums[0], compound / sums[0])
    per_event = [_oracle_classes(float(c[e]), float(p[e]), float(k[e]), t) for e in flooded]
    classes = []
    for rule in range(3):
        taken = {codes[rule] for codes in per_event}
        classes.append(0 if taken == {0} else 1 if taken == {1} else 2)
    tally = np.bincount([codes[2] for codes in per_event], minlength=4)
    leaders = np.flatnonzero(tally == tally.max())
    return count, fractions, classes, (3 if len(leaders) > 1 else int(leaders[0]))


@pytest.mark.parametrize("seed", [21, 22])
def test_every_population_product_equals_the_per_cell_oracle_at_every_ci_target(tmp_path, seed):
    (combined, coastal, pluvial, members, index), result = _run_fixture(tmp_path, seed)
    domain = result.domains[FAMILY]
    assert not domain[0, 0] and domain.sum() == domain.size - 1
    for position, target in enumerate(TARGETS):
        populations = result.families[FAMILY, target].populations
        assert tuple(populations) == POPULATIONS
        for name in POPULATIONS:
            product = populations[name]
            for y in range(len(Y)):
                for x in range(len(X)):
                    if not domain[y, x]:
                        assert product.count[y, x] == 0 and np.isnan(product.fractions[:, y, x]).all()
                        continue
                    c, p, k = (plane[:, y, x].astype(np.float64) for plane in (combined, pluvial, coastal))
                    reference = c[index[position, y, x]]
                    count, fractions, classes, share = _population_oracle(
                        c, p, k, members[position, y, x], reference, name, BASE_T, 0.05, 0.10
                    )
                    where = (name, target, y, x)
                    assert product.count[y, x] == count, where
                    if fractions is None:
                        assert np.isnan(product.fractions[:, y, x]).all(), where
                        continue
                    np.testing.assert_allclose(product.fractions[:, y, x], fractions, rtol=2e-6, atol=1e-7)
                    assert product.classes[:, y, x].tolist() == classes, where
                    assert product.dominance_share[y, x] == share, where


def test_the_population_count_is_the_unique_event_count_even_for_events_below_the_threshold(tmp_path):
    (combined, _, _, members, index), result = _run_fixture(tmp_path, 23)
    domain = result.domains[FAMILY]
    for position, target in enumerate(TARGETS):
        count = result.families[FAMILY, target].populations["ci"].count
        reference = np.take_along_axis(combined, index[position][None], axis=0)[0]
        shown = domain & (reference >= BASE_T)
        assert shown.any() and (~shown & domain).any()
        np.testing.assert_array_equal(count[shown], members[position].sum(axis=-1)[shown])
        assert (count[~shown] == 0).all()


def test_population_bands_given_to_the_run_change_the_selected_events(tmp_path):
    (combined, _, _, _, index), wide = _run_fixture(tmp_path / "wide", 24, population_abs_band_m=1.0)
    _, narrow = _run_fixture(tmp_path / "narrow", 24, population_abs_band_m=1e-4)
    domain = wide.domains[FAMILY]
    for target in TARGETS:
        everyone = wide.families[FAMILY, target].populations["abs-band"].count
        alone = narrow.families[FAMILY, target].populations["abs-band"].count
        reference = np.take_along_axis(combined, index[TARGETS.index(target)][None], axis=0)[0]
        shown = domain & (reference >= BASE_T)
        assert (everyone[shown] == N_EVENTS).all()  # a 1 m band holds every event of every depth below 0.6 m
        assert (alone[shown] >= 1).all() and (alone[shown] < N_EVENTS).any()  # at least the X-year event itself
        assert (everyone[~shown] == 0).all() and (alone[~shown] == 0).all()


def test_the_population_classification_no_flooded_event_code_is_the_one_above_the_last_class(tmp_path):
    # The population classes are pluvial 0, coastal 1, combined 2, so the cell with no flooded event takes 3; the
    # figure chunk 1b.3 draws them with that layout and refuses an in-domain code above it.
    _, result = _run_fixture(tmp_path, 25)
    domain = result.domains[FAMILY]
    dry = None
    for target in TARGETS:
        for name in POPULATIONS:
            product = result.families[FAMILY, target].populations[name]
            empty = domain & np.isnan(product.fractions[0])
            if empty.any():
                dry = True
                assert (product.classes[:, empty] == 3).all(), (name, target, product.classes[:, empty].tolist())
                assert (product.dominance_share[empty] == 4).all()
            assert product.classes[:, domain].max() <= 3
    assert dry, "the fixture must hold a population with no flooded event"


def test_a_cell_that_never_floods_has_the_no_flooded_event_code_in_every_population(tmp_path):
    ids = ("E0", "E1", "E2")
    dry = {FAMILY: np.full((3, 2, 3), 0.005, dtype=np.float32)}
    configs = _three(tmp_path, dry, dry, dry, event_ids=ids)
    index = np.zeros((1, 2, 3), dtype=np.int64)
    hazard = _hazard(FAMILY, index, np.ones((1, 2, 3, 3), dtype=bool), targets=(1.0,), event_ids=ids)
    result = _run(configs, hazard, sensitivity=T21, ci_targets=(1.0,))
    for name in POPULATIONS:
        product = result.families[FAMILY, 1.0].populations[name]
        assert (product.classes == 3).all() and (product.dominance_share == 4).all()
        # The X-year depth is below the threshold, so no event of any population is counted either.
        assert np.isnan(product.fractions).all() and (product.count == 0).all()


@pytest.mark.parametrize("seed", [31, 32])
def test_deeper_run_counts_and_event_type_counts_equal_the_oracle(tmp_path, seed):
    (combined, coastal, pluvial, _, _), result = _run_fixture(tmp_path, seed)
    negative = result.negative[FAMILY]
    domain = result.domains[FAMILY]
    assert negative.event_types == ("a", "b", "c")
    pluvial_counts = np.zeros(domain.shape, dtype=np.int64)
    coastal_counts = np.zeros(domain.shape, dtype=np.int64)
    by_type = np.zeros((3, 4), dtype=np.int64)
    for y, x in zip(*np.nonzero(domain), strict=True):
        for event in range(N_EVENTS):
            c, p, k = (float(plane[event, y, x]) for plane in (combined, pluvial, coastal))
            if c < BASE_T:
                continue
            row = "abc".index(TYPES[event])
            by_type[row, 3] += 1
            pluvial_counts[y, x] += p > c
            coastal_counts[y, x] += k > c
            by_type[row, 0] += p > c and not k > c
            by_type[row, 1] += k > c and not p > c
            by_type[row, 2] += p > c and k > c
    np.testing.assert_array_equal(negative.deeper_pluvial, pluvial_counts)
    np.testing.assert_array_equal(negative.deeper_coastal, coastal_counts)
    np.testing.assert_array_equal(negative.event_type_counts, by_type)
    assert negative.deeper_pluvial.dtype == np.min_scalar_type(N_EVENTS)
    # DR-57: the landed per-cutoff counts stay: strict deficits at the exact cutoff are the negative cell-events.
    negative_cell_events = int((by_type[:, :3]).sum())
    assert int(negative.counts[0].sum()) == negative_cell_events


def test_the_event_type_labels_follow_the_combined_bundles_events_csv_in_sorted_order(tmp_path):
    _, result = _run_fixture(tmp_path, 33)
    assert result.negative[FAMILY].event_types == tuple(sorted(set(TYPES)))


# --- Table T8 at the observed size, from the literal rows ---------------------------------------------------------


def _observed_layout(n_events):
    return SimpleNamespace(
        targets=(1.0, 2.0, 5.0, 10.0),
        ci_positions=(0, 1, 2),
        families=("tritonswmm", "triton_only"),
        ny=1,
        nx=295_887,
        n_events=n_events,
        sensitivity=T21,
        chunk=(256, 256),
        variants=variant_arrays(T21, n_events),
        population_arrays=population_arrays(n_events),
        event_types=("coastal", "compound", "pluvial"),
        resident_bytes=0,
        caches=(),
        largest_variable_bytes=0,
        largest_elements=0,
        network_elements={},
    )


def test_the_price_terms_equal_the_literal_rows_of_table_t8_at_n_71():
    terms = attribution._terms(_observed_layout(71))
    assert terms["retained reductions"] == 28_405_152 + 42_607_728
    assert terms["domain masks"] == 591_774
    assert terms["sensitivity CI maps"] == 60_360_948
    assert terms["point exceedance and dominance classes"] == 4_734_192
    assert terms["negative-compound count maps"] == 2_367_096
    assert terms["negative-compound deeper-run count maps"] == 1_183_548
    assert terms["negative-compound histograms"] == 643_200
    assert terms["event-type counts"] == 192
    assert terms["multi-event population products"] == 90_541_422
    assert terms["variant tile scratch"] == 13_369_344
    assert terms["multi-event tile scratch"] == 20_054_016 + 9_306_112 + 1_572_864
    assert terms["tile working set"] <= 153_550_848 + 1_278  # T8's bound; the price is the allocated nbytes


def test_the_price_terms_equal_the_literal_rows_of_table_t8_at_n_256():
    terms = attribution._terms(_observed_layout(256))
    assert terms["sensitivity CI maps"] == 86_990_778
    assert terms["negative-compound count maps"] == 4_734_192
    assert terms["negative-compound deeper-run count maps"] == 2_367_096
    assert terms["multi-event population products"] == 95_867_388
    assert terms["variant tile scratch"] == 19_267_584
    assert terms["multi-event tile scratch"] == 21_233_664 + 33_554_432 + 1_572_864
    assert terms["tile working set"] <= 553_648_128 + 4_608


# --- DR-59: the notebook 04 check, cases the coder's arms leave open -----------------------------------------------


def _bad_digest(cell_value):
    def change(notebook):
        provenance = next(cell for cell in notebook["cells"] if cell["id"] == "provenance")
        payload = provenance["outputs"][0]["data"]["application/json"]
        payload["array_digests"][next(iter(payload["array_digests"]))] = cell_value
        return notebook

    return change


@pytest.mark.parametrize("digest", ["abc123", "G" * 64, "", None, 7])
def test_a_series_digest_that_is_not_a_sha256_is_refused(tmp_path, digest):
    notebook = _bad_digest(digest)(_nb04_notebook(tmp_path))
    with pytest.raises(ValueError, match="no sha256 digest for the series"):
        check_timelapse_notebook(_save(tmp_path, "bad.ipynb", notebook), tmp_path)


def test_a_player_that_is_a_markdown_cell_is_refused_and_the_untouched_notebook_passes(tmp_path):
    notebook = _nb04_notebook(tmp_path)
    check_timelapse_notebook(_save(tmp_path, "good.ipynb", deepcopy(notebook)), tmp_path)
    player = next(cell for cell in notebook["cells"] if cell["id"].startswith(notebook_check.TIMELAPSE_KIND))
    player["cell_type"] = "markdown"
    with pytest.raises(ValueError):
        check_timelapse_notebook(_save(tmp_path, "markdown.ipynb", notebook), tmp_path)


# --- The real outputs of this chunk drawn by the landed 1b.3 figure functions (merge d19b1b87) ----------------------


def _landed_figures():
    """figures_attribution as the 1b.3 merge d19b1b87 holds it; the tree's own module once that merge has landed."""
    from fast_track_eda import figures_attribution

    if hasattr(figures_attribution, "multi_event_class_map"):
        return figures_attribution
    import subprocess
    import sys
    import types

    source = subprocess.run(
        ["git", "show", "d19b1b87:fast_track_eda/figures_attribution.py"],
        capture_output=True,
        text=True,
        check=True,
        cwd=attribution.__file__.rsplit("/fast_track_eda/", 1)[0],
    ).stdout
    module = types.ModuleType("fast_track_eda.figures_attribution_landed")
    module.__package__ = "fast_track_eda"
    sys.modules[module.__name__] = module
    exec(compile(source, "figures_attribution@d19b1b87", "exec"), module.__dict__)
    return module


def _drawing_context(tmp_path, seed):
    import shapely

    from fast_track_eda.hazard import ProjectGrid

    (combined, coastal, pluvial, members, index), result = _run_fixture(tmp_path, seed)
    grid = ProjectGrid(np.array(IDS), tuple(range(2001, 2019)), np.asarray(X), np.asarray(Y), "EPSG:26918", "d")
    keywords = {
        "outline": shapely.box(min(X) - 5, min(Y) - 5, max(X) + 5, max(Y) + 5),
        "study_area": np.ones((len(Y), len(X)), dtype=bool),
    }
    return (combined, coastal, pluvial), result, grid, keywords


@pytest.mark.parametrize("seed", [41, 42])
def test_every_array_the_chunk_hands_to_the_landed_figure_functions_is_drawn(tmp_path, seed):
    figures = _landed_figures()
    (combined, coastal, pluvial), result, grid, keywords = _drawing_context(tmp_path, seed)
    domain = result.domains[FAMILY]
    assert domain.any() and not domain.all()
    for target in TARGETS:
        populations = result.families[FAMILY, target].populations
        for name in POPULATIONS:
            product = populations[name]
            figures.multi_event_class_map(
                grid,
                list(product.classes),
                ["four", "three", "dominance"],
                domain,
                label=f"{name} {target:g}",
                threshold=BASE_T,
                **keywords,
            )
            figures.multi_event_share_class_map(
                grid, product.dominance_share, domain, label=f"{name} {target:g}", threshold=BASE_T, **keywords
            )
            figures.event_fraction_map(
                grid,
                list(product.fractions),
                domain,
                label=f"{name} {target:g}",
                threshold=BASE_T,
                rendering="binned",
                **keywords,
            )
        figures.unique_event_count_map(
            grid,
            [result.families[FAMILY, target].populations["ci"].count],
            (target,),
            domain,
            label="count",
            **keywords,
        )
    for event in range(N_EVENTS):
        c, p, k = (plane[event] for plane in (combined, pluvial, coastal))
        four, three, dominance = event_classes(c, p, k, BASE_T)
        figures.event_class_maps(grid, four, three, dominance, domain, label=IDS[event], threshold=BASE_T, **keywords)
        figures.negative_event_map(grid, deeper_run_classes(c, p, k, BASE_T), domain, label=IDS[event], **keywords)
    negative = result.negative[FAMILY]
    counts = negative.event_type_counts
    figures.negative_by_event_type_figure(negative.event_types, counts[:, 0], counts[:, 1], counts[:, 3], label=FAMILY)


def test_no_in_domain_code_exceeds_the_class_count_of_the_array_that_the_landed_figures_draw_it_with(tmp_path):
    (combined, coastal, pluvial), result, _, _ = _drawing_context(tmp_path, 43)
    domain = result.domains[FAMILY]
    for target in TARGETS:
        for product in result.families[FAMILY, target].populations.values():
            assert product.classes[:, domain].max() <= 3  # three classes, light grey 3
            assert product.dominance_share[domain].max() <= 4  # four classes, light grey 4
    for event in range(N_EVENTS):
        c, p, k = (plane[event] for plane in (combined, pluvial, coastal))
        four, three, dominance = event_classes(c, p, k, BASE_T)
        assert four.max() <= 4 and three.max() <= 3 and dominance.max() <= 4
        assert deeper_run_classes(c, p, k, BASE_T).max() <= 3


def test_the_landed_figure_refuses_an_in_domain_code_above_its_classes_so_the_check_above_is_binding(tmp_path):
    figures = _landed_figures()
    _, _, grid, keywords = _drawing_context(tmp_path, 44)
    domain = np.ones((len(Y), len(X)), dtype=bool)
    too_high = np.full((len(Y), len(X)), 4, dtype=np.uint8)
    with pytest.raises(ValueError, match="above the 3 classes"):
        figures.multi_event_class_map(
            grid, [too_high] * 3, ["a", "b", "c"], domain, label="x", threshold=BASE_T, **keywords
        )
