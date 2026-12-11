"""Independent review of chunk 1d.1: a brute-force per-cell oracle for the one-pass sensitivity evaluation.

The oracle below recomputes every product of DR-11, DR-28, DR-29 and DR-30 for each cell from the raw
depths with plain numpy, then compares it with run_attribution's retained arrays. It reads no expected
number back from the module under review.
"""

import numpy as np
import pytest

from fast_track_eda.products import SensitivitySet, variant_arrays
from fast_track_eda.tests.test_attribution import X, Y, _hazard, _run, _three

FAMILY = "triton_only"
N_EVENTS = 7
TARGETS = (1.0, 2.0, 10.0)
CI_TARGETS = (2.0, 10.0)
IDS = tuple(f"E{number}" for number in range(N_EVENTS))
T = SensitivitySet.t21()
EXCEEDANCE = ("neither", "coastal_only", "pluvial_only", "both")


def _fixture(seed):
    rng = np.random.default_rng(seed)
    shape = (N_EVENTS, len(Y), len(X))
    pluvial = rng.uniform(0, 0.12, shape).astype(np.float32)
    coastal = rng.uniform(0, 0.12, shape).astype(np.float32)
    # Combined depth is max(P, K) plus a signed excess, so negative compound flooding occurs.
    combined = (np.maximum(pluvial, coastal) + rng.uniform(-0.04, 0.06, shape)).clip(0, None).astype(np.float32)
    combined[:, 0, 0] = np.nan
    members = rng.random((len(TARGETS), len(Y), len(X), N_EVENTS)) < 0.7
    index = rng.integers(0, N_EVENTS, (len(TARGETS), len(Y), len(X)))
    return combined, coastal, pluvial, members, index


def _run_fixture(tmp_path, seed):
    combined, coastal, pluvial, members, index = _fixture(seed)
    configs = _three(tmp_path, {FAMILY: combined}, {FAMILY: coastal}, {FAMILY: pluvial}, event_ids=IDS)
    hazard = _hazard(FAMILY, index, members, targets=TARGETS, event_ids=IDS)
    return (combined, coastal, pluvial, members, index), _run(configs, hazard, sensitivity=T, ci_targets=CI_TARGETS)


def _oracle_cell(c, p, k, member, scenario):
    """(count, any, share, driver, exceedance tally) of one cell at one scenario."""
    t = scenario.flooding_threshold_m
    chosen = member & (c >= t)
    count = int(chosen.sum())
    classes = (k[chosen] < t).astype(int) + 2 * (p[chosen] < t).astype(int)
    tally = np.bincount(classes, minlength=4)
    if not count:
        return count, 2, 2, 4, tally
    compound = (c[chosen] - np.maximum(p[chosen], k[chosen])) / c[chosen]
    marked = int((compound >= scenario.compound_threshold).sum())
    pluvial = int((p[chosen] / c[chosen] >= scenario.driver_threshold).sum())
    coastal = int((k[chosen] / c[chosen] >= scenario.driver_threshold).sum())
    driver = int(pluvial / count >= scenario.driver_share) + 2 * int(coastal / count >= scenario.driver_share)
    return count, int(marked > 0), int(marked / count >= scenario.compound_share), driver, tally


@pytest.mark.parametrize("seed", [1, 2])
def test_every_variant_array_equals_a_brute_force_cell_oracle(tmp_path, seed):
    (combined, coastal, pluvial, members, _), result = _run_fixture(tmp_path, seed)
    domain = result.domains[FAMILY]
    assert not domain[0, 0] and domain.sum() == domain.size - 1
    for target in TARGETS:
        entry = result.families[FAMILY, target]
        if target not in CI_TARGETS:
            assert entry.median is None and entry.eligible is None and not entry.variants
            continue
        position = TARGETS.index(target)
        for array in variant_arrays(T, N_EVENTS):
            got = entry.variants[array.name]
            for y in range(len(Y)):
                for x in range(len(X)):
                    if not domain[y, x]:
                        if array.kind in ("any_map", "share_map", "driver_map"):
                            assert got[y, x] == (5 if array.kind == "driver_map" else 3)
                        continue
                    c, p, k = (plane[:, y, x].astype(np.float64) for plane in (combined, pluvial, coastal))
                    count, any_code, share_code, driver_code, tally = _oracle_cell(
                        c, p, k, members[position, y, x], array.scenario
                    )
                    want = {"any_map": any_code, "share_map": share_code, "driver_map": driver_code, "eligible": count}
                    if array.kind == "exceedance":
                        expected = int(tally[EXCEEDANCE.index(array.exceedance_class)])
                    else:
                        expected = want[array.kind]
                    assert got[y, x] == expected, (array.name, target, y, x)


@pytest.mark.parametrize("seed", [3, 4])
def test_median_spread_point_classes_and_negative_counts_equal_the_oracle(tmp_path, seed):
    (combined, coastal, pluvial, members, index), result = _run_fixture(tmp_path, seed)
    t = T.flooding_threshold_m
    domain = result.domains[FAMILY]
    for y in range(len(Y)):
        for x in range(len(X)):
            if not domain[y, x]:
                continue
            c, p, k = (plane[:, y, x].astype(np.float64) for plane in (combined, pluvial, coastal))
            peak = np.maximum(p, k)
            for position, target in enumerate(TARGETS):
                entry = result.families[FAMILY, target]
                event = index[position, y, x]
                if c[event] >= t:
                    want = (p[event] / c[event], k[event] / c[event], (c[event] - peak[event]) / c[event])
                    np.testing.assert_allclose(entry.point[:, y, x], want, atol=2e-6)
                    assert entry.exceedance[y, x] == int(k[event] < t) + 2 * int(p[event] < t)
                    ranked = [want[0], want[1], -np.inf if want[2] < 0 else want[2]]
                    winners = [i for i, value in enumerate(ranked) if value == max(ranked)]
                    assert entry.dominance[y, x] == (3 if len(winners) > 1 else winners[0])
                else:
                    assert np.isnan(entry.point[:, y, x]).all()
                    assert entry.exceedance[y, x] == 4 and entry.dominance[y, x] == 4
                if target not in CI_TARGETS:
                    continue
                chosen = members[position, y, x] & (c >= t)
                if not chosen.any():
                    assert np.isnan(entry.median[:, y, x]).all()
                    continue
                fractions = (p[chosen] / c[chosen], k[chosen] / c[chosen], (c[chosen] - peak[chosen]) / c[chosen])
                np.testing.assert_allclose(entry.median[:, y, x], [np.median(f) for f in fractions], atol=2e-6)
                spread = [np.percentile(f, 75) - np.percentile(f, 25) for f in fractions]
                np.testing.assert_allclose(entry.spread[:, y, x], spread, atol=2e-6)
            for cutoff_index, cutoff in enumerate(T.cutoffs):
                want_count = int(((peak - c > cutoff) & (c >= t)).sum())
                assert result.negative[FAMILY].counts[cutoff_index, y, x] == want_count
