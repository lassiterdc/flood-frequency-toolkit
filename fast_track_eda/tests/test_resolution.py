"""Resolution members compared by event id and element id (DR-41 config, DR-42 comparisons)."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from fast_track_eda.bootstrap import VenueDecisionRequired
from fast_track_eda.bundle import DEPTH_FILE, EVENT_COLUMNS, EVENTS_FILE, MANIFEST_FILE
from fast_track_eda.config import EXPERIMENT_ROLES, ProjectConfig, analysis_role, load_config
from fast_track_eda.hazard import FamilyHazard, per_event_return_periods, select_xyear
from fast_track_eda.network import NetworkProject, NetworkResult, Statistic
from fast_track_eda.products import Q1_STATISTICS
from fast_track_eda.resolution import (
    COMPARED,
    HEAD,
    NO_VALID_CODE,
    PROXY,
    REMOVED_CODE,
    MetricValues,
    SideMetrics,
    compare_depth,
    compare_elements,
    compare_head_or_proxy,
    compare_metric,
    compare_network,
    rank_agreement,
)
from fast_track_eda.spatial_eda import rank_summary

from .conftest import CRS

RESOLUTION = "member_t0p1"  # a real member root names itself member_{id} (DR-52)
RESOLUTION_EXPERIMENT = "norfolk_observed_event_swmm_resolution_v0_3_0"  # the retired diagnostic name
FLOW = Statistic("link", "max_flow")
EXCHANGE = Statistic("node", "coupling_exchange_peak_to_surface")
TARGETS = (1.0, 2.0)


# --- DR-41: the member and variant_table fields -------------------------------------------------


def test_member_without_variant_table_refused(project_factory):
    path = project_factory(experiment=RESOLUTION, changes={"member": "t0p1"})
    with pytest.raises(ValueError, match="variant_table: required with member"):
        load_config(path)


def test_member_on_non_resolution_config_refused(project_factory):
    changes = {"member": "t0p1", "variant_table": "/campaign/variant_table.csv"}
    with pytest.raises(ValueError, match="member: refused unless expected_role is resolution"):
        load_config(project_factory(changes=changes))


def test_resolution_config_needs_its_member_and_reads_both_fields(project_factory):
    with pytest.raises(ValueError, match="member: required when expected_role is resolution"):
        load_config(project_factory(experiment=RESOLUTION))
    changes = {"member": "t0p1", "variant_table": "/campaign/variant_table.csv"}
    config = load_config(project_factory(experiment=RESOLUTION, changes=changes))
    assert (config.expected_role, config.member, config.variant_table) == (
        "resolution",
        "t0p1",
        Path("/campaign/variant_table.csv"),
    )
    with pytest.raises(ValueError, match="variant_table: expected an absolute path"):
        load_config(project_factory(experiment=RESOLUTION, changes={**changes, "variant_table": "variant_table.csv"}))
    with pytest.raises(ValueError, match="variant_table: required with member, and refused without it"):
        load_config(project_factory(changes={"variant_table": "/campaign/variant_table.csv"}))


# --- DR-42: network elements joined by id ---------------------------------------------------------


def _network(project, statistic, ids, values, *, coupling=None, targets=TARGETS, family="tritonswmm"):
    """The run_network result of one member: one frequency array and the element axis it is keyed on."""
    point = np.asarray(values, dtype=np.float32).reshape(len(targets), len(ids))
    empty = np.empty((len(targets), len(ids), 0), dtype=np.uint8)
    frequency = FamilyHazard(point, point, point, np.zeros(point.shape, dtype=np.int32), empty)
    result = NetworkResult(tuple(targets))
    result.projects[project] = NetworkProject(
        np.array(["e1"]), (2001,), (family,), xr.Dataset(), None if coupling is None else np.asarray(coupling)
    )
    result.frequency[project, family, statistic] = frequency
    result.element_ids[project, family, statistic.kind] = np.asarray(ids)
    return result


def test_removed_element_excluded_from_pruned_contrast():
    full = _network("full", FLOW, list("ABCDE"), [[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]])
    pruned = _network("pruned", FLOW, list("ACDE"), [[1.5, np.nan, 4.5, 6], [6.5, np.nan, 9.5, 11]])
    comparison = compare_network(
        full,
        pruned,
        reference_project="full",
        member_project="pruned",
        family="tritonswmm",
        statistic=FLOW,
    )
    assert comparison.element_ids.tolist() == list("ABCDE")
    # B is a pipe the pruned model does not have; C is in both but has no valid pruned value.
    assert comparison.status[0].tolist() == [COMPARED, REMOVED_CODE, NO_VALID_CODE, COMPARED, COMPARED]
    np.testing.assert_array_equal(comparison.difference[0], [0.5, np.nan, np.nan, 0.5, 1.0])
    np.testing.assert_array_equal(comparison.difference[1], [0.5, np.nan, np.nan, 0.5, 1.0])
    assert np.isnan(comparison.member_values[:, 1]).all()  # never padded with zero
    assert [point.shared for point in comparison.rank] == [3, 3]
    assert comparison.rank[0].rho == pytest.approx(1.0)


def test_rank_summary_covers_each_family_and_statistic_with_shared_counts_and_unavailable_reasons():
    comparisons = {}
    families = ("tritonswmm", "swmm_only")
    for family in families:
        for statistic in Q1_STATISTICS:
            full = _network("full", statistic, list("ABCDE"), [[1, 2, 3, 4, 5]] * 2, family=family)
            other = _network(
                "pruned", statistic, list("DACE"), [[1, 2, 4, np.nan], [1, 2, np.nan, np.nan]], family=family
            )
            comparisons["pruned", family, statistic] = compare_network(
                full, other, reference_project="full", member_project="pruned", family=family, statistic=statistic
            )
    table = rank_summary(comparisons)
    assert set(zip(table.family, table.statistic, table.member, table.target, strict=True)) == {
        (family, statistic.variable, "pruned", target)
        for family in families
        for statistic in Q1_STATISTICS
        for target in TARGETS
    }
    assert not table.duplicated(["family", "statistic", "member", "target"]).any()
    available = table[table.target == 1.0]
    # IDs A, C, D survive and have ranks (1, 2, 3) in full and (2, 3, 1) in pruned.
    np.testing.assert_allclose(available.rho, -0.5)
    assert available.shared.eq(3).all() and available.reason.isna().all()
    missing = table[table.target == 2.0]
    assert missing.rho.isna().all() and missing.shared.eq(2).all()
    assert missing.reason.str.contains("fewer than three shared elements").all()


def test_member_holding_an_element_the_reference_lacks_is_refused():
    full = _network("full", FLOW, ["A", "B"], [[1, 2], [3, 4]])
    other = _network("other", FLOW, ["A", "Z"], [[1, 2], [3, 4]])
    with pytest.raises(ValueError, match="element 'Z' is not an element of full"):
        compare_network(
            full, other, reference_project="full", member_project="other", family="tritonswmm", statistic=FLOW
        )


def test_pruned_tight_exchange_mask_used():
    ids = ["N1", "N2", "N3", "N4"]
    values = [[1, 2, 3, 4], [5, 6, 7, 8]]
    full = _network("full", EXCHANGE, ids, values, coupling=[1, 1, 1, 0])
    pruned = _network("pruned", EXCHANGE, ids, np.add(values, 1), coupling=[1, 0, 1, 1])
    comparison = compare_network(
        full,
        pruned,
        reference_project="full",
        member_project="pruned",
        family="tritonswmm",
        statistic=EXCHANGE,
    )
    # Only a node both members' own masks mark is compared: N2 is outside the pruned mask, N4 the full one.
    assert comparison.status[0].tolist() == [COMPARED, NO_VALID_CODE, COMPARED, NO_VALID_CODE]
    np.testing.assert_array_equal(comparison.difference[0], [1, np.nan, 1, np.nan])
    wrong = _network("pruned", EXCHANGE, ids, np.add(values, 1), coupling=[1, 1])
    with pytest.raises(ValueError, match="coupling mask must cover its 4 nodes"):
        compare_network(
            full, wrong, reference_project="full", member_project="pruned", family="tritonswmm", statistic=EXCHANGE
        )


def test_constant_vector_rank_unavailable():
    constant = rank_agreement(np.full(5, 2.0), np.arange(5.0))
    assert (constant.rho, constant.shared) == (None, 5)
    assert "constant" in constant.reason
    few = rank_agreement(np.array([1.0, 2.0]), np.array([2.0, 1.0]))
    assert (few.rho, few.shared) == (None, 2)
    assert "fewer than three" in few.reason
    assert rank_agreement(np.arange(5.0), np.arange(5.0)[::-1]).rho == pytest.approx(-1.0)
    comparison = compare_elements(
        list("ABCD"),
        [[1.0, 1.0, 1.0, 1.0]],
        list("ABCD"),
        [[1.0, 2.0, 3.0, 4.0]],
        reference="full",
        member="pruned",
        panels=(1.0,),
    )
    assert comparison.rank[0].rho is None


# --- DR-44: head or proxy, chosen per pair -------------------------------------------------------


def _metric(metric, unit, values, panels):
    return MetricValues(metric, unit, np.array(list("LMN")), np.asarray(values, dtype=float), panels)


def _side(head=None, *, proxy):
    proxy = _metric(PROXY, "years", [proxy], ("minimum exceedance return period",))
    return SideMetrics(proxy, None if head is None else _metric(HEAD, "m", head, (1.0, 2.0)))


def test_head_or_proxy_chooses_head_then_proxy():
    both = compare_head_or_proxy(
        _side([[1, 2, 3], [4, 5, 6]], proxy=[10, 20, 30]),
        _side([[2, 3, 4], [5, 6, 7]], proxy=[11, 22, 33]),
        reference_name="full",
        member_name="t0p1",
    )
    assert (both.metric, both.unit, both.panels) == (HEAD, "m", (1.0, 2.0))
    np.testing.assert_array_equal(both.difference, [[1, 1, 1], [1, 1, 1]])
    # One side lacks heads: the proxy on both sides, whatever heads the other side has.
    lacking = compare_head_or_proxy(
        _side([[1, 2, 3], [4, 5, 6]], proxy=[10, 20, 30]),
        _side(proxy=[11, 22, 33]),
        reference_name="full",
        member_name="t0p1",
    )
    assert (lacking.metric, lacking.unit) == (PROXY, "years")
    np.testing.assert_array_equal(lacking.difference, [[1, 2, 3]])
    assert [point.shared for point in lacking.rank] == [3]


def test_head_or_proxy_refuses_mixed_pair():
    head = _metric(HEAD, "m", [[1, 2, 3]], (1.0,))
    proxy = _metric(PROXY, "years", [[1, 2, 3]], (1.0,))
    with pytest.raises(ValueError, match="mixed head and proxy comparison refused"):
        compare_metric(head, proxy, reference_name="full", member_name="t0p1")
    with pytest.raises(ValueError, match="mixed head and proxy comparison refused"):
        compare_metric(proxy, head, reference_name="full", member_name="t0p1")


# --- DR-42: depth, paired and priced ---------------------------------------------------------------

YEARS = (2001, 2002, 2003)
# Three events, one in each coverage year, on a two-by-one grid; the member is shallower in the second cell.
FULL = np.array([[[0.10], [0.50]], [[0.30], [0.20]], [[0.20], [0.40]]], dtype=np.float32)
MEMBER = np.array([[[0.05], [0.30]], [[0.35], [0.25]], [[0.10], [0.10]]], dtype=np.float32)


def _depth_bundle(root, project, depth, *, order=(0, 1, 2), x=100.0):
    """A depth bundle for one family holding ``depth`` (event, y, x), its events stored in ``order``."""
    directory = root / project
    directory.mkdir(parents=True)
    ids = [f"year.{year - 2000}_event_type.pluvial_event_id.{year - 2000}" for year in YEARS]
    ids = [ids[position] for position in order]
    y, x = [207.0, 203.5], [x]
    stored = depth[list(order)]
    xr.Dataset(
        {"peak_depth": (("family", "event", "y", "x"), stored[None])},
        coords={"family": ["tritonswmm"], "event": np.arange(3), "y": y, "x": x},
        attrs={"crs": CRS},
    ).to_netcdf(directory / DEPTH_FILE)
    events = pd.DataFrame(
        {
            "event": np.arange(3),
            "event_id": ids,
            "year": [YEARS[position] for position in order],
            "event_type": "pluvial",
            "event_start": [f"2001-01-0{position + 1} 00:00:00" for position in order],
        }
    )
    assert tuple(events.columns) == EVENT_COLUMNS
    events.to_csv(directory / EVENTS_FILE, index=False)
    digests = {name: hashlib.sha256((directory / name).read_bytes()).hexdigest() for name in (DEPTH_FILE, EVENTS_FILE)}
    manifest = {
        "experiment": RESOLUTION,
        "driver_role": "resolution",
        "event_ids": ids,
        "grid": {"y": y, "x": x, "crs": CRS},
        "sha256": digests,
    }
    (directory / MANIFEST_FILE).write_text(json.dumps(manifest), encoding="utf-8")
    return ProjectConfig(
        project=project,
        datatree=Path("/unused"),
        event_index=Path("/unused"),
        expected_experiment=RESOLUTION,
        expected_role="resolution",
        expected_families=("tritonswmm",),
        coverage_years=YEARS,
        bundle_dir=directory,
        crs=CRS,
    )


def _compare(reference, member, **changes):
    options = {
        "targets": TARGETS,
        "ci_targets": TARGETS,
        "seed": 11,
        "n_samples": 60,
        "ci_alpha": 0.2,
        "tile_cells": 1,
        "memory_budget_bytes": 10**9,
    }
    return compare_depth(reference, member, **(options | changes))


def _hand_bootstrap(full, member, *, seed, n_samples, ci_alpha):
    """One cell's paired interval from the definition: draw years, sort each member's draw, take the target rank."""
    full, member = np.asarray(full, dtype=np.float32), np.asarray(member, dtype=np.float32)
    # Three events in three years rank at 4/3, 2 and 4 years, so the 1-year target takes the lowest value
    # and the 2-year target the middle one.
    ranks = {1.0: 0, 2.0: 1}
    samples = {target: [] for target in ranks}
    for sample in range(n_samples):
        drawn = np.random.default_rng([seed, sample]).choice(YEARS, size=3, replace=True)
        picks = [YEARS.index(year) for year in drawn]
        for target, rank in ranks.items():
            samples[target].append(np.sort(member[picks])[rank] - np.sort(full[picks])[rank])
    return {
        target: np.quantile(np.asarray(values, dtype=np.float32), (ci_alpha / 2, 1 - ci_alpha / 2))
        for target, values in samples.items()
    }


def test_paired_interval_equals_hand_bootstrap(tmp_path):
    reference = _depth_bundle(tmp_path, "full", FULL)
    member = _depth_bundle(tmp_path, "t0p1", MEMBER)
    result = _compare(reference, member)
    assert (result.reference, result.member, result.targets) == ("full", "t0p1", TARGETS)
    for cell in range(2):
        hand = _hand_bootstrap(FULL[:, cell, 0], MEMBER[:, cell, 0], seed=11, n_samples=60, ci_alpha=0.2)
        for index, target in enumerate(TARGETS):
            np.testing.assert_allclose([result.lower[index, cell, 0], result.upper[index, cell, 0]], hand[target])
    # The point difference is member minus reference of the X-year depths, and both are kept.
    for index, target in enumerate(TARGETS):
        cells = FULL[:, :, 0].T.copy()
        expected_full, _ = select_xyear(cells, per_event_return_periods(cells, 3), target)
        cells = MEMBER[:, :, 0].T.copy()
        expected_member, _ = select_xyear(cells, per_event_return_periods(cells, 3), target)
        np.testing.assert_allclose(result.reference_depth[index, :, 0], expected_full)
        np.testing.assert_allclose(result.member_depth[index, :, 0], expected_member)
        np.testing.assert_allclose(result.point[index, :, 0], expected_member - expected_full, atol=1e-6)


def test_empty_ci_targets_keep_the_point_estimates_and_return_no_intervals(tmp_path):
    reference = _depth_bundle(tmp_path, "full", FULL)
    member = _depth_bundle(tmp_path, "t0p1", MEMBER)
    with_ci = _compare(reference, member)
    without = _compare(reference, member, ci_targets=())
    assert without.ci_targets == ()
    assert without.lower.shape == without.upper.shape == (0, 2, 1)
    for name in ("point", "reference_depth", "member_depth"):
        np.testing.assert_array_equal(getattr(without, name), getattr(with_ci, name))
    # A subset of the targets keeps its own intervals, bit for bit, whichever targets are dropped.
    subset = _compare(reference, member, ci_targets=(2.0,))
    np.testing.assert_array_equal(subset.lower[0], with_ci.lower[1])
    np.testing.assert_array_equal(subset.upper[0], with_ci.upper[1])


def test_depth_pairing_follows_event_ids_not_stored_positions(tmp_path):
    reference = _depth_bundle(tmp_path, "full", FULL)
    in_order = _compare(reference, _depth_bundle(tmp_path, "same", MEMBER))
    reordered = _compare(reference, _depth_bundle(tmp_path, "reordered", MEMBER, order=(2, 0, 1)))
    for name in ("point", "lower", "upper"):
        np.testing.assert_array_equal(getattr(in_order, name), getattr(reordered, name))


def test_depth_comparison_is_priced_before_any_depth_is_read(tmp_path, monkeypatch):
    reference = _depth_bundle(tmp_path, "full", FULL)
    member = _depth_bundle(tmp_path, "t0p1", MEMBER)

    def unread(*_):
        raise AssertionError("a bundle was opened before the price was checked")

    monkeypatch.setattr("fast_track_eda.resolution.load_bundle", unread)
    with pytest.raises(VenueDecisionRequired, match="budget=7 bytes") as refusal:
        _compare(reference, member, memory_budget_bytes=7)
    assert refusal.value.envelope.total > 7


def test_depth_pairing_refuses_a_different_grid(tmp_path):
    reference = _depth_bundle(tmp_path, "full", FULL)
    member = _depth_bundle(tmp_path, "t0p1", MEMBER, x=101.0)
    with pytest.raises(ValueError, match="ordered x coordinates differ"):
        _compare(reference, member)


# --- C28 (DR-52, G48 Q2): the resolution role admits member_{id} by a rule --------------------------------


def _member_config(project_factory, experiment, member="t1p0", **changes):
    fields = {"member": member, "variant_table": "/campaign/variant_table.csv", "expected_role": "resolution"}
    return project_factory(project=f"norfolk_resolution_{member}", experiment=experiment, changes=fields | changes)


def test_c28_member_config_with_member_prefixed_experiment_loads(project_factory):
    config = load_config(_member_config(project_factory, "member_t1p0"))
    assert (config.expected_experiment, config.expected_role, config.member) == ("member_t1p0", "resolution", "t1p0")


def test_c28_member_config_with_other_member_experiment_refused(project_factory):
    with pytest.raises(ValueError, match="expected_experiment: must be member_\\{member\\}, here member_t1p0"):
        load_config(_member_config(project_factory, "member_t0p05"))
    # The old experiment name is no longer an analysis id, and a member form with another role is refused.
    with pytest.raises(ValueError, match="expected_experiment: unknown analysis_id"):
        load_config(_member_config(project_factory, RESOLUTION_EXPERIMENT))
    with pytest.raises(ValueError, match="expected_role: resolution exactly for a member_"):
        load_config(_member_config(project_factory, "member_t1p0", expected_role="combined"))


def test_c28_member_prefix_rule_admits_member_ids_and_old_entry_removed():
    assert RESOLUTION_EXPERIMENT not in EXPERIMENT_ROLES
    assert {analysis_role(f"member_{member}") for member in ("full", "t0p05", "t0p1", "t0p2", "t0p5", "t1p0")} == {
        "resolution"
    }
    assert analysis_role("norfolk_observed_event_v0_3_0") == "combined"
    for refused in (RESOLUTION_EXPERIMENT, "member_", "member_t 1", "Member_t1p0", "xmember_t1p0", ""):
        assert analysis_role(refused) is None
