"""Cell-based conditional EDA of a pruned member against the full member (G96 Q3, G97 Q1)."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from fast_track_eda.bootstrap import VenueDecisionRequired
from fast_track_eda.bundle import DEPTH_FILE, EVENT_COLUMNS, EVENTS_FILE, MANIFEST_FILE
from fast_track_eda.config import ProjectConfig
from fast_track_eda.network import Statistic
from fast_track_eda.resolution import NetworkComparison, compare_depth, rank_agreement
from fast_track_eda.spatial_eda import (
    DEPTH_EDGES,
    DISTANCE_EDGES_M,
    MIN_STRATUM_CELLS,
    binned_difference,
    check_geometry_extent,
    class_confusion,
    depth_class,
    distance_band,
    link_lines,
    rank_summary,
    removed_link_distance,
    removed_links,
)

from .conftest import CRS

YEARS = (2001, 2002, 2003)
TARGETS = (1.0, 2.0, 5.0)
CI_TARGETS = (1.0, 2.0)
STEP = 3.5
EXPERIMENT = "member_t0p1"
# Three events in three coverage years rank at 4/3, 2 and 4 years: the 1-year target takes the lowest value of
# a draw and the 2-year target the middle one.
RANK = {1.0: 0, 2.0: 1}


def _bundle(root: Path, project: str, depth: np.ndarray) -> ProjectConfig:
    """A one-family depth bundle holding ``depth`` (event, y, x), three events in three coverage years."""
    directory = root / project
    directory.mkdir(parents=True)
    _, ny, nx = depth.shape
    y = [1000.0 - STEP * row for row in range(ny)]  # descending, as the real bundles are
    x = [200.0 + STEP * column for column in range(nx)]
    xr.Dataset(
        {"peak_depth": (("family", "event", "y", "x"), depth[None].astype(np.float32))},
        coords={"family": ["tritonswmm"], "event": np.arange(3), "y": y, "x": x},
        attrs={"crs": CRS},
    ).to_netcdf(directory / DEPTH_FILE)
    ids = [f"year.{year - 2000}_event_type.pluvial_event_id.{year - 2000}" for year in YEARS]
    events = pd.DataFrame(
        {
            "event": np.arange(3),
            "event_id": ids,
            "year": list(YEARS),
            "event_type": "pluvial",
            "event_start": [f"2001-01-0{position + 1} 00:00:00" for position in range(3)],
        }
    )
    assert tuple(events.columns) == EVENT_COLUMNS
    events.to_csv(directory / EVENTS_FILE, index=False)
    digests = {name: hashlib.sha256((directory / name).read_bytes()).hexdigest() for name in (DEPTH_FILE, EVENTS_FILE)}
    manifest = {
        "experiment": EXPERIMENT,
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
        expected_experiment=EXPERIMENT,
        expected_role="resolution",
        expected_families=("tritonswmm",),
        coverage_years=YEARS,
        bundle_dir=directory,
        crs=CRS,
    )


def _depths(ny=6, nx=7, seed=3):
    """A full and a member depth array (event, y, x): the member differs from full by up to 0.25 m per cell."""
    rng = np.random.default_rng(seed)
    full = rng.uniform(0, 0.5, size=(3, ny, nx)).astype(np.float32)
    member = np.clip(full + rng.uniform(-0.25, 0.25, size=full.shape), 0, None).astype(np.float32)
    return full, member


def _options(**changes):
    options = {
        "targets": TARGETS,
        "ci_targets": CI_TARGETS,
        "seed": 11,
        "n_samples": 40,
        "ci_alpha": 0.2,
        "tile_cells": 14,
        "memory_budget_bytes": 10**9,
    }
    return options | changes


def _strata(ny=6, nx=7, *, drop=((0, 0),)):
    """Three bands by column and a study area that leaves out the cells in ``drop``."""
    band = np.tile(np.arange(nx) % 3, (ny, 1)).astype(np.int8)
    study = np.ones((ny, nx), dtype=bool)
    for row, column in drop:
        study[row, column] = False
    return band, study


def _run(tmp_path, full=None, member=None, *, drop=((0, 0),), **changes):
    if full is None:
        full, member = _depths()
    reference, other = _bundle(tmp_path, "full", full), _bundle(tmp_path, "t0p1", member)
    band, study = _strata(*full.shape[1:], drop=drop)
    result = binned_difference(reference, other, band=band, study_area=study, **_options(**changes))
    return result, reference, other, study


# --- classes and bands ------------------------------------------------------------------------------


def test_depth_class_edges_go_to_the_higher_class_in_both_precisions():
    values = [0.0, 0.0099, 0.01, 0.0999, 0.1, 0.2999, 0.3, 5.0, np.nan, np.inf]
    expected = [0, 0, 1, 1, 2, 2, 3, 3, -1, -1]
    for dtype in (np.float64, np.float32):
        result = depth_class(np.array(values, dtype=dtype))
        np.testing.assert_array_equal(result, expected)
        assert result.dtype == np.int8


def test_distance_band_edges_and_unknown():
    distance = np.array([0.0, 9.99, 10.0, 24.99, 25.0, 50.0, 99.99, 100.0, 1e6, np.nan])
    np.testing.assert_array_equal(distance_band(distance, DISTANCE_EDGES_M), [0, 0, 1, 1, 2, 3, 3, 4, 4, -1])


# --- removed links and their geometry ---------------------------------------------------------------


def _geometry(links, *, nodes=None, vertices=()):
    nodes = nodes or {"A": (0.0, 0.0), "B": (10.0, 0.0), "C": (10.0, 10.0)}
    return xr.Dataset(
        {
            "node_id": ("node", list(nodes)),
            "node_x": ("node", [value[0] for value in nodes.values()]),
            "node_y": ("node", [value[1] for value in nodes.values()]),
            "link_id": ("link", [name for name, _, _ in links]),
            "link_from": ("link", [start for _, start, _ in links]),
            "link_to": ("link", [end for _, _, end in links]),
            "vertex_link": ("vertex", [name for name, _, _ in vertices]),
            "vertex_x": ("vertex", [x for _, x, _ in vertices]),
            "vertex_y": ("vertex", [y for _, _, y in vertices]),
        }
    )


def test_removed_links_are_the_sorted_difference_and_refuse_a_non_subset():
    full = _geometry([("L2", "A", "B"), ("L1", "B", "C"), ("L3", "A", "C")])
    assert removed_links(full, _geometry([("L3", "A", "C")])) == ("L1", "L2")
    assert removed_links(full, full) == ()
    with pytest.raises(ValueError, match="'L9' is not a link of full"):
        removed_links(full, _geometry([("L1", "B", "C"), ("L9", "A", "B")]))
    with pytest.raises(ValueError, match="duplicate link id 'L1'"):
        removed_links(_geometry([("L1", "A", "B"), ("L1", "B", "C")]), full)


def test_link_lines_keep_stored_vertex_order_and_refuse_missing_geometry():
    geometry = _geometry([("L1", "A", "C"), ("L2", "A", "B")], vertices=[("L1", 1.0, 5.0), ("L1", 7.0, 2.0)])
    first, second = link_lines(geometry, ["L1", "L2"])
    assert list(first.coords) == [(0.0, 0.0), (1.0, 5.0), (7.0, 2.0), (10.0, 10.0)]
    assert list(second.coords) == [(0.0, 0.0), (10.0, 0.0)]
    with pytest.raises(ValueError, match="link 'L7' is not in the geometry"):
        link_lines(geometry, ["L7"])
    with pytest.raises(ValueError, match="link 'L1': node 'Z' has no coordinate"):
        link_lines(_geometry([("L1", "A", "Z")]), ["L1"])


def test_check_geometry_extent_refuses_a_node_outside_the_grid():
    x, y = np.array([0.0, 5.0, 10.0]), np.array([10.0, 5.0, 0.0])
    check_geometry_extent(_geometry([("L1", "A", "B")]), x, y)
    outside = _geometry([("L1", "A", "B")], nodes={"A": (0.0, 0.0), "B": (10.5, 0.0)})
    with pytest.raises(ValueError, match=r"node of 'B' at \(10.5, 0.0\) is outside the depth grid extent"):
        check_geometry_extent(outside, x, y)


def test_non_finite_and_out_of_extent_vertices_are_refused():
    x, y = np.array([0.0, 5.0, 10.0]), np.array([10.0, 5.0, 0.0])
    for vertex in ((5.0, np.nan), (np.inf, 5.0)):
        geometry = _geometry([("L1", "A", "B")], vertices=[("L1", *vertex)])
        with pytest.raises(ValueError, match="link 'L1': a node or vertex coordinate is not finite"):
            link_lines(geometry, ["L1"])
        with pytest.raises(ValueError, match="vertex of 'L1'"):
            check_geometry_extent(geometry, x, y)
    nan_node = _geometry([("L1", "A", "B")], nodes={"A": (0.0, 0.0), "B": (np.nan, 0.0)})
    with pytest.raises(ValueError, match="link 'L1': a node or vertex coordinate is not finite"):
        link_lines(nan_node, ["L1"])
    with pytest.raises(ValueError, match="vertex of 'L1' at \\(11.0, 5.0\\)"):
        check_geometry_extent(_geometry([("L1", "A", "B")], vertices=[("L1", 11.0, 5.0)]), x, y)


def _segment_distance(point, start, end):
    """Point-to-segment distance from the projection formula, not from shapely."""
    point, start, end = (np.asarray(value, dtype=float) for value in (point, start, end))
    along = np.clip(np.dot(point - start, end - start) / np.dot(end - start, end - start), 0, 1)
    return float(np.linalg.norm(point - (start + along * (end - start))))


def test_removed_link_distance_matches_hand_distances_on_a_descending_grid():
    x = np.array([0.0, 4.0, 8.0, 12.0])
    y = np.array([12.0, 8.0, 4.0, 0.0])
    study = np.ones((4, 4), dtype=bool)
    study[3, 3] = False
    segments = [((0.0, 0.0), (8.0, 0.0)), ((6.0, 6.0), (6.0, 12.0))]
    nodes = {"A": segments[0][0], "B": segments[0][1], "C": segments[1][0], "D": segments[1][1]}
    lines = link_lines(_geometry([("L1", "A", "B"), ("L2", "C", "D")], nodes=nodes), ["L1", "L2"])
    result = removed_link_distance(x, y, lines, study)
    assert result.shape == (4, 4)
    for row, column in ((0, 0), (0, 3), (1, 1), (2, 2), (3, 2), (3, 0)):
        expected = min(_segment_distance((x[column], y[row]), *segment) for segment in segments)
        assert result[row, column] == pytest.approx(expected, abs=1e-9)
    assert np.isnan(result[~study]).all() and np.isfinite(result[study]).all()
    with pytest.raises(ValueError, match="no removed links"):
        removed_link_distance(x, y, (), study)
    with pytest.raises(ValueError, match="study_area has shape"):
        removed_link_distance(x, y, lines, study[:2])


# --- binned differences -----------------------------------------------------------------------------


def test_strata_partition_the_study_cells_and_missing_cells_are_counted_not_dropped(tmp_path):
    full, member = _depths()
    member[:, 2, 3] = np.nan  # one member cell has no valid X-year depth
    full[:, 4, 5] = np.nan  # one full cell has none, so its reference class is unknown
    result, *_, study = _run(tmp_path, full, member)
    table = result.table
    for _, rows in table.groupby("target"):
        assert rows["n_valid"].sum() + rows["n_invalid"].sum() == study.sum()
    unknown = table[(table["ref_class"] == -1) & (table["target"] == 1.0)]
    assert unknown["n_valid"].sum() == 0 and unknown["n_invalid"].sum() == 1
    assert unknown["share_shallower"].isna().all() and not unknown["interpreted"].any()
    # The member's missing cell sits in the n_invalid of its full class and in no share numerator.
    known = table[(table["target"] == 1.0) & (table["ref_class"] >= 0)]
    assert known["n_invalid"].sum() == 1
    assert (table["n_shallower"] + table["n_deeper"] <= table["n_valid"]).all()
    assert set(table["ref_class"]) == {-1, 0, 1, 2, 3}


def test_full_against_full_is_zero_everywhere_with_a_zero_interval(tmp_path):
    full, _ = _depths()
    result, *_ = _run(tmp_path, full, full.copy())
    valid = result.table[result.table["n_valid"] > 0]
    for column in ("median_diff_m", "mean_diff_m", "share_shallower", "share_deeper", "n_shallower", "n_deeper"):
        assert (valid[column] == 0).all(), column
    paired = valid[valid["interval"] == "paired bootstrap"]
    assert len(paired)
    for column in ("share_shallower_lower", "share_shallower_upper", "share_deeper_lower", "share_deeper_upper"):
        assert (paired[column] == 0).all(), column
    assert (valid[["false_dry", "false_wet"]].fillna(0) == 0).all().all()
    np.testing.assert_array_equal(result.reference_class, result.member_class)


def test_stratum_statistics_equal_the_landed_compare_depth_point(tmp_path):
    result, reference, other, study = _run(tmp_path)
    landed = compare_depth(reference, other, **_options())
    np.testing.assert_array_equal(result.point, landed.point)
    # Reference classes are those of the full member's own point map; the member's depths never set them.
    np.testing.assert_array_equal(result.reference_class, depth_class(landed.reference_depth))
    band = result.band.astype(int)
    for index, target in enumerate(TARGETS):
        rows = result.table[result.table["target"] == target]
        for (cls, b), row in rows.groupby(["ref_class", "band"]):
            cells = study & (result.reference_class[index] == cls) & (band == b)
            assert row["n_valid"].iloc[0] == cells.sum()
            if cells.any():
                diff = landed.point[index][cells].astype(np.float64)
                assert row["mean_diff_m"].iloc[0] == pytest.approx(diff.mean(), abs=1e-9)
                assert row["median_diff_m"].iloc[0] == pytest.approx(np.median(diff), abs=1e-9)
                assert row["n_shallower"].iloc[0] == (diff < -0.1).sum()
                assert row["n_deeper"].iloc[0] == (diff > 0.1).sum()
                assert row["area_m2"].iloc[0] == pytest.approx(cells.sum() * STEP * STEP)


def test_interval_equals_hand_bootstrap_of_the_fixed_strata(tmp_path):
    full, member = _depths()
    result, _, _, study = _run(tmp_path, full, member)
    band = result.band.astype(int)
    deltas = {1.0: [], 2.0: []}
    for sample in range(40):
        picks = [YEARS.index(year) for year in np.random.default_rng([11, sample]).choice(YEARS, size=3, replace=True)]
        for target, rank in RANK.items():
            deltas[target].append(np.sort(member[picks], axis=0)[rank] - np.sort(full[picks], axis=0)[rank])
    for target in CI_TARGETS:
        index = TARGETS.index(target)
        drawn = np.stack(deltas[target])
        rows = result.table[result.table["target"] == target]
        assert (rows["interval"] == "paired bootstrap").all()
        for (cls, b), row in rows.groupby(["ref_class", "band"]):
            cells = study & (result.reference_class[index] == cls) & (band == b)
            if not cells.any():
                assert np.isnan(row["share_shallower_lower"].iloc[0])
                continue
            for name, flag in (("shallower", drawn[:, cells] < -0.1), ("deeper", drawn[:, cells] > 0.1)):
                low, high = np.quantile(flag.mean(axis=1), (0.1, 0.9))
                assert row[f"share_{name}_lower"].iloc[0] == pytest.approx(low)
                assert row[f"share_{name}_upper"].iloc[0] == pytest.approx(high)


def test_intervals_exist_only_at_ci_targets_and_are_reproducible_for_a_seed(tmp_path):
    full, member = _depths(ny=30, nx=30, seed=5)  # enough cells per stratum for draw shares to vary
    result, *_ = _run(tmp_path / "a", full, member)
    table = result.table
    at_ci = table["target"].isin(CI_TARGETS)
    bounds = [column for column in table.columns if column.endswith(("_lower", "_upper"))]
    populated = table["n_valid"] > 0
    assert table.loc[~at_ci, bounds].isna().all().all()
    assert (table.loc[~at_ci, "interval"] == "point only").all()
    assert table.loc[at_ci & populated, bounds].notna().all().all()
    again, *_ = _run(tmp_path / "b", full, member)
    pd.testing.assert_frame_equal(again.table, table)
    # The point statistics never depend on the draws; the draws themselves are pinned by the hand-bootstrap test.
    other_seed, *_ = _run(tmp_path / "c", full, member, seed=99)
    np.testing.assert_array_equal(other_seed.point, result.point)
    pd.testing.assert_series_equal(other_seed.table["mean_diff_m"], table["mean_diff_m"])


def test_a_ci_target_outside_the_targets_is_refused_and_no_ci_targets_gives_point_only(tmp_path):
    with pytest.raises(ValueError, match="ci_targets .* are not among the targets"):
        _run(tmp_path / "a", ci_targets=(10.0,))
    result, *_ = _run(tmp_path / "b", ci_targets=())
    assert (result.table["interval"] == "point only").all()
    assert result.table.filter(regex="_lower|_upper").isna().all().all()


def test_strata_under_the_minimum_are_not_interpreted_and_large_ones_are(tmp_path):
    small, *_ = _run(tmp_path / "small")
    assert not small.table["interpreted"].any()  # 41 study cells: no stratum reaches the minimum
    full, member = _depths(ny=30, nx=30, seed=5)
    big, *_ = _run(tmp_path / "big", full, member, drop=())
    assert (big.table["interpreted"] == (big.table["n_valid"] >= MIN_STRATUM_CELLS)).all()
    assert big.table["interpreted"].any()
    assert (big.table["n_valid"] + big.table["n_invalid"]).groupby(big.table["target"]).sum().eq(900).all()
    assert big.cell_area_m2 == pytest.approx(STEP * STEP)


def test_false_wet_and_false_dry_are_counted_against_the_reference_class(tmp_path):
    full = np.zeros((3, 2, 2), dtype=np.float32)
    member = np.zeros((3, 2, 2), dtype=np.float32)
    full[:, 0, 0] = 0.2  # wet in full, dry in the member: false dry
    member[:, 0, 1] = 0.2  # dry in full, wet in the member: false wet
    full[:, 1, 0] = member[:, 1, 0] = 0.2  # wet in both
    result, *_ = _run(tmp_path, full, member, drop=(), ci_targets=())
    rows = result.table[(result.table["target"] == 1.0) & (result.table["band"] == 0)]
    wet, dry = rows[rows["ref_class"] == 2].iloc[0], rows[rows["ref_class"] == 0].iloc[0]
    # Band 0 holds the two cells of column 0: one wet in both and one false dry; column 1 is band 1.
    assert (wet["n_valid"], wet["n_false_dry"], wet["false_dry"]) == (2, 1, 0.5)
    assert np.isnan(wet["false_wet"]) and np.isnan(dry["false_dry"])
    other = result.table[
        (result.table["target"] == 1.0) & (result.table["band"] == 1) & (result.table["ref_class"] == 0)
    ]
    assert other["false_wet"].iloc[0] == 0.5  # column 1: one cell dry in both, one false wet
    assert dry["n_valid"] == 0 and np.isnan(dry["false_wet"])


def test_a_budget_below_the_priced_envelope_is_refused_before_any_depth_is_read(tmp_path):
    with pytest.raises(VenueDecisionRequired, match="budget=1 bytes"):
        _run(tmp_path, memory_budget_bytes=1)


def test_band_must_cover_the_study_area_and_the_grid(tmp_path):
    full, member = _depths()
    reference, other = _bundle(tmp_path, "full", full), _bundle(tmp_path, "t0p1", member)
    band, study = _strata()
    with pytest.raises(ValueError, match="grid shape"):
        binned_difference(reference, other, band=band[:2], study_area=study, **_options())
    band[1, 1] = -1
    with pytest.raises(ValueError, match="nonnegative on every cell"):
        binned_difference(reference, other, band=band, study_area=study, **_options())


# --- confusion and rank summary ---------------------------------------------------------------------


def test_class_confusion_row_sums_equal_the_valid_full_class_cells(tmp_path):
    full, member = _depths()
    member[:, 2, 3] = np.nan
    result, *_, study = _run(tmp_path, full, member)
    for index in range(len(TARGETS)):
        matrix = class_confusion(result.reference_class[index], result.member_class[index], study)
        usable = study & (result.reference_class[index] >= 0) & (result.member_class[index] >= 0)
        for cls in range(len(DEPTH_EDGES) + 1):
            assert matrix[cls].sum() == (usable & (result.reference_class[index] == cls)).sum()
        assert matrix.sum() == usable.sum()
    with pytest.raises(ValueError, match="not below n_classes"):
        class_confusion(np.array([[5]]), np.array([[0]]), np.array([[True]]))


def _comparison(member, family, statistic, values):
    rank = tuple(rank_agreement(np.arange(4.0), np.asarray(row, dtype=float)) for row in values)
    zeros = np.zeros((2, 4))
    return NetworkComparison(
        "full",
        member,
        (1.0, 2.0),
        np.array(["a", "b", "c", "d"]),
        np.zeros((2, 4), dtype=np.int8),
        zeros,
        zeros,
        zeros,
        rank,
        family=family,
        statistic=statistic,
    )


def test_rank_summary_equals_compare_network_ranks_and_keeps_the_reason():
    flow = Statistic("link", "max_flow")
    comparison = _comparison("t0p1", "tritonswmm", flow, [[0, 1, 2, 3], [5, 5, 5, 5]])
    table = rank_summary({("t0p1", "tritonswmm", flow): comparison})
    assert list(table.columns) == ["family", "statistic", "member", "target", "rho", "shared", "reason"]
    assert table["target"].tolist() == [1.0, 2.0] and (table["member"] == "t0p1").all()
    assert table.loc[0, "rho"] == comparison.rank[0].rho == pytest.approx(1.0)
    assert np.isnan(table.loc[1, "rho"]) and table.loc[1, "reason"] == comparison.rank[1].reason
    assert "constant values" in table.loc[1, "reason"] and table.loc[0, "reason"] is None
    assert rank_summary([comparison]).equals(table)
    assert rank_summary({}).empty


def test_the_table_holds_every_distance_band_even_when_no_cell_is_far(tmp_path):
    full, member = _depths()
    reference, other = _bundle(tmp_path, "full", full), _bundle(tmp_path, "t0p1", member)
    _, study = _strata()
    band = np.zeros(study.shape, dtype=np.int8)  # every study cell in the nearest band
    result = binned_difference(reference, other, band=band, study_area=study, **_options(ci_targets=()))
    assert set(result.table["band"]) == set(range(len(DISTANCE_EDGES_M) + 1))
    with pytest.raises(ValueError, match="not below n_bands=2"):
        binned_difference(reference, other, band=band + 2, study_area=study, n_bands=2, **_options(ci_targets=()))


def test_a_tile_narrower_than_a_row_is_priced_as_the_whole_row_the_read_takes(tmp_path):
    full, member = _depths()
    reference, other = _bundle(tmp_path, "full", full), _bundle(tmp_path, "t0p1", member)
    band, study = _strata()
    nx = full.shape[2]
    envelopes = {}
    for tile_cells in (1, nx):
        with pytest.raises(VenueDecisionRequired) as raised:
            binned_difference(
                reference, other, band=band, study_area=study, **_options(tile_cells=tile_cells, memory_budget_bytes=1)
            )
        envelopes[tile_cells] = raised.value.envelope
    # Scratch is a tracemalloc measurement and carries a few bytes of noise; inputs and retained outputs are exact.
    assert envelopes[1].resident_inputs == envelopes[nx].resident_inputs
    assert envelopes[1].retained_outputs == envelopes[nx].retained_outputs
    assert envelopes[1].tile_scratch == pytest.approx(envelopes[nx].tile_scratch, rel=0.05)
    assert envelopes[1].resident_inputs == 2 * full.shape[0] * nx * 4
