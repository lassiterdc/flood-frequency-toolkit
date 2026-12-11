"""Independent review checks of the cell-based conditional EDA (3d.4, G96 Q3 / G97 Q1).

Every oracle here is written from the written contract with numpy and scipy alone: depth classes by explicit
comparison, X-year depth by sorting a cell's events, draws hand-written and injected, distances from the
point-to-segment projection formula, Spearman from scipy.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import shapely
import xarray as xr
from scipy.stats import spearmanr

from fast_track_eda import spatial_eda
from fast_track_eda.bundle import DEPTH_FILE, EVENTS_FILE, MANIFEST_FILE
from fast_track_eda.config import ProjectConfig
from fast_track_eda.network import Statistic
from fast_track_eda.resolution import NetworkComparison, rank_agreement
from fast_track_eda.spatial_eda import (
    DEPTH_EDGES,
    DISTANCE_EDGES_M,
    binned_difference,
    link_lines,
    rank_summary,
    removed_link_distance,
)

from .conftest import CRS

YEARS = (2001, 2002, 2003, 2004)
# Four events in four coverage years rank at 5/4, 5/3, 5/2 and 5 years (Weibull); the 1-, 2- and 5-year
# targets therefore take the lowest, second-lowest and highest sorted value.
RANK = {1.0: 0, 2.0: 1, 5.0: 3}
STEP = 3.5
NY, NX = 6, 9
ALPHA = 0.2
MATERIAL = 0.1
# Hand-written draws: event positions (event i is the only event of year 2001 + i), with repeats.
DRAWS = (
    (0, 0, 1, 2),
    (3, 3, 3, 1),
    (0, 1, 2, 3),
    (2, 2, 2, 2),
    (1, 3, 0, 0),
    (0, 2, 3, 3),
)


def _bundle(root: Path, project: str, depth: np.ndarray) -> ProjectConfig:
    directory = root / project
    directory.mkdir(parents=True)
    _, ny, nx = depth.shape
    y = [1000.0 - STEP * row for row in range(ny)]
    x = [200.0 + STEP * column for column in range(nx)]
    xr.Dataset(
        {"peak_depth": (("family", "event", "y", "x"), depth[None].astype(np.float32))},
        coords={"family": ["tritonswmm"], "event": np.arange(len(YEARS)), "y": y, "x": x},
        attrs={"crs": CRS},
    ).to_netcdf(directory / DEPTH_FILE)
    ids = [f"year.{year - 2000}_event_type.pluvial_event_id.{year - 2000}" for year in YEARS]
    pd.DataFrame(
        {
            "event": np.arange(len(YEARS)),
            "event_id": ids,
            "year": list(YEARS),
            "event_type": "pluvial",
            "event_start": [f"2001-01-0{position + 1} 00:00:00" for position in range(len(YEARS))],
        }
    ).to_csv(directory / EVENTS_FILE, index=False)
    digests = {name: hashlib.sha256((directory / name).read_bytes()).hexdigest() for name in (DEPTH_FILE, EVENTS_FILE)}
    (directory / MANIFEST_FILE).write_text(
        json.dumps(
            {
                "experiment": "member_t0p1",
                "driver_role": "resolution",
                "event_ids": ids,
                "grid": {"y": y, "x": x, "crs": CRS},
                "sha256": digests,
            }
        ),
        encoding="utf-8",
    )
    return ProjectConfig(
        project=project,
        datatree=Path("/unused"),
        event_index=Path("/unused"),
        expected_experiment="member_t0p1",
        expected_role="resolution",
        expected_families=("tritonswmm",),
        coverage_years=YEARS,
        bundle_dir=directory,
        crs=CRS,
    )


def _data():
    rng = np.random.default_rng(7)
    full = rng.uniform(0.0, 0.6, size=(len(YEARS), NY, NX)).astype(np.float32)
    member = np.clip(full + rng.uniform(-0.3, 0.3, size=full.shape), 0.0, None).astype(np.float32)
    member[:, 0, 0] = np.nan  # a cell the member never produced: valid for no target
    member[:, 2, 2] = 0.0  # a cell dry in the member at every event
    full[2, 1, 1] = np.nan  # one event missing in full: the cell's X-year depth is unknown
    return full, member


def _strata():
    band = np.tile(np.arange(NX) % 3, (NY, 1)).astype(np.int8)
    study = np.ones((NY, NX), dtype=bool)
    study[NY - 1, NX - 1] = False
    return band, study


def _klass(value: float, edges=DEPTH_EDGES) -> int:
    if not np.isfinite(value):
        return -1
    return sum(value >= np.float32(edge) for edge in edges)


def _xyear(values: np.ndarray, rank: int) -> float:
    return np.nan if not np.isfinite(values).all() else float(np.sort(values)[rank])


@pytest.fixture
def run(tmp_path, monkeypatch):
    full, member = _data()
    monkeypatch.setattr(spatial_eda, "draw_event_indices", lambda *_: tuple(np.array(draw) for draw in DRAWS))
    reference, other = _bundle(tmp_path, "full", full), _bundle(tmp_path, "t0p1", member)
    band, study = _strata()
    result = binned_difference(
        reference,
        other,
        band=band,
        study_area=study,
        n_bands=3,
        targets=(1.0, 2.0, 5.0),
        ci_targets=(1.0, 2.0),
        seed=0,
        n_samples=len(DRAWS),
        ci_alpha=ALPHA,
        tile_cells=2 * NX,
        memory_budget_bytes=10**9,
    )
    return result, full, member, band, study


def test_point_strata_counts_match_a_per_cell_sort_oracle(run):
    result, full, member, band, study = run
    for target in (1.0, 2.0, 5.0):
        rows = result.table[result.table["target"] == target].set_index(["ref_class", "band"])
        expect = {}
        for row in range(NY):
            for column in range(NX):
                if not study[row, column]:
                    continue
                ref = _xyear(full[:, row, column], RANK[target])
                mem = _xyear(member[:, row, column], RANK[target])
                key = (_klass(ref), int(band[row, column]))
                cell = expect.setdefault(key, {"valid": [], "invalid": 0, "dry": 0, "wet": 0, "n": 0})
                cell["n"] += 1
                if not (np.isfinite(ref) and np.isfinite(mem)):
                    cell["invalid"] += 1
                    continue
                cell["valid"].append(np.float32(mem) - np.float32(ref))
                cell["dry"] += _klass(ref) >= 1 and _klass(mem) == 0
                cell["wet"] += _klass(ref) == 0 and _klass(mem) >= 1
        assert sum(cell["n"] for cell in expect.values()) == int(study.sum())
        for (cls, b), cell in expect.items():
            got = rows.loc[(cls, b)]
            delta = np.array(cell["valid"], dtype=np.float32)
            assert (got["n_valid"], got["n_invalid"]) == (len(delta), cell["invalid"])
            assert (got["n_false_dry"], got["n_false_wet"]) == (cell["dry"], cell["wet"])
            assert got["n_shallower"] == int((delta < np.float32(-MATERIAL)).sum())
            assert got["n_deeper"] == int((delta > np.float32(MATERIAL)).sum())
            if len(delta):
                assert got["median_diff_m"] == pytest.approx(float(np.median(delta.astype(np.float64))), abs=1e-6)
                assert got["mean_diff_m"] == pytest.approx(float(delta.astype(np.float64).mean()), abs=1e-6)
            else:
                assert np.isnan(got["median_diff_m"]) and np.isnan(got["share_shallower"])
        # Strata with no study cell carry zero counts and no statistic.
        empty = rows.drop(index=list(expect))
        assert (empty[["n_valid", "n_invalid"]] == 0).all().all()
    assert set(result.table["ref_class"]) == {-1, 0, 1, 2, 3}
    assert (result.table.loc[result.table["ref_class"] == -1, "false_dry"]).isna().all()


def test_intervals_equal_an_independent_oracle_on_hand_written_draws(run):
    result, full, member, band, study = run
    for target in (1.0, 2.0):
        rows = result.table[result.table["target"] == target].set_index(["ref_class", "band"])
        point_class = np.array([[_klass(_xyear(full[:, r, c], RANK[target])) for c in range(NX)] for r in range(NY)])
        point_valid = np.array(
            [
                [np.isfinite(_xyear(full[:, r, c], 0)) and np.isfinite(_xyear(member[:, r, c], 0)) for c in range(NX)]
                for r in range(NY)
            ]
        )
        # Per-draw cellwise difference: sort the drawn events of each cell, take the target's rank.
        deltas = np.stack(
            [
                np.sort(np.nan_to_num(member[list(draw)], nan=0.0), axis=0)[RANK[target]]
                - np.sort(np.nan_to_num(full[list(draw)], nan=0.0), axis=0)[RANK[target]]
                for draw in DRAWS
            ]
        )
        for (cls, b), row in rows.iterrows():
            cells = study & point_valid & (point_class == cls) & (band == b)
            if not cells.any():
                assert np.isnan(row["share_shallower_lower"]) and np.isnan(row["share_deeper_upper"])
                continue
            for name, flag in (
                ("shallower", deltas[:, cells] < np.float32(-MATERIAL)),
                ("deeper", deltas[:, cells] > np.float32(MATERIAL)),
            ):
                low, high = np.quantile(flag.mean(axis=1), (ALPHA / 2, 1 - ALPHA / 2))
                assert row[f"share_{name}_lower"] == pytest.approx(low, abs=1e-12)
                assert row[f"share_{name}_upper"] == pytest.approx(high, abs=1e-12)
    # The draws differ, so the check above is not satisfied by a degenerate interval.
    spread = result.table[result.table["target"] == 1.0]
    assert (spread["share_shallower_upper"] > spread["share_shallower_lower"]).any()
    # No interval at the 5-year target, which is a point only.
    five = result.table[result.table["target"] == 5.0]
    assert five.filter(regex="_lower|_upper").isna().all().all() and (five["interval"] == "point only").all()


def test_unknown_reference_cell_is_counted_invalid_and_never_read_as_zero(run):
    result, *_ = run
    for _, rows in result.table.groupby("target"):
        assert int(rows["n_valid"].sum() + rows["n_invalid"].sum()) == NY * NX - 1  # the study area omits one cell
    unknown = result.table[result.table["ref_class"] == -1]
    assert unknown["n_valid"].sum() == 0 and unknown["n_invalid"].sum() >= 1
    # The member-NaN cell sits in its full class, as invalid.
    assert (result.table["n_invalid"] > 0).sum() >= 2


def _lines_oracle(points, polyline):
    best = np.full(len(points), np.inf)
    for start, end in zip(polyline[:-1], polyline[1:], strict=True):
        along = np.clip(((points - start) @ (end - start)) / ((end - start) @ (end - start)), 0, 1)
        nearest = start + along[:, None] * (end - start)
        best = np.minimum(best, np.hypot(*(points - nearest).T))
    return best


def test_distance_to_a_polyline_with_vertices_matches_a_projection_oracle_to_1e_9():
    x = 5000.0 + np.arange(40) * 3.5
    y = 1000.0 - np.arange(30) * 3.5
    study = np.random.default_rng(1).random((30, 40)) > 0.3
    polylines = [
        np.array([[5010.0, 950.0], [5040.0, 930.0], [5070.0, 940.0], [5100.0, 905.0]]),
        np.array([[5120.0, 990.0], [5130.0, 920.0]]),
    ]
    got = removed_link_distance(x, y, [shapely.LineString(p) for p in polylines], study)
    assert got.dtype == np.float64 and np.isnan(got[~study]).all() and np.isfinite(got[study]).all()
    rows, columns = np.nonzero(study)
    points = np.c_[x[columns], y[rows]]
    expected = np.min([_lines_oracle(points, p) for p in polylines], axis=0)
    np.testing.assert_allclose(got[rows, columns], expected, rtol=0, atol=1e-9)


def _spearman_comparison(values):
    rank = tuple(rank_agreement(np.arange(6.0), np.asarray(row, dtype=float)) for row in values)
    return NetworkComparison(
        "full",
        "t0p5",
        (1.0, 2.0, 5.0),
        np.arange(6),
        np.zeros((3, 6), dtype=np.int8),
        *(np.zeros((3, 6)) for _ in range(3)),
        rank,
        family="tritonswmm",
        statistic=Statistic("link", "max_flow"),
    )


def test_rank_summary_values_equal_scipy_spearman_and_unavailable_rows_are_nan_with_a_reason():
    rows = [[0, 2, 1, 3, 5, 4], [5, 4, 3, 2, 1, 0], [7, 7, 7, 7, 7, 7]]
    table = rank_summary([_spearman_comparison(rows)])
    assert table["target"].tolist() == [1.0, 2.0, 5.0]
    for position in (0, 1):
        assert table.loc[position, "rho"] == pytest.approx(
            spearmanr(np.arange(6.0), rows[position]).statistic, abs=1e-12
        )
        assert table.loc[position, "shared"] == 6 and table.loc[position, "reason"] is None
    assert np.isnan(table.loc[2, "rho"]) and table.loc[2, "shared"] == 6 and "tied" in table.loc[2, "reason"]


# Contracts the review raised as findings R5 and R6; both are repaired.


def test_link_lines_refuse_a_non_finite_node_or_vertex_coordinate():
    geometry = xr.Dataset(
        {
            "node_id": ("node", ["A", "B"]),
            "node_x": ("node", [0.0, 10.0]),
            "node_y": ("node", [0.0, 0.0]),
            "link_id": ("link", ["L1"]),
            "link_from": ("link", ["A"]),
            "link_to": ("link", ["B"]),
            "vertex_link": ("vertex", ["L1"]),
            "vertex_x": ("vertex", [5.0]),
            "vertex_y": ("vertex", [np.nan]),
        }
    )
    with pytest.raises(ValueError):
        link_lines(geometry, ["L1"])


def test_default_bands_are_the_fixed_set_even_when_no_cell_is_far(tmp_path):
    full, member = _data()
    reference, other = _bundle(tmp_path, "full", full), _bundle(tmp_path, "t0p1", member)
    result = binned_difference(
        reference,
        other,
        band=np.zeros((NY, NX), dtype=np.int8),
        study_area=np.ones((NY, NX), dtype=bool),
        targets=(1.0,),
        ci_targets=(),
        seed=0,
        n_samples=1,
        ci_alpha=ALPHA,
        tile_cells=2 * NX,
        memory_budget_bytes=10**9,
    )
    assert set(result.table["band"]) == set(range(len(DISTANCE_EDGES_M) + 1))
