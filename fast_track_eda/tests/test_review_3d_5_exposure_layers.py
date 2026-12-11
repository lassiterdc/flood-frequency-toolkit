"""Reviewer checks for 3d.5 (exposure of mapped features): independent geometry, denominators and the paired oracle.

Tests named ``test_defect_*`` state the behaviour the criterion requires.
"""

import numpy as np
import pandas as pd
import pytest
import shapely
import xarray as xr

from fast_track_eda import exposure_layers as ex
from fast_track_eda.bootstrap import EventRecord

geopandas = pytest.importorskip("geopandas")
CRS = "EPSG:32147"
FAMILY = ex.COUPLED_FAMILY
STUDY = shapely.box(0, 0, 10, 10)


def grid(n=10, d=1.0, x0=0.5):
    return ex.Grid(x0 + d * np.arange(n), n * d - d / 2 - d * np.arange(n))


def frame(geoms):
    return geopandas.GeoDataFrame({"oid": np.arange(len(geoms))}, geometry=geoms, crs=CRS)


def clipped_of(geoms, study=STUDY):
    return ex.clip_to_study(frame(geoms), study, id_column="oid")


def depth_map(g, values):
    return xr.DataArray(values, dims=("y", "x"), coords={"y": g.y, "x": g.x})


def cell_union(g, mask):
    """Independent geometry: the union of the cell squares selected by a boolean mask."""
    rows, cols = np.nonzero(mask)
    left, top = g.x[cols] - g.dx / 2, g.y[rows] + g.dy / 2
    return shapely.union_all(shapely.box(left, top - g.dy, left + g.dx, top))


# ---------------------------------------------------------------- independent geometry oracles


def test_weighted_exposure_equals_shapely_area_and_length_inside_the_flooded_cells():
    g = grid()
    depth = np.random.default_rng(11).uniform(0, 0.5, g.shape)
    depth[2, 3] = np.nan
    threshold = 0.25
    flooded = cell_union(g, np.isfinite(depth) & (depth >= threshold))
    valid = cell_union(g, np.isfinite(depth))
    polygons = [shapely.Polygon([(0.7, 0.4), (6.3, 1.9), (8.8, 7.7), (2.2, 9.1)]), shapely.box(3.2, 3.3, 3.9, 4.1)]
    lines = [shapely.LineString([(0.3, 0.2), (9.1, 6.7), (2.05, 9.9)]), shapely.LineString([(0.1, 5.55), (9.9, 5.55)])]
    for geoms, kind in ((polygons, "area"), (lines, "length")):
        clipped = clipped_of(geoms)
        table = ex.exposure_by_feature(
            ex.build_incidence(clipped, g), depth_map(g, depth), family=FAMILY, thresholds=(threshold,), covers=(0.0,)
        )
        exposed = [getattr(shapely.intersection(geom, flooded), kind) for geom in clipped.geometry]
        finite = [getattr(shapely.intersection(geom, valid), kind) for geom in clipped.geometry]
        assert table["exposed_measure"].to_numpy() == pytest.approx(exposed, rel=1e-9, abs=1e-9)
        assert table["valid_measure"].to_numpy() == pytest.approx(finite, rel=1e-9, abs=1e-9)
        assert (table["valid_measure"] + table["missing_measure"]).to_numpy() == pytest.approx(
            table["measure_clipped"].to_numpy(), rel=1e-9
        )


def test_clip_measures_equal_shapely_for_overlaps_boundary_segments_and_an_outside_part():
    study = shapely.box(2, 2, 8, 8)
    polygons = [shapely.box(0, 0, 5, 5), shapely.box(1, 1, 6, 6), shapely.box(8, 2, 9, 5)]  # the last shares only an edge
    clipped = ex.clip_to_study(frame(polygons), study, id_column="oid")
    assert clipped["feature_id"].tolist() == [0, 1]
    assert clipped["measure_clipped"].tolist() == pytest.approx([9.0, 16.0])
    assert clipped.attrs["counts"]["n_intersect"] == 3 and clipped.attrs["counts"]["n_zero_measure_dropped"] == 1
    assert clipped["measure_clipped"].sum() > shapely.union_all(clipped.geometry.values).area  # overlap kept, not unioned
    road = shapely.LineString([(2, 1), (2, 9)])  # along the study edge: kept once
    assert ex.clip_to_study(frame([road]), study, id_column="oid")["measure_clipped"].tolist() == pytest.approx([6.0])


def test_threshold_is_inclusive_and_nan_is_unknown_not_dry():
    g = grid()
    depth = np.zeros(g.shape)
    depth[4, 4] = 0.1
    depth[7, 7] = np.nan
    clipped = clipped_of(
        [shapely.box(4.1, 5.1, 4.9, 5.9), shapely.box(7.1, 2.1, 7.9, 2.9), shapely.box(1.1, 1.1, 1.9, 1.9)]
    )
    table = ex.exposure_by_feature(
        ex.build_incidence(clipped, g), depth_map(g, depth), family=FAMILY, thresholds=(0.1,), covers=(0.0,)
    )
    assert table["status"].tolist() == ["exposed", "unknown", "not_exposed"]
    assert table["valid_measure"].tolist() == pytest.approx([0.64, 0.0, 0.64])


def test_grouped_shares_use_clipped_measure_and_report_missing_separately():
    g = grid()
    depth = np.zeros(g.shape)
    depth[5, 5] = 1.0
    depth[2, 8] = np.nan
    clipped = clipped_of([shapely.box(5, 4, 6, 5), shapely.box(8, 7, 9, 8), shapely.box(0, 0, 5, 1)])
    table = ex.exposure_by_feature(
        ex.build_incidence(clipped, g), depth_map(g, depth), family=FAMILY, thresholds=(0.5,), covers=(0.0,)
    )
    unit = ex.aggregate(table, pd.Series(["a", "a", "b"], index=clipped["feature_id"]))
    a = unit[unit["unit"] == "a"].iloc[0]
    assert (a["n_exposed"], a["n_unknown"], a["n_not_exposed"]) == (1, 1, 0)
    assert a["share_any_cell"] == pytest.approx(0.5) and a["valid_share"] == pytest.approx(0.5)
    b = unit[unit["unit"] == "b"].iloc[0]
    assert (b["share_any_cell"], b["valid_share"]) == (0.0, 1.0)


# ---------------------------------------------------------------- paired frequency oracle


def _weibull_point(values, n_years, target):
    """Independent rank rule: ascending rank k of n has period N (n + 1) / (n (n - k + 1)); take the nearest to target."""
    n = len(values)
    periods = n_years * (n + 1) / (n * (n + 1 - np.arange(1, n + 1)))
    return np.sort(values)[np.abs(periods - target).argmin()]


def test_paired_frequency_points_and_intervals_equal_an_independent_weibull_oracle():
    g = grid()
    incidence = ex.build_incidence(
        clipped_of([shapely.box(1.1, 1.1, 3.9, 3.9), shapely.box(5, 5, 7, 7), shapely.box(6.5, 1.5, 9.5, 2.5)]), g
    )
    n_events = 12
    full = np.random.default_rng(4).uniform(0, 0.7, (n_events, *g.shape))
    member = full * np.random.default_rng(5).uniform(0.4, 1.0, (n_events, 1, 1))
    ids = [f"e{k}" for k in range(n_events)]
    stacks = {
        name: xr.DataArray(s, dims=("event", "y", "x"), coords={"event": np.arange(n_events), "y": g.y, "x": g.x})
        for name, s in {"full": full, "member": member}.items()
    }
    totals = ex.member_event_exposure(
        incidence, stacks, {"full": ids, "member": ids}, full="full", family=FAMILY, thresholds=(0.3,), covers=(0.0,)
    )
    years = [2001, 2001, 2002, 2003, 2003, 2004, 2005, 2006, 2006, 2007, 2008, 2008]
    record = EventRecord("pair", tuple(sorted(set(years))), pd.DataFrame({"event_id": ids, "year": years}))
    freq = ex.event_totals_frequency(totals, record, full="full", measure="exposed_measure", seed=42, n_samples=40, ci_alpha=0.1)
    per_event = {
        name: totals[totals["member"] == name].sort_values("event_position")["exposed_measure"].to_numpy(float)
        for name in stacks
    }
    for target in ex.POINT_TARGETS:
        point = {name: _weibull_point(per_event[name], len(record.coverage_years), target) for name in stacks}
        rows = freq[freq["return_period_years"] == target]
        member_row = rows[rows["kind"] == "member"].set_index("member").loc["member"]
        contrast = rows[rows["kind"] == "minus full"].iloc[0]
        assert member_row["point"] == pytest.approx(point["member"], abs=1e-5)
        assert contrast["point"] == pytest.approx(point["member"] - point["full"], abs=1e-5)
        if target in ex.CI_TARGETS:
            samples = []
            for sample in range(40):
                draw = np.random.default_rng([42, sample]).choice(sorted(set(years)), size=len(set(years)), replace=True)
                positions = [i for year in draw for i, event_year in enumerate(years) if year == event_year]
                samples.append(
                    _weibull_point(per_event["member"][positions], len(set(years)), target)
                    - _weibull_point(per_event["full"][positions], len(set(years)), target)
                )
            assert [contrast["lower"], contrast["upper"]] == pytest.approx(np.quantile(samples, [0.05, 0.95]), abs=1e-5)


# ---------------------------------------------------------------- defects


def test_defect_split_by_units_counts_a_line_on_a_unit_boundary_once():
    clipped = clipped_of([shapely.LineString([(4, 1), (4, 9)])])
    units = geopandas.GeoDataFrame(
        {"u": ["w", "e"]}, geometry=[shapely.box(0, 0, 4, 10), shapely.box(4, 0, 10, 10)], crs=CRS
    )
    pieces = ex.split_by_units(clipped, units, "u")
    assert pieces["measure_clipped"].sum() == pytest.approx(clipped["measure_clipped"].sum(), rel=1e-9)


def test_defect_split_by_units_does_not_inflate_the_denominator_when_units_overlap():
    clipped = clipped_of([shapely.box(1, 1, 7, 3)])
    units = geopandas.GeoDataFrame(
        {"u": ["a", "b"]}, geometry=[shapely.box(0, 0, 5, 10), shapely.box(3, 0, 10, 10)], crs=CRS
    )
    try:
        pieces = ex.split_by_units(clipped, units, "u")
    except ValueError:
        return  # refusing overlapping units also keeps the denominator safe
    assert pieces["measure_clipped"].sum() == pytest.approx(clipped["measure_clipped"].sum(), rel=1e-9)
    assert pieces.attrs["unassigned_measure"] == pytest.approx(0.0, abs=1e-9)


def test_stricter_cover_flags_are_bounds_not_the_weighted_measure():
    g = grid()
    clipped = clipped_of([shapely.box(1.5, 1.5, 2.5, 2.5)])  # a quarter in each of four cells
    table = ex.exposure_by_feature(
        ex.build_incidence(clipped, g),
        depth_map(g, np.full(g.shape, 1.0)),
        family=FAMILY,
        thresholds=(0.1,),
        covers=(0.0, 0.5, "centre"),
    )
    assert table["exposed"].tolist() == [True, False, False]
    assert table["exposed_measure"].tolist() == pytest.approx([1.0, 1.0, 1.0])
    assert table["valid_measure"].tolist() == pytest.approx([1.0, 1.0, 1.0])


def test_defect_a_rotated_sliver_at_the_study_edge_does_not_refuse_the_whole_layer():
    x0, y0 = 3696703.8336, 1061756.4668
    g = ex.Grid(x0 + 3.5 * np.arange(60) + 1.75, y0 - 3.5 * np.arange(60) - 1.75)
    cx, cy, angle = x0 + 90.0, y0 - 90.0, 37.0
    building = shapely.affinity.rotate(shapely.box(cx, cy, cx + 14.0, cy + 11.0), angle, origin=(cx, cy))
    study = shapely.affinity.rotate(shapely.box(cx - 500, cy - 500, cx + 1e-3, cy + 500), angle, origin=(cx, cy))
    clipped = ex.clip_to_study(frame([building]), study, id_column="oid")
    assert 0 < clipped["measure_clipped"].iloc[0] < 0.05  # a millimetre-wide strip of a real footprint
    incidence = ex.build_incidence(clipped, g)
    assert incidence.table["weight"].sum() == pytest.approx(clipped["measure_clipped"].iloc[0], rel=1e-9, abs=0)

    # A clipped sliver must also survive the deterministic unit partition, then
    # be usable as incidence pieces with the original clipped denominator.
    minx, _, maxx, _ = clipped.geometry.iloc[0].bounds
    middle = (minx + maxx) / 2
    units = geopandas.GeoDataFrame(
        {"unit": ["west", "east"]},
        geometry=[
            shapely.box(x0 - 100, y0 - 400, middle, y0 + 100),
            shapely.box(middle, y0 - 400, x0 + 400, y0 + 100),
        ],
        crs=CRS,
    )
    pieces = ex.split_by_units(clipped, units, "unit")
    assert len(pieces) == 2
    assert pieces["measure_clipped"].sum() == pytest.approx(clipped["measure_clipped"].iloc[0], rel=1e-9, abs=0)
    assert pieces.attrs["unassigned_measure"] == pytest.approx(0, abs=1e-12)
    split_incidence = ex.build_incidence(pieces, g)
    assert split_incidence.table["weight"].sum() == pytest.approx(clipped["measure_clipped"].iloc[0], rel=1e-9, abs=0)


def test_defect_events_must_align_with_the_record_not_only_in_count():
    g = grid()
    incidence = ex.build_incidence(clipped_of([shapely.box(1.1, 1.1, 3.9, 3.9)]), g)
    n_events = 6
    stack = np.random.default_rng(9).uniform(0, 0.6, (n_events, *g.shape))
    make = lambda s: xr.DataArray(s, dims=("event", "y", "x"), coords={"event": np.arange(n_events), "y": g.y, "x": g.x})
    ids = [f"e{k}" for k in range(n_events)]
    totals = ex.member_event_exposure(
        incidence, {"full": make(stack), "m": make(stack * 0.5)}, {"full": ids, "m": ids},
        full="full", family=FAMILY, thresholds=(0.1,), covers=(0.0,),
    )
    years = [2001, 2002, 2003, 2004, 2005, 2006]
    record = EventRecord("pair", tuple(years), pd.DataFrame({"event_id": ids[::-1], "year": years}))  # reversed order
    with pytest.raises(ValueError):
        ex.event_totals_frequency(totals, record, full="full", seed=1, n_samples=10)


def test_defect_transformation_record_names_the_projection_actually_applied(tmp_path):
    path = tmp_path / "served.gpkg"
    served = geopandas.GeoDataFrame(geometry=[shapely.box(-76.29, 36.85, -76.28, 36.86)], crs="EPSG:4326")
    served.to_file(path, driver="GPKG")
    loaded = ex.load_layer(path, ex.file_digest(path), "EPSG:4326")
    assert loaded.geometry.iloc[0].equals_exact(served.to_crs(CRS).geometry.iloc[0], tolerance=1e-6)
    records = [loaded.attrs, *(value for value in loaded.attrs.values() if isinstance(value, dict))]
    assert any(r.get("from_crs") == "EPSG:4326" and r.get("to_crs") == CRS for r in records)


def test_defect_manifest_propagates_staged_retrieval_time_to_each_layer():
    retrieved = "2026-12-08T17:49:31+00:00"
    clipped = clipped_of([shapely.box(1, 1, 2, 2)])
    # The actual staging schema has a common retrieval time at its root.
    entry = ex.layer_manifest_entry(
        {"url": "https://example.org/MapServer/1", "crs": "EPSG:32147 (reprojected from EPSG:4326 as served)",
         "source_crs_wkid": 3857}, clipped, product_date=None,
    )
    manifest = ex.build_manifest({"example": entry}, grid(), "example", retrieved_utc=retrieved)
    assert manifest["layers"]["example"]["retrieved_utc"] == retrieved


def test_defect_default_line_exposure_uses_no_polygon_only_cover():
    g = grid()
    incidence = ex.build_incidence(clipped_of([shapely.LineString([(0.5, 2.5), (8.5, 2.5)])]), g)
    result = ex.exposure_by_feature(incidence, depth_map(g, np.ones(g.shape)), family=FAMILY)
    assert set(result["cover"]) == {"f_min=0", "f_min=0.5"}
    assert result["exposed"].all()


def test_defect_grid_outer_boundary_line_is_not_discarded():
    g = grid()
    clipped = clipped_of([shapely.LineString([(10, 1), (10, 9)])])
    incidence = ex.build_incidence(clipped, g)
    assert incidence.table["weight"].sum() == pytest.approx(8.0)
    assert (incidence.table["cell_j"] == 9).all()
