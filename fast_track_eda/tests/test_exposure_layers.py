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


def grid(n=10, d=1.0, x0=0.5, y0=None):
    y0 = n * d - d / 2 if y0 is None else y0
    return ex.Grid(x0 + d * np.arange(n), y0 - d * np.arange(n))


def layer(geoms, ids=None):
    return geopandas.GeoDataFrame({"oid": ids if ids is not None else np.arange(len(geoms))}, geometry=geoms, crs=CRS)


def depth_map(g, values=None):
    data = np.zeros(g.shape) if values is None else values
    return xr.DataArray(data, dims=("y", "x"), coords={"y": g.y, "x": g.x})


def depth_stack(g, stack):
    return xr.DataArray(stack, dims=("event", "y", "x"), coords={"event": np.arange(len(stack)), "y": g.y, "x": g.x})


def incidence_of(geoms, g=None):
    g = g or grid()
    clipped = ex.clip_to_study(layer(geoms), STUDY, id_column="oid")
    return ex.build_incidence(clipped, g), clipped, g


def cell_at(g, x, y):
    return int(np.argmin(np.abs(g.y - y))), int(np.argmin(np.abs(g.x - x)))


def test_pixel_edge_convention_is_centre_plus_half_spacing():
    g = ex.Grid(3696705.5836 + 3.5 * np.arange(5), 1061754.7168 - 3.5 * np.arange(4))
    assert g.x_edge0 == pytest.approx(3696705.5836 - 1.75)
    assert g.y_edge0 == pytest.approx(1061754.7168 + 1.75)
    assert g.cell_area == pytest.approx(12.25)
    with pytest.raises(ValueError, match="descend"):
        ex.Grid(g.x, g.y[::-1])


def test_row_sums_equal_clipped_measure_for_polygons_and_lines():
    polygons, _, _ = incidence_of([shapely.box(1.25, 1.25, 4.5, 3.75), shapely.box(3, 3, 7.3, 8.6)])
    sums = polygons.table.groupby("feature_id")["weight"].sum()
    assert sums.to_numpy() == pytest.approx(polygons.features["measure_clipped"].to_numpy(), rel=1e-9)
    assert polygons.features["measure_clipped"].tolist() == pytest.approx([3.25 * 2.5, 4.3 * 5.6])
    lines, _, _ = incidence_of([shapely.LineString([(0.3, 0.2), (9.1, 6.7), (2, 9.9)])])
    assert lines.table["weight"].sum() == pytest.approx(lines.features["measure_clipped"].iloc[0], rel=1e-9)


def test_straddling_feature_follows_the_clip_rule_and_outside_feature_is_dropped_and_counted():
    frame = layer([shapely.box(-2, 1, 2, 3), shapely.box(20, 20, 22, 22), shapely.box(4, 4, 5, 5)])
    clipped = ex.clip_to_study(frame, STUDY, id_column="oid")
    assert clipped["feature_id"].tolist() == [0, 2]
    assert clipped["measure_full"].tolist() == [8.0, 1.0]
    assert clipped["measure_clipped"].tolist() == [4.0, 1.0]
    counts = clipped.attrs["counts"]
    assert (counts["n_total"], counts["n_intersect"], counts["n_kept"]) == (3, 2, 2)
    assert counts["n_centroid_inside"] == 1  # the straddler's centroid (0, 2) is on the edge, not inside
    assert counts["equivalent_count"] == pytest.approx(0.5 + 1.0)


def test_a_feature_off_the_grid_is_refused_not_silently_shortened():
    clipped = ex.clip_to_study(layer([shapely.box(1, 1, 9, 9)]), STUDY, id_column="oid")
    with pytest.raises(ValueError, match="clipped measure"):
        ex.build_incidence(clipped, grid(n=6))


def test_features_sharing_a_cell_each_read_it_and_overlaps_are_preserved():
    inc, _, g = incidence_of([shapely.box(2.2, 2.2, 3.8, 3.8), shapely.box(3.0, 3.0, 5.0, 5.0)])
    i, j = cell_at(g, 3.5, 3.5)
    shared = inc.table[(inc.table["cell_i"] == i) & (inc.table["cell_j"] == j)]
    assert sorted(shared["feature_id"]) == [0, 1]
    depth = np.zeros(g.shape)
    depth[i, j] = 0.5
    table = ex.exposure_by_feature(inc, depth_map(g, depth), family=FAMILY, thresholds=(0.1,), covers=(0.0,))
    assert table["exposed"].tolist() == [True, True]
    # weighted rule: each feature's own weight in the shared cell, no per-cell fraction sums
    assert table["exposed_measure"].tolist() == pytest.approx([0.64, 1.0])


def test_nan_or_dry_depth_is_never_exposed_and_missingness_is_explicit():
    g = grid()
    inc, _, _ = incidence_of([shapely.box(1.1, 1.1, 1.9, 1.9), shapely.box(4.1, 4.1, 6.9, 4.9)], g)
    depth = np.zeros(g.shape)
    depth[cell_at(g, 1.5, 1.5)] = np.nan
    depth[cell_at(g, 4.5, 4.5)] = np.nan
    depth[cell_at(g, 5.5, 4.5)] = 0.2
    table = ex.exposure_by_feature(inc, depth_map(g, depth), family=FAMILY, thresholds=(0.1,), covers=(0.0,))
    first, second = table.iloc[0], table.iloc[1]
    assert first["status"] == "unknown" and not first["exposed"] and np.isnan(first["max_depth_m"])
    assert first["valid_measure"] == 0 and first["missing_measure"] == pytest.approx(0.64)
    assert second["status"] == "exposed" and second["max_depth_m"] == pytest.approx(0.2)
    assert second["missing_measure"] == pytest.approx(0.9 * 0.8)
    dry = ex.exposure_by_feature(inc, depth_map(g), family=FAMILY, thresholds=(0.1,), covers=(0.0,))
    assert set(dry["status"]) == {"not_exposed"}


def test_only_the_coupled_family_and_the_pinned_grid_are_read():
    inc, clipped, g = incidence_of([shapely.box(1, 1, 3, 3)])
    with pytest.raises(ValueError, match="coupled family"):
        ex.exposure_by_feature(inc, depth_map(g), family="triton_only")
    shifted = grid(x0=1.5)
    with pytest.raises(ValueError, match="grid"):
        ex.exposure_by_feature(inc, depth_map(shifted), family=FAMILY)
    ex.verify_pin(inc, clipped, g)
    with pytest.raises(ValueError, match="pinned"):
        ex.verify_pin(inc, clipped, shifted)
    other = ex.clip_to_study(layer([shapely.box(1, 1, 3, 3.5)]), STUDY, id_column="oid")
    with pytest.raises(ValueError, match="pinned"):
        ex.verify_pin(inc, other, g)


def test_layer_loading_refuses_a_sha256_or_crs_mismatch(tmp_path):
    path = tmp_path / "layer.gpkg"
    layer([shapely.box(1, 1, 2, 2)]).to_file(path, driver="GPKG")
    digest = ex.file_digest(path)
    loaded = ex.load_layer(path, digest, CRS)
    assert str(loaded.crs) == CRS and loaded.attrs["sha256"] == digest
    declared = loaded.attrs["declared_service_transformation"]
    assert declared["from_crs"] == "EPSG:3857" and declared["pipeline_name"]
    assert loaded.attrs["applied_transformation"] is None
    with pytest.raises(ValueError, match="sha256"):
        ex.load_layer(path, "0" * 64, CRS)
    with pytest.raises(ValueError, match="stored CRS"):
        ex.load_layer(path, digest, "EPSG:26918")


def test_a_known_point_round_trips_3857_to_32147():
    mx, my = ex.reproject_xy(-76.2859, 36.8508, "EPSG:4326", "EPSG:3857")
    sx, sy = ex.reproject_xy(mx, my, "EPSG:3857", CRS)
    bx, by = ex.reproject_xy(sx, sy, CRS, "EPSG:3857")
    assert all(isinstance(value, float) for value in (mx, my, sx, sy, bx, by))
    assert (bx, by) == pytest.approx((mx, my), abs=1e-4, rel=0)
    assert 3.69e6 < sx < 3.72e6 and 1.05e6 < sy < 1.07e6
    zero_dim = ex.reproject_xy(np.array(mx), np.array(my), "EPSG:3857", CRS)
    assert zero_dim == pytest.approx((sx, sy), abs=1e-9, rel=0)
    xs, ys = ex.reproject_xy(np.array([mx]), np.array([my]), "EPSG:3857", CRS)
    np.testing.assert_allclose(xs, [sx], rtol=0, atol=1e-9)
    np.testing.assert_allclose(ys, [sy], rtol=0, atol=1e-9)


def test_manifest_operation_is_the_pipeline_applied_by_loader(tmp_path):
    import pyproj

    path = tmp_path / "served.gpkg"
    served = geopandas.GeoDataFrame(
        geometry=[shapely.box(-76.29, 36.85, -76.28, 36.86)], crs="EPSG:4326"
    )
    served.to_file(path, driver="GPKG")
    loaded = ex.load_layer(path, ex.file_digest(path), "EPSG:4326")
    record = loaded.attrs["applied_transformation"]
    pipeline = pyproj.Transformer.from_pipeline(record["pipeline_definition"])
    expected = shapely.transform(served.geometry.iloc[0], pipeline.transform, interleaved=False)
    assert loaded.geometry.iloc[0].equals_exact(expected, tolerance=1e-9)
    assert record["pipeline_name"] != "unavailable until proj_trans is called"
    reference = ex.transformation_record("EPSG:3857", CRS)
    p = pyproj.Transformer.from_pipeline(reference["pipeline_definition"])
    mx, my = ex.reproject_xy(*reference["reference_lonlat"], "EPSG:4326", "EPSG:3857")
    assert p.transform(mx, my) == pytest.approx(ex.reproject_xy(mx, my, "EPSG:3857", CRS), abs=1e-9, rel=0)


def test_more_than_65535_features_keep_unique_int64_ids():
    n = 70_000
    xs, ys = np.arange(n) % 1000, np.arange(n) // 1000
    ids = np.arange(n, dtype=np.int64) + 3_000_000_000
    clipped = ex.clip_to_study(layer(list(shapely.box(xs, ys, xs + 0.5, ys + 0.5)), ids), shapely.box(-1, -1, 2000, 2000), id_column="oid")
    assert clipped["feature_id"].dtype == np.int64 and clipped["feature_id"].is_unique
    assert clipped["feature_id"].max() == ids.max()


def test_a_line_along_a_cell_boundary_is_not_double_counted():
    inc, _, _ = incidence_of([shapely.LineString([(2, 1.5), (2, 6.5)]), shapely.LineString([(0.5, 3.0), (8.5, 3.0)])])
    for feature_id, length in ((0, 5.0), (1, 8.0)):
        part = inc.table[inc.table["feature_id"] == feature_id]
        assert part["weight"].sum() == pytest.approx(length, rel=1e-12)
        assert not part.duplicated(["cell_i", "cell_j"]).any()
    assert inc.table[inc.table["feature_id"] == 0]["cell_j"].nunique() == 1  # one side of the shared edge only


def test_a_line_has_no_centroid_rule_and_is_exposed_by_covered_length():
    inc, _, g = incidence_of([shapely.LineString([(0.5, 5.5), (8.5, 5.5)])])
    with pytest.raises(ValueError, match="no centre"):
        ex.exposure_by_feature(inc, depth_map(g), family=FAMILY, covers=("centre",))
    depth = np.zeros(g.shape)
    depth[cell_at(g, 0.5, 5.5)[0], 2:5] = 0.4  # three wet cells under the line
    table = ex.exposure_by_feature(inc, depth_map(g, depth), family=FAMILY, thresholds=(0.3,), covers=(0.0,))
    assert table["exposed_measure"].iloc[0] == pytest.approx(3.0)
    assert table["exposed_measure"].iloc[0] / table["measure_clipped"].iloc[0] == pytest.approx(3.0 / 8.0)


def test_supersampled_rasterization_agrees_with_exact_weights_on_a_10m_footprint():
    g = grid(n=8, d=3.5, x0=1.75)
    polygon = shapely.Polygon([(4.1, 3.7), (14.0, 5.2), (13.1, 13.4), (5.0, 12.2)])
    clipped = ex.clip_to_study(layer([polygon]), shapely.box(0, 0, 28, 28), id_column="oid")
    inc = ex.build_incidence(clipped, g)
    n = 400
    sub = (np.arange(n) + 0.5) / n
    xs, ys = np.meshgrid(sub * 28, sub * 28)
    inside = shapely.contains_xy(polygon, xs, ys)
    cell_j = np.floor(xs[inside] / 3.5).astype(int)
    cell_i = np.floor((28 - ys[inside]) / 3.5).astype(int)
    approx = pd.Series(1.0, index=pd.MultiIndex.from_arrays([cell_i, cell_j])).groupby(level=[0, 1]).sum() * (28 / n) ** 2
    exact = inc.table.set_index(["cell_i", "cell_j"])["weight"]
    joined = pd.concat([exact, approx], axis=1, keys=["exact", "approx"]).fillna(0.0)
    assert np.abs(joined["exact"] - joined["approx"]).max() < 0.05  # square meters, 0.4% of a cell
    assert joined["exact"].sum() == pytest.approx(polygon.area, rel=1e-9)


POLYGON_LAYER = [shapely.box(1.3, 1.3, 4.6, 3.9), shapely.box(3.2, 3.1, 6.2, 7.7), shapely.box(7.0, 7.0, 9.4, 9.1)]
LINE_LAYER = [shapely.LineString([(0.5, 8.5), (9.5, 1.5)]), shapely.LineString([(0.5, 9.5), (9.5, 9.5)])]


@pytest.mark.parametrize("geoms", [POLYGON_LAYER, LINE_LAYER], ids=["polygons", "lines"])
def test_sparse_result_equals_a_brute_force_loop(geoms):
    inc, _, g = incidence_of(geoms)
    rng = np.random.default_rng(1)
    depth = rng.uniform(0, 0.5, g.shape)
    depth[rng.random(g.shape) < 0.1] = np.nan
    table = ex.exposure_by_feature(inc, depth_map(g, depth), family=FAMILY, thresholds=(0.25,), covers=(0.0,))
    for k, feature_id in enumerate(inc.features["feature_id"]):
        part = inc.table[inc.table["feature_id"] == feature_id]
        values = depth[part["cell_i"].to_numpy(), part["cell_j"].to_numpy()]
        weights = part["weight"].to_numpy()
        hit = np.isfinite(values) & (values >= 0.25)
        assert table["exposed"].iloc[k] == hit.any()
        assert table["exposed_measure"].iloc[k] == pytest.approx(weights[hit].sum())
        assert table["valid_measure"].iloc[k] == pytest.approx(weights[np.isfinite(values)].sum())
        expected_max = values[np.isfinite(values)].max() if np.isfinite(values).any() else np.nan
        assert np.array_equal([table["max_depth_m"].iloc[k]], [expected_max], equal_nan=True)


def test_max_depth_rule_equals_any_cell_rule_and_thresholds_and_covers_are_monotone():
    inc, _, g = incidence_of(
        [shapely.box(1.3, 1.3, 4.6, 3.9), shapely.box(3.2, 3.1, 6.2, 7.7), shapely.box(7.2, 7.3, 7.6, 7.9)]
    )
    depth = np.random.default_rng(3).uniform(0, 0.4, g.shape)
    table = ex.exposure_by_feature(inc, depth_map(g, depth), family=FAMILY, thresholds=(0.01, 0.1, 0.3))
    assert ((table["max_depth_m"] >= table["threshold_m"]) == table["exposed"]).all()
    count = table.groupby(["threshold_m", "cover"])["exposed"].sum().unstack("cover").sort_index()
    assert (count["f_min=0.5"] <= count["f_min=0"]).all() and (count["centre"] <= count["f_min=0"]).all()
    assert (np.diff(count["f_min=0"].to_numpy()) <= 0).all()
    weighted = table[table["cover"] == "f_min=0"].groupby("threshold_m")["exposed_measure"].sum().sort_index()
    assert (np.diff(weighted.to_numpy()) <= 1e-12).all()


def test_centre_in_polygon_never_exceeds_all_touched_for_a_small_building():
    inc, _, g = incidence_of([shapely.box(3.9, 3.9, 4.1, 4.1)])  # touches four cells, no cell centre inside
    depth = np.zeros(g.shape)
    depth[cell_at(g, 3.5, 3.5)] = 1.0
    by_cover = ex.exposure_by_feature(inc, depth_map(g, depth), family=FAMILY, thresholds=(0.5,)).set_index("cover")["exposed"]
    assert by_cover["f_min=0"] and not by_cover["centre"] and not by_cover["f_min=0.5"]


def test_centre_outside_weight_share_matches_a_hand_count():
    inc, _, _ = incidence_of([shapely.box(2.0, 2.0, 4.5, 3.0)])  # cells x [2,3] and [3,4] full, [4,5] half
    share = ex.centre_outside_weight_share(inc, shapely.box(0, 0, 4.2, 10))  # centres 2.5 and 3.5 in, 4.5 out
    assert share[0] == pytest.approx(0.5 / 2.5)


def test_shares_are_ratios_of_sums_within_unit_interval_and_classes_sum_to_the_total():
    inc, _, g = incidence_of([shapely.box(1.1, 1.1, 1.9, 1.9), shapely.box(2, 2, 8, 8), shapely.box(4.1, 8.1, 4.9, 8.9)])
    depth = np.zeros(g.shape)
    depth[cell_at(g, 5.5, 5.5)] = 0.5
    depth[cell_at(g, 4.5, 8.5)] = np.nan
    table = ex.exposure_by_feature(inc, depth_map(g, depth), family=FAMILY, thresholds=(0.1,), covers=(0.0,))
    unit = ex.aggregate(table, pd.Series(["a"] * 3, index=inc.features["feature_id"])).iloc[0]
    assert unit["n_exposed"] + unit["n_not_exposed"] + unit["n_unknown"] == unit["n_features"] == 3
    assert (unit["n_exposed"], unit["n_unknown"]) == (1, 1)
    total = 0.64 + 36.0 + 0.64
    assert unit["share_any_cell"] == pytest.approx(36.0 / total)
    assert unit["share_any_cell"] != pytest.approx(table["exposed"].mean())  # a mean of per-feature flags is a different number
    assert unit["share_weighted"] == pytest.approx(1.0 / total)
    assert unit["valid_share"] == pytest.approx(1 - 0.64 / total)  # the third feature's only cell is NaN
    shares = unit[["share_any_cell", "share_weighted", "valid_share"]].astype(float)
    assert shares.min() >= 0 and shares.max() <= 1


def test_unit_splitting_conserves_measure_and_small_units_are_not_interpreted():
    g = grid()
    clipped = ex.clip_to_study(layer([shapely.box(1, 1, 7, 3)]), STUDY, id_column="oid")
    units = geopandas.GeoDataFrame(
        {"unit": ["west", "east", "sliver"]},
        geometry=[shapely.box(0, 0, 4, 10), shapely.box(4, 0, 10, 10), shapely.box(100, 100, 101, 101)],
        crs=CRS,
    )
    pieces = ex.split_by_units(clipped, units, "unit")
    assert pieces["measure_clipped"].sum() == pytest.approx(clipped["measure_clipped"].sum(), rel=1e-9)
    assert pieces.set_index("unit")["measure_clipped"].to_dict() == pytest.approx({"west": 6.0, "east": 6.0})
    assert pieces.attrs["unassigned_measure"] == pytest.approx(0.0, abs=1e-9)
    assert (pieces["measure_full"] == 12.0).all()
    assert ex.largest_overlap_units(clipped, units, "unit").to_dict() == {0: "west"}  # a tie goes to the first
    inc = ex.build_incidence(pieces, g)
    table = ex.exposure_by_feature(inc, depth_map(g), family=FAMILY, thresholds=(0.1,), covers=(0.0,))
    labels = pd.Series(pieces["unit"].to_numpy(), index=pieces["feature_id"])
    out = ex.aggregate(table, labels, unit_clipped_area_m2={"west": 6.0, "east": 6.0}, min_unit_area_m2=10.0)
    assert not out["interpret"].any() and out["n_features"].tolist() == [1, 1]
    assert out["equivalent_count"].sum() == pytest.approx(1.0)


def test_partition_and_largest_overlap_are_distinct_and_keep_unassigned_measure():
    clipped = ex.clip_to_study(layer([shapely.box(0, 0, 10, 1)]), STUDY)
    units = geopandas.GeoDataFrame(
        {"unit": ["first", "largest"]},
        geometry=[shapely.box(0, 0, 5, 1), shapely.box(1, 0, 8, 1)],
        crs=CRS,
    )
    pieces = ex.split_by_units(clipped, units, "unit")
    assert pieces.set_index("unit")["measure_clipped"].to_dict() == pytest.approx({"first": 5, "largest": 3})
    assert pieces.attrs["unassigned_measure"] == pytest.approx(2.0)
    assert ex.largest_overlap_units(clipped, units, "unit").to_dict() == {0: "largest"}


def test_thin_partition_conserves_each_cells_measure_at_projected_coordinates():
    x0, y0 = 3696703.8336, 1061756.4668
    g = grid(n=20, d=3.5, x0=x0 + 1.75, y0=y0 - 1.75)
    origin = (x0 + 30, y0 - 30)
    sliver = shapely.affinity.rotate(
        shapely.box(origin[0], origin[1], origin[0] + 0.0003, origin[1] + 17),
        28, origin=origin,
    )
    study = shapely.box(*g.bounds)
    clipped = ex.clip_to_study(layer([sliver]), study)
    minx, _, maxx, _ = sliver.bounds
    cut = minx + 0.4 * (maxx - minx)
    units = geopandas.GeoDataFrame(
        {"unit": ["west", "east"]},
        geometry=[shapely.box(g.bounds[0], g.bounds[1], cut, g.bounds[3]),
                  shapely.box(cut, g.bounds[1], g.bounds[2], g.bounds[3])],
        crs=CRS,
    )
    parts = ex.split_by_units(clipped, units, "unit")
    assert len(parts) == 2
    assert parts["measure_clipped"].sum() == pytest.approx(clipped["measure_clipped"].iloc[0], rel=1e-9, abs=0)
    assert parts.attrs["unassigned_measure"] == pytest.approx(0.0, abs=1e-12)
    unsplit = ex.build_incidence(clipped, g).table.groupby(["cell_i", "cell_j"])["weight"].sum()
    split = ex.build_incidence(parts.iloc[::-1], g).table.groupby(["cell_i", "cell_j"])["weight"].sum()
    pd.testing.assert_index_equal(split.index, unsplit.index)
    np.testing.assert_allclose(split.to_numpy(), unsplit.to_numpy(), rtol=1e-9, atol=1e-13)


def test_member_against_itself_is_zero_and_event_order_is_enforced():
    inc, _, g = incidence_of([shapely.box(1.1, 1.1, 3.9, 3.9), shapely.box(5, 5, 7, 7)])
    base = np.random.default_rng(5).uniform(0, 0.4, (4, *g.shape))
    other = base.copy()
    other[2] = 0.0
    stacks = {name: depth_stack(g, stack) for name, stack in {"full": base, "member": other, "copy": base}.items()}
    ids = {name: list("abcd") for name in stacks}
    totals = ex.member_event_exposure(inc, stacks, ids, full="full", family=FAMILY, thresholds=(0.1,), covers=(0.0,))
    assert (totals[totals["member"].isin(["full", "copy"])]["equivalent_count_diff"] == 0).all()
    member = totals[totals["member"] == "member"].set_index("event_position")
    assert member.loc[[0, 1, 3], "n_exposed_diff"].eq(0).all() and member.loc[2, "n_exposed_diff"] < 0
    with pytest.raises(ValueError, match="event order"):
        ex.member_event_exposure(inc, stacks, {**ids, "member": list("bacd")}, full="full", family=FAMILY)


def test_event_totals_equal_the_sum_of_the_per_feature_tables():
    inc, _, g = incidence_of(
        POLYGON_LAYER
    )
    stack = np.random.default_rng(8).uniform(0, 0.5, (3, *g.shape))
    totals = ex.event_exposure(inc, depth_stack(g, stack), family=FAMILY, thresholds=(0.2,), covers=(0.0,))
    for event in range(3):
        single = ex.exposure_by_feature(inc, depth_map(g, stack[event]), family=FAMILY, thresholds=(0.2,), covers=(0.0,))
        row = totals[totals["event_position"] == event].iloc[0]
        assert row["n_exposed"] == single["exposed"].sum()
        assert row["equivalent_count"] == pytest.approx(single["equivalent_weight"].sum())
        assert row["exposed_measure"] == pytest.approx(single["exposed_measure"].sum())
    grouped = ex.event_exposure(
        inc, depth_stack(g, stack), family=FAMILY, thresholds=(0.2,), covers=(0.0,), groups=["u", "u", "v"]
    )
    assert grouped.groupby("event_position")["n_features"].sum().eq(3).all()


def test_return_period_totals_give_intervals_only_at_ci_targets():
    inc, _, g = incidence_of([shapely.box(1.1, 1.1, 3.9, 3.9), shapely.box(5, 5, 7, 7)])
    n_events = 8
    full = np.random.default_rng(2).uniform(0, 0.6, (n_events, *g.shape))
    stacks = {"full": depth_stack(g, full), "member": depth_stack(g, full * 0.5)}
    ids = {"full": [f"e{k}" for k in range(n_events)]}
    ids["member"] = ids["full"]
    totals = ex.member_event_exposure(inc, stacks, ids, full="full", family=FAMILY, thresholds=(0.1,), covers=(0.0,))
    events = pd.DataFrame({"event_id": ids["full"], "year": [2001, 2001, 2002, 2003, 2003, 2004, 2005, 2005]})
    record = EventRecord("pair", (2001, 2002, 2003, 2004, 2005), events)
    freq = ex.event_totals_frequency(totals, record, full="full", seed=42, n_samples=30, ci_alpha=0.1)
    assert set(freq["kind"]) == {"member", "minus full"}
    at_ci = freq["return_period_years"].isin(ex.CI_TARGETS)
    assert freq[at_ci]["interval"].eq(ex.PAIRED_BOOTSTRAP).all() and freq[at_ci][["lower", "upper"]].notna().all().all()
    assert freq[~at_ci]["interval"].eq(ex.POINT_ONLY).all() and freq[~at_ci][["lower", "upper"]].isna().all().all()
    contrast = freq[(freq["kind"] == "minus full") & (freq["member"] == "member")]
    assert (contrast["point"] <= 1e-9).all()  # the member is shallower than full at every event


@pytest.mark.parametrize("defect", ["duplicate", "missing", "wrong_id", "duplicate_record_id"])
def test_frequency_refuses_ambiguous_or_incomplete_event_keys(defect):
    inc, _, g = incidence_of([shapely.box(1, 1, 3, 3)])
    stack = depth_stack(g, np.ones((4, *g.shape)))
    ids = list("abcd")
    totals = ex.member_event_exposure(
        inc, {"full": stack, "m": stack}, {"full": ids, "m": ids},
        full="full", family=FAMILY, thresholds=(0.1, 0.3), covers=(0.0,),
    )
    events = pd.DataFrame({"event_id": ids, "year": [2001, 2002, 2003, 2004]})
    if defect == "duplicate":
        totals = pd.concat([totals, totals.iloc[[0]]], ignore_index=True)
    elif defect == "missing":
        totals = totals.iloc[1:]
    elif defect == "wrong_id":
        totals.loc[0, "event_id"] = "b"
    else:
        events.loc[0, "event_id"] = "b"
    record = EventRecord("pair", (2001, 2002, 2003, 2004), events)
    with pytest.raises(ValueError):
        ex.event_totals_frequency(totals, record, full="full", n_samples=2)


def test_line_defaults_apply_to_member_events_and_outer_south_edge():
    inc, _, g = incidence_of([shapely.LineString([(1, 0), (9, 0)])])
    assert inc.table["cell_i"].eq(9).all()
    assert inc.table["weight"].sum() == pytest.approx(8.0)
    stack = depth_stack(g, np.ones((2, *g.shape)))
    totals = ex.member_event_exposure(
        inc, {"full": stack}, {"full": ["e1", "e2"]}, full="full", family=FAMILY,
    )
    assert set(totals["cover"]) == {"f_min=0", "f_min=0.5"}
    assert totals["exposed_measure"].eq(8.0).all()
    with pytest.raises(ValueError, match="polygons only"):
        ex.event_exposure(inc, stack, family=FAMILY, covers=("centre",))


def test_manifest_carries_grid_pins_licence_and_counts_but_no_feature_geometry():
    g = grid()
    clipped = ex.clip_to_study(layer([shapely.box(1, 1, 2, 2)]), STUDY, id_column="oid")
    entry = ex.layer_manifest_entry(
        {"url": "https://x/MapServer/0", "gpkg_sha256": "ab", "pages_sha256": ["cd"], "retrieved_utc": "t"},
        clipped,
        product_date="2026-08-11",
    )
    manifest = ex.build_manifest({"footprints": entry}, g, "ffd6", retrieved_utc="2026-12-08")
    assert manifest["grid"]["digest"] == g.digest and manifest["study_polygon_sha256"] == "ffd6"
    assert entry["service_layer_id"] == "0" and entry["n_zero_measure_dropped"] == 0
    assert "CC0 1.0" in manifest["licence_statement"] and manifest["uncertainty_notes"]
    assert "POLYGON" not in str(manifest)
    assert manifest["layers"]["footprints"]["retrieved_utc"] == "t"
