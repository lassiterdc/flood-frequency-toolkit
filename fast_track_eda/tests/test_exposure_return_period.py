"""First-reached targets per feature and flood area per census unit on one cellwise definition, for any depth edges (DR-7).

Every number below is read off a fixture grid by hand: cells P, Q and R carry the depths of the table in ``_stack``.
"""

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.text import Text
from shapely.geometry import LineString, box

from fast_track_eda import exposure_layers as ex
from fast_track_eda import figures_exposure as fx

from .test_exposure_layers import STUDY, grid, incidence_of, layer
from .test_figures_exposure import GRID as MAP_GRID
from .test_figures_exposure import OUTLINE as MAP_OUTLINE
from .test_figures_exposure import _spatial

geopandas = pytest.importorskip("geopandas")

TARGETS = (1.0, 2.0, 5.0, 10.0)
EDGES_3 = (0.01, 0.1, 0.3)
EDGES_5 = (0.01, 0.1, 0.3, 0.45, 0.6)
NAN = np.nan
# cell (row, column) of the 10 x 10 unit grid
P, Q, R, W = (2, 2), (2, 5), (2, 3), (6, 6)


def _stack(g):
    """X-year depths (target, y, x): P deepens 0.05 -> 0.5, Q first floods at 5 years, R is 0.05 at 5 years, W is NaN."""
    depth = np.zeros((len(TARGETS), *g.shape))
    for position, (p, q, r) in enumerate([(0.05, 0.0, 0.0), (0.2, 0.0, 0.0), (0.4, 0.15, 0.05), (0.5, 0.35, 0.05)]):
        depth[position][P], depth[position][Q], depth[position][R] = p, q, r
    depth[:, W[0], W[1]] = NAN
    return xr.DataArray(depth, dims=("target", "y", "x"), coords={"target": list(TARGETS), "y": g.y, "x": g.x})


def _cell(g, cell):
    return box(g.x[cell[1]] - 0.5, g.y[cell[0]] - 0.5, g.x[cell[1]] + 0.5, g.y[cell[0]] + 0.5)


def _features():
    g = grid()
    a = _cell(g, P).buffer(-0.2)  # inside cell P
    b = box(g.x[Q[1]] - 0.3, g.y[Q[0]] - 0.3, g.x[Q[1]] + 0.3, g.y[Q[0]] + 0.3)  # inside cell Q
    c = _cell(g, (8, 1)).buffer(-0.2)  # a dry cell
    d = box(g.x[W[1]] - 0.2, g.y[W[0]] - 0.2, g.x[W[1]] + 0.2, g.y[W[0]] + 0.2)  # only a NaN cell
    e = LineString([(g.x[Q[1]] - 0.3, g.y[Q[0]]), (g.x[Q[1]] + 0.3, g.y[Q[0]])])  # a line also reads cells
    return g, incidence_of([a, b, c, d])[0], a, b, c, d, e


def _first(edges, **kw):
    g, incidence, *_ = _features()
    return ex.feature_first_target(incidence, _stack(g), TARGETS, edges, **kw)


def test_first_target_with_three_edges_is_the_smallest_target_whose_cellwise_depth_reaches_each_edge():
    codes = _first(EDGES_3)
    never = len(TARGETS)
    # features a, b, c, d in order; columns are the edges 0.01, 0.1, 0.3
    assert codes.to_numpy().tolist() == [[0, 1, 2], [2, 2, 3], [never] * 3, [never] * 3]
    assert list(codes.columns) == list(EDGES_3)


def test_first_target_with_five_edges_adds_two_ranges_and_changes_no_other_column():
    codes = _first(EDGES_5)
    never = len(TARGETS)
    assert codes.to_numpy().tolist() == [[0, 1, 2, 3, never], [2, 2, 3, never, never], [never] * 5, [never] * 5]
    assert codes.iloc[:, :3].equals(_first(EDGES_3))


def test_first_target_uses_any_covered_cell_not_the_feature_mean_and_ignores_nan_cells():
    g = grid()
    wide = box(g.x[P[1]] - 0.4, g.y[P[0]] - 0.4, g.x[Q[1]] + 0.4, g.y[Q[0]] + 0.4)  # P, R and Q, mostly dry
    incidence, *_ = incidence_of([wide, _features()[5]], g)
    codes = ex.feature_first_target(incidence, _stack(g), TARGETS, EDGES_3)
    assert codes.to_numpy().tolist()[0] == [0, 1, 2]  # P decides it, though the box is two thirds dry
    assert codes.to_numpy().tolist()[1] == [len(TARGETS)] * 3  # a NaN cell reaches nothing


def test_first_target_reads_targets_in_ascending_order_whatever_order_they_are_given():
    g, incidence, *_ = _features()
    shuffled = ex.feature_first_target(incidence, _stack(g), (10, 1, 5, 2), EDGES_3)
    assert shuffled.equals(_first(EDGES_3))
    assert ex.first_target_labels((10, 1, 5, 2)) == ("1-year", "2-year", "5-year", "10-year", ex.NOT_REACHED)


def test_first_target_of_a_line_reads_the_cells_it_crosses():
    g = grid()
    incidence, *_ = incidence_of([_features()[6]], g)
    assert ex.feature_first_target(incidence, _stack(g), TARGETS, EDGES_3).to_numpy().tolist() == [[2, 2, 3]]


@pytest.mark.parametrize("edges", [(), (0.1, 0.1), (0.3, 0.1), (0.01, NAN), ((0.1, 0.2),)])
def test_depth_edges_must_be_one_or_more_strictly_increasing_depths(edges):
    g, incidence, *_ = _features()
    with pytest.raises(ValueError, match="depth_edges"):
        ex.feature_first_target(incidence, _stack(g), TARGETS, edges)
    with pytest.raises(ValueError, match="depth_edges"):
        ex.unit_flood_area(incidence, _stack(g), TARGETS, edges)


def test_one_edge_is_a_valid_range_set_and_a_target_the_maps_lack_is_refused():
    g, incidence, *_ = _features()
    assert ex.feature_first_target(incidence, _stack(g), TARGETS, (0.1,)).to_numpy().ravel().tolist() == [1, 2, 4, 4]
    with pytest.raises(ValueError, match="not among"):
        ex.feature_first_target(incidence, _stack(g), (1, 3), EDGES_3)


def _units(g):
    u1 = box(g.x[P[1]] - 0.5, g.y[P[0]] - 0.5, g.x[R[1]] + 0.5, g.y[P[0]] + 0.5)  # cells P and R, area 2
    u2 = box(g.x[W[1]] - 0.5, g.y[W[0]] - 0.5, g.x[W[1]] + 0.5, g.y[W[0]] + 0.5)  # the NaN cell
    u3 = _cell(g, Q).buffer(-0.1)  # inside Q, area 0.64
    return [u1, u2, u3]


def _area(edges):
    g = grid()
    incidence, *_ = incidence_of(_units(g), g)
    return ex.unit_flood_area(incidence, _stack(g), TARGETS, edges)


def _value(frame, unit, target, lower):
    row = frame[(frame.feature_id == unit) & (frame.target == target) & np.isclose(frame.depth_lower_m, lower)]
    (area,) = row.area_m2
    return area


def test_unit_flood_area_with_three_edges_is_the_clipped_area_of_the_cells_in_each_range():
    area = _area(EDGES_3)
    assert len(area) == 3 * len(TARGETS) * len(EDGES_3)
    assert _value(area, 0, 5.0, 0.3) == pytest.approx(1.0)  # P at 0.4
    assert _value(area, 0, 5.0, 0.01) == pytest.approx(1.0)  # R at 0.05, P is above this range
    assert _value(area, 0, 1.0, 0.01) == pytest.approx(1.0)  # P at 0.05
    assert _value(area, 0, 1.0, 0.1) == 0
    assert _value(area, 2, 10.0, 0.3) == pytest.approx(0.64)  # Q at 0.35, clipped to the unit
    assert _value(area, 2, 2.0, 0.01) == 0
    assert (area.loc[area.feature_id == 1, "area_m2"] == 0).all()  # a NaN cell lies in no range


def test_unit_flood_area_with_five_edges_splits_the_last_range_and_keeps_the_others():
    five, three = _area(EDGES_5), _area(EDGES_3)
    assert _value(five, 0, 10.0, 0.45) == pytest.approx(1.0)  # P at 0.5
    assert _value(five, 0, 10.0, 0.3) == 0
    assert _value(three, 0, 10.0, 0.3) == pytest.approx(1.0)
    for lower in EDGES_3[:2]:
        for target in TARGETS:
            assert _value(five, 0, target, lower) == _value(three, 0, target, lower)
    assert five.loc[np.isposinf(five.depth_upper_m), "depth_lower_m"].unique().tolist() == [0.6]


def test_the_ranges_of_a_target_never_overlap_nor_exceed_the_unit():
    area = _area(EDGES_5)
    total = area.groupby(["feature_id", "target"])["area_m2"].sum()
    incidence, *_ = incidence_of(_units(grid()), grid())
    clipped = incidence.features.set_index("feature_id")["measure_clipped"]
    assert (total.to_numpy() <= clipped.reindex(total.index.get_level_values(0)).to_numpy() + 1e-9).all()


def test_a_flood_area_needs_polygons():
    g = grid()
    incidence, *_ = incidence_of([_features()[6]], g)
    with pytest.raises(ValueError, match="polygon"):
        ex.unit_flood_area(incidence, _stack(g), TARGETS, EDGES_3)


# --- the figures follow any edge count --------------------------------------------------------------------------


def _texts(figure):
    FigureCanvasAgg(figure).draw()
    return {t.get_text() for t in figure.findobj(Text) if t.get_visible()}


def test_depth_colors_keep_the_default_for_three_edges_and_give_k_plus_one_distinct_colors_otherwise():
    assert fx.depth_colors(4) is fx.DEPTH_COLORS
    for n in (2, 3, 5, 6, 9):
        assert len(set(fx.depth_colors(n))) == n


@pytest.mark.parametrize("edges", [EDGES_3, EDGES_5])
def test_depth_class_map_draws_k_plus_one_classes(edges):
    n = len(edges) + 1
    result = _spatial()
    reference = np.array([[[0, n - 1, -1], [n // 2, 1, -1]]])
    figure = fx.depth_class_map(
        MAP_GRID,
        _replace(result, reference, np.clip(reference + 1, 0, n - 1)),
        2.0,
        outline=MAP_OUTLINE,
        study_area=np.array([[True, True, False], [True, True, True]]),
        depth_edges=edges,
    )
    assert f"≥ {edges[-1]:g} m" in _texts(figure)


def _replace(result, reference, member):
    from dataclasses import replace

    return replace(result, reference_class=reference, member_class=member)


def _feature_world(edges):
    """Three polygons and a line on the map grid, and a first-target frame per representation."""
    features = geopandas.GeoDataFrame(
        {"feature_id": [10, 11, 12, 13]},
        geometry=[box(0, 0, 1, 1), box(2, 1, 3, 2), box(3, 2, 4, 3.5), LineString([(0, 3), (4, 0.5)])],
        crs="EPSG:32147",
    ).set_index("feature_id", drop=False)
    never = len(TARGETS)
    k = len(edges)

    def frame(rows):
        return pd.DataFrame([[min(c, never) for c in row[:k]] + [never] * (k - len(row)) for row in rows], index=features.index, columns=edges)

    return features, {
        "tritonswmm": frame([[0, 1, 2, 3, 3], [2, 2, 3, 3, 3], [never] * 5, [1, 2, 3, 3, 3]]),
        "triton": frame([[1, 2, 3, 3, 3], [2, 3, 3, 3, 3], [never] * 5, [0, 1, 2, 3, 3]]),
        "swmm": frame([[0, 0, 1, 2, 3], [never] * 5, [never] * 5, [2, 2, 2, 3, 3]]),
    }


@pytest.mark.parametrize("edges", [EDGES_3, EDGES_5])
@pytest.mark.parametrize("index", [0, 2])
def test_feature_maps_draw_for_any_edge_count_and_name_what_is_unflooded(edges, index):
    features, frames = _feature_world(edges)
    change = fx.feature_class_change_map(
        MAP_GRID, features, frames, "tritonswmm", TARGETS, edges, index, layer="Roads", outline=MAP_OUTLINE
    )
    texts = _texts(change)
    assert "Floods under no representation" in texts and "No change" in texts
    first = fx.feature_first_target_map(
        MAP_GRID, features, frames["swmm"], TARGETS, edges, index, member="swmm", layer="Roads", outline=MAP_OUTLINE
    )
    assert ex.NOT_REACHED in _texts(first)


def test_a_depth_range_the_edges_do_not_have_is_refused():
    features, frames = _feature_world(EDGES_3)
    with pytest.raises(ValueError, match="range_index"):
        fx.feature_first_target_map(
            MAP_GRID, features, frames["swmm"], TARGETS, EDGES_3, 3, member="swmm", layer="Roads", outline=MAP_OUTLINE
        )


def test_the_class_change_map_draws_one_panel_per_other_representation_and_needs_a_reference():
    features, frames = _feature_world(EDGES_3)
    figure = fx.feature_class_change_map(
        MAP_GRID, features, frames, "tritonswmm", TARGETS, EDGES_3, 0, layer="Roads", outline=MAP_OUTLINE
    )
    assert sum(ax.get_aspect() == 1.0 for ax in figure.axes) == 2
    with pytest.raises(ValueError, match="reference"):
        fx.feature_class_change_map(
            MAP_GRID, features, {"swmm": frames["swmm"]}, "tritonswmm", TARGETS, EDGES_3, 0, layer="Roads", outline=MAP_OUTLINE
        )


@pytest.mark.parametrize("edges", [EDGES_3, EDGES_5])
def test_unit_flood_area_map_draws_one_panel_per_target_for_any_edge_count(edges):
    units = geopandas.GeoDataFrame(
        {"id": [0, 1, 2]}, geometry=[box(-1, -1.5, 1, 4.5), box(1, -1.5, 3, 4.5), box(3, -1.5, 5, 4.5)], crs="EPSG:32147"
    )
    rows = [
        {"feature_id": u, "target": t, "depth_lower_m": lo, "depth_upper_m": hi, "area_m2": float(u + 1) * t}
        for u in (0, 1)  # unit 2 is absent: gray, not zero
        for t in TARGETS
        for lo, hi in zip(edges, (*edges[1:], np.inf), strict=True)
    ]
    figure = fx.unit_flood_area_map(
        MAP_GRID, units, pd.DataFrame(rows), TARGETS, edges, len(edges) - 1,
        layer="Census blocks", member="TRITON-SWMM", unit_column="id", outline=MAP_OUTLINE,
    )  # fmt: skip
    assert sum(ax.get_aspect() == 1.0 for ax in figure.axes) == len(TARGETS)
    assert any("Flooded area" in text for text in _texts(figure))


# --- boundaries, the cover rule and the one definition of both products ---------------------------------------------


def _one_cell(depths, targets):
    """One polygon of area 0.64 inside one cell, with the given depth per target in that cell and 0 elsewhere."""
    g = grid()
    incidence, *_ = incidence_of([_cell(g, P).buffer(-0.1)], g)
    stack = np.zeros((len(targets), *g.shape))
    for position, depth in enumerate(depths):
        stack[position][P] = depth
    xyear = xr.DataArray(stack, dims=("target", "y", "x"), coords={"target": list(targets), "y": g.y, "x": g.x})
    return incidence, xyear


@pytest.mark.parametrize(
    ("edges", "codes", "areas"),
    [
        # depth 0.1 at 1 year and 0.3 at 2 years, each exactly on an edge: a range includes its lower edge only
        ((0.1, 0.3), [[0, 1]], {(1.0, 0.1): 0.64, (1.0, 0.3): 0, (2.0, 0.1): 0, (2.0, 0.3): 0.64}),
        (
            (0.1, 0.2, 0.3, 0.45, 0.6),
            [[0, 1, 1, 2, 2]],
            {(1.0, 0.1): 0.64, (1.0, 0.2): 0, (2.0, 0.2): 0, (2.0, 0.3): 0.64, (2.0, 0.45): 0},
        ),
    ],
)
def test_a_depth_equal_to_an_edge_belongs_to_the_range_that_starts_there(edges, codes, areas):
    incidence, xyear = _one_cell((0.1, 0.3), (1.0, 2.0))
    assert ex.feature_first_target(incidence, xyear, (1.0, 2.0), edges).to_numpy().tolist() == codes
    flood = ex.unit_flood_area(incidence, xyear, (1.0, 2.0), edges)
    for (target, lower), expected in areas.items():
        assert _value(flood, 0, target, lower) == pytest.approx(expected)


def test_the_cover_rule_decides_which_cells_a_feature_reads():
    incidence, xyear = _one_cell((0.1,), (1.0,))  # the polygon covers 0.64 of a cell
    never = 1
    edges = (0.05, 0.1)
    assert ex.feature_first_target(incidence, xyear, (1.0,), edges, cover=0.9).to_numpy().tolist() == [[never] * 2]
    assert ex.feature_first_target(incidence, xyear, (1.0,), edges, cover=0.5).to_numpy().tolist() == [[0, 0]]
    assert ex.feature_first_target(incidence, xyear, (1.0,), edges).to_numpy().tolist() == [[0, 0]]  # every touched cell


@pytest.mark.parametrize("edges", [EDGES_3, EDGES_5])
def test_both_products_are_one_definition_of_a_cell_reaching_a_range(edges):
    g = grid()
    incidence, *_ = incidence_of(_units(g), g)
    xyear = _stack(g)
    first = ex.feature_first_target(incidence, xyear, TARGETS, edges)
    area = ex.unit_flood_area(incidence, xyear, TARGETS, edges)
    never = len(TARGETS)
    # The one definition: the first target at an edge is the smallest target at which the unit has area in that range
    # or any higher one (a cell at or above the edge), else not reached.
    above = area.pivot_table(index=["feature_id", "target"], columns="depth_lower_m", values="area_m2", aggfunc="sum")
    checked = 0
    for unit in first.index:
        for position, edge in enumerate(edges):
            reaching = [
                index
                for index, target in enumerate(TARGETS)
                if above.loc[(unit, target)].iloc[position:].sum() > 0
            ]
            assert first.loc[unit, edge] == (reaching[0] if reaching else never), (unit, edge)
            checked += bool(reaching)
    assert checked
    assert (first == never).to_numpy().any()
