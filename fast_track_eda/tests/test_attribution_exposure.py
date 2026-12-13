"""Block driver shares and the dominant driver of roads and buildings, read off a fixture grid by hand (DR-9)."""

import numpy as np
import pandas as pd
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.text import Text
from shapely.geometry import LineString, box

from fast_track_eda import attribution as attribution_module
from fast_track_eda import attribution_exposure as ae
from fast_track_eda import figures_attribution_exposure as fae

from .test_exposure_layers import grid, incidence_of
from .test_figures_exposure import GRID as MAP_GRID
from .test_figures_exposure import OUTLINE as MAP_OUTLINE

geopandas = pytest.importorskip("geopandas")
NAN = np.nan
A, B, C, D = (2, 2), (2, 3), (2, 4), (5, 5)  # cells (row, column); row 2 is y 7.5, column c is x c + 0.5


def _fractions(values):
    """(3, 10, 10) planes, NaN everywhere but the given cells: {cell: (pluvial, coastal, compound)}."""
    planes = np.full((3, 10, 10), NAN)
    for cell, triple in values.items():
        for i, value in enumerate(triple):
            planes[i][cell] = value
    return planes


def _row(x0, x1, row=2):
    """A box one cell high in a grid row, from x0 to x1."""
    y = 9.5 - row
    return box(x0, y - 0.5, x1, y + 0.5)


# --- block driver shares ---------------------------------------------------------------------------------------------

FRACTIONS = _fractions({A: (0.5, 0.3, 0.2), B: (0.9, 0.8, -0.3), D: (0.0, 0.0, 1.0)})
SPLIT_B = np.array([0.9, 0.8, 0.0]) / 1.7  # the negative compound fraction is clipped, the rest renormalized


def test_unit_shares_split_each_cell_by_its_clipped_fractions_and_sum_to_one_over_the_exposed_area():
    units = [_row(2.0, 4.0), _row(2.0, 5.0), box(5.0, 4.0, 6.0, 5.0), _row(7.0, 8.0)]  # A+B, A+B+C(NaN), D, a dry cell
    incidence, *_ = incidence_of(units)
    shares = ae.unit_driver_shares(incidence, FRACTIONS)
    expected = (np.array([0.5, 0.3, 0.2]) + SPLIT_B) / 2
    for unit in (0, 1):  # the NaN cell C is not exposed: it neither adds area nor dilutes a share
        assert shares.loc[unit, list(ae.DRIVERS)].to_numpy() == pytest.approx(expected)
        assert shares.loc[unit, "exposed_area_m2"] == pytest.approx(2.0)
    assert shares.loc[2, list(ae.DRIVERS)].tolist() == [0.0, 0.0, 1.0]
    assert shares.loc[3, list(ae.DRIVERS)].isna().all() and shares.loc[3, "exposed_area_m2"] == 0
    exposed = shares[shares["exposed_area_m2"] > 0]
    assert exposed[list(ae.DRIVERS)].sum(axis=1).to_numpy() == pytest.approx(1.0)


def test_unit_shares_weigh_each_cell_by_the_unit_area_on_it():
    incidence, *_ = incidence_of([_row(2.5, 4.0)])  # half of A, all of B
    shares = ae.unit_driver_shares(incidence, FRACTIONS)
    expected = (0.5 * np.array([0.5, 0.3, 0.2]) + 1.0 * SPLIT_B) / 1.5
    assert shares.loc[0, list(ae.DRIVERS)].to_numpy() == pytest.approx(expected)
    assert shares.loc[0, "exposed_area_m2"] == pytest.approx(1.5)


@pytest.mark.parametrize(
    "triple", [(0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.25, 0.25, 0.5), (1.4, 0.6, -1.0)]
)
def test_a_single_cell_unit_takes_that_cells_clipped_normalized_fractions(triple):
    incidence, *_ = incidence_of([_row(2.0, 3.0)])
    shares = ae.unit_driver_shares(incidence, _fractions({A: triple}))
    clipped = np.clip(triple, 0, None)
    assert shares.loc[0, list(ae.DRIVERS)].to_numpy() == pytest.approx(clipped / clipped.sum())


def test_shares_refuse_a_line_layer_and_planes_that_are_not_the_grid():
    incidence, *_ = incidence_of([LineString([(2.2, 7.5), (3.8, 7.5)])])
    with pytest.raises(ValueError, match="polygon"):
        ae.unit_driver_shares(incidence, FRACTIONS)
    polygons, *_ = incidence_of([_row(2.0, 3.0)])
    with pytest.raises(ValueError, match="shape"):
        ae.unit_driver_shares(polygons, FRACTIONS[:, :5])
    with pytest.raises(ValueError, match="shape"):
        ae.unit_driver_shares(polygons, FRACTIONS[:2])


# --- the dominant driver of a feature --------------------------------------------------------------------------------


def _classes(features, values):
    incidence, *_ = incidence_of(features)
    return ae.feature_dominant_driver(incidence, _fractions(values))


@pytest.mark.parametrize(
    ("triple", "expected"),
    [
        ((0.7, 0.2, 0.1), 0),
        ((0.2, 0.7, 0.1), 1),
        ((0.1, 0.2, 0.7), 2),
        ((0.4, 0.4, 0.2), ae.TIE),  # an exact tie is its own class
        ((0.5, 0.5, 0.5), ae.TIE),
        ((0.1, 0.1, -0.8), ae.TIE),  # a negative compound fraction never wins
        ((0.1, 0.3, -0.8), 1),
        ((0.3, 0.1, -0.8), 0),
    ],
)
def test_a_single_cell_feature_takes_the_attribution_modules_dominance_class(triple, expected):
    result = _classes([_row(2.2, 2.8)], {A: triple})
    assert result.features.loc[0, "driver_class"] == expected
    rule = attribution_module._dominance_code(*(np.float64(v) for v in triple))
    assert result.features.loc[0, "driver_class"] == int(rule)  # both directions: the rule is the oracle


def test_a_feature_is_classed_by_the_weighted_mean_of_its_cells_not_by_its_largest_cell():
    # 0.6 of the area on A (pluvial by a hair), 0.4 on B (coastal by far): means 0.24, 0.50, 0.17 -> coastal
    result = _classes([_row(2.4, 3.4)], {A: (0.4, 0.35, 0.25), B: (0.0, 0.9, 0.1)})
    assert result.features.loc[0, "driver_class"] == 1
    assert result.features.loc[0, "exposed_measure"] == pytest.approx(1.0)


def test_the_mean_weighs_each_cell_by_the_feature_measure_on_it_not_equally():
    # 0.8 of the area on A (0.6, 0.3, 0.1), 0.2 on B (0.0, 0.8, 0.2): weighted 0.48 against 0.40 is pluvial; an
    # unweighted mean of the two cells (0.30 against 0.55) would be coastal
    result = _classes([_row(2.2, 3.2)], {A: (0.6, 0.3, 0.1), B: (0.0, 0.8, 0.2)})
    assert result.features.loc[0, "driver_class"] == 0


def test_a_cell_whose_fractions_cannot_be_split_adds_no_exposed_area_to_a_share():
    incidence, *_ = incidence_of([_row(2.0, 4.0)])
    shares = ae.unit_driver_shares(incidence, _fractions({A: (0.5, 0.3, 0.2), B: (0.0, 0.0, -0.2)}))
    assert shares.loc[0, "exposed_area_m2"] == pytest.approx(1.0)
    assert shares.loc[0, list(ae.DRIVERS)].to_numpy() == pytest.approx([0.5, 0.3, 0.2])


def test_unexposed_cells_add_no_measure_and_an_unexposed_feature_is_in_no_class():
    result = _classes(
        [_row(2.0, 4.0), _row(2.5, 3.5), _row(7.0, 8.0)],  # A+B, half A + half B, a dry cell
        {A: (0.7, 0.2, 0.1)},
    )
    assert result.features["driver_class"].tolist() == [0, 0, ae.NOT_EXPOSED]
    assert result.features["exposed_measure"].tolist() == pytest.approx([1.0, 0.5, 0.0])
    assert result.totals["pluvial"] == pytest.approx(1.5)
    assert result.totals.sum() == pytest.approx(1.5)


def test_totals_sum_the_exposed_measure_of_each_class_and_list_every_class():
    result = _classes(
        [_row(2.2, 2.8), _row(3.2, 3.9), _row(4.1, 4.9), _row(2.0, 4.0)],
        {A: (0.7, 0.2, 0.1), B: (0.2, 0.7, 0.1), C: (0.1, 0.2, 0.7)},
    )
    assert list(result.totals.index) == list(ae.DOMINANT_CLASSES)
    # the fourth feature spans A and B: means 0.45, 0.45, 0.10 are an exact tie
    assert result.features["driver_class"].tolist() == [0, 1, 2, ae.TIE]
    assert result.totals.to_dict() == pytest.approx({"pluvial": 0.6, "coastal": 0.7, "compound": 0.8, "tie": 2.0})
    for code, name in enumerate(ae.DOMINANT_CLASSES):
        picked = result.features["driver_class"] == code
        assert result.totals[name] == pytest.approx(result.features.loc[picked, "exposed_measure"].sum())


def test_a_line_feature_is_classed_and_totalled_in_length():
    result = _classes([LineString([(2.2, 7.5), (2.8, 7.5)]), LineString([(3.0, 7.5), (4.0, 7.5)])], {A: (0.7, 0.2, 0.1)})
    assert result.features["driver_class"].tolist() == [0, ae.NOT_EXPOSED]
    assert result.features.loc[0, "exposed_measure"] == pytest.approx(0.6)


# --- the figures ----------------------------------------------------------------------------------------------------


def _texts(figure):
    FigureCanvasAgg(figure).draw()
    return {t.get_text() for t in figure.findobj(Text) if t.get_visible()}


def _layer():
    return geopandas.GeoDataFrame(
        {"feature_id": [0, 1, 2, 3]},
        geometry=[box(0, 0, 1, 1), box(2, 1, 3, 2), box(3, 2, 4, 3.5), LineString([(0, 3), (4, 0.5)])],
        crs="EPSG:32147",
    ).set_index("feature_id", drop=False)


def _result(codes):
    frame = pd.DataFrame({"driver_class": codes, "exposed_measure": [1.0] * len(codes)}, index=[0, 1, 2, 3])
    totals = pd.Series(
        [float((np.array(codes) == c).sum()) for c in range(4)], index=pd.Index(ae.DOMINANT_CLASSES), name="exposed_measure"
    )
    return ae.DominantDrivers(frame, totals)


def test_the_share_map_draws_one_panel_per_driver_and_the_unit_without_exposure_is_gray():
    units = geopandas.GeoDataFrame(
        {"id": [0, 1, 2]}, geometry=[box(-1, -1.5, 1, 4.5), box(1, -1.5, 3, 4.5), box(3, -1.5, 5, 4.5)], crs="EPSG:32147"
    )
    shares = pd.DataFrame(
        {"exposed_area_m2": [4.0, 0.0], "pluvial": [0.2, np.nan], "coastal": [0.3, np.nan], "compound": [0.5, np.nan]},
        index=[0, 1],
    )
    figure = fae.unit_driver_share_map(
        MAP_GRID, units, shares, 2.0, layer="Census blocks", member="TRITON-SWMM", unit_column="id", outline=MAP_OUTLINE
    )
    assert sum(ax.get_aspect() == 1.0 for ax in figure.axes) == 3
    assert {"Pluvial", "Coastal", "Compound"} <= _texts(figure)


@pytest.mark.parametrize("codes", [[0, 1, 2, 3], [0, 0, ae.NOT_EXPOSED, ae.NOT_EXPOSED], [ae.NOT_EXPOSED] * 4])
def test_the_dominant_driver_map_names_only_the_classes_present_and_the_faded_unexposed(codes):
    figure = fae.feature_dominant_driver_map(
        MAP_GRID, _layer(), _result(codes), 2.0, layer="Roads", member="TRITON-SWMM", outline=MAP_OUTLINE
    )
    texts = _texts(figure)
    assert ("Not exposed" in texts) == (ae.NOT_EXPOSED in codes)
    for code, name in enumerate(ae.DOMINANT_CLASSES):
        assert (name.capitalize() in texts) == (code in codes)


def test_the_totals_figure_draws_one_panel_per_layer():
    series = _result([0, 1, 2, 3]).totals
    figure = fae.dominant_driver_totals_figure({"Roads": series, "Buildings": series}, 2.0, member="TRITON-SWMM", unit="m")
    assert len([ax for ax in figure.axes if ax.patches]) == 2
    assert "Exposed length (m)" in _texts(figure)


def test_the_share_columns_are_named_for_the_planes_in_pluvial_coastal_compound_order():
    incidence, *_ = incidence_of([_row(2.0, 3.0), _row(7.0, 8.0)])
    shares = ae.unit_driver_shares(incidence, _fractions({A: (0.5, 0.3, 0.2), D: (0.0, 0.0, 1.0)}))
    assert ae.DRIVERS == ("pluvial", "coastal", "compound")
    assert shares.loc[0, "pluvial"] == pytest.approx(0.5)
    assert shares.loc[0, "coastal"] == pytest.approx(0.3)
    assert shares.loc[0, "compound"] == pytest.approx(0.2)
    assert shares["exposed_area_m2"].tolist() == pytest.approx([1.0, 0.0])  # the second unit lies on a dry cell
    pure = ae.unit_driver_shares(incidence_of([_row(5.0, 6.0, row=5)])[0], _fractions({D: (0.0, 0.0, 1.0)}))
    assert pure.loc[0, ["pluvial", "coastal", "compound"]].tolist() == [0.0, 0.0, 1.0]


def test_a_cell_with_only_some_fractions_finite_is_not_exposed_for_shares_nor_for_the_dominant_class():
    incidence, *_ = incidence_of([_row(2.0, 4.0)])
    partial = _fractions({A: (0.5, 0.3, 0.2), B: (NAN, 0.4, 0.6)})
    shares = ae.unit_driver_shares(incidence, partial)
    assert shares.loc[0, "exposed_area_m2"] == pytest.approx(1.0)
    assert shares.loc[0, ["pluvial", "coastal", "compound"]].to_numpy() == pytest.approx([0.5, 0.3, 0.2])
    result = ae.feature_dominant_driver(incidence, partial)
    assert result.features.loc[0, "exposed_measure"] == pytest.approx(1.0)
    assert result.features.loc[0, "driver_class"] == 0  # B's coastal 0.4 and compound 0.6 do not count
