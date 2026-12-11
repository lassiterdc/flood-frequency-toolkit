"""Figures of the resolution products (DR-43, DR-44)."""

import numpy as np
import pytest
import xarray as xr
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import to_hex
from matplotlib.container import BarContainer
from shapely.geometry import box

from fast_track_eda.figures_resolution import (
    NO_VALID_COLOR,
    REMOVED_COLOR,
    DepthPanel,
    cross_experiment_small_multiple,
    flooded_area_by_bin_plot,
    flooded_in_one_only_resolution_map,
    interval_width_small_multiple,
    member_depth_small_multiple,
    member_difference_small_multiple,
    member_exchange_figure,
    network_comparison_map,
    rank_agreement_figure,
    rank_axis_bottom,
    rank_disagreement_figure,
    unavailable_figure,
)
from fast_track_eda.hazard import ProjectGrid
from fast_track_eda.network_figures import PLAIN_LABELS
from fast_track_eda.resolution import NO_VALID_RESULT, REMOVED, RankAgreement, compare_elements

from . import captions
from .test_figures import assert_legends_clear_of_data, assert_readable_bar_ticks, assert_saved_image_uncut

OUTLINE = box(0, 0, 4, 4)
STUDY = np.ones((2, 3), dtype=bool)
GRID = ProjectGrid(
    np.array(["e"]), tuple(range(2001, 2019)), np.array([0.5, 1.5, 2.5]), np.array([0.5, 1.5]), "EPSG:26918", "d"
)
NODES = xr.Dataset(
    {
        "node_id": ("node", ["A", "B", "C", "D"]),
        "node_x": ("node", [0.5, 1.5, 2.5, 3.5]),
        "node_y": ("node", [0.5, 1.5, 0.5, 1.5]),
    }
)


def _colors(ax):
    """The distinct face colours of the point collections drawn on an axis."""
    return {to_hex(collection.get_facecolor()[0]) for collection in ax.collections if len(collection.get_facecolor())}


def test_removed_element_drawn_distinct_from_no_valid_result():
    # A is compared, B is a node the pruned network lacks, C is in both without a valid pruned value, D is compared.
    comparison = compare_elements(
        list("ABCD"),
        [[1.0, 2.0, 3.0, 4.0]],
        list("ACD"),
        [[1.5, np.nan, 4.5]],
        reference="full",
        member="pruned",
        panels=(1.0,),
    )
    figure = network_comparison_map(
        GRID, NODES, "node", comparison, variable="tot_flooded_vol", label="pruned minus full", outline=OUTLINE
    )
    (ax,) = [ax for ax in figure.axes if ax.get_xlabel() == "Easting"]
    colors = _colors(ax)
    assert REMOVED_COLOR != NO_VALID_COLOR
    assert {REMOVED_COLOR, NO_VALID_COLOR} <= colors
    (legend,) = figure.legends
    assert [text.get_text() for text in legend.get_texts()] == [REMOVED, NO_VALID_RESULT]
    # The coloured collection holds the two compared elements and no removed or invalid one.
    valued = [collection for collection in ax.collections if collection.get_array() is not None]
    (collection,) = valued
    np.testing.assert_allclose(collection.get_array(), [0.5, 0.5])
    assert np.asarray(collection.get_offsets()).tolist() == [[0.5, 0.5], [3.5, 1.5]]


def test_legend_lists_only_the_statuses_present():
    comparison = compare_elements(
        list("ABC"), [[1.0, 2.0, 3.0]], list("ABC"), [[2.0, 3.0, 4.0]], reference="full", member="pruned", panels=(1.0,)
    )
    figure = network_comparison_map(
        GRID, NODES.isel(node=slice(3)), "node", comparison, variable="v", label="l", outline=OUTLINE
    )
    assert not figure.legends


def test_cross_experiment_difference_is_labelled_as_such_and_an_unavailable_cell_states_its_check():
    depth = np.full((2, 3), 0.2)
    panels = {"t0p1": DepthPanel(np.full((2, 3), 0.05), depth, depth + 0.05)}
    figure = cross_experiment_small_multiple(
        GRID, panels, label="member minus TRITON-only", threshold=0.01, outline=OUTLINE, study_area=STUDY
    )
    assert figure.get_label().startswith("Cross-experiment: member minus TRITON-only")
    assert not captions(figure)  # the caveat belongs to the markdown above the image (DR-48)
    cell = unavailable_figure("Cross-experiment: member minus TRITON-only", "event_start witness differs for e1")
    assert cell.get_label().endswith("unavailable: event_start witness differs for e1")
    from .test_figures import assert_plain_visible_text

    assert_plain_visible_text(cell)


def test_depth_figures_leave_cells_below_the_threshold_without_a_value_and_carry_no_caveat():
    shallow = np.array([[0.005, 0.2, 0.3], [0.0, 0.5, np.nan]])
    figure = member_depth_small_multiple(
        GRID, {"full": shallow, "t0p1": shallow}, 10, threshold=0.01, scale="linear", outline=OUTLINE, study_area=STUDY
    )
    assert not captions(figure)
    assert len([ax for ax in figure.axes if ax.get_xlabel() != "Easting"]) == 1  # the two members share one bar
    from .test_figures import assert_plain_visible_text

    assert_plain_visible_text(figure)
    mesh = next(c for c in figure.axes[0].collections if hasattr(c, "get_array") and c.get_array() is not None)
    assert np.ma.getmaskarray(mesh.get_array()).reshape(2, 3).tolist() == [[True, False, False], [True, False, True]]
    with pytest.raises(ValueError, match="Unknown continuous depth scale"):
        member_depth_small_multiple(
            GRID, {"full": shallow}, 1, threshold=0.01, scale="cube", outline=OUTLINE, study_area=STUDY
        )


@pytest.mark.parametrize(("maximum", "expected"), [(0.65, (0.01, 0.1)), (1.1, (0.01, 0.1, 1.0))])
def test_member_depth_log_bar_labels_the_in_range_decades(maximum, expected):
    # Both ends straddle the ranges of actual notebook 03 depth-by-member maps.
    values = np.full(STUDY.shape, maximum)
    values[0, 0] = 0.01
    figure = member_depth_small_multiple(
        GRID, {member: values for member in ("full", "t0p05", "t0p1", "t0p2", "t0p5", "t1p0")},
        10, threshold=0.01, scale="log", outline=OUTLINE, study_area=STUDY,
    )
    labels = assert_readable_bar_ticks(figure, expected)
    assert [label.get_text() for label in labels] == [f"{value:g}" for value in expected]
    assert_saved_image_uncut(figure)


def test_flooded_area_has_one_line_per_member_and_a_panel_per_bin():
    depths = {"full": np.full((2, 2, 3), 0.2, dtype=np.float32), "t0p1": np.full((2, 2, 3), 0.05, dtype=np.float32)}
    figure = flooded_area_by_bin_plot(GRID, depths, (1.0, 2.0), threshold=0.01, study_area=STUDY)
    assert len(figure.axes) == 3
    assert [c.get_label() for c in figure.axes[0].containers] == ["Full network", "0.10 m²"]
    from .test_figures import assert_plain_visible_text

    assert_plain_visible_text(figure)
    with pytest.raises(ValueError, match="one \\(target, y, x\\) depth array per member"):
        flooded_area_by_bin_plot(GRID, {"full": depths["full"][:1]}, (1.0, 2.0), threshold=0.01, study_area=STUDY)


def _rank_lines(figure):
    """The member lines of a rank figure by member name, leaving the reference line at 1 out."""
    return {line.get_label().split(" (")[0]: line for line in figure.axes[0].get_lines() if " (" in line.get_label()}


def test_rank_figure_draws_an_unavailable_point_as_a_gap_with_its_reason():
    series = {
        "t0p1": (RankAgreement(0.9, 40), RankAgreement(None, 2, "fewer than three shared elements (2)")),
        "t0p2": (RankAgreement(0.5, 30), RankAgreement(0.4, 30)),
    }
    figure = rank_agreement_figure(series, (1.0, 2.0), label="max_flow rank agreement")
    lines = _rank_lines(figure)
    assert np.isnan(lines["0.10 m²"].get_ydata()[1]) and lines["0.10 m²"].get_ydata()[0] == 0.9
    assert "t0p1 at 2-year: fewer than three shared elements (2)" in figure.get_label()


def _rank(values, shared=40):
    return {"t0p1": tuple(RankAgreement(value, shared) for value in values)}


def test_c44_rank_axis_data_fitted():
    high = rank_agreement_figure(_rank((0.91, 0.95, 0.99, 0.97)), (1.0, 2.0, 5.0, 10.0), label="rank")
    assert high.axes[0].get_ylim() == pytest.approx((0.89, 1.0))
    negative = rank_agreement_figure(_rank((-0.5, 0.2, 0.9, 0.95)), (1.0, 2.0, 5.0, 10.0), label="rank")
    assert negative.axes[0].get_ylim() == pytest.approx((-0.52, 1.0))
    floor = rank_agreement_figure(_rank((-0.99, 0.2)), (1.0, 2.0), label="rank")
    assert floor.axes[0].get_ylim()[0] == -1.0  # never below -1
    assert rank_axis_bottom([np.nan]) == -1.0 and rank_axis_bottom([0.5, np.nan, 0.77]) == 0.48
    (reference,) = [line for line in high.axes[0].get_lines() if " (" not in line.get_label()]
    assert list(reference.get_ydata()) == [1.0, 1.0] and reference.get_linestyle() == "--"


def test_c44_rank_no_n_annotation_and_legend_counts():
    series = {
        "t0p1": (RankAgreement(0.9, 38), RankAgreement(0.8, 40), RankAgreement(0.7, 39)),
        "t0p2": (RankAgreement(0.5, 30), RankAgreement(0.4, 30), RankAgreement(None, 30, "constant")),
    }
    figure = rank_agreement_figure(series, (1.0, 2.0, 5.0), label="rank")
    ax = figure.axes[0]
    assert not ax.texts and not [t for t in figure.texts if "n=" in t.get_text()]  # no per-point annotation
    assert [t.get_text() for t in ax.get_legend().get_texts()] == [
        "0.10 m² (38 to 40 shared elements)",
        "0.20 m² (30 shared elements)",
    ]
    assert ax.get_ylabel() == "Spearman rank correlation with the full network"


def test_c44_rank_text_artists_12pt():
    series = {"t0p1": (RankAgreement(0.9, 38), RankAgreement(0.8, 40)), "t0p2": (RankAgreement(0.5, 30),) * 2}
    figure = rank_agreement_figure(series, (1.0, 2.0), label="rank")
    FigureCanvasAgg(figure).draw()
    ax = figure.axes[0]
    texts = [ax.xaxis.label, ax.yaxis.label, *ax.get_xticklabels(), *ax.get_yticklabels(), *ax.get_legend().get_texts()]
    assert len(texts) > 10
    assert min(text.get_fontsize() for text in texts) >= 12
    non_numeric = rank_agreement_figure(series, ("a", "b"), label="rank")
    FigureCanvasAgg(non_numeric).draw()
    assert min(t.get_fontsize() for t in non_numeric.axes[0].get_xticklabels()) >= 12


def test_c44_resolution_explicit_sites_12pt():
    """The legend of the exchange figure and the rank legend were 'small'; the rank point labels were 'x-small'."""
    figure = member_exchange_figure(
        (1.0, 2.0), {"t0p1": (np.array([1.0, 2]), np.array([0.5, 1.5]), np.array([1.5, 2.5]))}, quantity="volume"
    )
    assert figure.axes[0].get_legend().get_texts()[0].get_fontsize() >= 12
    comparison = compare_elements(
        list("ABCD"),
        [[1.0, 2.0, 3.0, 4.0]],
        list("ACD"),
        [[1.5, np.nan, 4.5]],
        reference="full",
        member="pruned",
        panels=(1.0,),
    )
    for variable in ("hours_surcharged", "max_over_full_flow", "head_difference"):
        figure = network_comparison_map(
            GRID,
            NODES,
            "node",
            comparison,
            variable=variable,
            label="pruned minus full",
            outline=OUTLINE,
        )
        FigureCanvasAgg(figure).draw()
        drawn = [" ".join(t.get_text().split()) for ax in figure.axes for t in (ax.xaxis.label, ax.yaxis.label)]
        assert f"Difference in {PLAIN_LABELS[variable]}" in drawn and variable not in " ".join(drawn)


def test_the_rank_and_exchange_legends_are_outside_the_data_with_real_member_names_and_ranges():
    # Slides 24 and 25 had the rank legend over the 5-year and 10-year points; slides 32 to 34 had the exchange legend
    # over the interval bands. The legend now sits above the axes, so no point, line or band lies under it.
    members = ("t0p05", "t0p1", "t0p2", "t0p5")
    series = {
        member: tuple(RankAgreement(rho, shared) for rho, shared in zip(values, (1079, 700, 400, 166), strict=True))
        for member, values in zip(
            members,
            ((0.99, 0.98, 0.97, 0.96), (0.98, 0.97, 0.96, 0.95), (0.96, 0.95, 0.95, 0.94), (0.95,) * 4),
            strict=True,
        )
    }
    rank = rank_agreement_figure(series, (1.0, 2.0, 5.0, 10.0), label="rank")
    curves = {
        member: (np.array([1.0, 2, 3, 4]), np.array([0.5, 1.5, 2.5, 3.5]), np.array([1.5, 2.5, 3.5, 4.5]))
        for member in ("full", "t0p1", "t0p2")
    }
    exchange = member_exchange_figure((1.0, 2.0, 5.0, 10.0), curves, quantity="volume")
    for figure in (rank, exchange):
        assert assert_legends_clear_of_data(figure) == 1
        assert_saved_image_uncut(figure)


def test_resolution_member_panels_and_legends_draw_thresholds_not_member_keys():
    from .test_figures import assert_plain_visible_text

    full = np.full(STUDY.shape, 0.2)
    pruned = np.array([[0.005, 0.2, 0.4], [0.1, 0.1, 0.0]])
    panels = {"t0p1": DepthPanel(pruned - full, full, pruned)}
    kw = {"outline": OUTLINE, "study_area": STUDY}
    figures = [
        member_depth_small_multiple(GRID, {"full": full, "t0p1": pruned}, 1, threshold=0.01, scale="linear", **kw),
        member_difference_small_multiple(
            GRID, panels, 1, reference="full", threshold=0.01, rendering="continuous", **kw
        ),
        cross_experiment_small_multiple(GRID, panels, label="metadata_only", threshold=0.01, **kw),
        interval_width_small_multiple(GRID, {"t0p1": pruned}, 1, **kw),
        flooded_in_one_only_resolution_map(
            GRID, full, pruned, 1, reference="full", member="t0p1", thresholds=(0.01, 0.3), **kw
        ),
        rank_agreement_figure(_rank((0.9, 0.8)), (1, 2), label="metadata_only"),
        rank_disagreement_figure(_rank((0.9, 0.8)), (1, 2), label="metadata_only"),
        member_exchange_figure(
            (1, 2), {"t0p1": (np.array([1.0, 2.0]), np.array([0.5, 1.5]), np.array([1.5, 2.5]))}, quantity="volume"
        ),
    ]
    for figure in figures:
        assert_plain_visible_text(figure)


def test_member_exchange_bars_start_at_zero_and_keep_their_interval_as_whiskers():
    points = {"full": np.array([4.0, 6.0]), "t0p1": np.array([3.0, 5.0])}
    curves = {name: (point, point - 1.0, point + 2.0) for name, point in points.items()}
    figure = member_exchange_figure((1.0, 5.0), curves, quantity="volume")
    ax = figure.axes[0]
    bars = [c for c in ax.containers if isinstance(c, BarContainer)]
    assert [c.get_label() for c in bars] == ["Full network", "0.10 m²"]
    assert [t.get_text() for t in ax.get_xticklabels()] == ["1", "5"]
    for container, point in zip(bars, points.values(), strict=True):
        np.testing.assert_allclose(container.datavalues, point)
        assert all(bar.get_y() == 0 for bar in container)
        (whiskers,) = container.errorbar.lines[2]
        np.testing.assert_allclose([seg[1, 1] - seg[0, 1] for seg in whiskers.get_segments()], 3.0)


def test_rank_markers_sit_side_by_side_at_each_return_period_and_a_gap_stays_a_gap():
    series = {
        "t0p1": (RankAgreement(0.9, 40), RankAgreement(None, 2, "fewer than three shared elements (2)")),
        "t0p2": (RankAgreement(0.8, 30), RankAgreement(0.7, 30)),
    }
    figure = rank_agreement_figure(series, (1.0, 2.0), label="rank")
    lines = _rank_lines(figure)
    assert all(line.get_linestyle() == "None" for line in lines.values())  # markers, no connecting line
    first, second = lines["0.10 m²"].get_xdata(), lines["0.20 m²"].get_xdata()
    assert abs(second[0] - first[0]) > 0.1 and abs(first[0] - second[0]) < 0.8  # side by side inside one group
    assert np.isnan(lines["0.10 m²"].get_ydata()[1])


def test_rank_disagreement_bars_are_the_same_ranks_transformed_from_zero():
    series = {
        "t0p05": tuple(RankAgreement(rho, 100) for rho in (1.0, 0.95, 0.64, -1.0)),
        "t0p1": (
            RankAgreement(0.9, 70),
            RankAgreement(None, 70, "constant values"),
            RankAgreement(0.79, 69),
            RankAgreement(0, 69),
        ),
        "t0p2": (RankAgreement(0.7, 62),) * 4,
        "t0p5": (RankAgreement(0.6, 50),) * 4,
        "t1p0": (RankAgreement(0.5, 30),) * 4,
    }
    panels = (1.0, 2.0, 5.0, 10.0)
    points = rank_agreement_figure(series, panels, label="node flooding hours")
    figure = rank_disagreement_figure(series, panels, label="node flooding hours")
    ax = figure.axes[0]
    assert ax.get_ylim()[0] == 0
    assert ax.get_ylabel() == "Rank disagreement (1 − Spearman ρ)"
    assert [t.get_text() for t in ax.get_xticklabels()] == ["1", "2", "5", "10"]
    assert "0 = perfect agreement" in figure.get_label()
    assert "t0p1 at 2-year: constant values" in figure.get_label()
    lines = _rank_lines(points)
    bars = [container for container in ax.containers if isinstance(container, BarContainer)]
    for member, container in zip(series, bars, strict=True):
        line = lines[PLAIN_LABELS[member]]
        assert container.get_label() == line.get_label()
        finite = np.isfinite(line.get_ydata())
        np.testing.assert_allclose(container.datavalues[finite] + line.get_ydata()[finite], 1)
        np.testing.assert_array_equal(np.isnan(container.datavalues), np.isnan(line.get_ydata()))
        np.testing.assert_allclose([bar.get_x() + bar.get_width() / 2 for bar in container], line.get_xdata())
        assert all(bar.get_y() == 0 for bar in container)
        assert to_hex(container[0].get_facecolor()) == to_hex(line.get_color())
    assert assert_legends_clear_of_data(figure) == 1
    assert_saved_image_uncut(figure)
    assert min(t.get_fontsize() for t in [ax.yaxis.label, *ax.get_xticklabels(), *ax.get_legend().get_texts()]) >= 12
