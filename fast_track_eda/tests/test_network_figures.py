import numpy as np
import pytest
import xarray as xr
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection, PathCollection, PolyCollection
from matplotlib.colors import to_rgba
from matplotlib.container import BarContainer, ErrorbarContainer
from matplotlib.figure import Figure
from matplotlib.text import Text
from shapely import box

from fast_track_eda.figures import LEGEND_ABOVE_PAD, LEGEND_GAP_PT, TEXT_SIZE, figure_cell_id
from fast_track_eda.hazard import FamilyHazard, Interval, ProjectGrid
from fast_track_eda.network import (
    DEFAULT_PAIRED_COMPARISONS,
    DEFAULT_STATISTICS,
    DEFAULT_THRESHOLD_PAIRS,
    DEFAULT_THRESHOLDS,
    AbsentItem,
    NetworkContrast,
    NetworkProject,
    NetworkResult,
    Statistic,
    ThresholdAgreement,
)
from fast_track_eda.network_figures import (
    CROSS_QUANTITY,
    NET_EXCHANGE_CAVEAT,
    PLAIN_LABELS,
    TIGHT_MINUS_LOOSE,
    duration_proxy_agreement_map,
    duration_proxy_map,
    exchange_return_period_figure,
    head_difference_small_multiples,
    network_class_map,
    network_companion_scatter,
    network_companion_summary,
    network_difference_small_multiples,
    network_figures,
    network_value_small_multiples,
    proxy_flooding_comparison_map,
)
from fast_track_eda.products import NOTEBOOK_01_STATISTICS

from . import captions

TIGHT, LOOSE = "tritonswmm", "swmm_only"
LINK = Statistic("link", "max_flow")
SUBCATCHMENT = Statistic("subcatchment", "peak_runoff")
OVERFLOW, PROXY, EXCHANGE = DEFAULT_THRESHOLDS[-3:]
PAIR = DEFAULT_THRESHOLD_PAIRS[0]


def synthetic_network(project, years, *, exchange):
    # Geometry and result axes deliberately differ, including link endpoints.
    geometry = xr.Dataset(
        {
            "node_id": ("node", ["a", "b", "c", "d", "e"]),
            "node_x": ("node", [0, 1, 2, 3, 4]),
            "node_y": ("node", [0, 0, 0, 0, 0]),
            "link_id": ("link", ["first", "second"]),
            "link_from": ("link", ["a", "b"]),
            "link_to": ("link", ["b", "c"]),
            "vertex_link": ("vertex", ["second"]),
            "vertex_x": ("vertex", [1.5]),
            "vertex_y": ("vertex", [1.0]),
            "polygon_subcatchment": ("polygon", ["catch"] * 3),
            "polygon_x": ("polygon", [0, 0, 1]),
            "polygon_y": ("polygon", [0, 1, 0]),
        }
    )
    result = NetworkResult((1, 2, 5, 10))
    events = np.array(["storm"])
    result.projects[project] = NetworkProject(events, years, (TIGHT, LOOSE), geometry, np.array([1, 1, 1, 1, 0], bool))
    key = ((project, TIGHT), (project, LOOSE))

    def frequency(family, item, values):
        point = np.tile(values, (4, 1))
        result.frequency[project, family, item] = FamilyHazard(
            point,
            point - 0.75,
            point + 0.25,
            np.zeros_like(point, dtype=int),
            np.zeros((*point.shape, 1), dtype=np.uint8),
        )

    def contrast(values, label, note=""):
        point = np.tile(values, (4, 1))
        lower, upper = point - 1, point + 1
        return NetworkContrast(point, lower, upper, (lower > 0) | (upper < 0), label, note)

    for family in (TIGHT, LOOSE):
        result.element_ids[project, family, "link"] = np.array(["second", "first"])
        result.element_ids[project, family, "node"] = np.array(["a", "c", "d", "b", "e"])
        frequency(family, LINK, [4, 1])
    result.element_ids[project, TIGHT, "subcatchment"] = np.array(["catch"])
    frequency(TIGHT, SUBCATCHMENT, [3])
    result.statistics[project] = (LINK, SUBCATCHMENT)
    result.contrasts[key, LINK] = contrast([2, 0.5], "tight minus loose framework (coupling plus engine)")
    threshold = Interval(
        np.array([1, 2, np.inf, np.inf, np.nan]),
        np.array([0.5, 1, 3, np.inf, np.nan]),
        np.array([2, np.inf, np.inf, np.inf, np.nan]),
    )
    for item in (OVERFLOW, PROXY):
        for family in (TIGHT, LOOSE):
            result.thresholds[project, family, item] = threshold
        result.threshold_contrasts[key, item] = ThresholdAgreement(
            np.array([3, 2, 1, 0, -1]), {"neither": 1, "loose only": 1, "tight only": 1, "both": 1}, np.array([[1, 2]])
        )

    statistics = DEFAULT_STATISTICS[-2:]
    if exchange:
        result.statistics[project] += statistics
        for item in statistics:
            frequency(TIGHT, item, [5, 4, 3, 0, np.nan])
        result.thresholds[project, TIGHT, EXCHANGE] = threshold
        for pair in DEFAULT_PAIRED_COMPARISONS:
            result.paired_comparisons[project, pair] = contrast(
                [2, 0, -3, 0, np.nan],
                "cross-quantity: coupled exchange versus SWMM-booked overflow",
                "Coupling, engine and quantity definitions; only coupling nodes, "
                "although SWMM overflow occurs elsewhere.",
            )
        result.threshold_pairs[project, PAIR] = ThresholdAgreement(
            np.array([3, 2, 1, 0, -1]),
            {"neither": 1, "exchange only": 1, "proxy only": 1, "both": 1},
            np.array([[1, 2]]),
        )
    else:
        result.absent.extend(AbsentItem(project, "statistics", item, item.variable) for item in statistics)
        result.absent.append(AbsentItem(project, "thresholds", EXCHANGE, EXCHANGE.variable))
        result.absent.extend(
            AbsentItem(project, "paired_comparisons", pair, pair.tight) for pair in DEFAULT_PAIRED_COMPARISONS
        )
        result.absent.append(AbsentItem(project, "threshold_pairs", PAIR, EXCHANGE.variable))
    return result


def test_network_maps_preserve_element_alignment_domains_and_caveats():
    project = "test-project"
    years = tuple(range(2000, 2018))
    result = synthetic_network(project, years, exchange=True)
    grid = ProjectGrid(np.array(["storm"]), years, np.arange(5), np.arange(2), "EPSG:32147", "test")
    figures = dict(network_figures(result, {project: grid}, outline=OUTLINE))

    def get(kind, tail, target=None):
        figure = figures[figure_cell_id(f"network-{kind}", (project, *tail), target)]
        width, height = figure.get_size_inches()
        assert width == 10 and height >= 5  # a legend's clear gap is paid by the figure's height, not the panel's
        assert not figure.get_suptitle()
        assert not captions(figure)  # DR-48: no record caveat inside the image, 10-year or not
        return figure

    value = get("value", (TIGHT, LINK), 10)
    ax = value.axes[0]
    assert ax.get_xlim() == (-0.5, 4.5)
    assert ax.get_ylim() == (-0.5, 1.5)
    assert ax.get_title() == ""
    assert value.get_label() == "test-project — tritonswmm — 10-year max_flow. EPSG:32147"
    links = ax.collections[0]
    assert isinstance(links, LineCollection)
    np.testing.assert_allclose(links.get_segments()[0], [[1, 0], [1.5, 1], [2, 0]])
    np.testing.assert_array_equal(links.get_array(), [4, 1])
    width = get("ci-width", (TIGHT, SUBCATCHMENT), 1).axes[0].collections[0]
    assert isinstance(width, PolyCollection)
    np.testing.assert_array_equal(width.get_array(), [1])
    same = get("contrast", (TIGHT, LOOSE, LINK), 2)
    assert "coupling plus engine" in same.get_label()
    assert len(same.axes[0].collections) == 2  # the links and the outline, no marker layer

    minimum = get("minimum-exceedance", (TIGHT, PROXY))
    assert "proxy" in minimum.get_label()
    finite, never, _ = minimum.axes[0].collections
    assert isinstance(finite, PathCollection)
    np.testing.assert_array_equal(finite.get_offsets(), [[0, 0], [2, 0]])
    np.testing.assert_array_equal(never.get_offsets(), [[3, 0], [1, 0]])
    np.testing.assert_array_equal(never.get_facecolors()[0], to_rgba("#969696"))
    bounds = get("bounds", (TIGHT, PROXY))
    assert "proxy" in bounds.get_label()
    np.testing.assert_array_equal(bounds.axes[0].collections[-2].get_offsets(), [[2, 0], [3, 0], [1, 0]])
    for item in (PROXY, OVERFLOW):
        comparison = get("threshold-comparison", (TIGHT, LOOSE, item))
        assert ("proxy" in comparison.get_label()) == (item == PROXY)
    paired = get("paired-comparison", (DEFAULT_PAIRED_COMPARISONS[0],), 10)
    assert "cross-quantity: coupled exchange versus SWMM-booked overflow" in paired.get_label()
    assert paired.axes[0].get_title() == ""
    assert len(paired.axes[0].collections) == 2  # the nodes and the outline, no marker layer
    agreement = get("threshold-agreement", (TIGHT, PAIR))
    assert "proxy" in agreement.get_label()
    assert [label.get_text() for label in agreement.legends[0].get_texts()] == [
        "neither",
        "exchange only",
        "proxy only",
        "both",
    ]
    np.testing.assert_array_equal(agreement.axes[0].collections[0].get_array(), [3, 2, 1, 0])
    for figure in figures.values():
        outline = figure.axes[0].collections[-1]
        assert isinstance(outline, LineCollection)
        np.testing.assert_array_equal(outline.get_edgecolor(), [[0, 0, 0, 1]])
        assert len(outline.get_segments()) == 1
        assert outline.get_label().startswith("_")
        texts = [text.get_text().lower() for text in figure.findobj(Text)]
        assert not [text for text in texts if "excludes zero" in text]


OUTLINE = box(-1, -1, 5, 2)
PROJECT = "test-project"
YEARS = tuple(range(2000, 2018))
GRID = ProjectGrid(np.array(["storm"]), YEARS, np.arange(5), np.arange(2), "EPSG:32147", "test")
TARGET_SET = (1, 2, 5, 10)


def _geometry():
    return synthetic_network(PROJECT, YEARS, exchange=False).projects[PROJECT].geometry


def _panels(figure):
    return [ax for ax in figure.axes if ax.get_xlabel() == "Easting"]


def _unit_bars(figure):
    """The colourbar axes each panel's value artist owns, found through the figure's ScalarMappables."""
    return [ax for ax in figure.axes if ax not in _panels(figure)]


def legend_gaps(figure):
    """Pixels from each legend frame to what lies directly below it: the axes boxes and the text drawn on them."""
    canvas = FigureCanvasAgg(figure)
    canvas.draw()
    renderer = canvas.get_renderer()
    legends = [*figure.legends, *(ax.get_legend() for ax in figure.axes if ax.get_legend() is not None)]
    gaps = []
    for legend in legends:
        frame = legend.get_frame().get_window_extent(renderer)
        below = []
        for ax in figure.axes:
            if ax.get_visible():
                texts = [t for t in (ax.title, *ax.texts) if t.get_visible() and t.get_text()]
                below += [ax.get_window_extent(renderer), *(t.get_window_extent(renderer) for t in texts)]
        tops = [box_.y1 for box_ in below if box_.x1 > frame.x0 and box_.x0 < frame.x1 and box_.y0 < frame.y0]
        assert tops, "a legend with nothing below it"
        gaps.append(frame.y0 - max(tops))
    return gaps


def assert_legend_gap(figure):
    """Every legend frame stands at least ``LEGEND_GAP_PT`` clear of the axes and text below it; returns the count."""
    gaps = legend_gaps(figure)
    clear = LEGEND_GAP_PT * figure.dpi / 72
    assert all(gap >= clear - 0.01 for gap in gaps), (figure.get_label(), gaps, clear)
    return len(gaps)


def test_a_value_small_multiple_has_four_panels_on_one_scale_and_one_shared_colourbar():
    values = np.array([[1, 2], [2, 3], [3, 4], [4, 10.0]])
    figure = network_value_small_multiples(
        GRID,
        _geometry(),
        "link",
        ["second", "first"],
        values,
        TARGET_SET,
        variable="max_flow",
        family=TIGHT,
        outline=OUTLINE,
    )
    panels = _panels(figure)
    assert [panel.texts[0].get_text() for panel in panels] == ["1-year", "2-year", "5-year", "10-year"]
    links = [panel.collections[0] for panel in panels]
    assert all(isinstance(link, LineCollection) for link in links)
    np.testing.assert_array_equal([link.get_array() for link in links], values)
    assert len({id(link.norm) for link in links}) == 1
    # One scale across the panels: from zero to the pooled 99th percentile, the top value past it (DR-47 (2)).
    assert (links[0].norm.vmin, links[0].norm.vmax) == (0, pytest.approx(np.percentile(values, 99)))
    assert links[0].colorbar.extend == "max"
    (bar,) = _unit_bars(figure)
    assert "(m³/s)" in bar.get_xlabel()
    FigureCanvasAgg(figure).draw()
    assert bar.get_position().width <= max(p.get_position().x1 for p in panels) - min(
        p.get_position().x0 for p in panels
    )
    assert not captions(figure)
    with pytest.raises(ValueError, match="values have shape"):
        network_value_small_multiples(
            GRID, _geometry(), "link", ["first"], values, TARGET_SET, variable="max_flow", family=TIGHT, outline=OUTLINE
        )


def test_a_difference_small_multiple_is_plain_symmetric_and_labelled():
    difference = np.array([[2, -0.5], [1, -1], [0, 0], [-4, 1.0]])
    figure = network_difference_small_multiples(
        GRID, _geometry(), "link", ["second", "first"], difference, TARGET_SET, variable="max_flow", outline=OUTLINE
    )
    assert TIGHT_MINUS_LOOSE in figure.get_label()
    norm = _panels(figure)[0].collections[0].norm
    assert norm.vmax == pytest.approx(np.percentile(np.abs(difference), 99))
    assert norm.vmin == -norm.vmax
    assert not [t for t in figure.findobj(Text) if "excludes zero" in t.get_text().lower()]
    cross = network_difference_small_multiples(
        GRID,
        _geometry(),
        "node",
        ["a", "c", "d", "b", "e"],
        np.zeros((4, 5)),
        TARGET_SET,
        variable="coupling_exchange_volume_to_surface",
        outline=OUTLINE,
        label=CROSS_QUANTITY,
    )
    assert CROSS_QUANTITY in cross.get_label()


def test_the_net_exchange_figure_prints_its_note_under_the_image_only_when_it_is_passed():
    arguments = (GRID, _geometry(), "node", ["a", "c", "d", "b", "e"], np.ones((4, 5)), TARGET_SET)
    keywords = {"variable": "coupling_exchange_volume_net", "family": TIGHT, "outline": OUTLINE}
    assert not captions(network_value_small_multiples(*arguments, **keywords))
    figure = network_value_small_multiples(*arguments, **keywords, note=NET_EXCHANGE_CAVEAT)
    assert [text.get_text() for text in captions(figure)] == [NET_EXCHANGE_CAVEAT]
    FigureCanvasAgg(figure).draw()
    note = captions(figure)[0].get_window_extent()
    assert all(note.y1 <= panel.get_window_extent().y0 + 1 for panel in _panels(figure))  # under the maps
    legacy = network_value_small_multiples(*arguments, **keywords, note="storm surge at SWMM-only")
    FigureCanvasAgg(legacy).draw()
    assert [text.get_text() for text in captions(legacy)] == ["sea level at SWMM"]


def test_the_head_difference_and_proxy_figures_draw_no_caveat():
    values = np.array([[1, -2], [1, -2], [1, -2], [1, -2.0]])
    head = head_difference_small_multiples(
        GRID, _geometry(), ["second", "first"], values, TARGET_SET, family=TIGHT, outline=OUTLINE
    )
    assert not captions(head)
    assert (_panels(head)[0].collections[0].norm.vmin, _panels(head)[0].collections[0].norm.vmax) == (-2, 1)
    contrast = head_difference_small_multiples(
        GRID, _geometry(), ["second", "first"], values, TARGET_SET, family=TIGHT, outline=OUTLINE, difference=True
    )
    assert TIGHT_MINUS_LOOSE in contrast.get_label()
    assert _panels(contrast)[0].collections[0].norm.vmin == -2
    proxy = duration_proxy_map(
        GRID, _geometry(), ["second", "first"], np.array([2.0, np.inf]), family=TIGHT, outline=OUTLINE
    )
    assert not captions(proxy)
    assert [text.get_text() for text in proxy.legends[0].get_texts()] == ["Not flagged in the record"]
    never = duration_proxy_map(
        GRID, _geometry(), ["second", "first"], np.array([2.0, 5.0]), family=TIGHT, outline=OUTLINE
    )
    assert not never.legends and never.axes[0].get_legend() is None


@pytest.mark.parametrize("builder", [duration_proxy_agreement_map, proxy_flooding_comparison_map])
def test_class_maps_list_only_the_present_classes_and_leave_negative_codes_blank(builder):
    names = ["both", "tight only", "loose only", "neither"]
    figure = builder(GRID, _geometry(), ["second", "first"], np.array([1, -1]), names, outline=OUTLINE)
    ax = figure.axes[0]
    assert [text.get_text() for text in figure.legends[0].get_texts()] == ["TRITON-SWMM only"]
    assert not captions(figure)
    segments = ax.collections[0].get_segments()
    assert len(segments) == 1  # the negative code draws no link


def test_a_class_map_refuses_more_classes_than_it_has_colours():
    with pytest.raises(ValueError, match="At most"):
        network_class_map(
            GRID, _geometry(), "link", ["second"], np.array([0]), list("abcde"), label="x", outline=OUTLINE
        )


def test_the_domain_total_curves_are_labelled_as_different_quantities_with_their_intervals():
    point = np.array([1.0, 2, 4, 8])
    curves = {
        "coupled exchange to the surface": (point, point - 0.5, point + 0.5),
        "SWMM flooding": (point / 2, point / 2 - 0.1, point / 2 + 0.1),
    }
    figure = exchange_return_period_figure(TARGET_SET, curves)
    assert "different quantities" in figure.get_label()
    ax = figure.axes[0]
    bars = [c for c in ax.containers if isinstance(c, BarContainer)]
    assert [c.get_label() for c in bars] == list(curves)  # grouped bars, one per quantity in each group
    np.testing.assert_array_equal([patch.get_height() for patch in bars[0]], point)
    assert len([c for c in ax.containers if isinstance(c, ErrorbarContainer)]) == len(curves)  # an interval each
    assert [t.get_text() for t in ax.get_xticklabels()] == [f"{t:g}" for t in TARGET_SET]
    assert [text.get_text() for text in ax.get_legend().get_texts()] == list(curves)
    from .test_figures import assert_plain_visible_text

    assert_plain_visible_text(figure)
    assert not captions(figure)


def test_network_products_have_readable_layouts_at_project_coordinates(tmp_path):
    from dataclasses import replace

    from .test_figures import assert_rendered_layout

    grid = replace(GRID, x=3697000 + GRID.x * 400, y=1060000 + GRID.y * 1000)
    outline = box(3696800, 1059600, 3698800, 1061400)
    result = synthetic_network(PROJECT, YEARS, exchange=True)
    geometry = result.projects[PROJECT].geometry.copy()
    for field in ("node", "vertex", "polygon"):
        geometry[f"{field}_x"] = geometry[f"{field}_x"] * 400 + 3697000
        geometry[f"{field}_y"] = geometry[f"{field}_y"] * 1000 + 1060000
    result.projects[PROJECT] = replace(result.projects[PROJECT], geometry=geometry)
    # Every kind in the landed inventory, including the paired cross-quantity, bounds and agreement maps.
    for _, figure in network_figures(result, {PROJECT: grid}, outline=outline):
        assert_rendered_layout(figure)
    values = np.array([[1, 2], [2, 3], [3, 4], [4, 10.0]])
    ids = ["second", "first"]
    kw = {"outline": outline}
    figures = [
        network_value_small_multiples(
            grid, geometry, "link", ids, values, TARGET_SET, variable="max_flow", family=TIGHT, **kw
        ),
        network_difference_small_multiples(grid, geometry, "link", ids, values, TARGET_SET, variable="max_flow", **kw),
        *(
            head_difference_small_multiples(
                grid, geometry, ids, values, TARGET_SET, family=TIGHT, difference=difference, **kw
            )
            for difference in (True, False)
        ),
        duration_proxy_map(grid, geometry, ids, np.array([2.0, np.inf]), family=TIGHT, **kw),
        *(
            builder(grid, geometry, ids, np.array([1, 2]), ["both", "tight only", "loose only", "neither"], **kw)
            for builder in (duration_proxy_agreement_map, proxy_flooding_comparison_map)
        ),
        exchange_return_period_figure(
            TARGET_SET, {"coupled exchange to the surface": (values[:, 0], values[:, 0] - 1, values[:, 0] + 1)}
        ),
        network_companion_scatter(values, values[::-1], TARGET_SET, variable="max_flow"),
        network_companion_summary(values, values[::-1], TARGET_SET, variable="max_flow"),
    ]
    for variable in (
        "coupling_exchange_peak_to_surface",
        "coupling_exchange_volume_to_surface",
        "coupling_exchange_peak_to_network",
        "coupling_exchange_volume_to_network",
        "coupling_exchange_volume_net",
        "coupling_exchange_duration_to_surface",
    ):
        figure = network_value_small_multiples(
            grid,
            geometry,
            "node",
            ["a", "c"],
            values * 10000,
            TARGET_SET,
            variable=variable,
            family=TIGHT,
            note=NET_EXCHANGE_CAVEAT if variable == "coupling_exchange_volume_net" else "",
            **kw,
        )
        figures.append(figure)
        if variable == "coupling_exchange_volume_to_surface":
            figure.savefig(tmp_path / "exchange-magnitude.png")
    for figure in figures:
        assert_rendered_layout(figure)


def assert_fullness_range(figure):
    """Pipe fullness is on the fixed range 0 to 2, extending past 2, with a tick at 1 (T59 row 2)."""
    FigureCanvasAgg(figure).draw()
    mesh = _panels(figure)[0].collections[0]
    assert (mesh.norm.vmin, mesh.norm.vmax) == (0, 2)
    assert mesh.colorbar.extend == "max"
    assert 1 in mesh.colorbar.get_ticks()


def _fullness_figure(variable):
    values = np.array([[0.5, 5.0], [0.5, 0.75], [1.0, 1.5], [0.1, 0.9]])
    return network_value_small_multiples(
        GRID,
        _geometry(),
        "link",
        ["second", "first"],
        values,
        TARGET_SET,
        variable=variable,
        family=TIGHT,
        outline=OUTLINE,
    )


def test_t59_row_2_arm():
    assert_fullness_range(_fullness_figure("max_over_full_flow"))


def test_t59_row_2_negative_control():
    # The same values on any other quantity take the range from the data, which the check refuses.
    with pytest.raises(AssertionError):
        assert_fullness_range(_fullness_figure("max_flow"))
    difference = network_difference_small_multiples(
        GRID,
        _geometry(),
        "link",
        ["second", "first"],
        np.array([[0.5, 5.0]] * 4),
        TARGET_SET,
        variable="max_over_full_flow",
        outline=OUTLINE,
    )
    assert _panels(difference)[0].collections[0].norm.vmin < 0  # a difference of fullness has no table range


TIGHT_VALUES = np.array(
    [[1.0, 2.0, 3.0, 4.0, 5.0], [2.0, 3.0, 4.0, 5.0, 6.0], [3.0, 4.0, 5.0, 6.0, 7.0], [4.0, 5.0, 6.0, np.nan, 8.0]]
)
LOOSE_VALUES = np.array(
    [[1.5, 2.5, np.nan, 4.5, 5.5], [2.5, 3.5, 4.5, 5.5, 6.5], [3.5, 4.5, 5.5, 6.5, 7.5], [4.5, 5.5, 6.5, 7.5, np.nan]]
)


def assert_scatter_over_elements_finite_in_both(figure, tight, loose):
    """A panel per target on shared axes, the 1:1 line, and only the elements finite in both families (row 9)."""
    panels = [ax for ax in figure.axes if ax.collections]
    assert len(panels) == len(tight)
    assert all(
        a.get_shared_x_axes().joined(a, panels[0]) and a.get_shared_y_axes().joined(a, panels[0]) for a in panels
    )
    for ax, t, lo in zip(panels, tight, loose, strict=True):
        both = np.isfinite(t) & np.isfinite(lo)
        np.testing.assert_array_equal(ax.collections[0].get_offsets(), np.column_stack((lo[both], t[both])))
        (diagonal,) = ax.lines
        np.testing.assert_array_equal(diagonal.get_xdata(), diagonal.get_ydata())


def test_t59_row_9_arm():
    scatter = network_companion_scatter(TIGHT_VALUES, LOOSE_VALUES, TARGET_SET, variable="max_flow")
    assert_scatter_over_elements_finite_in_both(scatter, TIGHT_VALUES, LOOSE_VALUES)
    assert [ax.texts[0].get_text() for ax in scatter.axes] == ["1-year", "2-year", "5-year", "10-year"]
    summary = network_companion_summary(TIGHT_VALUES, LOOSE_VALUES, TARGET_SET, variable="max_flow")
    assert [ax.texts[0].get_text() for ax in summary.axes] == ["Median", "90th percentile"]
    for ax, percentile in zip(summary.axes, (50, 90), strict=True):
        expected = {
            PLAIN_LABELS[family]: [np.percentile(row[np.isfinite(row)], percentile) for row in values]
            for family, values in ((TIGHT, TIGHT_VALUES), (LOOSE, LOOSE_VALUES))
        }
        assert {c.get_label(): list(c.datavalues) for c in ax.containers} == pytest.approx(expected)
        assert [t.get_text() for t in ax.get_xticklabels()] == ["1", "2", "5", "10"]
        assert not ax.lines and all(bar.get_y() == 0 for bar in ax.patches)  # bars from a zero baseline, no lines
    point = np.array([1.0, 2, 4, 8])
    water_in = {
        "water entering the pipes, TRITON-SWMM": (point * 3, point * 3 - 1, point * 3 + 1),
        "water entering the pipes, SWMM": (point * 2, point * 2 - 1, point * 2 + 1),
    }
    curves = {"coupled exchange to the surface": (point, point - 0.5, point + 0.5), **water_in}
    figure = exchange_return_period_figure(TARGET_SET, curves)
    assert [c.get_label() for c in figure.axes[0].containers if isinstance(c, BarContainer)] == list(curves)
    assert len([c for c in figure.axes[0].containers if isinstance(c, ErrorbarContainer)]) == len(curves)
    with pytest.raises(ValueError, match="must be"):
        network_companion_scatter(TIGHT_VALUES, LOOSE_VALUES[:2], TARGET_SET, variable="max_flow")


def test_t59_row_9_negative_control():
    # A scatter that draws an element absent in one family (as a zero) is refused.
    figure = Figure()
    axes = figure.subplots(1, len(TARGET_SET), sharex=True, sharey=True)
    for ax, t, lo in zip(axes, TIGHT_VALUES, LOOSE_VALUES, strict=True):
        ax.scatter(np.nan_to_num(lo), np.nan_to_num(t))
        ax.plot([0, 1], [0, 1])
    with pytest.raises(AssertionError):
        assert_scatter_over_elements_finite_in_both(figure, TIGHT_VALUES, LOOSE_VALUES)


# --- C44 (DR-74, DR-73): drawn labels are plain words from one table ---------------------------------------------

VARIABLES = (*(statistic.variable for statistic in NOTEBOOK_01_STATISTICS), "head_difference", "duration_proxy")
FAMILIES = ("tritonswmm", "swmm_only", "triton_only", "triton_loose")


def drawn_text(figure):
    """Every text the rendered figure draws (labels, ticks, legends, colour bars), not its cell-metadata label."""
    FigureCanvasAgg(figure).draw()
    texts = [text for text in figure.texts]
    for ax in figure.axes:
        texts += [ax.xaxis.label, ax.yaxis.label, ax.title, *ax.texts, *ax.get_xticklabels(), *ax.get_yticklabels()]
        if (legend := ax.get_legend()) is not None:
            texts += legend.get_texts()
    for legend in figure.legends:
        texts += legend.get_texts()
    texts += [figure._supxlabel, figure._supylabel]
    return [text for text in texts if text is not None and text.get_text()]


def _by_variable(variable):
    """Each figure type that draws the variable, on a one-element four-target link network."""
    values = np.array([[1.0], [2.0], [3.0], [4.0]])
    base = (GRID, _geometry())
    if variable == "head_difference":
        return [
            head_difference_small_multiples(*base, ["first"], values, TARGET_SET, family=TIGHT, outline=OUTLINE),
            head_difference_small_multiples(
                *base, ["first"], values, TARGET_SET, family=TIGHT, outline=OUTLINE, difference=True
            ),
        ]
    keywords = {"variable": variable}
    return [
        network_value_small_multiples(
            *base, "link", ["first"], values, TARGET_SET, family=TIGHT, outline=OUTLINE, **keywords
        ),
        network_difference_small_multiples(*base, "link", ["first"], values, TARGET_SET, outline=OUTLINE, **keywords),
        network_companion_scatter(values, values[::-1], TARGET_SET, **keywords),
        network_companion_summary(values, values[::-1], TARGET_SET, **keywords),
    ]


def test_c44_plain_labels_cover_15_variables_and_4_families():
    assert len(set(VARIABLES)) == 16  # the 14 of T40, head_difference and the duration proxy (G84)
    assert set(VARIABLES) | set(FAMILIES) <= set(PLAIN_LABELS)
    for name in (*VARIABLES, *FAMILIES):
        assert "_" not in PLAIN_LABELS[name] and PLAIN_LABELS[name] != name
    # Every variable carries its unit in parentheses, but the dimensionless pipe fullness.
    assert [name for name in VARIABLES if not PLAIN_LABELS[name].endswith(")")] == ["max_over_full_flow"]
    assert PLAIN_LABELS["hours_surcharged"] == "surcharge hours (h)"
    assert PLAIN_LABELS["tot_flooded_vol"] == "node flooding volume (10^6 L)"
    assert PLAIN_LABELS["duration_proxy"] == "duration proxy: minimum exceedance return period (years)"
    assert PLAIN_LABELS["tritonswmm"] == "TRITON-SWMM" and PLAIN_LABELS["swmm_only"] == "SWMM"
    assert len(set(PLAIN_LABELS.values())) == len(PLAIN_LABELS)  # no two names draw the same words


def test_registry_covers_notebook_family_statistic_parameter_and_member_keys():
    from fast_track_eda.figures import MEMBER_LABELS, MODEL_LABELS
    from fast_track_eda.network_figures import plain_label

    keys = (
        set(MODEL_LABELS)
        | set(MEMBER_LABELS)
        | {statistic.variable for statistic in NOTEBOOK_01_STATISTICS}
        | {threshold.variable for threshold in DEFAULT_THRESHOLDS}
        | {variable for pair in DEFAULT_PAIRED_COMPARISONS for variable in pair[:2]}
        | {"compound_threshold", "compound_share", "driver_threshold", "driver_share", "flooding_threshold_m"}
    )
    # The executed resolution notebook's declared cohort, including the unpruned member.
    assert {"full", "t0p05", "t0p1", "t0p2", "t0p5", "t1p0"} <= set(MEMBER_LABELS)
    assert keys <= PLAIN_LABELS.keys()
    assert all(plain_label(key) != key and "_" not in plain_label(key) for key in keys)
    assert plain_label("t0p75") == "0.75 m²"  # a newly declared pruning threshold needs no code change
    assert plain_label("STORM-SURGE height") == "sea level height"
    assert plain_label("SURGE-only") == "coastal-only"
    assert {PLAIN_LABELS[k] for k in MODEL_LABELS} == {"SWMM", "TRITON", "TRITON-SWMM", "TRITON-loose"}
    from .test_figures import assert_deck_names

    assert_deck_names(PLAIN_LABELS.values())


def test_agreement_map_translates_legacy_model_classes():
    for names in (
        ("neither", "loose only", "tight only", "both"),
        ("neither", "SWMM-only only", "coupled only", "both"),
    ):
        figure = duration_proxy_agreement_map(
            GRID, _geometry(), ["second", "first"], np.array([1, 2]), names, outline=OUTLINE
        )
        labels = [text.get_text() for text in figure.legends[0].get_texts()]
        assert labels == ["SWMM only", "TRITON-SWMM only"]
        from .test_figures import assert_plain_visible_text

        assert_plain_visible_text(figure)


def test_domain_total_legend_distinguishes_hydrology_and_routed_volume():
    from fast_track_eda.exchange import QUANTITIES

    point = np.arange(1.0, 5.0)
    figure = exchange_return_period_figure(
        TARGET_SET, {label: (point, point - 0.5, point + 0.5) for label in QUANTITIES.values()}
    )
    text = [t.get_text() for t in figure.axes[0].get_legend().get_texts()]
    assert "TRITON-SWMM: producer-defined hydrology total (runoff from all subcatchments; proxy)" in text
    assert "SWMM: lateral inflow at all nodes" in text
    assert "SWMM flooding at coupling nodes (actual routed volumes unavailable)" in text
    assert not any("hands to" in label or "water entering the pipes" in label.lower() for label in text)
    from .test_figures import assert_plain_visible_text

    assert_plain_visible_text(figure)


@pytest.mark.parametrize("variable", VARIABLES)
def test_c44_no_raw_variable_or_family_name_in_drawn_text(variable):
    for figure in _by_variable(variable):
        text = [" ".join(t.get_text().split()) for t in drawn_text(figure)]  # a long colour-bar label is wrapped
        assert any(PLAIN_LABELS[variable] in line for line in text), variable  # the plain words and unit are drawn
        for line in text:
            assert not any(name in line for name in (*VARIABLES, *FAMILIES)), (variable, line)
        assert variable in figure.get_label() or variable == "head_difference"  # the cell metadata keeps the raw name


def test_c44_no_raw_name_on_the_generic_network_figures():
    project = "test-project"
    result = synthetic_network(project, YEARS, exchange=True)
    grid = ProjectGrid(np.array(["storm"]), YEARS, np.arange(5), np.arange(2), "EPSG:32147", "test")
    figures = list(network_figures(result, {project: grid}, outline=OUTLINE))
    assert figures
    for _, figure in figures:
        for text in drawn_text(figure):
            assert not any(name in text.get_text() for name in (*VARIABLES, *FAMILIES)), text.get_text()


def test_c44_network_explicit_sites_12pt():
    """The six explicit sizes of this module (legends and the note) are 12 pt, where they were 'small'."""
    project = "test-project"
    result = synthetic_network(project, YEARS, exchange=True)
    grid = ProjectGrid(np.array(["storm"]), YEARS, np.arange(5), np.arange(2), "EPSG:32147", "test")
    values = np.array([[1.0], [2.0], [3.0], [4.0]])
    point = np.array([1.0, 2, 4, 8])
    figures = [figure for _, figure in network_figures(result, {project: grid}, outline=OUTLINE)]
    figures += [
        duration_proxy_map(
            GRID, _geometry(), ["second", "first"], np.array([2.0, np.inf]), family=TIGHT, outline=OUTLINE
        ),
        network_companion_summary(values, values[::-1], TARGET_SET, variable="max_flow"),
        exchange_return_period_figure(TARGET_SET, {"coupled exchange": (point, point - 0.5, point + 0.5)}),
        network_value_small_multiples(
            GRID,
            _geometry(),
            "link",
            ["first"],
            values,
            TARGET_SET,
            variable="coupling_exchange_volume_net",
            family=TIGHT,
            outline=OUTLINE,
            note=NET_EXCHANGE_CAVEAT,
        ),
        *(
            builder(
                GRID,
                _geometry(),
                ["second", "first"],
                np.array([1, 2]),
                ["both", "tight only", "loose only", "neither"],
                outline=OUTLINE,
            )
            for builder in (duration_proxy_agreement_map, proxy_flooding_comparison_map)
        ),
    ]
    sized = 0
    for figure in figures:
        FigureCanvasAgg(figure).draw()
        legends = [*figure.legends, *(ax.get_legend() for ax in figure.axes if ax.get_legend() is not None)]
        for text in [*(t for legend in legends for t in legend.get_texts()), *captions(figure)]:
            assert text.get_fontsize() >= 12, text.get_text()
            sized += 1
    assert sized >= 10  # legends of the threshold maps, the proxy, the summary, the bars and the note were all read


def _notebook_network(monkeypatch):
    """The synthetic network on a 551 by 537 cell grid, with the longest plain statistic name the notebook draws."""
    from dataclasses import replace

    monkeypatch.setitem(PLAIN_LABELS, "max_flow", PLAIN_LABELS["coupling_exchange_volume_net"])
    grid = replace(
        GRID,
        x=3697000.0 + np.arange(551) * 3.5,
        y=1060000.0 + np.arange(537) * 3.5,
    )
    result = synthetic_network(PROJECT, YEARS, exchange=True)
    geometry = result.projects[PROJECT].geometry.copy()
    for field in ("node", "vertex", "polygon"):
        geometry[f"{field}_x"] = geometry[f"{field}_x"] * 400 + 3697000
        geometry[f"{field}_y"] = geometry[f"{field}_y"] * 1000 + 1060000
    result.projects[PROJECT] = replace(result.projects[PROJECT], geometry=geometry)
    return result, grid, box(3696800, 1059600, 3698800, 1061400)


def test_network_maps_with_the_longest_labels_are_not_cut_and_no_legend_covers_the_data(monkeypatch):
    from .test_figures import assert_legends_clear_of_data, assert_saved_image_uncut

    result, grid, outline = _notebook_network(monkeypatch)
    legends, kinds = 0, set()
    for name, figure in network_figures(result, {PROJECT: grid}, outline=outline):
        legends += assert_legends_clear_of_data(figure)
        assert_saved_image_uncut(figure)
        kinds.add(name.rsplit("-", 1)[0])
    # Every kind with a colour bar and the kinds with a legend were drawn, so both checks read real figures.
    assert {"network-ci-width", "network-paired-comparison", "network-minimum-exceedance", "network-bounds"} <= kinds
    assert legends >= 4


def _standalone_figures():
    from dataclasses import replace

    grid = replace(GRID, x=3697000 + GRID.x * 400, y=1060000 + GRID.y * 1000)
    outline = box(3696800, 1059600, 3698800, 1061400)
    geometry = synthetic_network(PROJECT, YEARS, exchange=True).projects[PROJECT].geometry.copy()
    for field in ("node", "vertex", "polygon"):
        geometry[f"{field}_x"] = geometry[f"{field}_x"] * 400 + 3697000
        geometry[f"{field}_y"] = geometry[f"{field}_y"] * 1000 + 1060000
    ids = ["second", "first"]
    values = np.array([[1, 2], [2, 3], [3, 4], [4, 10.0]])
    classes = ["both", "tight only", "loose only", "neither"]
    return [
        duration_proxy_map(grid, geometry, ids, np.array([2.0, np.inf]), family=TIGHT, outline=outline),
        network_class_map(grid, geometry, "link", ids, np.array([1, 2]), classes, label="classes", outline=outline),
        exchange_return_period_figure(
            TARGET_SET, {"coupled exchange to the surface": (values[:, 0], values[:, 0] - 1, values[:, 0] + 1)}
        ),
        network_companion_summary(values, values[::-1], TARGET_SET, variable="max_flow"),
    ]


def test_the_standalone_network_maps_and_curves_draw_their_legends_outside_the_data():
    from .test_figures import assert_legends_clear_of_data, assert_saved_image_uncut

    for figure in _standalone_figures():
        assert assert_legends_clear_of_data(figure) == 1
        assert_saved_image_uncut(figure)


def test_every_network_legend_stands_a_positive_gap_clear_of_the_map_or_bars_below_it(monkeypatch):
    legends = sum(assert_legend_gap(figure) for figure in _standalone_figures())
    result, grid, outline = _notebook_network(monkeypatch)
    for _, figure in network_figures(result, {PROJECT: grid}, outline=outline):
        legends += assert_legend_gap(figure)
    assert legends >= 8  # the map legends, the class legends, the bars and the summary were all measured


def test_the_legend_gap_costs_the_figure_height_and_not_the_panel(monkeypatch):
    from fast_track_eda import figures

    def panel_and_height():
        figure = exchange_return_period_figure(
            TARGET_SET, {"coupled exchange to the surface": (np.arange(4.0), np.arange(4.0) - 1, np.arange(4.0) + 1)}
        )
        FigureCanvasAgg(figure).draw()
        return figure.axes[0].get_window_extent().height, figure.get_figheight()

    panel, height = panel_and_height()
    # The same legend with its old spacing, the one before the clear gap existed.
    monkeypatch.setattr(figures, "LEGEND_GAP_PT", LEGEND_ABOVE_PAD * TEXT_SIZE)
    old_panel, old_height = panel_and_height()
    assert panel == pytest.approx(old_panel, abs=0.1)
    assert height > old_height
