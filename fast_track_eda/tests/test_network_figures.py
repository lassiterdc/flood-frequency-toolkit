import numpy as np
import xarray as xr
from matplotlib.collections import LineCollection, PathCollection, PolyCollection
from matplotlib.colors import to_rgba

from fast_track_eda.figures import figure_cell_id, record_length_caption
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
from fast_track_eda.network_figures import network_figures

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
    figures = dict(network_figures(result, {project: grid}))

    def get(kind, tail, target=None):
        figure = figures[figure_cell_id(f"network-{kind}", (project, *tail), target)]
        if target in (10, None):
            assert record_length_caption(18) in [caption.get_text() for caption in figure.texts]
        return figure

    value = get("value", (TIGHT, LINK), 10)
    ax = value.axes[0]
    assert ax.get_xlim() == (-0.5, 4.5)
    assert ax.get_ylim() == (-0.5, 1.5)
    assert ax.get_title() == "EPSG:32147"
    links = ax.collections[0]
    assert isinstance(links, LineCollection)
    np.testing.assert_allclose(links.get_segments()[0], [[1, 0], [1.5, 1], [2, 0]])
    np.testing.assert_array_equal(links.get_array(), [4, 1])
    width = get("ci-width", (TIGHT, SUBCATCHMENT), 1).axes[0].collections[0]
    assert isinstance(width, PolyCollection)
    np.testing.assert_array_equal(width.get_array(), [1])
    same = get("contrast", (TIGHT, LOOSE, LINK), 2)
    np.testing.assert_array_equal(same.axes[0].collections[1].get_offsets(), [[1.5, 1]])
    assert "coupling plus engine" in same.texts[0].get_text()

    minimum = get("minimum-exceedance", (TIGHT, PROXY))
    assert "proxy" in minimum.texts[0].get_text()
    finite, never = minimum.axes[0].collections
    assert isinstance(finite, PathCollection)
    np.testing.assert_array_equal(finite.get_offsets(), [[0, 0], [2, 0]])
    np.testing.assert_array_equal(never.get_offsets(), [[3, 0], [1, 0]])
    np.testing.assert_array_equal(never.get_facecolors()[0], to_rgba("#969696"))
    bounds = get("bounds", (TIGHT, PROXY))
    assert "proxy" in bounds.texts[0].get_text()
    np.testing.assert_array_equal(bounds.axes[0].collections[-1].get_offsets(), [[2, 0], [3, 0], [1, 0]])
    for item in (PROXY, OVERFLOW):
        comparison = get("threshold-comparison", (TIGHT, LOOSE, item))
        assert ("proxy" in comparison.texts[0].get_text()) == (item == PROXY)
    paired = get("paired-comparison", (DEFAULT_PAIRED_COMPARISONS[0],), 10)
    assert "cross-quantity: coupled exchange versus SWMM-booked overflow" in paired.texts[0].get_text()
    assert "although SWMM overflow occurs elsewhere" in paired.axes[0].get_title()
    np.testing.assert_array_equal(paired.axes[0].collections[1].get_offsets(), [[0, 0], [3, 0]])
    agreement = get("threshold-agreement", (TIGHT, PAIR))
    assert "proxy" in agreement.texts[0].get_text()
    assert [label.get_text() for label in agreement.axes[0].get_legend().get_texts()] == [
        "neither",
        "exchange only",
        "proxy only",
        "both",
    ]
    np.testing.assert_array_equal(agreement.axes[0].collections[0].get_array(), [3, 2, 1, 0])
