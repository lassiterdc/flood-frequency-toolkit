"""Reviewer checks for chunk 3d.2 (C44, DR-73, DR-74): plain drawn labels and the readable rank figure."""

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.text import Text

from fast_track_eda.figures_resolution import network_comparison_map, rank_agreement_figure, rank_axis_bottom
from fast_track_eda.network_figures import PLAIN_LABELS, plain_label
from fast_track_eda.resolution import RankAgreement, compare_elements

from .test_figures_resolution import GRID, NODES, OUTLINE


def _drawn(figure):
    FigureCanvasAgg(figure).draw()
    return [text for text in figure.findobj(Text) if text.get_text().strip() and text.get_visible()]


def _comparison():
    return compare_elements(
        list("ABCD"),
        [[1.0, 2.0, 3.0, 4.0]],
        list("ACD"),
        [[1.5, np.nan, 4.5]],
        reference="full",
        member="pruned",
        panels=(1.0,),
    )


def _colour_bar_labels(figure):
    return [ax.get_xlabel() or ax.get_ylabel() for ax in figure.axes if ax.get_xlabel() != "Easting"]


def test_a_duration_proxy_difference_colour_bar_still_names_the_proxy_unit():
    """DR-44 draws the head-or-proxy difference for every pruned member; a proxy pair is in years (PROXY_UNIT).

    Before this chunk the caller passed unit="years" and the colour bar carried it; DR-74 says every drawn
    statistic name carries its unit, and the proxy is drawn by the same function.
    """
    figure = network_comparison_map(
        GRID, NODES, "node", _comparison(), variable="duration_proxy", label="pruned minus full", outline=OUTLINE
    )
    labels = " ".join(_colour_bar_labels(figure))
    assert "years" in labels, labels
    assert "duration_proxy" not in labels


@pytest.mark.parametrize("rho", [[0.91, 0.95, 0.99], [1.0, 1.0, 1.0], [-1.0, -0.2, 0.3], [-0.5, 0.2, 0.4]])
def test_rank_axis_is_the_multiple_of_a_hundredth_below_the_smallest_rho_and_ends_at_one(rho):
    series = {"t0p1": tuple(RankAgreement(value, 40) for value in rho)}
    figure = rank_agreement_figure(series, (1.0, 2.0, 5.0), label="rank")
    low, high = figure.axes[0].get_ylim()
    smallest = min(rho)
    assert high == 1.0
    assert low == rank_axis_bottom(rho) == max(-1.0, np.floor(round((smallest - 0.02) * 100, 6)) / 100)
    assert low <= smallest - 0.02 + 1e-9 or low == -1.0
    assert smallest - 0.02 - low < 0.01 + 1e-9 or low == -1.0  # the largest such multiple, not a looser one
    assert [line for line in figure.axes[0].lines if line.get_linestyle() == "--" and set(line.get_ydata()) == {1.0}]


def test_rank_figure_with_every_point_unavailable_still_draws_with_the_full_axis():
    series = {"t0p1": (RankAgreement(None, 2, "fewer than three shared elements (2)"),) * 3}
    figure = rank_agreement_figure(series, (1.0, 2.0, 5.0), label="rank")
    assert figure.axes[0].get_ylim() == (-1.0, 1.0)
    assert "fewer than three" in figure.get_label()
    assert [t.get_text() for t in figure.axes[0].get_legend().get_texts()] == ["0.10 m² (2 shared elements)"]


def test_every_text_the_rank_figure_draws_is_12pt_or_more_and_none_is_a_raw_count():
    series = {
        "t0p1": (RankAgreement(0.93, 38), RankAgreement(0.88, 40), RankAgreement(None, 3, "constant")),
        "t0p2": (RankAgreement(0.71, 30),) * 3,
    }
    for panels in ((1.0, 2.0, 5.0), ("a", "b", "c")):
        figure = rank_agreement_figure(series, panels, label="rank")
        texts = _drawn(figure)
        assert texts
        assert min(text.get_fontsize() for text in texts) >= 12, [(t.get_text(), t.get_fontsize()) for t in texts]
        assert not [text.get_text() for text in texts if "n=" in text.get_text()]


def test_an_unknown_statistic_is_drawn_without_underscores_and_a_known_one_with_its_unit():
    assert "_" not in plain_label("some_future_statistic")
    assert plain_label("hours_surcharged") == PLAIN_LABELS["hours_surcharged"] == "surcharge hours (h)"


def test_the_sixteen_drawn_variables_each_carry_their_unit_and_the_proxy_unit_is_the_landed_one():
    from fast_track_eda.products import NOTEBOOK_01_STATISTICS
    from fast_track_eda.resolution import HEAD, HEAD_UNIT, PROXY_UNIT

    variables = (*(statistic.variable for statistic in NOTEBOOK_01_STATISTICS), "head_difference", "duration_proxy")
    assert len(set(variables)) == 16 and set(variables) <= set(PLAIN_LABELS)
    assert [name for name in variables if "(" not in PLAIN_LABELS[name]] == ["max_over_full_flow"]
    assert PLAIN_LABELS["duration_proxy"].endswith(f"({PROXY_UNIT})")
    assert PLAIN_LABELS["head_difference"].endswith(f"({HEAD_UNIT})") and HEAD == "head difference"
    assert not [name for name in variables if "_" in PLAIN_LABELS[name]]


@pytest.mark.parametrize("variable", ["duration_proxy", "head_difference"])
def test_the_head_or_proxy_difference_draws_its_metric_and_unit_without_a_raw_name(variable):
    figure = network_comparison_map(
        GRID, NODES, "node", _comparison(), variable=variable, label="pruned minus full", outline=OUTLINE
    )
    drawn = " | ".join(" ".join(text.get_text().split()) for text in _drawn(figure))  # a narrow bar wraps its name
    assert f"Difference in {PLAIN_LABELS[variable]}" in drawn
    assert variable not in drawn
