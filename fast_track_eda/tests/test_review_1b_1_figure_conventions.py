"""Reviewer tests for chunk 1b.1 (C10): figure conventions DR-23, DR-28, DR-30 and DR-38, on synthetic arrays.

Migrated by chunk 1b.2 (DR-38, DR-47, DR-49): every cell map takes the study area; a colourbar serves a scale
and is no wider than the panels; the greys have no legend entry, so the T6 label of the light grey is the
``no_value_label`` text of the notebook markdown and no longer a legend entry.
"""

import inspect
import re
from dataclasses import replace

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection
from matplotlib.text import Text
from shapely import box

from fast_track_eda import figures, figures_attribution, figures_resolution, network_figures
from fast_track_eda.attribution import NetworkAttribution
from fast_track_eda.figures_attribution import (
    attribution_any_map,
    attribution_driver_map,
    attribution_eligible_map,
    attribution_fraction_panel,
    attribution_median_map,
    attribution_network_point_map,
    attribution_point_map,
    attribution_share_map,
    attribution_spread_map,
    counterfactual_fraction_map,
    depth_difference_map,
    dominance_class_map,
    exceedance_class_map,
    exceedance_share_map,
    negative_count_map,
    negative_summary_table,
    no_value_label,
    sensitivity_figure,
    t_scenario_figure,
)

from .test_figures_attribution import FAMILIES, GRID, PROJECT, result  # noqa: F401  (fixture)
from .test_network_figures import LINK, synthetic_network

OUTLINE = box(-5, -5, 35, 15)
FIRST = (PROJECT, FAMILIES[0])
DOMAIN = np.array([[True, True, True, False], [True, True, True, False]])
FULL = np.ones((2, 4), bool)


def _panels(fig):
    return [ax for ax in fig.axes if ax.get_xlabel() == "Easting"]


def _bars(fig):
    return [ax for ax in fig.axes if ax not in _panels(fig)]


def _texts(fig):
    return [text.get_text() for text in fig.findobj(Text)]


def _legends(fig):
    return [*fig.legends, *(ax.get_legend() for ax in _panels(fig) if ax.get_legend())]


def _all_attribution_figures(result):  # noqa: F811
    keywords = {"threshold": 0.01, "outline": OUTLINE, "study_area": FULL}
    figs = {}
    for rendering in ("binned", "continuous"):
        figs[f"point-{rendering}"] = attribution_point_map(result, FIRST, 1, GRID, rendering=rendering, **keywords)
        figs[f"median-{rendering}"] = attribution_median_map(result, FIRST, 1, GRID, rendering=rendering, **keywords)
        figs[f"fraction-panel-{rendering}"] = attribution_fraction_panel(
            result, FIRST, (1, 10), GRID, rendering=rendering, **keywords
        )
    for name, builder in (
        ("spread", attribution_spread_map),
        ("eligible", attribution_eligible_map),
        ("any", attribution_any_map),
        ("share", attribution_share_map),
        ("driver", attribution_driver_map),
    ):
        figs[name] = builder(result, FIRST, 1, GRID, **keywords)
    fraction = np.full((2, 4), 0.5)
    codes = np.array([[0, 1, 2, 3], [3, 2, 1, 0]], dtype=np.uint8)
    kwargs = {"label": "l", "target": 1, "outline": OUTLINE, "study_area": FULL}
    no_target = {key: value for key, value in kwargs.items() if key != "target"}  # DR-54: these two take none
    figs["counterfactual"] = counterfactual_fraction_map(
        GRID, fraction, fraction, DOMAIN, threshold=0.01, rendering="binned", **no_target
    )
    figs["depth-difference"] = depth_difference_map(
        GRID, np.full((2, 4), 0.5), [fraction] * 3, DOMAIN, threshold=0.01, rendering="continuous", **no_target
    )
    figs["exceedance"] = exceedance_class_map(GRID, codes, DOMAIN, threshold=0.01, **kwargs)
    figs["dominance"] = dominance_class_map(GRID, codes, DOMAIN, threshold=0.01, **kwargs)
    figs["exceedance-share"] = exceedance_share_map(
        GRID, [np.ones((2, 4))] * 3, [np.full((2, 4), 3)] * 3, (0.01, 0.03, 0.1), DOMAIN, **kwargs
    )
    figs["sensitivity"] = sensitivity_figure(
        GRID, [codes] * 3, (0.05, 0.1, 0.2), parameter="compound_threshold", map_kind="any", threshold=0.01, **kwargs
    )
    figs["t-scenario"] = t_scenario_figure(
        GRID, [codes] * 3, (0.01, 0.03, 0.1), map_kind="driver", domain=DOMAIN, **kwargs
    )
    figs["negative-count"] = negative_count_map(
        GRID, [np.ones((2, 4))] * 4, (0, 0.001, 0.01, 0.03), DOMAIN, label="l", outline=OUTLINE, study_area=FULL
    )
    return figs


def test_the_negative_summary_table_renders_at_most_four_rows_and_four_columns_counting_headers():
    # DR-30: "at most 4 by 4 counting headers". The table is shown as HTML; a named index adds a second header row.
    counts = {
        "cell_events": 1200,
        "cells": 300,
        "events": 40,
        "cell_events_cutoff": 200,
        "cells_cutoff": 90,
        "events_cutoff": 12,
    }
    families = ("tritonswmm", "triton_only", "triton_loose")
    html = negative_summary_table({name: counts for name in families}, cutoff=0.01).to_html()
    rows = re.findall(r"<tr\b", html)
    assert len(rows) <= 4, f"the rendered table has {len(rows)} rows, headers included"
    assert len(re.findall(r"<t[hd]>", html.split("</tr>")[1])) <= 4


def test_every_map_builder_requires_the_outline_without_a_default():
    # DR-23: each figure function takes the outline as a required argument; the argument has no default.
    builders = [
        figures.binned_hazard_map,
        figures.continuous_hazard_map,
        figures.ci_width_map,
        figures.contrast_map,
        figures.contrast_small_multiples,
        figures.contrast_pair_figure,
        figures.flooded_in_one_only_map,
        figures.flooded_in_one_only_pair_map,
        figures.map_panels,
        network_figures.network_figures,
        network_figures.network_small_multiples,
        network_figures.network_value_small_multiples,
        network_figures.network_difference_small_multiples,
        network_figures.head_difference_small_multiples,
        network_figures.duration_proxy_map,
        network_figures.network_class_map,
        network_figures.duration_proxy_agreement_map,
        network_figures.proxy_flooding_comparison_map,
        figures_attribution.attribution_point_map,
        figures_attribution.attribution_median_map,
        figures_attribution.attribution_spread_map,
        figures_attribution.attribution_eligible_map,
        figures_attribution.attribution_any_map,
        figures_attribution.attribution_share_map,
        figures_attribution.attribution_driver_map,
        figures_attribution.attribution_fraction_panel,
        figures_attribution.attribution_network_point_map,
        figures_attribution.counterfactual_fraction_map,
        figures_attribution.depth_difference_map,
        figures_attribution.exceedance_class_map,
        figures_attribution.dominance_class_map,
        figures_attribution.exceedance_share_map,
        figures_attribution.sensitivity_figure,
        figures_attribution.t_scenario_figure,
        figures_attribution.negative_count_map,
    ]
    for builder in builders:
        parameter = inspect.signature(builder).parameters.get("outline")
        assert parameter is not None, builder.__name__
        assert parameter.default is inspect.Parameter.empty, builder.__name__


def test_every_figure_that_draws_a_depth_or_attribution_grid_requires_the_study_area_without_a_default():
    # DR-47 (6), DR-49: a boolean (y, x) study area is a required argument of every cell map.
    builders = [
        figures.binned_hazard_map,
        figures.continuous_hazard_map,
        figures.ci_width_map,
        figures.contrast_map,
        figures.contrast_small_multiples,
        figures.contrast_pair_figure,
        figures.flooded_in_one_only_map,
        figures.flooded_in_one_only_pair_map,
        figures.flooded_area_plot,
        figures.map_panels,
        figures_attribution.attribution_point_map,
        figures_attribution.attribution_median_map,
        figures_attribution.attribution_spread_map,
        figures_attribution.attribution_eligible_map,
        figures_attribution.attribution_any_map,
        figures_attribution.attribution_share_map,
        figures_attribution.attribution_driver_map,
        figures_attribution.attribution_fraction_panel,
        figures_attribution.counterfactual_fraction_map,
        figures_attribution.depth_difference_map,
        figures_attribution.exceedance_class_map,
        figures_attribution.dominance_class_map,
        figures_attribution.exceedance_share_map,
        figures_attribution.sensitivity_figure,
        figures_attribution.t_scenario_figure,
        figures_attribution.negative_count_map,
        figures_resolution.member_depth_small_multiple,
        figures_resolution.depth_difference_small_multiple,
        figures_resolution.member_difference_small_multiple,
        figures_resolution.cross_experiment_small_multiple,
        figures_resolution.interval_width_small_multiple,
        figures_resolution.flooded_in_one_only_resolution_map,
        figures_resolution.flooded_area_by_bin_plot,
    ]
    for builder in builders:
        parameter = inspect.signature(builder).parameters.get("study_area")
        assert parameter is not None, builder.__name__
        assert parameter.default is inspect.Parameter.empty, builder.__name__


def test_no_attribution_map_lists_a_class_labelled_unclassified(result):  # noqa: F811
    for name, fig in _all_attribution_figures(result).items():
        labels = [text.get_text() for legend in _legends(fig) for text in legend.get_texts()]
        assert not [label for label in labels if "unclassified" in label.lower()], name


def test_a_value_map_of_a_full_domain_with_every_value_present_has_no_legend_at_all(result):  # noqa: F811
    # DR-23 (5) and DR-38: a legend lists only classes present in the plotted array; with none present there is none.
    plane = np.full((3, 2, 4), 0.5, dtype=np.float32)
    counts = np.full((2, 4), 3, "u1")

    def fill(entry):
        # The eligible count lives on the attribute and, in a result that carries T27 variants, on the base
        # variant the map reads; set both so the property holds whichever source the map follows.
        variants = {name: counts if name.startswith("eligible") else array for name, array in entry.variants.items()}
        kwargs = {"variants": variants} if hasattr(entry, "variants") else {}
        return replace(entry, median=plane, spread=plane, point=plane, eligible=counts, **kwargs)

    full = replace(
        result,
        families={key: fill(entry) for key, entry in result.families.items()},
        domains={n: FULL for n in FAMILIES},
    )
    keywords = {"threshold": 0.01, "outline": OUTLINE, "study_area": FULL}
    figs = [
        attribution_point_map(full, FIRST, 1, GRID, rendering="binned", **keywords),
        attribution_median_map(full, FIRST, 1, GRID, rendering="continuous", **keywords),
        attribution_spread_map(full, FIRST, 1, GRID, **keywords),
        attribution_eligible_map(full, FIRST, 1, GRID, **keywords),
    ]
    for fig in figs:
        assert not _legends(fig)
        assert not [text for text in _texts(fig) if "outside domain" in text]


def test_the_network_point_map_has_no_legend_when_every_element_is_eligible(result):  # noqa: F811
    network = synthetic_network(PROJECT, GRID.coverage_years, exchange=False)
    fractions = np.array([[0.5, 0.25], [0.125, 0.75], [0.0, -0.5]], dtype=np.float32)
    shaped = replace(result, network={(FAMILIES[0], LINK, 1): NetworkAttribution(fractions, np.zeros(2, dtype=int))})
    key = (PROJECT, FAMILIES[0], "link", "max_flow")
    fig = attribution_network_point_map(shaped, network, key, 1, GRID, outline=OUTLINE)
    assert not _legends(fig)


def test_every_colourbar_is_no_wider_than_the_panel_grid(result):  # noqa: F811
    for name, fig in _all_attribution_figures(result).items():
        FigureCanvasAgg(fig).draw()
        panels = _panels(fig)
        grid_width = max(ax.get_position().x1 for ax in panels) - min(ax.get_position().x0 for ax in panels)
        for bar in _bars(fig):
            assert bar.get_position().width <= grid_width + 1e-9, name


def test_every_new_attribution_figure_draws_the_outline_once_per_panel_as_a_black_line(result):  # noqa: F811
    for name, fig in _all_attribution_figures(result).items():
        for ax in _panels(fig):
            lines = [
                c
                for c in ax.collections
                if isinstance(c, LineCollection) and np.allclose(c.get_edgecolor(), (0, 0, 0, 1))
            ]
            assert len(lines) == 1, name
        for legend in _legends(fig):
            assert len(legend.get_lines()) == 0, name


def test_the_empty_class_label_carries_the_threshold_of_the_map_in_the_markdown_not_a_legend(result):  # noqa: F811
    # T6 and DR-47 (5): the label carries the flooding threshold of the map, in metres, for the markdown above the
    # figure; the grey it names has no legend entry.
    assert no_value_label("point", 0.03) == "X-year combined depth below 0.03 m"
    assert no_value_label("ci", 0.1) == "X-year combined depth below 0.1 m"
    keywords = {"rendering": "binned", "outline": OUTLINE, "study_area": FULL}
    point = attribution_point_map(result, FIRST, 1, GRID, threshold=0.03, **keywords)
    median = attribution_median_map(result, FIRST, 1, GRID, threshold=0.1, **keywords)
    assert not _legends(point) and not _legends(median)
    with pytest.raises(ValueError, match="positive and finite"):
        attribution_point_map(result, FIRST, 1, GRID, threshold=0.0, **keywords)


def test_an_exact_fraction_of_one_is_painted_in_the_top_bin_not_the_over_colour_in_float32():
    from matplotlib.colors import to_rgb

    from fast_track_eda.figures import FRACTION_OVER_COLOR, fraction_scale

    for compound in (False, True):
        scale = fraction_scale("binned", compound=compound)
        for dtype in (np.float32, np.float64):
            one, above = (scale.cmap(scale.norm(np.array([v], dtype=dtype)))[0] for v in (1.0, 1.01))
            assert tuple(one[:3]) != to_rgb(FRACTION_OVER_COLOR), dtype
            assert tuple(above[:3]) == to_rgb(FRACTION_OVER_COLOR), dtype


def test_the_binned_difference_scale_paints_a_float32_edge_value_and_its_negative_as_mirror_images():
    # DR-23: difference bins are symmetric at 0.01, 0.1 and 0.3 m. A float32 value is binned by its own value, so
    # +v and -v are painted in bins at the same distance from the middle bin (an under-range value takes the
    # lowest colour and an over-range value the highest).
    from fast_track_eda.figures import DIFFERENCE_EDGES, difference_scale

    scale = difference_scale("binned")
    middle, top = 3, scale.cmap.N - 1

    def painted(value):
        code = int(scale.norm(np.array([value]))[0])
        return min(max(code, 0), top)

    for edge in DIFFERENCE_EDGES[3:]:
        value = np.float32(edge)
        assert painted(value) - middle == middle - painted(-value), edge
