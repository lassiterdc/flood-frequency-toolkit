"""Independent oracles for the Notebook 06 display boundary."""

import pandas as pd
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.text import Text

from fast_track_eda.figures import figure_png
from fast_track_eda.figures_exposure import exposure_frequency_figure


@pytest.mark.parametrize(
    ("quantity", "prose", "unit", "layer", "plain_layer", "expected"),
    [
        (
            "equivalent_count",
            "exposed equivalent count",
            "equivalent features",
            "vgin_building_footprints",
            "Building footprints",
            "Equivalent number of features exposed",
        ),
        (
            "exposed_measure",
            "weighted exposed measure",
            "m",
            "vgin_road_centerlines",
            "VGIN road centerlines",
            "Weighted exposed length (m)",
        ),
        (
            "valid_measure",
            "finite valid measure",
            "m²",
            "vgin_parcels",
            "Parcels",
            "Valid (finite-depth) area (m²)",
        ),
    ],
)
def test_frequency_display_aliases_preserve_complete_render(quantity, prose, unit, layer, plain_layer, expected):
    members = ("full", "t0p05", "t0p1", "t0p2", "t0p5", "t1p0")
    rows = []
    for i, member in enumerate(members):
        for kind in (["member"] if i == 0 else ["member", "minus full"]):
            for target in (1, 2, 5, 10):
                point = target + i if kind == "member" else i
                rows.append(
                    dict(
                        member=member,
                        kind=kind,
                        group="all",
                        threshold_m=0.01,
                        cover="f_min=0",
                        return_period_years=target,
                        point=point,
                        lower=point - 0.5 if target <= 2 else float("nan"),
                        upper=point + 0.5 if target <= 2 else float("nan"),
                    )
                )
    data = pd.DataFrame(rows)
    prefixed = data.assign(
        member="norfolk_resolution_" + data.member,
        kind=data.kind.replace({"minus full": "minus norfolk_resolution_full"}),
    )
    options = dict(unit=unit, threshold=0.01, cover="f_min=0")
    figure = exposure_frequency_figure(data, layer=plain_layer, quantity=prose, **options)
    aliased = exposure_frequency_figure(prefixed, layer=layer, quantity=quantity, **options)
    # The identifier vocabulary must change neither visible labels nor the data/color grouping.
    assert figure_png(figure) == figure_png(aliased)
    canvas = FigureCanvasAgg(figure)
    canvas.draw()
    renderer = canvas.get_renderer()
    assert [" ".join(ax.get_ylabel().split()) for ax in figure.axes] == [expected, expected]
    assert [text.get_text() for text in figure.legends[0].get_texts()] == [
        "Full network",
        "0.05 m²",
        "0.10 m²",
        "0.20 m²",
        "0.50 m²",
        "1.00 m²",
    ]
    assert "Full network" in figure.axes[1].get_title()
    assert figure.legends[0].get_window_extent(renderer).y0 > max(
        ax.title.get_window_extent(renderer).y1 for ax in figure.axes
    )
    texts = [text for text in figure.findobj(Text) if text.get_visible() and text.get_text()]
    assert min(text.get_fontsize() for text in texts) >= 12
