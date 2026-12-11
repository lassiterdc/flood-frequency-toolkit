"""Figure data and layout checks; no model runs, source layers, or notebook dependencies."""

import re
from dataclasses import replace
from io import BytesIO

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.text import Text
from PIL import Image
from shapely.geometry import box

from fast_track_eda.figures import LEGEND_GAP_PT, figure_png
from fast_track_eda.figures_exposure import (
    TECHNICAL_NOTE,
    class_confusion_figure,
    cover_sensitivity_figure,
    depth_class_map,
    distance_band_map,
    exposure_frequency_figure,
    feature_count_figure,
    feature_exposure_figure,
    stratum_statistics_figure,
    unit_exposure_map,
)
from fast_track_eda.hazard import ProjectGrid
from fast_track_eda.spatial_eda import DISTANCE_EDGES_M, SENSITIVITY_DISTANCE_EDGES_M, BinnedDifference

GRID = ProjectGrid(np.array(["event"]), (2001,), np.arange(3) * 2.0, np.arange(2)[::-1] * 3.0, "EPSG:32147", "test")
OUTLINE = box(-1, -1.5, 5, 4.5)
STUDY = np.array([[True, True, False], [True, True, True]])


def _spatial():
    ref = np.array([[[0, 1, -1], [2, 3, -1]]])
    member = np.array([[[1, 1, -1], [1, 3, 0]]])
    band = np.array([[0, 1, -1], [2, 3, 4]])
    rows = []
    for code in range(-1, 4):
        for b in range(5):
            n = 0 if b == 4 else 20 if b == 0 else 200
            rows.append(
                dict(
                    target=2.0,
                    ref_class=code,
                    band=b,
                    n_valid=n,
                    n_invalid=3 if code == -1 else 0,
                    interpreted=n >= 100,
                    share_shallower=0.2,
                    share_deeper=0.1,
                    share_shallower_lower=0.3,
                    share_shallower_upper=0.4,
                    share_deeper_lower=0.05,
                    share_deeper_upper=0.15,
                    median_diff_m=-0.02,
                    mean_diff_m=0.03,
                    false_dry=0.05 if code > 0 else np.nan,
                    false_wet=0.07 if code == 0 else np.nan,
                )
            )
    return BinnedDifference(
        "Pruned", "Full", (2.0,), (2.0,), pd.DataFrame(rows), ref, member, np.zeros_like(ref), band, 6.0
    )


def _aggregate():
    rows = []
    # Unequal areas; an unweighted mean gives 0.5, not the weighted 0.1.
    for cover, any_cell in [("f_min=0", 10.0), ("f_min=0.5", 0.0), ("centre", 0.0)]:
        rows += [
            dict(
                unit="a",
                threshold_m=0.01,
                cover=cover,
                measure_clipped=10.0,
                exposed_measure_any_cell=any_cell,
                exposed_measure=10.0,
                valid_measure=10.0,
                interpret=True,
            ),
            dict(
                unit="b",
                threshold_m=0.01,
                cover=cover,
                measure_clipped=90.0,
                exposed_measure_any_cell=0.0,
                exposed_measure=0.0,
                valid_measure=40.0,
                interpret=False,
            ),
        ]
    return pd.DataFrame(rows)


def _render(fig):
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    # Locators also create tick artists beyond the view; these are not drawn by Matplotlib.
    hidden = set()
    for ax in fig.axes:
        if not ax.get_visible():
            hidden.update(ax.findobj(Text))
        for axis in (ax.xaxis, ax.yaxis):
            low, high = sorted(axis.get_view_interval())
            for tick in axis.get_major_ticks():
                if not low <= tick.get_loc() <= high:
                    hidden.update((tick.label1, tick.label2))
        low, high = ax.get_ylim()
        for container in ax.containers:
            values = container.datavalues[np.isfinite(container.datavalues)]
            assert np.all((values >= low) & (values <= high))
    texts = [t for t in fig.findobj(Text) if t.get_visible() and t.get_text() and t not in hidden]
    boxes = [t.get_window_extent(canvas.get_renderer()) for t in texts]
    for i, a in enumerate(boxes):
        for b in boxes[i + 1 :]:
            assert min(a.x1, b.x1) - max(a.x0, b.x0) <= 3 or min(a.y1, b.y1) - max(a.y0, b.y0) <= 3
    assert min(t.get_fontsize() for t in texts) >= 12
    png = Image.open(BytesIO(figure_png(fig))).convert("RGBA")
    alpha = np.asarray(png)[..., 3]
    assert not any(np.any(edge) for edge in (alpha[0], alpha[-1], alpha[:, 0], alpha[:, -1]))
    return fig


def _physical_aspect(ax):
    origin, x, y = ax.transData.transform([(0, 0), (1, 0), (0, 1)])
    assert np.linalg.norm(x - origin) == pytest.approx(np.linalg.norm(y - origin), rel=1e-10)


def test_depth_and_band_maps_keep_unknown_outside_and_equal_physical_scale():
    result = _spatial()
    depth = _render(depth_class_map(GRID, result, 2.0, outline=OUTLINE, study_area=STUDY))
    band = _render(distance_band_map(GRID, {"Pruned": result}, outline=OUTLINE, study_area=STUDY))
    for fig in (depth, band):
        for ax in fig.axes:
            _physical_aspect(ax)
            assert ax.get_xlim() == pytest.approx((-1, 5))
            assert sorted(ax.get_ylim()) == pytest.approx([-1.5, 4.5])
            data = ax.collections[0].get_array()
            assert np.ma.getmaskarray(data).ravel()[2]
    assert np.ma.getmaskarray(depth.axes[0].collections[0].get_array()).ravel()[5]
    assert not np.ma.getmaskarray(depth.axes[1].collections[0].get_array()).ravel()[5]


def test_confusion_preserves_counts_and_unknown_population():
    fig = _render(class_confusion_figure(_spatial(), 2.0, study_area=STUDY))
    heights = np.array([c.datavalues for c in fig.axes[0].containers])
    np.testing.assert_array_equal(heights, [[0, 0, 0, 0], [1, 1, 1, 0], [0, 0, 0, 0], [0, 0, 0, 1]])
    assert "1 cells excluded" in fig.axes[0].get_title()


def test_spatial_statistics_show_gaps_exact_bounds_and_coverage_counts():
    result = _spatial()
    material = _render(stratum_statistics_figure(result, 2.0, metric="material"))
    ax = material.axes[0]
    np.testing.assert_allclose(ax.containers[0].datavalues, [np.nan, 0.2, 0.2, 0.2, np.nan], equal_nan=True)
    assert ax.collections[0].get_segments()[0][:, 1] == pytest.approx([0.3, 0.4])
    coverage = _render(stratum_statistics_figure(result, 2.0, metric="coverage"))
    assert coverage.axes[4].containers[1].datavalues.sum() == 15
    assert coverage.axes[4].containers[0].datavalues.sum() == 620


def test_exposure_grouped_bars_use_clipped_measure_not_mean_or_valid_denominator():
    frame = _aggregate()
    fig = _render(feature_exposure_figure({"Full": frame}, 1.0, layer="Footprints", measure="area", cover="f_min=0"))
    assert [ax.containers[0].datavalues[0] for ax in fig.axes] == pytest.approx([0.1, 0.1, 0.5])
    assert all(ax.get_ylim() == (0, 1) for ax in fig.axes)
    sensitivity = _render(cover_sensitivity_figure(frame, 1.0, layer="Footprints", member="Full", measure="area"))
    assert [c.datavalues[0] for c in sensitivity.axes[0].containers] == pytest.approx([0.1, 0, 0])


def test_feature_counts_keep_unknown_and_equivalent_counts_separate():
    frame = pd.DataFrame(
        [
            dict(
                cover="f_min=0",
                threshold_m=0.01,
                n_features=19,
                n_exposed=4,
                n_not_exposed=13,
                n_unknown=2,
                equivalent_exposed_count=2.3,
            )
        ]
    )
    fig = _render(feature_count_figure({"Full": frame}, 1.0, layer="Buildings", cover="f_min=0"))
    assert [ax.containers[0].datavalues[0] for ax in fig.axes] == pytest.approx([4, 13, 2, 2.3])
    assert all(ax.get_ylim()[0] == 0 and ax.get_ylim()[1] >= 13 for ax in fig.axes)
    assert "19 clipped features per member" in fig.legends[0].get_title().get_text()


def test_unit_map_shows_coverage_of_uninterpreted_unit_and_masks_missing_unit():
    units = gpd.GeoDataFrame(
        {"id": ["a", "b", "c"]},
        geometry=[box(-1, -1.5, 1, 4.5), box(1, -1.5, 3, 4.5), box(3, -1.5, 5, 4.5)],
        crs="EPSG:32147",
    )
    fig = _render(
        unit_exposure_map(
            GRID,
            units,
            _aggregate(),
            1.0,
            layer="Footprints",
            member="Full",
            measure="area",
            threshold=0.01,
            cover="f_min=0",
            outline=OUTLINE,
            unit_column="id",
        )
    )
    for ax in fig.axes[:3]:
        _physical_aspect(ax)
        assert ax.get_xlim() == pytest.approx((-1, 5))
    weighted, valid = [ax.collections[0].get_facecolors() for ax in fig.axes[1:3]]
    np.testing.assert_allclose(weighted[1], weighted[2])
    assert not np.allclose(valid[1], valid[2])
    np.testing.assert_allclose(valid[2], weighted[2])


def test_event_frequency_keeps_paired_member_difference_and_point_only_gaps():
    rows = []
    for kind, member, points in [
        ("member", "Full", [5, 6]),
        ("member", "Pruned", [7, 4]),
        ("minus Full", "Pruned", [2, -2]),
    ]:
        for target, point in zip([1.0, 5.0], points, strict=True):
            rows.append(
                dict(
                    kind=kind,
                    member=member,
                    group="all",
                    cover="f_min=0",
                    threshold_m=0.01,
                    return_period_years=target,
                    point=point,
                    lower=point - 1 if target == 1 else np.nan,
                    upper=point + 1 if target == 1 else np.nan,
                )
            )
    fig = _render(
        exposure_frequency_figure(
            pd.DataFrame(rows),
            layer="Roads",
            quantity="Weighted exposed length",
            unit="m",
            threshold=0.01,
            cover="f_min=0",
        )
    )
    ax = fig.axes[1]
    assert ax.containers[0].datavalues == pytest.approx([2, -2])
    assert len(ax.collections[0].get_segments()) == 1
    assert ax.collections[0].get_segments()[0][:, 1] == pytest.approx([1, 3])
    assert "per-event" in fig.get_label()
    assert "not independently verified" in TECHNICAL_NOTE and "no raw inputs are published" in TECHNICAL_NOTE


def _plain_text(fig):
    _render(fig)
    texts = [t.get_text() for t in fig.findobj(Text) if t.get_visible() and t.get_text()]
    assert not [t for t in texts if re.search(r"\b(?:\w+_\w+|t\d+p\d+)\b", t)]
    return "\n".join(texts)


def _assert_heading_clearance(fig):
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    renderer = canvas.get_renderer()
    legend_bottom = fig.legends[0].get_window_extent(renderer).y0
    heading_top = max(ax.title.get_window_extent(renderer).y1 for ax in fig.axes if ax.get_visible())
    assert legend_bottom - heading_top >= renderer.points_to_pixels(LEGEND_GAP_PT) - 0.01


def test_spatial_builders_use_plain_member_names():
    result = replace(_spatial(), member="norfolk_resolution_t1p0", reference="full")
    figures = [
        depth_class_map(GRID, result, 2, outline=OUTLINE, study_area=STUDY),
        distance_band_map(GRID, {"t1p0": result}, outline=OUTLINE, study_area=STUDY),
        class_confusion_figure(result, 2, study_area=STUDY),
    ]
    for i, fig in enumerate(figures):
        text = _plain_text(fig)
        assert "1.00 m²" in text
        if i != 1:
            assert "Full network" in text


@pytest.mark.parametrize("metric", ("material", "crossing", "depth", "coverage"))
@pytest.mark.parametrize("edges", (DISTANCE_EDGES_M, SENSITIVITY_DISTANCE_EDGES_M))
def test_strata_plain_member_names_and_legend_heading_clearance(metric, edges):
    result = replace(_spatial(), member="norfolk_resolution_t1p0", reference="full")
    fig = stratum_statistics_figure(result, 2, metric=metric, edges_m=edges)
    text = _plain_text(fig)
    assert "1.00 m²" in text and "Full network" in text
    _assert_heading_clearance(fig)
    assert Image.open(BytesIO(figure_png(fig))).height <= 700


def test_exposure_builders_use_plain_layers_members_and_cover_rules():
    frame = _aggregate()
    members = ("full", "t0p05", "t0p1", "t0p2", "t0p5", "t1p0")
    frames = dict.fromkeys(members, frame)
    counts = frame[frame["unit"] == "a"].assign(
        n_features=2, n_exposed=1, n_not_exposed=0, n_unknown=1, equivalent_exposed_count=0.5
    )
    count_frames = {m: counts.assign(n_features=2 + i) for i, m in enumerate(members)}
    units = gpd.GeoDataFrame(
        {"id": ["a", "b"]}, geometry=[box(-1, -1.5, 1, 4.5), box(1, -1.5, 5, 4.5)], crs="EPSG:32147"
    )
    share = feature_exposure_figure(frames, 2, layer="vgin_building_footprints", measure="area", cover="f_min=0")
    count = feature_count_figure(count_frames, 2, layer="vgin_parcels", cover="f_min=0.5")
    for fig, layer, cover in [
        (share, "Building footprints", "Any covered cell"),
        (count, "Parcels", "At least half cell cover"),
    ]:
        text = _plain_text(fig)
        _assert_heading_clearance(fig)
        for label in ("Full network", "0.05 m²", "0.10 m²", "0.20 m²", "0.50 m²", "1.00 m²", layer, cover):
            assert label in text
    sensitivity = cover_sensitivity_figure(frame, 2, layer="tiger_2020_block_groups", member="t0p2", measure="area")
    text = _plain_text(sensitivity)
    for label in (
        "Census block groups",
        "0.20 m²",
        "Any covered cell",
        "At least half cell cover",
        "Cell center in polygon",
    ):
        assert label in text
    unit = unit_exposure_map(
        GRID,
        units,
        frame,
        2,
        layer="tiger_2020_tracts",
        member="t0p5",
        measure="area",
        threshold=0.01,
        cover="centre",
        outline=OUTLINE,
        unit_column="id",
    )
    text = _plain_text(unit)
    assert all(label in text for label in ("Census tracts", "0.50 m²", "Cell center in polygon"))


@pytest.mark.parametrize(
    ("quantity", "unit", "layer", "label", "expected"),
    [
        (
            "equivalent_count",
            "equivalent features",
            "tiger_2020_blocks",
            "Census blocks",
            "Equivalent number of features exposed",
        ),
        ("exposed_measure", "m²", "vgin_building_footprints", "Building footprints", "Weighted exposed area (m²)"),
        (
            "weighted exposed measure",
            "m",
            "vgin_road_centerlines",
            "VGIN road centerlines",
            "Weighted exposed length (m)",
        ),
        ("valid_measure", "m", "tiger_secondary_roads", "TIGER secondary roads", "Valid (finite-depth) length (m)"),
        ("finite valid measure", "m²", "vgin_parcels", "Parcels", "Valid (finite-depth) area (m²)"),
        (
            "exposed equivalent count",
            "equivalent features",
            "tiger_local_roads",
            "TIGER local roads",
            "Equivalent number of features exposed",
        ),
    ],
)
def test_frequency_display_labels(quantity, unit, layer, label, expected):
    frequency = pd.DataFrame(
        [
            dict(
                kind=kind,
                member=member,
                group="all",
                cover="f_min=0",
                threshold_m=0.01,
                return_period_years=target,
                point=point,
                lower=point - 1,
                upper=point + 1,
            )
            for kind, member, point in (("member", "full", 5), ("member", "t0p05", 7), ("minus full", "t0p05", 2))
            for target in (1, 2)
        ]
    )
    figure = exposure_frequency_figure(
        frequency, layer=layer, quantity=quantity, unit=unit, threshold=0.01, cover="f_min=0"
    )
    text = _plain_text(figure)
    assert label in text and "Full network" in text and "0.05 m²" in text
    _assert_heading_clearance(figure)
    assert expected in " ".join(figure.axes[0].get_ylabel().split())


@pytest.mark.parametrize("metric", ("material", "crossing", "depth", "coverage"))
@pytest.mark.parametrize("edges", (DISTANCE_EDGES_M, SENSITIVITY_DISTANCE_EDGES_M))
def test_every_stratum_legend_entry_is_one_line_and_clear_of_the_panels(metric, edges):
    from .test_network_figures import assert_legend_gap

    result = replace(_spatial(), member="norfolk_resolution_t1p0", reference="full")
    fig = stratum_statistics_figure(result, 2, metric=metric, edges_m=edges)
    assert assert_legend_gap(fig) == 1
    entries = [t.get_text() for t in fig.legends[0].get_texts()]
    assert len(entries) == 2 and not [entry for entry in entries if "\n" in entry]


def test_the_material_difference_entries_keep_their_unit_on_their_line():
    result = replace(_spatial(), member="norfolk_resolution_t1p0", reference="full")
    fig = stratum_statistics_figure(result, 2, metric="material")
    entries = [t.get_text() for t in fig.legends[0].get_texts()]
    assert entries == ["Member shallower (> 0.1 m)", "Member deeper (> 0.1 m)"]


def test_the_depth_class_agreement_legend_shows_every_swatch_in_a_balanced_grid():
    from .test_figures import assert_swatches_visible
    from .test_network_figures import assert_legend_gap

    fig = class_confusion_figure(replace(_spatial(), member="t1p0", reference="full"), 2, study_area=STUDY)
    assert assert_legend_gap(fig) == 1
    legend = fig.legends[0]
    entries = [t.get_text() for t in legend.get_texts()]
    assert len(entries) == 4 and not [entry for entry in entries if "\n" in entry]
    assert legend._ncols in (2, 4)  # one row or a 2 by 2 grid, never a lone entry on a second row
    assert assert_swatches_visible(fig) == 4
    pale_class = fig.axes[0].containers[1]  # the class 0.01 to under 0.1 m, drawn in a near-background fill
    assert pale_class.patches and all(b.get_linewidth() > 0 and b.get_edgecolor()[3] > 0 for b in pale_class)


def test_every_exposure_map_and_bar_legend_clears_the_panels_and_shows_its_swatches():
    from .test_figures import assert_swatches_visible
    from .test_network_figures import assert_legend_gap

    result = replace(_spatial(), member="norfolk_resolution_t1p0", reference="full")
    frame = _aggregate()
    figures = [
        depth_class_map(GRID, result, 2, outline=OUTLINE, study_area=STUDY),
        distance_band_map(GRID, {"t1p0": result}, outline=OUTLINE, study_area=STUDY),
        feature_exposure_figure(
            {"full": frame, "t0p1": frame}, 2, layer="vgin_parcels", measure="area", cover="f_min=0"
        ),
        cover_sensitivity_figure(frame, 2, layer="vgin_parcels", member="t0p2", measure="area"),
    ]
    for fig in figures:
        assert assert_legend_gap(fig) >= 1
        assert_swatches_visible(fig)
