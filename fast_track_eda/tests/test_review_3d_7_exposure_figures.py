"""Independent rendering oracles for the spatial/exposure figure builders."""

import geopandas as gpd
import matplotlib as mpl
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from matplotlib.backends.backend_agg import FigureCanvasAgg
from shapely.geometry import MultiPolygon, box

from fast_track_eda import exposure_layers as ex
from fast_track_eda.figures import GREY_NO_VALUE
from fast_track_eda.figures_exposure import (
    exposure_frequency_figure,
    feature_count_figure,
    feature_exposure_figure,
    unit_exposure_map,
)
from fast_track_eda.hazard import ProjectGrid


def test_real_aggregate_strict_cover_exclusion_is_not_dry_measure():
    # A small fully wet polygon, a partially valid large polygon, and a missing
    # polygon. Only the wet feature is excluded by the stricter any-cell rule.
    grid = ex.Grid(np.array([0.5, 1.5, 2.5, 3.5]), np.array([1.5, 0.5]))
    stock = gpd.GeoDataFrame(
        geometry=[box(0, 0, 0.25, 1), box(1, 0, 3, 1), box(3, 0, 4, 1)],
        crs="EPSG:32147",
    )
    clipped = ex.clip_to_study(stock, box(0, 0, 4, 2))
    incidence = ex.build_incidence(clipped, grid)
    depth = xr.DataArray(
        [[0.0] * 4, [0.5, 0.0, np.nan, np.nan]], dims=("y", "x"), coords={"y": grid.y, "x": grid.x}
    )
    result = ex.exposure_by_feature(incidence, depth, family="tritonswmm", thresholds=(0.1,))
    aggregate = ex.aggregate(result, pd.Series("all", index=clipped.feature_id))
    for cover, expected_any, expected_counts in (
        ("f_min=0", 0.25 / 3.25, (1, 1, 1, 1)),
        ("f_min=0.5", 0.0, (0, 2, 1, 0)),
    ):
        shares = feature_exposure_figure({"Full": aggregate}, 2, layer="Footprints", measure="area", cover=cover)
        assert [a.containers[0].datavalues[0] for a in shares.axes] == pytest.approx(
            [expected_any, 0.25 / 3.25, 1.25 / 3.25]
        )
        counts = feature_count_figure({"Full": aggregate}, 2, layer="Footprints", cover=cover)
        assert [a.containers[0].datavalues[0] for a in counts.axes] == pytest.approx(expected_counts)
        assert "by rule" in counts.axes[1].get_title()


def test_unit_map_matches_keys_with_multipart_and_missing_units():
    grid = ProjectGrid(
        np.array(["event"]), (2001,), np.array([0.5, 1.5, 2.5]), np.array([1.5, 0.5]), "EPSG:32147", "test"
    )
    units = gpd.GeoDataFrame(
        {"id": ["large", "missing", "small"]},
        geometry=[MultiPolygon([box(0, 0, 1, 0.5), box(0, 1, 1, 2)]), box(1, 0, 2, 2), box(2, 0, 3, 2)],
        crs="EPSG:32147",
    )
    table = pd.DataFrame(
        [("small", 4, 1, 1, 2, False), ("large", 10, 8, 3, 9, True)],
        columns=["unit", "measure_clipped", "exposed_measure_any_cell", "exposed_measure", "valid_measure", "interpret"],
    ).assign(threshold_m=0.1, cover="f_min=0")
    figure = unit_exposure_map(
        grid,
        units,
        table,
        2,
        layer="Roads",
        member="Full",
        measure="length",
        threshold=0.1,
        cover="f_min=0",
        outline=box(0, 0, 3, 2),
        unit_column="id",
    )
    FigureCanvasAgg(figure).draw()
    cmap = mpl.colormaps["viridis"]
    grey = mpl.colors.to_rgba(GREY_NO_VALUE)
    for ax, ratio in zip(figure.axes[:3], (0.8, 0.3, 0.9), strict=True):
        # GeoPandas explodes the MultiPolygon into two patches in the same order.
        expected_small = cmap(0.5) if ratio == 0.9 else grey
        np.testing.assert_allclose(ax.collections[0].get_facecolors(), [cmap(ratio), cmap(ratio), grey, expected_small])
        origin, x, y = ax.transData.transform([[0, 0], [1, 0], [0, 1]])
        assert np.linalg.norm(x - origin) == pytest.approx(np.linalg.norm(y - origin), rel=1e-10)


def test_frequency_whiskers_have_exact_endpoints_not_clipped_to_point():
    rows = []
    for kind, member, points in (
        ("member", "Full", (3, 4, 5, 6)),
        ("member", "Pruned", (2, 5, 7, 9)),
        ("minus Full", "Pruned", (-1, 1, 2, 3)),
    ):
        for target, point in zip((1, 2, 5, 10), points, strict=True):
            rows.append(
                dict(
                    kind=kind,
                    member=member,
                    group="all",
                    threshold_m=0.1,
                    cover="f_min=0",
                    return_period_years=target,
                    point=point,
                    lower=point + 1 if target <= 2 else np.nan,
                    upper=point + 2 if target <= 2 else np.nan,
                )
            )
    fig = exposure_frequency_figure(
        pd.DataFrame(rows),
        layer="Roads",
        quantity="Weighted exposed length",
        unit="m",
        threshold=0.1,
        cover="f_min=0",
    )
    ax = fig.axes[1]
    np.testing.assert_allclose(ax.containers[0].datavalues, [-1, 1, 2, 3])
    segments = ax.collections[0].get_segments()
    np.testing.assert_allclose(np.array(segments)[:, :, 1], [[0, 1], [2, 3]])
    np.testing.assert_allclose(np.array(segments)[:, :, 0], [[0, 0], [1, 1]])
