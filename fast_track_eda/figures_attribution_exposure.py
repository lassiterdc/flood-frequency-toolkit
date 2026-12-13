"""Figures of where exposure comes from: block driver shares and the dominant driver of roads and buildings (DR-9).

They consume ``attribution_exposure`` results and the clipped layers; only aggregate unit geometry and the layer's
own features are drawn, as in ``figures_exposure``.
"""

from collections.abc import Mapping

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize, to_rgba
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from shapely.geometry.base import BaseGeometry

from .attribution_exposure import DOMINANT_CLASSES, DRIVERS, NOT_EXPOSED, DominantDrivers
from .figures import (
    FIGURE_STYLE,
    GREY_NO_VALUE,
    GREY_OUTSIDE,
    TEXT_SIZE,
    draw_outline,
    draw_scale_bar,
    figure_legend,
    map_axes,
    panel_heading,
    seat_legend_gap,
    shared_colorbar,
)
from .figures_attribution import EVENT_CLASS_COLORS
from .figures_exposure import _draw_features, _faded, _feature_panels, _figure
from .hazard import ProjectGrid


def unit_driver_share_map(
    grid: ProjectGrid,
    units,
    shares: pd.DataFrame,
    target: float,
    *,
    layer: str,
    member: str,
    unit_column: str,
    outline: BaseGeometry,
) -> Figure:
    """The pluvial, coastal and compound shares of each unit's exposed area at the X-year depth, one panel each.

    ``shares`` is ``attribution_exposure.unit_driver_shares`` output, indexed by the units' ``unit_column``. A unit
    with no exposed area is light gray, not zero; the three panels share one 0 to 1 scale.
    """
    reindexed = shares.reindex(units[unit_column])
    cmap, norm = mpl.colormaps["viridis"], Normalize(0, 1)
    with mpl.rc_context(FIGURE_STYLE):
        fig = _figure(f"{layer}: {member}, share of exposed area by driver, {target:g}-year depth", size=(12, 6))
        axes = map_axes(fig, grid, len(DRIVERS))
        for ax, driver in zip(axes, DRIVERS, strict=True):
            values = reindexed[driver].to_numpy(np.float64)
            colors = cmap(norm(np.ma.masked_invalid(values)))
            colors[~np.isfinite(values)] = to_rgba(GREY_NO_VALUE)
            ax.set_facecolor(GREY_OUTSIDE)
            units.plot(ax=ax, color=colors, edgecolor="white", linewidth=0.3, aspect=None, autolim=False)
            draw_outline(ax, outline)
            panel_heading(ax, driver.capitalize())
        draw_scale_bar(axes[0])
        shared_colorbar(
            fig, axes, ScalarMappable(norm=norm, cmap=cmap), "Share of the unit's exposed area", "neither",
            ticks=(0, 0.25, 0.5, 0.75, 1),
        )  # fmt: skip
        fig.suptitle(f"Light gray = no exposed area at {target:g} years", fontsize=TEXT_SIZE)
        return fig


_COLORS = {name: EVENT_CLASS_COLORS[name] for name in DOMINANT_CLASSES}


def feature_dominant_driver_map(
    grid: ProjectGrid,
    features,
    result: DominantDrivers,
    target: float,
    *,
    layer: str,
    member: str,
    outline: BaseGeometry,
) -> Figure:
    """Each exposed feature in the colour of its dominant driver at the X-year depth; unexposed ones faded behind.

    ``features`` is the clipped layer's GeoDataFrame indexed by feature_id; ``result`` is
    ``attribution_exposure.feature_dominant_driver`` output on the same layer.
    """
    codes = result.features["driver_class"].reindex(features.index).fillna(NOT_EXPOSED).to_numpy(np.int64)
    exposed = codes != NOT_EXPOSED
    colors = np.array([to_rgba(_COLORS[DOMINANT_CLASSES[c]]) if c != NOT_EXPOSED else _faded() for c in codes])
    with mpl.rc_context(FIGURE_STYLE):
        fig = _figure(f"{layer}: {member}, dominant driver, {target:g}-year depth", size=(8, 6))
        axes = _feature_panels(fig, grid, 1, outline)
        _draw_features(axes[0], features.loc[~exposed], colors[~exposed])
        _draw_features(axes[0], features.loc[exposed], colors[exposed])
        panel_heading(axes[0], f"{layer}: dominant driver")
        handles = [
            Patch(facecolor=to_rgba(_COLORS[name]), edgecolor="black", linewidth=0.5, label=name.capitalize())
            for code, name in enumerate(DOMINANT_CLASSES)
            if (codes == code).any()
        ]
        if (~exposed).any():
            handles.append(Patch(facecolor=_faded(), edgecolor="black", linewidth=0.5, label="Not exposed"))
        figure_legend(fig, handles)
        seat_legend_gap(fig, axes[0], always=True)
        return fig


def dominant_driver_totals_figure(
    totals: Mapping[str, pd.Series], target: float, *, member: str, unit: str
) -> Figure:
    """Exposed length (m) or area (m²) per dominant-driver class, one panel per layer, from ``DominantDrivers.totals``."""
    quantity = "Exposed area (m²)" if unit == "m²" else "Exposed length (m)"
    with mpl.rc_context(FIGURE_STYLE):
        fig = _figure(f"{member}: exposure by dominant driver, {target:g}-year depth", size=(10, 5))
        axes = fig.subplots(1, len(totals), squeeze=False).ravel()
        for ax, (layer, series) in zip(axes, totals.items(), strict=True):
            ax.bar(
                [name.capitalize() for name in series.index],
                series.to_numpy(np.float64),
                color=[_COLORS[name] for name in series.index],
                edgecolor="black",
                linewidth=0.5,
            )
            ax.set_title(layer, fontsize=TEXT_SIZE)
            ax.set(ylabel=quantity, ylim=(0, None))
        return fig
