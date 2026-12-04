"""Figure builders for the fast-track notebooks and deck."""

from hashlib import sha256
from json import dumps
from typing import Literal

import matplotlib as mpl
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import BoundaryNorm, ListedColormap, LogNorm, Normalize
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from pyproj import CRS

from .hazard import ContrastKey, FamilyKey, HazardResult, ProjectGrid

NUISANCE_COLOR = "#deebf7"
SEVERE_COLOR = "#3182bd"
FIGURE_STYLE = {
    "font.family": "sans-serif",
    "figure.facecolor": "white",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 150,
}


def record_length_caption(n_years: int) -> str:
    return f"The 10-year result is limited by the {n_years}-year record and conditional on its coverage-year roster."


def figure_cell_id(kind: str, key: FamilyKey | ContrastKey, target: float | None = None) -> str:
    """Stable notebook cell ID independent of project order and safe for deck references."""
    payload = dumps((kind, key, None if target is None else float(target)))
    return f"{kind}-{sha256(payload.encode()).hexdigest()[:20]}"


def _figure(title: str, n_years: int | None) -> tuple[Figure, Axes]:
    fig = Figure(figsize=(7.5, 5.5), layout="constrained")
    fig.suptitle(title)
    if n_years is not None:
        fig.supxlabel(record_length_caption(n_years), fontsize="small")
    return fig, fig.subplots()


def _depth_visible(depth: np.ndarray, threshold: float) -> np.ndarray:
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("The flooding threshold must be positive and finite")
    return np.isfinite(depth) & (depth >= threshold)


def _draw_map(ax: Axes, grid: ProjectGrid, values: np.ndarray, *, cmap: str | ListedColormap, norm: Normalize):
    mesh = ax.pcolormesh(grid.x, grid.y, values, shading="nearest", cmap=cmap, norm=norm, rasterized=True)
    ax.set(xlabel="Easting", ylabel="Northing", aspect="equal")
    return mesh


def _map_title(key: FamilyKey, target: float, caption: str) -> str:
    return f"{key[0]} / {key[1]} — {target:g}-year {caption}"


def _record_length(grid: ProjectGrid, targets: tuple[float, ...]) -> int | None:
    return len(grid.coverage_years) if 10 in targets else None


def binned_hazard_map(
    result: HazardResult, key: FamilyKey, target: float, *, threshold: float, severe_depth: float
) -> Figure:
    """Plot the two legacy depth classes; pass 0.3 m for the sensitivity view."""
    if not np.isfinite(severe_depth) or not threshold < severe_depth:
        raise ValueError("The severe depth must be finite and above the flooding threshold")
    depth = result.families[key].point[result.targets.index(target)]
    grid = result.projects[key[0]]
    bins = np.ma.array(depth >= severe_depth, mask=~_depth_visible(depth, threshold), copy=False)
    with mpl.rc_context(FIGURE_STYLE):
        fig, ax = _figure(_map_title(key, target, "hazard (binned)"), _record_length(grid, (target,)))
        cmap = ListedColormap([NUISANCE_COLOR, SEVERE_COLOR])
        _draw_map(ax, grid, bins, cmap=cmap, norm=BoundaryNorm([-0.5, 0.5, 1.5], cmap.N))
        ax.legend(
            handles=[
                Patch(color=NUISANCE_COLOR, label=f"{threshold:g} to <{severe_depth:g} m"),
                Patch(color=SEVERE_COLOR, label=f"≥{severe_depth:g} m"),
            ],
            loc="upper left",
            bbox_to_anchor=(1, 1),
        )
        return fig


def continuous_hazard_map(
    result: HazardResult, key: FamilyKey, target: float, *, threshold: float, scale: Literal["linear", "log"]
) -> Figure:
    depth = result.families[key].point[result.targets.index(target)]
    grid = result.projects[key[0]]
    visible = _depth_visible(depth, threshold)
    maximum = float(np.max(depth, where=visible, initial=threshold))
    if maximum <= threshold:
        maximum = 2 * threshold  # Keep the colorbar legible on dry or single-depth maps.
    if scale == "log":
        norm = LogNorm(threshold, maximum)
    elif scale == "linear":
        norm = Normalize(threshold, maximum)
    else:
        raise ValueError(f"Unknown continuous depth scale: {scale!r}")
    with mpl.rc_context(FIGURE_STYLE):
        fig, ax = _figure(_map_title(key, target, "hazard"), _record_length(grid, (target,)))
        mesh = _draw_map(ax, grid, np.ma.array(depth, mask=~visible, copy=False), cmap="Blues", norm=norm)
        fig.colorbar(mesh, ax=ax, label="Depth (m)")
        return fig


def ci_width_map(result: HazardResult, key: FamilyKey, target: float, *, threshold: float) -> Figure:
    interval = result.families[key]
    index = result.targets.index(target)
    grid = result.projects[key[0]]
    width = interval.upper[index] - interval.lower[index]
    visible = _depth_visible(interval.point[index], threshold) & np.isfinite(width)
    maximum = float(np.max(width, where=visible, initial=0)) or threshold
    with mpl.rc_context(FIGURE_STYLE):
        title = _map_title(key, target, f"{100 * (1 - result.ci_alpha):g}% CI width")
        fig, ax = _figure(title, _record_length(grid, (target,)))
        mesh = _draw_map(
            ax, grid, np.ma.array(width, mask=~visible, copy=False), cmap="Blues", norm=Normalize(0, maximum)
        )
        fig.colorbar(mesh, ax=ax, label="Confidence interval width (m)")
        return fig


def contrast_map(result: HazardResult, key: ContrastKey, target: float, *, threshold: float) -> Figure:
    """Plot left minus right; mark strictly positive or strictly negative paired intervals."""
    left, right = key
    if left[0] != right[0]:
        raise ValueError(f"Cross-project contrast refused: {left!r} minus {right!r}")
    interval = result.contrasts[key]
    index = result.targets.index(target)
    grid = result.projects[left[0]]
    delta, lower, upper = interval.point[index], interval.lower[index], interval.upper[index]
    visible = np.isfinite(delta) & (
        _depth_visible(result.families[left].point[index], threshold)
        | _depth_visible(result.families[right].point[index], threshold)
    )
    maximum = max(np.max(delta, where=visible, initial=0), -np.min(delta, where=visible, initial=0)) or threshold
    marked = visible & np.isfinite(lower) & np.isfinite(upper) & ((lower > 0) | (upper < 0))
    with mpl.rc_context(FIGURE_STYLE):
        title = f"{left[0]} — {target:g}-year contrast: {left[1]} minus {right[1]}"
        fig, ax = _figure(title, _record_length(grid, (target,)))
        mesh = _draw_map(
            ax, grid, np.ma.array(delta, mask=~visible, copy=False), cmap="RdBu", norm=Normalize(-maximum, maximum)
        )
        y, x = np.nonzero(marked)
        ax.scatter(
            grid.x[x], grid.y[y], s=2, color="black", linewidths=0, rasterized=True, label="Paired CI excludes zero"
        )
        ax.legend(loc="upper left", markerscale=3)
        fig.colorbar(mesh, ax=ax, label="Depth difference (m)")
        return fig


def _axis_widths(centers: np.ndarray) -> np.ndarray:
    steps = np.diff(centers.astype(np.float64, copy=False))
    if not (steps.size and (np.all(steps > 0) or np.all(steps < 0)) and np.isfinite(steps).all()):
        raise ValueError("Flooded area requires at least two finite, strictly monotonic cell centers per axis")
    steps = np.abs(steps)
    widths = np.empty(centers.size)
    widths[0], widths[-1] = steps[0], steps[-1]
    widths[1:-1] = (steps[:-1] + steps[1:]) / 2
    return widths


def flooded_area_plot(
    result: HazardResult, key: FamilyKey, *, threshold: float, severe_depth: float, sensitivity_depth: float
) -> Figure:
    """Plot disjoint nuisance/severe area and the ≥sensitivity subset of severe area."""
    if not 0 < threshold < severe_depth < sensitivity_depth < np.inf:
        raise ValueError("Flooded area depths must be positive, finite and increasing")
    grid = result.projects[key[0]]
    crs = CRS.from_user_input(grid.crs)
    if not crs.is_projected:
        raise ValueError(f"Flooded area needs a projected grid, got {grid.crs}")
    x_widths, y_widths = _axis_widths(grid.x), _axis_widths(grid.y)
    area_scale = crs.axis_info[0].unit_conversion_factor * crs.axis_info[1].unit_conversion_factor / 1e6
    depth = result.families[key].point
    order = np.argsort(result.targets)
    totals = np.empty((3, len(order)))
    uniform = np.all(x_widths == x_widths[0]) and np.all(y_widths == y_widths[0])
    for column, index in enumerate(order):
        values = depth[index]
        finite = np.isfinite(values)
        for row, edge in enumerate((threshold, severe_depth, sensitivity_depth)):
            wet = finite & (values >= edge)
            if uniform:
                area = np.count_nonzero(wet) * x_widths[0] * y_widths[0]
            else:
                area = np.einsum("yx,y,x->", wet, y_widths, x_widths, dtype=np.float64)
            totals[row, column] = area * area_scale
    totals[0] -= totals[1]
    targets = np.asarray(result.targets)[order]
    with mpl.rc_context(FIGURE_STYLE):
        fig, ax = _figure(f"{key[0]} / {key[1]} — flooded area", _record_length(grid, result.targets))
        ax.plot(
            targets,
            totals[0],
            color=NUISANCE_COLOR,
            marker="o",
            markeredgecolor=SEVERE_COLOR,
            label=f"{threshold:g} to <{severe_depth:g} m",
        )
        ax.plot(targets, totals[1], color=SEVERE_COLOR, marker="o", label=f"≥{severe_depth:g} m")
        ax.plot(
            targets,
            totals[2],
            color=SEVERE_COLOR,
            marker="s",
            linestyle="--",
            label=f"≥{sensitivity_depth:g} m (sensitivity)",
        )
        ax.set(xlabel="Return period (years)", ylabel="Flooded area (km²)", xticks=targets)
        ax.legend()
        return fig


def display_figure(figure: Figure) -> None:
    """Emit one PNG plus its visible record caveat, if any, in a notebook cell."""
    from base64 import b64encode
    from io import BytesIO

    from IPython.display import display

    with BytesIO() as png:
        figure.savefig(png, format="png", dpi=FIGURE_STYLE["savefig.dpi"])
        display({"image/png": b64encode(png.getvalue()).decode("ascii")}, raw=True)
    for label in figure.texts:
        if label.get_text().startswith("The 10-year result is limited by"):
            display({"text/markdown": label.get_text()}, raw=True)
