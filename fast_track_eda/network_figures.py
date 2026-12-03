"""Stormwater-network maps and their stable executed-notebook cell inventory."""

from collections import defaultdict
from collections.abc import Iterator, Mapping
from typing import NamedTuple

import matplotlib as mpl
import numpy as np
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import BoundaryNorm, ListedColormap, Normalize
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from .figures import FIGURE_STYLE, figure_cell_id, record_length_caption
from .hazard import ProjectGrid
from .network import AGREEMENT_CLASSES, NetworkResult, Threshold, ThresholdPair

_UNITS = {
    "max_flow": "m³/s",
    "max_velocity": "m/s",
    "hours_full_both_ends": "h",
    "hours_surcharged": "h",
    "max_height_above_crown": "m",
    "hours_flooded": "h",
    "tot_flooded_vol": "10⁶ L",
    "coupling_exchange_peak_to_surface": "m³/s",
    "coupling_exchange_peak_to_network": "m³/s",
    "coupling_exchange_volume_to_surface": "m³",
    "coupling_exchange_volume_to_network": "m³",
}
_GREY = "#969696"
_CLASSES = (_GREY, "#d95f02", "#1b9e77", "#7570b3")


class _Map(NamedTuple):
    kind: str
    key: tuple
    target: float | None = None

    @property
    def cell_id(self) -> str:
        return figure_cell_id(self.kind, self.key, self.target)

    @property
    def needs_caption(self) -> bool:
        return self.target in (None, 10)


def _contrast_row(key):
    ((project, left), (_, right)), item = key
    return project, left, right, item


def _network_inventory(result: NetworkResult) -> dict:
    selected = {project: set(items) for project, items in result.statistics.items()}
    return {
        "families": [(project, family) for project, data in result.projects.items() for family in data.families],
        "statistics": [key for key in result.frequency if key[2] in selected[key[0]]],
        "thresholds": list(result.thresholds),
        "contrasts": [_contrast_row(key) for key in result.contrasts if key[1] in selected[key[0][0][0]]],
        "threshold_contrasts": [_contrast_row(key) for key in result.threshold_contrasts],
        "paired_comparisons": list(result.paired_comparisons),
        "threshold_pairs": [(project, pair.family, pair) for project, pair in result.threshold_pairs],
        "coverage_lengths": {project: len(data.coverage_years) for project, data in result.projects.items()},
        "targets": list(result.targets),
        "absent": [vars(item) for item in result.absent],
    }


def _tuples(value):
    return tuple(map(_tuples, value)) if isinstance(value, (tuple, list)) else value


def _network_maps(inventory: dict) -> Iterator[_Map]:
    for collection, kinds in (
        ("statistics", ("network-value", "network-ci-width")),
        ("contrasts", ("network-contrast",)),
        ("paired_comparisons", ("network-paired-comparison",)),
        ("thresholds", ("network-minimum-exceedance", "network-bounds")),
        ("threshold_contrasts", ("network-threshold-comparison",)),
        ("threshold_pairs", ("network-threshold-agreement",)),
    ):
        targets = inventory["targets"] if collection in ("statistics", "contrasts", "paired_comparisons") else (None,)
        for row in inventory[collection]:
            key = _tuples(row)
            for target in targets:
                for kind in kinds:
                    yield _Map(kind, key, target)


def _points(geometry, group, owner):
    points = defaultdict(list)
    for element, x, y in zip(
        geometry[owner].values, geometry[f"{group}_x"].values, geometry[f"{group}_y"].values, strict=True
    ):
        points[element].append((x, y))
    return points


class _Geometry:
    def __init__(self, geometry):
        self.source = geometry
        self.nodes = dict(
            zip(
                geometry["node_id"].values,
                zip(geometry["node_x"].values, geometry["node_y"].values, strict=True),
                strict=True,
            )
        )
        self.links = None
        self.polygons = None

    def for_elements(self, kind, ids):
        if kind == "link":
            if self.links is None:
                vertices = _points(self.source, "vertex", "vertex_link")
                self.links = {
                    element: np.asarray([self.nodes[start], *vertices[element], self.nodes[end]])
                    for element, start, end in zip(
                        self.source["link_id"].values,
                        self.source["link_from"].values,
                        self.source["link_to"].values,
                        strict=True,
                    )
                }
            return [self.links[element] for element in ids]
        if kind == "subcatchment":
            if self.polygons is None:
                self.polygons = _points(self.source, "polygon", "polygon_subcatchment")
            return [np.asarray(self.polygons[element]) for element in ids]
        return np.asarray([self.nodes[element] for element in ids]).reshape(-1, 2)


def _draw(ax, kind, shapes, mask, *, values=None, cmap=None, norm=None, color=None):
    if not mask.any():
        return None
    data = None if values is None else values[mask]
    if kind not in ("link", "subcatchment"):
        x, y = shapes[mask].T
        return ax.scatter(x, y, c=data, color=color, cmap=cmap, norm=norm, s=12, linewidths=0)
    visible = [shapes[i] for i in np.flatnonzero(mask)]
    if kind == "link":
        artist = LineCollection(visible, colors=color, linewidths=1.3, cmap=cmap, norm=norm)
    else:
        artist = PolyCollection(visible, facecolors=color, edgecolors="none", cmap=cmap, norm=norm)
    artist.set_array(data)
    ax.add_collection(artist, autolim=False)
    return artist


def _mark(ax, kind, shapes, mask, symbol, label):
    selected = np.flatnonzero(mask)
    if kind == "link":
        xy = np.array(
            [(shapes[i][(len(shapes[i]) - 1) // 2] + shapes[i][len(shapes[i]) // 2]) / 2 for i in selected]
        ).reshape(-1, 2)
    elif kind == "subcatchment":
        xy = np.array([shapes[i].mean(axis=0) for i in selected]).reshape(-1, 2)
    else:
        xy = shapes[selected]
    ax.scatter(*xy.T, s=16, color="black", marker=symbol, label=label, zorder=3)
    return Line2D([], [], marker=symbol, color="black", linestyle="none", label=label)


def _threshold_label(item: Threshold) -> str:
    label = f"{item.variable} {item.operator} {item.value:g}"
    return f"{label} (sewer-to-surface proxy)" if item.variable == "smallest_depth_below_rim" else label


def _with_unit(label, variable):
    return f"{label} ({_UNITS[variable]})" if variable in _UNITS else label


def _axis_limits(axis, other):
    first, last = sorted((axis[0], axis[-1]))
    spacing = (last - first) / (len(axis) - 1) if len(axis) > 1 else 0
    if not spacing:
        spacing = abs(other[-1] - other[0]) / (len(other) - 1) if len(other) > 1 else 1
    return first - spacing / 2, last + spacing / 2


def _render(result, spec, grid, geometry, shape_cache):
    project, *parts = spec.key
    target = spec.target
    kind = spec.kind
    classes = None
    markers = None
    note = None
    never = None
    signed = False
    if kind in ("network-value", "network-ci-width"):
        family, item = parts
        element, variable = item
        index = result.targets.index(target)
        interval = result.frequency[project, family, item]
        if kind == "network-value":
            values, scale = interval.point[index], _with_unit(variable, variable)
        else:
            values, scale = interval.upper[index] - interval.lower[index], _with_unit("CI width", variable)
        title = f"{family} — {target:g}-year {variable}" + (" CI width" if kind == "network-ci-width" else "")
    elif kind in ("network-contrast", "network-paired-comparison"):
        if kind == "network-contrast":
            family, right, item = parts
            element, variable = item
            interval = result.contrasts[((project, family), (project, right)), item]
            detail = variable
        else:
            (item,) = parts
            family, element = "tritonswmm", "node"
            variable, loose, _ = item
            interval = result.paired_comparisons[project, item]
            detail = f"{variable} − {loose}"
        index = result.targets.index(target)
        values, scale = interval.point[index], _with_unit("Difference", variable)
        markers = interval.excludes_zero[index], "o", "Paired CI excludes zero"
        title = f"{target:g}-year {interval.label}\n{detail}"
        note = interval.note
        signed = True
    elif kind in ("network-minimum-exceedance", "network-bounds"):
        family, row = parts
        item = Threshold(*row)
        element = item.kind
        interval = result.thresholds[project, family, item]
        if kind == "network-minimum-exceedance":
            values, scale = interval.point, "Minimum exceedance return period (years)"
        else:
            values, scale = interval.lower, "Lower bound (years)"
            markers = np.isposinf(interval.upper), "x", "Upper bound beyond the record (+∞)"
        never = np.isposinf(values)
        title = f"{family} — {scale}\n{_threshold_label(item)}"
    elif kind == "network-threshold-comparison":
        family, right, row = parts
        item = Threshold(*row)
        element = item.kind
        agreement = result.threshold_contrasts[((project, family), (project, right)), item]
        values, classes = agreement.classes, tuple(agreement.counts)
        title = f"Tight versus loose threshold exceedance\n{_threshold_label(item)}"
    else:
        family, row = parts
        _, first, second = row
        pair = ThresholdPair(family, Threshold(*first), Threshold(*second))
        element = pair.first.kind
        agreement = result.threshold_pairs[project, pair]
        values, classes = agreement.classes, tuple(agreement.counts)
        title = (
            f"{family} — threshold-pair agreement\n{_threshold_label(pair.first)} vs {_threshold_label(pair.second)}"
        )
        note = "Coincidence in this record; not a calibration of the proxy."

    cache_key = family, element
    if cache_key not in shape_cache:
        shape_cache[cache_key] = geometry.for_elements(element, result.element_ids[project, family, element])
    shapes = shape_cache[cache_key]
    with mpl.rc_context(FIGURE_STYLE):
        fig = Figure(figsize=(8.5, 6), layout="constrained")
        fig.suptitle(f"{project} — {title}", fontsize="medium")
        if spec.needs_caption:
            fig.supxlabel(record_length_caption(len(result.projects[project].coverage_years)), fontsize="small")
        ax = fig.subplots()
        ax.set(
            xlim=_axis_limits(grid.x, grid.y),
            ylim=_axis_limits(grid.y, grid.x),
            xlabel="Easting",
            ylabel="Northing",
            aspect="equal",
            title=grid.crs,
        )
        if note:
            ax.set_title(f"{grid.crs}\n{note}", fontsize="small", wrap=True)
        handles = []
        if classes is not None:
            _draw(
                ax,
                element,
                shapes,
                values >= 0,
                values=values,
                cmap=ListedColormap(_CLASSES),
                norm=BoundaryNorm(np.arange(len(AGREEMENT_CLASSES) + 1) - 0.5, len(_CLASSES)),
            )
            handles.extend(Patch(color=color, label=label) for color, label in zip(_CLASSES, classes, strict=True))
        else:
            finite = np.isfinite(values)
            norm, cmap = Normalize(), "viridis"
            if signed:
                limit = max(np.max(values, where=finite, initial=0), -np.min(values, where=finite, initial=0)) or 1
                norm, cmap = Normalize(-limit, limit), "RdBu_r"
            if (artist := _draw(ax, element, shapes, finite, values=values, cmap=cmap, norm=norm)) is not None:
                fig.colorbar(artist, ax=ax, label=scale)
            if never is not None:
                _draw(ax, element, shapes, never, color=_GREY)
                handles.append(
                    Patch(
                        color=_GREY,
                        label="Not exceeded in the record"
                        if kind == "network-minimum-exceedance"
                        else "Lower bound beyond the record (+∞)",
                    )
                )
            if markers is not None:
                handles.append(_mark(ax, element, shapes, *markers))
        if handles:
            ax.legend(handles=handles, loc="best", fontsize="small")
        return fig


def network_figures(result: NetworkResult, grids: Mapping[str, ProjectGrid]) -> Iterator[tuple[str, Figure]]:
    """Yield (cell ID, figure) for the selected network maps, in inventory order.

    Pass the hazard result's projects as grids and use figures.display_figure to
    emit each figure. Agreement class counts are in result.threshold_pairs.
    """
    geometry_cache = {}
    for spec in _network_maps(_network_inventory(result)):
        project = spec.key[0]
        if project not in geometry_cache:
            geometry_cache[project] = _Geometry(result.projects[project].geometry), {}
        geometry, shapes = geometry_cache[project]
        yield spec.cell_id, _render(result, spec, grids[project], geometry, shapes)
