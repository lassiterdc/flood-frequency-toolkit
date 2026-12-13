"""2h.16 audit: every public figure function of the toolkit is drawn and measured, not just the ones a reviewer found.

Three reviewers each found a figure family that earlier fixes had missed after they landed (the scale bar, the
panel headings, the leaders). This file closes that class of defect:

* ``REGISTRY`` builds every public function that returns a ``Figure`` from a fixture; ``test_every_figure_function_is_registered``
  lists those functions by introspection of the package, so a new figure function cannot escape the audit.
* ``audit`` reads the drawn figure through the Agg renderer, whichever code built it, and reports violations of the
  developer's floors: a panel heading's lowest ink >= 3 px above its panel, a legend frame >= 8 px from every
  neighbouring text, axes, legend and mark, a scale bar's label >= 2 px from data and ticks and >= 8 px above an axis
  name, no text over text or over a mark or leader, neighbouring labels >= 8 px apart, equal panels where a grid
  promises them and every text at the house size.
* ``MODULES`` and ``EXEMPT_MODULES`` account for every module of the package that makes a ``Figure``.
"""

from __future__ import annotations

import ast
import importlib
import inspect
import pkgutil
import typing
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, replace
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import geopandas as gpd
import matplotlib as mpl
import numpy as np
import pandas as pd
import pytest
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.legend import Legend
from matplotlib.text import Annotation, Text
from matplotlib.transforms import Bbox
from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar
from PIL import Image
from shapely.geometry import box

import fast_track_eda
from fast_track_eda import figures, loose_coupling, runtime
from fast_track_eda import figures_attribution as fa
from fast_track_eda import figures_attribution_exposure as fae
from fast_track_eda import figures_event_summary as fes
from fast_track_eda import figures_exposure as fx
from fast_track_eda import figures_resolution as fr
from fast_track_eda import network_figures as nf
from fast_track_eda.attribution import NetworkAttribution
from fast_track_eda.figures import PANEL_FLOOR_PX, PNG_MARGIN_IN, MapScale, panel_axes, seat_axis_labels
from fast_track_eda.hazard import ProjectGrid
from fast_track_eda.resolution import HEAD, PROXY, MetricValues, RankAgreement, compare_elements

from . import test_figures as tf
from . import test_figures_attribution as ta
from . import test_figures_event_summary as tes
from . import test_attribution_exposure as tae
from . import test_exposure_return_period as trp
from . import test_figures_exposure as te
from . import test_figures_resolution as tr
from . import test_figures_scale_bar as tsb
from . import test_loose_coupling as tlc
from . import test_network_figures as tn
from . import test_review_1h_4_chain_cost as tcc
from . import test_review_2h_11_label_placement as t11
from . import test_runtime as trt
from .test_figures import result as hazard  # noqa: F401  (fixture)
from .test_figures_attribution import result as attribution  # noqa: F401  (fixture)

HEADING_PX = 3.0  # a panel heading's lowest ink (descenders included) above its panel
LEGEND_PX = 8.0  # a legend frame from every neighbouring text, axes, legend and mark
BAR_CLEAR_PX = 2.0  # a scale bar's label from data, ticks and tick labels
BAR_TO_AXIS_NAME_PX = 8.0  # a scale bar's lowest row above the x-axis name beneath it
LABEL_GAP_PX = 8.0  # neighbouring labels (headings, axis names, colourbar names, bar labels)
OVERLAP_PX = 1.0  # two text boxes overlapping by more than this in both directions overlap
PANEL_TOLERANCE_PX = 0.6
MIN_TEXT_PT = 12.0
TOLERANCE_PX = 0.2  # a floor is met to within the pixel rounding of a 100 dpi raster
INK_LEVEL = 32  # a pixel counts as ink when any channel (alpha included) differs from the background by this much
INK_WINDOW_PX = 24  # how far from a legend frame the ink is read
INK_SLACK_PX = 6  # how far beyond a text's or legend's box its ink is looked for (the PNG's crop rounds to a pixel)
INK_TOLERANCE_PX = 0.5  # a clearance read off rasterized ink is met to within a half pixel


# --- the measure ----------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Violation:
    check: str
    detail: str


def _seated(figure: Figure):
    """The figure as a notebook cell shows it: the shared axis names seated against the panels, then drawn.

    The layout is frozen where it settled, so hiding an artist to read the ink beneath it moves nothing.
    """
    seat_axis_labels(figure)
    canvas = FigureCanvasAgg(figure)
    canvas.draw()
    figure.set_layout_engine("none")
    return canvas.get_renderer()


def _gap(a: Bbox, b: Bbox) -> float:
    """The pixels between two boxes along the axis where they are further apart; negative when they overlap."""
    return max(a.x0 - b.x1, b.x0 - a.x1, a.y0 - b.y1, b.y0 - a.y1)


def _inside(inner: Bbox, outer: Bbox) -> bool:
    return outer.x0 - 1 <= inner.x0 and inner.x1 <= outer.x1 + 1 and outer.y0 - 1 <= inner.y0 and inner.y1 <= outer.y1 + 1


def _ink(text: Text, renderer) -> Bbox:
    """A text's box; an annotation's own box, not the box that includes its leader."""
    return Text.get_window_extent(text, renderer) if isinstance(text, Annotation) else text.get_window_extent(renderer)


def _all_ticks(ax):
    for axis in (ax.xaxis, ax.yaxis):
        yield from axis.get_major_ticks()
        yield from axis.get_minor_ticks()


def _tick_label_set(figure: Figure) -> set[Text]:
    return {label for ax in figure.axes for tick in _all_ticks(ax) for label in (tick.label1, tick.label2)}


def _shown_tick_labels(figure: Figure) -> set[Text]:
    """The tick labels that are drawn: in the view interval, visible, with text."""
    shown = set()
    for ax in figure.axes:
        if not ax.get_visible():
            continue
        for axis in (ax.xaxis, ax.yaxis):
            low, high = sorted(axis.get_view_interval())
            for tick in (*axis.get_major_ticks(), *axis.get_minor_ticks()):
                if not low <= tick.get_loc() <= high:
                    continue
                for label in (tick.label1, tick.label2):
                    if label.get_visible() and label.get_text().strip():
                        shown.add(label)
    return shown


def _legend_texts(figure: Figure) -> set[Text]:
    return {text for legend in figure.findobj(Legend) for text in legend.findobj(Text)}


def _drawn_texts(figure: Figure) -> list[Text]:
    """Every text that is drawn: visible, with something to show, not a tick label the view leaves out."""
    ticks, shown = _tick_label_set(figure), _shown_tick_labels(figure)
    found = []
    for text in figure.findobj(Text):
        if not (text.get_visible() and text.get_text().strip()):
            continue
        if text in ticks and text not in shown:
            continue
        if text.axes is not None and not text.axes.get_visible():
            continue
        found.append(text)
    return found


def _label_texts(figure: Figure) -> list[Text]:
    """The labels: headings, axis names, colourbar names and bar labels; not tick labels, legend entries, point notes."""
    skip = _tick_label_set(figure) | _legend_texts(figure)
    return [t for t in _drawn_texts(figure) if t not in skip and not isinstance(t, Annotation)]


def _headings(figure: Figure, renderer) -> list[tuple[Text, Axes]]:
    """Every label that sits over a panel: a text whose box begins at or above 1 px under the panel's top edge."""
    skip = _tick_label_set(figure) | _legend_texts(figure)
    found = []
    for ax in figure.axes:
        if not ax.get_visible():
            continue
        top = ax.get_window_extent(renderer).y1
        for text in ax.findobj(Text):
            if text.axes is not ax or text in skip or isinstance(text, Annotation):
                continue
            if not (text.get_visible() and text.get_text().strip()):
                continue
            box_ = text.get_window_extent(renderer)
            if box_.y0 >= top - 1 and box_.y1 > top:  # a text wholly inside the panel is not a heading
                found.append((text, ax))
    return found


class _InkReader:
    """The pixels a figure inks, as the notebook's PNG has them.

    ``figure_png`` saves at 100 dpi cut to the figure's tight box and a 0.04 in margin; the cut moves the raster by a
    fraction of a pixel, which is why a heading 3 pt above its panel left the stored PNGs 2 blank rows. A figure the
    save refuses (the scale bar will not hang below a toy panel, here as in ``figure_png``) is read as the canvas draws
    it, uncut. Every box the caller will look up is measured before the first save, since a save moves nothing back.
    """

    def __init__(self, figure: Figure, renderer):
        self.figure = figure
        self.crop = figure.get_tightbbox(renderer).padded(PNG_MARGIN_IN)
        self.cut = True
        try:
            self.full = self.render(())
        except ValueError:
            self.cut = False
            self.crop = Bbox.from_bounds(0, 0, *figure.get_size_inches())
            self.full = self.render(())

    def render(self, hide) -> np.ndarray:
        shown = [artist.get_visible() for artist in hide]
        for artist in hide:
            artist.set_visible(False)
        try:
            if self.cut:
                with BytesIO() as png:
                    self.figure.savefig(png, format="png", dpi=self.figure.dpi, bbox_inches=self.crop)
                    rgba = np.asarray(Image.open(BytesIO(png.getvalue())).convert("RGBA")).astype(np.int16)
            else:
                canvas = FigureCanvasAgg(self.figure)
                canvas.draw()
                rgba = np.asarray(canvas.buffer_rgba()).astype(np.int16)
        finally:
            for artist, was in zip(hide, shown, strict=True):
                artist.set_visible(was)
            if self.cut:  # a save cut to a box leaves the artists' extents displaced by the cut until the next draw
                FigureCanvasAgg(self.figure).draw()
        return np.abs(rgba - rgba[0, 0]).max(axis=2) >= INK_LEVEL


def _heading_clearances(figure: Figure, renderer) -> list[tuple[str, int]]:
    """(text, blank pixel rows between its lowest ink and the first ink beneath it) for every heading.

    The heading's ink is the PNG with the headings less the PNG without them, so descenders count and nothing else
    does; what lies beneath is the first inked row of the PNG without the headings, in the heading's own columns, as
    near as ``INK_WINDOW_PX`` rows (a panel with no ink there has nothing close to the heading).
    """
    headings = _headings(figure, renderer)
    if not headings:
        return []
    boxes = [(text, text.get_window_extent(renderer)) for text, _ in headings]
    ink = _InkReader(figure, renderer)
    windows = [(text, _window(box_, ink.crop, ink.full.shape, figure.dpi)) for text, box_ in boxes]
    bare = ink.render([text for text, _ in headings])
    own = ink.full & ~bare
    found = []
    for text, (rows, cols) in windows:
        near = own[rows, cols]
        if not near.any():
            continue
        r, c = np.nonzero(near)
        lowest, left, right = rows.start + r.max(), cols.start + c.min(), cols.start + c.max() + 1
        below = np.flatnonzero(bare[lowest + 1 : lowest + 1 + INK_WINDOW_PX, left:right].any(axis=1))
        found.append((" ".join(text.get_text().split()), int(below[0]) if below.size else INK_WINDOW_PX))
    return found


def _legend_frames(figure: Figure, renderer):
    return [
        (legend, legend.get_frame().get_window_extent(renderer))
        for legend in figure.findobj(Legend)
        if legend.get_visible() and legend.get_texts()
    ]




def _window(box_: Bbox, crop: Bbox, shape, dpi: float, slack: int = INK_SLACK_PX) -> tuple[slice, slice]:
    """The PNG rows and columns around a display-space box, ``slack`` px beyond it (the crop rounds to a pixel)."""
    height, width = shape
    left, right = box_.x0 - crop.x0 * dpi, box_.x1 - crop.x0 * dpi
    bottom, top = box_.y0 - crop.y0 * dpi, box_.y1 - crop.y0 * dpi
    return (
        slice(max(int(height - top) - slack, 0), min(int(np.ceil(height - bottom)) + slack, height)),
        slice(max(int(left) - slack, 0), min(int(np.ceil(right)) + slack, width)),
    )


def _legend_clearances(figure: Figure, renderer) -> list[tuple[str, float, str]]:
    """(legend entries, blank px to the nearest ink or other legend, what it is) for every legend.

    The legend's ink is the PNG with every legend less the PNG without them; its neighbours are the ink of the PNG
    without any legend (panel data and edges, text, ticks, marks, the bar) and the other legends' ink. A legend drawn
    inside its own panel (loc 'best' over the data) is not read: it is not seated clear of anything.
    """
    frames = [
        (legend, frame)
        for legend, frame in _legend_frames(figure, renderer)
        if not any(ax.get_visible() and _inside(frame, ax.get_window_extent(renderer)) for ax in figure.axes)
    ]
    if not frames:
        return []
    ink = _InkReader(figure, renderer)
    windows = [_window(frame, ink.crop, ink.full.shape, figure.dpi) for _, frame in frames]
    bare = ink.render([legend for legend, _ in frames])
    own = ink.full & ~bare
    boxes = []
    for (legend, _), (rows, cols) in zip(frames, windows, strict=True):
        near = own[rows, cols]
        if near.any():
            r, c = np.nonzero(near)
            boxes.append(
                (legend, (rows.start + r.min(), rows.start + r.max() + 1, cols.start + c.min(), cols.start + c.max() + 1))
            )
    gaps = []
    for legend, (top, bottom, left, right) in boxes:
        name = "/".join(t.get_text() for t in legend.get_texts())[:60]
        row0, col0 = max(top - INK_WINDOW_PX, 0), max(left - INK_WINDOW_PX, 0)
        rows, cols = np.nonzero(bare[row0 : bottom + INK_WINDOW_PX, col0 : right + INK_WINDOW_PX])
        rows, cols = rows + row0, cols + col0
        dx = np.maximum(left - (cols + 1), cols - right)
        dy = np.maximum(top - (rows + 1), rows - bottom)
        least, kind = (float(np.maximum(dx, dy).min()), "ink") if rows.size else (np.inf, "ink")
        for other, (o_top, o_bottom, o_left, o_right) in boxes:
            if other is not legend:
                apart = max(left - o_right, o_left - right, top - o_bottom, o_top - bottom)
                if apart < least:
                    least, kind = float(apart), "another legend"
        gaps.append((name, least, kind))
    return gaps


def _text_overlaps(figure: Figure, renderer) -> list[tuple[str, str, float]]:
    """(a, b, overlap px) for every two drawn texts whose boxes overlap by more than ``OVERLAP_PX`` both ways."""
    items = [(" ".join(t.get_text().split()), _ink(t, renderer)) for t in _drawn_texts(figure)]
    found = []
    for i, (a_name, a) in enumerate(items):
        for b_name, b in items[i + 1 :]:
            across = min(a.x1, b.x1) - max(a.x0, b.x0)
            down = min(a.y1, b.y1) - max(a.y0, b.y0)
            if across > OVERLAP_PX and down > OVERLAP_PX:
                found.append((a_name, b_name, min(across, down)))
    return found


def _label_gaps(figure: Figure, renderer) -> list[tuple[str, str, float]]:
    """(a, b, px) for every two labels that are not overlapping (that is a text overlap) yet closer than the floor."""
    items = [(" ".join(t.get_text().split()), _ink(t, renderer)) for t in _label_texts(figure)]
    found = []
    for i, (a_name, a) in enumerate(items):
        for b_name, b in items[i + 1 :]:
            gap = _gap(a, b)
            if -OVERLAP_PX <= gap < LABEL_GAP_PX - TOLERANCE_PX:
                found.append((a_name, b_name, gap))
    return found


def _bar_findings(figure: Figure, renderer) -> list[tuple[str, float, float]]:
    """(what, px, floor) for the scale bar: its least clearance from everything and its height above an axis name."""
    found = []
    for bar in figure.findobj(AnchoredSizeBar):
        window = bar.get_window_extent(renderer)
        own = set(bar.findobj(Text))
        others = tsb._obstacles(figure, renderer, own)
        least = min((_gap(window, other) for _, other in others if other.width and other.height), default=np.inf)
        found.append(("clear of everything drawn", least, BAR_CLEAR_PX))
        names = [t for t in figure.texts if t.get_text().strip()]
        names += [ax.xaxis.label for ax in figure.axes if ax.get_visible() and ax.xaxis.label.get_text().strip()]
        for name in names:
            box_ = name.get_window_extent(renderer)
            if box_.x1 > window.x0 and box_.x0 < window.x1 and box_.y1 <= window.y1:
                found.append((f"above {name.get_text()!r}", window.y0 - box_.y1, BAR_TO_AXIS_NAME_PX))
    return found


def _colorbar_axes(figure: Figure) -> set:
    return {ax for ax in figure.axes if hasattr(ax, "_colorbar")}


def _equal_panels(figure: Figure, renderer) -> list[tuple[str, set]]:
    """Per gridspec of equal cells, the distinct (width, height) of its panels, when they differ."""
    bars = _colorbar_axes(figure)
    groups: dict[int, list] = {}
    for ax in figure.axes:
        if not ax.get_visible() or ax in bars or ax.get_subplotspec() is None:
            continue
        groups.setdefault(id(ax.get_subplotspec().get_gridspec()), []).append(ax)
    found = []
    for panels in groups.values():
        spec = panels[0].get_subplotspec().get_gridspec()
        if len(set(spec.get_width_ratios())) > 1 or len(set(spec.get_height_ratios())) > 1 or len(panels) < 2:
            continue
        sizes = [(ax.get_window_extent(renderer).width, ax.get_window_extent(renderer).height) for ax in panels]
        widths, heights = zip(*sizes, strict=True)
        if max(widths) - min(widths) > PANEL_TOLERANCE_PX or max(heights) - min(heights) > PANEL_TOLERANCE_PX:
            found.append(("panel sizes", {(round(w, 1), round(h, 1)) for w, h in sizes}))
    return found


def _panel_floors(figure: Figure, renderer) -> list[tuple[int, float, float]]:
    """Per panel of the figure, its index and its (width, height) in pixels of the stored PNG."""
    scale = figures.FIGURE_STYLE["savefig.dpi"] / figure.dpi
    sizes = []
    for index, ax in enumerate(panel_axes(figure)):
        box_ = ax.get_window_extent(renderer)
        sizes.append((index, box_.width * scale, box_.height * scale))
    return sizes


MEASURED: Counter = Counter()  # what the audit read, over the session: a check that reads nothing proves nothing


def audit(figure: Figure) -> list[Violation]:
    """Every violation of the developer's floors in the figure as a notebook cell shows it."""
    renderer = _seated(figure)
    found = []
    bar_findings = _bar_findings(figure, renderer)
    MEASURED["scale bars"] += sum(what.startswith("clear") for what, _, _ in bar_findings)
    for what, px, floor in bar_findings:
        if px < floor:
            found.append(Violation("scale-bar", f"the scale bar is {px:.1f} px {what} (floor {floor:g})"))
    for a, b, px in _text_overlaps(figure, renderer):
        found.append(Violation("text-overlap", f"{a!r} overlaps {b!r} by {px:.1f} px"))
    MEASURED["labels"] += len(_label_texts(figure))
    for a, b, px in _label_gaps(figure, renderer):
        found.append(Violation("label-gap", f"{a!r} is {px:.1f} px from {b!r} (< {LABEL_GAP_PX:g})"))
    for ax in figure.axes:
        if any(isinstance(t, Annotation) and t.arrow_patch is not None for t in ax.texts):  # point labels with leaders
            MEASURED["panels with leaders"] += 1
            for kind, count in t11.overlaps(figure, ax).items():
                if count:
                    found.append(Violation("label-collision", f"{count} x {kind}"))
    for what, sizes in _equal_panels(figure, renderer):
        found.append(Violation("equal-panels", f"{what} differ: {sorted(sizes)}"))
    floor_width, floor_height = PANEL_FLOOR_PX
    for index, width, height in (panels := _panel_floors(figure, renderer)):
        if width < floor_width - TOLERANCE_PX or height < floor_height - TOLERANCE_PX:
            found.append(
                Violation(
                    "panel-floor",
                    f"panel {index} is {width:.0f} x {height:.0f} px (floor {floor_width} x {floor_height})",
                )
            )
    MEASURED["panels"] += len(panels)
    for text in _drawn_texts(figure):
        MEASURED["texts"] += 1
        if text.get_fontsize() < MIN_TEXT_PT:
            found.append(Violation("text-size", f"{text.get_text()[:30]!r} is {text.get_fontsize():g} pt"))
    # The ink checks save the figure (as figure_png does), so they come last: every measure above is of the drawn one.
    headings = _heading_clearances(figure, renderer)
    MEASURED["headings"] += len(headings)
    for text, gap in headings:
        if gap < HEADING_PX:
            found.append(Violation("heading-descender", f"{text!r} stands {gap} blank rows above its panel (< {HEADING_PX:g})"))
    legends = _legend_clearances(figure, renderer)
    MEASURED["legends"] += len(legends)
    for name, gap, against in legends:
        if gap < LEGEND_PX - INK_TOLERANCE_PX:
            found.append(
                Violation("legend-clearance", f"legend {name!r} is {gap:.1f} px from {against} (< {LEGEND_PX:g})")
            )
    return found


# --- the fixtures -----------------------------------------------------------------------------------------------

_WORLD: dict = {}


def _world(request) -> SimpleNamespace:
    """The shared inputs of every builder, made once per session from the sibling tests' fixtures."""
    if not _WORLD:
        tmp = request.getfixturevalue("tmp_path_factory").mktemp("audit")
        _WORLD["w"] = SimpleNamespace(
            hazard=request.getfixturevalue("hazard"),
            attribution=request.getfixturevalue("attribution"),
            runtime=_runtime_inputs(tmp),
        )
    return _WORLD["w"]


def _runtime_inputs(tmp) -> SimpleNamespace:
    small = trt.build_root(tmp / "small")
    table, prepare = trt.runtime_table(small, trt.EVENTS), trt.prepare_table(small, trt.EVENTS)
    roster_events = tuple(f"year.{i}_event_type.compound_event_id.{i}" for i in range(3))
    roster = trt.build_root(tmp / "roster", events=roster_events, members=trt.ROSTER_MEMBERS)
    full_table, full_prepare = trt.runtime_table(roster, roster_events), trt.prepare_table(roster, roster_events)
    groups = full_table.groupby(runtime._GROUP).groups
    frame = pd.DataFrame(
        {
            "event_id": roster_events,
            "swmm_coupling": [800.0] * 3,
            "rest_of_triton": [1200.0] * 3,
            "outside_timers": [34.0] * 3,
        }
    )
    splits = {
        runtime.group_label(full_table, *key): frame
        for key in groups
        if key[1] in ("triton", "tritonloose", "tritonswmm")
    }
    return SimpleNamespace(
        table=table, prepare=prepare, full_table=full_table, full_prepare=full_prepare, splits=splits,
        chain=tcc.roster_chain(),
    )  # fmt: skip


def _scaled_network():
    """The synthetic network and grid of the network tests, moved to project coordinates (as the notebook draws it)."""
    grid = replace(tn.GRID, x=3697000 + tn.GRID.x * 400, y=1060000 + tn.GRID.y * 1000)
    outline = box(3696800, 1059600, 3698800, 1061400)
    network = tn.synthetic_network(tn.PROJECT, tn.YEARS, exchange=True)
    geometry = network.projects[tn.PROJECT].geometry.copy()
    for field in ("node", "vertex", "polygon"):
        geometry[f"{field}_x"] = geometry[f"{field}_x"] * 400 + 3697000
        geometry[f"{field}_y"] = geometry[f"{field}_y"] * 1000 + 1060000
    network.projects[tn.PROJECT] = replace(network.projects[tn.PROJECT], geometry=geometry)
    return network, grid, geometry, outline


def _notebook_grid(n_y=537, n_x=551):
    """The notebook's 537 x 551 cell grid at 3.5 m, with a rectangle outline and a full study area."""
    grid = ProjectGrid(
        np.array(["e"]), ta.YEARS, 3697000.0 + np.arange(n_x) * 3.5, 1060000.0 + np.arange(n_y) * 3.5, "EPSG:32147", "d"
    )
    outline = box(grid.x[0], grid.y[0], grid.x[-1], grid.y[-1])
    return grid, outline, np.ones((n_y, n_x), dtype=bool)


def _counterfactual_notebook(n_y=537, n_x=551):
    grid, outline, study = _notebook_grid(n_y, n_x)
    plane = np.random.default_rng(0).uniform(0.0, 1.0, study.shape)
    return fa.counterfactual_fraction_map(
        grid, plane, plane[::-1], study.copy(), label="notebook 02", threshold=ta.THRESHOLD, rendering="binned",
        outline=outline, study_area=study,
    )  # fmt: skip


def _rank_series(members, values):
    return {member: tuple(RankAgreement(value, 40) for value in values) for member in members}


def _rank_notebook():
    """Notebook 03's rank figures: five pruned members at the four return periods."""
    members = ("t0p05", "t0p1", "t0p2", "t0p5", "t1p0")
    series = {
        m: tuple(RankAgreement(v - 0.02 * i, 30 + i) for v in (0.995, 1.0, 1.0, 0.99)) for i, m in enumerate(members)
    }
    return series, (1.0, 2.0, 5.0, 10.0)


def _comparison_figure():
    comparison = compare_elements(
        list("ABCD"), [[1.0, 2.0, 3.0, 4.0]], list("ACD"), [[1.5, np.nan, 4.5]],
        reference="full", member="pruned", panels=(1.0,),
    )  # fmt: skip
    return fr.network_comparison_map(
        tr.GRID, tr.NODES, "node", comparison, variable="tot_flooded_vol", label="pruned minus full", outline=tr.OUTLINE
    )


def _outfall():
    return loose_coupling.SewerOutfall(
        np.array(["e1", "e2", "e3"]),
        np.array([1.0e6, np.nan, 2.0e6]),
        {"external_inflow": np.array([3.0e6, 1.0e6, 2.0e6]), "external_outflow": np.array([2.5e6, 1.0e6, 2.1e6])},
        {},
    )


_TYPES = ["pluvial_event", "coastal_event", "combined_event"]


def _plain_and_loose():
    rng = np.random.default_rng(3)
    ids = np.arange(6)
    plain = SimpleNamespace(event_ids=ids, peak=rng.uniform(1e6, 9e6, 6), final=rng.uniform(1e6, 9e6, 6))
    loose = SimpleNamespace(event_ids=ids, peak=rng.uniform(1e6, 9e6, 6), final=rng.uniform(1e6, 9e6, 6))
    return plain, loose, _TYPES * 2


def _cost_fidelity(kind):
    if kind == "slide-27":
        return runtime.cost_fidelity_figure(
            t11.COSTS,
            {"median": t11.MEDIAN, "90th percentile": t11.P90},
            t11.TARGETS,
            ylabel="Absolute X-year depth difference to the full network (m)",
        )
    return runtime.cost_fidelity_figure(t11.COSTS, {"rank agreement": t11.RANK}, t11.TARGETS, ylabel="Rank agreement")


def _frames():
    counts = pd.DataFrame(
        [
            dict(
                cover="f_min=0", threshold_m=0.01, n_features=19, n_exposed=4, n_not_exposed=13, n_unknown=2,
                equivalent_exposed_count=2.3,
            )
        ]
    )  # fmt: skip
    rows = []
    for kind, member, points in [("member", "Full", [5, 6]), ("member", "Pruned", [7, 4]), ("minus Full", "Pruned", [2, -2])]:
        for target, point in zip([1.0, 5.0], points, strict=True):
            rows.append(
                dict(
                    kind=kind, member=member, group="all", cover="f_min=0", threshold_m=0.01, return_period_years=target,
                    point=point, lower=point - 1 if target == 1 else np.nan, upper=point + 1 if target == 1 else np.nan,
                )
            )  # fmt: skip
    return counts, pd.DataFrame(rows)


def _units():
    return gpd.GeoDataFrame(
        {"id": ["a", "b", "c"]},
        geometry=[box(-1, -1.5, 1, 4.5), box(1, -1.5, 3, 4.5), box(3, -1.5, 5, 4.5)],
        crs="EPSG:32147",
    )


def _driver_shares():
    return pd.DataFrame(
        {"exposed_area_m2": [4.0, 2.0], "pluvial": [0.2, 0.6], "coastal": [0.3, 0.3], "compound": [0.5, 0.1]},
        index=["a", "b"],
    )


def _flood_area():
    rows = [
        {"feature_id": u, "target": t, "depth_lower_m": lo, "depth_upper_m": hi, "area_m2": 4.0 * (i + 1) * t}
        for i, u in enumerate(("a", "b"))
        for t in trp.TARGETS
        for lo, hi in zip(trp.EDGES_3, (*trp.EDGES_3[1:], np.inf), strict=True)
    ]
    return pd.DataFrame(rows)


def _scatter():
    precip, level, volumes = tes._scatter_inputs()
    return fes.event_scatter_figure(precip, level, volumes)


_VALUES = np.array([[1, 2], [2, 3], [3, 4], [4, 10.0]])
_IDS = ["second", "first"]
_CLASSES = ["both", "tight only", "loose only", "neither"]
_FULL = np.full(tr.STUDY.shape, 0.2)
_PRUNED = np.array([[0.005, 0.2, 0.4], [0.1, 0.1, 0.0]])
_PANELS = {"t0p1": tr.DepthPanel(_PRUNED - _FULL, _FULL, _PRUNED)}
_RES_KW = {"outline": tr.OUTLINE, "study_area": tr.STUDY}
_CURVES = {
    member: (np.array([1.0, 2, 3, 4]), np.array([0.5, 1.5, 2.5, 3.5]), np.array([1.5, 2.5, 3.5, 4.5]))
    for member in ("full", "t0p1", "t0p2")
}


def _a_kw():
    return {"label": "x", "outline": ta.OUTLINE, "study_area": ta.STUDY}


# The study area is about square, but the sibling tests' toy grids are 1:2 or 2:1, which under equal-aspect axes puts
# a panel of several columns or rows below the panel floor by the data's shape alone. The figures the floor binds are
# registered on a square grid (a cell 10 wide and 20 tall in a 2 x 4 grid), the shape of the real one.
_SQUARE_Y = np.array([20.0, 0.0])
_SQUARE_OUTLINE = box(-5, -10, 35, 30)


def _square(grid: ProjectGrid) -> ProjectGrid:
    return replace(grid, y=_SQUARE_Y)


def _square_hazard(hazard):
    return replace(hazard, projects={name: _square(grid) for name, grid in hazard.projects.items()})


_FRACTION = np.full((2, 4), 0.5)
_CODES = np.array([[0, 1, 2, 3], [3, 2, 1, 0]], dtype=np.uint8)
_COUNTS = np.array([[4, 3, 0, 0], [2, 1, 0, 0]])
_KEY = (ta.PROJECT, ta.FAMILIES[0])


def _spatial_member():
    return replace(te._spatial(), member="norfolk_resolution_t1p0", reference="full")


def _bands(n):
    return fx.distance_band_map(
        te.GRID, {f"m{i}": replace(te._spatial(), member=f"m{i}") for i in range(n)},
        outline=te.OUTLINE, study_area=te.STUDY,
    )  # fmt: skip


def _network_point(w):
    network = tn.synthetic_network(ta.PROJECT, ta.YEARS, exchange=False)
    fractions = np.array([[0.5, np.nan], [0.25, np.nan], [0.0, np.nan]], dtype=np.float32)
    shaped = replace(
        w.attribution, network={(tn.TIGHT, tn.LINK, 10): NetworkAttribution(fractions, np.array([0, 1]))}
    )
    return fa.attribution_network_point_map(
        shaped, network, (ta.PROJECT, tn.TIGHT, "link", "max_flow"), 10, ta.GRID, outline=ta.OUTLINE
    )


def _map_panels(w):
    grid = w.hazard.projects["combined"]
    plane = w.hazard.families[tf.LEFT].point[0]
    scale = MapScale(mpl.colormaps["Blues"], Normalize(0, 1), "Depth (m)")
    return figures.map_panels(
        "x", grid, [plane, plane], ["a", "b"], [scale, scale], outline=tf.OUTLINE, study_area=tf.STUDY,
        row_labels=["r"],
    )  # fmt: skip


def _networks(w):
    network, grid, _, outline = _scaled_network()
    return list(nf.network_figures(network, {tn.PROJECT: grid}, outline=outline))


def _net(build):
    """A builder given the scaled network's (grid, geometry, outline)."""

    def make(w):
        _, grid, geometry, outline = _scaled_network()
        return build(grid, geometry, outline)

    return make


# one builder per (function, variant); a builder returns a Figure or a list of (name, Figure)
Builder = Callable[[SimpleNamespace], "Figure | list[tuple[str, Figure]]"]
REGISTRY: dict[str, tuple[Callable, Builder]] = {}


def _add(function: Callable, variant: str, build: Builder) -> None:
    REGISTRY[f"{function.__module__.rsplit('.', 1)[-1]}.{function.__name__}:{variant}"] = (function, build)


# figures.py
_add(figures.map_panels, "two panels, a row label", _map_panels)
_add(figures.binned_hazard_map, "10-year", lambda w: figures.binned_hazard_map(w.hazard, tf.LEFT, 10, **tf.KW))
_add(
    figures.continuous_hazard_map, "log",
    lambda w: figures.continuous_hazard_map(
        w.hazard, tf.OTHER, 10, threshold=0.02, scale="log", outline=tf.OUTLINE, study_area=tf.STUDY
    ),
)  # fmt: skip
_add(figures.ci_width_map, "10-year", lambda w: figures.ci_width_map(w.hazard, tf.LEFT, 10, **tf.KW))
_add(figures.contrast_map, "10-year", lambda w: figures.contrast_map(w.hazard, tf.PAIR, 10, **tf.KW))
_add(
    figures.contrast_small_multiples, "binned",
    lambda w: figures.contrast_small_multiples(w.hazard, tf.PAIR, (1, 2, 5, 10), rendering="binned", **tf.KW),
)  # fmt: skip
_add(
    figures.contrast_pair_figure, "continuous",
    lambda w: figures.contrast_pair_figure(
        _square_hazard(w.hazard), [tf.PAIR, tf.PAIR], (1, 2, 5, 10), rendering="continuous",
        threshold=0.01, outline=_SQUARE_OUTLINE, study_area=tf.STUDY,
    ),
)  # fmt: skip
_add(
    figures.flooded_in_one_only_map, "two thresholds",
    lambda w: figures.flooded_in_one_only_map(
        w.hazard, tf.PAIR, 10, thresholds=(0.01, 0.1), outline=tf.OUTLINE, study_area=tf.STUDY
    ),
)  # fmt: skip
_add(
    figures.flooded_in_one_only_pair_map, "two rows",
    lambda w: figures.flooded_in_one_only_pair_map(
        _square_hazard(w.hazard), [tf.PAIR, tf.PAIR], 10, thresholds=(0.01, 0.1),
        outline=_SQUARE_OUTLINE, study_area=tf.STUDY,
    ),
)  # fmt: skip
_add(
    figures.flooded_area_plot, "one family",
    lambda w: figures.flooded_area_plot(w.hazard, [tf.LEFT], threshold=0.01, study_area=tf.STUDY),
)  # fmt: skip

# figures_attribution.py
_add(
    fa.attribution_point_map, "binned",
    lambda w: fa.attribution_point_map(w.attribution, _KEY, 1, ta.GRID, rendering="binned", **ta.KEYWORDS),
)  # fmt: skip
_add(
    fa.attribution_median_map, "continuous",
    lambda w: fa.attribution_median_map(w.attribution, _KEY, 1, ta.GRID, rendering="continuous", **ta.KEYWORDS),
)  # fmt: skip
for _function in (
    fa.attribution_spread_map, fa.attribution_eligible_map, fa.attribution_any_map, fa.attribution_share_map,
    fa.attribution_driver_map,
):  # fmt: skip
    _add(_function, "1-year", lambda w, _f=_function: _f(w.attribution, _KEY, 1, ta.GRID, **ta.KEYWORDS))
_add(fa.attribution_network_point_map, "10-year", _network_point)
_add(
    fa.attribution_fraction_panel, "binned",
    lambda w: fa.attribution_fraction_panel(w.attribution, _KEY, (1, 10), ta.GRID, rendering="binned", **ta.KEYWORDS),
)  # fmt: skip
_add(
    fa.counterfactual_fraction_map, "small grid",
    lambda w: fa.counterfactual_fraction_map(
        ta.GRID, _FRACTION, _FRACTION, ta.DOMAIN, threshold=0.01, rendering="binned", **_a_kw()
    ),
)  # fmt: skip
for _shape in ((537, 551), (537, 520), (520, 551), (480, 551), (537, 480)):  # a heading's ink row depends on the panel
    _add(
        fa.counterfactual_fraction_map, f"notebook 02 shape {_shape[0]} x {_shape[1]}",
        lambda w, _s=_shape: _counterfactual_notebook(*_s),
    )  # fmt: skip
_add(
    fa.depth_difference_map, "continuous",
    lambda w: fa.depth_difference_map(
        ta.GRID, np.full((2, 4), 0.5), [_FRACTION] * 3, ta.DOMAIN, threshold=0.01, rendering="continuous", **_a_kw()
    ),
)  # fmt: skip
_add(
    fa.exceedance_class_map, "1-year",
    lambda w: fa.exceedance_class_map(ta.GRID, _CODES, ta.DOMAIN, threshold=0.01, target=1, **_a_kw()),
)  # fmt: skip
_add(
    fa.dominance_class_map, "1-year",
    lambda w: fa.dominance_class_map(ta.GRID, _CODES, ta.DOMAIN, threshold=0.01, target=1, **_a_kw()),
)  # fmt: skip
_add(
    fa.exceedance_share_map, "three thresholds",
    lambda w: fa.exceedance_share_map(
        ta.GRID, [np.ones((2, 4))] * 3, [np.full((2, 4), 3)] * 3, (0.01, 0.03, 0.1), ta.DOMAIN, target=1, **_a_kw()
    ),
)  # fmt: skip
_add(
    fa.sensitivity_figure, "any map",
    lambda w: fa.sensitivity_figure(
        ta.GRID, [_CODES] * 3, (0.05, 0.1, 0.2), parameter="compound_threshold", map_kind="any", threshold=0.01,
        target=1, **_a_kw(),
    ),
)  # fmt: skip
_add(
    fa.t_scenario_figure, "driver map",
    lambda w: fa.t_scenario_figure(
        ta.GRID, [_CODES] * 3, (0.01, 0.03, 0.1), map_kind="driver", domain=ta.DOMAIN, target=1, **_a_kw()
    ),
)  # fmt: skip
_add(
    fa.negative_count_map, "four cutoffs",
    lambda w: fa.negative_count_map(
        _square(ta.GRID), [np.ones((2, 4))] * 4, (0, 0.001, 0.01, 0.03), ta.DOMAIN,
        label="x", outline=_SQUARE_OUTLINE, study_area=ta.STUDY,
    ),
)  # fmt: skip
_add(
    fa.negative_deficit_histogram, "default",
    lambda w: fa.negative_deficit_histogram(np.arange(fa.NEGATIVE_BINS), (0.001, 0.01), label="x"),
)  # fmt: skip
_add(
    fa.negative_joint_histogram, "default",
    lambda w: fa.negative_joint_histogram(np.ones((fa.NEGATIVE_BINS, fa.NEGATIVE_BINS)), label="x"),
)  # fmt: skip
_add(
    fa.event_fraction_map, "three targets",
    lambda w: fa.event_fraction_map(
        ta.GRID, [np.array([[0.5, 0.25, np.nan, np.nan], [1.0, 0.0, 0.75, np.nan]])] * 3, ta.DOMAIN,
        threshold=ta.THRESHOLD, rendering="binned", **_a_kw(),
    ),
)  # fmt: skip
for _driver in fa.DRIVERS:
    _add(fa.all_events_fraction_map, f"driver:{_driver}", lambda w, _driver=_driver: tsb._all_events(_driver))
_add(
    fa.event_class_map, "dominance",
    lambda w: fa.event_class_map(
        ta.GRID, ta.C36_CODES["dominance"], "dominance", ta.DOMAIN, threshold=ta.THRESHOLD, **_a_kw()
    ),
)  # fmt: skip
_add(
    fa.event_class_maps, "three rules",
    lambda w: fa.event_class_maps(
        ta.GRID, *(ta.C36_CODES[rule] for rule in ta.RULES), ta.DOMAIN, threshold=ta.THRESHOLD, **_a_kw()
    ),
)  # fmt: skip
_add(
    fa.multi_event_class_map, "three populations",
    lambda w: fa.multi_event_class_map(
        ta.GRID, [np.array([[0, 1, 3, 3], [2, 2, 0, 3]], dtype=np.uint8)] * 3, ["a", "b", "c"], ta.DOMAIN,
        threshold=ta.THRESHOLD, **_a_kw(),
    ),
)  # fmt: skip
_add(
    fa.multi_event_share_class_map, "default",
    lambda w: fa.multi_event_share_class_map(
        ta.GRID, np.array([[0, 1, 4, 4], [3, 2, 0, 4]], dtype=np.uint8), ta.DOMAIN, threshold=ta.THRESHOLD, **_a_kw()
    ),
)  # fmt: skip
_add(fa.event_id_map, "notebook shape", lambda w: ta._notebook_layout(named_labels=False)[0])
_add(
    fa.unique_event_count_map, "two targets",
    lambda w: fa.unique_event_count_map(
        ta.GRID, [np.array([[1, 2, 0, 0], [3, 400, 2, 0]]), np.array([[2, 2, 0, 0], [3, 3, 2, 0]])], (1, 2),
        ta.DOMAIN, **_a_kw(),
    ),
)  # fmt: skip
_add(
    fa.negative_event_map, "three classes",
    lambda w: fa.negative_event_map(
        ta.GRID, np.array([[0, 1, 3, 3], [2, 3, 0, 3]], dtype=np.uint8), ta.DOMAIN, **_a_kw()
    ),
)  # fmt: skip
_add(fa.deeper_count_map, "default", lambda w: fa.deeper_count_map(ta.GRID, _COUNTS, _COUNTS, ta.DOMAIN, **_a_kw()))
_add(
    fa.negative_by_event_type_figure, "three types",
    lambda w: fa.negative_by_event_type_figure(
        ["surge", "rain", "compound"], [10, 5, 7], [4, 8, 6], [1000, 500, 700], label="x"
    ),
)  # fmt: skip

# figures_exposure.py
_add(
    fx.depth_class_map, "default",
    lambda w: fx.depth_class_map(te.GRID, te._spatial(), 2.0, outline=te.OUTLINE, study_area=te.STUDY),
)  # fmt: skip
_add(fx.distance_band_map, "three members", lambda w: _bands(3))
_add(
    fx.class_confusion_figure, "default",
    lambda w: fx.class_confusion_figure(_spatial_member(), 2, study_area=te.STUDY),
)  # fmt: skip
_add(
    fx.stratum_statistics_figure, "material",
    lambda w: fx.stratum_statistics_figure(_spatial_member(), 2, metric="material"),
)  # fmt: skip
_add(
    fx.stratum_statistics_figure, "coverage",
    lambda w: fx.stratum_statistics_figure(_spatial_member(), 2, metric="coverage"),
)  # fmt: skip
_add(
    fx.feature_exposure_figure, "two members",
    lambda w: fx.feature_exposure_figure(
        {"full": te._aggregate(), "t0p1": te._aggregate()}, 2, layer="vgin_parcels", measure="area", cover="f_min=0"
    ),
)  # fmt: skip
_add(
    fx.feature_count_figure, "one member",
    lambda w: fx.feature_count_figure({"Full": _frames()[0]}, 1.0, layer="Buildings", cover="f_min=0"),
)  # fmt: skip
_add(
    fx.cover_sensitivity_figure, "default",
    lambda w: fx.cover_sensitivity_figure(te._aggregate(), 2, layer="vgin_parcels", member="t0p2", measure="area"),
)  # fmt: skip
_add(
    fx.unit_exposure_map, "default",
    lambda w: fx.unit_exposure_map(
        te.GRID, _units(), te._aggregate(), 1.0, layer="Footprints", member="Full", measure="area", threshold=0.01,
        cover="f_min=0", outline=te.OUTLINE, unit_column="id",
    ),
)  # fmt: skip
_add(
    fx.depth_class_map, "five edges",
    lambda w: fx.depth_class_map(
        te.GRID, replace(te._spatial(), reference_class=np.array([[[0, 5, -1], [3, 1, -1]]]),
                         member_class=np.array([[[1, 4, -1], [2, 1, 0]]])),
        2.0, outline=te.OUTLINE, study_area=te.STUDY, depth_edges=trp.EDGES_5,
    ),
)  # fmt: skip
_add(
    fx.feature_class_change_map, "three representations, five edges",
    lambda w: fx.feature_class_change_map(
        te.GRID, trp._feature_world(trp.EDGES_5)[0], trp._feature_world(trp.EDGES_5)[1], "tritonswmm", trp.TARGETS,
        trp.EDGES_5, 1, layer="Roads", outline=te.OUTLINE,
    ),
)  # fmt: skip
_add(
    fx.feature_first_target_map, "one representation",
    lambda w: fx.feature_first_target_map(
        te.GRID, trp._feature_world(trp.EDGES_3)[0], trp._feature_world(trp.EDGES_3)[1]["swmm"], trp.TARGETS,
        trp.EDGES_3, 0, member="swmm", layer="Roads", outline=te.OUTLINE,
    ),
)  # fmt: skip
_add(
    fx.unit_flood_area_map, "four targets",
    lambda w: fx.unit_flood_area_map(
        te.GRID, _units(), _flood_area(), trp.TARGETS, trp.EDGES_3, 2,
        layer="Census blocks", member="TRITON-SWMM", unit_column="id", outline=te.OUTLINE,
    ),
)  # fmt: skip
_add(
    fae.unit_driver_share_map, "three drivers",
    lambda w: fae.unit_driver_share_map(
        te.GRID, _units(), _driver_shares(), 2.0, layer="Census blocks", member="TRITON-SWMM", unit_column="id",
        outline=te.OUTLINE,
    ),
)  # fmt: skip
_add(
    fae.feature_dominant_driver_map, "four classes and unexposed",
    lambda w: fae.feature_dominant_driver_map(
        te.GRID, tae._layer(), tae._result([0, 1, 2, tae.ae.NOT_EXPOSED]), 2.0, layer="Roads", member="TRITON-SWMM",
        outline=te.OUTLINE,
    ),
)  # fmt: skip
_add(
    fae.dominant_driver_totals_figure, "two layers",
    lambda w: fae.dominant_driver_totals_figure(
        {"Roads": tae._result([0, 1, 2, 3]).totals, "Buildings": tae._result([0, 0, 1, 2]).totals}, 2.0,
        member="TRITON-SWMM", unit="m",
    ),
)  # fmt: skip
_add(
    fx.exposure_frequency_figure, "member and minus Full",
    lambda w: fx.exposure_frequency_figure(
        _frames()[1], layer="Roads", quantity="Weighted exposed length", unit="m", threshold=0.01, cover="f_min=0"
    ),
)  # fmt: skip

# figures_resolution.py
_add(
    fr.member_depth_small_multiple, "two members",
    lambda w: fr.member_depth_small_multiple(
        tr.GRID, {"full": _PRUNED, "t0p1": _PRUNED}, 10, threshold=0.01, scale="linear", **_RES_KW
    ),
)  # fmt: skip
_add(
    fr.depth_difference_small_multiple, "binned",
    lambda w: fr.depth_difference_small_multiple(
        tr.GRID, _PANELS, label="x", threshold=0.01, rendering="binned", **_RES_KW
    ),
)  # fmt: skip
_add(
    fr.member_difference_small_multiple, "continuous",
    lambda w: fr.member_difference_small_multiple(
        tr.GRID, _PANELS, 1, reference="full", threshold=0.01, rendering="continuous", **_RES_KW
    ),
)  # fmt: skip
_add(
    fr.cross_experiment_small_multiple, "default",
    lambda w: fr.cross_experiment_small_multiple(tr.GRID, _PANELS, label="x", threshold=0.01, **_RES_KW),
)  # fmt: skip
_add(
    fr.interval_width_small_multiple, "default",
    lambda w: fr.interval_width_small_multiple(tr.GRID, {"t0p1": _PRUNED}, 1, **_RES_KW),
)  # fmt: skip
_add(
    fr.flooded_in_one_only_resolution_map, "two thresholds",
    lambda w: fr.flooded_in_one_only_resolution_map(
        tr.GRID, _FULL, _PRUNED, 1, reference="full", member="t0p1", thresholds=(0.01, 0.3), **_RES_KW
    ),
)  # fmt: skip
_add(
    fr.flooded_area_by_bin_plot, "two members",
    lambda w: fr.flooded_area_by_bin_plot(
        tr.GRID,
        {"full": np.full((2, 2, 3), 0.2, dtype=np.float32), "t0p1": np.full((2, 2, 3), 0.05, dtype=np.float32)},
        (1.0, 2.0), threshold=0.01, study_area=tr.STUDY,
    ),
)  # fmt: skip
_add(
    fr.unavailable_figure, "default",
    lambda w: fr.unavailable_figure("Cross-experiment: member minus TRITON-only", "event_start witness differs for e1"),
)  # fmt: skip
_add(
    fr.member_value_small_multiples, "links",
    _net(
        lambda grid, geometry, outline: fr.member_value_small_multiples(
            grid, geometry, "link", _IDS, _VALUES, tn.TARGET_SET, variable="max_flow", member="t0p1",
            family="tritonswmm", outline=outline,
        )
    ),
)  # fmt: skip
_add(
    fr.member_metric_map, "head difference",
    _net(
        lambda grid, geometry, outline: fr.member_metric_map(
            grid, geometry, MetricValues(HEAD, "m", np.array(_IDS), _VALUES, tn.TARGET_SET), member="t0p1",
            family="tritonswmm", outline=outline,
        )
    ),
)  # fmt: skip
_add(
    fr.member_metric_map, "duration proxy",
    _net(
        lambda grid, geometry, outline: fr.member_metric_map(
            grid, geometry, MetricValues(PROXY, "years", np.array(_IDS), np.array([[2.0, np.inf]]), (2.0,)),
            member="t0p1", family="tritonswmm", outline=outline,
        )
    ),
)  # fmt: skip
_add(fr.network_comparison_map, "removed and invalid", lambda w: _comparison_figure())
_add(
    fr.rank_agreement_figure, "two members",
    lambda w: fr.rank_agreement_figure(_rank_series(("t0p1", "t0p2"), (0.9, 0.8)), (1, 2), label="rank"),
)  # fmt: skip
_add(
    fr.rank_agreement_figure, "notebook 03 shape",
    lambda w: fr.rank_agreement_figure(*_rank_notebook(), label="rank"),
)  # fmt: skip
_add(
    fr.rank_disagreement_figure, "two members",
    lambda w: fr.rank_disagreement_figure(_rank_series(("t0p1", "t0p2"), (0.9, 0.8)), (1, 2), label="rank"),
)  # fmt: skip
_add(
    fr.rank_disagreement_figure, "notebook 03 shape",
    lambda w: fr.rank_disagreement_figure(*_rank_notebook(), label="rank"),
)  # fmt: skip
_add(
    fr.member_exchange_figure, "three members",
    lambda w: fr.member_exchange_figure((1.0, 2.0, 5.0, 10.0), _CURVES, quantity="volume"),
)  # fmt: skip

# figures_event_summary.py
_add(
    fes.volume_timeseries_figure, "2x3",
    lambda w: fes.volume_timeseries_figure(tes._panels(np.random.default_rng(1)), "2x3"),
)  # fmt: skip
_add(
    fes.volume_timeseries_figure, "3x2",
    lambda w: fes.volume_timeseries_figure(tes._panels(np.random.default_rng(1)), "3x2"),
)  # fmt: skip
_add(fes.event_scatter_figure, "nine events", lambda w: _scatter())

# network_figures.py
_add(nf.network_figures, "every kind", _networks)
_add(
    nf.network_small_multiples, "links",
    _net(
        lambda grid, geometry, outline: nf.network_small_multiples(
            grid, geometry, "link", _IDS, _VALUES, tn.TARGET_SET, variable="max_flow", label="x", outline=outline
        )
    ),
)  # fmt: skip
_add(
    nf.network_value_small_multiples, "links",
    _net(
        lambda grid, geometry, outline: nf.network_value_small_multiples(
            grid, geometry, "link", _IDS, _VALUES, tn.TARGET_SET, variable="max_flow", family=tn.TIGHT, outline=outline
        )
    ),
)  # fmt: skip
_add(
    nf.network_difference_small_multiples, "links",
    _net(
        lambda grid, geometry, outline: nf.network_difference_small_multiples(
            grid, geometry, "link", _IDS, _VALUES, tn.TARGET_SET, variable="max_flow", outline=outline
        )
    ),
)  # fmt: skip
_add(
    nf.head_difference_small_multiples, "difference",
    _net(
        lambda grid, geometry, outline: nf.head_difference_small_multiples(
            grid, geometry, _IDS, _VALUES, tn.TARGET_SET, family=tn.TIGHT, difference=True, outline=outline
        )
    ),
)  # fmt: skip
_add(
    nf.duration_proxy_map, "default",
    _net(
        lambda grid, geometry, outline: nf.duration_proxy_map(
            grid, geometry, _IDS, np.array([2.0, np.inf]), family=tn.TIGHT, outline=outline
        )
    ),
)  # fmt: skip
_add(
    nf.network_class_map, "four classes",
    _net(
        lambda grid, geometry, outline: nf.network_class_map(
            grid, geometry, "link", _IDS, np.array([1, 2]), _CLASSES, label="c", outline=outline
        )
    ),
)  # fmt: skip
_add(
    nf.duration_proxy_agreement_map, "four classes",
    _net(
        lambda grid, geometry, outline: nf.duration_proxy_agreement_map(
            grid, geometry, _IDS, np.array([1, 2]), _CLASSES, outline=outline
        )
    ),
)  # fmt: skip
_add(
    nf.proxy_flooding_comparison_map, "four classes",
    _net(
        lambda grid, geometry, outline: nf.proxy_flooding_comparison_map(
            grid, geometry, _IDS, np.array([1, 2]), _CLASSES, outline=outline
        )
    ),
)  # fmt: skip
_add(
    nf.exchange_return_period_figure, "one curve",
    lambda w: nf.exchange_return_period_figure(
        tn.TARGET_SET, {"coupled exchange to the surface": (_VALUES[:, 0], _VALUES[:, 0] - 1, _VALUES[:, 0] + 1)}
    ),
)  # fmt: skip
_add(
    nf.network_companion_scatter, "four targets",
    lambda w: nf.network_companion_scatter(_VALUES, _VALUES[::-1], tn.TARGET_SET, variable="max_flow"),
)  # fmt: skip
_add(
    nf.network_companion_summary, "default",
    lambda w: nf.network_companion_summary(_VALUES, _VALUES[::-1], tn.TARGET_SET, variable="max_flow"),
)  # fmt: skip

# loose_coupling.py
_add(
    loose_coupling.flood_volume_figure, "three models",
    lambda w: loose_coupling.flood_volume_figure({m: [1.0, 2.0] for m in loose_coupling.MODELS}, (1, 2)),
)  # fmt: skip
_add(
    loose_coupling.peak_final_volume_figure, "three types",
    lambda w: loose_coupling.peak_final_volume_figure(*_plain_and_loose()),
)  # fmt: skip
_add(
    loose_coupling.flooding_inflow_figure, "three types",
    lambda w: loose_coupling.flooding_inflow_figure(np.array([3.0, 2.0, 1.0]), np.array([1.0, 1.0, 0.5]), _TYPES),
)  # fmt: skip
_add(
    loose_coupling.outfall_continuity_figure, "three types",
    lambda w: loose_coupling.outfall_continuity_figure(_outfall(), _TYPES),
)  # fmt: skip
_add(
    loose_coupling.loose_minus_plain_map_figure, "three types",
    lambda w: loose_coupling.loose_minus_plain_map_figure(
        loose_coupling.type_mean_difference(np.ones((3, *tlc.GRID)), np.zeros((3, *tlc.GRID)), _TYPES),
        tlc._grid(), outline=box(-1, -1, 4, 3), study_area=np.ones(tlc.GRID, dtype=bool),
    ),
)  # fmt: skip

# runtime.py
_add(
    runtime.per_event_cost_figure, "resolution, wall",
    lambda w: runtime.per_event_cost_figure(w.runtime.table, campaign="resolution", view="wall"),
)  # fmt: skip
_add(
    runtime.all_configurations_figure, "core",
    lambda w: runtime.all_configurations_figure(w.runtime.table, view="core"),
)  # fmt: skip
_add(
    runtime.accumulated_cost_figure, "roster, wall",
    lambda w: runtime.accumulated_cost_figure(w.runtime.full_table, w.runtime.full_prepare, view="wall"),
)  # fmt: skip
_add(
    runtime.accumulated_cost_figure, "two campaigns, core",
    lambda w: runtime.accumulated_cost_figure(w.runtime.table, w.runtime.prepare, view="core"),
)  # fmt: skip
_add(runtime.speedup_figure, "default", lambda w: runtime.speedup_figure(runtime.speedup_table(w.runtime.table)))
_add(
    runtime.speedup_bars_figure, "default",
    lambda w: runtime.speedup_bars_figure(runtime.speedup_table(w.runtime.table)),
)  # fmt: skip
_add(runtime.chain_bounds_figure, "wall", lambda w: runtime.chain_bounds_figure(w.runtime.chain, view="wall"))
_add(runtime.triton_split_figure, "roster", lambda w: runtime.triton_split_figure(w.runtime.splits))
_add(runtime.cross_campaign_figure, "default", lambda w: runtime.cross_campaign_figure(w.runtime.table))
_add(runtime.cost_fidelity_figure, "slide 27", lambda w: _cost_fidelity("slide-27"))
_add(runtime.cost_fidelity_figure, "slide 28", lambda w: _cost_fidelity("slide-28"))


def _built(name: str, world) -> list[tuple[str, Figure]]:
    made = REGISTRY[name][1](world)
    return made if isinstance(made, list) else [(name, made)]


# --- the guard: no figure function escapes the audit ------------------------------------------------------------

# Modules that build a Figure and are audited through REGISTRY. A module that makes a Figure and is on neither list fails
# ``test_every_module_that_makes_a_figure_is_accounted_for``.
MODULES = (
    "figures", "figures_attribution", "figures_attribution_exposure", "figures_exposure", "figures_resolution", "figures_event_summary",
    "network_figures", "loose_coupling", "runtime",
)  # fmt: skip
# timelapse draws private frame strips (a head, a graph, a legend, a foot) that are composited into one image; its
# frames are measured by the timelapse tests, and it has no public function that returns a Figure.
EXEMPT_MODULES = {
    "timelapse": "private frame strips composited into one image; no public function returns a Figure",
}


def _package_modules():
    package_dir = Path(fast_track_eda.__file__).parent
    for info in pkgutil.iter_modules([str(package_dir)]):
        yield importlib.import_module(f"fast_track_eda.{info.name}")


def _returns_figure(function) -> bool:
    try:
        hints = typing.get_type_hints(function)
    except Exception:  # an annotation that cannot be resolved cannot be read as a Figure
        return False
    stack = [hints.get("return")]
    while stack:
        item = stack.pop()
        if item is Figure:
            return True
        if item is not None:
            stack.extend(typing.get_args(item))
    return False


def public_figure_functions() -> set[Callable]:
    """Every public function defined in the package whose return annotation is or contains a ``Figure``."""
    return {
        function
        for module in _package_modules()
        for name, function in vars(module).items()
        if inspect.isfunction(function)
        and function.__module__ == module.__name__
        and not name.startswith("_")
        and _returns_figure(function)
    }


def test_every_figure_function_is_registered():
    registered = {function for function, _ in REGISTRY.values()}
    missing = sorted(f"{f.__module__}.{f.__name__}" for f in public_figure_functions() - registered)
    assert not missing, f"public figure functions the audit does not draw: {missing}"


def test_the_registry_names_no_function_that_does_not_return_a_figure():
    found = public_figure_functions()
    extra = sorted(f"{f.__module__}.{f.__name__}" for f, _ in REGISTRY.values() if f not in found)
    assert not extra, extra


def _makes_figures(path: Path) -> bool:
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Call):
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
            if name in {"Figure", "figure", "subplots"}:
                return True
    return False


def test_every_module_that_makes_a_figure_is_accounted_for():
    package_dir = Path(fast_track_eda.__file__).parent
    makers = {path.stem for path in package_dir.glob("*.py") if _makes_figures(path)}
    accounted = set(MODULES) | set(EXEMPT_MODULES)
    assert makers == accounted, makers ^ accounted
    assert all(EXEMPT_MODULES.values())


def test_a_new_figure_function_is_found_by_its_annotation_alone():
    """The guard reads annotations, so a function added tomorrow is listed without anyone editing this file."""

    def fresh() -> Figure: ...

    def several() -> typing.Iterator[tuple[str, Figure]]: ...

    def other() -> int: ...

    assert _returns_figure(fresh) and _returns_figure(several) and not _returns_figure(other)
    assert fresh not in {function for function, _ in REGISTRY.values()}


# --- the audit of every figure ------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", list(REGISTRY))
def test_every_figure_is_clean(name, request):
    world = _world(request)
    violations = []
    for label, figure in _built(name, world):
        violations += [f"{label}: {v.check}: {v.detail}" for v in audit(figure)]
    assert not violations, "\n".join(violations)


# --- the measure turns red on what it promises to find (mutations) ------------------------------------------------


def _panel(size=(4, 3)):
    figure = Figure(figsize=size, dpi=100)
    ax = figure.add_axes((0.2, 0.2, 0.6, 0.55))
    return figure, ax


def _checks(figure):
    return {violation.check for violation in audit(figure)}


def test_a_heading_on_the_panel_edge_is_a_descender_violation():
    figure, ax = _panel()
    ax.text(0.5, 1.0, "Weighted share (g)", transform=ax.transAxes, ha="center", va="bottom", fontsize=12)
    assert "heading-descender" in _checks(figure)
    clean, ax = _panel()
    figures.panel_heading(ax, "Weighted share (g)")
    assert "heading-descender" not in _checks(clean)


def test_a_legend_tight_against_a_mark_that_sticks_out_of_the_panel_is_a_clearance_violation():
    figure, ax = _panel()
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.plot([0.5], [1.0], marker="o", markersize=12, clip_on=False, label="member")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), borderaxespad=0.6, fontsize=12)
    assert "legend-clearance" in _checks(figure)
    clean, ax = _panel()
    ax.plot([0, 1], [0, 1], label="member")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), borderaxespad=1.0, fontsize=12)
    assert "legend-clearance" not in _checks(clean)


def test_a_legend_drawn_against_a_heading_is_a_clearance_violation():
    figure, ax = _panel()
    ax.plot([0, 1], [0, 1], label="member")
    figures.panel_heading(ax, "Heading")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), borderaxespad=0.1, fontsize=12)
    assert "legend-clearance" in _checks(figure)


def test_two_texts_over_one_another_are_a_text_overlap():
    figure, ax = _panel()
    ax.text(0.5, 0.5, "first label", transform=ax.transAxes, fontsize=12)
    ax.text(0.5, 0.5, "second label", transform=ax.transAxes, fontsize=12)
    assert "text-overlap" in _checks(figure)


def test_labels_four_pixels_apart_are_a_label_gap_violation_and_eight_apart_are_not():
    def pair(gap_px):
        figure = Figure(figsize=(6, 3), dpi=100)
        first = figure.text(0.1, 0.5, "first", fontsize=12)
        renderer = FigureCanvasAgg(figure).get_renderer()
        right = first.get_window_extent(renderer).x1
        figure.text((right + gap_px) / figure.bbox.width, 0.5, "second", fontsize=12)
        return figure

    assert "label-gap" in _checks(pair(4))
    assert "label-gap" not in _checks(pair(9))


def test_a_scale_bar_label_three_pixels_above_the_axis_name_is_a_scale_bar_violation():
    figure, ax = _panel((6, 4))
    ax.set(xlim=(0, 1000), ylim=(0, 750), aspect="equal")
    ax.tick_params(labelbottom=False, labelleft=False)
    figures.draw_scale_bar(ax)
    renderer = FigureCanvasAgg(figure).get_renderer()
    figure.draw_without_rendering()
    (bar,) = figure.findobj(AnchoredSizeBar)
    window = bar.get_window_extent(renderer)
    name = figure.text(
        (window.x0 + window.x1) / 2 / figure.bbox.width, (window.y0 - 3) / figure.bbox.height, "Easting", va="top",
        ha="center", fontsize=12,
    )  # fmt: skip
    assert name.get_text() == "Easting"
    assert any(v.check == "scale-bar" and "Easting" in v.detail for v in audit(figure))


def test_panels_of_unequal_size_in_equal_cells_are_an_equal_panels_violation():
    figure = Figure(figsize=(6, 3), dpi=100, layout="none")
    left, right = figure.subplots(1, 2)
    right.set_position((0.55, 0.2, 0.2, 0.6))
    assert "equal-panels" in _checks(figure)
    even = Figure(figsize=(6, 3), dpi=100, layout="constrained")
    even.subplots(1, 2)
    assert "equal-panels" not in _checks(even)


def test_a_panel_below_the_floor_is_a_panel_floor_violation_and_one_at_the_floor_is_not():
    width, height = PANEL_FLOOR_PX

    def measured(w, h):
        figure = Figure(figsize=(6, 4), dpi=100, layout="none")
        ax = figure.add_subplot(1, 1, 1)
        ax.set_position((0.2, 0.2, w / 600, h / 400))
        return [v for v in audit(figure) if v.check == "panel-floor"]

    assert measured(width, height) == []
    assert measured(width - 1, height) and measured(width, height - 1)


def test_a_colorbar_is_no_panel_and_so_is_not_held_to_the_floor():
    figure = Figure(figsize=(6, 4), dpi=100, layout="constrained")
    ax = figure.add_subplot(1, 1, 1)
    image = ax.imshow(np.arange(4).reshape(2, 2))
    figure.colorbar(image, ax=ax, shrink=0.2, aspect=40)
    assert not any(v.check == "panel-floor" for v in audit(figure))


def test_a_text_below_the_house_size_is_a_text_size_violation():
    figure, ax = _panel()
    ax.text(0.5, 0.5, "tiny", transform=ax.transAxes, fontsize=7)
    assert "text-size" in _checks(figure)


def test_a_label_over_a_mark_is_a_label_collision():
    figure, ax = _panel()
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.plot(0.5, 0.5, "o", markersize=12)
    ax.annotate(
        "label", (0.5, 0.5), xytext=(0.5, 0.5), textcoords="data", fontsize=12, arrowprops={"arrowstyle": "-"}
    )
    assert "label-collision" in _checks(figure)


def test_a_panel_heading_keeps_three_blank_rows_over_a_panel_at_any_height_and_for_any_ink():
    """The rendered ink, not the text box: parentheses and descenders end below the box, and the raster rounds."""
    for text in ("Counterfactual (C − K)/C", "Counterfactual (C − P)/C", "Weighted share (g)", "flooding threshold 0.1 m"):
        for height in np.linspace(2.0, 6.0, 33):
            figure = Figure(figsize=(4, height), dpi=100)
            ax = figure.add_axes((0.2, 0.2, 0.6, 0.6))
            ax.fill_between([0, 1], 0, 1)  # data to the panel's top edge, as a map has
            figures.panel_heading(ax, text)
            ((_, rows),) = _heading_clearances(figure, _seated(figure))
            assert rows >= HEADING_PX, f"{text!r} over a panel {height:.2f} in high: {rows} blank rows"


def test_the_audit_read_every_kind_of_thing_it_promises_to_measure():
    """After the registry has been drawn (file order): each measure found things to read, so none is vacuous."""
    if not MEASURED["texts"]:
        pytest.skip("the registry was not drawn in this session")
    floors = {
        "headings": 40, "legends": 25, "scale bars": 20, "labels": 100, "texts": 1000, "panels with leaders": 4,
        "panels": 100,
    }  # fmt: skip
    short = {kind: MEASURED[kind] for kind, least in floors.items() if MEASURED[kind] < least}
    assert not short, short
