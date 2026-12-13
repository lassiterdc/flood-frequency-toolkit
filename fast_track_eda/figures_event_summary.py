"""Two static event-summary figures for the decks: volume time series per event, and the event scatter by model.

``volume_timeseries_figure`` draws one panel per named event with four lines against time: the pluvial-only run, the
coastal-only run, the combined run (both drivers in the simulation) and the compound interaction (flood depth that
exists only because both drivers act together). ``event_scatter_figure`` draws one panel per model, one point per
event, total precipitation depth against peak sea level, coloured by the model's peak surface flood volume on one
colour scale shared by the panels.

The data a figure draws is read once, by the functions of this module, from definitions the notebooks already use:

* ``timelapse.AttributionReader.read_volumes`` gives the four histories of one event (``timelapse.VolumeSeries``);
* ``read_event_scatter_data`` gives, per event, the prescribed rain depth and peak water level of
  ``timelapse.read_boundary_series`` (the depth the time-lapse players read out at the last frame, and the
  DEM-datum water level they graph) and, per model, ``loose_coupling.read_surface_volumes(...).peak``.

Figures take plain arrays, draw no caption or title (DR-48), and show names as ``figures.plain_label`` spells them.
Every drawn string is also stored in the PNG (``DRAWN_TEXT_KEY``) so that ``notebook_check`` can read what an
executed notebook's image says without reading pixels; ``check_drawn_text`` is the rule it applies. Display a figure
with ``display_event_figure`` inside a cell whose id is an entry of ``products.event_summary_notebook_products``.
"""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from re import IGNORECASE, search, sub

import matplotlib as mpl
import numpy as np
from matplotlib import patheffects
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.text import Text
from matplotlib.ticker import MaxNLocator
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from .figures import (
    FIGURE_STYLE,
    LEGEND_GAP_PT,
    MODEL_LABELS,
    figure_png,
    panel_fractions,
    panel_heading,
    plain_label,
    shared_colorbar,
)
from .figures_attribution import COMPOUND_COLOR
from .loose_coupling import MODELS, read_surface_volumes
from .products import ATTRIBUTION_EVENT_LABELS, EVENT_VOLUME_LAYOUTS
from .raw_tree import read_receipt
from .timelapse import VOLUME_LINES, VolumeSeries, cumulative_rain_mm, read_boundary_series

__all__ = [
    "DRAWN_TEXT_KEY",
    "EventScatterData",
    "LAYOUT_KEY",
    "LINE_LABELS",
    "SCATTER_MODELS",
    "SHORT_EVENT_NAMES",
    "VOLUME_UNIT",
    "check_drawn_text",
    "display_event_figure",
    "drawn_text",
    "event_figure_png",
    "event_scatter_figure",
    "read_event_scatter_data",
    "volume_panels",
    "volume_timeseries_figure",
]

DRAWN_TEXT_KEY = "fft_drawn_text"  # the PNG text chunk holding the JSON list of every visible string of the figure
LAYOUT_KEY = "fft_layout"  # the PNG text chunk holding the figure's panel grid as "rows x columns", e.g. "2x3"
VOLUME_UNIT = 1000.0  # m3 per plotted unit: volumes of 1 to 90 thousand m3 keep every tick label short at 12 pt
VOLUME_UNIT_LABEL = "thousand m³"
LINE_LABELS = {
    "pluvial": "Pluvial",
    "coastal": "Coastal",
    "combined": "Combined",
    "compound": "Compound interaction (signed)",  # the only drawn string that names compound
}
COMPOUND_CASING_PT = 1.6  # the black casing the compound line is drawn in, beyond its own width
LINE_COLORS = {"pluvial": "#2c7fb8", "coastal": "#d95f0e", "combined": "#252525", "compound": COMPOUND_COLOR}
LINE_STYLES = {"pluvial": "-", "coastal": "-", "combined": "-", "compound": "--"}
LINE_WIDTHS = {"pluvial": 2.0, "coastal": 2.0, "combined": 2.6, "compound": 2.2}
VOLUME_FIGSIZE = {"2x3": (13.0, 6.8), "3x2": (9.5, 10.2)}  # inches at 100 dpi
SCATTER_FIGSIZE = (13.0, 5.6)
SCATTER_MODELS = ("triton_only", "tritonswmm", "triton_loose")  # left to right: TRITON, TRITON-SWMM, TRITON-loose
SHORT_EVENT_NAMES = dict(
    zip(ATTRIBUTION_EVENT_LABELS, ("Isabel", "Nov 2009", "Irene", "Hermine", "Matthew", "Dorian"), strict=True)
)
TITLE_WRAP = 30  # characters per line of a panel title
POINT_SIZE = 40  # points squared
SCATTER_CMAP = "viridis"
# points and alignment of the short-name placements tried, in order
MARK_OFFSETS = ((6, 6, "left"), (-6, 6, "right"), (6, -16, "left"), (-6, -16, "right"))
_BANNED = (
    r"\bstorm[-\s]+surge\b",
    r"\bcompound[-\s]run\b",
    r"\b\w+_\w+\b",
    r"\btritonswmm\b",
)  # words and raw identifiers
# The word surge is the name of an event class and of nothing else (the forcing is the sea level): it is admitted only
# as the whole class label, in a plain event id (``Year 14, surge 1``) or in the phrase "surge event(s)".
_SURGE_CLASS_PHRASES = (r"\bYear \d+, surge (?=\d)", r"\bsurge events?\b")


def surge_outside_class_label(text: str) -> bool:
    """True if ``text`` holds the word surge anywhere but as the class word of a class label."""
    if text.strip().casefold() == "surge":
        return False
    if search(r"\bstorm[-\s]+surge\b", text, flags=IGNORECASE):
        return True  # storm surge names the forcing, which is the sea level
    for phrase in _SURGE_CLASS_PHRASES:
        text = sub(phrase, "", text, flags=IGNORECASE)
    return search(r"\bsurge\b", text, flags=IGNORECASE) is not None


# --- drawn text and the PNG ------------------------------------------------------------------------


def drawn_text(fig: Figure) -> list[str]:
    """Every visible non-empty string of the figure, in artist order, repeats kept once."""
    seen, texts = set(), []
    for artist in fig.findobj(Text):
        text = artist.get_text().strip()
        if artist.get_visible() and text and text not in seen:
            seen.add(text)
            texts.append(text)
    return texts


def check_drawn_text(texts: Sequence[str], kind: str) -> None:
    """Raise ValueError unless the strings follow the terminology rule and the figure kind's label set.

    No string holds the word surge outside a class label (``surge_outside_class_label``), a raw identifier (an underscore word), or a compound run. For
    ``"event-volume-timeseries"`` the four ``LINE_LABELS`` are drawn and the compound label is the one string that
    holds the word compound; for ``"event-scatter"`` the three model names are drawn and no string holds compound.
    """
    for text in texts:
        if surge_outside_class_label(text):
            raise ValueError(f"drawn text {text!r} breaks the terminology rule (surge is only the event class word)")
        for pattern in _BANNED:
            if search(pattern, text, flags=IGNORECASE):
                raise ValueError(f"drawn text {text!r} breaks the terminology rule ({pattern})")
    compound = [text for text in texts if "compound" in text.casefold()]
    if kind == "event-volume-timeseries":
        if missing := [label for label in LINE_LABELS.values() if label not in texts]:
            raise ValueError(f"the figure does not draw the line labels {missing}")
        if compound != [LINE_LABELS["compound"]]:
            raise ValueError(f"compound may name only the interaction line, found {compound}")
    elif kind == "event-scatter":
        if missing := [MODEL_LABELS[model] for model in SCATTER_MODELS if MODEL_LABELS[model] not in texts]:
            raise ValueError(f"the figure does not draw the model names {missing}")
        if compound:
            raise ValueError(f"the scatter names no compound quantity, found {compound}")
    else:
        raise ValueError(f"unknown event-summary kind {kind!r}")


def event_figure_png(fig: Figure) -> bytes:
    """The notebook PNG of ``figures.figure_png`` with the figure's drawn strings stored under ``DRAWN_TEXT_KEY``."""
    png = figure_png(fig)  # seats the axis names, so the strings are read after it
    info = PngInfo()
    info.add_text(DRAWN_TEXT_KEY, json.dumps(drawn_text(fig), ensure_ascii=False))
    rows, columns = fig.axes[0].get_subplotspec().get_gridspec().get_geometry()
    info.add_text(LAYOUT_KEY, f"{rows}x{columns}")
    with Image.open(BytesIO(png)) as image, BytesIO() as out:
        image.save(out, format="PNG", pnginfo=info)
        return out.getvalue()


def display_event_figure(fig: Figure) -> None:
    """Emit one PNG and nothing else in a notebook cell: a figure is an image (DR-48).

    As ``figures.display_figure`` does, the output's metadata carries the panel boxes, ``image/png: {panels: ...}``,
    for the deck's panel-floor check (DR-6).
    """
    from base64 import b64encode
    from struct import unpack

    from IPython.display import display

    png = event_figure_png(fig)  # seats the layout the boxes are read from
    display(
        {"image/png": b64encode(png).decode("ascii")},
        raw=True,
        metadata={"image/png": {"panels": panel_fractions(fig, unpack(">II", png[16:24]))}},
    )


# --- A. total surface flood volume per event --------------------------------------------------------


def volume_panels(
    series: Mapping[str, VolumeSeries], labels: Mapping[str, str] = ATTRIBUTION_EVENT_LABELS
) -> list[tuple[str, np.ndarray, dict[str, np.ndarray]]]:
    """The panels of ``volume_timeseries_figure`` in the order of ``series``: label, elapsed seconds, volumes in m3."""
    return [(labels[event], item.elapsed_s, item.volumes) for event, item in series.items()]


def _layout(layout: str) -> tuple[int, int]:
    if layout not in EVENT_VOLUME_LAYOUTS:
        raise ValueError(f"layout must be one of {EVENT_VOLUME_LAYOUTS}, got {layout!r}")
    rows, columns = (int(part) for part in layout.split("x"))
    return rows, columns


def _title(ax, text: str) -> None:
    from textwrap import fill

    panel_heading(ax, fill(plain_label(text), TITLE_WRAP))


def volume_timeseries_figure(
    panels: Sequence[tuple[str, np.ndarray, Mapping[str, np.ndarray]]],
    layout: str = "2x3",
    *,
    shared_y: bool = False,
) -> Figure:
    """One panel per event with the four ``VOLUME_LINES`` against hours since event start; one shared legend.

    ``panels`` holds (title, elapsed seconds, volumes in m3 by line name). ``layout`` is ``"2x3"`` or ``"3x2"``
    (rows by columns). Each panel has its own vertical scale unless ``shared_y``: the events' peak volumes differ
    by a factor of twenty, so a shared scale would flatten the small events. The unit (thousand m3) is the same in
    every panel. The compound line is the signed interaction, which a cell may carry as a negative term; a zero
    line is drawn in every panel and the legend entry says signed.
    """
    rows, columns = _layout(layout)
    if len(panels) != rows * columns:
        raise ValueError(f"layout {layout} holds {rows * columns} panels, got {len(panels)}")
    for _, elapsed, volumes in panels:
        if set(volumes) != set(VOLUME_LINES) or any(len(volumes[name]) != len(elapsed) for name in VOLUME_LINES):
            raise ValueError(f"every panel needs the lines {VOLUME_LINES}, each as long as its time axis")
    scaled = [
        {name: np.asarray(volumes[name], dtype=np.float64) / VOLUME_UNIT for name in VOLUME_LINES}
        for *_, volumes in panels
    ]
    with mpl.rc_context(FIGURE_STYLE):
        fig = Figure(figsize=VOLUME_FIGSIZE[layout], layout="constrained")
        fig.set_label("Total surface flood volume by event")
        axes = fig.subplots(rows, columns, sharey=shared_y, squeeze=False)
        for ax, (title, elapsed, _), lines in zip(axes.ravel(), panels, scaled, strict=True):
            hours = np.asarray(elapsed, dtype=np.float64) / 3600.0
            ax.axhline(0.0, color="#969696", linewidth=0.8, zorder=0)
            for name in VOLUME_LINES:
                (line,) = ax.plot(
                    hours,
                    lines[name],
                    color=LINE_COLORS[name],
                    linestyle=LINE_STYLES[name],
                    linewidth=LINE_WIDTHS[name],
                    label=LINE_LABELS[name],
                )
                if name == "compound":  # the yellow of the class colour needs a casing to read on white
                    line.set_path_effects(
                        [patheffects.withStroke(linewidth=LINE_WIDTHS[name] + COMPOUND_CASING_PT, foreground="black")]
                    )
            ax.set_xlim(hours.min(), hours.max())
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
            _title(ax, title)
        if shared_y:
            axes.ravel()[0].set_ylim(_volume_limits([line for lines in scaled for line in lines.values()]))
        else:
            for ax, lines in zip(axes.ravel(), scaled, strict=True):
                ax.set_ylim(_volume_limits(list(lines.values())))
        fig.supxlabel("Hours since event start")
        fig.supylabel(f"Total surface flood volume ({VOLUME_UNIT_LABEL})")
        handles, names = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, names, loc="outside upper center", ncols=len(names))
        fig.get_layout_engine().set(h_pad=LEGEND_GAP_PT / 72)
        return fig


def _volume_limits(lines: Sequence[np.ndarray]) -> tuple[float, float]:
    """Vertical limits holding zero and every value, with a 5 % margin above and below any negative part."""
    low = min(0.0, min(float(np.nanmin(line)) for line in lines))
    high = max(float(np.nanmax(line)) for line in lines)
    span = (high - low) or 1.0
    return (low - 0.05 * span if low < 0 else 0.0, high + 0.05 * span)


# --- B. total precipitation against peak sea level, coloured by peak flood volume --------------------


@dataclass(frozen=True)
class EventScatterData:
    """One row per event of the scatter, in ``event_ids`` order.

    ``precip_mm`` is the prescribed rain depth by the end of the event window (``cumulative_rain_mm`` at the last
    sample), ``peak_sea_level_m`` the largest prescribed ``waterlevel_m`` of the window (m, DEM datum), and
    ``peak_volume_m3[model]`` the largest total surface flood volume of the model's series over the combined role's
    tree (``loose_coupling.SurfaceVolumes.peak``). ``digests`` holds the sha256 of every file and array read.
    """

    event_ids: tuple[str, ...]
    precip_mm: np.ndarray
    peak_sea_level_m: np.ndarray
    peak_volume_m3: dict[str, np.ndarray]
    digests: dict[str, str]


def read_event_scatter_data(
    receipt: str | Path,
    event_ids: Sequence[str],
    weather: str | Path,
    windows: str | Path,
    *,
    expected_digests: Mapping[str, str] | None = None,
) -> EventScatterData:
    """The scatter's data for ``event_ids`` from the combined role's receipt-bound tree and the forcing files.

    ``receipt`` is the combined role's tree receipt; its tree is read after ``raw_tree.check_receipt``. The weather
    and windows files are those ``timelapse.read_boundary_series`` reads, each checked against ``expected_digests``.
    """
    tree = Path(read_receipt(receipt)["local_path"])
    precip, peak_level, digests = [], [], {}
    for event in event_ids:
        boundary = read_boundary_series(weather, windows, event, expected_digests=expected_digests)
        precip.append(float(cumulative_rain_mm(boundary)[-1]))
        peak_level.append(float(boundary.waterlevel_m.max()))
        digests.update(boundary.digests)
    volumes = {}
    for model in MODELS:
        read = read_surface_volumes(receipt, tree, model, event_ids)
        volumes[model] = read.peak
        digests.update({f"{model}/{path}": digest for path, digest in read.digests.items()})
    return EventScatterData(tuple(event_ids), np.asarray(precip), np.asarray(peak_level), volumes, digests)


def _place_marks(fig: Figure, axes, points: Mapping[str, tuple[float, float]]) -> bool:
    """Write each named event's short name beside its point in every panel; keep them only if all read clean.

    A name is tried at four offsets and takes the first whose box lies inside its panel and clear of the names
    already placed. When any name finds no such place, all names are removed and False is returned.
    """
    renderer = FigureCanvasAgg(fig).get_renderer()
    placed = []
    for ax in axes:
        boxes = []
        for name, xy in points.items():
            for dx, dy, align in MARK_OFFSETS:
                mark = ax.annotate(
                    name, xy, xytext=(dx, dy), textcoords="offset points", ha=align, fontsize=FIGURE_STYLE["font.size"]
                )
                box = mark.get_window_extent(renderer)
                if (
                    ax.get_window_extent(renderer).contains(box.x0, box.y0)
                    and ax.get_window_extent(renderer).contains(box.x1, box.y1)
                    and not any(box.overlaps(other) for other in boxes)
                ):
                    boxes.append(box)
                    placed.append(mark)
                    break
                mark.remove()
            else:
                for mark in placed:
                    mark.remove()
                return False
    return True


def event_scatter_figure(
    precip_mm: np.ndarray,
    peak_sea_level_m: np.ndarray,
    peak_volume_m3: Mapping[str, np.ndarray],
    *,
    named: Mapping[int, str] | None = None,
) -> Figure:
    """Three panels (TRITON, TRITON-SWMM, TRITON-loose), one point per event, on one shared colour scale.

    x is the event's peak sea level (m, DEM datum), y its total precipitation depth (mm), the point colour the
    model's peak surface flood volume in thousand m3. The axes and the one colour bar are shared, so the panels
    compare directly. ``named`` maps an event's position to the short name written beside its point; the names are
    drawn only when every one fits its panel without touching another (``_place_marks``).
    """
    x, y = np.asarray(peak_sea_level_m, dtype=np.float64), np.asarray(precip_mm, dtype=np.float64)
    if set(peak_volume_m3) < set(SCATTER_MODELS) or x.shape != y.shape or x.ndim != 1 or not x.size:
        raise ValueError(f"need one precipitation depth and peak sea level per event and volumes of {SCATTER_MODELS}")
    volumes = {model: np.asarray(peak_volume_m3[model], dtype=np.float64) / VOLUME_UNIT for model in SCATTER_MODELS}
    if any(v.shape != x.shape or not np.isfinite(v).all() for v in volumes.values()) or not (
        np.isfinite(x).all() and np.isfinite(y).all()
    ):
        raise ValueError("every event needs finite precipitation, sea level and peak volume in every model")
    norm = Normalize(vmin=min(0.0, min(v.min() for v in volumes.values())), vmax=max(v.max() for v in volumes.values()))
    with mpl.rc_context(FIGURE_STYLE):
        fig = Figure(figsize=SCATTER_FIGSIZE, layout="constrained")
        fig.set_label("Total precipitation against peak sea level by model")
        axes = fig.subplots(1, 3, sharex=True, sharey=True, squeeze=False)[0]
        for ax, model in zip(axes, SCATTER_MODELS, strict=True):
            order = np.argsort(volumes[model], kind="stable")  # the largest volumes drawn last, on top
            mappable = ax.scatter(
                x[order],
                y[order],
                c=volumes[model][order],
                cmap=SCATTER_CMAP,
                norm=norm,
                s=POINT_SIZE,
                edgecolors="#252525",
                linewidths=0.6,
            )
            ax.set_xlabel("Peak sea level (m, DEM datum)")
            _title(ax, MODEL_LABELS[model])
        axes[0].set_ylabel("Total precipitation depth (mm)")
        shared_colorbar(fig, axes, mappable, f"Peak flood volume ({VOLUME_UNIT_LABEL})")
        if named:
            fig.draw_without_rendering()
            _place_marks(fig, axes, {name: (x[index], y[index]) for index, name in named.items()})
        return fig
