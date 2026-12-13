"""Figure builders for the fast-track notebooks and deck.

Conventions of DR-23 and DR-47 hold for every map: a difference is the plain difference with no significance
marking; depth bins are the three disjoint bins of ``depth_bins``; depth hazard, depth difference and
attribution fraction maps come in a binned and a continuous rendering on one fixed scale across like
panels; one colourbar serves each scale the panels share (``shared_colorbar``), below the panel grid; a
legend lists only the classes present in the plotted array; every map draws the watershed outline through
``draw_outline``, keeps the Easting and Northing labels without coordinate tick labels, and draws one scale
bar below its lower-left panel, off the data; a cell inside the study area with no value is light grey and a cell
outside it dark grey, neither in a legend. A figure is an image (DR-48): no figure carries a caption, a title or the
10-year record caveat. No figure function takes a default for the outline or the study area.
"""

import json
import math
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from hashlib import sha256
from json import dumps
from pathlib import Path
from textwrap import fill
from typing import Literal, NamedTuple

import matplotlib as mpl
import numpy as np
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection
from matplotlib.colors import BoundaryNorm, Colormap, ListedColormap, LogNorm, Normalize
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.legend import Legend
from matplotlib.offsetbox import HPacker
from matplotlib.patches import Patch
from matplotlib.text import Text
from matplotlib.ticker import MaxNLocator, NullFormatter
from matplotlib.transforms import Bbox, offset_copy
from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar
from pyproj import CRS
from shapely.geometry.base import BaseGeometry

from .hazard import ContrastKey, FamilyKey, HazardResult, ProjectGrid, depth_visible

NUISANCE_COLOR = "#deebf7"
SEVERE_COLOR = "#3182bd"
DEPTH_BIN_COLORS = (NUISANCE_COLOR, "#9ecae1", SEVERE_COLOR)
DEPTH_BIN_UPPER_EDGES = (0.1, 0.3)
DIFFERENCE_EDGES = (-0.3, -0.1, -0.01, 0.01, 0.1, 0.3)
# The last edge is the float just above 1 so that a fraction of exactly 1 sits in "0.75 to 1", not "above 1".
FRACTION_EDGES = (0.0, 0.25, 0.5, 0.75, float(np.nextafter(1.0, 2.0)))
# The two end colours contrast with each other and with the viridis class beside each: a light orange below 0 (beside
# the dark purple) and a dark crimson above 1 (beside the yellow).
FRACTION_UNDER_COLOR = "#fdb863"
FRACTION_OVER_COLOR = "#b2182b"
# DR-47 (5): a cell inside the study area with no value is light grey, a cell outside it dark grey. Neither
# has a legend entry; what each means is written in the notebook text above the figure.
GREY_NO_VALUE = "#bdbdbd"
GREY_OUTSIDE = "#4d4d4d"
GREYS = frozenset({GREY_NO_VALUE, GREY_OUTSIDE})
OUTLINE_CRS = "EPSG:32147"
OUTLINE_FOLDER = ("experiments", "fast_track_eda", "watershed")
OUTLINE_FILE = "OUTLINE.json"
SUBSTITUTE_OUTLINE_LABEL = "SWMM drainage area (substitute for the watershed)"
TEXT_SIZE = 12  # points: the smallest text of any figure, so it reads on a slide scaled to about 0.84 (DR-73)
FIGURE_STYLE = {
    "font.family": "sans-serif",
    "figure.facecolor": "none",
    "axes.facecolor": "none",
    "savefig.transparent": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 100,
    "savefig.dpi": 100,
    "figure.figsize": (10, 5),
    "font.size": TEXT_SIZE,
    "axes.labelsize": TEXT_SIZE,
    "axes.titlesize": 0,
    "xtick.labelsize": TEXT_SIZE,
    "ytick.labelsize": TEXT_SIZE,
    "legend.fontsize": TEXT_SIZE,
}

# The least a panel may measure in pixels, (width, height), at the stored size of its PNG. The kit's O-PANEL clause
# (scripts/deck/kit/clauses.yaml, ``panel_floor_px``) holds the same pair for the 1280x720 slide; the toolkit cannot
# import the kit, so the estate's tests/test_panel_floor_agreement.py fails when the two differ. A figure is embedded
# at no more than its stored size, so the stored pixels bound the displayed ones from above.
PANEL_FLOOR_PX = (150, 150)
PNG_MARGIN_IN = 0.04  # the margin ``figure_png`` leaves around the content

Rendering = Literal["binned", "continuous"]


def record_length_caption(n_years: int) -> str:
    """The 10-year record statement, for the heading cell of a section that shows a 10-year product (DR-36)."""
    return f"The 10-year result is limited by the {n_years}-year record and conditional on its coverage-year roster."


CELL_ID_LIMIT = 64  # nbformat 4.5 cell ids hold at most 64 characters
_DIGEST_LENGTH = 20


def figure_cell_id(kind: str, key: FamilyKey | ContrastKey, target: float | None = None) -> str:
    """Stable notebook cell ID independent of project order and safe for deck references.

    The id is ``{kind}-{20 hex}`` and the digest covers the whole kind. A kind too long for the nbformat limit
    of 64 characters is cut in the readable prefix only, so the id stays unique per (kind, key, target).
    """
    payload = dumps((kind, key, None if target is None else float(target)))
    prefix = kind[: CELL_ID_LIMIT - _DIGEST_LENGTH - 1]
    return f"{prefix}-{sha256(payload.encode()).hexdigest()[:_DIGEST_LENGTH]}"


# --- the watershed outline (DR-31) and the study area (DR-49) ----------------------------------------


def draw_outline(ax: Axes, outline: BaseGeometry) -> LineCollection:
    """Draw every ring of a polygon or multipolygon as one black line with no legend entry.

    The outline is in EPSG:32147, the project CRS, and does not change the axis limits.
    """
    import shapely

    rings = []
    for part in shapely.get_parts(outline):
        if part.geom_type != "Polygon":
            raise ValueError(f"The outline must be a polygon or multipolygon, got {part.geom_type}")
        rings.extend(np.asarray(ring.coords) for ring in (part.exterior, *part.interiors))
    lines = LineCollection(rings, colors="black", linewidths=1.0, zorder=5)
    ax.add_collection(lines, autolim=False)
    return lines


def watershed_mask(grid: ProjectGrid, outline: BaseGeometry) -> np.ndarray:
    """The study area of DR-49: a boolean (y, x) array, true where a cell centre lies inside the outline."""
    import shapely

    x, y = np.meshgrid(np.asarray(grid.x, dtype=np.float64), np.asarray(grid.y, dtype=np.float64))
    return np.asarray(shapely.contains_xy(outline, x, y), dtype=bool)


def study_mask(grid: ProjectGrid, study_area: np.ndarray) -> np.ndarray:
    """The study area as a boolean (y, x) array of the grid's shape, refused otherwise."""
    mask = np.asarray(study_area)
    shape = (len(grid.y), len(grid.x))
    if mask.dtype != np.bool_ or mask.shape != shape:
        raise ValueError(f"study_area must be a boolean array of shape {shape}, got {mask.dtype} {mask.shape}")
    return mask


def load_outline(estate_root: str | Path) -> tuple[BaseGeometry, str]:
    """Read the outline OUTLINE.json of the estate's watershed folder: its geometry in EPSG:32147 and its label.

    ``OUTLINE.json`` holds ``path`` (relative to the folder), ``source``, ``label`` and ``crs``. The label
    is "watershed" or ``SUBSTITUTE_OUTLINE_LABEL``; a substitute is never labelled the watershed.
    """
    import geopandas

    folder = Path(estate_root).joinpath(*OUTLINE_FOLDER)
    record = json.loads((folder / OUTLINE_FILE).read_text(encoding="utf-8"))
    missing = {"path", "source", "label", "crs"} - record.keys()
    if missing:
        raise ValueError(f"{folder / OUTLINE_FILE}: missing {sorted(missing)}")
    frame = geopandas.read_file(folder / record["path"])
    if frame.crs is None:
        frame = frame.set_crs(record["crs"])
    geometry = frame.to_crs(OUTLINE_CRS).union_all()
    if geometry.geom_type not in ("Polygon", "MultiPolygon") or geometry.is_empty or not geometry.is_valid:
        raise ValueError(f"{folder / record['path']}: not a valid polygon or multipolygon")
    return geometry, record["label"]


def subcatchment_outline(network_nc_path: str | Path) -> BaseGeometry:
    """The union of the SWMM subcatchment polygons of a bundle's network.nc geometry, in EPSG:32147.

    Label it ``SUBSTITUTE_OUTLINE_LABEL``; it stands in for the watershed only when no real polygon exists.
    """
    import shapely
    import xarray as xr
    from pyproj import Transformer
    from shapely.ops import transform

    with xr.open_dataset(network_nc_path, group="geometry", engine="netcdf4", decode_cf=False) as geometry:
        owners = np.asarray(geometry["polygon_subcatchment"].values)
        xs = np.asarray(geometry["polygon_x"].values, dtype=np.float64)
        ys = np.asarray(geometry["polygon_y"].values, dtype=np.float64)
        source_crs = CRS.from_user_input(geometry.attrs.get("crs", OUTLINE_CRS))
    # Vertices of one subcatchment are consecutive rows; group by first appearance.
    polygons = []
    for owner in dict.fromkeys(owners.tolist()):
        selected = owners == owner
        ring = shapely.Polygon(np.column_stack((xs[selected], ys[selected])))
        polygons.append(ring if ring.is_valid else shapely.make_valid(ring))
    union = shapely.union_all(polygons)
    if union.is_empty:
        raise ValueError(f"{network_nc_path}: no subcatchment polygon")
    if source_crs != CRS.from_user_input(OUTLINE_CRS):
        union = transform(Transformer.from_crs(source_crs, OUTLINE_CRS, always_xy=True).transform, union)
    return union


# --- colour ranges (DR-47 (2), table T57) -----------------------------------------------------------


class ScaleRange(NamedTuple):
    """A colour range: its ends, whether the bar extends past them and the ticks the quantity's meaning asks for."""

    low: float
    high: float
    extend: str = "neither"
    ticks: tuple[float, ...] = ()


# Quantities with a meaning have a fixed range (T57); every other quantity takes the pooled percentile.
FIXED_RANGES = {
    "max_over_full_flow": ScaleRange(0.0, 2.0, "max", (0.0, 1.0, 2.0)),  # a pipe is full at 1
    "fraction": ScaleRange(0.0, 1.0, "both"),
    "compound_fraction": ScaleRange(-1.0, 1.0, "both"),
}
RANGE_PERCENTILE = 99


def scale_range(
    quantity: str,
    planes: Iterable[np.ndarray],
    *,
    signed: bool = False,
    floor: float = 0.0,
    default: float = 1.0,
) -> ScaleRange:
    """The one colour-range rule of DR-47 (2).

    A quantity of ``FIXED_RANGES`` has its table range, unless ``signed`` (a difference of it has no table
    range). Any other quantity runs from ``floor`` (or its smallest value, if lower) to the 99th percentile of
    the finite values pooled over ``planes``; a signed difference is symmetric about zero on the absolute
    value. The bar extends where a value exceeds the range. ``default`` is the span above ``floor`` (or the
    half-range of a signed quantity) when the pooled values give no span.
    """
    if not signed and quantity in FIXED_RANGES:
        return FIXED_RANGES[quantity]
    pooled = [np.ma.masked_invalid(plane).compressed().ravel() for plane in planes]
    values = np.concatenate(pooled).astype(np.float64, copy=False) if pooled else np.empty(0)
    if signed:
        magnitude = np.abs(values)
        high = float(np.percentile(magnitude, RANGE_PERCENTILE)) if magnitude.size else 0.0
        high = high if high > 0 else default
        exceeded = bool(magnitude.size) and float(magnitude.max()) > high
        return ScaleRange(-high, high, "both" if exceeded else "neither")
    high = float(np.percentile(values, RANGE_PERCENTILE)) if values.size else floor
    low = min(floor, float(values.min())) if values.size else floor
    high = high if high > low else low + default
    exceeded = bool(values.size) and float(values.max()) > high
    return ScaleRange(low, high, "max" if exceeded else "neither")


# --- scale bar --------------------------------------------------------------------------------------

SCALE_BAR_LENGTHS = (100, 200, 250, 500, 1000, 2000, 5000, 10000)  # metres; EPSG:32147 is in metres


def scale_bar_length(extent: float) -> float:
    """The largest of ``SCALE_BAR_LENGTHS`` not exceeding a quarter of the panel's x extent.

    A panel under 400 m wide admits none of them (a synthetic grid); the 1-2-5 ladder continues below 100.
    """
    limit = extent / 4
    if not limit > 0:
        raise ValueError(f"A scale bar needs a positive extent, got {extent:g}")
    if fitting := [length for length in SCALE_BAR_LENGTHS if length <= limit]:
        return float(fitting[-1])
    exponent = math.floor(math.log10(limit))
    return next(float(step * 10.0**exponent) for step in (5, 2, 1) if step * 10.0**exponent <= limit)


SCALE_BAR_GAP_PT = 4.0  # the clear space between a panel's lowest tick mark and its scale bar
SCALE_BAR_MIN_CLEAR_PX = 2.0  # a scale bar closer than this to anything else (or touching it) is a layout failure
SCALE_BAR_SEP_PT = 4.0  # the space between the label and its rule


def _scale_bar_obstacles(fig: Figure, bar: "_ScaleBar", renderer) -> list[tuple[str, Bbox]]:
    """Every box a scale bar must stay clear of: panels (with their tick marks), tick labels, texts and legends."""
    own = {id(artist) for artist in bar.findobj()}
    boxes: list[tuple[str, Bbox]] = []
    for ax in fig.axes:
        if not ax.get_visible():
            continue
        box = ax.get_window_extent(renderer)
        reach = max((tick.get_tick_padding() for tick in ax.xaxis.get_major_ticks()[:1]), default=0.0)
        reach = reach * fig.dpi / 72 if ax.xaxis.get_ticks_position() != "none" else 0.0
        boxes.append(("panel", Bbox.from_extents(box.x0 - reach, box.y0 - reach, box.x1, box.y1)))
        for axis in (ax.xaxis, ax.yaxis):
            low, high = sorted(axis.get_view_interval())
            boxes += [
                ("tick label", tick.label1.get_window_extent(renderer))
                for tick in axis.get_major_ticks()
                if tick.label1.get_visible() and tick.label1.get_text() and low <= tick.get_loc() <= high
            ]
    for text in fig.findobj(Text):
        if id(text) not in own and text.get_visible() and text.get_text().strip():
            boxes.append(("text", text.get_window_extent(renderer)))
    boxes += [("legend", legend.get_window_extent(renderer)) for legend in fig.findobj(Legend) if legend.get_visible()]
    # Figure-level patches, lines and images (a swatch drawn on the figure, a rule); axes and legends are above.
    for artist in (*fig.patches, *fig.lines, *fig.images):
        if artist.get_visible() and (box := artist.get_window_extent(renderer)).width + box.height > 0:
            boxes.append(("figure artist", box))
    return boxes


class _ScaleBar(AnchoredSizeBar):
    """A scale bar that refuses to be drawn on top of, or within ``SCALE_BAR_MIN_CLEAR_PX`` of, anything else.

    The bar hangs below its panel, so the layout reserves its room. The check runs at draw time, when the layout is
    settled and every artist is placed: a panel that cannot host the bar fails there and never produces an image
    with the label over a tick, a legend, a title or another panel.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # The label stands left of the rule on one line, so the strip under the panel is one text line high.
        self._box = HPacker(children=[self.txt_label, self.size_bar], align="center", pad=0, sep=SCALE_BAR_SEP_PT)
        self.set_child(self._box)

    def draw(self, renderer):
        if self.get_visible():
            fig = self.axes.figure
            mine = self.get_window_extent(renderer)
            if mine.x0 < 0 or mine.y0 < 0 or mine.x1 > fig.bbox.width or mine.y1 > fig.bbox.height:
                raise ValueError(f"The {self.txt_label.get_text()} scale bar lies outside the figure")
            clear = SCALE_BAR_MIN_CLEAR_PX
            near = Bbox.from_extents(mine.x0 - clear, mine.y0 - clear, mine.x1 + clear, mine.y1 + clear)
            for kind, box in _scale_bar_obstacles(fig, self, renderer):
                if near.overlaps(box):
                    where = tuple(round(float(v), 1) for v in mine.extents)
                    there = tuple(round(float(v), 1) for v in box.extents)
                    raise ValueError(
                        f"The {self.txt_label.get_text()} scale bar lies within {clear:g} px of a {kind}: "
                        f"bar {where}, {kind} {there}"
                    )
        super().draw(renderer)


def draw_scale_bar(ax: Axes) -> AnchoredSizeBar:
    """One scale bar hung below the panel's lower right edge, off the data, labelled in m below 1000 m, else in km.

    The bar and its label lie outside the panel, ``SCALE_BAR_GAP_PT`` below its lowest tick mark and right-aligned
    with it, so they never cross a data cell, a tick or the panel's neighbours. The layout reserves the strip (one
    text line) and takes it from the panels' height, the figure's size being fixed, so every panel keeps the scale
    of its row. A layout that leaves no clear room raises when the figure is drawn.
    """
    low, high = ax.get_xlim()
    length = scale_bar_length(abs(high - low))
    label = f"{length / 1000:g} km" if length >= 1000 else f"{length:g} m"
    reach = max((tick.get_tick_padding() for tick in ax.xaxis.get_major_ticks()[:1]), default=0.0)
    bar = _ScaleBar(
        ax.transData,
        length,
        label,
        "upper right",
        pad=0,
        borderpad=0,
        frameon=False,
        fontproperties=FontProperties(size=TEXT_SIZE),
        bbox_to_anchor=(1, 0),
        bbox_transform=offset_copy(ax.transAxes, fig=ax.figure, y=-(reach + SCALE_BAR_GAP_PT), units="points"),
    )
    ax.add_artist(bar)
    return bar


BAR_FILL = 0.9  # the share of the panels' width a colourbar spans
COLORBAR_FRACTION = 0.05  # a colourbar's thickness as a share of its panels' height: a third of matplotlib's 0.15


# --- shared map machinery ---------------------------------------------------------------------------


class MapScale(NamedTuple):
    """One colour mapping; a ``label`` of None draws no colourbar, ``ticks`` (if any) are the bar's ticks."""

    cmap: Colormap
    norm: Normalize
    label: str | None
    extend: str = "neither"
    ticks: tuple[float, ...] = ()


def axis_limits(axis, other):
    """Limits of a cell-centre axis padded by half a cell; ``other`` sizes a one-cell axis."""
    first, last = sorted((axis[0], axis[-1]))
    spacing = (last - first) / (len(axis) - 1) if len(axis) > 1 else 0
    if not spacing:
        spacing = abs(other[-1] - other[0]) / (len(other) - 1) if len(other) > 1 else 1
    return first - spacing / 2, last + spacing / 2


def depth_bins(threshold: float) -> tuple[tuple[float, float, float], tuple[str, str, str]]:
    """The three disjoint depth bins ``[t, 0.1)``, ``[0.1, 0.3)`` and ``[0.3, inf)``: edges and labels.

    The binned hazard map and the flooded-area plot both read this, so they cannot disagree.
    """
    if not 0 < threshold < DEPTH_BIN_UPPER_EDGES[0]:
        raise ValueError(f"The flooding threshold must lie in (0, {DEPTH_BIN_UPPER_EDGES[0]:g}) m, got {threshold:g}")
    edges = (float(threshold), *DEPTH_BIN_UPPER_EDGES)
    labels = (
        f"{edges[0]:g} to {edges[1]:g} m",
        f"{edges[1]:g} to {edges[2]:g} m",
        f"at least {edges[2]:g} m",
    )
    return edges, labels


class _ExactBoundaryNorm(BoundaryNorm):
    """A BoundaryNorm that compares in float64 whatever the width of the data.

    matplotlib bins float32 data against float32-rounded edges, which moves a value sitting on an edge (an exact
    fraction of 1, a depth of exactly 0.01 m) into the neighbouring bin. Every result array is float32, so
    the bins of DR-23 are applied to the value widened to float64, where the edges are exact.
    """

    def __call__(self, value, clip=None):
        if np.ndim(value) == 0:
            return super().__call__(float(value), clip)
        return super().__call__(np.ma.asarray(value, dtype=np.float64), clip)


def difference_scale(rendering: Rendering, planes: Iterable[np.ndarray] = ()) -> MapScale:
    """Plain depth differences in metres: bins symmetric about zero, or a continuous range symmetric about zero.

    ``planes`` set the continuous range (T57) across like panels.
    """
    if rendering == "binned":
        cmap = ListedColormap(mpl.colormaps["RdBu"].resampled(len(DIFFERENCE_EDGES) + 1)(range(7)))
        return MapScale(
            cmap, _ExactBoundaryNorm(DIFFERENCE_EDGES, cmap.N, extend="both"), "Depth difference (m)", "both"
        )
    if rendering != "continuous":
        raise ValueError(f"Unknown rendering: {rendering!r}")
    limits = scale_range("depth_difference", planes, signed=True, default=DIFFERENCE_EDGES[-1])
    return MapScale(mpl.colormaps["RdBu"], Normalize(limits.low, limits.high), "Depth difference (m)", limits.extend)


def fraction_scale(rendering: Rendering, *, compound: bool = False) -> MapScale:
    """Attribution fractions: bins below 0, 0 to 0.25 ... 0.75 to 1 and above 1, or a continuous scale.

    The continuous compound fraction is zero-centred; raw fractions are never capped at 1.
    """
    if rendering == "binned":
        colors = [FRACTION_UNDER_COLOR, *mpl.colormaps["viridis"](np.linspace(0.05, 0.95, 4)), FRACTION_OVER_COLOR]
        cmap = ListedColormap(colors)
        label = "Compound fraction" if compound else "Fraction of combined depth"
        return MapScale(cmap, _ExactBoundaryNorm(FRACTION_EDGES, cmap.N, extend="both"), label, "both")
    if rendering != "continuous":
        raise ValueError(f"Unknown rendering: {rendering!r}")
    if compound:
        limits = FIXED_RANGES["compound_fraction"]
        return MapScale(mpl.colormaps["RdBu_r"], Normalize(limits.low, limits.high), "Compound fraction", limits.extend)
    limits = FIXED_RANGES["fraction"]
    cmap = mpl.colormaps["viridis"].copy()
    cmap.set_over(FRACTION_OVER_COLOR)
    cmap.set_under(FRACTION_UNDER_COLOR)
    return MapScale(cmap, Normalize(limits.low, limits.high), "Fraction of combined depth", limits.extend)


def present_handles(classes: Sequence[tuple[str, str]], *arrays: np.ndarray) -> list[Patch]:
    """Patches of the (label, colour) classes whose index occurs in any of the arrays.

    Masked cells are absent, and a grey class never has an entry (DR-47 (5)).
    """
    present = set()
    for array in arrays:
        present.update(int(code) for code in np.unique(np.ma.masked_invalid(array).compressed()))
    return [
        Patch(facecolor=color, edgecolor="black", linewidth=0.5, label=label)
        for code, (label, color) in enumerate(classes)
        if code in present and color not in GREYS
    ]


def figure_legend(fig: Figure, handles) -> None:
    """Place a present-only legend above the maps, with room for long class definitions."""
    _plain_legend(fig.legend(handles=handles, loc="outside upper center", ncols=2, fontsize=TEXT_SIZE))


def present_legend(fig: Figure, classes: Sequence[tuple[str, str]], *arrays: np.ndarray) -> None:
    """Figure legend of the classes present in the arrays; none when no class is present."""
    if handles := present_handles(classes, *arrays):
        figure_legend(fig, handles)


def map_axes(fig: Figure, grid: ProjectGrid, count: int, rows: int = 1) -> np.ndarray:
    """Equal-aspect maps in ``rows`` rows of ``count`` panels, row-major, as a flat array of axes.

    The axes carry the names Easting and Northing and draw no coordinate tick labels (DR-47 (3)); the figure draws each
    name once, centered on its outer edge, so no panel repeats it.
    """
    axes = fig.subplots(rows, count, sharex=True, sharey=True, squeeze=False)
    for position, ax in enumerate(axes.ravel()):
        ax.set(xlim=axis_limits(grid.x, grid.y), ylim=axis_limits(grid.y, grid.x), aspect="equal")
        ax.set_xlabel("Easting", visible=False)
        ax.set_ylabel("Northing", visible=False)
        ax.tick_params(labelbottom=False, labelleft=False)
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_formatter(NullFormatter())
    fig.supxlabel("Easting", fontsize=FIGURE_STYLE["axes.labelsize"])
    fig.supylabel("Northing", fontsize=FIGURE_STYLE["axes.labelsize"])
    return axes.ravel()


BAR_LABEL_FIT = 0.95  # the share of the bar's drawn width a colourbar label line may fill


def _wrapped(text: str, width: float, measure: Callable[[str], float]) -> str:
    """``text`` broken at spaces into lines no wider than ``width`` by ``measure``; a longer word is kept whole."""
    lines: list[str] = []
    for paragraph in text.split("\n"):
        line = ""
        for word in paragraph.split():
            trial = f"{line} {word}" if line else word
            if line and measure(trial) > width:
                lines.append(line)
                line = word
            else:
                line = trial
        lines.append(line)
    return "\n".join(lines)


def _fit_bar_label(fig: Figure, bar, label: str) -> None:
    """Wrap the colourbar label so that no line is wider than the bar, at the same 12 pt, losing no word or unit.

    A layout engine and the saved image's crop measure a colourbar label no wider than its bar, so a longer label is
    cut at the image's border. The bar's width depends on the room the label takes below it, so the width is read
    again after each wrap until the wrap no longer changes.
    """
    text = bar.ax.xaxis.label
    renderer = FigureCanvasAgg(fig).get_renderer()

    def measure(line: str) -> float:
        return renderer.get_text_width_height_descent(line, text.get_fontproperties(), ismath=False)[0]

    current = text.get_text()
    for _ in range(3):
        fig.draw_without_rendering()
        wrapped = _wrapped(label, BAR_LABEL_FIT * bar.ax.get_window_extent().width, measure)
        if wrapped == current:
            return
        bar.set_label(wrapped)
        bar.ax.xaxis.label.set_size(TEXT_SIZE)
        current = wrapped


def _bar_tick_boxes(bar, renderer):
    """The visible major tick labels and their actual horizontal extents."""
    low, high = bar.ax.get_xlim()
    return sorted(
        (
            (tick, tick.label1.get_window_extent(renderer))
            for tick in bar.ax.xaxis.get_major_ticks()
            if low <= tick.get_loc() <= high and tick.label1.get_visible() and tick.label1.get_text()
        ),
        key=lambda item: item[1].x0,
    )


def _stagger_bar_ticks(fig: Figure, bar) -> bool:
    """Keep every tick on a readable row when the drawn bar is narrower than its labels."""
    fig.draw_without_rendering()
    renderer = fig.canvas.get_renderer()
    labels = _bar_tick_boxes(bar, renderer)
    gap = 2 * fig.dpi / 72
    if all(a.x1 + gap <= b.x0 for (_, a), (_, b) in zip(labels, labels[1:])):
        return False

    row_ends: list[float] = []
    row_step = max(box.height for _, box in labels) * 72 / fig.dpi + 2
    for tick, box in labels:
        row = next((i for i, end in enumerate(row_ends) if end + gap <= box.x0), len(row_ends))
        if row == len(row_ends):
            row_ends.append(box.x1)
        else:
            row_ends[row] = box.x1
        if row:
            tick.set_pad(tick.get_pad() + row * row_step)
    return True


def _log_colorbar_ticks(norm: LogNorm) -> list[float]:
    """Every in-range decade; a narrower scale also needs at least two labelled values."""
    first, last = math.ceil(math.log10(norm.vmin)), math.floor(math.log10(norm.vmax))
    decades = [10.0**exponent for exponent in range(first, last + 1)]
    if len(decades) < 2:
        decades = sorted({norm.vmin, norm.vmax, *decades})
    return decades


def shared_colorbar(
    fig: Figure,
    axes_grid: Iterable[Axes],
    mappable,
    label: str,
    extend: str = "neither",
    *,
    ticks: Sequence[float] | None = None,
):
    """One horizontal colourbar below the panels of ``axes_grid``, no wider than they are (DR-47 (1)).

    An equal-aspect panel is narrower than the layout cell it sits in, so the bar is fitted to the panels as drawn.
    """
    label = plain_label(label)
    panels = list(np.ravel(list(axes_grid)))
    bar = fig.colorbar(
        mappable,
        ax=panels,
        location="bottom",
        label=label,
        extend=extend,
        ticks=None if ticks is None else list(ticks),
        pad=0.02,
        fraction=COLORBAR_FRACTION,
    )
    bar.ax.tick_params(labelsize=TEXT_SIZE)
    if ticks is None and isinstance(mappable.norm, LogNorm):
        decades = _log_colorbar_ticks(mappable.norm)
        bar.set_ticks(decades, labels=[f"{value:g}" for value in decades])
        bar.ax.xaxis.set_minor_formatter(NullFormatter())
    elif ticks is None and not isinstance(mappable.norm, BoundaryNorm):
        # At 12 pt five-digit tick labels touch on a narrow bar, so a continuous bar carries at most four intervals.
        bar.locator = MaxNLocator(nbins=4, steps=[1, 2, 5, 10])
        bar.update_ticks()
    bar.ax.xaxis.label.set_size(TEXT_SIZE)

    def fit_to_panels(ax, _renderer):
        cell = ax.get_position(original=True)
        boxes = [panel.get_position() for panel in panels]
        left, right = min(box.x0 for box in boxes), max(box.x1 for box in boxes)
        width = BAR_FILL * (right - left)
        centre = (left + right) / 2
        return Bbox.from_extents(centre - width / 2, cell.y0, centre + width / 2, cell.y1)

    bar.ax.set_axes_locator(fit_to_panels)
    _fit_bar_label(fig, bar, label)
    if _stagger_bar_ticks(fig, bar):
        _fit_bar_label(fig, bar, label)
    return bar


ROW_LABEL_WRAP = 16  # characters per line of a rotated row heading, which must stay shorter than its panel row
LEGEND_GAP_PT = 6.0  # the clear space between a legend placed above its panel and what lies directly above the panel
# What a legend above a chart's panel stands beyond ``LEGEND_GAP_PT``: the frame's edge and a line's edge each take up
# to a pixel of anti-aliasing and the 100 dpi raster rounds both, so the ink of a chart stands about 2 px nearer than
# the boxes, and the legend must keep 8 blank pixels from ink (the stored rank figures kept 7 and 1).
LEGEND_INK_MARGIN_PT = 2.0
LEGEND_ABOVE_PAD = 0.3  # borderaxespad (in font sizes) a legend above its panel is first drawn with


def _mark_overhang_pt(ax: Axes) -> float:
    """How far, in points, the markers a panel does not clip may stand above its top edge: half a marker and its edge.

    A marker drawn at the panel's top edge (a rank correlation of 1) sticks out of the panel by that much, and the
    legend above the panel must stand clear of the marker, not of the edge.
    """
    return max(
        (
            line.get_markersize() / 2 + line.get_markeredgewidth() / 2
            for line in ax.lines
            if not line.get_clip_on() and line.get_marker() not in ("", "None", None, " ")
        ),
        default=0.0,
    )


def legend_above(ax: Axes, handles=None, *, ncols: int = 1, labels: Sequence[str] | None = None):
    """A legend centred above its panel, outside the data, so that it never hides a mark (DR-47).

    A layout engine reserves its room because it lies in the axes' tight box. ``labels`` replaces the entries' names,
    for a legend whose names are wrapped. The frame stands ``LEGEND_GAP_PT`` clear of the panel and the panel keeps
    the height it had without that gap: the figure grows by the gap. A legend of more entries than ``ncols`` holds in
    one row is balanced into rows of nearly equal length (``legend_columns``), never one lone entry on a last row.
    """
    count = len(ax.get_legend_handles_labels()[0] if handles is None else handles)
    legend = ax.legend(
        **({} if handles is None else {"handles": handles}),
        **({} if labels is None else {"labels": list(labels)}),
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        borderaxespad=LEGEND_ABOVE_PAD,
        ncols=min(ncols, legend_columns(count)) if count else ncols,
        fontsize=TEXT_SIZE,
    )
    panel_height = _panel_height(ax.figure, ax)
    legend.borderaxespad = (LEGEND_GAP_PT + LEGEND_INK_MARGIN_PT + _mark_overhang_pt(ax)) / TEXT_SIZE
    _fit_panel_height(ax.figure, ax, panel_height)
    return _plain_legend(legend)


def panel_legend(ax: Axes, handles) -> None:
    """A threshold-specific legend above its own panel, never inside the map and clear of the panel's column header.

    The header is the text drawn at the panel's top centre (``map_panels``); a header of several lines grows upward, so
    the legend is lifted by the header's measured height and not by a fixed share of the panel.
    """
    renderer = FigureCanvasAgg(ax.figure).get_renderer()
    header = max(
        (text.get_window_extent(renderer).height for text in ax.texts if tuple(text.get_position()) == (0.5, 1.0)),
        default=0.0,
    )
    lift = offset_copy(ax.transAxes, fig=ax.figure, y=header * 72 / ax.figure.dpi + LEGEND_GAP_PT, units="points")
    ax.legend(
        handles=handles,
        labels=[_fill_label(plain_label(item.get_label()), 27) for item in handles],
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        bbox_transform=lift,
        fontsize=TEXT_SIZE,
        handlelength=1.2,
    )


def class_scale(classes: Sequence[tuple[str, str]]) -> MapScale:
    """A categorical mapping from class codes 0..n-1 to their colours, with no colourbar."""
    cmap = ListedColormap([color for _, color in classes])
    return MapScale(cmap, BoundaryNorm(np.arange(len(classes) + 1) - 0.5, cmap.N), None)


def _paint(ax: Axes, grid: ProjectGrid, mask: np.ndarray, color: str, zorder: float) -> None:
    """Paint the cells of ``mask`` in one colour, leaving no collection when none is set."""
    if mask.any():
        ax.pcolormesh(
            grid.x,
            grid.y,
            np.ma.masked_where(~mask, np.zeros(mask.shape)),
            shading="nearest",
            cmap=ListedColormap([color]),
            vmin=0,
            vmax=1,
            zorder=zorder,
            rasterized=True,
        )


def draw_greys(ax: Axes, grid: ProjectGrid, inside: np.ndarray, values: np.ndarray) -> None:
    """Light grey for a cell inside the study area with no value, dark grey for a cell outside it (DR-47 (5)).

    The blank layer lies beneath the values and the outside layer above them.
    """
    _paint(ax, grid, inside & np.ma.getmaskarray(np.ma.masked_invalid(values)), GREY_NO_VALUE, 0.9)
    _paint(ax, grid, ~inside, GREY_OUTSIDE, 1.1)


_PANEL_FIT_STEPS = 4  # layout passes spent restoring a one-row figure's panel height
_PANEL_FIT_TOLERANCE_PX = 0.05


def _panel_height(fig: Figure, ax: Axes) -> float:
    """The panel's drawn height in pixels under the figure's current size and layout."""
    fig.draw_without_rendering()
    return ax.get_window_extent().height


def _fit_panel_height(fig: Figure, ax: Axes, height: float) -> None:
    """Grow or shrink the figure until the panel ``ax`` is drawn ``height`` pixels high again."""
    for _ in range(_PANEL_FIT_STEPS):
        shortfall = height - _panel_height(fig, ax)
        if abs(shortfall) < _PANEL_FIT_TOLERANCE_PX:
            break
        fig.set_figheight(fig.get_figheight() + shortfall / fig.dpi)


_LAYOUT_SETTLE_DRAWS = 6  # draws spent letting a compressed layout come to rest before a clearance is read


def _settle_layout(fig: Figure) -> None:
    """Draw until the panels stop moving: a compressed layout, and a bar hung below a panel, settle over draws.

    A layout still moving after ``_LAYOUT_SETTLE_DRAWS`` draws raises, so no clearance is read on an unsettled figure.
    """
    boxes = None
    for _ in range(_LAYOUT_SETTLE_DRAWS):
        fig.draw_without_rendering()
        now = [ax.get_window_extent().extents for ax in fig.axes]
        if boxes is not None and np.allclose(now, boxes, atol=0.01):
            return
        boxes = now
    raise RuntimeError(f"The layout of {fig.get_label()!r} was still moving after {_LAYOUT_SETTLE_DRAWS} draws")


# The space between a panel's top edge and its heading's text box. The box is not the ink: a parenthesis or a descender
# ends below the box's own descent by up to a pixel and the 100 dpi raster takes up to a pixel more, so the pad is
# larger than the 3 blank rows the rendered ink must keep (the stored PNGs of notebook 02 had 2 at 3 pt).
PANEL_HEADING_PAD_PT = 4.0


def panel_heading(ax: Axes, text: str) -> Text:
    """A heading centered over the panel ``ax``, ``PANEL_HEADING_PAD_PT`` above its top edge.

    A text anchored to the edge itself (``va="bottom"``) puts the descenders of its letters on the edge. The pad is
    in points, so every figure keeps the same space whatever the panel's height.
    """
    return ax.text(
        0.5,
        1.0,
        text,
        transform=offset_copy(ax.transAxes, fig=ax.figure, y=PANEL_HEADING_PAD_PT, units="points"),
        ha="center",
        va="bottom",
        fontsize=TEXT_SIZE,
    )


HEADING_GAP_PX = 8.0  # the least clear space between neighbouring column headings
_HEADING_FIT_STEPS = 6


def space_column_headings(fig: Figure, headings: Sequence[Text]) -> None:
    """Widen the column spacing until neighbouring column ``headings`` stand ``HEADING_GAP_PX`` apart.

    The headings are the texts over a row of panels, left to right. Panels keep their size (a panel of a
    height-limited figure is narrower than its layout cell, so the room is the cell's slack, not the panel's); only
    ``wspace`` grows, in a ``_HEADING_FIT_STEPS``-bounded loop. A figure whose headings still
    collide after the steps raises: a heading must never touch its neighbour.
    """
    engine = fig.get_layout_engine()
    renderer = FigureCanvasAgg(fig).get_renderer()
    panel = headings[0].axes
    for _ in range(_HEADING_FIT_STEPS):
        _settle_layout(fig)
        boxes = [text.get_window_extent(renderer) for text in headings]
        deficit = max((HEADING_GAP_PX + 0.5 - (b.x0 - a.x1) for a, b in zip(boxes, boxes[1:])), default=0.0)
        if deficit <= 0:
            return
        engine.set(wspace=engine.get()["wspace"] + deficit / panel.get_window_extent(renderer).width)
    raise ValueError(f"Column headings of {fig.get_label()!r} stay under {HEADING_GAP_PX:g} px apart")


def _legend_clearance(fig: Figure) -> float:
    """The least pixels between a figure legend's frame and the axes and text drawn directly below it."""
    renderer = FigureCanvasAgg(fig).get_renderer()
    _settle_layout(fig)
    clearances = []
    for legend in fig.legends:
        frame = legend.get_frame().get_window_extent(renderer)
        below = []
        for ax in fig.axes:
            if ax.get_visible():
                texts = [t for t in (ax.title, *ax.texts) if t.get_visible() and t.get_text()]
                below += [ax.get_window_extent(renderer), *(t.get_window_extent(renderer) for t in texts)]
        tops = [box.y1 for box in below if box.x1 > frame.x0 and box.x0 < frame.x1 and box.y0 < frame.y0]
        clearances.append(frame.y0 - max(tops, default=frame.y0))
    return min(clearances, default=math.inf)


def seat_legend_gap(fig: Figure, ax: Axes, *, always: bool = False, hold_panel: bool = True) -> None:
    """Seat the figure legends above the panels at least ``LEGEND_GAP_PT`` clear of what lies directly below them.

    A layout that already leaves that clearance is kept, unless ``always`` asks for the ``LEGEND_GAP_PT`` layout pad
    anyway (a figure whose panels were drawn under that pad before the clearance was measured). The panel ``ax`` then
    keeps the height it had under the default spacing, the figure growing by what the wider spacing takes from the
    panels; ``hold_panel=False`` leaves the figure's size alone and the panels pay for the pad.
    """
    if not always and _legend_clearance(fig) >= LEGEND_GAP_PT * fig.dpi / 72:
        return
    panel_height = _panel_height(fig, ax) if hold_panel else None
    fig.get_layout_engine().set(h_pad=LEGEND_GAP_PT / 72)
    if panel_height is not None:
        _fit_panel_height(fig, ax, panel_height)


def map_panels(
    label: str,
    grid: ProjectGrid,
    planes: Sequence[np.ndarray],
    names: Sequence[str],
    scales: Sequence[MapScale],
    *,
    outline: BaseGeometry,
    study_area: np.ndarray,
    rows: int = 1,
    row_labels: Sequence[str] | None = None,
    decorate: Callable[[Figure, Sequence[Axes]], None] | None = None,
    plain_names: bool = False,
) -> Figure:
    """Map panels on the grid's extent in ``rows`` rows: the outline, the greys and one colourbar per scale.

    ``names`` are the column headers, translated by ``plain_label`` unless ``plain_names`` says the caller drew them
    from a display table already (the event classes, whose word ``surge`` ``plain_label`` would read as the forcing).

    ``row_labels`` name each row, drawn in the image to the left of its first panel (the plot's own row heading,
    not a caption), for a figure whose rows are different quantities.

    ``planes`` run row-major. Panels given the same ``MapScale`` object share one colourbar below the grid; a
    panel of its own scale has its own. A non-finite or masked cell inside ``study_area`` is light grey and a
    cell outside it dark grey. One scale bar hangs below the lower-left panel, off its data.
    ``decorate(fig, axes)`` runs inside the figure style, to add classes drawn apart from the values and the legend.
    """
    inside = study_mask(grid, study_area)
    if len(planes) % rows:
        raise ValueError(f"{len(planes)} panels do not fill {rows} rows")
    columns = len(planes) // rows
    if row_labels is not None and len(row_labels) != rows:
        raise ValueError(f"{len(row_labels)} row labels for {rows} rows")
    with mpl.rc_context(FIGURE_STYLE):
        fig = Figure(figsize=FIGURE_STYLE["figure.figsize"], layout="compressed")
        fig.set_label(label)
        axes = map_axes(fig, grid, columns, rows)
        for row, row_label in enumerate(row_labels or ()):
            axes[row * columns].text(
                0,
                0.5,
                fill(plain_label(row_label), ROW_LABEL_WRAP, break_on_hyphens=False),
                transform=offset_copy(axes[row * columns].transAxes, fig=fig, x=-LEGEND_GAP_PT, units="points"),
                rotation=90,
                ha="right",
                va="center",
                fontsize=TEXT_SIZE,
            )
        served: dict[int, list] = {}
        for position, (ax, name, values, scale) in enumerate(zip(axes, names, planes, scales, strict=True)):
            # A column header is drawn on the top row only, and again below it only where that row names something else.
            name = name if plain_names else plain_label(name)
            if name and (
                position < columns
                or name != (names[position % columns] if plain_names else plain_label(names[position % columns]))
            ):
                panel_heading(ax, fill(name, 28))
            masked = np.ma.masked_invalid(values)
            mesh = ax.pcolormesh(
                grid.x, grid.y, masked, shading="nearest", cmap=scale.cmap, norm=scale.norm, rasterized=True
            )
            draw_greys(ax, grid, inside, masked)
            draw_outline(ax, outline)
            if scale.label is not None:
                served.setdefault(id(scale), [scale, mesh, []])[2].append(ax)
        for scale, mesh, served_axes in served.values():
            shared_colorbar(fig, served_axes, mesh, scale.label, scale.extend, ticks=scale.ticks or None)
        draw_scale_bar(axes[(rows - 1) * columns])
        if decorate is not None:
            decorate(fig, axes)
        if fig.legends:
            if rows > 1:
                # Reserve the legend gap outside the map panels' physical area. A compressed layout settles over its
                # draws, so one draw precedes the pad, as it always has, and the panels land where they always did.
                fig.draw_without_rendering()
                fig.get_layout_engine().set(h_pad=LEGEND_GAP_PT / 72)
                fig.set_figheight(fig.get_figheight() + LEGEND_GAP_PT / 72)
            else:
                seat_legend_gap(fig, axes[0], always=True)
        return fig


def _map_title(key: FamilyKey, target: float, caption: str) -> str:
    return f"{key[0]} / {key[1]} — {target:g}-year {caption}"


def _hidden(values: np.ndarray, visible: np.ndarray) -> np.ndarray:
    return np.ma.array(values, mask=~visible, copy=False)


# --- depth hazard maps ------------------------------------------------------------------------------


def binned_hazard_map(
    result: HazardResult,
    key: FamilyKey,
    target: float,
    *,
    threshold: float,
    outline: BaseGeometry,
    study_area: np.ndarray,
) -> Figure:
    """Plot the three disjoint depth bins of ``depth_bins``; cells below the threshold are light grey."""
    edges, labels = depth_bins(threshold)
    depth = result.families[key].point[result.targets.index(target)]
    grid = result.projects[key[0]]
    codes = _hidden(np.digitize(depth, edges[1:]).astype(np.float64), depth_visible(depth, threshold))
    classes = tuple(zip(labels, DEPTH_BIN_COLORS, strict=True))
    return map_panels(
        _map_title(key, target, "hazard (binned)"),
        grid,
        [codes],
        [""],
        [class_scale(classes)],
        outline=outline,
        study_area=study_area,
        decorate=lambda fig, _: present_legend(fig, classes, codes),
    )


def continuous_hazard_map(
    result: HazardResult,
    key: FamilyKey,
    target: float,
    *,
    threshold: float,
    scale: Literal["linear", "log"],
    outline: BaseGeometry,
    study_area: np.ndarray,
) -> Figure:
    depth = result.families[key].point[result.targets.index(target)]
    grid = result.projects[key[0]]
    shown = _hidden(depth, depth_visible(depth, threshold))
    limits = scale_range("depth", [shown], floor=threshold, default=threshold)
    if scale == "log":
        norm = LogNorm(limits.low, limits.high)
    elif scale == "linear":
        norm = Normalize(limits.low, limits.high)
    else:
        raise ValueError(f"Unknown continuous depth scale: {scale!r}")
    return map_panels(
        _map_title(key, target, "hazard"),
        grid,
        [shown],
        [""],
        [MapScale(mpl.colormaps["Blues"], norm, "Depth (m)", limits.extend)],
        outline=outline,
        study_area=study_area,
    )


def ci_width_map(
    result: HazardResult,
    key: FamilyKey,
    target: float,
    *,
    threshold: float,
    outline: BaseGeometry,
    study_area: np.ndarray,
) -> Figure:
    interval = result.families[key]
    index = result.targets.index(target)
    grid = result.projects[key[0]]
    width = interval.upper[index] - interval.lower[index]
    visible = depth_visible(interval.point[index], threshold) & np.isfinite(width)
    shown = _hidden(width, visible)
    limits = scale_range("ci_width", [shown], default=threshold)
    title = _map_title(key, target, f"{100 * (1 - result.ci_alpha):g}% CI width")
    return map_panels(
        title,
        grid,
        [shown],
        [""],
        [
            MapScale(
                mpl.colormaps["Blues"],
                Normalize(limits.low, limits.high),
                "Confidence interval width (m)",
                limits.extend,
            )
        ],
        outline=outline,
        study_area=study_area,
    )


def _contrast_planes(result: HazardResult, key: ContrastKey, targets: Sequence[float], threshold: float):
    left, right = key
    if left[0] != right[0]:
        raise ValueError(f"Cross-project contrast refused: {left!r} minus {right!r}")
    delta = result.contrasts[key].point
    planes = []
    for target in targets:
        index = result.targets.index(target)
        visible = np.isfinite(delta[index]) & (
            depth_visible(result.families[left].point[index], threshold)
            | depth_visible(result.families[right].point[index], threshold)
        )
        planes.append(_hidden(delta[index], visible))
    return planes, result.projects[left[0]]


def contrast_map(
    result: HazardResult,
    key: ContrastKey,
    target: float,
    *,
    threshold: float,
    outline: BaseGeometry,
    study_area: np.ndarray,
) -> Figure:
    """Plot left minus right as a plain continuous difference."""
    planes, grid = _contrast_planes(result, key, (target,), threshold)
    left, right = key
    return map_panels(
        f"{left[0]} — {target:g}-year contrast: {left[1]} minus {right[1]}",
        grid,
        planes,
        [""],
        [difference_scale("continuous", planes)],
        outline=outline,
        study_area=study_area,
    )


def contrast_small_multiples(
    result: HazardResult,
    key: ContrastKey,
    targets: Sequence[float],
    *,
    threshold: float,
    rendering: Rendering,
    outline: BaseGeometry,
    study_area: np.ndarray,
) -> Figure:
    """One panel per return period of the plain difference left minus right, on one scale and one colourbar."""
    planes, grid = _contrast_planes(result, key, targets, threshold)
    left, right = key
    scale = difference_scale(rendering, planes)
    return map_panels(
        f"{left[0]} — contrast across return periods ({rendering}): {left[1]} minus {right[1]}",
        grid,
        planes,
        [f"{t:g}-year" for t in targets],
        [scale] * len(planes),
        outline=outline,
        study_area=study_area,
    )


def contrast_pair_figure(
    result: HazardResult,
    keys: Sequence[ContrastKey],
    targets: Sequence[float],
    *,
    threshold: float,
    rendering: Rendering,
    outline: BaseGeometry,
    study_area: np.ndarray,
) -> Figure:
    """The deck's 2 x 4 contrast figure (DR-24, DR-47 (4)): one row per contrast, one column per return period.

    ``keys`` are the two contrasts of one project in row order (tritonswmm minus triton_only, then tritonswmm
    minus triton_loose); all panels share one scale and one colourbar, at the kit's figure size.
    """
    if len(keys) != 2 or len({key[0][0] for key in keys}) != 1:
        raise ValueError("The contrast pair is two contrasts of one project")
    planes, grid = [], None
    for key in keys:
        row, grid = _contrast_planes(result, key, targets, threshold)
        planes.extend(row)
    scale = difference_scale(rendering, planes)
    left = keys[0][0]
    return map_panels(
        f"{left[0]} — contrast pair ({rendering}): "
        + "; ".join(f"{a[1]} minus {b[1]}" for a, b in keys)
        + f" at {', '.join(f'{t:g}' for t in targets)} years",
        grid,
        planes,
        [f"{t:g}-year" for _ in keys for t in targets],
        [scale] * len(planes),
        outline=outline,
        study_area=study_area,
        rows=len(keys),
        row_labels=[f"{model_or_member_label(a[1])} minus {model_or_member_label(b[1])}" for a, b in keys],
    )


def _flooded_in_one_only_planes(result: HazardResult, key: ContrastKey, target: float, thresholds: Sequence[float]):
    left, right = key
    if left[0] != right[0]:
        raise ValueError(f"Cross-project contrast refused: {left!r} minus {right!r}")
    index = result.targets.index(target)
    first, second = (result.families[family].point[index] for family in key)
    planes = []
    for t in thresholds:
        in_first, in_second = depth_visible(first, t), depth_visible(second, t)
        planes.append(_hidden(np.where(in_first, np.where(in_second, 0.0, 1.0), 2.0), in_first | in_second))
    return planes, result.projects[left[0]]


def _flooded_classes(
    key: ContrastKey, second_color: str = "#2c7fb8", *, compact: bool = False
) -> tuple[tuple[str, str], ...]:
    left, right = key

    def only(family: str) -> str:
        if compact:
            return f"{model_or_member_label(family)} only"
        return f"flooded only in {model_or_member_label(family)}"

    return (
        ("Both flooded" if compact else "flooded in both", "#7b3294"),
        (only(left[1]), "#d95f0e"),
        (only(right[1]), second_color),
    )


def flooded_in_one_only_map(
    result: HazardResult,
    key: ContrastKey,
    target: float,
    *,
    thresholds: Sequence[float],
    outline: BaseGeometry,
    study_area: np.ndarray,
) -> Figure:
    """Three-class map, one panel per flooding threshold: flooded in both, only in the first, only in the second.

    Cells flooded in neither are light grey.
    """
    planes, grid = _flooded_in_one_only_planes(result, key, target, thresholds)
    left, right = key
    classes = _flooded_classes(key)
    return map_panels(
        f"{left[0]} — {target:g}-year flooded in one only: {left[1]} versus {right[1]}",
        grid,
        planes,
        [f"flooding threshold {t:g} m" for t in thresholds],
        [class_scale(classes)] * len(planes),
        outline=outline,
        study_area=study_area,
        decorate=lambda fig, _: present_legend(fig, classes, *planes),
    )


PAIR_SECOND_COLORS = ("#2c7fb8", "#1b9e77")


def flooded_in_one_only_pair_map(
    result: HazardResult,
    keys: Sequence[ContrastKey],
    target: float,
    *,
    thresholds: Sequence[float],
    outline: BaseGeometry,
    study_area: np.ndarray,
) -> Figure:
    """The two Q2 contrasts of one target in one figure (DR-24, DR-47 (4)): a row per contrast, a column per threshold.

    One legend lists the present classes of both rows; each row's "only in the second" class has its own colour.
    """
    if len(keys) != 2 or len({key[0][0] for key in keys}) != 1:
        raise ValueError("The flooded-in-one-only pair is two contrasts of one project")
    rows, grid = [], None
    for key in keys:
        planes, grid = _flooded_in_one_only_planes(result, key, target, thresholds)
        rows.append(planes)
    classes = [_flooded_classes(key, color, compact=True) for key, color in zip(keys, PAIR_SECOND_COLORS, strict=True)]

    def legend(fig: Figure, _) -> None:
        seen, handles = set(), []
        for row_classes, planes in zip(classes, rows, strict=True):
            for handle in present_handles(row_classes, *planes):
                if handle.get_label() not in seen:
                    seen.add(handle.get_label())
                    handles.append(handle)
        if handles:
            fig.legend(
                handles=handles,
                loc="outside upper center",
                ncols=min(len(handles), 4),
                fontsize=TEXT_SIZE,
                handlelength=0.8,
                handletextpad=0.3,
                columnspacing=0.5,
            )

    left = keys[0][0]
    return map_panels(
        f"{left[0]} — {target:g}-year flooded in one only: " + "; ".join(f"{a[1]} versus {b[1]}" for a, b in keys),
        grid,
        [plane for planes in rows for plane in planes],
        [f"flooding threshold {t:g} m" for _ in keys for t in thresholds],
        [class_scale(row_classes) for row_classes in classes for _ in thresholds],
        outline=outline,
        study_area=study_area,
        rows=len(keys),
        row_labels=[f"{model_or_member_label(a[1])} versus {model_or_member_label(b[1])}" for a, b in keys],
        decorate=legend,
    )


# --- flooded area per depth bin ---------------------------------------------------------------------


def _axis_widths(centers: np.ndarray) -> np.ndarray:
    steps = np.diff(centers.astype(np.float64, copy=False))
    if not (steps.size and (np.all(steps > 0) or np.all(steps < 0)) and np.isfinite(steps).all()):
        raise ValueError("Flooded area requires at least two finite, strictly monotonic cell centers per axis")
    steps = np.abs(steps)
    widths = np.empty(centers.size)
    widths[0], widths[-1] = steps[0], steps[-1]
    widths[1:-1] = (steps[:-1] + steps[1:]) / 2
    return widths


def _area_by_bin(
    result: HazardResult, key: FamilyKey, threshold: float, study_area: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Sorted targets and the flooded area (km²) in each of the three disjoint bins, shape (3, targets).

    Only cells inside ``study_area`` count (DR-49).
    """
    edges, _ = depth_bins(threshold)
    grid = result.projects[key[0]]
    inside = study_mask(grid, study_area)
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
        finite = np.isfinite(values) & inside
        for row, edge in enumerate(edges):
            wet = finite & (values >= edge)
            if uniform:
                area = np.count_nonzero(wet) * x_widths[0] * y_widths[0]
            else:
                area = np.einsum("yx,y,x->", wet, y_widths, x_widths, dtype=np.float64)
            totals[row, column] = area * area_scale
    totals[0] -= totals[1]
    totals[1] -= totals[2]
    return np.asarray(result.targets)[order], totals


# One name and one colour per model family wherever a figure draws the families, so no figure shows a raw code (G94).
MODEL_LABELS = {
    "tritonswmm": "TRITON-SWMM",
    "swmm_only": "SWMM",
    "triton_only": "TRITON",
    "triton_loose": "TRITON-loose",
}
# Historical notebook FAMILY_NAMES/MODEL_NAMES values, translated only at display boundaries.
_LEGACY_MODEL_NAMES = {
    "coupled triton-swmm": "tritonswmm",
    "triton-only": "triton_only",
    "plain triton": "triton_only",
    "triton alone": "triton_only",
    "loosely coupled triton-swmm": "triton_loose",
    "loosely coupled triton": "triton_loose",
    "triton with loosely coupled swmm": "triton_loose",
    "loose triton-swmm": "triton_loose",
    "swmm-only": "swmm_only",
    "swmm alone": "swmm_only",
    "sewer-only model": "swmm_only",
    "sewer-only": "swmm_only",
}
_LEGACY_MODEL_PATTERN = re.compile(
    r"\b(?:" + "|".join(map(re.escape, sorted(_LEGACY_MODEL_NAMES, key=len, reverse=True))) + r")\b",
    re.I,
)


def _plain_legend(legend):
    for text in legend.get_texts():
        name = text.get_text()
        if (plain := plain_label(name)) != name:
            text.set_text(plain)
    return legend


MEMBER_LABELS = {
    "full": "Full network",
    "t0p05": "0.05 m²",
    "t0p1": "0.10 m²",
    "t0p12": "0.12 m²",
    "t0p15": "0.15 m²",
    "t0p2": "0.20 m²",
    "t0p3": "0.30 m²",
    "t0p5": "0.50 m²",
    "t1p0": "1.00 m²",
}

# The developer's terminology rule: "compound" names only the interaction part of a depth, (C - max(P, K)), its
# fraction and the thresholds on it; "combined" qualifies the presence of both drivers in the simulation. The wordings
# below are the display text where the two readings meet, kept in this one table so a later ruling is one edit.
# The event-class display words (data keys unchanged): rain, surge (an event whose storm surge exceeded the selection
# threshold; the one place "surge" is read) and combined (both rain and surge exceeded it).
EVENT_TYPE_LABELS = {"compound": "combined", "pluvial": "rain", "surge": "surge"}
COMPOUND_WORDING = {
    "any_legend": "Any event at the compound fraction threshold",
    "share_label": "Share of events at the compound fraction threshold",
    "any_title": "cells with a significant compound fraction",
    "share_title": "cells with a significant share of events at the compound fraction threshold",
    "any_name": "any event at the compound fraction threshold",
    "share_name": "share of events at the compound fraction threshold",
}

# DR-74: drawn names include units, model/member keys and sensitivity parameters.
# Cell metadata keeps raw identifiers. Network figures import this same registry.
PLAIN_LABELS = {
    "max_flow": "peak pipe flow (m³/s)",
    "max_over_full_flow": "pipe fullness, peak over full-pipe flow",
    "hours_full_both_ends": "hours pipe full at both ends (h)",
    "max_velocity": "peak pipe velocity (m/s)",
    "hours_surcharged": "surcharge hours (h)",
    "max_height_above_crown": "peak water height above pipe crown (m)",
    "hours_flooded": "node flooding hours (h)",
    "tot_flooded_vol": "node flooding volume (10^6 L)",
    "coupling_exchange_peak_to_surface": "peak flow from pipes to surface (m³/s)",
    "coupling_exchange_peak_to_network": "peak flow from surface to pipes (m³/s)",
    "coupling_exchange_volume_to_surface": "volume from pipes to surface (m³)",
    "coupling_exchange_volume_to_network": "volume from surface to pipes (m³)",
    "coupling_exchange_duration_to_surface": "hours of flow from pipes to surface (h)",
    "coupling_exchange_volume_net": "net exchange volume, positive toward the pipes (m³)",
    "head_difference": "maximum head difference along the pipe (m)",
    "duration_proxy": "duration proxy: minimum exceedance return period (years)",
    "smallest_depth_below_rim": "minimum distance from water level to node rim (m)",
    "max_flood_rate": "peak node flooding rate (m³/s)",
    "compound_threshold": "Compound fraction threshold",
    "compound_share": COMPOUND_WORDING["share_label"],
    "driver_threshold": "Driver fraction threshold",
    "driver_share": "Share of events for a driver",
    "flooding_threshold_m": "Flooding threshold (m)",
    **MEMBER_LABELS,
    **MODEL_LABELS,
}
# Historical class/comparison phrases are also used inside longer headings.
# A hyphen-aware left boundary keeps the canonical TRITON-loose only intact.
_LEGACY_CLASS_LABELS = {
    "tight only": "TRITON-SWMM only",
    "loose only": "SWMM only",
    "swmm-only only": "SWMM only",
    "swmm alone only": "SWMM only",
    "triton alone only": "TRITON only",
    "coupled only": "TRITON-SWMM only",
    "loosely coupled only": "TRITON-loose only",
    "loose model only": "TRITON-loose only",
    "tight minus loose framework": "TRITON-SWMM minus SWMM",
    "tight versus loose": "TRITON-SWMM versus SWMM",
}
_LEGACY_CLASS_PATTERN = re.compile(
    r"(?<![\w-])(?:" + "|".join(map(re.escape, sorted(_LEGACY_CLASS_LABELS, key=len, reverse=True))) + r")(?![\w-])",
    re.I,
)
_LEGACY_BARE_MODELS = {"coupled": MODEL_LABELS["tritonswmm"], "loosely coupled": MODEL_LABELS["triton_loose"]}


def _identifier_label(match: re.Match) -> str:
    key = match.group()
    if key in PLAIN_LABELS:
        return PLAIN_LABELS[key]
    # Resolution cohorts can change without a toolkit release; the member ID encodes its threshold.
    if threshold := re.fullmatch(r"t(\d+)p(\d+)", key):
        return f"{threshold[1]}.{threshold[2].ljust(2, '0')} m²"
    return key.replace("_", " ")


def plain_label(name: str) -> str:
    """Translate producer identifiers and historical model/event wording at visible display boundaries."""
    if name in PLAIN_LABELS:
        return PLAIN_LABELS[name]
    name = re.sub(r"\b(?:\w+_\w+|tritonswmm|t\d+p\d+)\b", _identifier_label, name)
    if (legacy := _LEGACY_BARE_MODELS.get(name.casefold())) is not None:
        return legacy
    name = _LEGACY_CLASS_PATTERN.sub(lambda match: _LEGACY_CLASS_LABELS[match[0].casefold()], name)
    name = _LEGACY_MODEL_PATTERN.sub(lambda match: MODEL_LABELS[_LEGACY_MODEL_NAMES[match[0].casefold()]], name)
    name = re.sub(r"\b(?:storm[-\s]+)?surge[-\s]+only\b", "coastal-only", name, flags=re.I)
    name = re.sub(r"\b(?:storm[-\s]+)?surge\b", "sea level", name, flags=re.I)
    return re.sub(r"\bbooked\b", "reported", name, flags=re.I)


def event_type_label(name: str) -> str:
    """The display name of a bundle event type: the one place the both-forcings class is named ``combined``.

    A global ``PLAIN_LABELS`` entry for ``compound`` would also rename the interaction class in the categorical
    legends, which route through ``plain_label``; only the event-type display points call this instead.
    """
    return EVENT_TYPE_LABELS.get(str(name).casefold()) or plain_label(name)


_EVENT_ID_PATTERN = re.compile(r"year\.(\d+)_event_type\.(\w+?)_event_id\.(\d+)")


def plain_event_id(event_id: str) -> str:
    """The display form of a bundle event id: ``year.2_event_type.compound_event_id.1`` reads ``Year 2, combined 1``.

    Year, class and ordinal are the id, so the display form is unique; the data id, product ids and bundle keys are
    unchanged and only visible text goes through this function.
    """
    match = _EVENT_ID_PATTERN.fullmatch(str(event_id))
    if match is None:
        raise ValueError(f"event id {event_id!r} is not year.N_event_type.T_event_id.N")
    year, event_type, ordinal = match.groups()
    return f"Year {year}, {event_type_label(event_type)} {ordinal}"


def model_or_member_label(name: str) -> str:
    """The model name or the network pruning threshold (in square metres)."""
    return plain_label(name)


MODEL_COLORS = {
    "tritonswmm": "#3182bd",
    "swmm_only": "#d95f0e",
    "triton_only": "#636363",
    "triton_loose": "#1b9e77",
}
BAR_GROUP_WIDTH = 0.8  # the share of the spacing between two groups that the bars of one group fill
LEGEND_WRAP = 26  # characters per line of a legend entry that names a model or member
LEGEND_COLUMNS = 3  # the most legend columns above a figure; a longer legend wraps into rows, not off the figure


SLIDE_BACKGROUND = "#ddebf5"  # the colour a slide shows behind a transparent figure
MIN_SWATCH_CONTRAST = 1.5  # the least luminance contrast a legend swatch has against white or the slide, unedged
_UNIT_AFTER_NUMBER = re.compile(r"(?<=\d) (?=(?:km²|m[²³]?|mm|years?|hours?)\b)")


def legend_columns(count: int) -> int:
    """Columns of a legend of ``count`` entries: one row up to ``LEGEND_COLUMNS``, four entries as 2 by 2, else 3."""
    return count if count <= LEGEND_COLUMNS else 2 if count == 4 else LEGEND_COLUMNS


def _fill_label(text: str, width: int) -> str:
    """``text`` wrapped at ``width`` characters, never between a number and its unit."""
    return fill(_UNIT_AFTER_NUMBER.sub("\xa0", text), width).replace("\xa0", " ")


def _luminance(color) -> float:
    red, green, blue = (c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in mpl.colors.to_rgb(color))
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


def swatch_needs_edge(color) -> bool:
    """True when ``color`` has under ``MIN_SWATCH_CONTRAST`` luminance contrast against both white and the slide."""
    own = _luminance(color)
    return all(
        (max(own, other) + 0.05) / (min(own, other) + 0.05) < MIN_SWATCH_CONTRAST
        for other in (1.0, _luminance(SLIDE_BACKGROUND))
    )


def wrapped_legend_labels(names: Iterable[str]) -> list[str]:
    """Legend entries wrapped at ``LEGEND_WRAP`` characters, so a legend of long model names stays inside its figure."""
    return [_fill_label(plain_label(name), LEGEND_WRAP) for name in names]


def grouped_bars(
    ax: Axes,
    tick_labels: Sequence[str],
    groups: Mapping[str, Sequence[float]],
    *,
    colors: Mapping[str, str] | None = None,
    intervals: Mapping[str, tuple[Sequence[float], Sequence[float]]] | None = None,
    labels: Mapping[str, str] | None = None,
) -> list:
    """One cluster of bars per tick label and one bar per named group, from a zero baseline.

    ``groups`` maps a name to its value at every tick label. A NaN value leaves a gap in its cluster, so an
    unavailable value is not drawn as a zero. ``intervals`` maps a name to the (lower, upper) bounds at every tick
    label, drawn as whiskers on the bar; ``colors`` and ``labels`` map a name to its colour and legend entry, and a name
    in neither is drawn in the style cycle under its own name. Returns the bar containers in group order.
    """
    count = len(groups)
    width = BAR_GROUP_WIDTH / max(count, 1)
    positions = np.arange(len(tick_labels))
    cycle = mpl.rcParams["axes.prop_cycle"].by_key().get("color", [])
    containers = []
    for index, (name, values) in enumerate(groups.items()):
        values = np.asarray(values, dtype=np.float64)
        color = (colors or {}).get(name) or (cycle[index % len(cycle)] if cycle else None)
        yerr = None
        if intervals and name in intervals:
            lower, upper = (np.asarray(bound, dtype=np.float64) for bound in intervals[name])
            yerr = np.clip(np.vstack([values - lower, upper - values]), 0, None)
        containers.append(
            ax.bar(
                positions + (index - (count - 1) / 2) * width,
                values,
                width,
                color=color,
                **({"edgecolor": "black", "linewidth": 0.5} if color is not None and swatch_needs_edge(color) else {}),
                yerr=yerr,
                capsize=3,
                error_kw={"linewidth": 1},
                label=plain_label((labels or {}).get(name, name)),
            )
        )
    ax.set_xticks(positions, [plain_label(label) for label in tick_labels])
    return containers


def flooded_area_plot(
    result: HazardResult, keys: Sequence[FamilyKey], *, threshold: float, study_area: np.ndarray
) -> Figure:
    """Flooded area against return period as grouped bars, one panel per depth bin, one bar per family of one project.

    The bars start at zero, so their heights compare as areas. The area counts the cells inside ``study_area`` only
    (DR-49). Model families and resolution members use their plain display names.
    """
    if not keys or len({key[0] for key in keys}) != 1:
        raise ValueError("Flooded area overlays families of one project")
    _, labels = depth_bins(threshold)
    series = [(key, *_area_by_bin(result, key, threshold, study_area)) for key in keys]
    ticks = [f"{target:g}" for target in series[0][1]]
    with mpl.rc_context(FIGURE_STYLE):
        fig = Figure(figsize=FIGURE_STYLE["figure.figsize"], layout="constrained")
        fig.set_label(f"{keys[0][0]} — flooded area by depth bin")
        axes = fig.subplots(1, 3, sharex=True, squeeze=False)[0]
        for row, (ax, label) in enumerate(zip(axes, labels, strict=True)):
            grouped_bars(
                ax,
                ticks,
                {key[1]: totals[row] for key, _, totals in series},
                colors=MODEL_COLORS,
                labels={key[1]: model_or_member_label(key[1]) for key, _, _ in series},
            )
            panel_heading(ax, label)
        fig.supxlabel("Return period (years)")
        fig.supylabel("Flooded area (km²)")
        handles, names = axes[0].get_legend_handles_labels()
        fig.legend(
            handles,
            wrapped_legend_labels(names),
            loc="outside upper center",
            ncols=legend_columns(len(names)),
        )
        seat_legend_gap(fig, axes[0], always=True, hold_panel=False)
        return fig


AXIS_LABEL_GAP = 0.008  # the figure share between a panel group's edge and its outer axis name
XLABEL_CLEAR_PX = 10.0  # the space under the panel group (a scale bar's label hangs there) before the bottom name


def seat_axis_labels(figure: Figure) -> None:
    """Move the figure's two outer axis names against the panel group they name, each centered on it.

    The layout engines park a figure-level label on the figure's own edge, which leaves a blank band between it and
    a panel group that does not fill the figure (equal-aspect maps do not). The names are seated after the layout so
    the saved image, cropped to its content, carries no such band. The layout is then frozen, so the figure is
    displayed once.
    """
    names = {"x": figure.get_supxlabel(), "y": figure.get_supylabel()}
    if not any(names.values()):
        return
    renderer = FigureCanvasAgg(figure).get_renderer()
    figure.draw_without_rendering()
    width, height = figure.bbox.width, figure.bbox.height
    boxes = [ax.get_tightbbox(renderer) for ax in figure.axes if ax.get_visible()]
    left, right = min(b.x0 for b in boxes) / width, max(b.x1 for b in boxes) / width
    bottom, top = min(b.y0 for b in boxes) / height, max(b.y1 for b in boxes) / height
    size = FIGURE_STYLE["axes.labelsize"]
    if names["x"]:
        figure.supxlabel(names["x"], x=(left + right) / 2, y=bottom - XLABEL_CLEAR_PX / height, va="top", fontsize=size)
    if names["y"]:
        figure.supylabel(names["y"], x=left - AXIS_LABEL_GAP, y=(bottom + top) / 2, ha="right", fontsize=size)
    # Freeze the panels where that layout put them: a later layout pass would stop reserving room for the seated names.
    figure.set_layout_engine("none")


def panel_axes(figure: Figure) -> list[Axes]:
    """The panels of the figure: its visible axes seated in a gridspec, colourbars excluded."""
    return [
        ax
        for ax in figure.axes
        if ax.get_visible() and not hasattr(ax, "_colorbar") and ax.get_subplotspec() is not None
    ]


def panel_fractions(figure: Figure, png_size: tuple[int, int]) -> list[list[float]]:
    """Each panel's box ``[x0, y0, x1, y1]`` as fractions of the PNG ``figure_png`` made, from its top left corner.

    ``png_size`` is that PNG's (width, height) in pixels. The PNG is the figure cropped to its content with the margin
    ``figure_png`` leaves, so the crop is found again here from the drawn figure, and the layout must already be
    seated (``figure_png`` seats it).
    """
    renderer = FigureCanvasAgg(figure).get_renderer()
    figure.draw_without_rendering()
    crop = figure.get_tightbbox(renderer).padded(PNG_MARGIN_IN)  # inches, as savefig computes it
    dpi = FIGURE_STYLE["savefig.dpi"]
    width, height = png_size
    boxes = []
    for ax in panel_axes(figure):
        box = ax.get_window_extent(renderer).transformed(figure.dpi_scale_trans.inverted())
        boxes.append(
            [
                (box.x0 - crop.x0) * dpi / width,
                (crop.y1 - box.y1) * dpi / height,
                (box.x1 - crop.x0) * dpi / width,
                (crop.y1 - box.y0) * dpi / height,
            ]
        )
    return boxes


def figure_png(figure: Figure) -> bytes:
    """The PNG a notebook cell shows for the figure: names seated, cropped to the content with a 0.04 inch margin."""
    from io import BytesIO

    seat_axis_labels(figure)
    with BytesIO() as png:
        figure.savefig(png, format="png", dpi=FIGURE_STYLE["savefig.dpi"], bbox_inches="tight", pad_inches=PNG_MARGIN_IN)
        return png.getvalue()


def display_figure(figure: Figure) -> None:
    """Emit one PNG and nothing else in a notebook cell: a figure is an image (DR-48).

    The output's metadata carries the panel boxes, ``image/png: {panels: [[x0, y0, x1, y1], ...]}``, as fractions of
    the PNG from its top left corner, so a deck's render stage can check each panel against the panel floor.
    """
    from base64 import b64encode
    from struct import unpack

    from IPython.display import display

    png = figure_png(figure)
    size = unpack(">II", png[16:24])
    display(
        {"image/png": b64encode(png).decode("ascii")},
        raw=True,
        metadata={"image/png": {"panels": panel_fractions(figure, size)}},
    )
