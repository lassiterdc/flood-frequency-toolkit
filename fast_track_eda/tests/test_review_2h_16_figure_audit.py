"""2h.16 review: the stored PNGs of the figures the 3c.10 reviewer found keep the developer's floors.

The measure here is the reviewer's own and reads the PNG a notebook cell shows (the figure saved to the box
``figures.figure_png`` crops to, once with and once without the heading or legend), never the audit's code: a panel
heading's lowest ink stands >= 3 blank rows above whatever lies beneath it in its own columns, and a legend's ink
stands >= 8 blank rows from the nearest ink above and below it in the legend's own columns.
"""

from __future__ import annotations

from io import BytesIO

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.legend import Legend
from matplotlib.text import Annotation
from PIL import Image
from shapely.geometry import box

from fast_track_eda import figures
from fast_track_eda import figures_attribution as fa
from fast_track_eda import figures_resolution as fr
from fast_track_eda.hazard import ProjectGrid
from fast_track_eda.resolution import RankAgreement

from . import test_figures_attribution as ta

HEADING_ROWS = 3
LEGEND_ROWS = 8
INK = 32


def _rows_cols(box_, crop, dpi):
    top, bottom = (crop.y1 - box_.y1 / dpi) * dpi, (crop.y1 - box_.y0 / dpi) * dpi
    left, right = (box_.x0 / dpi - crop.x0) * dpi, (box_.x1 / dpi - crop.x0) * dpi
    return top, bottom, left, right


def _frozen_crop(figure):
    """The notebook PNG's box in inches, measured on the drawn figure; the layout is then frozen where it settled."""
    figures.seat_axis_labels(figure)
    canvas = FigureCanvasAgg(figure)
    canvas.draw()
    crop = figure.get_tightbbox(canvas.get_renderer()).padded(0.04)
    figure.set_layout_engine("none")  # hiding an artist must not let the layout engine move the panels
    return crop, canvas.get_renderer()


def _png(figure, crop, hidden=()):
    """The ink mask of the figure saved to ``crop`` (inches) with ``hidden`` artists left out."""
    was = [artist.get_visible() for artist in hidden]
    for artist in hidden:
        artist.set_visible(False)
    try:
        with BytesIO() as out:
            figure.savefig(out, format="png", dpi=figure.dpi, bbox_inches=crop)
            rgba = np.asarray(Image.open(BytesIO(out.getvalue())).convert("RGBA")).astype(np.int16)
    finally:
        for artist, visible in zip(hidden, was, strict=True):
            artist.set_visible(visible)
        FigureCanvasAgg(figure).draw()
    return np.abs(rgba - rgba[0, 0]).max(axis=2) >= INK


def heading_rows(figure) -> list[tuple[str, int]]:
    """(heading, blank rows beneath its ink) for every text standing over a panel.

    A heading's ink is the notebook-sized PNG less the same PNG saved with every heading hidden; what lies beneath is
    the first ink of the PNG without headings, in the columns the heading's ink spans.
    """
    crop, renderer = _frozen_crop(figure)
    headings = [
        text
        for ax in figure.axes
        for text in ax.texts
        if not isinstance(text, Annotation)
        and text.get_text().strip()
        and text.get_window_extent(renderer).y0 >= ax.get_window_extent(renderer).y1 - 1
    ]
    boxes = [text.get_window_extent(renderer) for text in headings]
    full, bare = _png(figure, crop), _png(figure, crop, headings)
    own = full & ~bare
    found = []
    for text, box_ in zip(headings, boxes, strict=True):
        top, bottom, left, right = _rows_cols(box_, crop, figure.dpi)
        rows = slice(max(int(top) - 3, 0), int(bottom) + 4)
        cols = slice(max(int(left) - 3, 0), int(right) + 4)
        r, c = np.nonzero(own[rows, cols])
        if not r.size:
            continue
        lowest, first, last = rows.start + r.max(), cols.start + c.min(), cols.start + c.max() + 1
        beneath = np.flatnonzero(bare[lowest + 1 :, first:last].any(axis=1))
        found.append((text.get_text(), int(beneath[0]) if beneath.size else 99))
    return found


def legend_rows(figure) -> list[tuple[str, int, int]]:
    """(entries, blank rows above, blank rows below) between each legend's ink and the nearest other ink in its columns.

    A legend's ink is the notebook-sized PNG less the same PNG saved with the legend hidden.
    """
    crop, _ = _frozen_crop(figure)
    legends = [legend for legend in figure.findobj(Legend) if legend.get_visible() and legend.get_texts()]
    full = _png(figure, crop)
    found = []
    for legend in legends:
        bare = _png(figure, crop, [legend])
        own = full & ~bare
        rows, cols = np.nonzero(own)
        if not rows.size:
            continue
        first, last, left, right = rows.min(), rows.max(), cols.min(), cols.max() + 1
        others = bare[:, left:right].any(axis=1)
        above = 0
        while first - 1 - above >= 0 and not others[first - 1 - above]:
            above += 1
        below = 0
        while last + 1 + below < len(others) and not others[last + 1 + below]:
            below += 1
        # blank rows that run to the image's own edge have no ink beyond them
        above = above if first - above > 0 else 99
        below = below if last + 1 + below < len(others) else 99
        found.append(("/".join(t.get_text() for t in legend.get_texts())[:40], above, below))
    return found


# --- the figures the 3c.10 reviewer found -------------------------------------------------------------------------


def _counterfactual(n_y=537, n_x=551):
    grid = ProjectGrid(
        np.array(["e"]), ta.YEARS, 3697000.0 + np.arange(n_x) * 3.5, 1060000.0 + np.arange(n_y) * 3.5, "EPSG:32147", "d"
    )
    study = np.ones((n_y, n_x), dtype=bool)
    plane = np.random.default_rng(0).uniform(0.0, 1.0, study.shape)
    return fa.counterfactual_fraction_map(
        grid, plane, plane[::-1], study.copy(), label="notebook 02", threshold=ta.THRESHOLD, rendering="binned",
        outline=box(grid.x[0], grid.y[0], grid.x[-1], grid.y[-1]), study_area=study,
    )  # fmt: skip


def _ranks(values=(0.995, 1.0, 1.0, 0.99)):
    members = ("t0p05", "t0p1", "t0p2", "t0p5", "t1p0")
    series = {m: tuple(RankAgreement(v - 0.02 * i, 30 + i) for v in values) for i, m in enumerate(members)}
    return series, (1.0, 2.0, 5.0, 10.0)


@pytest.mark.parametrize("shape", [(537, 551), (537, 520), (480, 551), (300, 700)])
def test_counterfactual_panel_titles_keep_three_blank_rows_in_the_stored_png(shape):
    rows = heading_rows(_counterfactual(*shape))
    assert rows, "no panel heading was read"
    short = [(name, blank) for name, blank in rows if blank < HEADING_ROWS]
    assert not short, short


@pytest.mark.parametrize("build", [fr.rank_agreement_figure, fr.rank_disagreement_figure])
def test_rank_figure_legends_stand_eight_blank_rows_from_their_neighbours_in_the_stored_png(build):
    legends = legend_rows(build(*_ranks(), label="rank"))
    assert legends, "no legend was read"
    short = [(name, above, below) for name, above, below in legends if min(above, below) < LEGEND_ROWS]
    assert not short, short


def test_a_rank_marker_at_a_correlation_of_one_does_not_touch_its_legend():
    series = {
        "t0p1": tuple(RankAgreement(1.0, 40) for _ in range(4)),
        "t0p2": tuple(RankAgreement(1.0, 41) for _ in range(4)),
    }
    legends = legend_rows(fr.rank_agreement_figure(series, (1.0, 2.0, 5.0, 10.0), label="rank"))
    assert legends and all(min(above, below) >= LEGEND_ROWS for _, above, below in legends), legends


def test_negative_joint_histogram_legend_stands_eight_blank_rows_from_its_neighbours():
    legends = legend_rows(fa.negative_joint_histogram(np.ones((fa.NEGATIVE_BINS, fa.NEGATIVE_BINS)), label="x"))
    assert legends, "no legend was read"
    short = [(name, above, below) for name, above, below in legends if min(above, below) < LEGEND_ROWS]
    assert not short, short


# --- mutations: the measure turns red when the production code that carries the floor is taken away ---------------


def test_mutation_a_heading_pad_of_three_points_leaves_the_stored_counterfactual_png_short(monkeypatch):
    monkeypatch.setattr(figures, "PANEL_HEADING_PAD_PT", 3.0)
    assert any(blank < HEADING_ROWS for _, blank in heading_rows(_counterfactual())), "3 pt must read as a violation"


def test_mutation_without_the_legend_ink_margin_the_rank_legends_fall_short(monkeypatch):
    monkeypatch.setattr(figures, "LEGEND_INK_MARGIN_PT", 0.0)
    monkeypatch.setattr(figures, "_mark_overhang_pt", lambda ax: 0.0)
    legends = legend_rows(fr.rank_agreement_figure(*_ranks(), label="rank"))
    assert legends and any(min(above, below) < LEGEND_ROWS for _, above, below in legends), legends


# --- every registered figure, read off its stored PNG with the reviewer's own measure --------------------------------

try:
    from .test_figure_audit import REGISTRY, _built, _world
    from .test_figure_audit import attribution, hazard  # noqa: F401  (fixtures)
except ImportError:  # the parent commit has no audit
    REGISTRY = {}


@pytest.mark.parametrize("name", list(REGISTRY))
def test_every_registered_figure_keeps_the_floors_in_its_stored_png(name, request):
    world = _world(request)
    problems = []
    try:
        for label, figure in _built(name, world):
            problems += [
                f"{label}: heading {n!r} has {blank} blank rows" for n, blank in heading_rows(figure) if blank < HEADING_ROWS
            ]
        for label, figure in _built(name, world):
            problems += [
                f"{label}: legend {n!r} has {above} above and {below} below"
                for n, above, below in legend_rows(figure)
                if min(above, below) < LEGEND_ROWS
            ]
    except ValueError as refused:
        if "scale bar" not in str(refused):
            raise
        pytest.skip(f"the toy fixture is too small for its scale bar, so no PNG is stored: {refused}")
    assert not problems, "\n".join(problems)
