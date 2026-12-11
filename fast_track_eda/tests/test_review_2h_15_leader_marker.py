"""2h.15 review: no fidelity-figure leader runs into a mark that is not its own label's.

Measured on the rendered pixels, independently of the placement code: every mark and every leader is drawn alone
on a transparent canvas (Agg, 100 dpi), and the pixels between a leader and a foreign mark are counted. A leader
may run over the marks of its own blob (marks touching its label's own mark) only; every other mark keeps at least
two clear pixels from every pixel the leader shades, the antialiasing fringe included.
"""

from dataclasses import dataclass

import matplotlib as mpl
import numpy as np
import pytest
from matplotlib.transforms import Transform
from scipy.ndimage import distance_transform_edt

from fast_track_eda import runtime
from fast_track_eda.tests.test_review_2h_11_label_placement import COSTS, MEDIAN, P90, TARGETS

CLEAR_PIXELS = 2


@dataclass
class Contact:
    panel: int
    label: str
    mark_at: tuple[float, float]
    blob: bool  # the foreign mark touches the label's own mark
    overlap: int  # leader pixels (alpha > 0) on the mark's pixels
    clear: int  # clear pixels between the leader's and the mark's pixels (alpha > 0), 0 when they touch


def _fidelity_figure():
    return runtime.cost_fidelity_figure(
        COSTS, {"median": MEDIAN, "90th percentile": P90}, TARGETS, ylabel="Absolute X-year depth difference (m)"
    )


def _drawn_alone(fig, ax, lines, annotations, baseline=None) -> np.ndarray:
    """The pixels (alpha > 0) of just ``lines`` and the leaders of ``annotations`` on ``ax``, less ``baseline``.

    The baseline is the same render with none shown: what the figure draws outside the axes' own artists (titles,
    figure texts and legends) and cannot be hidden by name.
    """
    for other in fig.axes:
        other.axison = False
        if other.get_legend() is not None:
            other.get_legend().set_visible(False)
        for line in other.lines:
            line.set_visible(other is ax and any(line is shown for shown in lines))
        for note in other.texts:
            note.set_alpha(0)
            arrow = getattr(note, "arrow_patch", None)
            if arrow is not None:
                arrow.set_visible(other is ax and any(note is shown for shown in annotations))
    for text in fig.texts:
        text.set_visible(False)
    fig.patch.set_visible(False)
    fig.canvas.draw()
    drawn = np.asarray(fig.canvas.buffer_rgba())[..., 3] > 0
    return drawn if baseline is None else drawn & ~baseline


def contacts(fig) -> list[Contact]:
    """Every leader against every mark that is not its label's own, read off the figure as rendered."""
    fig.canvas.draw()
    fig.set_layout_engine("none")  # the layout is fixed: hiding artists must not move the axes
    baseline = _drawn_alone(fig, fig.axes[0], [], [])
    found = []
    for panel, ax in enumerate(fig.axes):
        notes = [n for n in ax.texts if isinstance(n, mpl.text.Annotation) and n.arrow_patch is not None]
        marks = [(line, np.asarray(line.get_transform().transform(line.get_xydata()))[0]) for line in ax.lines]
        mark_pixels = {id(line): _drawn_alone(fig, ax, [line], [], baseline) for line, _ in marks}
        for note in notes:
            transform = note.xycoords
            assert isinstance(transform, Transform)
            point = transform.transform(note.xy)
            own = [line for line, centre in marks if np.abs(centre - point).max() < 0.5]
            assert own
            own_pixels = np.logical_or.reduce([mark_pixels[id(line)] for line in own])
            near_own = distance_transform_edt(~own_pixels)
            leader = _drawn_alone(fig, ax, [], [note], baseline)
            assert leader.any()
            for line, centre in marks:
                if line in own:
                    continue
                away = distance_transform_edt(~mark_pixels[id(line)])
                nearest = float(away[leader].min())
                found.append(
                    Contact(
                        panel,
                        note.get_text(),
                        (float(centre[0]), float(centre[1])),
                        blob=bool(near_own[mark_pixels[id(line)]].min() <= 1),
                        overlap=int((leader & mark_pixels[id(line)]).sum()),
                        clear=max(int(np.ceil(nearest)) - 1, 0),
                    )
                )
    return found


@pytest.fixture(scope="module")
def real_figure_contacts():
    return contacts(_fidelity_figure())


def test_a_leader_keeps_two_clear_pixels_from_every_mark_outside_its_blob(real_figure_contacts):
    others = [c for c in real_figure_contacts if not c.blob]
    assert len(others) > 100  # the measure saw the figure's marks
    too_close = [c for c in others if c.overlap or c.clear < CLEAR_PIXELS]
    assert not too_close, too_close


def test_a_placement_that_ignores_foreign_marks_is_caught_by_the_pixel_measure(monkeypatch):
    # mutation: the leader-to-mark distance test is switched off, so leaders are placed as if no mark were in the way
    monkeypatch.setattr(runtime, "_distance_to_boxes", lambda segments, boxes: np.full((len(segments), len(boxes)), np.inf))
    found = contacts(_fidelity_figure())
    assert any(c.overlap or c.clear < CLEAR_PIXELS for c in found if not c.blob)
