"""2h.17 review: on the notebook-05 fidelity figures every leader line reads as its own stroke.

The 2g.8 reviewer found, on stored slide 27 (1-year panel), the two 0.05 m2 leaders merged into one 3-4 px stroke
for about 75 px and one leader 2 px from another label's text. This file measures the rendered figure with its own
code, independently of the placement code: every leader, marker and label is drawn alone on the blank figure and its
ink (pixels that differ from the blank) is read from the PNG buffer, so each bound below is a pixel distance
between inks. Distances are between pixel centres, so two touching inks measure 1.0.
"""

import itertools

import matplotlib as mpl
import numpy as np
import pytest
from scipy.spatial import cKDTree

from fast_track_eda import runtime

from .test_review_2h_11_label_placement import COSTS, MEDIAN, P90, RANK, TARGETS

FIDELITY = {
    "depth": {"median": MEDIAN, "90th percentile": P90},
    "rank": {"rank agreement": RANK},
}
YLABEL = {"depth": "Absolute X-year depth difference to the full network (m)", "rank": "Rank agreement"}

APART = 2.5  # ink to ink between two leaders: a 4 px centre-line spacing less the stroke and its antialiased fringe
TEXT = 4.0  # ink to ink between a leader and another label's text
MARK = 2.0  # ink to ink between a leader and a mark that is not its own (the 2h.15 contract)
MARKER_PX = 6.0  # a leader's pixels this close to its own point are inside its own marker


def _figure(kind):
    return runtime.cost_fidelity_figure(COSTS, FIDELITY[kind], TARGETS, ylabel=YLABEL[kind])


def _rendered(fig):
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba())[..., :3].astype(int)


def _gap(one, other):
    return float(cKDTree(other).query(one)[0].min())


def measure(fig):
    """Per panel: leader-pair, leader-to-text, leader-to-foreign-mark and label-to-label ink gaps, in pixels."""
    fig.canvas.draw()
    fig.set_layout_engine("none")  # the drawn artists stay where they are while others are hidden
    renderer = fig.canvas.get_renderer()
    panels = []
    for ax in fig.axes:
        notes = [n for n in ax.texts if isinstance(n, mpl.text.Annotation)]
        for note in notes:
            note.update_positions(renderer)
        panels.append((ax, list(ax.lines), notes))

    def show(marker=None, leader=None, text=None):
        for _ax, lines, notes in panels:
            for index, line in enumerate(lines):
                line.set_visible(index == marker)
            for index, note in enumerate(notes):
                note.set_alpha(1 if index == text else 0)
                if note.arrow_patch is not None:
                    note.arrow_patch.set_visible(index == leader)

    show()
    blank = _rendered(fig)
    height = blank.shape[0]

    def ink(**which):
        show(**which)
        return np.abs(_rendered(fig) - blank).max(axis=2) > 6

    def pixels(mask, ax):  # (x, y up) pixel centres of the ink inside one panel
        rows, columns = np.nonzero(mask)
        box = ax.get_window_extent()
        keep = (columns >= box.x0 - 3) & (columns <= box.x1 + 3)
        return np.stack([columns[keep] + 0.5, height - rows[keep] - 0.5], axis=1)

    count = max(len(notes) for _, _, notes in panels)
    markers = {i: ink(marker=i) for i in range(max(len(lines) for _, lines, _ in panels))}
    leaders = {i: ink(leader=i) for i in range(count)}
    texts = {i: ink(text=i) for i in range(count)}
    show(None)
    half = 1.5 * mpl.rcParams["lines.markersize"] * fig.dpi / 72 / 2  # marks nearer than this share a blob
    found = []
    for ax, lines, notes in panels:
        point = [np.asarray(n.xycoords.transform(n.xy)) for n in notes]
        centre = [np.asarray(line.get_transform().transform((line.get_xdata()[0], line.get_ydata()[0]))) for line in lines]
        mark = {i: pixels(markers[i], ax) for i in range(len(lines))}
        text = {i: pixels(texts[i], ax) for i in range(len(notes))}
        lead = {i: pixels(leaders[i], ax) for i, n in enumerate(notes) if n.arrow_patch is not None}
        pairs, to_text, to_mark = [], [], []
        for i, j in itertools.combinations(lead, 2):
            apart = float(np.hypot(*(point[i] - point[j])))
            cut = MARKER_PX + (apart if apart < 10 else 0.0)  # leaders of one blob are told apart once both left it
            one = lead[i][(np.hypot(*(lead[i] - point[i]).T) > cut) & (np.hypot(*(lead[i] - point[j]).T) > cut)]
            other = lead[j][(np.hypot(*(lead[j] - point[j]).T) > cut) & (np.hypot(*(lead[j] - point[i]).T) > cut)]
            if len(one) and len(other):
                pairs.append((notes[i].get_text(), notes[j].get_text(), _gap(one, other)))
        for i, pixel in lead.items():
            to_text += [(notes[i].get_text(), notes[j].get_text(), _gap(pixel, text[j])) for j in text if j != i]
            outside = pixel[np.hypot(*(pixel - point[i]).T) > MARKER_PX]
            for index, mark_centre in enumerate(centre):
                if len(outside) and np.hypot(*(mark_centre - point[i])) >= half:
                    to_mark.append((notes[i].get_text(), index, _gap(outside, mark[index]) - 1))
        labels = [_gap(text[i], text[j]) for i, j in itertools.combinations(text, 2)]
        found.append({"pairs": pairs, "to_text": to_text, "to_mark": to_mark, "labels": labels, "leaders": len(lead)})
    return found


def worst(found, key):
    return min((entry[-1] for panel in found for entry in panel[key]), default=np.inf)


@pytest.fixture(scope="module", params=["depth", "rank"])
def measured(request):
    return request.param, measure(_figure(request.param))


def test_the_measure_sees_leaders_and_every_kind_of_pair(measured):
    kind, found = measured
    assert sum(panel["leaders"] for panel in found) >= (20 if kind == "depth" else 5)
    assert all(panel["to_text"] for panel in found if panel["leaders"])
    if kind == "depth":  # the stored slide's clusters: pairs of marks that share one blob
        assert all(panel["pairs"] for panel in found)


def test_every_pair_of_leaders_reads_as_two_strokes(measured):
    _kind, found = measured
    assert worst(found, "pairs") >= APART, [sorted(p["pairs"], key=lambda e: e[2])[:3] for p in found]


def test_no_leader_runs_along_another_labels_text(measured):
    _kind, found = measured
    assert worst(found, "to_text") >= TEXT, [sorted(p["to_text"], key=lambda e: e[2])[:3] for p in found]


def test_no_leader_touches_a_mark_that_is_not_its_own(measured):
    _kind, found = measured
    assert worst(found, "to_mark") >= MARK, [sorted(p["to_mark"], key=lambda e: e[2])[:3] for p in found]


def test_labels_stay_apart_from_one_another(measured):
    _kind, found = measured
    assert min(gap for panel in found for gap in panel["labels"]) >= 2.0


def test_the_one_year_pair_and_the_ten_year_panel_of_slide_27_are_clear():
    """The panels the 2g.8 reviewer read: the 1-year pair of 0.05 m2 leaders and the 10-year panel."""
    found = measure(_figure("depth"))
    for panel in (0, 3):
        pairs = found[panel]["pairs"]
        assert pairs
        assert min(gap for *_, gap in pairs) >= APART, (panel, sorted(pairs, key=lambda e: e[2])[:3])


def test_the_same_layout_is_drawn_twice():
    runs = []
    for _ in range(2):
        fig = _figure("depth")
        runs.append([(n.get_text(), n.xyann) for ax in fig.axes for n in ax.texts if isinstance(n, mpl.text.Annotation)])
    assert runs[0] == runs[1]


@pytest.mark.parametrize(
    "values",
    [[1.0] * 6, [0.5] * 6, [1, 1, 0.999, 0.999, 0.999, 0.998]],
    ids=["all one value", "all half", "near ties"],
)
def test_members_tied_in_fidelity_are_still_placed(values):
    rows = {member: [value] * 4 for member, value in zip(COSTS, values, strict=True)}
    fig = runtime.cost_fidelity_figure(COSTS, {"rank agreement": rows}, TARGETS, ylabel="Rank agreement")
    assert len([n for ax in fig.axes for n in ax.texts if isinstance(n, mpl.text.Annotation)]) == 4 * len(COSTS)


@pytest.mark.parametrize("constant", ["_LEADER_APART_PIXELS", "_LEADER_TEXT_PIXELS"])
def test_mutation_a_placement_without_the_rule_is_caught_by_the_ink_measure(monkeypatch, constant):
    """Each rule's constant is set to 0: the stored slide's pair or text contact returns and the measure goes red."""
    monkeypatch.setattr(runtime, constant, 0.0)
    found = measure(_figure("depth"))
    key, bound = ("pairs", APART) if constant == "_LEADER_APART_PIXELS" else ("to_text", TEXT)
    assert worst(found, key) < bound


@pytest.mark.parametrize("seed", [1, 2, 5, 7])
def test_notebook_depth_values_jittered_by_two_percent_are_still_placed(seed):
    """The notebook is rerun on new events, so its depth values move a little; the figure must still be drawn, not refused.

    Each value moves by 2% (and 0.0005 m), the full network stays exactly 0 (it is compared with itself).
    """
    rng = np.random.default_rng(seed)

    def jitter(rows):
        return {
            m: [0.0] * 4 if m == "full" else [max(0.0, v * (1 + rng.normal(0, 0.02)) + rng.normal(0, 0.0005)) for v in vs]
            for m, vs in rows.items()
        }

    fig = runtime.cost_fidelity_figure(
        COSTS, {"median": jitter(MEDIAN), "90th percentile": jitter(P90)}, TARGETS, ylabel=YLABEL["depth"]
    )
    assert len([n for ax in fig.axes for n in ax.texts if isinstance(n, mpl.text.Annotation)]) >= 4 * 10
