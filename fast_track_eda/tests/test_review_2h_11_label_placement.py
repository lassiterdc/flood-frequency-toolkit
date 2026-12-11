"""2h.11 review: the fidelity figures' point labels are clear of one another, the marks and the leader lines.

The geometry is measured here independently of the placement code: label boxes and leader polylines are read from the
drawn artists with the Agg renderer, leaders are tested segment against box (Liang-Barsky) and segment against segment.
"""

import time

import matplotlib as mpl
import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.transforms import Bbox

from fast_track_eda import runtime

# the clusters of notebook 05's depth-fidelity figure (slide 27): a pair at one cost (x about 3.86), a point at 5.1,
# and pairs near zero at 5.5 and 5.98; values read off the stored figure
COSTS = {"full": 5.977, "t0p05": 5.531, "t0p1": 5.111, "t0p2": 4.478, "t0p5": 3.861, "t1p0": 3.868}
MEDIAN = {
    "full": [0, 0, 0, 0],
    "t0p05": [0.001] * 4,
    "t0p1": [0.002, 0.002, 0.004, 0.002],
    "t0p2": [0.028, 0.024, 0.025, 0.018],
    "t0p5": [0.042, 0.037, 0.040, 0.038],
    "t1p0": [0.046, 0.043, 0.042, 0.038],
}
P90 = {
    "full": [0, 0, 0, 0],
    "t0p05": [0.003, 0.004, 0.004, 0.002],
    "t0p1": [0.029, 0.021, 0.026, 0.024],
    "t0p2": [0.129, 0.131, 0.143, 0.176],
    "t0p5": [0.132, 0.147, 0.168, 0.148],
    "t1p0": [0.158, 0.175, 0.194, 0.167],
}
RANK = {  # printed by notebook 05
    "full": [1.0] * 4,
    "t0p05": [1.0, 1.0, 0.999, 0.999],
    "t0p1": [0.999, 0.998, 0.998, 0.996],
    "t0p2": [0.988, 0.986, 0.985, 0.984],
    "t0p5": [0.98, 0.979, 0.98, 0.982],
    "t1p0": [0.963, 0.964, 0.966, 0.97],
}
TARGETS = (1, 2, 5, 10)
NAMES = ["Full network", "0.05 m²", "0.10 m²", "0.20 m²", "0.50 m²", "1.00 m²"]


def _hits_box(a: Bbox, b: Bbox) -> bool:
    return a.x0 < b.x1 and b.x0 < a.x1 and a.y0 < b.y1 and b.y0 < a.y1


def _segment_in_box(p, q, box: Bbox) -> bool:
    t0, t1 = 0.0, 1.0
    for low, high, start, step in ((box.x0, box.x1, p[0], q[0] - p[0]), (box.y0, box.y1, p[1], q[1] - p[1])):
        if step == 0:
            if not low <= start <= high:
                return False
            continue
        first, second = sorted(((low - start) / step, (high - start) / step))
        t0, t1 = max(t0, first), min(t1, second)
        if t0 > t1:
            return False
    return True


def _turn(a, b, c) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _segments_cross(a, b, c, d) -> bool:
    return _turn(a, b, c) * _turn(a, b, d) < 0 and _turn(c, d, a) * _turn(c, d, b) < 0


def overlaps(fig, ax) -> dict[str, int]:
    """Counts of every kind of contact between the labels, marks, leaders, titles, legend and axes of one panel."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    legend = fig.legends[0].get_window_extent(renderer) if fig.legends else None
    notes = [t for t in ax.texts if isinstance(t, mpl.text.Annotation)]
    titles = [t.get_window_extent(renderer) for t in ax.texts if not isinstance(t, mpl.text.Annotation)]
    axes_box = ax.get_window_extent(renderer)
    half = mpl.rcParams["lines.markersize"] * fig.dpi / 72 / 2
    boxes, paths = [], []
    for note in notes:
        note.update_positions(renderer)
        boxes.append(mpl.text.Text.get_window_extent(note, renderer))
        paths.append(None if note.arrow_patch is None else note.arrow_patch.get_path().vertices.copy())
    points = [
        line.get_transform().transform((line.get_xdata()[0], line.get_ydata()[0]))
        for line in ax.lines
        if len(line.get_xdata()) == 1
    ]
    marks = [Bbox([[x - half, y - half], [x + half, y + half]]) for x, y in points]
    found = dict.fromkeys(
        ("label_label", "label_mark", "label_leader", "leader_leader", "leader_mark", "label_chrome", "outside"), 0
    )
    for i, box in enumerate(boxes):
        found["outside"] += not (
            axes_box.x0 <= box.x0 and box.x1 <= axes_box.x1 and axes_box.y0 <= box.y0 and box.y1 <= axes_box.y1
        )
        found["label_mark"] += sum(_hits_box(box, mark) for mark in marks)
        found["label_chrome"] += sum(_hits_box(box, t) for t in titles) + (legend is not None and _hits_box(box, legend))
        found["label_label"] += sum(_hits_box(box, other) for other in boxes[:i])
    for i, path in enumerate(paths):
        if path is None:
            continue
        pieces = list(zip(path[:-1], path[1:], strict=True))
        found["label_leader"] += sum(
            any(_segment_in_box(p, q, box) for p, q in pieces) for j, box in enumerate(boxes) if j != i
        )
        found["leader_leader"] += sum(
            any(_segments_cross(p, q, c, d) for p, q in pieces for c, d in zip(other[:-1], other[1:], strict=True))
            for other in paths[:i]
            if other is not None
        )
        for mark in marks:  # a mark other than the one the leader starts at
            centre = np.array([(mark.x0 + mark.x1) / 2, (mark.y0 + mark.y1) / 2])
            nearest = min((path[0], path[-1]), key=lambda end: np.hypot(*(end - centre)))
            if np.hypot(*(nearest - centre)) >= 1.5 * half:
                found["leader_mark"] += any(_segment_in_box(p, q, mark) for p, q in pieces)
    return found


def _all_panels(fig) -> dict[str, int]:
    total: dict[str, int] = {}
    for ax in fig.axes:
        for kind, count in overlaps(fig, ax).items():
            total[kind] = total.get(kind, 0) + int(count)
    return total


def test_slide_27_depth_fidelity_has_no_label_overlap_in_any_panel():
    fig = runtime.cost_fidelity_figure(
        COSTS,
        {"median": MEDIAN, "90th percentile": P90},
        TARGETS,
        ylabel="Absolute X-year depth difference to the full network (m)",
    )
    counts = _all_panels(fig)
    assert counts == dict.fromkeys(counts, 0)
    assert len([n for ax in fig.axes for n in ax.texts if isinstance(n, mpl.text.Annotation)]) == 4 * 11


def test_slide_28_rank_agreement_with_and_without_gaps_has_no_label_overlap():
    plain = runtime.cost_fidelity_figure(COSTS, {"rank agreement": RANK}, TARGETS, ylabel="Rank agreement")
    gap = {**RANK, "t0p2": [float("nan"), 0.986, float("nan"), 0.984]}
    gaps = {"rank agreement": {"t0p2": ["fewer than three shared links", None, "fewer than three shared links", None]}}
    gapped = runtime.cost_fidelity_figure(COSTS, {"rank agreement": gap}, TARGETS, ylabel="Rank agreement", gaps=gaps)
    for fig in (plain, gapped):
        counts = _all_panels(fig)
        assert counts == dict.fromkeys(counts, 0)


def _random_panel(seed: int, count: int, clustered: bool):
    rng = np.random.default_rng(seed)
    fig = Figure(figsize=(2.5, 5.2))
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    ax.set_xlim(3.7, 6.1)
    ax.set_ylim(-0.01, 0.21)
    if clustered:
        centres = rng.uniform([3.8, 0], [6, 0.2], size=(3, 2))
        points = centres[rng.integers(0, 3, count)] + rng.normal(0, [0.05, 0.004], size=(count, 2))
    else:
        points = rng.uniform([3.8, 0], [6, 0.2], size=(count, 2))
    labels = []
    for index, (x, y) in enumerate(points):
        ax.plot(x, y, "o", color="0.2", linestyle="")
        text = NAMES[index % 6] + (str(index // 6) if index >= 6 else "")
        labels.append(runtime._Label(text, (float(x), float(y)), ax.transData, "0.2"))
    fig.canvas.draw()
    return fig, ax, labels


FUZZ_CASES = [(seed, count, clustered) for clustered in (False, True) for count in (5, 8, 11, 15) for seed in range(6)]


def _place(seed, count, clustered):
    fig, ax, labels = _random_panel(seed, count, clustered)
    started = time.process_time()
    try:
        runtime._place_labels(fig, ax, labels)
    except ValueError:  # an honest refusal is allowed; a silent overlap is not
        return fig, ax, time.process_time() - started, False
    return fig, ax, time.process_time() - started, True


def test_random_label_sets_are_placed_clear_or_refused_in_bounded_time():
    placed = 0
    for seed, count, clustered in FUZZ_CASES:
        fig, ax, spent, ok = _place(seed, count, clustered)
        assert spent < 60, (seed, count, clustered, spent)
        if ok:
            placed += 1
            found = overlaps(fig, ax)
            for kind in ("label_label", "label_mark", "label_leader", "outside"):
                assert found[kind] == 0, (seed, count, clustered, kind)
    assert placed > len(FUZZ_CASES) // 2  # refusal is the exception, not the way out


def test_random_label_sets_have_no_crossing_leaders_when_placed():
    crossings = {}
    for seed, count, clustered in FUZZ_CASES:
        fig, ax, _spent, ok = _place(seed, count, clustered)
        if ok:
            found = overlaps(fig, ax)
            if found["leader_leader"] + found["leader_mark"]:
                crossings[seed, count, clustered] = found["leader_leader"] + found["leader_mark"]
    assert not crossings


def test_the_same_labels_get_the_same_places_in_two_draws():
    runs = []
    for _ in range(2):
        fig, ax, _spent, ok = _place(4, 15, False)
        runs.append([(n.get_text(), n.xyann) for n in ax.texts if isinstance(n, mpl.text.Annotation)])
    assert ok
    assert runs[0] == runs[1]


@pytest.mark.parametrize("kind", ["median", "90th percentile"])
def test_marks_stay_at_the_data_and_the_text_keeps_one_size(kind):
    values = MEDIAN if kind == "median" else P90
    fig = runtime.cost_fidelity_figure(COSTS, {kind: values}, TARGETS, ylabel="Depth difference")
    sizes = {n.get_fontsize() for ax in fig.axes for n in ax.texts if isinstance(n, mpl.text.Annotation)}
    assert len(sizes) == 1
    for index, ax in enumerate(fig.axes):
        drawn = sorted((line.get_xdata()[0], line.get_ydata()[0]) for line in ax.lines if len(line.get_xdata()) == 1)
        assert drawn == pytest.approx(sorted((COSTS[m], values[m][index]) for m in COSTS))
