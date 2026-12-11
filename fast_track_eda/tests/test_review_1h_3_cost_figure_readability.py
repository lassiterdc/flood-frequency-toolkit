import io
import warnings

import numpy as np
import pytest

from fast_track_eda import runtime

# the notebook's own values: costs of the six resolution members and its four targets, with the reasons rank
# agreement gives (resolution.py) and the y label notebook 05 passes
COSTS = {"full": 5.977, "t0p05": 5.531, "t0p1": 5.111, "t0p2": 4.478, "t0p5": 3.861, "t1p0": 3.868}
TARGETS = (1, 2, 5, 10)
RANK = {
    "full": [1.0] * 4,
    "t0p05": [0.95, 0.94, 0.93, 0.9],
    "t0p1": [0.9, 0.88, 0.86, 0.85],
    "t0p2": [0.8, 0.8, 0.79, 0.75],
    "t0p5": [0.7, 0.7, 0.65, 0.6],
    "t1p0": [0.5, 0.5, 0.5, 0.4],
}
DEPTH_YLABEL = "Absolute X-year depth difference to the full network (m)"


@pytest.mark.parametrize(
    "reason", ["constant values: every shared element is tied", "fewer than three shared elements (2)"]
)
def test_a_rank_gap_reason_wider_than_a_panel_is_still_drawn_not_refused(reason):
    rank = {member: list(values) for member, values in RANK.items()}
    gaps = {member: [None] * len(TARGETS) for member in RANK}
    rank["t1p0"][0], gaps["t1p0"][0] = np.nan, reason
    fig = runtime.cost_fidelity_figure(
        COSTS, {"rank agreement": rank}, TARGETS, ylabel="Rank agreement", gaps={"rank agreement": gaps}
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fig.savefig(io.BytesIO())


def test_the_depth_fidelity_y_label_is_not_clipped_by_the_figure_edge():
    depth = {member: [0.02 * index] * len(TARGETS) for index, member in enumerate(COSTS)}
    fig = runtime.cost_fidelity_figure(COSTS, {"median": depth}, TARGETS, ylabel=DEPTH_YLABEL)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for text in fig.texts:
        box = text.get_window_extent(renderer)
        assert box.x0 >= -1 and box.y0 >= -1 and box.x1 <= fig.bbox.x1 + 1 and box.y1 <= fig.bbox.y1 + 1, (
            text.get_text()
        )
