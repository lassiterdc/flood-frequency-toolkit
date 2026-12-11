"""Independent reviewer check for chunk 2h.5: the static opening PNG of an attribution player, built from the real role trees.

The legend strip between the three maps and the graph holds four text/graphic bands, top down: the caption, the colour bar,
the bin labels and the "Combined peak flood volume" line. Each must be its own ink band, one 14 px line for text, with a
positive white gap to its neighbours, to the maps above and to the graph frame below. Skipped when the real inputs are absent.
"""

from contextlib import ExitStack
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from fast_track_eda import timelapse as tl

ESTATE = Path("/home/dcl3nd/dev/fft_projects/.claude/worktrees/flood-frequency-toolkit_12-04_1030_fast-track-attribution-and-deck--2h.1")
WEATHER = Path("~/data/fft_observed_boundary_inputs/obs_event_tseries_from_yrs_with_complete_coverage.nc").expanduser()
WINDOWS = Path("~/data/fft_observed_boundary_inputs/event_windows_observed.csv").expanduser()
DORIAN = "year.14_event_type.surge_event_id.1"
PROJECTS = {role: f"norfolk_observed_{role.replace('-', '_')}" for role in tl.ATTRIBUTION_ROLES}
needs_real_inputs = pytest.mark.skipif(
    not (ESTATE.exists() and WEATHER.exists() and WINDOWS.exists()), reason="estate role trees or boundary inputs absent"
)


def _bands(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return [(int(a), int(b) - 1) for a, b in zip(edges[::2], edges[1::2])]


@pytest.fixture(scope="module")
def opening_png():
    from fast_track_eda.bundle import load_bundle
    from fast_track_eda.config import load_config
    from fast_track_eda.figures import load_outline, watershed_mask
    from fast_track_eda.hazard import ProjectGrid
    from fast_track_eda.products import ATTRIBUTION_EVENT_LABELS

    with ExitStack() as stack:
        bundles = {
            role: stack.enter_context(load_bundle(load_config(ESTATE / "projects" / f"{project}.yaml")))
            for role, project in PROJECTS.items()
        }
        receipts = {role: ESTATE / "experiments/fast_track_eda/manifests" / p / "tree_receipt.json" for role, p in PROJECTS.items()}
        combined = bundles["combined"]
        grid = ProjectGrid(combined.events.event_id.to_numpy(), combined.coverage_years, combined.x, combined.y, combined.crs, "")
        reader = tl.AttributionReader(receipts, bundles, watershed_mask(grid, load_outline(ESTATE)[0]))
        boundary = tl.read_boundary_series(WEATHER, WINDOWS, DORIAN)
        series = reader.read(DORIAN, boundary=boundary, frame_step=3)
        player = tl.render_attribution_player(series, boundary=boundary, event_label=ATTRIBUTION_EVENT_LABELS[DORIAN])
    return np.asarray(Image.open(BytesIO(player.png)).convert("RGB")).astype(int), series.frames["pluvial"].shape[1]


@needs_real_inputs
def test_legend_text_lines_are_separate_14px_bands_with_positive_gaps_on_real_dorian(opening_png):
    pixels, map_rows = opening_png
    ink = pixels.sum(axis=2) < 735
    black = pixels.sum(axis=2) < 150
    start = int(np.flatnonzero((np.abs(pixels - 77).sum(axis=2) < 6).mean(axis=1) > 0.3).max()) + 1  # first row below the maps
    assert start >= map_rows
    frame = next(r for r in np.flatnonzero(black[:, 100:-100].mean(axis=1) > 0.9) if r > start + tl.ATTRIBUTION_LEGEND_PX // 2)
    bands = [(a + start, b + start) for a, b in _bands(ink[start : frame + 1, 100:-100].any(axis=1))]
    assert len(bands) == 5, bands  # caption, colour bar, bin labels, combined-peak line, graph frame
    caption, bar, labels, combined, graph = bands
    for text in (caption, combined):
        assert 12 <= text[1] - text[0] + 1 <= 16, text  # one 14 px line with its descenders, not two merged lines
    assert 8 <= labels[1] - labels[0] + 1 <= 16, labels
    gaps = [bands[0][0] - start] + [b[0] - a[1] - 1 for a, b in zip(bands, bands[1:])]
    assert min(gaps) >= 4, (bands, gaps)
    assert not (ink[0].any() or ink[-1].any() or ink[100:, 0].any() or ink[100:, -1].any())
