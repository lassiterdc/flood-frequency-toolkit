"""AC-C39-1: the computational-cost module (DR-63 to DR-69) on fixture records worked by hand."""

import hashlib
import io
import json
import warnings

import matplotlib as mpl
import numpy as np
import pandas as pd
import pytest
import zarr
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from fast_track_eda import runtime
from fast_track_eda.figures import FIGURE_STYLE
from fast_track_eda.resolution import RankAgreement
from fast_track_eda.runtime import (
    check_cost_notebook,
    check_manifest,
    parse_prepare_log,
    parse_walltime,
    prepare_table,
    runtime_notebook_products,
    runtime_table,
    triton_split,
)

EVENTS = (
    "year.0_event_type.rain_event_id.1",
    "year.2_event_type.compound_event_id.1",
    "year.5_event_type.surge_event_id.2",
)
MEMBERS = ("full", "t1p0")
ALLOCATIONS = {
    "four_model": {
        "prepare": {"tasks": 1, "cpus_per_task": 1},
        "swmm": {"tasks": 1, "cpus_per_task": 2},
        "triton": {"tasks": 4, "cpus_per_task": 2},
        "tritonloose": {"tasks": 4, "cpus_per_task": 2},
        "tritonswmm": {"tasks": 4, "cpus_per_task": 2},
    },
    "resolution": {
        "prepare": {"tasks": 1, "cpus_per_task": 1},
        "swmm": {"tasks": 4, "cpus_per_task": 2},
        "tritonswmm": {"tasks": 4, "cpus_per_task": 2},
    },
}
BASE_WALL = {"swmm": 3000.0, "triton": 1800.0, "tritonloose": 1500.0, "tritonswmm": 2100.0}


def write_walltime(path, wall_s, queue_s=188.0, **attempt):
    record = {"attempt": 0, "wall_s": wall_s, "completed": True, "slurm_jobid": "1", "slurm_step_id": "0"} | attempt
    path.write_text(
        json.dumps({"slurm_jobid": "1", "queue_s": queue_s}) + "\n" + json.dumps(record) + "\n", encoding="utf-8"
    )
    return path


def write_prepare(path, start="03:12:09,599", end="04:08:33,683", *, runs=0, cached=False):
    """A preparation log; ``runs`` SWMM sources ran in it (each printing SWMM's end-of-run line) or it was cached."""
    sources = "".join("... SWMM Version 5.2.4\n... Run Complete\n" for _ in range(runs))
    note = "[Analysis] scenario 12 already successfully created\n" if cached else ""
    path.write_text(
        "2026-12-03 03:12:07,554 [INFO] Current SLURM job ID: 23830757\n"
        f"2026-12-03 {start} [INFO] Preparing scenario 12\n"
        f"{note}{sources}"
        f"2026-12-03 {end} [INFO] Scenario 12 prepared successfully\n",
        encoding="utf-8",
    )
    return path


def write_manifest(root):
    files = sorted(
        path for path in root.rglob("*") if path.is_file() and path.name not in ("MANIFEST.json", "allocations.json")
    )
    rows = [
        {
            "path": path.relative_to(root).as_posix(),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "bytes": path.stat().st_size,
        }
        for path in files
    ]
    (root / "MANIFEST.json").write_text(json.dumps({"files": rows}), encoding="utf-8")


def build_root(tmp_path, *, events=EVENTS, drop=None, members=MEMBERS, stages=None):
    """Both campaigns' records for the events: wall = base + 10 x event position, one member pair per resolution."""
    root = tmp_path / "runtime"
    (root / "allocations.json").parent.mkdir(parents=True)
    (root / "allocations.json").write_text(json.dumps(ALLOCATIONS), encoding="utf-8")
    for campaign in runtime.CAMPAIGNS:
        for kind in runtime.KINDS:
            (root / campaign / kind).mkdir(parents=True)
    for position, event in enumerate(events):
        for model in runtime.MODEL_CONFIGURATIONS["four_model"]:
            if drop != ("four_model", model, event):
                write_walltime(
                    root / "four_model/walltime" / f"model_{model}_evt-{event}.jsonl",
                    BASE_WALL[model] + 10 * position,
                )
        runs, cached = stages[position] if stages else (0, False)  # per event: (SWMM sources run, cached) in four-model
        write_prepare(root / "four_model/prepare" / f"prepare_evt-{event}.log", runs=runs, cached=cached)
        for scale, member in enumerate(members, start=1):
            for model in runtime.MODEL_CONFIGURATIONS["resolution"]:
                name = f"model_{model}_member_{member}_evt-{event}.jsonl"
                write_walltime(root / "resolution/walltime" / name, BASE_WALL[model] / scale + 10 * position)
            flat = event.replace(".", "_")
            write_prepare(
                root / "resolution/prepare" / f"prepare_member_{member}_evt_{flat}.log", runs=1 if stages else 0
            )
    write_manifest(root)
    return root


@pytest.fixture
def root(tmp_path):
    return build_root(tmp_path)


def test_c39_parse_walltime_values_and_refusals(tmp_path):
    name = "model_swmm_evt-year.0_event_type.rain_event_id.1.jsonl"
    record = parse_walltime(write_walltime(tmp_path / name, 3491.545576095581, queue_s=188.0))
    assert (record.model, record.member, record.event_id) == ("swmm", "", EVENTS[0])
    assert record.wall_s == pytest.approx(3491.545576)
    assert record.queue_s == 188.0
    member = parse_walltime(write_walltime(tmp_path / f"model_tritonswmm_member_t0p05_evt-{EVENTS[1]}.jsonl", 5.0))
    assert (member.member, member.event_id) == ("t0p05", EVENTS[1])
    good = (tmp_path / name).read_text(encoding="utf-8").splitlines()
    for label, text, message in (
        ("two attempt lines", "\n".join([*good, good[1]]), "exactly one attempt line, found 2"),
        ("an incomplete attempt", good[0] + "\n" + good[1].replace("true", "false"), "completed true"),
        ("a later attempt", good[0] + "\n" + good[1].replace('"attempt": 0', '"attempt": 1'), "attempt 0"),
        ("no queue line", good[1], "exactly one queue_s line, found 0"),
        ("an unknown line", "\n".join([*good, '{"note": 1}']), "neither queue_s nor an attempt"),
    ):
        bad = tmp_path / f"bad_{label.replace(' ', '_')}" / name
        bad.parent.mkdir()
        bad.write_text(text + "\n", encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            parse_walltime(bad)


def test_c39_parse_prepare_log_span_and_refusal(tmp_path):
    four = parse_prepare_log(write_prepare(tmp_path / f"prepare_evt-{EVENTS[0]}.log"))
    assert four.prepare_s == pytest.approx(3384.084)  # 03:12:09,599 to 04:08:33,683
    assert (four.member, four.event_id) == ("", EVENTS[0])
    flat = EVENTS[1].replace(".", "_")
    member = parse_prepare_log(write_prepare(tmp_path / f"prepare_member_t0p5_evt_{flat}.log"))
    assert (member.member, member.event_id) == ("t0p5", EVENTS[1])
    no_success = tmp_path / f"prepare_evt-{EVENTS[2]}.log"
    no_success.write_text("2026-12-03 03:12:09,599 [INFO] Preparing scenario 12\n", encoding="utf-8")
    with pytest.raises(ValueError, match="exactly one 'prepared successfully' line, found 0"):
        parse_prepare_log(no_success)
    reversed_log = write_prepare(
        tmp_path / "prepare_evt-year.9_event_type.rain_event_id.9.log", "04:00:00,000", "03:00:00,000"
    )
    with pytest.raises(ValueError, match="comes before"):
        parse_prepare_log(reversed_log)


def test_c39_runtime_table_core_hours_and_event_coverage(root, tmp_path):
    table = runtime_table(root, EVENTS)
    four = table[(table["campaign"] == "four_model") & (table["configuration"] == "tritonswmm")]
    assert len(table) == (4 + 2 * len(MEMBERS)) * len(EVENTS)
    np.testing.assert_allclose(four["wall_s"], [2100.0, 2110.0, 2120.0])
    np.testing.assert_allclose(four["core_hours"], four["wall_s"] * 8 / 3600)  # a 4 x 2 job
    alone = table[(table["campaign"] == "four_model") & (table["configuration"] == "swmm")]
    np.testing.assert_allclose(alone["core_hours"], alone["wall_s"] * 2 / 3600)  # a 1 x 2 job
    assert set(table["queue_s"]) == {188.0}  # kept, never part of core_hours
    prepare = prepare_table(root, EVENTS)
    np.testing.assert_allclose(prepare["prepare_s"], 3384.084)
    np.testing.assert_allclose(prepare["core_hours"], prepare["prepare_s"] / 3600)  # 1 x 1
    assert len(prepare) == len(EVENTS) * (1 + len(MEMBERS))
    missing = build_root(tmp_path / "missing", drop=("four_model", "triton", EVENTS[1]))
    with pytest.raises(ValueError, match=rf"TRITON.*|triton.*event '{EVENTS[1]}' is missing"):
        runtime_table(missing, EVENTS)
    with pytest.raises(ValueError, match="is not in the expected events"):
        runtime_table(root, EVENTS[:2])
    (root / "four_model/prepare" / f"prepare_evt-{EVENTS[2]}.log").unlink()
    with pytest.raises(ValueError, match=f"event '{EVENTS[2]}' is missing"):
        prepare_table(root, EVENTS)


def test_c39_check_manifest_refuses_changed_missing_extra(root):
    assert len(check_manifest(root)["files"]) > 0
    changed = root / "four_model/walltime" / f"model_swmm_evt-{EVENTS[0]}.jsonl"
    original = changed.read_text(encoding="utf-8")
    changed.write_text(original.replace("3000.0", "3000.5"), encoding="utf-8")
    with pytest.raises(ValueError, match=f"{changed.name}: changed"):
        check_manifest(root)
    changed.write_text(original, encoding="utf-8")
    check_manifest(root)
    removed = root / "resolution/prepare" / f"prepare_member_full_evt_{EVENTS[0].replace('.', '_')}.log"
    text = removed.read_text(encoding="utf-8")
    removed.unlink()
    with pytest.raises(ValueError, match=f"{removed.name}: missing"):
        check_manifest(root)
    removed.write_text(text, encoding="utf-8")
    extra = write_walltime(
        root / "resolution/walltime" / "model_swmm_member_t0p5_evt-year.9_event_type.rain_event_id.9.jsonl", 1.0
    )
    with pytest.raises(ValueError, match=f"{extra.name}: extra"):
        check_manifest(root)


def build_split_tree(path, events, total, coupling, family="tritonswmm"):
    root = zarr.open_group(str(path), mode="w", zarr_format=2)
    group = root.require_group(f"{family}/performance/summary")
    for name, values in (
        ("event_id", np.array(events)),
        ("Total_coherent", np.array(total)),
        ("SWMM_coherent", np.array(coupling)),
    ):
        array = group.create_array(name, shape=values.shape, dtype=values.dtype)
        array[...] = values
    return path


def test_c39_triton_split_sums_and_refuses_short_wall(tmp_path):
    tree = build_split_tree(tmp_path / "tree.zarr", EVENTS, [2000.0, 2050.0, 2100.0], [800.0, 820.0, 840.0])
    wall = {EVENTS[0]: 2034.0, EVENTS[1]: 2084.0, EVENTS[2]: 2140.0}
    split = triton_split(tree, "tritonswmm", wall)
    np.testing.assert_allclose(split["swmm_coupling"], [800.0, 820.0, 840.0])
    np.testing.assert_allclose(split["rest_of_triton"], [1200.0, 1230.0, 1260.0])
    np.testing.assert_allclose(split["outside_timers"], [34.0, 34.0, 40.0])
    np.testing.assert_allclose(split[list(runtime.SPLIT_PARTS)].sum(axis=1), [wall[e] for e in split["event_id"]])
    with pytest.raises(ValueError, match=f"event '{EVENTS[1]}': outside_timers is negative"):
        triton_split(tree, "tritonswmm", wall | {EVENTS[1]: 2049.0})
    with pytest.raises(ValueError, match="rest_of_triton is negative"):
        triton_split(
            build_split_tree(tmp_path / "bad.zarr", EVENTS, [2000.0, 2050.0, 2100.0], [800.0, 2100.0, 840.0]),
            "tritonswmm",
            wall,
        )
    with pytest.raises(ValueError, match="differ from the measured jobs"):
        triton_split(tree, "tritonswmm", {EVENTS[0]: 2034.0})


def bars(fig):
    return list(fig.axes[0].patches)


def test_c39_no_bound_stacked_on_or_added_to_job_total(root):
    table, prepare = runtime_table(root, EVENTS), prepare_table(root, EVENTS)
    for view, column, divisor in (("wall", "wall_s", 3600.0), ("core", "core_hours", 1.0)):
        fig = runtime.accumulated_cost_figure(table, prepare, view=view)
        patches = bars(fig)
        jobs = [patch for patch in patches if not patch.get_hatch()]
        bounds = [patch for patch in patches if patch.get_hatch()]
        totals = sorted(table.groupby(runtime._GROUP)[column].sum() / divisor)
        assert sorted(patch.get_width() for patch in jobs) == pytest.approx(totals)  # a total holds jobs only
        assert len(bounds) == 2  # one mark per campaign
        for bound in bounds:
            assert bound.get_x() == 0 and bound.get_facecolor()[3] == 0  # its own outlined mark, never stacked on a bar
            assert all(abs(bound.get_y() - patch.get_y()) > 1e-9 for patch in jobs)  # beside the job marks
        labels = [label.get_text() for label in fig.axes[0].get_yticklabels()]
        assert sum("Observed last-attempt span" in label for label in labels) == 2
    wall_bound = runtime.prepare_bound(prepare, "four_model")
    assert wall_bound["median_s"] == pytest.approx(3384.084)
    assert wall_bound["total_s"] == pytest.approx(3384.084 * len(EVENTS))
    assert wall_bound["allocation"] == "requested 1 x 1 cores"


def test_c39_all_configuration_views_label_campaign_and_allocation_no_pooled_statistic(root):
    table = runtime_table(root, EVENTS)
    fig = runtime.all_configurations_figure(table, view="core")
    labels = [label.get_text() for label in fig.axes[0].get_yticklabels()]
    n_groups = len(table.groupby(runtime._GROUP))
    assert n_groups == 4 + 2 * len(MEMBERS) and len(labels) == n_groups  # SWMM alone of both campaigns included
    assert "SWMM, four-model campaign, requested 1 x 2 cores" in labels
    assert "SWMM, resolution campaign, 1.00 m², requested 4 x 2 cores" in labels
    assert all("campaign" in label and " x " in label for label in labels)
    assert "minimum element area for pruning" in fig.get_supxlabel()
    statistics = runtime.group_statistics(table, "core_hours")
    assert list(statistics) == labels
    for key, rows in table.groupby(runtime._GROUP):
        spread = statistics[runtime.group_label(table, *key)]
        assert spread.median == pytest.approx(rows["core_hours"].median())  # each group's own median
        assert spread.total == pytest.approx(rows["core_hours"].sum())
    drawn = [line.get_xdata()[0] for line in fig.axes[0].lines if line.get_marker() not in (None, "None", "")]
    assert sorted(drawn) == pytest.approx(
        sorted(s.median for s in statistics.values())
    )  # one mark per group, no pooled one
    for view in ("wall", "core"):
        runtime.per_event_cost_figure(table, campaign="four_model", view=view)
        runtime.per_event_cost_figure(table, campaign="resolution", view=view)


def test_speedup_is_the_per_event_ratio_to_the_full_member(root):
    table = runtime_table(root, EVENTS)
    speedups = runtime.speedup_table(table)
    swmm = speedups[(speedups["configuration"] == "swmm") & (speedups["member"] == "t1p0")].sort_values("event_id")
    full = [3000.0, 3010.0, 3020.0]
    member = [3000.0 / 2 + 0.0, 3000.0 / 2 + 10.0, 3000.0 / 2 + 20.0]
    np.testing.assert_allclose(swmm["speedup"], np.array(full) / np.array(member))
    assert set(speedups[speedups["member"] == "full"]["speedup"]) == {1.0}
    runtime.speedup_figure(speedups).canvas.draw()


def test_fidelity_terms_from_arrays_and_gaps():
    reference = np.zeros((2, 2, 3))
    member = np.zeros((2, 2, 3))
    reference[0, 0] = [0.5, 0.5, 0.5]
    member[0, 0] = [0.5, 0.8, 0.1]  # differences 0, 0.3, 0.4 at cells where either depth reaches 0.3
    member[0, 1, 2] = 0.9  # reaches the threshold but lies outside the study area
    inside = np.ones((2, 3), dtype=bool)
    inside[1, 2] = False  # a cell outside the study area never counts
    result = runtime.depth_fidelity(member, reference, inside, 0.3)
    assert result.cells.tolist() == [3, 0]
    assert result.median[0] == pytest.approx(0.3) and np.isnan(result.median[1])
    assert result.p90[0] == pytest.approx(np.percentile([0.0, 0.3, 0.4], 90))
    rho, reasons = runtime.bottleneck_fidelity([RankAgreement(0.8, 10), RankAgreement(None, 2, "fewer than three")])
    assert rho[0] == 0.8 and np.isnan(rho[1]) and reasons == [None, "fewer than three"]
    fig = runtime.cost_fidelity_figure(
        {"full": 1.0, "t1p0": 0.4},
        {"rank agreement": {"full": [1.0, 1.0], "t1p0": [0.8, np.nan]}},
        (1, 2),
        ylabel="Rank agreement",
        gaps={"rank agreement": {"t1p0": [None, "fewer than three"]}},
    )
    fig.canvas.draw()
    assert any("fewer than three" in text.get_text() for text in fig.texts)  # the reason is in the notes


# the clusters of notebook 05's depth-fidelity figure (six resolution members; median and 90th percentile of the
# absolute depth difference at four return periods): a pair at one cost, a point at 5.1, and pairs near zero
NOTEBOOK_COSTS = {"full": 5.977, "t0p05": 5.531, "t0p1": 5.111, "t0p2": 4.478, "t0p5": 3.861, "t1p0": 3.868}
NOTEBOOK_MEDIAN = {
    "full": [0, 0, 0, 0],
    "t0p05": [0.001, 0.001, 0.001, 0.001],
    "t0p1": [0.002, 0.002, 0.004, 0.002],
    "t0p2": [0.028, 0.024, 0.025, 0.018],
    "t0p5": [0.042, 0.037, 0.040, 0.038],
    "t1p0": [0.046, 0.043, 0.042, 0.038],
}
NOTEBOOK_P90 = {
    "full": [0, 0, 0, 0],
    "t0p05": [0.003, 0.004, 0.004, 0.002],
    "t0p1": [0.029, 0.021, 0.026, 0.024],
    "t0p2": [0.129, 0.131, 0.143, 0.176],
    "t0p5": [0.132, 0.147, 0.168, 0.148],
    "t1p0": [0.158, 0.175, 0.194, 0.167],
}
NOTEBOOK_RANK = {  # printed by notebook 05
    "full": [1.0] * 4,
    "t0p05": [1.0, 1.0, 0.999, 0.999],
    "t0p1": [0.999, 0.998, 0.998, 0.996],
    "t0p2": [0.988, 0.986, 0.985, 0.984],
    "t0p5": [0.98, 0.979, 0.98, 0.982],
    "t1p0": [0.963, 0.964, 0.966, 0.97],
}


def _label_geometry(fig, ax):
    """Pixel extents of an axes' point labels, their leader lines as polylines, and its marks, measured as drawn."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    labels = [note for note in ax.texts if isinstance(note, mpl.text.Annotation)]
    boxes, leaders = [], []
    for note in labels:
        note.update_positions(renderer)
        boxes.append(mpl.text.Text.get_window_extent(note, renderer))
        patch = note.arrow_patch
        leaders.append(None if patch is None else patch.get_path().vertices.copy())
    points = []
    for line in ax.lines:
        if len(line.get_xdata()) == 1:
            points.append(line.get_transform().transform((line.get_xdata()[0], line.get_ydata()[0])))
    return labels, boxes, leaders, np.array(points), line_markersize_pixels(fig)


def line_markersize_pixels(fig):
    return mpl.rcParams["lines.markersize"] * fig.dpi / 72


def _on_polyline(vertices, step=1.0):
    """Points along a polyline at most ``step`` pixels apart."""
    pieces = [
        a + (b - a) * np.linspace(0, 1, max(int(np.hypot(*(b - a)) / step), 1) + 1)[:, None]
        for a, b in zip(vertices[:-1], vertices[1:], strict=True)
    ]
    return np.concatenate(pieces)


def _orient(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def assert_fidelity_labels_clear(fig):
    """In every panel: no label touches another label, a mark, a leader line (its own excepted), the panel title or
    the legend, and every label lies inside its axes; measured with the Agg renderer's text extents."""
    renderer = fig.canvas.get_renderer()
    fig.canvas.draw()
    legend = fig.legends[0].get_window_extent(renderer)
    for ax in fig.axes:
        labels, boxes, leaders, points, mark = _label_geometry(fig, ax)
        axes_box = ax.get_window_extent(renderer)
        titles = [t.get_window_extent(renderer) for t in ax.texts if "year" in t.get_text()]
        assert labels and len(titles) == 1
        half = mark / 2
        marks = [mpl.transforms.Bbox([[x - half, y - half], [x + half, y + half]]) for x, y in points]
        for i, box in enumerate(boxes):
            text = labels[i].get_text()
            assert axes_box.x0 <= box.x0 and box.x1 <= axes_box.x1, text
            assert axes_box.y0 <= box.y0 and box.y1 <= axes_box.y1, text
            assert not box.overlaps(titles[0]) and not box.overlaps(legend), text
            assert not any(box.overlaps(m) for m in marks), f"{text} covers a mark"
            assert not any(box.overlaps(other) for other in boxes[:i]), f"{text} overlaps a label"
        for i, line in enumerate(leaders):
            if line is None:
                continue
            walk = _on_polyline(line)
            # the end of the line that is at its point: the end nearer to a mark
            ends = [line[0], line[-1]]
            at_point = min(ends, key=lambda end: np.hypot(*(points - end).T).min())
            for j, box in enumerate(boxes):
                if j != i:
                    assert not any(box.x0 <= x <= box.x1 and box.y0 <= y <= box.y1 for x, y in walk), (
                        f"leader of {labels[i].get_text()} crosses {labels[j].get_text()}"
                    )
            for x, y in points:
                if np.hypot(x - at_point[0], y - at_point[1]) > mark * 1.5:  # a mark other than the leader's own
                    away = walk[np.hypot(walk[:, 0] - at_point[0], walk[:, 1] - at_point[1]) > half + 1.5]
                    near = _distance_to_box(away, np.array([x, y]), half).min() if len(away) else np.inf
                    assert near >= LEADER_CLEAR_PIXELS, f"leader of {labels[i].get_text()} runs by a mark"
            for k in range(i):
                other = leaders[k]
                if other is None:
                    continue
                for a, b in zip(line[:-1], line[1:], strict=True):
                    for c, d in zip(other[:-1], other[1:], strict=True):
                        assert not (
                            _orient(a, b, c) * _orient(a, b, d) < 0 and _orient(c, d, a) * _orient(c, d, b) < 0
                        ), f"leader of {labels[i].get_text()} crosses the leader of {labels[k].get_text()}"


def test_notebook_depth_fidelity_labels_are_clear_of_each_other_the_marks_and_the_leaders():
    fig = runtime.cost_fidelity_figure(
        NOTEBOOK_COSTS,
        {"median": NOTEBOOK_MEDIAN, "90th percentile": NOTEBOOK_P90},
        (1, 2, 5, 10),
        ylabel="Absolute X-year depth difference to the full network (m)",
    )
    assert_fidelity_labels_clear(fig)
    for ax in fig.axes:  # the marks stay at the data
        drawn = sorted(line.get_xdata()[0] for line in ax.lines if len(line.get_xdata()) == 1)
        assert drawn == pytest.approx(sorted(cost for cost in NOTEBOOK_COSTS.values() for _ in range(2)))


def test_the_label_placement_is_the_same_on_every_draw():
    args = (NOTEBOOK_COSTS, {"median": NOTEBOOK_MEDIAN, "90th percentile": NOTEBOOK_P90}, (1, 2, 5, 10))
    placements = []
    for _ in range(2):
        fig = runtime.cost_fidelity_figure(*args, ylabel="Depth difference")
        placements.append([(n.get_text(), n.xyann) for ax in fig.axes for n in ax.texts if hasattr(n, "xyann")])
    assert placements[0] == placements[1]


LEADER_CLEAR_PIXELS = 2  # the developer's bar: no leader line closer than this to a mark that is not its own


def _marker_half(marker, size_points, edge_points, dpi):
    """The half width and height in pixels of a drawn marker: its path at its size, and half its edge."""
    style = mpl.markers.MarkerStyle(marker)
    extent = style.get_path().transformed(style.get_transform()).get_extents()
    return np.maximum(np.abs(extent.p0), np.abs(extent.p1)) * size_points * dpi / 72 + edge_points * dpi / 72 / 2


def _distance_to_box(samples, centre, half):
    outside = np.maximum(np.abs(samples - centre) - half, 0.0)
    return np.hypot(outside[:, 0], outside[:, 1])


def _leader_clearances(fig, ax):
    """(label, pixels) for each leader of ``ax``: its distance from every mark that is not its own, measured on the
    drawn leader line against the drawn markers. A mark within the module's 1.5 half-widths of the leader's own point
    shares its blob and is left out, and so is the stretch of the leader that is still inside the own marker."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    marks = [
        (
            line.get_transform().transform(line.get_xydata())[0],
            _marker_half(line.get_marker(), line.get_markersize(), line.get_markeredgewidth(), fig.dpi),
        )
        for line in ax.lines
        if len(line.get_xdata()) == 1
    ]
    nominal = mpl.rcParams["lines.markersize"] * fig.dpi / 72 / 2
    found = []
    for note in ax.texts:
        if not isinstance(note, mpl.text.Annotation) or note.arrow_patch is None:
            continue
        note.update_positions(renderer)
        point = note.xycoords.transform(note.xy)
        walk = _on_polyline(note.arrow_patch.get_path().vertices, 0.5)
        own = max((half.max() for centre, half in marks if np.abs(centre - point).max() < 0.5), default=0.0)
        walk = walk[np.hypot(*(walk - point).T) > own + 1.0]
        for centre, half in marks:
            if np.hypot(*(centre - point)) >= 1.5 * nominal and len(walk):
                found.append((note.get_text(), _distance_to_box(walk, centre, half).min()))
    return found


def _rendered(fig):
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba())[..., :3].astype(int)


def _rendered_leader_gaps(fig):
    """The empty pixels between each leader's rendered pixels and each other mark's, read off the rendered figure.

    Every marker is drawn alone and every leader is drawn alone, each against the blank panel; a pixel is ink where it
    differs from that, so nothing is inferred from the layout code. A mark within the module's 1.5 half-widths of the
    leader's own point is its blob and is left out, as are the leader's pixels beside its own marker.
    """
    panels = [(ax, list(ax.lines), [n for n in ax.texts if isinstance(n, mpl.text.Annotation)]) for ax in fig.axes]

    def show(marks, leaders):
        for _ax, lines, notes in panels:
            for index, line in enumerate(lines):
                line.set_visible(index in marks)
            for index, note in enumerate(notes):
                note.set_alpha(0)  # the text; the leader is the arrow patch
                if note.arrow_patch is not None:
                    note.arrow_patch.set_visible(index in leaders)

    def ink(blank):
        return np.argwhere(np.abs(_rendered(fig) - blank).max(axis=2) > 6)

    show((), ())
    blank = _rendered(fig)
    height = blank.shape[0]
    marker_ink = {}
    for index in range(max(len(lines) for _, lines, _ in panels)):
        show({index}, ())
        pixels = ink(blank)
        for ax, lines, _ in panels:
            if index < len(lines):
                marker_ink[ax, index] = pixels
    nominal = mpl.rcParams["lines.markersize"] * fig.dpi / 72 / 2
    gaps = []
    for index in range(max(len(notes) for _, _, notes in panels)):
        show((), {index})
        pixels = ink(blank)
        for ax, lines, notes in panels:
            if index >= len(notes) or notes[index].arrow_patch is None:
                continue
            box = ax.get_window_extent()
            on_panel = (pixels[:, 1] >= box.x0 - 3) & (pixels[:, 1] <= box.x1 + 3)
            leader = pixels[on_panel & (pixels[:, 0] >= height - box.y1 - 3) & (pixels[:, 0] <= height - box.y0 + 3)]
            point = notes[index].xycoords.transform(notes[index].xy)
            centres = [line.get_transform().transform(line.get_xydata())[0] for line in lines]
            beside_own = [marker_ink[ax, j] for j, c in enumerate(centres) if np.abs(c - point).max() < 0.5]
            for own in beside_own:
                near = np.hypot(leader[:, None, 0] - own[None, :, 0], leader[:, None, 1] - own[None, :, 1]).min(axis=1)
                leader = leader[near > 1.5]
            for j, centre in enumerate(centres):
                if len(leader) and np.hypot(*(centre - point)) >= 1.5 * nominal:
                    other = marker_ink[ax, j]
                    near = np.hypot(leader[:, None, 0] - other[None, :, 0], leader[:, None, 1] - other[None, :, 1])
                    gaps.append((notes[index].get_text(), near.min() - 1))
    return gaps


@pytest.mark.parametrize(
    ("kind", "fidelity"),
    [
        ("depth", {"median": NOTEBOOK_MEDIAN, "90th percentile": NOTEBOOK_P90}),
        ("rank", {"rank agreement": NOTEBOOK_RANK}),
    ],
)
def test_leaders_keep_two_clear_pixels_from_every_other_mark_on_the_rendered_figure(kind, fidelity):
    """Slide 27 stored a leader that ran along the edge of another point's square with no clear pixel (2h.15 F-1)."""
    fig = runtime.cost_fidelity_figure(NOTEBOOK_COSTS, fidelity, (1, 2, 5, 10), ylabel="Fidelity")
    gaps = _rendered_leader_gaps(fig)
    assert gaps  # the leaders and marks were found, so the bound below is about something
    assert min(gap for _, gap in gaps) >= LEADER_CLEAR_PIXELS, sorted(gaps, key=lambda g: g[1])[:3]


LEADER_APART_PIXELS = 4  # the bar: two leader lines are at least this far apart (centre to centre) outside a shared blob
LEADER_TEXT_PIXELS = 4  # and every leader is at least this far from any other label's text


def _leader_notes(ax):
    return [note for note in ax.texts if isinstance(note, mpl.text.Annotation) and note.arrow_patch is not None]


def _blob_cut(fig, ax, point_a, point_b):
    """The pixels out from each of two label points inside which their leaders may converge: they start in one blob
    (marks within 1.5 half-sizes), so are measured from where both leave the marks; 0 where the points share no blob."""
    halves = {}
    for line in ax.lines:
        if len(line.get_xdata()) == 1:
            centre = line.get_transform().transform((line.get_xdata()[0], line.get_ydata()[0]))
            half = _marker_half(line.get_marker(), line.get_markersize(), line.get_markeredgewidth(), fig.dpi).max()
            for point in (point_a, point_b):
                if np.abs(centre - point).max() < 0.5:
                    halves[tuple(point)] = max(halves.get(tuple(point), 0.0), half)
    apart = float(np.hypot(*(point_a - point_b)))
    reach = max(halves.values())
    stroke = 0.5 + 0.8 * fig.dpi / 72 / 2  # the pixels a 0.8 pt leader shades beyond its centre line
    return apart + reach + stroke if apart < max(1.5 * reach, LEADER_APART_PIXELS) else 0.0


def drawn_leader_separations(fig):
    """(panel, label, label, pixels) for each pair of leaders in a panel: the least distance between their drawn centre
    lines, measured outside the blob their points share (all of it where they share none)."""
    from scipy.spatial.distance import cdist

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    found = []
    for panel, ax in enumerate(fig.axes):
        notes = _leader_notes(ax)
        walks, points = [], []
        for note in notes:
            note.update_positions(renderer)
            walks.append(_on_polyline(note.arrow_patch.get_path().vertices, 0.25))
            points.append(np.asarray(note.xycoords.transform(note.xy)))
        for i in range(len(notes)):
            for j in range(i):
                cut = _blob_cut(fig, ax, points[i], points[j])
                one = walks[i][np.hypot(*(walks[i] - points[i]).T) > cut]
                other = walks[j][np.hypot(*(walks[j] - points[j]).T) > cut]
                if len(one) and len(other):
                    found.append((panel, notes[i].get_text(), notes[j].get_text(), float(cdist(one, other).min())))
    return found


def rendered_leader_separations(fig):
    """(panel, label, label, pixels) for each pair of leaders in a panel as rendered: each leader is drawn alone on
    the blank figure, and the pair's pixels (alpha > 0, the antialiasing fringe included) are measured for their
    nearest approach, outside the blob the two points share (the pixels beyond the cut of both points)."""
    from scipy.spatial.distance import cdist

    fig.canvas.draw()
    fig.set_layout_engine("none")
    shown = {id(note): note for ax in fig.axes for note in ax.texts if isinstance(note, mpl.text.Annotation)}

    def show(only):
        for ax in fig.axes:
            for line in ax.lines:
                line.set_visible(False)
            for note in ax.texts:
                note.set_alpha(0)
                if getattr(note, "arrow_patch", None) is not None:
                    note.arrow_patch.set_visible(note is only)
            ax.axison = False
            if ax.get_legend() is not None:
                ax.get_legend().set_visible(False)
        for text in fig.texts:
            text.set_visible(False)
        for legend in fig.legends:
            legend.set_visible(False)
        fig.patch.set_visible(False)
        fig.canvas.draw()
        alpha = np.asarray(fig.canvas.buffer_rgba())[..., 3] > 0
        rows, columns = np.nonzero(alpha & ~blank)
        return np.stack([columns + 0.5, alpha.shape[0] - rows - 0.5], axis=1)  # pixel centres, y up as in display

    blank = np.zeros(np.asarray(fig.canvas.buffer_rgba()).shape[:2], dtype=bool)
    show(None)
    blank = np.asarray(fig.canvas.buffer_rgba())[..., 3] > 0
    pixels = {key: show(note) for key, note in shown.items() if note.arrow_patch is not None}
    found = []
    for panel, ax in enumerate(fig.axes):
        notes = _leader_notes(ax)
        points = [np.asarray(note.xycoords.transform(note.xy)) for note in notes]
        for i in range(len(notes)):
            for j in range(i):
                cut = _blob_cut(fig, ax, points[i], points[j])
                one, other = pixels[id(notes[i])], pixels[id(notes[j])]
                one = one[np.hypot(*(one - points[i]).T) > cut]
                other = other[np.hypot(*(other - points[j]).T) > cut]
                if len(one) and len(other):
                    found.append((panel, notes[i].get_text(), notes[j].get_text(), float(cdist(one, other).min())))
    return found


def drawn_leader_text_gaps(fig):
    """(panel, leader label, other label, pixels): the least distance between a leader's drawn centre line and each
    other label's text box."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    found = []
    for panel, ax in enumerate(fig.axes):
        notes = [note for note in ax.texts if isinstance(note, mpl.text.Annotation)]
        boxes = [mpl.text.Text.get_window_extent(note, renderer) for note in notes]
        for i, note in enumerate(notes):
            if note.arrow_patch is None:
                continue
            note.update_positions(renderer)
            walk = _on_polyline(note.arrow_patch.get_path().vertices, 0.25)
            for j, box in enumerate(boxes):
                if j != i:
                    gap = np.hypot(
                        np.maximum(np.maximum(box.x0 - walk[:, 0], walk[:, 0] - box.x1), 0.0),
                        np.maximum(np.maximum(box.y0 - walk[:, 1], walk[:, 1] - box.y1), 0.0),
                    )
                    found.append((panel, note.get_text(), notes[j].get_text(), float(gap.min())))
    return found


NOTEBOOK_FIDELITY = [
    ("depth", {"median": NOTEBOOK_MEDIAN, "90th percentile": NOTEBOOK_P90}),
    ("rank", {"rank agreement": NOTEBOOK_RANK}),
]


@pytest.mark.parametrize(("kind", "fidelity"), NOTEBOOK_FIDELITY)
def test_leader_lines_read_as_two_strokes_and_keep_clear_of_other_labels_on_the_notebook_figures(kind, fidelity):
    """Slide 27 stored two leaders running as one 3-4 pixel stroke for about 75 pixels, one along another label's text
    (2h.17 review R2-F-2): outside the blob two points share, every pair of leaders is 4 pixels apart centre to centre
    on the drawn lines, and the rendered strokes have clear pixels between them."""
    fig = runtime.cost_fidelity_figure(NOTEBOOK_COSTS, fidelity, (1, 2, 5, 10), ylabel="Fidelity")
    drawn, rendered, texts = drawn_leader_separations(fig), rendered_leader_separations(fig), drawn_leader_text_gaps(fig)
    assert drawn and rendered and texts  # the leaders were found, so the bounds below are about something
    assert min(gap for *_, gap in drawn) >= LEADER_APART_PIXELS - 1e-6, sorted(drawn, key=lambda g: g[3])[:3]
    assert min(gap for *_, gap in rendered) >= 2.0, sorted(rendered, key=lambda g: g[3])[:3]  # a clear pixel between
    assert min(gap for *_, gap in texts) >= LEADER_TEXT_PIXELS - 1e-6, sorted(texts, key=lambda g: g[3])[:3]


def _jittered_depth(seed):
    """The notebook's depth values each moved by 2 percent (and 0.0005 m), the full network exactly 0."""
    rng = np.random.default_rng(seed)

    def jitter(rows):
        return {
            m: [0.0] * 4 if m == "full" else [max(0.0, v * (1 + rng.normal(0, 0.02)) + rng.normal(0, 0.0005)) for v in vs]
            for m, vs in rows.items()
        }

    return {"median": jitter(NOTEBOOK_MEDIAN), "90th percentile": jitter(NOTEBOOK_P90)}


def test_the_stored_notebook_data_is_placed_at_the_strictest_leader_bounds():
    for _kind, fidelity in NOTEBOOK_FIDELITY:
        fig = runtime.cost_fidelity_figure(NOTEBOOK_COSTS, fidelity, (1, 2, 5, 10), ylabel="Fidelity")
        assert fig.leader_bounds == [(runtime._LEADER_APART_PIXELS, runtime._LEADER_TEXT_PIXELS)] * 4


@pytest.mark.parametrize("seed", [1, 5, 7])
def test_a_rerun_notebook_with_moved_values_is_drawn_at_the_loosest_bounds_it_needs(seed):
    """A 2 percent move of the notebook's values left no 4 px placement in a panel (a refusal broke the notebook
    re-run): the panel is retried at looser leader bounds, and the figure records and keeps the level it used."""
    fig = runtime.cost_fidelity_figure(
        NOTEBOOK_COSTS, _jittered_depth(seed), (1, 2, 5, 10), ylabel="Absolute X-year depth difference to the full network (m)"
    )
    assert all(apart in (2, 3, 4) and text in (2, 3, 4) for apart, text in fig.leader_bounds)
    assert any(bounds != (4.0, 4.0) for bounds in fig.leader_bounds)  # the case needed a degrade, so it is tested
    pairs, texts = drawn_leader_separations(fig), drawn_leader_text_gaps(fig)
    for panel, (apart, text) in enumerate(fig.leader_bounds):  # each panel keeps its own recorded bounds
        assert min((g for p, *_, g in pairs if p == panel), default=np.inf) >= apart - 1e-6, (panel, apart)
        assert min((g for p, *_, g in texts if p == panel), default=np.inf) >= text - 1e-6, (panel, text)


def test_a_panel_with_no_placement_at_any_level_is_still_refused(monkeypatch):
    monkeypatch.setattr(runtime, "_LEADER_DEGRADE", ())
    monkeypatch.setattr(runtime, "_clear_pairs", lambda *args: np.zeros((len(args[0].offsets), len(args[1].offsets)), bool))
    with pytest.raises(ValueError, match="no assignment clear"):
        runtime.cost_fidelity_figure(
            NOTEBOOK_COSTS, NOTEBOOK_FIDELITY[1][1], (1, 2, 5, 10), ylabel="Fidelity"
        )


def test_a_placement_that_lets_leaders_converge_is_caught_by_the_pair_measure(monkeypatch):
    # mutation: the leader-to-leader distance test is switched off, so two leaders may run as one stroke
    monkeypatch.setattr(runtime, "_segment_gaps", lambda first, second: np.full(len(first), np.inf))
    fig = runtime.cost_fidelity_figure(
        NOTEBOOK_COSTS,
        {"median": NOTEBOOK_MEDIAN, "90th percentile": NOTEBOOK_P90},
        (1, 2, 5, 10),
        ylabel="Depth difference",
    )
    assert min(gap for *_, gap in drawn_leader_separations(fig)) < LEADER_APART_PIXELS
    assert min(gap for *_, gap in rendered_leader_separations(fig)) < 2.0


def test_random_panels_keep_every_leader_pair_apart_or_refuse_within_a_bounded_time():
    import time

    placed = 0
    for clustered in (False, True):
        for count in (6, 10, 14):
            for seed in range(4):
                fig, ax, labels = _marker_panel(seed, count, clustered)
                start = time.perf_counter()
                try:
                    runtime._place_labels(fig, ax, labels)
                except ValueError:  # refused, never drawn with two leaders as one stroke
                    assert time.perf_counter() - start < 2.0, (seed, count, clustered)
                    continue
                assert time.perf_counter() - start < 2.0, (seed, count, clustered)
                placed += 1
                pairs, texts = drawn_leader_separations(fig), drawn_leader_text_gaps(fig)
                assert all(gap >= LEADER_APART_PIXELS - 1e-6 for *_, gap in pairs), (seed, count, clustered)
                assert all(gap >= LEADER_TEXT_PIXELS - 1e-6 for *_, gap in texts), (seed, count, clustered)
    assert placed >= 12  # refusal is the exception


def _marker_panel(seed: int, count: int, clustered: bool):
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
        ax.plot(x, y, runtime.ALLOCATION_MARKERS[index % 5], color="0.2", linestyle="")
        labels.append(runtime._Label(f"Member {index}", (float(x), float(y)), ax.transData, "0.2"))
    fig.canvas.draw()
    return fig, ax, labels


def test_random_panels_of_every_marker_shape_keep_leaders_clear_of_other_marks_or_refuse():
    placed = 0
    for clustered in (False, True):
        for count in (6, 10, 14):
            for seed in range(4):
                fig, ax, labels = _marker_panel(seed, count, clustered)
                try:
                    runtime._place_labels(fig, ax, labels)
                except ValueError:  # a panel with no clear placement is refused, never drawn through a mark
                    continue
                placed += 1
                clearances = _leader_clearances(fig, ax)
                assert all(gap >= LEADER_CLEAR_PIXELS for _, gap in clearances), (seed, count, clustered)
    assert placed >= 12  # refusal is the exception


def test_a_point_walled_in_by_other_marks_is_refused_not_labelled_through_them():
    fig = Figure(figsize=(2.5, 2.5))
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    fig.canvas.draw()
    centre = np.array(ax.get_window_extent().get_points().mean(axis=0))
    angles = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    ring = centre + 14 * np.stack([np.cos(angles), np.sin(angles)], axis=1)  # marks touching one another, 14 px out
    for x, y in ax.transData.inverted().transform(ring):
        ax.plot(x, y, "o", color="0.2", linestyle="")
    x, y = ax.transData.inverted().transform(centre)
    ax.plot(x, y, "o", color="0.2", linestyle="")
    with pytest.raises(ValueError, match="no assignment clear"):
        runtime._place_labels(fig, ax, [runtime._Label("Walled in", (float(x), float(y)), ax.transData, "0.2")])


def test_runtime_caller_text_is_plain_in_rows_fidelity_legend_and_notes():
    from .test_figures import assert_plain_visible_text

    rows = ["surge-only", "SWMM alone"]
    fig, ax, _ = runtime._row_figure("caller metadata", rows)
    assert_plain_visible_text(fig)
    assert [t.get_text() for t in ax.get_yticklabels()] == ["coastal-only", "SWMM"]
    assert rows == ["surge-only", "SWMM alone"]
    costs = {"full": 1.0, "t1p0": 0.4}
    fidelity = {"surge": {"full": [1.0, 1.0], "t1p0": [np.nan, 0.8]}}
    gaps = {"surge": {"t1p0": ["storm surge", None]}}
    fig = runtime.cost_fidelity_figure(costs, fidelity, (1, 2), ylabel="surge-only", gaps=gaps)
    assert_plain_visible_text(fig)
    assert fig.get_supylabel() == "coastal-only"
    assert {t.get_text() for t in fig.legends[0].get_texts()} == {"sea level", "gap: sea level"}
    assert any("sea level" in text.get_text() for text in fig.texts)
    assert list(fidelity) == ["surge"] and gaps["surge"]["t1p0"][0] == "storm surge"


def test_triton_split_and_cross_campaign_figures_draw(root, tmp_path):
    table = runtime_table(root, EVENTS)
    splits = {
        "tritonswmm": pd.DataFrame(
            {
                "event_id": EVENTS,
                "swmm_coupling": [1.0, 2, 3],
                "rest_of_triton": [4.0, 5, 6],
                "outside_timers": [1.0, 1, 1],
            }
        )
    }
    fig = runtime.triton_split_figure(splits)
    fig.canvas.draw()
    assert [patch.get_width() for patch in bars(fig)] == pytest.approx([2.0, 5.0, 1.0])
    runtime.cross_campaign_figure(table).canvas.draw()
    with pytest.raises(ValueError, match="both campaigns"):
        runtime.cross_campaign_figure(table[table["campaign"] == "four_model"])


ROSTER_MEMBERS = ("full", "t1p0", "t0p5", "t0p2", "t0p1", "t0p05")  # four-model's 4 groups plus 2 x 6 members = 16


def roster_figures(tmp_path):
    """The three cost figures drawn from the full 16-group roster, with the notebook's label lengths.

    Returns the figures and, per figure, the number of labelled marks it must carry.
    """
    events = tuple(f"year.{i}_event_type.compound_event_id.{i}" for i in range(3))
    root = build_root(tmp_path, events=events, members=ROSTER_MEMBERS)
    table, prepare = runtime_table(root, events), prepare_table(root, events)
    groups = table.groupby(runtime._GROUP).groups
    configurations = runtime.MODEL_CONFIGURATIONS
    assert len(groups) == len(configurations["four_model"]) + len(configurations["resolution"]) * len(ROSTER_MEMBERS)
    frame = pd.DataFrame(
        {"event_id": events, "swmm_coupling": [800.0] * 3, "rest_of_triton": [1200.0] * 3, "outside_timers": [34.0] * 3}
    )
    splits = {
        runtime.group_label(table, *key): frame for key in groups if key[1] in ("triton", "tritonloose", "tritonswmm")
    }
    figures = {
        "accumulated wall": runtime.accumulated_cost_figure(table, prepare, view="wall"),
        "accumulated core": runtime.accumulated_cost_figure(table, prepare, view="core"),
        "triton split": runtime.triton_split_figure(splits),
    }
    accumulated = len(groups) + len(runtime.CAMPAIGNS)  # every group, and one preparation bound per campaign
    return figures, {"accumulated wall": accumulated, "accumulated core": accumulated, "triton split": len(splits)}


def test_cost_figures_lay_out_the_full_roster_without_warning_collapse_clipping_or_overlap(tmp_path):
    figures, expected_ticks = roster_figures(tmp_path)
    assert_laid_out(figures, expected_ticks)


def assert_laid_out(figures, expected_ticks):
    for name, fig in figures.items():
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # constrained_layout's "axes sizes collapsed to zero" is a UserWarning
            fig.savefig(io.BytesIO())
        renderer = fig.canvas.get_renderer()
        ax = fig.axes[0]
        axes_box, figure_box = ax.get_window_extent(renderer), fig.bbox
        assert axes_box.height > 0.5 * figure_box.height and axes_box.width > 0.4 * figure_box.width, name
        undrawn = {  # a tick the axis limits leave out is not drawn, wherever its label object sits
            id(tick.label1)
            for axis, limits in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim()))
            for tick in axis.get_major_ticks()
            if not min(limits) <= tick.get_loc() <= max(limits)
        }
        for text in fig.findobj(mpl.text.Text):
            if text.get_visible() and text.get_text() and id(text) not in undrawn:
                box = text.get_window_extent(renderer)
                assert box.x0 >= -1 and box.y0 >= -1, (name, text.get_text())  # not clipped by the figure edge
                assert box.x1 <= figure_box.x1 + 1 and box.y1 <= figure_box.y1 + 1, (name, text.get_text())
        ticks = [label.get_window_extent(renderer) for label in ax.get_yticklabels()]
        assert len(ticks) == expected_ticks[name], name
        assert not any(a.overlaps(b) for i, a in enumerate(ticks) for b in ticks[i + 1 :]), name  # every label legible
        assert all(box.x1 <= axes_box.x0 + 1 for box in ticks), (
            name
        )  # the labels sit beside the axes, not over the bars


def test_accumulated_figure_names_every_group_and_both_preparation_bounds_whole_on_the_roster(tmp_path):
    figures, expected_ticks = roster_figures(tmp_path)
    labels = [label.get_text() for label in figures["accumulated wall"].axes[0].get_yticklabels()]
    assert len(labels) == len(set(labels)) == expected_ticks["accumulated wall"]  # every group and bound named once
    bounds = [label for label in labels if label.startswith("Preparation")]
    assert len(bounds) == len(runtime.CAMPAIGNS) and all("Observed last-attempt span" in b for b in bounds)


def test_every_cost_figure_draws_tick_text_at_the_house_size(tmp_path):
    figures, _ = roster_figures(tmp_path)
    small = build_root(tmp_path / "small")
    table, prepare = runtime_table(small, EVENTS), prepare_table(small, EVENTS)
    figures["speedup"] = runtime.speedup_figure(runtime.speedup_table(table))
    figures["per event"] = runtime.per_event_cost_figure(table, campaign="resolution", view="wall")
    figures["all configurations"] = runtime.all_configurations_figure(table, view="core")
    figures["cross campaign"] = runtime.cross_campaign_figure(table)
    figures["accumulated, two campaigns"] = runtime.accumulated_cost_figure(table, prepare, view="core")
    smallest = min(FIGURE_STYLE["xtick.labelsize"], FIGURE_STYLE["ytick.labelsize"])
    for name, fig in figures.items():
        ax = fig.axes[0]
        sizes = {label.get_fontsize() for label in (*ax.get_xticklabels(), *ax.get_yticklabels())}
        assert min(sizes) >= smallest, (name, sizes)
        if any(" m²," in label.get_text() for label in ax.get_yticklabels()):
            assert "minimum element area for pruning" in fig.get_supxlabel()
        from .test_figures import assert_plain_visible_text

        assert_plain_visible_text(fig)


SLIDE_SCALE = 0.84  # the deck scales a figure to about this share of its drawn size (DR-73)
SLIDE_PIXELS = 14  # the smallest text height, in pixels, a slide must keep


def test_roster_bar_figures_are_horizontal_and_every_text_reads_at_slide_size(tmp_path):
    figures, expected_rows = roster_figures(tmp_path)
    for name, fig in figures.items():
        ax = fig.axes[0]
        assert all(patch.get_width() > 0 and patch.get_height() > 0 for patch in ax.patches), name
        assert len(ax.get_yticklabels()) == expected_rows[name], name
        assert fig.get_figwidth() >= FIGURE_STYLE["figure.figsize"][0], name  # at least the house width
        for text in fig.findobj(mpl.text.Text):
            if text.get_visible() and text.get_text():
                assert text.get_fontsize() * fig.dpi / 72 * SLIDE_SCALE >= SLIDE_PIXELS - 1e-9, (name, text.get_text())


def test_cost_fidelity_labels_that_would_coincide_are_apart_with_their_points_unmoved():
    members = ["full", *ROSTER_MEMBERS[1:]]
    costs = {member: 1.0 + 0.01 * i for i, member in enumerate(members)}  # points a pixel or two apart
    # every member at one fidelity: the labels would all sit on one spot
    fidelity = {"depth": {m: [0.9, 0.9, 0.9] for m in members}, "rank": {m: [0.9, 0.9, np.nan] for m in members}}
    gaps = {"rank": {m: [None, None, "fewer than three"] for m in members}}
    fig = runtime.cost_fidelity_figure(costs, fidelity, (1, 2, 3), ylabel="Fidelity", gaps=gaps)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fig.savefig(io.BytesIO())
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax in fig.axes:
        notes = [t for t in ax.texts if t.get_text() and "year" not in t.get_text()]
        for note in notes:
            note.update_positions(renderer)
        boxes = [mpl.text.Text.get_window_extent(note, renderer) for note in notes]
        assert len(boxes) == 2 * len(members) - len(members) * (ax is not fig.axes[2])  # one label per drawn text
        assert not any(a.overlaps(b) for i, a in enumerate(boxes) for b in boxes[i + 1 :])  # no two labels coincide
        axes_box = ax.get_window_extent(renderer)
        assert all(
            axes_box.x0 <= b.x0 and b.x1 <= axes_box.x1 and axes_box.y0 <= b.y0 and b.y1 <= axes_box.y1 for b in boxes
        )
        assert all(note.get_fontsize() >= 12 for note in notes)
        from .test_figures import assert_plain_visible_text

        assert_plain_visible_text(fig)
        drawn = sorted(line.get_xdata()[0] for line in ax.lines if len(line.get_xdata()) == 1)
        assert drawn == pytest.approx(sorted(costs[m] for m in members for _ in fidelity))  # each point at its own cost


@pytest.mark.parametrize("gapped_count", [0, 1, 6])
def test_long_gap_reasons_and_y_label_are_written_whole_and_kept_inside(gapped_count):
    members = list(ROSTER_MEMBERS)
    costs = {m: 3.0 + 0.5 * i for i, m in enumerate(members)}
    reason = "constant values: every shared element is tied"
    gapped = members[:gapped_count]
    # the members differ in fidelity as they do in the notebooks: six points in one exact row leave no place for six
    # labels that keep every leader 4 pixels from the other labels and leaders in a panel the notes have shortened
    fidelity = {
        "rank agreement": {
            m: [0.9 - 0.02 * i, 0.8 - 0.02 * i, 0.7 - 0.02 * i, np.nan if m in gapped else 0.6 - 0.02 * i]
            for i, m in enumerate(members)
        }
    }
    gaps = {"rank agreement": {m: [None, None, None, reason] for m in gapped}}
    ylabel = "Absolute X-year depth difference to the full network (m)"
    fig = runtime.cost_fidelity_figure(costs, fidelity, (1, 2, 5, 10), ylabel=ylabel, gaps=gaps)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fig.savefig(io.BytesIO())
    renderer = fig.canvas.get_renderer()
    flat = [" ".join(t.get_text().split()) for t in fig.texts]
    assert ylabel in flat
    notes = [t for t in flat if "10-year" in t]
    assert len(notes) == (1 if gapped else 0)
    if gapped:
        assert notes[0] == f"10-year, {reason}: {', '.join(runtime.model_or_member_label(m) for m in gapped)}"
    for text in fig.texts:
        assert text.get_fontsize() >= FIGURE_STYLE["font.size"], (
            text.get_text()
        )  # the notes too, not matplotlib's 10 pt
        box = text.get_window_extent(renderer)
        assert box.x0 >= -1 and box.y0 >= -1 and box.x1 <= fig.bbox.x1 + 1 and box.y1 <= fig.bbox.y1 + 1
    axes_tops = [ax.get_window_extent(renderer).y0 for ax in fig.axes]
    note_tops = [t.get_window_extent(renderer).y1 for t in fig.texts if "10-year" in t.get_text()]
    assert all(top < min(axes_tops) for top in note_tops)  # the notes sit under the panels, not over them
    for ax in fig.axes:  # the marks stay where the data puts them
        marks = sorted(line.get_xdata()[0] for line in ax.lines if len(line.get_xdata()) == 1)
        assert marks == pytest.approx(sorted(costs[m] for m in members))


def figure_cell(entry):
    output = {"output_type": "display_data", "data": {"image/png": "aGk=", "text/plain": "<Figure>"}, "metadata": {}}
    return {
        "cell_type": "code",
        "id": entry.cell_id,
        "execution_count": 1,
        "metadata": {},
        "source": "pass",
        "outputs": [output],
    }


def notebook(tmp_path, root, *, drop=0, provenance=None, source="pass"):
    table, prepare = runtime_table(root, EVENTS), prepare_table(root, EVENTS)
    summary = runtime.chain_summary(runtime.chain_table(table, prepare))
    disclaimer = "This notebook is a one-off improvisation, not prior art, with no design momentum."
    provenance_payload = {
        "manifest_sha256": "a" * 64,
        "coverage": runtime.coverage_counts(table, prepare),
        "receipt_check": "passed",
        "readiness_check": "passed",
        "notebook_03": {"members": ["full"]},
        "bundle_digests": {"full": "b" * 64},
        "preparation_spend": runtime.prepare_spend(prepare),
        "chain_summary": summary.astype(object).where(pd.notna(summary), None).to_dict("records"),
    } | (provenance or {})
    output = {"output_type": "display_data", "data": {"application/json": provenance_payload}, "metadata": {}}
    cells = [
        {"cell_type": "markdown", "metadata": {}, "source": disclaimer},
        {
            "cell_type": "code",
            "id": "provenance",
            "execution_count": 1,
            "metadata": {},
            "source": source,
            "outputs": [output],
        },
        *(figure_cell(entry) for entry in runtime_notebook_products()[drop:]),
    ]
    path = tmp_path / "05.ipynb"
    path.write_text(json.dumps({"cells": cells}), encoding="utf-8")
    return path


@pytest.fixture
def cost_notebook_root(tmp_path):
    return build_root(tmp_path, stages=[(2, False), (1, False), (0, True)])


def check_fixture_notebook(path):
    check_cost_notebook(path, expected_events=len(EVENTS), prepare_steps={"four_model": 3, "resolution": 6})


def test_notebook_products_are_the_t78_set_and_the_check_reads_them(tmp_path, cost_notebook_root):
    entries = runtime_notebook_products()
    assert len({entry.cell_id for entry in entries}) == len(entries) == 16
    assert [entry.cell_id for entry in entries if entry.kind in ("runtime-chain-bounds", "runtime-speedup-bars")] == [
        "runtime-chain-bounds-7c513e8c28ae5256dcf4",
        "runtime-chain-bounds-98829ac2b906349f9f06",
        "runtime-speedup-bars-9e1c4a58cf192c5fa238",
    ]
    check_fixture_notebook(notebook(tmp_path, cost_notebook_root))
    with pytest.raises(ValueError, match="missing product image"):
        check_fixture_notebook(notebook(tmp_path, cost_notebook_root, drop=1))
    with pytest.raises(ValueError, match="every group must hold 3 events"):
        check_fixture_notebook(
            notebook(tmp_path, cost_notebook_root, provenance={"coverage": {"groups": {"g": 2}, "prepare_steps": {}}})
        )
    with pytest.raises(ValueError, match="receipt_check must be 'passed'"):
        check_fixture_notebook(notebook(tmp_path, cost_notebook_root, provenance={"receipt_check": "failed"}))
    with pytest.raises(ValueError, match="launches a job"):
        check_fixture_notebook(notebook(tmp_path, cost_notebook_root, source="import subprocess"))


@pytest.mark.parametrize(
    "kind,view", [("runtime-chain-bounds", "wall"), ("runtime-chain-bounds", "core"), ("runtime-speedup-bars", "wall")]
)
def test_cost_notebook_refuses_each_missing_new_product(tmp_path, cost_notebook_root, kind, view):
    path = notebook(tmp_path, cost_notebook_root)
    payload = json.loads(path.read_text())
    cell_id = next(e.cell_id for e in runtime_notebook_products() if e.kind == kind and e.key == (view,))
    payload["cells"] = [cell for cell in payload["cells"] if cell.get("id") != cell_id]
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="missing product image"):
        check_fixture_notebook(path)


@pytest.mark.parametrize(
    "mutation,pattern",
    [
        ("extra", "unexpected product cell"),
        ("output", "holds an output beside its image"),
        ("second_image", "exactly one executed image"),
        ("order", "out of inventory order"),
        ("preparation_spend", "provenance lacks preparation_spend"),
        ("chain_summary", "provenance lacks chain_summary"),
        ("stage_count", "stage counts"),
        ("stage_distribution", "stage counts disagree"),
        ("summary_count", "event counts"),
        ("incomplete_upper", "incomplete .* must be null"),
        ("bounded_upper", "invalid .* for bounded"),
    ],
)
def test_cost_notebook_refuses_inconsistent_products_or_provenance(tmp_path, cost_notebook_root, mutation, pattern):
    path = notebook(tmp_path, cost_notebook_root)
    payload = json.loads(path.read_text())
    cells = payload["cells"]
    provenance = cells[1]["outputs"][0]["data"]["application/json"]
    if mutation == "extra":
        cells.append(dict(cells[-1], id="runtime-unexpected"))
    elif mutation == "output":
        cells[-1]["outputs"].append({"output_type": "stream", "name": "stdout", "text": ""})
    elif mutation == "second_image":
        cells[-1]["outputs"].append(cells[-1]["outputs"][0])
    elif mutation == "order":
        cells[-1], cells[-2] = cells[-2], cells[-1]
    elif mutation in ("preparation_spend", "chain_summary"):
        del provenance[mutation]
    elif mutation == "stage_count":
        provenance["preparation_spend"]["four_model"]["stages"]["both"] += 1
    elif mutation == "stage_distribution":
        stages = provenance["preparation_spend"]["four_model"]["stages"]
        stages["both"] += 1
        stages["cached"] -= 1
    elif mutation == "summary_count":
        provenance["chain_summary"][0]["events"] += 1
    else:
        status = mutation.removesuffix("_upper")
        row = next(row for row in provenance["chain_summary"] if row["status"] == status)
        row["total_upper_s"] = 0 if status == "incomplete" else None
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match=pattern):
        check_fixture_notebook(path)


# --- complete chains from the retained job and last-preparation records (G94Q1) -----------------------------

SPAN_S = 3384.084  # write_prepare's default span, 03:12:09,599 to 04:08:33,683


def test_prepare_stage_counts_the_sources_a_last_attempt_ran(tmp_path):
    four = f"prepare_evt-{EVENTS[0]}.log"
    flat = EVENTS[0].replace(".", "_")
    cases = [
        (dict(runs=2), four, "both"),
        (dict(runs=1), four, "one_unidentified"),
        (dict(cached=True), four, "cached"),
        (dict(), four, "unidentified"),
        (dict(runs=1), f"prepare_member_t0p5_evt_{flat}.log", "hydrology"),
    ]
    for kwargs, name, stage in cases:
        record = parse_prepare_log(write_prepare(tmp_path / name, **kwargs))
        campaign = "resolution" if record.member else "four_model"
        assert runtime.prepare_stage(campaign, record.runs, record.cached) == stage, kwargs
    glued = tmp_path / f"prepare_evt-{EVENTS[1]}.log"
    glued.write_text(
        "2026-12-03 03:12:09,599 [INFO] Preparing scenario 12\n"
        "... Run CompleteScenario preparation complete\n... Run Complete\n"
        "2026-12-03 04:08:33,683 [INFO] Scenario 12 prepared successfully\n",
        encoding="utf-8",
    )
    assert parse_prepare_log(glued).runs == 2  # SWMM's line is counted wherever the next text begins


def stages_of(four_model_stages):
    """The (runs, cached) per event of a four-model preparation for the stage names given."""
    return [{"both": (2, False), "one": (1, False), "cached": (0, True)}[name] for name in four_model_stages]


def test_chains_are_bounded_only_where_the_last_attempt_ran_the_needed_source(tmp_path):
    root = build_root(tmp_path, stages=stages_of(["both", "one", "cached"]))
    table, prepare = runtime_table(root, EVENTS), prepare_table(root, EVENTS)
    chain = runtime.chain_table(table, prepare)
    assert len(chain) == len(table)  # one chain per job, none added or dropped
    four = chain[chain["campaign"] == "four_model"].set_index(["configuration", "event_id"])
    for configuration in ("triton", "tritonswmm", "tritonloose"):
        job = table[(table["campaign"] == "four_model") & (table["configuration"] == configuration)]
        for event, status in zip(EVENTS, ("bounded", "incomplete", "incomplete"), strict=True):
            row = four.loc[(configuration, event)]
            wall = float(job[job["event_id"] == event]["wall_s"].iloc[0])
            assert row["status"] == status
            assert row["lower_s"] == wall and row["wall_s"] == wall  # the lower bound is the measured job
            assert row["lower_core_hours"] == pytest.approx(wall * 8 / 3600)  # a 4 x 2 job
            if status == "bounded":
                assert row["upper_s"] == pytest.approx(wall + SPAN_S)
                # the step's core-hours come at its own 1 x 1 allocation, not the job's 4 x 2
                assert row["upper_core_hours"] == pytest.approx(wall * 8 / 3600 + SPAN_S / 3600)
            else:
                assert np.isnan(row["upper_s"]) and np.isnan(row["upper_core_hours"])  # unknown, never zero imputed
    alone = four.loc["swmm"]
    assert set(alone["status"]) == {"job_only"} and set(alone["stage"]) == {""}
    np.testing.assert_array_equal(alone["upper_s"], alone["lower_s"])  # SWMM alone is its job, exactly
    resolution = chain[chain["campaign"] == "resolution"]
    coupled = resolution[resolution["configuration"] == "tritonswmm"]
    assert set(coupled["status"]) == {"bounded"} and set(coupled["stage"]) == {"hydrology"}
    np.testing.assert_allclose(coupled["upper_s"] - coupled["lower_s"], SPAN_S)
    assert set(resolution[resolution["configuration"] == "swmm"]["status"]) == {"job_only"}
    # no preparation step for a needed chain is a refusal, not a silent job-only chain
    with pytest.raises(ValueError, match="no preparation step"):
        runtime.chain_table(table, prepare[prepare["event_id"] != EVENTS[0]])


def test_unidentified_or_cached_stage_gets_no_bound_even_when_the_span_is_short(tmp_path):
    # a one-source attempt could have run either source, so its span bounds neither: the other ran in an earlier attempt
    root = build_root(tmp_path, stages=stages_of(["one", "cached", "one"]))
    table, prepare = runtime_table(root, EVENTS), prepare_table(root, EVENTS)
    prepare["prepare_s"] = 1.0  # a span far shorter than any job must not turn into a bound
    chain = runtime.chain_table(table, prepare)
    campaign = chain[(chain["configuration"] != "swmm") & (chain["campaign"] == "four_model")]
    assert set(campaign["status"]) == {"incomplete"} and campaign["upper_s"].isna().all()
    summary = runtime.chain_summary(chain)
    incomplete = summary[summary["status"] == "incomplete"]
    assert incomplete[["total_upper_s", "median_upper_s", "total_upper_core_hours"]].isna().all().all()
    assert incomplete["total_lower_s"].notna().all()  # the measured jobs stay as lower bounds


def roster_chain(tmp_path):
    """The real roster's shape: 71 events, 14 with both sources run, 53 with one unidentified, 4 cached; 6 members."""
    events = tuple(f"year.{i}_event_type.compound_event_id.{i}" for i in range(71))
    stages = stages_of(["both"] * 14 + ["one"] * 53 + ["cached"] * 4)
    root = build_root(tmp_path, events=events, members=ROSTER_MEMBERS, stages=stages)
    table, prepare = runtime_table(root, events), prepare_table(root, events)
    return table, prepare, runtime.chain_table(table, prepare)


def test_roster_chain_classes_counts_and_last_attempt_spend(tmp_path):
    table, prepare, chain = roster_chain(tmp_path)
    spend = runtime.prepare_spend(prepare)
    assert spend["four_model"]["stages"] == {"both": 14, "one_unidentified": 53, "cached": 4}
    assert spend["four_model"]["steps"] == 71 and spend["resolution"]["steps"] == 71 * len(ROSTER_MEMBERS)
    assert spend["resolution"]["stages"] == {"hydrology": 71 * len(ROSTER_MEMBERS)}
    assert spend["four_model"]["span_hours"] == pytest.approx(71 * SPAN_S / 3600)
    assert "earlier attempts are not recorded" in spend["four_model"]["scope"]  # observed span, not the study's spend
    summary = runtime.chain_summary(chain)
    for configuration in ("triton", "tritonswmm", "tritonloose"):
        rows = summary[(summary["campaign"] == "four_model") & (summary["configuration"] == configuration)]
        assert dict(zip(rows["stage"], rows["events"], strict=True)) == {
            "both": 14,
            "one_unidentified": 53,
            "cached": 4,
        }
        assert rows.loc[rows["status"] == "bounded", "events"].sum() == 14
    coupled = summary[(summary["campaign"] == "resolution") & (summary["configuration"] == "tritonswmm")]
    assert list(coupled["events"]) == [71] * len(ROSTER_MEMBERS) and set(coupled["status"]) == {"bounded"}
    both = summary[(summary["stage"] == "both") & (summary["configuration"] == "tritonswmm")].iloc[0]
    both_events = [f"year.{i}_event_type.compound_event_id.{i}" for i in range(14)]  # the first 14 events ran both
    jobs = table[
        (table["campaign"] == "four_model")
        & (table["configuration"] == "tritonswmm")
        & table["event_id"].isin(both_events)
    ]
    assert both["total_lower_s"] == pytest.approx(jobs["wall_s"].sum())
    assert both["total_upper_s"] == pytest.approx(jobs["wall_s"].sum() + 14 * SPAN_S)
    assert both["median_upper_core_hours"] - both["median_lower_core_hours"] == pytest.approx(SPAN_S / 3600)


def test_chain_bounds_figure_draws_one_conditional_row_per_group_and_stage_in_group_order(tmp_path):
    _, _, chain = roster_chain(tmp_path)
    summary = runtime.chain_summary(chain)
    summary = summary[summary["status"] != "job_only"].reset_index(drop=True)
    figures = {view: runtime.chain_bounds_figure(chain, view=view) for view in (runtime.WALL, runtime.CORE)}
    for fig in figures.values():
        ax = fig.axes[0]
        labels = [label.get_text() for label in ax.get_yticklabels()]
        assert len(labels) == len(summary)
        for label, row in zip(labels, summary.itertuples(index=False), strict=True):  # group order, never value order
            assert row.label in label and runtime.STAGE_LABELS[row.stage] in label and f"({row.events} events)" in label
        marks = [line for line in ax.get_lines() if line.get_marker() == "o"]
        assert len(marks) == len(summary)  # a job mark per row
        assert sum(line.get_markerfacecolor() == "none" for line in marks) == (summary["status"] == "incomplete").sum()
        assert sum(len(c.get_segments()) for c in ax.collections) == (summary["status"] == "bounded").sum()
    bounded = summary[summary["status"] == "bounded"]
    ends = sorted(
        float(line.get_xdata()[0]) for line in figures["wall"].axes[0].get_lines() if line.get_marker() == "|"
    )
    assert ends == pytest.approx(
        sorted(bounded["median_upper_s"])
    )  # the line ends at the job plus the step, at the median
    with pytest.raises(ValueError, match="no chain needs"):
        runtime.chain_bounds_figure(chain[chain["configuration"] == "swmm"], view="wall")


def test_chain_bounds_figures_lay_out_on_the_roster_without_clipping_or_overlap(tmp_path):
    _, _, chain = roster_chain(tmp_path)
    figures = {f"chain {view}": runtime.chain_bounds_figure(chain, view=view) for view in (runtime.WALL, runtime.CORE)}
    summary = runtime.chain_summary(chain)
    assert_laid_out(figures, dict.fromkeys(figures, int((summary["status"] != "job_only").sum())))


def test_speedup_bars_show_each_members_median_and_whiskers_beside_the_marker_figure(root):
    speedups = runtime.speedup_table(runtime_table(root, EVENTS))
    fig = runtime.speedup_bars_figure(speedups)
    ax = fig.axes[0]
    assert len(ax.patches) == 2 * len(MEMBERS)  # one bar per member and configuration
    expected = [
        np.percentile(values, [10, 50, 90]) for _, values in speedups.groupby(["configuration", "member"])["speedup"]
    ]
    assert sorted(patch.get_height() for patch in ax.patches) == pytest.approx(sorted(row[1] for row in expected))
    whiskers = sorted(
        (float(low), float(high))
        for container in ax.containers
        if isinstance(container, mpl.container.ErrorbarContainer)
        for low, high in (segment[:, 1] for segment in container.lines[2][0].get_segments())
    )
    assert whiskers == pytest.approx(sorted((row[0], row[2]) for row in expected))
    assert {text.get_text() for text in fig.legends[0].get_texts()} == {"TRITON-SWMM", "SWMM"}
    runtime.speedup_figure(speedups)  # the marker figure is unchanged beside it
