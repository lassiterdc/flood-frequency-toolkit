"""Review of chunk 1h.1 (C39, DR-63 to DR-69): arms the coder's tests leave open, on declared synthetic records."""

import json

import numpy as np
import pandas as pd
import pytest

from fast_track_eda import runtime
from fast_track_eda.runtime import (
    check_manifest,
    parse_prepare_log,
    parse_walltime,
    prepare_table,
    runtime_table,
    triton_split,
)

from .test_runtime import (
    ALLOCATIONS,
    BASE_WALL,
    EVENTS,
    MEMBERS,
    build_root,
    build_split_tree,
    write_manifest,
    write_prepare,
    write_walltime,
)

NAME = f"model_swmm_evt-{EVENTS[0]}.jsonl"


@pytest.fixture
def root(tmp_path):
    return build_root(tmp_path)


@pytest.mark.parametrize(
    ("wall", "queue", "message"),
    [
        (0.0, 188.0, "must be positive"),
        ("12", 188.0, "not a finite number"),
        (True, 188.0, "not a finite number"),
        (float("nan"), 188.0, "not a finite number"),
        (100.0, -1.0, "must be not negative"),
    ],
)
def test_walltime_values_that_cannot_be_a_cost_are_refused(tmp_path, wall, queue, message):
    path = write_walltime(tmp_path / NAME, wall, queue_s=queue)
    with pytest.raises(ValueError, match=message):
        parse_walltime(path)


def test_walltime_queue_is_kept_apart_from_wall(tmp_path):
    record = parse_walltime(write_walltime(tmp_path / NAME, 100.0, queue_s=5000.0))
    assert (record.queue_s, record.wall_s) == (5000.0, 100.0)


def test_walltime_name_and_json_refusals(tmp_path):
    with pytest.raises(ValueError, match="file name is not"):
        parse_walltime(write_walltime(tmp_path / "model_swmm.jsonl", 1.0))
    bad = tmp_path / NAME
    bad.write_text("not json\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 1 is not JSON"):
        parse_walltime(bad)
    bad.write_text("[1]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not a mapping"):
        parse_walltime(bad)


def test_prepare_log_with_a_repeated_or_untimed_marker_is_refused(tmp_path):
    name = f"prepare_evt-{EVENTS[0]}.log"
    log = write_prepare(tmp_path / name)
    text = log.read_text(encoding="utf-8")
    log.write_text(text + "2026-12-03 04:09:00,000 [INFO] Preparing scenario 13\n", encoding="utf-8")
    with pytest.raises(ValueError, match="exactly one 'Preparing scenario' line, found 2"):
        parse_prepare_log(log)
    log.write_text(text.replace("2026-12-03 04:08:33,683", "[INFO] no stamp"), encoding="utf-8")
    with pytest.raises(ValueError, match="carries no timestamp"):
        parse_prepare_log(log)
    with pytest.raises(ValueError, match="preparation log name"):
        parse_prepare_log(write_prepare(tmp_path / "prepare_other.log"))


def test_hand_core_hours_and_queue_not_counted(root):
    table = runtime_table(root, EVENTS)
    row = table[
        (table["campaign"] == "resolution")
        & (table["configuration"] == "swmm")
        & (table["member"] == "full")
        & (table["event_id"] == EVENTS[2])
    ].iloc[0]
    assert row["wall_s"] == BASE_WALL["swmm"] + 20
    assert row["core_hours"] == pytest.approx((BASE_WALL["swmm"] + 20) * 4 * 2 / 3600)  # SWMM alone, 4 x 2 here
    assert ALLOCATIONS["resolution"]["swmm"] == {"tasks": 4, "cpus_per_task": 2}
    assert row["queue_s"] == 188.0 and row["core_hours"] != pytest.approx((row["wall_s"] + 188.0) * 8 / 3600)


def test_a_group_holding_an_event_twice_is_refused(root):
    twin = root / "four_model/walltime" / f"model_triton_evt-{EVENTS[0]}.jsonl"
    other = root / "four_model/walltime" / "model_triton_evt-year.0_event_type.rain_event_id.01.jsonl"
    other.write_text(twin.read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(ValueError, match="not in the expected events"):
        runtime_table(root, EVENTS)


def test_a_campaign_missing_a_configuration_is_refused(root):
    for path in (root / "four_model/walltime").glob("model_tritonloose_*"):
        path.unlink()
    with pytest.raises(ValueError, match="no wall-time records for 'tritonloose'"):
        runtime_table(root, EVENTS)


def test_a_member_name_on_a_four_model_record_or_model_of_the_wrong_campaign_is_refused(root):
    write_walltime(root / "four_model/walltime" / f"model_swmm_member_full_evt-{EVENTS[0]}.jsonl", 5.0)
    with pytest.raises(ValueError, match="member name belongs to resolution"):
        runtime_table(root, EVENTS)


def test_manifest_lists_must_be_whole(root):
    manifest = root / "runtime_manifest_copy.json"
    data = json.loads((root / "MANIFEST.json").read_text(encoding="utf-8"))
    data["files"].append(data["files"][0])
    (root / "MANIFEST.json").write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="listed twice"):
        check_manifest(root)
    (root / "MANIFEST.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="expected a files list"):
        check_manifest(root)
    (root / "MANIFEST.json").unlink()
    with pytest.raises(ValueError, match="cannot read MANIFEST.json"):
        check_manifest(root)
    assert not manifest.exists()


def test_manifest_byte_count_is_checked_with_the_digest(root):
    write_manifest(root)
    data = json.loads((root / "MANIFEST.json").read_text(encoding="utf-8"))
    data["files"][0]["bytes"] += 1
    (root / "MANIFEST.json").write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="changed since the copy"):
        check_manifest(root)


def test_split_parts_close_wall_exactly_and_a_family_without_the_group_is_refused(tmp_path):
    tree = build_split_tree(tmp_path / "t.zarr", EVENTS, [100.0, 200.0, 300.0], [0.0, 0.0, 0.0], family="triton_only")
    wall = dict(zip(EVENTS, (104.0, 204.0, 304.0), strict=True))
    split = triton_split(tree, "triton_only", wall)
    assert (split["swmm_coupling"] == 0).all()  # triton_only has no SWMM part
    np.testing.assert_allclose(split[list(runtime.SPLIT_PARTS)].sum(axis=1), [wall[e] for e in split["event_id"]])
    with pytest.raises(ValueError, match="group triton_loose/performance/summary is absent"):
        triton_split(tree, "triton_loose", wall)
    nan_tree = build_split_tree(tmp_path / "n.zarr", EVENTS, [100.0, np.nan, 300.0], [0.0] * 3, family="triton_only")
    with pytest.raises(ValueError, match=f"event '{EVENTS[1]}'.*not finite"):
        triton_split(nan_tree, "triton_only", wall)


def _bar_label_and_color(fig):
    axes = fig.axes[0]
    labels = [label.get_text() for label in axes.get_yticklabels()]
    return [(labels[i], patch.get_facecolor()) for i, patch in enumerate(axes.patches)]


def test_accumulated_bars_carry_their_own_group_label_and_campaign_colour(root):
    table, prepare = runtime_table(root, EVENTS), prepare_table(root, EVENTS)
    fig = runtime.accumulated_cost_figure(table, prepare, view="wall")
    drawn = {label: color for label, color in _bar_label_and_color(fig) if "Preparation" not in label}
    from matplotlib.colors import to_rgba

    assert len(drawn) == len(table.groupby(runtime._GROUP))
    for label, color in drawn.items():
        campaign = "four_model" if "four-model campaign" in label else "resolution"
        assert color == to_rgba(runtime.CAMPAIGN_COLORS[campaign])
    heights = {
        label: patch.get_width()
        for (label, _), patch in zip(_bar_label_and_color(fig), fig.axes[0].patches, strict=True)
        if "Preparation" not in label
    }
    stats = runtime.group_statistics(table, "wall_s")
    for label, width in heights.items():
        assert width == pytest.approx(stats[label].total / 3600.0)


def test_figures_carry_no_title_or_text_under_the_axes(root):
    table, prepare = runtime_table(root, EVENTS), prepare_table(root, EVENTS)
    for fig in (
        runtime.per_event_cost_figure(table, campaign="resolution", view="wall"),
        runtime.all_configurations_figure(table, view="wall"),
        runtime.accumulated_cost_figure(table, prepare, view="core"),
        runtime.speedup_figure(runtime.speedup_table(table)),
        runtime.cross_campaign_figure(table),
    ):
        fig.canvas.draw()
        assert fig._suptitle is None and all(ax.get_title() == "" for ax in fig.axes)


def test_wall_and_core_views_are_separate_scales(root):
    table = runtime_table(root, EVENTS)
    wall = runtime.all_configurations_figure(table, view="wall")
    core = runtime.all_configurations_figure(table, view="core")
    wall_x = sorted(line.get_xdata()[0] for line in wall.axes[0].lines if len(line.get_xdata()) == 1)
    core_x = sorted(line.get_xdata()[0] for line in core.axes[0].lines if len(line.get_xdata()) == 1)
    expected_wall = sorted(g["wall_s"].median() for _, g in table.groupby(runtime._GROUP))
    expected_core = sorted(g["core_hours"].median() for _, g in table.groupby(runtime._GROUP))
    assert wall_x == pytest.approx(expected_wall) and core_x == pytest.approx(expected_core)


def test_depth_fidelity_uses_the_study_area_and_either_depth_reaching_the_threshold():
    reference = np.array([[[0.0, 1.0, 0.0, 0.2]]])
    member = np.array([[[0.5, 0.0, 0.0, 0.2]]])
    inside = np.array([[True, True, True, False]])
    result = runtime.depth_fidelity(member, reference, inside, 0.3)
    assert result.cells.tolist() == [2]  # cell 3 reaches neither depth; cell 4 is outside the study area
    assert result.median[0] == pytest.approx(0.75) and result.p90[0] == pytest.approx(np.percentile([0.5, 1.0], 90))
    with pytest.raises(ValueError, match="boolean"):
        runtime.depth_fidelity(member, reference, inside.astype(int), 0.3)


def test_prepare_bound_is_not_a_job_total(root):
    table, prepare = runtime_table(root, EVENTS), prepare_table(root, EVENTS)
    before = runtime.group_statistics(table, "wall_s")
    bound = runtime.prepare_bound(prepare, "resolution")
    after = runtime.group_statistics(table, "wall_s")
    assert before == after and bound["steps"] == len(EVENTS) * len(MEMBERS)
    assert isinstance(prepare, pd.DataFrame) and bound["total_core_hours"] == pytest.approx(
        3384.084 * len(EVENTS) * len(MEMBERS) / 3600
    )
