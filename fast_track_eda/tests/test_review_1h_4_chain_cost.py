"""1h.4 review: chain-cost classes, bounds, allocation arithmetic and figures, checked apart from the builder's tests.

The retained-record test recomputes every expectation from the raw files with no call into the module under test.
"""

import json
import re
from datetime import datetime
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
import pytest

from fast_track_eda import runtime
from fast_track_eda.tests.test_runtime import ALLOCATIONS, EVENTS, build_root

RETAINED = Path(
    "/home/dcl3nd/dev/fft_projects/.claude/worktrees/run-12-04_1030_fast-track-attribution-and-deck"
    "/experiments/fast_track_eda/manifests/runtime"
)
_STAMP = re.compile(r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3}) ")
_RESOLUTION_LOG = re.compile(r"prepare_member_(\w+)_evt_year_(\d+)_event_type_([a-z]+)_event_id_(\d+)\.log")


def _span(text):
    """Seconds between the 'Preparing scenario' and 'prepared successfully' lines, read with no module code."""
    stamps = {}
    for line in text.splitlines():
        for key, marker in (("start", "Preparing scenario"), ("end", "prepared successfully")):
            if marker in line:
                stamps[key] = datetime.strptime(_STAMP.match(line).group(1), "%Y-%m-%d %H:%M:%S,%f")
    return (stamps["end"] - stamps["start"]).total_seconds()


def _independent_stage(campaign, text):
    runs = len(re.findall("Run Complete", text))
    if "already successfully created" in text:
        return "cached"
    if campaign == "four_model":
        return {2: "both", 1: "one_unidentified"}.get(runs, "unidentified")
    return "hydrology" if runs == 1 else "unidentified"


@pytest.mark.skipif(not RETAINED.is_dir(), reason="the retained estate records are not on this machine")
def test_retained_records_give_the_independent_classes_bounds_and_allocation_arithmetic():
    allocations = json.loads((RETAINED / "allocations.json").read_text(encoding="utf-8"))
    events = sorted(
        {re.search(r"evt-(year.*)\.jsonl", path.name).group(1) for path in (RETAINED / "four_model/walltime").glob("*")}
    )
    runtime.check_manifest(RETAINED)
    table, prepare = runtime.runtime_table(RETAINED, events), runtime.prepare_table(RETAINED, events)
    chain = runtime.chain_table(table, prepare)
    expected = {}  # (campaign, member, event) -> (stage, span), from the raw log text alone
    for campaign in ("four_model", "resolution"):
        for path in (RETAINED / campaign / "prepare").glob("*.log"):
            text = path.read_text(encoding="utf-8")
            if campaign == "four_model":
                member, event = "", re.search(r"evt-(year.*)\.log", path.name).group(1)
            else:
                m = _RESOLUTION_LOG.fullmatch(path.name)
                member, event = m.group(1), f"year.{m.group(2)}_event_type.{m.group(3)}_event_id.{m.group(4)}"
            expected[(campaign, member, event)] = (_independent_stage(campaign, text), _span(text))
    held = {}
    for (campaign, _, _), (stage, _) in expected.items():
        held[(campaign, stage)] = held.get((campaign, stage), 0) + 1
    assert held == {
        ("four_model", "both"): 14,
        ("four_model", "one_unidentified"): 53,
        ("four_model", "cached"): 4,
        ("resolution", "hydrology"): 426,
    }
    source = {"swmm": None, "triton": {"both"}, "tritonswmm": {"both", "hydrology"}, "tritonloose": {"both"}}
    assert len(chain) == len(table)
    for row in chain.itertuples(index=False):
        tasks, cpus = (allocations[row.campaign][row.configuration][k] for k in ("tasks", "cpus_per_task"))
        assert (row.tasks, row.cpus_per_task) == (tasks, cpus)
        assert row.lower_s == row.wall_s and row.lower_core_hours == pytest.approx(row.wall_s * tasks * cpus / 3600)
        if source[row.configuration] is None:
            assert row.status == "job_only" and row.upper_s == row.lower_s and np.isnan(row.prepare_s)
            continue
        stage, span = expected[(row.campaign, row.member, row.event_id)]
        assert row.stage == stage
        if stage in source[row.configuration]:
            step = allocations[row.campaign]["prepare"]
            assert row.status == "bounded" and row.upper_s == pytest.approx(row.wall_s + span)
            step_cores = step["tasks"] * step["cpus_per_task"]
            assert row.upper_core_hours == pytest.approx(row.lower_core_hours + span * step_cores / 3600)
        else:
            assert row.status == "incomplete" and np.isnan(row.upper_s) and np.isnan(row.upper_core_hours)
    # the last-attempt spend is the independent sum of the spans and carries its scope; no larger total is published
    spend = runtime.prepare_spend(prepare)
    for campaign in ("four_model", "resolution"):
        total = sum(span for key, (_, span) in expected.items() if key[0] == campaign)
        assert spend[campaign]["span_s"] == pytest.approx(total)
        assert "earlier attempts are not recorded" in spend[campaign]["scope"]
    assert not any(abs(v - 136.8) < 0.05 for entry in spend.values() for v in entry.values() if isinstance(v, float))


# --- hand-built edge cases -------------------------------------------------------------------------------


def jobs(rows):
    """A runtime table from (campaign, configuration, member, event, wall_s, tasks, cpus) rows."""
    frame = pd.DataFrame(
        rows, columns=["campaign", "configuration", "member", "event_id", "wall_s", "tasks", "cpus_per_task"]
    )
    frame["core_hours"] = frame["wall_s"] * frame["tasks"] * frame["cpus_per_task"] / 3600
    return frame


def steps(rows):
    """A preparation table from (campaign, member, event, prepare_s, stage) rows at 2 x 3 cores."""
    frame = pd.DataFrame(rows, columns=["campaign", "member", "event_id", "prepare_s", "stage"])
    frame["core_hours"] = frame["prepare_s"] * 6 / 3600
    return frame


def test_a_stage_gives_no_bound_beyond_its_own_event_and_chain():
    # one event whose step ran both sources beside one whose step ran one: the second never borrows the first
    table = jobs(
        [
            ("four_model", cfg, "", e, w, 4, 2)
            for e, w in (("a", 100.0), ("b", 200.0))
            for cfg in ("triton", "tritonloose")
        ]
        + [("four_model", "swmm", "", e, 50.0, 1, 2) for e in ("a", "b")]
    )
    prepare = steps([("four_model", "", "a", 30.0, "both"), ("four_model", "", "b", 400.0, "one_unidentified")])
    chain = runtime.chain_table(table, prepare).set_index(["configuration", "event_id"])
    for cfg in ("triton", "tritonloose"):
        assert chain.loc[(cfg, "a"), "status"] == "bounded" and chain.loc[(cfg, "a"), "upper_s"] == 130.0
        assert chain.loc[(cfg, "a"), "upper_core_hours"] == pytest.approx(100 * 8 / 3600 + 30 * 6 / 3600)
        assert chain.loc[(cfg, "b"), "status"] == "incomplete" and np.isnan(chain.loc[(cfg, "b"), "upper_s"])
        assert chain.loc[(cfg, "b"), "lower_s"] == 200.0  # still the measured job, not 200 + 400
    assert chain.loc[("swmm", "b"), "upper_s"] == 50.0 and chain.loc[("swmm", "b"), "status"] == "job_only"


@pytest.mark.parametrize(
    ("campaign", "stage", "configuration", "status"),
    [
        ("four_model", "hydrology", "triton", "bounded"),  # hydrology is the source TRITON needs
        ("four_model", "hydrology", "tritonloose", "incomplete"),  # but not the loosely coupled model's full source
        ("four_model", "both", "tritonloose", "bounded"),
        ("four_model", "unidentified", "tritonswmm", "incomplete"),
        ("resolution", "unidentified", "tritonswmm", "incomplete"),
        ("resolution", "cached", "tritonswmm", "incomplete"),
    ],
)
def test_each_stage_bounds_only_the_chains_whose_source_it_holds(campaign, stage, configuration, status):
    member = "t0p5" if campaign == "resolution" else ""
    table = jobs([(campaign, configuration, member, "a", 100.0, 4, 2)])
    chain = runtime.chain_table(table, steps([(campaign, member, "a", 10.0, stage)]))
    assert chain["status"].iloc[0] == status
    assert bool(chain["upper_s"].notna().iloc[0]) == (status == "bounded")


def test_a_zero_second_step_is_a_bound_equal_to_the_job_and_a_swmm_only_table_needs_no_step():
    chain = runtime.chain_table(
        jobs([("four_model", "triton", "", "a", 100.0, 4, 2)]), steps([("four_model", "", "a", 0.0, "both")])
    )
    assert chain["status"].iloc[0] == "bounded" and chain["upper_s"].iloc[0] == chain["lower_s"].iloc[0]
    empty = steps([("four_model", "", "a", 1.0, "both")]).iloc[0:0]
    alone = runtime.chain_table(jobs([("four_model", "swmm", "", "a", 70.0, 1, 2)]), empty)
    assert alone["status"].iloc[0] == "job_only" and alone["upper_s"].iloc[0] == 70.0


def test_prepare_stage_edges():
    stage = runtime.prepare_stage
    assert stage("four_model", 3, False) == "unidentified" and stage("four_model", 0, False) == "unidentified"
    assert stage("resolution", 2, False) == "unidentified" and stage("resolution", 0, False) == "unidentified"
    assert stage("resolution", 1, True) == "cached" and stage("four_model", 2, True) == "cached"
    assert stage("four_model", 1, False) == "one_unidentified" and stage("resolution", 1, False) == "hydrology"


def test_allocations_come_from_the_file_per_kind_for_jobs_and_for_the_step(tmp_path):
    root = build_root(tmp_path, stages=[(2, False)] * len(EVENTS))
    changed = json.loads(json.dumps(ALLOCATIONS))
    changed["four_model"].update(
        prepare={"tasks": 2, "cpus_per_task": 3},
        triton={"tasks": 3, "cpus_per_task": 5},
        tritonswmm={"tasks": 2, "cpus_per_task": 7},
        tritonloose={"tasks": 6, "cpus_per_task": 1},
        swmm={"tasks": 1, "cpus_per_task": 3},
    )
    (root / "allocations.json").write_text(json.dumps(changed), encoding="utf-8")
    table, prepare = runtime.runtime_table(root, EVENTS), runtime.prepare_table(root, EVENTS)
    chain = runtime.chain_table(table, prepare)
    four = chain[chain["campaign"] == "four_model"]
    for configuration, cores in (("triton", 15), ("tritonswmm", 14), ("tritonloose", 6), ("swmm", 3)):
        rows = four[four["configuration"] == configuration]
        np.testing.assert_allclose(rows["lower_core_hours"], rows["wall_s"] * cores / 3600)
        if configuration != "swmm":
            np.testing.assert_allclose(
                rows["upper_core_hours"], rows["wall_s"] * cores / 3600 + rows["prepare_s"] * 6 / 3600
            )
    assert runtime.prepare_spend(prepare)["four_model"]["allocation"] == "requested 2 x 3 cores"


def test_summary_groups_are_never_pooled_and_total_exactly_their_own_events():
    rows = [
        ("four_model", cfg, "", e, w, 4, 2) for cfg in ("triton", "tritonswmm") for e, w in (("a", 10.0), ("b", 30.0))
    ]
    chain = runtime.chain_table(
        jobs(rows), steps([("four_model", "", "a", 5.0, "both"), ("four_model", "", "b", 7.0, "both")])
    )
    summary = runtime.chain_summary(chain)
    assert list(summary["configuration"]) == ["triton", "tritonswmm"] and list(summary["events"]) == [2, 2]
    for row in summary.itertuples(index=False):
        assert row.total_lower_s == 40.0 and row.total_upper_s == 40.0 + 12.0  # each chain's own events only
        assert row.median_lower_s == 20.0 and row.median_upper_s == 26.0


# --- figure designs on hand-built records ---------------------------------------------------------------------


def roster_chain():
    cfgs = ("triton", "tritonloose", "tritonswmm")
    events = [f"e{i}" for i in range(6)]
    wall = {"triton": 1000.0, "tritonloose": 900.0, "tritonswmm": 1400.0}
    rows = [("four_model", c, "", e, wall[c] + 10 * i, 4, 2) for c in cfgs for i, e in enumerate(events)]
    rows += [
        ("resolution", "tritonswmm", m, e, 2700.0 / k + 10 * i, 4, 2)
        for k, m in enumerate(("full", "t0p5"), 1)
        for i, e in enumerate(events)
    ]
    stages = ["both", "both", "one_unidentified", "one_unidentified", "one_unidentified", "cached"]
    prepare = [("four_model", "", e, 1500.0 + i, s) for i, (e, s) in enumerate(zip(events, stages, strict=True))]
    prepare += [("resolution", m, e, 100.0 + i, "hydrology") for m in ("full", "t0p5") for i, e in enumerate(events)]
    return runtime.chain_table(jobs(rows), steps(prepare))


@pytest.mark.parametrize(("view", "suffix"), [("wall", "s"), ("core", "core_hours")])
def test_chain_figure_segments_span_the_median_job_to_the_median_job_plus_step_inside_the_axis(view, suffix):
    chain = roster_chain()
    summary = runtime.chain_summary(chain)
    summary = summary[summary["status"] != "job_only"].reset_index(drop=True)
    ax = runtime.chain_bounds_figure(chain, view=view).axes[0]
    bounded = summary[summary["status"] == "bounded"]
    segments = sorted(
        (float(s[0][0]), float(s[1][0])) for collection in ax.collections for s in collection.get_segments()
    )
    want = sorted(zip(bounded[f"median_lower_{suffix}"], bounded[f"median_upper_{suffix}"], strict=True))
    np.testing.assert_allclose(segments, want)
    incomplete = summary[summary["status"] == "incomplete"]
    open_marks = sorted(
        float(line.get_xdata()[0])
        for line in ax.get_lines()
        if line.get_marker() == "o" and line.get_markerfacecolor() == "none"
    )
    np.testing.assert_allclose(open_marks, sorted(incomplete[f"median_lower_{suffix}"]))  # a lower bound only
    low, high = ax.get_xlim()
    assert low <= summary[f"median_lower_{suffix}"].min() and high >= bounded[f"median_upper_{suffix}"].max()


def test_speedup_bars_with_a_configuration_missing_for_a_member_keep_each_bar_on_its_member():
    rows = [("tritonswmm", "full", "e", 1.0)] * 11
    rows += [("tritonswmm", "t0p5", "e", float(v)) for v in range(1, 12)]  # median 6, 10th 2, 90th 10
    rows += [("swmm", "t0p5", "e", float(v)) for v in range(2, 13)]  # median 7, 10th 3, 90th 11; none for "full"
    ax = runtime.speedup_bars_figure(
        pd.DataFrame(rows, columns=["configuration", "member", "event_id", "speedup"])
    ).axes[0]
    assert [t.get_text() for t in ax.get_xticklabels()] == ["Full network", "0.50 m²"]
    bars = sorted((round(p.get_x() + p.get_width() / 2), p.get_height()) for p in ax.patches)
    assert bars == [(0, 1.0), (1, 6.0), (1, 7.0)]  # swmm has no bar under "full"
    spans = sorted(
        (float(lo), float(hi))
        for container in ax.containers
        if isinstance(container, mpl.container.ErrorbarContainer)
        for lo, hi in (seg[:, 1] for seg in container.lines[2][0].get_segments())
    )
    assert spans == [(1.0, 1.0), (2.0, 10.0), (3.0, 11.0)]
    assert ax.get_ylim()[0] <= 0.0 and ax.get_ylim()[1] >= 11.0  # bars rise from zero and the whiskers fit
