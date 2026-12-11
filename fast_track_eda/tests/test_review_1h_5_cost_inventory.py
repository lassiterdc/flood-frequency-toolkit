"""1h.5: independent canonical inventory, validation and real-record figure layout."""

import base64
import hashlib
import io
import json
import re
import warnings
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.font_manager import FontProperties
from PIL import Image

from fast_track_eda import runtime
from fast_track_eda.figures import FIGURE_STYLE, figure_png
from fast_track_eda.tests.test_review_1h_4_chain_cost import RETAINED

# Published 13-product inventory, not derived from PRODUCT_VIEWS.
OLD = (
    ("runtime-four-model", "wall"),
    ("runtime-four-model", "core"),
    ("runtime-resolution", "wall"),
    ("runtime-resolution", "core"),
    ("runtime-all-configurations", "wall"),
    ("runtime-all-configurations", "core"),
    ("runtime-accumulated", "wall"),
    ("runtime-accumulated", "core"),
    ("runtime-speedup", "wall"),
    ("runtime-triton-split", "wall"),
    ("runtime-cross-campaign", "core"),
    ("runtime-depth-fidelity", "core"),
    ("runtime-bottleneck-fidelity", "core"),
)
NEW = (("runtime-chain-bounds", "wall"), ("runtime-chain-bounds", "core"), ("runtime-speedup-bars", "wall"))
ORDER = (*OLD[:8], *NEW[:2], OLD[8], NEW[2], *OLD[9:])

# A legitimate image MIME payload for structural validator fixtures.
with io.BytesIO() as buffer:
    Image.new("RGB", (1, 1), "white").save(buffer, format="PNG")
    PNG = base64.b64encode(buffer.getvalue()).decode("ascii")


def cell_id(kind, view):
    serialized = json.dumps([kind, [view], None]).encode("utf-8")
    return f"{kind}-{hashlib.sha256(serialized).hexdigest()[:20]}"


def test_all_product_identities_and_relative_order():
    expected = [(cell_id(kind, view), kind, (view,)) for kind, view in ORDER]
    assert [(p.cell_id, p.kind, p.key) for p in runtime.runtime_notebook_products()] == expected
    assert [cell_id(*key) for key in NEW] == [
        "runtime-chain-bounds-7c513e8c28ae5256dcf4",
        "runtime-chain-bounds-98829ac2b906349f9f06",
        "runtime-speedup-bars-9e1c4a58cf192c5fa238",
    ]


def code_cell(cid, data):
    return {
        "cell_type": "code",
        "id": cid,
        "execution_count": 1,
        "source": "pass",
        "metadata": {},
        "outputs": [{"output_type": "display_data", "data": data, "metadata": {}}],
    }


def notebook_payload():
    # Three events, one resolution member, one known four-model stage and two unknown.
    # No call to the producer of the fields being validated.
    summary = []
    groups = {}
    for campaign, config, member, name, allocation, needs in (
        ("four_model", "swmm", "", "SWMM", "1 x 2", ""),
        ("four_model", "triton", "", "TRITON", "4 x 2", "hydrology"),
        ("four_model", "tritonloose", "", "TRITON-loose", "4 x 2", "full_swmm"),
        ("four_model", "tritonswmm", "", "TRITON-SWMM", "4 x 2", "hydrology"),
        ("resolution", "swmm", "full", "SWMM", "4 x 2", ""),
        ("resolution", "tritonswmm", "full", "TRITON-SWMM", "4 x 2", "hydrology"),
    ):
        label = f"{name}, {'four-model' if campaign == 'four_model' else 'resolution'} campaign"
        if member:
            label += ", Full network"
        label += f", requested {allocation} cores"
        groups[label] = 3
        if not needs:
            stages = [("", "job_only", 3)]
        elif campaign == "four_model":
            stages = [("both", "bounded", 1), ("one_unidentified", "incomplete", 1), ("cached", "incomplete", 1)]
        else:
            stages = [("hydrology", "bounded", 3)]
        for stage, status, count in stages:
            row = dict(
                campaign=campaign, configuration=config, member=member, label=label, needs=needs,
                stage=stage, status=status, events=count,
            )
            job_cores = 2 if allocation == "1 x 2" else 8
            for measure, factor in (("total", count), ("median", 1)):
                for unit, job, span in (("s", 100, 20), ("core_hours", 100 * job_cores / 3600, 20 / 3600)):
                    row[f"{measure}_lower_{unit}"] = job * factor
                    row[f"{measure}_upper_{unit}"] = (
                        None if status == "incomplete" else (job + (span if status == "bounded" else 0)) * factor
                    )
            summary.append(row)
    spend = {
        campaign: dict(
            steps=3, span_s=60, span_hours=60 / 3600, core_hours=60 / 3600,
            allocation="requested 1 x 1 cores", stages=stages, scope=runtime.LAST_ATTEMPT_SCOPE,
        )
        for campaign, stages in (
            ("four_model", {"both": 1, "one_unidentified": 1, "cached": 1}),
            ("resolution", {"hydrology": 3}),
        )
    }
    provenance = dict(
        manifest_sha256="a" * 64, coverage=dict(groups=groups, prepare_steps=dict(four_model=3, resolution=3)),
        receipt_check="passed", readiness_check="passed", notebook_03={"targets": [2, 5]},
        bundle_digests={"full": "b" * 64}, preparation_spend=spend, chain_summary=summary,
    )
    cells = [
        {"id": "intro", "cell_type": "markdown", "metadata": {},
         "source": "one-off improvisation, not prior art, no design momentum"},
        code_cell("provenance", {"application/json": provenance}),
    ]
    cells += [code_cell(cell_id(*key), {"image/png": PNG, "text/plain": "<Figure>"}) for key in ORDER]
    return {"cells": cells, "nbformat": 4, "nbformat_minor": 5, "metadata": {}}, provenance


def validate(tmp_path, payload):
    path = tmp_path / "05.ipynb"
    path.write_text(json.dumps(payload), encoding="utf-8")
    runtime.check_cost_notebook(path, expected_events=3, prepare_steps={"four_model": 3, "resolution": 3})


def test_independently_authored_notebook_inventory_passes(tmp_path):
    payload, _ = notebook_payload()
    validate(tmp_path, payload)


@pytest.mark.parametrize("key", NEW)
def test_missing_product_is_refused(tmp_path, key):
    payload, _ = notebook_payload()
    payload["cells"] = [c for c in payload["cells"] if c["id"] != cell_id(*key)]
    with pytest.raises(ValueError, match="missing product image"):
        validate(tmp_path, payload)


@pytest.mark.parametrize(
    "mutation",
    [
        "extra", "stream", "mime", "reorder", "no_spend", "no_summary", "scope", "stage",
        "spend_count", "span", "duplicate", "count", "needs", "status", "negative_lower",
        "incomplete_zero", "incomplete_missing", "bounded_null", "bounded_less", "job_unequal",
    ],
)
def test_inconsistent_notebook_is_refused(tmp_path, mutation):
    payload, prov = notebook_payload()
    cells = payload["cells"]
    spend = prov["preparation_spend"]["four_model"]
    summary = prov["chain_summary"]
    incomplete = next(r for r in summary if r["status"] == "incomplete")
    bounded = next(r for r in summary if r["status"] == "bounded")
    job = next(r for r in summary if r["status"] == "job_only")
    if mutation == "extra":
        cells.append(code_cell("runtime-unknown", {"image/png": PNG}))
    elif mutation == "stream":
        cells[-1]["outputs"].append({"output_type": "stream", "text": "", "name": "stdout"})
    elif mutation == "mime":
        cells[-1]["outputs"][0]["data"]["application/json"] = {"unexpected": True}
    elif mutation == "reorder":
        cells[-1], cells[-2] = cells[-2], cells[-1]
    elif mutation in ("no_spend", "no_summary"):
        del prov["preparation_spend" if mutation == "no_spend" else "chain_summary"]
    elif mutation == "scope":
        spend["scope"] = "complete historical spend"
    elif mutation == "stage":
        spend["stages"] = {"hydrology": 3}
    elif mutation == "spend_count":
        spend["stages"]["both"] += 1
    elif mutation == "span":
        spend["span_s"] = -1
    elif mutation == "duplicate":
        summary.append(dict(incomplete))
    elif mutation == "count":
        incomplete["events"] += 1
    elif mutation == "needs":
        bounded["needs"] = ""
    elif mutation == "status":
        incomplete["status"] = "bounded"
    elif mutation == "negative_lower":
        bounded["median_lower_s"] = -1
    elif mutation == "incomplete_zero":
        incomplete["median_upper_core_hours"] = 0
    elif mutation == "incomplete_missing":
        del incomplete["total_upper_core_hours"]
    elif mutation == "bounded_null":
        bounded["median_upper_core_hours"] = None
    elif mutation == "bounded_less":
        bounded["total_upper_s"] = 0
    elif mutation == "job_unequal":
        job["total_upper_core_hours"] += 1
    with pytest.raises(ValueError):
        validate(tmp_path, payload)


def assert_rendered(fig, *, raw_canvas=True):
    FigureCanvasAgg(fig)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        fig.savefig(io.BytesIO(), format="png")
    renderer = fig.canvas.get_renderer()
    undrawn = set()
    for ax in fig.axes:
        for axis, limits in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
            undrawn.update(id(t.label1) for t in axis.get_major_ticks() if not min(limits) <= t.get_loc() <= max(limits))
        ticks = [t.get_window_extent(renderer) for t in ax.get_yticklabels() if t.get_visible() and id(t) not in undrawn]
        assert not any(a.overlaps(b) for i, a in enumerate(ticks) for b in ticks[i + 1:]), fig.get_label()
    for text in fig.findobj(mpl.text.Text):
        if not text.get_visible() or not text.get_text() or id(text) in undrawn:
            continue
        assert text.get_fontsize() >= 12, (fig.get_label(), text.get_text())
        if raw_canvas:
            box = text.get_window_extent(renderer)
            assert box.x0 >= -1 and box.y0 >= -1 and box.x1 <= fig.bbox.x1 + 1 and box.y1 <= fig.bbox.y1 + 1, (
                fig.get_label(), text.get_text(), box.bounds,
            )
        for match in re.finditer(r"\d+ x \d+ cores", text.get_text()):
            assert text.get_text()[:match.start()].endswith("requested "), text.get_text()
    for legend in fig.legends:
        boxes = [t.get_window_extent(renderer) for t in legend.get_texts()]
        assert not any(a.overlaps(b) for i, a in enumerate(boxes) for b in boxes[i + 1:]), fig.get_label()


def assert_notebook_png(fig):
    # The notebook crops to tight content, with a transparent 4px outer margin.
    with warnings.catch_warnings(), mpl.rc_context(FIGURE_STYLE):
        warnings.simplefilter("error", UserWarning)
        with Image.open(io.BytesIO(figure_png(fig))) as image:
            alpha = np.asarray(image.convert("RGBA"))[:, :, 3]
    assert not (alpha[0].any() or alpha[-1].any() or alpha[:, 0].any() or alpha[:, -1].any()), fig.get_label()
    return alpha.shape[1]


@pytest.mark.skipif(not RETAINED.is_dir(), reason="the retained estate records are not on this machine")
def test_real_runtime_roster_draws_at_readable_size_and_reports_observed_span():
    events = sorted({p.stem.split("evt-")[1] for p in (RETAINED / "four_model/walltime").glob("*.jsonl")})
    runtime.check_manifest(RETAINED)
    table = runtime.runtime_table(RETAINED, events)
    prepare = runtime.prepare_table(RETAINED, events)
    chain = runtime.chain_table(table, prepare)
    speedups = runtime.speedup_table(table)
    figures = [
        runtime.per_event_cost_figure(table, campaign=campaign, view=view)
        for campaign in ("four_model", "resolution")
        for view in ("wall", "core")
    ]
    figures.extend(runtime.all_configurations_figure(table, view=view) for view in ("wall", "core"))
    accumulated = [runtime.accumulated_cost_figure(table, prepare, view=view) for view in ("wall", "core")]
    bounds = [runtime.chain_bounds_figure(chain, view=view) for view in ("wall", "core")]
    figures += [
        *accumulated, *bounds, runtime.speedup_figure(speedups), runtime.speedup_bars_figure(speedups),
        runtime.cross_campaign_figure(table),
    ]
    for fig in figures:
        assert_rendered(fig)
    for fig in accumulated:
        labels = [t.get_text() for t in fig.axes[0].get_yticklabels()]
        prep = [name for name in labels if name.startswith("Preparation")]
        assert len(prep) == 2 and all("Observed last-attempt span" in name for name in prep)
        hatch = [p for p in fig.axes[0].patches if p.get_hatch()]
        assert len(hatch) == 2 and all(p.get_x() == 0 for p in hatch)
    for fig in (*accumulated, *bounds):
        renderer = fig.canvas.get_renderer()
        ax = fig.axes[0]
        widths = [
            renderer.get_text_width_height_descent(line, FontProperties(size=12), ismath=False)[0] / fig.dpi
            for text in ax.get_yticklabels()
            for line in text.get_text().splitlines()
        ]
        assert fig.get_figwidth() == pytest.approx(max(10, max(widths) + 5))
        assert ax.get_window_extent(renderer).width / fig.bbox.width > 0.4
    for fig in bounds:
        assert [t.get_text() for t in fig.legends[0].get_texts()] == [
            "Lower: job", "Upper: job + span", "Lower only: stage unknown",
        ]
    # Re-applying the old width to the unchanged row text crowds out the value axis.
    fig = accumulated[0]
    width = fig.get_figwidth()
    fraction = fig.axes[0].get_window_extent(fig.canvas.get_renderer()).width / fig.bbox.width
    old = runtime.accumulated_cost_figure(table, prepare, view="wall")
    old.set_figwidth(10)
    old.canvas.draw()
    old_fraction = old.axes[0].get_window_extent(old.canvas.get_renderer()).width / old.bbox.width
    print(
        f"actual roster: width={width:.5f}in axes={fraction:.4f} vs {old_fraction:.4f}; "
        f"fixed 8.4in slide = {12 * 8.4 / width:.4f}pt"
    )
    assert old_fraction < 0.4 < fraction
    for fig in figures:
        assert_notebook_png(fig)


@pytest.mark.skipif(not RETAINED.is_dir(), reason="the retained estate records are not on this machine")
def test_real_triton_split_and_fidelity_layout():
    events = sorted({p.stem.split("evt-")[1] for p in (RETAINED / "four_model/walltime").glob("*.jsonl")})
    table = runtime.runtime_table(RETAINED, events)
    receipt = RETAINED.parent / "norfolk_observed_combined/tree_receipt.json"
    combined = Path(json.loads(receipt.read_text())["local_path"])
    store = Path.home() / "data/readiness_view"
    splits = {}
    for campaign, config, member in table.groupby(["campaign", "configuration", "member"]).groups:
        if config == "swmm":
            continue
        tree = combined if campaign == "four_model" else store / "members" / f"member_{member}" / "analysis_datatree.zarr"
        if not tree.is_dir():
            pytest.skip("retained performance summaries are unavailable")
        family = {"triton": "triton_only", "tritonloose": "triton_loose", "tritonswmm": "tritonswmm"}[config]
        rows = table[(table.campaign == campaign) & (table.configuration == config) & (table.member == member)]
        label = runtime.group_label(table, campaign, config, member)
        splits[label] = runtime.triton_split(tree, family, dict(zip(rows.event_id, rows.wall_s, strict=True)))
    split = runtime.triton_split_figure(splits)
    assert_rendered(split)
    assert_notebook_png(split)

    costs = runtime.member_core_hours(table)
    # Layout fixtures only: actual retained costs, the previously printed (rounded)
    # rank agreement values, and representative depth values. No depth recomputation.
    rank = {
        "full": [1.0] * 4,
        "t0p05": [1.0, 1.0, 0.999, 0.999],
        "t0p1": [0.999, 0.998, 0.998, 0.996],
        "t0p2": [0.988, 0.986, 0.985, 0.984],
        "t0p5": [0.980, 0.979, 0.980, 0.982],
        "t1p0": [0.963, 0.964, 0.966, 0.970],
    }
    median = {m: [i * 0.005, i * 0.006, i * 0.007, i * 0.008] for i, m in enumerate(costs)}
    p90 = {m: [v * 2 for v in vals] for m, vals in median.items()}
    for fidelity, ylabel in (
        ({"rank agreement": rank}, "Rank agreement with the full network"),
        ({"median": median, "90th percentile": p90}, "Absolute X-year depth difference to the full network (m)"),
    ):
        fig = runtime.cost_fidelity_figure(costs, fidelity, (1, 2, 5, 10), ylabel=ylabel)
        assert fig.get_supxlabel() == "Median per-event TRITON-SWMM core-hours at requested allocation"
        # The raw source canvas can have a tick fractionally outside its edge;
        # the notebook output is tight-cropped and this is the image being judged.
        assert_rendered(fig, raw_canvas=False)
        assert_notebook_png(fig)
