import hashlib
import json
import math

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import zarr

from fast_track_eda import bottleneck
from fast_track_eda.bootstrap import EventRecord, VenueDecisionRequired
from fast_track_eda.bottleneck import (
    check_heads,
    duration_proxy,
    head_difference,
    head_difference_frequency,
    head_layout_problem,
    head_price,
    proxy_minimum_return_period,
)
from fast_track_eda.bundle import MANIFEST_FILE, NetworkBundle, load_network
from fast_track_eda.config import load_config
from fast_track_eda.hazard import return_period_axis
from fast_track_eda.raw_tree import add_digests, head_array_paths, write_receipt
from fast_track_eda.tests.test_raw_tree import build_shared_tree, build_tree, head_values, write_validation

TIGHT, LOOSE = "tritonswmm", "swmm_only"
LINK_FROM, LINK_TO = ["N1", "N3"], ["N3", "N1"]
BIG_BUDGET = 10**9


@pytest.fixture
def combined(bundle_factory):
    config_path, config = bundle_factory(network=True)
    with load_network(config) as network:
        ids = list(network.events["event_id"])
    return {"config": config_path, "manifest": config.bundle_dir / MANIFEST_FILE, "ids": ids}


@pytest.fixture
def config_path(combined):
    return combined["config"]


@pytest.fixture
def receipted(tmp_path, combined):
    def make(name="tree", *, manifest=None, **tree_options):
        manifest = manifest or combined["manifest"]
        itemize = tmp_path / "rsync.txt"
        itemize.write_text("", encoding="utf-8")
        tree = build_tree(tmp_path / f"{name}.zarr", **({"event_ids": combined["ids"]} | tree_options))
        validation = write_validation(tmp_path / f"{name}_validation.md", manifest)
        out = tmp_path / f"{name}_receipt.json"
        write_receipt("combined", tree, manifest, validation, itemize, out)
        return tree, out

    return make


def decide(tree, out, config):
    assert check_heads(out, tree, config=config) == "available"
    add_digests(out, tree, list(head_array_paths()))


def read_head(tree, out, family=TIGHT, **options):
    return head_difference(tree, out, family, LINK_FROM, LINK_TO, memory_budget_bytes=options.get("budget", BIG_BUDGET))


def test_hand_worked_signed_difference_ignores_the_padding_step(receipted, config_path):
    tree, out = receipted()
    decide(tree, out, config_path)
    # Event 1, link N1 to N3: heads (8, 7) at N1 and (10, 10) at N3 give (-2, -3), so -2. The padding step
    # (100 at N1, 0 at N3) would give +100 if it were read. Node ids are stored as N2, N1, N3.
    result = read_head(tree, out)
    assert result.shape == (2, 2)
    np.testing.assert_array_equal(result, [[-2.0, 3.0], [3.0, -1.0]])
    swapped = head_difference(tree, out, TIGHT, LINK_TO, LINK_FROM, memory_budget_bytes=BIG_BUDGET)
    np.testing.assert_array_equal(swapped, result[:, ::-1])
    np.testing.assert_array_equal(read_head(tree, out, LOOSE), result)


def test_an_event_with_no_valid_step_is_ineligible(receipted, config_path):
    elapsed = np.array([[0.0, 60.0, np.nan], [np.nan, np.nan, np.nan]])
    tree, out = receipted(elapsed=elapsed)
    decide(tree, out, config_path)
    result = read_head(tree, out)
    np.testing.assert_array_equal(result[0], [-2.0, 3.0])
    assert np.isnan(result[1]).all()


def test_the_head_reader_prices_one_plane_and_the_link_buffer(receipted, config_path):
    tree, out = receipted()
    decide(tree, out, config_path)
    price = head_price(n_nodes=3, n_links=2, n_time=3)
    assert price.total == (3 * 3 + 2 * 3) * 8
    read_head(tree, out, budget=price.total)
    with pytest.raises(VenueDecisionRequired) as refused:
        read_head(tree, out, budget=price.total - 1)
    assert refused.value.envelope == price
    # DR-26's sizes for the combined tree: 1,133 nodes, 1,145 links, 2,173 steps.
    priced = head_price(1133, 1145, 2173)
    assert (priced.resident_inputs, priced.tile_scratch) == (19_696_072, 19_904_680)


def test_the_head_reader_refuses_before_reading_for_an_unavailable_or_changed_receipt(receipted, config_path):
    no_head, no_head_out = receipted("nohead", with_head=(TIGHT,))
    assert check_heads(no_head_out, no_head, config=config_path).startswith("unavailable: ")
    with pytest.raises(ValueError, match="not available"):
        read_head(no_head, no_head_out)

    tree, out = receipted()
    decide(tree, out, config_path)
    chunk = next(path for path in (tree / head_array_paths()[0]).iterdir() if not path.name.startswith("."))
    chunk.write_bytes(chunk.read_bytes() + b"\0")
    with pytest.raises(ValueError, match="digests"):
        read_head(tree, out)


def test_the_head_reader_names_a_missing_link_end_node(receipted, config_path):
    tree, out = receipted()
    decide(tree, out, config_path)
    with pytest.raises(ValueError, match="'N9'"):
        head_difference(tree, out, TIGHT, ["N1", "N9"], ["N3", "N1"], memory_budget_bytes=BIG_BUDGET)
    with pytest.raises(ValueError, match="family"):
        head_difference(tree, out, "triton_only", LINK_FROM, LINK_TO, memory_budget_bytes=BIG_BUDGET)


@pytest.mark.parametrize(
    ("options", "reason"),
    [
        ({"units": "ft"}, "units"),
        ({"units": None}, None),
        ({"elapsed": np.array([[0.0, np.nan, 60.0], [0.0, 60.0, 120.0]])}, "not trailing"),
        ({"elapsed": np.array([[60.0, 0.0, np.nan], [0.0, 60.0, 120.0]])}, "decreases"),
        ({"elapsed": np.full((2, 3), np.nan)}, "every time step"),
        ({"with_head": ()}, "absent"),
    ],
)
def test_check_heads_records_the_reason_and_never_fails_on_unusable_heads(receipted, config_path, options, reason):
    tree, out = receipted(**options)
    value = check_heads(out, tree, config=config_path)
    assert json.loads(out.read_text(encoding="utf-8"))["head_difference"] == value
    if reason is None:  # no recorded units is accepted
        assert value == "available"
    else:
        assert value.startswith("unavailable: ") and reason in value


def test_check_heads_takes_the_order_and_link_ends_from_the_config_bundle(receipted, combined, capsys):
    ids, config_path = combined["ids"], combined["config"]
    tree, out = receipted("ok")
    assert check_heads(out, tree, config=config_path) == "available"

    # Permuted against events.csv, though equal to the tree's own swmm_node summary event_id.
    tree, out = receipted("permuted", event_ids=ids[::-1])
    assert "events.csv" in check_heads(out, tree, config=config_path)

    # N2 is a link end of the geometry; a head tree without it is unavailable.
    tree, out = receipted("short", node_ids=("N1",), heads=head_values()[:, :1])
    assert "link end nodes" in check_heads(out, tree, config=config_path)

    tree, out = receipted("cli")
    bottleneck.main(["--check-heads", str(out), str(tree), "--config", str(config_path)])
    assert "head_difference: available" in capsys.readouterr().out


def test_check_heads_refuses_a_config_whose_manifest_differs_from_the_receipt(receipted, config_path, tmp_path, capsys):
    other = tmp_path / "OTHER_MANIFEST.json"
    other.write_text('{"another": "manifest"}', encoding="utf-8")
    tree, out = receipted(manifest=other)
    before = out.read_bytes()
    with pytest.raises(ValueError, match="manifest_sha256"):
        check_heads(out, tree, config=config_path)
    with pytest.raises(SystemExit) as refused:
        bottleneck.main(["--check-heads", str(out), str(tree), "--config", str(config_path)])
    assert refused.value.code == 1
    assert "manifest_sha256" in capsys.readouterr().err
    assert out.read_bytes() == before


def test_check_heads_requires_the_config(receipted, capsys):
    tree, out = receipted()
    with pytest.raises(SystemExit) as refused:
        bottleneck.main(["--check-heads", str(out), str(tree)])
    assert refused.value.code == 2
    assert "--config" in capsys.readouterr().err
    with pytest.raises(TypeError):
        check_heads(out, tree)
    assert "head_difference" not in json.loads(out.read_text(encoding="utf-8"))


def test_check_heads_refuses_a_changed_identity_as_an_error(receipted, config_path, combined):
    tree, out = receipted()
    changed = build_tree(tree.with_name("changed.zarr"), analysis_id="another_experiment", event_ids=combined["ids"])
    with pytest.raises(ValueError, match="analysis_id"):
        check_heads(out, changed, config=config_path)
    assert "head_difference" not in json.loads(out.read_text(encoding="utf-8"))


@pytest.mark.parametrize(("array", "dimension"), [("node_id", "node_id"), ("elapsed_s", "time")])
def test_a_head_array_whose_length_conflicts_with_head_is_unavailable_not_an_error(
    receipted, config_path, array, dimension
):
    tree, out = receipted()
    group = zarr.open_group(str(tree), mode="r+", use_consolidated=False)[f"{TIGHT}/swmm_node/timeseries"]
    if array == "node_id":
        del group[array]
        longer = group.create_array(array, shape=(4,), dtype="<U8")
        longer[:] = ["N2", "N1", "N3", "N4"]
        longer.attrs["_ARRAY_DIMENSIONS"] = [dimension]
    else:
        group[array].resize((2, 4))  # one more time step than head holds
    value = check_heads(out, tree, config=config_path)
    assert value.startswith("unavailable: ") and TIGHT in value
    assert json.loads(out.read_text(encoding="utf-8"))["head_difference"] == value


def record(n_events):
    events = pd.DataFrame({"event_id": [f"e{i}" for i in range(n_events)], "year": range(2001, 2001 + n_events)})
    return EventRecord("combined", tuple(range(2001, 2001 + n_events)), events)


def test_head_difference_frequency_ranks_columns_and_differences_them(receipted):
    tight = np.array([[1.0, 5.0], [2.0, np.nan], [3.0, 7.0], [4.0, 8.0]])
    loose = tight - 1.0
    # Four events over four years rank at 1.25, 1.667, 2.5 and 5 years, so the 2.5-year value is the third.
    families, contrasts = head_difference_frequency(
        "combined", record(4), tight, loose, targets=(2.5,), seed=3, n_samples=8, ci_alpha=0.2
    )
    assert families[TIGHT].point[0, 0] == 3.0 and families[LOOSE].point[0, 0] == 2.0
    assert np.isnan(families[TIGHT].point[0, 1])  # a column with an ineligible event leaves the domain
    ((key, difference),) = contrasts.items()
    assert key == (("combined", TIGHT), ("combined", LOOSE))
    assert difference.point[0, 0] == 1.0 and np.isnan(difference.point[0, 1])


def network_bundle(link_full, node_surcharged, link_ends, nodes=("N1", "N2")):
    n_events = len(link_full)
    links = list(link_ends)
    return NetworkBundle(
        path="synthetic",
        families=(TIGHT,),
        groups={
            f"/{TIGHT}/swmm_link": xr.Dataset(
                {"hours_full_both_ends": (("event", "link_id"), np.asarray(link_full, dtype=float))},
                coords={"link_id": links},
            ),
            f"/{TIGHT}/swmm_node": xr.Dataset(
                {"hours_surcharged": (("event", "node_id"), np.asarray(node_surcharged, dtype=float))},
                coords={"node_id": list(nodes)},
            ),
        },
        geometry=xr.Dataset(
            {
                "link_from": ("link", [ends[0] for ends in link_ends.values()]),
                "link_to": ("link", [ends[1] for ends in link_ends.values()]),
            },
            coords={"link_id": ("link", links)},
        ),
        events=pd.DataFrame({"event_id": [f"e{i}" for i in range(n_events)]}),
        coverage_years=tuple(range(2001, 2001 + n_events)),
    )


def proxy_fixture():
    # Links: A N1 to N2, B N2 to N1, C N1 to N2 without full flow, D with an unknown end node.
    ends = {"A": ("N1", "N2"), "B": ("N2", "N1"), "C": ("N1", "N2"), "D": ("N1", "N9")}
    full = [[1, 1, 0, 1], [1, 1, 0, 1], [0, 1, 0, 1], [2, 1, 0, 1]]
    surcharged = [[2, 0], [np.nan, 0], [1, 0], [3, 0]]  # N1 and N2 by event; the absent N1 row counts as zero
    return network_bundle(full, surcharged, ends)


def test_duration_proxy_true_false_and_absent_cases():
    proxy = duration_proxy(proxy_fixture(), TIGHT)
    # A: full flow, upstream surcharged and downstream not in events 0 and 3 only (event 1's absent N1 row is 0,
    # event 2 has no full flow). B has its surcharged node downstream. C never has full flow.
    np.testing.assert_array_equal(proxy[:, 0], [1, 0, 0, 1])
    np.testing.assert_array_equal(proxy[:, 1], [0, 0, 0, 0])
    np.testing.assert_array_equal(proxy[:, 2], [0, 0, 0, 0])
    assert np.isnan(proxy[:, 3]).all()  # N9 is not in the node group: the value is absent


def test_a_downstream_node_that_surcharges_clears_the_proxy():
    bundle = network_bundle([[1], [1]], [[2, 0], [2, 1]], {"A": ("N1", "N2")})
    np.testing.assert_array_equal(duration_proxy(bundle, TIGHT)[:, 0], [1, 0])


def test_proxy_minimum_return_period_uses_the_landed_exceedance_formula():
    proxy = duration_proxy(proxy_fixture(), TIGHT)
    result = proxy_minimum_return_period(proxy, n_years=4)
    axis = return_period_axis(4, 4)
    assert result[0] == axis[4 - 2]  # two exceeding events: the least severe of them
    assert math.isinf(result[1]) and result[1] > 0 and math.isinf(result[2])
    assert np.isnan(result[3])
    assert proxy_minimum_return_period(np.ones((4, 1)), 4)[0] == axis[0]


def test_duration_proxy_reads_a_loaded_network_bundle(bundle_factory):
    config_path, _ = bundle_factory(network=True)
    with load_network(load_config(config_path)) as network:
        proxy = duration_proxy(network, TIGHT)
        n_events, n_links = len(network.events), network.geometry.sizes["link"]
    assert proxy.shape == (n_events, n_links)
    assert set(np.unique(proxy[np.isfinite(proxy)])) <= {0.0, 1.0}


@pytest.fixture
def shared_receipted(tmp_path, combined):
    """Receipt a prebuilt tree against the combined bundle."""

    def make(tree):
        itemize = tmp_path / "rsync.txt"
        itemize.write_text("", encoding="utf-8")
        validation = write_validation(tmp_path / f"{tree.stem}_validation.md", combined["manifest"])
        out = tmp_path / f"{tree.stem}_receipt.json"
        write_receipt("combined", tree, combined["manifest"], validation, itemize, out)
        return out

    return make


def recorded(out):
    return json.loads(out.read_text(encoding="utf-8"))["head_difference"]


def edit(name, *, dims=None, values=None, units=None):
    def apply(spec):
        old_dims, old_values, attrs = spec[name]
        spec[name] = [
            dims or old_dims,
            old_values if values is None else values,
            attrs | ({"units": units} if units else {}),
        ]

    return apply


def drop(name):
    return lambda spec: spec.pop(name)


def nan_at(event, node, step):
    def apply(spec):
        spec["head"][1][event, node, step] = np.nan

    return apply


def set_at(event, node, step, value):
    def apply(spec):
        spec["head"][1][event, node, step] = value

    return apply


def all_nan_step(event, step):
    def apply(spec):
        spec["head"][1][event, :, step] = np.nan

    return apply


def all_nan_event(event):
    def apply(spec):
        spec["head"][1][event] = np.nan

    return apply


IDS = ("e1", "e2")
# (id, T51 row, mutation of the shared twin S's tritonswmm group). Node order is N2, N1, N3.
ARMS = [
    ("r1", 1, drop("event_id")),
    ("r2", 2, edit("elapsed_s", dims=("node_id", "elapsed_s"), values=np.ones((3, 3)))),
    ("r3-run", 3, edit("head", dims=("run", "node_id", "elapsed_s"))),
    ("r3-4d", 3, edit("head", dims=("event_iloc", "node_id", "elapsed_s", "x"), values=np.zeros((2, 3, 3, 1)))),
    ("r4", 4, drop("event_iloc")),
    ("r5", 5, edit("event_id", dims=("run",))),
    ("r6", 6, edit("event_id", values=np.array(["e1", "e2", "e3"]))),
    ("r7", 7, edit("head", values=np.zeros((2, 3, 3), dtype="int64"))),
    ("r8", 8, edit("event_id", values=np.arange(2))),
    ("r9", 9, edit("event_iloc", values=np.array([1, 0], dtype="int64"))),
    ("r10", 10, edit("event_id", values=np.array(["e1", "e1"]))),
    ("r11", 11, edit("node_id", values=np.array(["N2", "N2", "N3"]))),
    ("r12-strings", 12, edit("elapsed_s", values=np.array(["a", "b", "c"]))),
    ("r12-equal", 12, edit("elapsed_s", values=np.array([120, 120, 360], dtype="int64"))),
    ("r13", 13, None),
    ("r14", 14, edit("head", units="ft")),
    ("r15-inside", 15, nan_at(0, 1, 1)),
    ("r15-after", 15, set_at(0, 1, 2, 1.0)),
    ("r16-after-nan", 16, all_nan_step(1, 1)),
    ("r16-no-finite", 16, all_nan_event(1)),
]
BUNDLE_ARMS = [
    ("r17", 17, edit("event_id", values=np.array(["e2", "e1"]))),
    ("r18", 18, edit("node_id", values=np.array(["N4", "N1", "N3"]))),
]
PER_EVENT_ELAPSED = np.array([[0.0, np.nan, 60.0], [0.0, 60.0, 120.0]])  # one padding step before a valid one


def build_arm(tmp_path, combined, name, mutate):
    if name == "r13":  # the per-event layout P with one non-finite elapsed_s before a finite one
        return build_tree(tmp_path / f"{name}.zarr", event_ids=combined["ids"], elapsed=PER_EVENT_ELAPSED)
    return build_shared_tree(
        tmp_path / f"{name}.zarr", mutate=mutate, event_ids=tuple(combined["ids"]), node_ids=("N2", "N1", "N3")
    )


def run_check_cli(out, tree, config):
    bottleneck.main(["--check-heads", str(out), str(tree), "--config", str(config)])  # returning is exit 0


def assert_names_row_and_family(value, row):
    assert value.startswith("unavailable: ")
    assert f"T51 row {row} " in value and bottleneck.CONDITIONS[row] in value and "tritonswmm" in value


@pytest.mark.parametrize(
    ("row", "mutate"),
    [pytest.param(row, mutate, id=name) for name, row, mutate in [*ARMS, *BUNDLE_ARMS]],
)
def test_t51_arm_records_unavailable_naming_its_row_and_family(
    tmp_path, combined, shared_receipted, row, mutate, request
):
    tree = build_arm(tmp_path, combined, request.node.callspec.id, mutate)
    out = shared_receipted(tree)
    run_check_cli(out, tree, combined["config"])
    assert_names_row_and_family(recorded(out), row)


TWINS = {
    "S": lambda path, ids: build_shared_tree(path, event_ids=ids, node_ids=("N2", "N1", "N3")),
    "S-event_id": lambda path, ids: build_shared_tree(
        path, event_dim="event_id", event_ids=ids, node_ids=("N2", "N1", "N3")
    ),
    "P": lambda path, ids: build_tree(path, event_ids=ids),
}


@pytest.mark.parametrize("twin", TWINS)
def test_t51_twin_records_available(tmp_path, combined, shared_receipted, twin):
    tree = TWINS[twin](tmp_path / "twin.zarr", tuple(combined["ids"]))
    out = shared_receipted(tree)
    run_check_cli(out, tree, combined["config"])
    assert recorded(out) == "available"


def test_t51_reference_order_reaches_each_arm_row(tmp_path, combined):
    """Each arm differs from its twin in one place, so head_layout_problem names exactly that arm's row."""
    for twin in TWINS:
        assert (
            head_layout_problem(TWINS[twin](tmp_path / f"twin_{twin}.zarr", tuple(combined["ids"])), "tritonswmm")
            is None
        )
    for name, row, mutate in ARMS:
        tree = build_arm(tmp_path, combined, name, mutate)
        reason = head_layout_problem(tree, "tritonswmm")
        assert reason is not None and f"T51 row {row} " in reason and reason.startswith("tritonswmm: "), name
        if name != "r13":
            assert head_layout_problem(tree, "swmm_only") is None  # only tritonswmm carries the arm's change
    for name, _row, mutate in BUNDLE_ARMS:  # rows 17 and 18 are the bundle's, so the layout check passes
        assert head_layout_problem(build_arm(tmp_path, combined, name, mutate), "tritonswmm") is None


def test_t51_rows_are_checked_in_order(tmp_path, combined):
    """An arm carrying two defects reports the earlier row, never the later one."""

    def both(spec):
        edit("head", units="ft")(spec)
        edit("elapsed_s", values=np.array([120, 120, 360], dtype="int64"))(spec)

    reason = head_layout_problem(build_arm(tmp_path, combined, "two", both), "tritonswmm")
    assert "T51 row 12 " in reason


def test_head_difference_shared_axis_reproduces_minus_two_metres_ignoring_padding(
    tmp_path, combined, shared_receipted, config_path
):
    tree = build_arm(tmp_path, combined, "shared", None)
    out = shared_receipted(tree)
    assert check_heads(out, tree, config=config_path) == "available"
    add_digests(out, tree, list(head_array_paths(tree)))
    # First event, link N1 to N3: heads (8, 7) against (10, 10) give (-2, -3), so -2 m; its third step is
    # all-node padding and is ignored, not zero-filled and not allowed to turn the maximum into NaN.
    result = read_head(tree, out)
    np.testing.assert_array_equal(result, [[-2.0, 3.0], [3.0, -1.0]])
    np.testing.assert_array_equal(read_head(tree, out, LOOSE), result)
    assert bottleneck.head_event_ids(tree, TIGHT).tolist() == combined["ids"]


def test_check_heads_wrong_bundle_manifest_is_an_error_and_leaves_the_receipt_unchanged(
    tmp_path, combined, shared_receipted, config_path
):
    tree = build_arm(tmp_path, combined, "shared", None)
    out = shared_receipted(tree)
    other = tmp_path / "other_manifest.json"
    other.write_text('{"another": "manifest"}', encoding="utf-8")
    data = json.loads(out.read_text(encoding="utf-8"))
    out.write_text(
        json.dumps(data | {"manifest_sha256": hashlib.sha256(other.read_bytes()).hexdigest()}), encoding="utf-8"
    )
    before = out.read_bytes()
    with pytest.raises(ValueError, match="manifest_sha256"):
        check_heads(out, tree, config=config_path)
    with pytest.raises(SystemExit) as refused:
        bottleneck.main(["--check-heads", str(out), str(tree), "--config", str(config_path)])
    assert refused.value.code == 1
    assert out.read_bytes() == before


def test_head_difference_of_a_shared_axis_tree_raises_the_venue_decision_before_reading_a_plane(
    tmp_path, combined, shared_receipted, config_path, monkeypatch
):
    tree = build_arm(tmp_path, combined, "shared", None)
    out = shared_receipted(tree)
    assert check_heads(out, tree, config=config_path) == "available"
    add_digests(out, tree, list(head_array_paths(tree)))
    price = head_price(n_nodes=3, n_links=2, n_time=3)
    planes = []
    original = zarr.Array.__getitem__
    monkeypatch.setattr(
        zarr.Array,
        "__getitem__",
        lambda self, selection: (
            (planes.append(self.path) if self.path.endswith("/head") else None) or original(self, selection)
        ),
    )
    with pytest.raises(VenueDecisionRequired):
        read_head(tree, out, budget=price.total - 1)
    assert planes == []
    read_head(tree, out, budget=price.total)
    assert planes  # at the exact price the planes are read


def test_t51_row_6_names_event_iloc_and_event_id_each_by_its_own_array(tmp_path, combined):
    def lengthen(name):
        def apply(spec):
            longer = np.array([*combined["ids"], "extra"]) if name == "event_id" else np.arange(3, dtype="int64")
            spec[name] = [spec[name][0], longer, spec[name][2]]

        return apply

    for name, other in (("event_iloc", "event_id"), ("event_id", "event_iloc")):
        tree = build_arm(tmp_path, combined, name, lengthen(name))
        reason = head_layout_problem(tree, TIGHT)
        assert "T51 row 6 " in reason and f"{name} has shape" in reason and f"{other} has shape" not in reason


# --- C38 (DR-62): the receipt-free body of head_difference ----------------------------------------------------


def test_c38_head_difference_from_tree_signed_two_step_case(receipted, config_path):
    tree, out = receipted()
    decide(tree, out, config_path)
    # Event 1, link N1 to N3: heads (8, 7) against (10, 10) give (-2, -3), so -2; the padding step is ignored.
    result = bottleneck.head_difference_from_tree(tree, TIGHT, LINK_FROM, LINK_TO, memory_budget_bytes=BIG_BUDGET)
    np.testing.assert_array_equal(result, [[-2.0, 3.0], [3.0, -1.0]])
    swapped = bottleneck.head_difference_from_tree(tree, TIGHT, LINK_TO, LINK_FROM, memory_budget_bytes=BIG_BUDGET)
    np.testing.assert_array_equal(swapped, result[:, ::-1])
    with pytest.raises(ValueError, match="invalid"):
        bottleneck.head_difference_from_tree(tree, "triton_only", LINK_FROM, LINK_TO, memory_budget_bytes=BIG_BUDGET)
    with pytest.raises(VenueDecisionRequired):
        bottleneck.head_difference_from_tree(tree, TIGHT, LINK_FROM, LINK_TO, memory_budget_bytes=1)


def test_c38_head_difference_with_receipt_equals_from_tree(receipted, config_path):
    tree, out = receipted()
    decide(tree, out, config_path)
    direct = bottleneck.head_difference_from_tree(tree, TIGHT, LINK_FROM, LINK_TO, memory_budget_bytes=BIG_BUDGET)
    np.testing.assert_array_equal(read_head(tree, out), direct)
    # The combined role still refuses a receipt whose head digests were dropped, before the body runs.
    data = json.loads(out.read_text(encoding="utf-8"))
    out.write_text(json.dumps(data | {"digests": {}}), encoding="utf-8")
    with pytest.raises(ValueError, match="digest"):
        read_head(tree, out)
