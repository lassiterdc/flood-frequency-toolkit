"""The resolution store reader, its readiness record and the verifier of a committed record (DR-40, DR-41, DR-46).

Every member here is synthetic. It is built in the layout the diagnostic copy of member full showed: one tree per
member under ``members/member_{id}``, ``event_iloc`` carrying event_id, the shared-axis head series, and a single
producing stamp on the root. The six-member matched store is reduced by C18's ``reduce.main`` so the verifier
reads manifests the reducer wrote. Two tests read the diagnostic copy's metadata; they skip without it and
assert only what its reconstructed root forces (an incomplete cohort, a divergent stamp, another event set).
"""

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import yaml
import zarr

from fast_track_eda import bottleneck, raw_tree
from fast_track_eda.raw_tree import array_digest, head_array_paths
from fast_track_eda.reduce import main as reduce_main
from fast_track_eda.resolution_store import (
    ANALYSIS_ID,
    EXCHANGE_VARIABLES,
    GATING_ROWS,
    declared_cohort,
    main,
    member_head_difference,
    readiness,
    verify_record,
)

from .conftest import CRS, EVENT_IDS, NETWORK_FAMILIES, NODES, X, Y, _network_summary, install_surface_reader

EXPERIMENT = "norfolk_observed_event_swmm_resolution_v0_3_0"
# The toolkit commit the campaign's producing run declares, used here only as a labelled test constant.
COMMIT = "e106b94c622df3f1e655bf28a14ba637c2a04b8a"
SHA, VERSION = "abcdef123456", "0.1.0+1.gabcdef123456"
MEMBERS = ("full", "t0p05", "t0p1", "t0p2", "t0p5", "t1p0")
FAMILIES = ("tritonswmm", "swmm_only")
DIAGNOSTIC = Path("/home/dcl3nd/data/resolution_diagnostic/member_full")
INP_TEXT = (
    "[COORDINATES]\nN1 100 207\nN2 103.5 203.5\n"
    "[CONDUITS]\nL1 N1 N2 10\n[PUMPS]\nL2 N2 N1 P1\n"
    "[VERTICES]\nL1 102 206\n[POLYGONS]\nS1 100 207\nS1 103 207\nS1 103 203\n"
)


# --- a synthetic member, in the layout the real store has -----------------------------------------


def _iloc(dataset):
    """The conftest summary rewritten with event_id carried on event_iloc, as the real members carry it."""
    ids = dataset["event_id"].values
    out = xr.Dataset(coords={"event_iloc": np.arange(len(ids)), "event_id": ("event_iloc", ids)})
    for name, variable in dataset.variables.items():
        if name not in ("event_id", "event_iloc"):
            dims = tuple("event_iloc" if dim == "event_id" else dim for dim in variable.dims)
            out[name] = (dims, variable.values, variable.attrs)
    return out


def _write(dataset, tree, group):
    dataset.to_zarr(tree, group=group, mode="a", zarr_format=2, consolidated=False)


def build_member(
    store,
    member,
    *,
    events=EVENT_IDS,
    families=FAMILIES,
    analysis_id=None,
    directory=None,
    stamp="single",
    stamp_array=SHA,
    x_shift=0.0,
    depth_offset=0.0,
    head_edit=False,
):
    """Write ``members/{directory}/analysis_datatree.zarr`` and return its path."""
    tree = Path(store) / "members" / (directory or f"member_{member}") / "analysis_datatree.zarr"
    tree.parent.mkdir(parents=True)
    root = zarr.open_group(str(tree), mode="w", zarr_format=2)
    root.attrs["analysis_id"] = analysis_id or f"member_{member}"
    if stamp == "single":
        root.attrs["hhemt_producing_sha"], root.attrs["hhemt_producing_version"] = SHA, VERSION
    else:
        root.attrs["hhemt_producing_sha_divergent"] = json.dumps(["111111111111", "222222222222"])
        root.attrs["hhemt_producing_version_divergent"] = json.dumps(["0.1.0+1", "0.1.0+2"])
    ids = list(events)
    count = len(ids)
    stamps = {
        "hhemt_producing_sha": ("event_iloc", [stamp_array] * count),
        "hhemt_producing_version": ("event_iloc", [VERSION] * count),
    }
    coords = {"event_iloc": np.arange(count), "event_id": ("event_iloc", np.array(ids))}
    depth = xr.Dataset(
        {
            "max_flood_depth": (
                ("event_iloc", "y", "x"),
                np.arange(count * len(Y) * len(X), dtype="float32").reshape(count, len(Y), len(X)) + depth_offset,
                {"units": "m", "grid_mapping": "spatial_ref"},
            ),
            "spatial_ref": xr.DataArray(0, attrs={"spatial_ref": CRS}),
            **stamps,
        },
        coords={**coords, "x": [value + x_shift for value in X], "y": list(Y)},
    )
    _write(depth, tree, "tritonswmm/surface/summary")
    for family in families:
        groups = {
            "swmm_only": ("swmm_link", "swmm_node", "system"),
            "tritonswmm": ("swmm_link", "swmm_node", "swmm_node_hydro", "swmm_subcatchment_hydro"),
        }[family]
        for group in groups:
            dataset = _iloc(_network_summary(family, group, ids, {}))
            if group == "swmm_node":
                dataset = dataset.assign(**stamps)
            if group in ("swmm_link", "swmm_node"):
                dataset.attrs["flow_units"] = "cms"
            if (family, group) == ("tritonswmm", "swmm_node"):
                for offset, variable in enumerate(EXCHANGE_VARIABLES):
                    values = np.arange(count * len(NODES), dtype="float64").reshape(count, len(NODES)) + offset
                    dataset[variable] = (("event_iloc", "node_id"), values)
            _write(dataset, tree, f"{family}/{group}/summary")
        head = np.ones((count, len(NODES), 4))
        head[:, :, 3] = np.nan  # the shared axis is padded at every node together
        if head_edit and family == "tritonswmm":
            head[0, 1, 1] = np.nan  # one node non-finite inside event 0's leading run
        data = {"head": (("event_iloc", "node_id", "elapsed_s"), head, {"units": "m"})}
        if family == "tritonswmm":
            data["is_coupling_node"] = (("event_iloc", "node_id"), np.tile(np.array([1, 0], dtype="i1"), (count, 1)))
        series = xr.Dataset(
            data, coords={**coords, "node_id": list(NODES), "elapsed_s": np.array([0, 60, 120, 180], dtype="int64")}
        )
        _write(series, tree, f"{family}/swmm_node/timeseries")
    zarr.consolidate_metadata(str(tree))
    return tree


def _inp(directory, member):
    path = Path(directory) / f"{member}.inp"
    path.write_text(INP_TEXT + f"; pruned model of {member}\n")
    return path


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_inputs(root):
    """The events CSV (bundle format), the observed-event index reduce.py reads and the campaign's variant table."""
    root = Path(root)
    events = root / "events.csv"
    pd.DataFrame(
        {
            "event": range(len(EVENT_IDS)),
            "event_id": EVENT_IDS,
            "year": [2005, 2001],
            "event_type": ["compound", "pluvial"],
            "event_start": ["2005-10-05 08:00:00", "2001-02-03 04:05:06"],
        }
    ).to_csv(events, index=False)
    index = root / "obs_event_summaries.csv"
    pd.DataFrame(
        [(0, "pluvial", 3, "2001-02-03 04:05:06"), (2, "compound", 5, "2005-10-05 08:00:00")],
        columns=["year", "event_type", "event_id", "event_start"],
    ).to_csv(index, index=False)
    baseline = _inp(root, "baseline")
    inps = {member: _inp(root, member) for member in MEMBERS}
    rows = [
        (member, "true", 0.05 * position, 1100 - position, _sha(baseline), _sha(inps[member]))
        for position, member in enumerate(MEMBERS)
    ]
    rows.insert(3, ("t0p12", "false", 0.12, 504, _sha(baseline), "f" * 64))  # a swept-out row, not in the cohort
    table = root / "variant_table.csv"
    pd.DataFrame(
        rows, columns=["member_id", "in_sweep", "threshold_m2", "conduits", "input_sha256", "output_sha256"]
    ).to_csv(table, index=False)
    return events, index, table, inps


# --- the matched six-member store, reduced by C18's reduce.main ----------------------------------


class Matched:
    """A store of six members, their reduced bundles, configs, tracked manifest copies and a full record."""

    def __init__(self, root):
        self.root = Path(root)
        self.store, self.table, self.events = (
            self.root / "store",
            self.root / "variant_table.csv",
            self.root / "events.csv",
        )
        self.tracked, self.record = self.root / "tracked", self.root / "readiness.json"

    @property
    def configs(self):
        return sorted((self.root / "projects").glob("*.yaml"))

    def copy(self, destination):
        shutil.copytree(self.root, destination)
        return Matched(destination)

    def bundle(self, member):
        return self.root / "experiments" / "fast_track_eda" / "bundles" / f"norfolk_resolution_{member}"

    def verify(self, **overrides):
        arguments = {
            "record": self.record,
            "store": self.store,
            "variant_table": self.table,
            "declared_commit": COMMIT,
            "events": self.events,
            "manifests": self.tracked,
            "configs": self.configs,
        }
        arguments.update(overrides)
        verify_record(arguments.pop("record"), **arguments)

    def verify_args(self):
        return [
            "--verify-record",
            str(self.record),
            "--store",
            str(self.store),
            "--variant-table",
            str(self.table),
            "--declared-commit",
            COMMIT,
            "--events",
            str(self.events),
            "--manifests",
            str(self.tracked),
            "--configs",
            *map(str, self.configs),
        ]


def reduce_member(matched, member, tree, inp, *, table=None):
    """Reduce one member the way the launcher does, and write its config; returns the bundle directory."""
    project = f"norfolk_resolution_{member}"
    config = matched.root / "projects" / f"{project}.yaml"
    config.parent.mkdir(exist_ok=True)
    fields = {
        "project": project,
        "datatree": str(tree),
        "event_index": str(matched.root / "obs_event_summaries.csv"),
        "expected_experiment": f"member_{member}",
        "expected_role": "resolution",
        "expected_families": ["tritonswmm"],
        "network_families": list(NETWORK_FAMILIES),
        "crs": CRS,
        "swmm_model": str(inp),
        "coverage_years": [2001, 2003, 2005],
        "bundle_dir": f"experiments/fast_track_eda/bundles/{project}",
        "member": member,
        "variant_table": str(table or matched.table),
    }
    config.write_text(yaml.safe_dump(fields), encoding="utf-8")
    reduce_main(
        [
            "--datatree",
            str(tree),
            "--event-index",
            fields["event_index"],
            "--output-dir",
            str(matched.bundle(member)),
            "--expected-families",
            "tritonswmm",
            "--crs",
            CRS,
            "--system-config",
            "system.yaml",
            "--network-families",
            *NETWORK_FAMILIES,
            "--swmm-model",
            str(inp),
            "--member",
            member,
            "--variant-table",
            str(table or matched.table),
        ]
    )
    return matched.bundle(member)


def track(matched, member):
    (matched.tracked / member).mkdir(parents=True, exist_ok=True)
    shutil.copy(matched.bundle(member) / "MANIFEST.json", matched.tracked / member / "MANIFEST.json")


@pytest.fixture(scope="module")
def matched(tmp_path_factory):
    root = tmp_path_factory.mktemp("matched")
    result = Matched(root)
    _, _, _, inps = write_inputs(root)
    with pytest.MonkeyPatch.context() as patch:
        install_surface_reader(patch)
        for position, member in enumerate(MEMBERS):
            tree = build_member(result.store, member, depth_offset=position)
            reduce_member(result, member, tree, inps[member])
            track(result, member)
    record = readiness(result.store, result.table, COMMIT, result.events, manifests=result.tracked)
    result.record.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return result


@pytest.fixture
def inputs(tmp_path):
    events, _, table, inps = write_inputs(tmp_path)
    return events, table, inps


def _record(matched):
    return json.loads(matched.record.read_text())


# --- the verifier (DR-40) -----------------------------------------------------------------------------


def test_verifier_passes_matched_six_member_record_from_reduce_main(matched, capsys):
    record = _record(matched)
    assert record["status"] == "full" and record["missing"] == []
    assert record["cohort"] == list(MEMBERS)  # the in_sweep rows; the false row is not declared
    assert [entry["member_id"] for entry in record["members"]] == list(MEMBERS)
    assert all(entry["manifest_sha256"] for entry in record["members"])
    manifest = json.loads((matched.bundle("t0p1") / "MANIFEST.json").read_text())
    assert (manifest["member"], manifest["driver_role"]) == ("t0p1", "resolution")  # written by reduce.main
    matched.verify()
    assert main(matched.verify_args()) is None
    assert capsys.readouterr().out == "verify-record: passed\n"


def test_verifier_refuses_record_listing_only_full(matched, tmp_path, capsys):
    copy = matched.copy(tmp_path / "cut")
    record = _record(copy)
    record["members"] = record["members"][:1]
    copy.record.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(SystemExit) as exit_info:
        main(copy.verify_args())
    assert exit_info.value.code == 1
    assert capsys.readouterr().err == "verify-record: declared member missing from record: t0p05\n"
    # A record whose cohort was cut with its members names the same member.
    record["cohort"] = record["cohort"][:1]
    copy.record.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="declared member missing from record: t0p05"):
        copy.verify()


def test_verifier_refuses_changed_variant_table_digest(matched, tmp_path):
    copy = matched.copy(tmp_path / "digest")
    record = _record(copy)
    record["variant_table_sha256"] = "0" * 64
    copy.record.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="variant table sha256"):
        copy.verify()
    # The same refusal when the table, not the record, changed: a row swept in changes the digest.
    other = matched.copy(tmp_path / "table")
    other.table.write_text(other.table.read_text() + "t0p9,false,0.9,10,aa,bb\n", encoding="utf-8")
    with pytest.raises(ValueError, match="variant table sha256"):
        other.verify()
    with pytest.raises(ValueError, match="declared commit"):
        matched.verify(declared_commit="0123456")


def test_verifier_refuses_other_events_csv(matched, tmp_path):
    other = tmp_path / "events.csv"
    table = pd.read_csv(matched.events)
    pd.concat([table, table.iloc[:1].assign(event_id="year.9_event_type.pluvial_event_id.9")]).to_csv(
        other, index=False
    )
    with pytest.raises(ValueError, match="events CSV sha256"):
        matched.verify(events=other)


def test_verifier_refuses_swapped_member_manifest(matched, tmp_path):
    copy = matched.copy(tmp_path / "swapped")
    donor = (copy.tracked / "t0p2" / "MANIFEST.json").read_bytes()
    (copy.tracked / "t0p1" / "MANIFEST.json").write_bytes(donor)
    with pytest.raises(ValueError, match="member t0p1: the tracked manifest differs"):
        copy.verify()
    (copy.bundle("t0p1") / "MANIFEST.json").write_bytes(donor)  # both copies swapped: the record's digest refuses
    with pytest.raises(ValueError, match="member t0p1: the manifest sha256 differs from the record's"):
        copy.verify()


def test_verifier_refuses_missing_or_changed_payload(matched, tmp_path):
    missing = matched.copy(tmp_path / "missing")
    (missing.bundle("t0p5") / "network.nc").unlink()
    with pytest.raises(ValueError, match="member t0p5"):
        missing.verify()
    changed = matched.copy(tmp_path / "changed")
    payload = changed.bundle("t0p5") / "network.nc"
    data = bytearray(payload.read_bytes())
    data[len(data) // 2] ^= 1
    payload.write_bytes(bytes(data))
    with pytest.raises(ValueError, match="member t0p5: .*network.nc sha256 does not match"):
        changed.verify()
    # The tracked manifest copy is unchanged in both cases, so only the payload check can refuse.
    assert (missing.tracked / "t0p5" / "MANIFEST.json").read_bytes() == (
        matched.tracked / "t0p5" / "MANIFEST.json"
    ).read_bytes()


def test_verifier_refuses_replaced_payload_with_updated_manifests(matched, tmp_path):
    copy = matched.copy(tmp_path / "replaced")
    inp = copy.root / "t0p1.inp"  # the same member and the same .inp: only the payload differs
    replacement = build_member(tmp_path / "other_store", "t0p1", depth_offset=500)
    reduce_member(copy, "t0p1", replacement, inp)
    track(copy, "t0p1")
    assert (copy.tracked / "t0p1" / "MANIFEST.json").read_bytes() != (
        matched.tracked / "t0p1" / "MANIFEST.json"
    ).read_bytes()
    with pytest.raises(ValueError, match="member t0p1: the manifest sha256 differs from the record's"):
        copy.verify()
    # Re-reading the store did not change what the fresh evaluation says: the member itself is unaltered.
    assert readiness(copy.store, copy.table, COMMIT, copy.events)["status"] == "full"


# --- readiness (DR-40, T43) --------------------------------------------------------------------------


def _single(tmp_path, inputs, member="t0p1", **options):
    events, table, _ = inputs
    store = tmp_path / "store"
    tree = build_member(store, member, **options)
    record = readiness(store, table, COMMIT, events)
    return record, next(entry for entry in record["members"] if entry["member_id"] == member), tree


def test_readiness_interim_for_missing_member(matched, tmp_path, capsys):
    copy = matched.copy(tmp_path / "missing_member")
    shutil.rmtree(copy.store / "members" / "member_t0p5")
    record = readiness(copy.store, copy.table, COMMIT, copy.events)
    assert record["status"] == "interim" and record["missing"] == ["t0p5"]
    assert [entry["member_id"] for entry in record["members"]] == [m for m in MEMBERS if m != "t0p5"]
    out = tmp_path / "interim.json"
    with pytest.raises(SystemExit) as exit_info:
        main(
            [
                "--readiness",
                str(copy.store),
                "--variant-table",
                str(copy.table),
                "--declared-commit",
                COMMIT,
                "--events",
                str(copy.events),
                "--out",
                str(out),
            ]
        )
    assert exit_info.value.code == 2
    assert capsys.readouterr().out == "readiness: interim: members or families missing: t0p5\n"
    assert json.loads(out.read_text())["status"] == "interim"
    # An interim record is never verified as delivery.
    with pytest.raises(ValueError, match="the fresh evaluation reads interim"):
        copy.verify(record=copy.record)


def test_readiness_interim_for_missing_family(matched, tmp_path):
    copy = matched.copy(tmp_path / "missing_family")
    shutil.rmtree(copy.store / "members" / "member_t0p2" / "analysis_datatree.zarr" / "swmm_only")
    record = readiness(copy.store, copy.table, COMMIT, copy.events)
    entry = next(entry for entry in record["members"] if entry["member_id"] == "t0p2")
    assert (record["status"], record["missing"]) == ("interim", ["t0p2:swmm_only"])
    assert entry["rows"]["R-e"].startswith("missing:") and entry["rows"]["R-c"]["swmm_only"].startswith("missing:")
    assert {row: entry["rows"][row] for row in GATING_ROWS if row != "R-e"} == dict.fromkeys(
        ("R-a", "R-b", "R-d"), "pass"
    )


def test_readiness_refuses_duplicate_member(matched, tmp_path):
    copy = matched.copy(tmp_path / "duplicate")
    shutil.copytree(copy.store / "members" / "member_t0p1", copy.store / "members" / "member_t0p1_retry")
    with pytest.raises(ValueError, match="duplicate member 't0p1' in member_t0p1, member_t0p1_retry"):
        readiness(copy.store, copy.table, COMMIT, copy.events)
    renamed = matched.copy(tmp_path / "renamed")
    (renamed.store / "members" / "member_t0p1").rename(renamed.store / "members" / "member_other")
    with pytest.raises(ValueError, match="does not agree with the folder name 'member_other'"):
        readiness(renamed.store, renamed.table, COMMIT, renamed.events)


def test_readiness_refuses_a_root_that_names_another_analysis(matched, tmp_path):
    copy = matched.copy(tmp_path / "other_id")
    tree = copy.store / "members" / "member_t0p1" / "analysis_datatree.zarr"
    root = zarr.open_group(str(tree), mode="r+", use_consolidated=False, zarr_format=2)
    root.attrs["analysis_id"] = "norfolk_observed_event_v0_3_0"
    with pytest.raises(ValueError, match="'norfolk_observed_event_v0_3_0' does not agree with the folder name"):
        readiness(copy.store, copy.table, COMMIT, copy.events)


# --- C28 (DR-52, G48): the identity a real member store carries -----------------------------------------------


def test_c28_real_form_member_passes_identity_and_records_analysis_id(tmp_path, inputs):
    record, entry, tree = _single(tmp_path, inputs, member="t1p0")
    root = zarr.open_group(str(tree), mode="r", use_consolidated=False)
    assert root.attrs["analysis_id"] == "member_t1p0"
    assert "member_id" not in root.attrs and "adapter_classes" not in root.attrs  # as the campaign wrote them
    assert entry["analysis_id"] == "member_t1p0"
    assert record["analysis_id"] == "norfolk_observed_event_swmm_resolution_v0_3_0"
    assert entry["rows"]["R-a"] == "pass"
    assert record["extra_members"] == []


def test_c28_member_without_root_analysis_id_refused(tmp_path, inputs):
    events, table, _ = inputs
    tree = build_member(tmp_path / "store", "t1p0")
    root = zarr.open_group(str(tree), mode="r+", use_consolidated=False, zarr_format=2)
    del root.attrs["analysis_id"]
    with pytest.raises(ValueError, match="the root records no analysis_id"):
        readiness(tmp_path / "store", table, COMMIT, events)


def test_c28_directory_and_root_analysis_id_disagree_refused(tmp_path, inputs):
    events, table, _ = inputs
    build_member(tmp_path / "store", "t1p0", analysis_id="member_t0p05")
    with pytest.raises(ValueError, match="'member_t0p05' does not agree with the folder name 'member_t1p0'"):
        readiness(tmp_path / "store", table, COMMIT, events)


def test_c28_diagnostic_form_refused(tmp_path, inputs):
    events, table, _ = inputs
    tree = build_member(tmp_path / "store", "t1p0", analysis_id=EXPERIMENT)
    zarr.open_group(str(tree), mode="r+", use_consolidated=False, zarr_format=2).attrs["member_id"] = "t1p0"
    with pytest.raises(ValueError, match="the diagnostic form, which is no longer admitted"):
        readiness(tmp_path / "store", table, COMMIT, events)


def test_c28_record_experiment_pin_is_the_constant(matched):
    record = _record(matched)
    assert ANALYSIS_ID == "norfolk_observed_event_swmm_resolution_v0_3_0"
    assert record["analysis_id"] == ANALYSIS_ID  # one pin, not the members' own ids
    assert [entry["analysis_id"] for entry in record["members"]] == [f"member_{member}" for member in MEMBERS]


def test_readiness_cli_exit_codes(matched, tmp_path, capsys):
    def run(store, out, *extra, commit=COMMIT):
        arguments = ["--readiness", str(store), "--variant-table", str(matched.table), "--declared-commit", commit]
        main([*arguments, "--events", str(matched.events), "--out", str(out), *extra])

    full = tmp_path / "full.json"
    run(matched.store, full, "--manifests", str(matched.tracked))
    assert capsys.readouterr().out == "readiness: full\n"
    assert json.loads(full.read_text()) == _record(matched)  # the record the matched fixture committed
    for store, commit, message in (
        (tmp_path / "absent", COMMIT, "readiness: "),
        (matched.store, "HEAD", "readiness: declared commit 'HEAD'"),
    ):
        with pytest.raises(SystemExit) as exit_info:
            run(store, tmp_path / "x.json", commit=commit)
        assert exit_info.value.code == 1
        assert capsys.readouterr().err.startswith(message)
    with pytest.raises(SystemExit) as exit_info:
        main(["--readiness", str(matched.store)])
    assert exit_info.value.code == 1
    assert "missing --variant-table, --declared-commit, --events, --out" in capsys.readouterr().err
    assert not (tmp_path / "x.json").exists()


def test_readiness_rc_shared_axis_member_passes(tmp_path, inputs):
    record, entry, tree = _single(tmp_path, inputs)
    assert entry["rows"]["R-c"] == {"tritonswmm": "pass", "swmm_only": "pass"}
    assert all(bottleneck.head_layout_problem(tree, family) is None for family in FAMILIES)  # the one implementation
    assert {row: entry["rows"][row] for row in GATING_ROWS} == dict.fromkeys(GATING_ROWS, "pass")
    assert record["status"] == "interim" and "t0p1:R-a" not in record["missing"]  # the other five are absent


def test_readiness_rc_node_non_finite_inside_leading_run_fails_with_row_15_reason(tmp_path, inputs):
    record, entry, tree = _single(tmp_path, inputs, head_edit=True)
    reason = bottleneck.head_layout_problem(tree, "tritonswmm")
    assert "T51 row 15" in reason and EVENT_IDS[0] in reason
    assert entry["rows"]["R-c"] == {"tritonswmm": reason, "swmm_only": "pass"}
    # R-c decides the head metric only: the member still passes every gating row and nothing names R-c as missing.
    assert {row: entry["rows"][row] for row in GATING_ROWS} == dict.fromkeys(GATING_ROWS, "pass")
    assert not [key for key in record["missing"] if key.startswith("t0p1:")]


# --- what each row refuses -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("options", "row", "reason"),
    [
        ({"stamp": "divergent"}, "R-a", "divergent"),
        ({"stamp_array": "ffffffffffff"}, "R-a", "hhemt_producing_sha"),
        ({"events": EVENT_IDS[:1]}, "R-a", "differ from the events CSV's 2"),
        ({"families": ("tritonswmm",)}, "R-e", "missing: the swmm_only family is absent"),
    ],
)
def test_readiness_names_the_row_a_member_fails(tmp_path, inputs, options, row, reason):
    record, entry, _ = _single(tmp_path, inputs, **options)
    assert reason in entry["rows"][row]
    assert record["status"] == "interim"


def test_readiness_compares_the_grid_and_the_model_across_members(tmp_path, inputs):
    events, table, inps = inputs
    store = tmp_path / "store"
    build_member(store, "full")
    build_member(store, "t0p05", x_shift=1.0)
    record = readiness(store, table, COMMIT, events, models={"full": inps["full"], "t0p05": inps["t0p1"]})
    rows = {entry["member_id"]: entry["rows"]["R-a"] for entry in record["members"]}
    assert rows["full"] == "pass"
    assert "the sha256 of" in rows["t0p05"] and "output_sha256" in rows["t0p05"]  # the model digest comes first
    record = readiness(store, table, COMMIT, events, models={"t0p05": inps["t0p05"]})
    assert {entry["member_id"]: entry["rows"]["R-a"] for entry in record["members"]} == {
        "full": "pass",
        "t0p05": "the x axis differs from member full's",
    }


def test_declared_cohort_is_the_in_sweep_rows_and_refuses_a_duplicate_row(inputs, tmp_path):
    _, table, _ = inputs
    assert [row["member_id"] for row in declared_cohort(table)] == list(MEMBERS)
    broken = tmp_path / "duplicate.csv"
    broken.write_text(table.read_text() + table.read_text().splitlines()[1] + "\n")
    with pytest.raises(ValueError, match="duplicate rows for member 'full'"):
        declared_cohort(broken)


# --- the diagnostic copy of member full: metadata only ---------------------------------------------------

needs_copy = pytest.mark.skipif(not (DIAGNOSTIC / "analysis_datatree.zarr").is_dir(), reason="no diagnostic copy")


@pytest.fixture
def diagnostic_store(tmp_path):
    (tmp_path / "members").mkdir()
    (tmp_path / "members" / "member_full").symlink_to(DIAGNOSTIC)
    return tmp_path


@needs_copy
def test_the_diagnostic_copy_is_refused_as_the_diagnostic_form(diagnostic_store, tmp_path):
    """Its reconstructed root names the experiment and carries member_id: no longer an admitted member (G48 Q1)."""
    tree = zarr.open_group(str(DIAGNOSTIC / "analysis_datatree.zarr"), mode="r", use_consolidated=False)
    own = tmp_path / "own_events.csv"
    pd.DataFrame({"event_id": tree["tritonswmm/surface/summary/event_id"][:].astype(str)}).to_csv(own, index=False)
    with pytest.raises(ValueError, match="the diagnostic form, which is no longer admitted"):
        readiness(diagnostic_store, DIAGNOSTIC / "variant_table.csv", COMMIT, own)


# --- C38 (DR-62): a member's head difference is bound by the record's head digests ----------------------------

LINK_FROM, LINK_TO = ["N1"], ["N2"]
BIG_BUDGET = 10**9


def _head_chunk(store, member, family="tritonswmm"):
    """One chunk file of a member's head array, in the tree the readiness record was written from."""
    directory = Path(store) / "members" / f"member_{member}" / "analysis_datatree.zarr" / family
    chunks = sorted(
        path for path in (directory / "swmm_node" / "timeseries" / "head").iterdir() if path.name[0].isdigit()
    )
    return chunks[0]


def _flip(path):
    data = bytearray(path.read_bytes())
    data[-1] ^= 1
    path.write_bytes(bytes(data))


def _difference(copy, member="t0p1", family="tritonswmm", record=None):
    return member_head_difference(
        record or copy.record, copy.store, member, family, LINK_FROM, LINK_TO, memory_budget_bytes=BIG_BUDGET
    )


def test_c38_readiness_records_head_digests_where_rc_passes(tmp_path, inputs):
    record, entry, tree = _single(tmp_path, inputs, head_edit=True)
    # The edit puts one node non-finite inside a leading run, so tritonswmm fails R-c and holds no digests.
    assert entry["rows"]["R-c"]["tritonswmm"] != "pass" and entry["rows"]["R-c"]["swmm_only"] == "pass"
    assert list(entry["head_digests"]) == ["swmm_only"]
    paths = [path for path in head_array_paths(tree) if path.startswith("swmm_only/")]
    assert sorted(entry["head_digests"]["swmm_only"]) == sorted(paths) and len(paths) == 5  # shared axis: event_iloc
    assert entry["head_digests"]["swmm_only"] == {path: array_digest(tree, path) for path in paths}
    other_record, other, _ = _single(tmp_path / "again", inputs)
    assert sorted(other["head_digests"]) == ["swmm_only", "tritonswmm"]
    assert other_record["members"][0]["head_digests"] == other["head_digests"]


def test_c38_verify_record_refuses_changed_head_chunk(matched, tmp_path):
    matched.verify()
    copy = matched.copy(tmp_path / "chunk")
    chunk = _head_chunk(copy.store, "t0p1")
    _flip(chunk)
    with pytest.raises(ValueError, match="member t0p1: tritonswmm head array tritonswmm/swmm_node/timeseries/head has"):
        copy.verify()
    other = matched.copy(tmp_path / "loose_chunk")
    _flip(_head_chunk(other.store, "t0p5", "swmm_only"))
    with pytest.raises(ValueError, match="member t0p5: swmm_only head array swmm_only/swmm_node/timeseries/head"):
        other.verify()


def test_c38_member_head_difference_returns_from_tree_array(matched):
    tree = matched.store / "members" / "member_t0p1" / "analysis_datatree.zarr"
    expected = bottleneck.head_difference_from_tree(
        tree, "tritonswmm", LINK_FROM, LINK_TO, memory_budget_bytes=BIG_BUDGET
    )
    result = _difference(matched)
    np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(result, np.zeros((len(EVENT_IDS), 1)))  # head 1 m at both nodes, padding ignored
    np.testing.assert_array_equal(_difference(matched, family="swmm_only"), expected)


def test_c38_member_head_difference_refuses_cohort_family_and_analysis_id(matched, tmp_path):
    with pytest.raises(ValueError, match="member 't0p12' is outside the record's cohort"):
        _difference(matched, member="t0p12")
    copy = matched.copy(tmp_path / "rc")
    record = _record(copy)
    entry = next(row for row in record["members"] if row["member_id"] == "t0p1")
    entry["rows"]["R-c"]["tritonswmm"] = "tritonswmm: T51 row 15 (an invented failure)"
    copy.record.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="member t0p1: R-c does not read pass for tritonswmm"):
        _difference(copy)
    assert _difference(copy, family="swmm_only").shape == (len(EVENT_IDS), 1)  # the other family still reads
    with pytest.raises(ValueError, match="family 'triton_only' is not one of"):
        _difference(copy, family="triton_only")
    folder = matched.copy(tmp_path / "folder")
    tree = folder.store / "members" / "member_t1p0" / "analysis_datatree.zarr"
    zarr.open_group(str(tree), mode="r+", use_consolidated=False, zarr_format=2).attrs["analysis_id"] = "member_t0p05"
    with pytest.raises(ValueError, match="the root analysis_id is 'member_t0p05', not member_t1p0"):
        _difference(folder, member="t1p0")


def test_c38_member_head_difference_refuses_changed_head_array(matched, tmp_path):
    copy = matched.copy(tmp_path / "changed")
    _flip(_head_chunk(copy.store, "t0p1"))
    with pytest.raises(ValueError, match="member t0p1: tritonswmm head array tritonswmm/swmm_node/timeseries/head"):
        _difference(copy)
    assert _difference(copy, family="swmm_only").shape == (len(EVENT_IDS), 1)  # only the changed family is refused


def test_c38_no_receipt_read_or_written(matched, monkeypatch):
    def forbidden(*_, **__):
        raise AssertionError("a receipt was touched")

    for name in ("read_receipt", "check_receipt", "write_receipt", "add_digests"):
        monkeypatch.setattr(raw_tree, name, forbidden)
    before = sorted(path.relative_to(matched.root) for path in matched.root.rglob("*"))
    _difference(matched)
    matched.verify()
    assert sorted(path.relative_to(matched.root) for path in matched.root.rglob("*")) == before
    assert not [path for path in before if "receipt" in path.name]


def test_c38_missing_head_digests_refused_naming_member_family_array(matched, tmp_path):
    array = "swmm_only/swmm_node/timeseries/head"

    def without_key(entry):
        del entry["head_digests"]

    def without_family(entry):
        del entry["head_digests"]["swmm_only"]

    def without_array(entry):
        del entry["head_digests"]["swmm_only"][array]

    for name, edit, message in (
        ("key", without_key, "member t0p1: the record has no head_digests, which R-c tritonswmm pass requires"),
        ("family", without_family, "member t0p1: the record has no head_digests for family swmm_only"),
        ("array", without_array, f"member t0p1: the record's swmm_only head_digests lack array {array}"),
    ):
        copy = matched.copy(tmp_path / name)
        record = _record(copy)
        edit(next(row for row in record["members"] if row["member_id"] == "t0p1"))
        copy.record.write_text(json.dumps(record), encoding="utf-8")
        with pytest.raises(ValueError, match=f"verify-record: {message}"):
            copy.verify()
        # The key arm is refused at its first family; the other two name swmm_only and member_head_difference
        # reads the family it is asked for, so ask for the one the edit removed.
        family = "tritonswmm" if name == "key" else "swmm_only"
        with pytest.raises(ValueError, match=message):
            _difference(copy, family=family)
