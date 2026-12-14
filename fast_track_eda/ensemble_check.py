"""Probe a datatree source, cross-check the three ensembles and verify their report."""

import argparse
import ast
import json
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import xarray as xr
import zarr

from .bundle import MANIFEST_FILE, file_digest, load_bundle, load_network, pair_events
from .config import load_config
from .network import _RULES, DEFAULT_STATISTICS
from .reduce import _SOURCE_DEPTH, _read_crs

ROLES = ("combined", "coastal-only", "pluvial-only")
_PREVIOUS_EXPERIMENT = "norfolk_observed_event_v0_3_0"
_HISTORICAL_FAMILIES = ("tritonswmm", "triton_only")
_NOTE = "note: event_start is a shared external index and not a store witness"
_WITNESS_FIELDS = ("analysis_id", "hhemt_producing_sha", "hhemt_producing_version")
_WITNESS_PREFIX = "Datatree root attributes: "
_ROLE_FIELDS = ("manifest_sha256", "source", "analysis_id", "hhemt_producing_sha", "hhemt_producing_version")
_COMPARED_PREFIX = "historical: compared against "
_UNAVAILABLE_PREFIX = "historical: unavailable:"

# T15: required by the combined experiment's identity, not by what the manifest lists.
RECORDED_EXCHANGE = {
    "norfolk_observed_event_loose_v0_3_0": {
        "/tritonswmm/swmm_node": (
            "coupling_exchange_peak_to_surface",
            "coupling_exchange_volume_to_surface",
        ),
    },
}


def _manifest(config):
    return json.loads((config.bundle_dir / MANIFEST_FILE).read_text(encoding="utf-8"))


def _group(family, kind):
    return f"/{family}/swmm_{kind}"


def _witness(path):
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.startswith(_WITNESS_PREFIX):
            attrs = ast.literal_eval(line[len(_WITNESS_PREFIX) :])
            break
    else:
        raise ValueError(f"{path}: no {_WITNESS_PREFIX.rstrip()!r} line")
    if not isinstance(attrs, dict):
        raise ValueError(f"{path}: {_WITNESS_PREFIX.rstrip()} line does not hold a dict")
    return tuple(str(attrs.get(field, "missing")) for field in _WITNESS_FIELDS)


def _assignments(items, option):
    values = {}
    for item in items:
        role, separator, value = item.partition("=")
        if not separator or role not in ROLES or not value:
            raise ValueError(f"{option}: expected ROLE=VALUE for {ROLES}, got {item!r}")
        if role in values:
            raise ValueError(f"{option}: repeated role {role!r}")
        values[role] = value
    return values


def _role_line(role, config, witness):
    manifest = _manifest(config)
    digest = file_digest(config.bundle_dir / MANIFEST_FILE)
    analysis_id, producing_sha, producing_version = witness
    return (
        f"role: {role} | manifest_sha256: {digest} | source: {manifest.get('datatree')}"
        f" | analysis_id: {analysis_id} | hhemt_producing_sha: {producing_sha}"
        f" | hhemt_producing_version: {producing_version}"
    )


def _check_name(message):
    for marker, name in (
        ("event_id sets differ", "event_id set"),
        ("coordinates differ", "grid"),
        ("CRS differs", "CRS"),
        ("event_start witness differs", "event_start"),
    ):
        if marker in message:
            return name
    return "pairing"


def _configs(paths):
    return dict(zip(ROLES, (load_config(path) for path in paths), strict=True))


def probe(config_path, tree):
    """Refuse a source tree whose identity, group set or configured paths do not match."""
    config = load_config(config_path)
    for name, path in (("event_index", config.event_index), ("swmm_model", config.swmm_model)):
        if path is None or not Path(path).exists():
            raise ValueError(f"{config_path}: {name} {path} does not exist")
    root = zarr.open_group(str(tree), mode="r", use_consolidated=False)
    analysis_id = root.attrs.get("analysis_id")
    if analysis_id is None:
        raise ValueError(f"{tree}: root analysis_id attribute is absent")
    if analysis_id != config.expected_experiment:
        raise ValueError(
            f"{tree}: analysis_id {analysis_id!r} differs from expected_experiment {config.expected_experiment!r}"
        )
    expected = set(config.expected_families) | set(config.network_families)
    families = set(root.group_keys())
    if families != expected:
        raise ValueError(f"{tree}: family set {sorted(families)} differs from the config's {sorted(expected)}")
    for field in _WITNESS_FIELDS:
        print(f"{field}: {root.attrs.get(field, 'missing')}")


def validate(paths, report, witnesses, sources):
    """Cross-check the three bundles and write the report."""
    configs = _configs(paths)
    witnesses = {role: _witness(log) for role, log in witnesses.items()}
    lines = []
    with ExitStack() as stack:
        bundles = {role: stack.enter_context(load_bundle(config)) for role, config in configs.items()}
        networks = {role: stack.enter_context(load_network(config)) for role, config in configs.items()}
        for role, config in configs.items():
            manifest = _manifest(config)
            source = manifest.get("datatree")
            if role in sources and sources[role] != str(source):
                raise ValueError(f"{role}: source {sources[role]!r} differs from the manifest datatree {source!r}")
            lines.append(_role_line(role, config, witnesses.get(role, ("missing",) * 3)))
        for role in ROLES[1:]:
            try:
                pair_events(bundles["combined"], bundles[role])
            except ValueError as exc:
                raise ValueError(f"{role}: {_check_name(str(exc))}: {exc}") from exc
        families = configs["combined"].network_families
        for role in ROLES[1:]:
            missing = sorted(set(families) - set(networks[role].families))
            if missing:
                raise ValueError(f"{role}: network family missing: {', '.join(missing)}")
        for family in families:
            for kind, coordinate in (("link", "link_id"), ("node", "node_id")):
                reference = networks["combined"].groups.get(_group(family, kind))
                if reference is None:
                    continue
                expected = set(reference[coordinate].to_numpy().tolist())
                for role in ROLES[1:]:
                    group = networks[role].groups.get(_group(family, kind))
                    if group is None:
                        raise ValueError(f"{role}: {family} lacks group {_group(family, kind)}")
                    actual = set(group[coordinate].to_numpy().tolist())
                    if actual != expected:
                        missing = sorted(expected - actual)
                        extra = sorted(actual - expected)
                        raise ValueError(
                            f"{role}: {coordinate} set differs for {family} (missing {missing}, extra {extra})"
                        )
        for role, network in networks.items():
            for family in network.families:
                for statistic in DEFAULT_STATISTICS:
                    rule = _RULES.get(statistic)
                    if rule is None or rule.fate != "frequency" or family not in rule.families:
                        continue
                    group = network.groups.get(_group(family, statistic.kind))
                    present = group is not None and statistic.variable in group.variables
                    optional = rule.absent == "exchange"
                    if not present and not optional:
                        raise ValueError(
                            f"{role}: required statistic missing: {family} {statistic.kind}/{statistic.variable}"
                        )
                    state = "present" if present else "absent"
                    lines.append(
                        f"statistic: {role} | {family} | {statistic.kind}/{statistic.variable}"
                        f" | {state} | {'optional' if optional else 'required'}"
                    )
        experiment = configs["combined"].expected_experiment
        for group_path, variables in RECORDED_EXCHANGE.get(experiment, {}).items():
            group = networks["combined"].groups.get(group_path)
            for variable in variables:
                if group is None or variable not in group.variables:
                    raise ValueError(f"combined: recorded exchange variable missing: {group_path} {variable}")
        lines.append(_NOTE)
    Path(report).write_text("\n".join(lines) + "\n", encoding="utf-8")


def _historical_lines(tree, config):
    root = zarr.open_group(str(tree), mode="r", use_consolidated=False)
    analysis_id = root.attrs.get("analysis_id")
    if analysis_id != _PREVIOUS_EXPERIMENT:
        raise ValueError(f"analysis_id {analysis_id!r} is not {_PREVIOUS_EXPERIMENT!r}")
    lines = []
    with load_bundle(config) as bundle:
        with ExitStack() as stack:
            for family in _HISTORICAL_FAMILIES:
                dataset = stack.enter_context(
                    xr.open_zarr(tree, group=f"{family}/surface/summary", chunks=None, decode_coords="all")
                )
                for axis in ("y", "x"):
                    if not np.array_equal(dataset.coords[axis].values, bundle.peak_depth.coords[axis].values):
                        raise ValueError(f"{family}: ordered {axis} coordinates differ from the combined bundle")
                crs = _read_crs(dataset, root, family) or config.crs
                if crs != bundle.crs:
                    raise ValueError(f"{family}: CRS {crs!r} differs from the combined bundle {bundle.crs!r}")
                events = dataset["event_id"].values.tolist()
                if len(set(events)) != len(events):
                    raise ValueError(f"{family}: duplicate event_id values")
                index = {event: position for position, event in enumerate(events)}
                reference = bundle.events["event_id"].tolist()
                missing = sorted(set(reference) - set(index))
                extra = sorted(set(index) - set(reference))
                if missing or extra:
                    raise ValueError(f"{family}: event_id sets differ (missing {missing}, extra {extra})")
                ordered = dataset[_SOURCE_DEPTH].transpose("event_id", "y", "x")
                previous = ordered.values[np.array([index[event] for event in reference])]
                current = bundle.peak_depth.sel(family=family).values.astype(np.float64)
                difference = current - previous.astype(np.float64)
                finite = difference[np.isfinite(difference)]
                if finite.size:
                    mean = float(finite.mean())
                    p1, p50, p99 = (float(value) for value in np.percentile(finite, (1, 50, 99)))
                else:
                    mean = p1 = p50 = p99 = float("nan")
                above = int(np.count_nonzero(np.abs(finite) > 0.01))
                lines.append(
                    f"{_COMPARED_PREFIX}{analysis_id} | family: {family}"
                    f" | finite cell-events: {finite.size} | mean: {mean:.6g} | p1: {p1:.6g}"
                    f" | p50: {p50:.6g} | p99: {p99:.6g} | above 0.01 m: {above}"
                )
    return lines


def historical(tree, combined_path, report):
    """Append the previous-experiment comparison; a failed comparison is not a failure."""
    try:
        lines = _historical_lines(Path(tree), load_config(combined_path))
    except (OSError, ValueError) as exc:
        lines = [f"{_UNAVAILABLE_PREFIX} {exc}"]
    except KeyError as exc:
        lines = [f"{_UNAVAILABLE_PREFIX} previous tree lacks {exc.args[0]}"]
    with Path(report).open("a", encoding="utf-8") as stream:
        for line in lines:
            stream.write(line + "\n")


def verify_report(path, paths):
    """Refuse a committed report whose role digests, witnesses or historical section do not hold."""
    configs = _configs(paths)
    text = Path(path).read_text(encoding="utf-8")
    roles = {}
    compared = []
    unavailable = 0
    for line in text.splitlines():
        if line.startswith("role: "):
            fields = line.split(" | ")
            if len(fields) != 1 + len(_ROLE_FIELDS):
                raise ValueError(f"{path}: malformed role line: {line!r}")
            role = fields[0][len("role: ") :]
            if role not in ROLES:
                raise ValueError(f"{path}: unknown role {role!r}")
            values = {}
            for field in fields[1:]:
                name, separator, value = field.partition(": ")
                if not separator or name not in _ROLE_FIELDS or not value:
                    raise ValueError(f"{path}: malformed role field {field!r}")
                values[name] = value
            if set(values) != set(_ROLE_FIELDS):
                raise ValueError(f"{path}: role {role} must carry {', '.join(_ROLE_FIELDS)}")
            if role in roles:
                raise ValueError(f"{path}: repeated role line for {role}")
            roles[role] = values
        elif line.startswith(_COMPARED_PREFIX):
            compared.append(line)
        elif line.startswith(_UNAVAILABLE_PREFIX):
            unavailable += 1
    if set(roles) != set(ROLES):
        raise ValueError(f"{path}: role lines cover {sorted(roles)}, expected {sorted(ROLES)}")
    for role, values in roles.items():
        config = configs[role]
        if values["manifest_sha256"] != file_digest(config.bundle_dir / MANIFEST_FILE):
            raise ValueError(f"{path}: role {role} manifest_sha256 does not match the current bundle")
        if values["source"] != str(_manifest(config).get("datatree")):
            raise ValueError(f"{path}: role {role} source {values['source']!r} differs from the manifest datatree")
    if unavailable:
        if unavailable != 1 or compared:
            raise ValueError(f"{path}: historical section mixes an unavailable line with compared lines")
    elif not compared:
        raise ValueError(f"{path}: missing historical section")
    else:
        families = []
        for line in compared:
            fields = line.split(" | ")
            if len(fields) != 8:
                raise ValueError(f"{path}: malformed historical line: {line!r}")
            experiment = fields[0][len(_COMPARED_PREFIX) :]
            if experiment != _PREVIOUS_EXPERIMENT:
                raise ValueError(f"{path}: historical comparison names {experiment!r}, not {_PREVIOUS_EXPERIMENT!r}")
            name, separator, family = fields[1].partition(": ")
            if not separator or name != "family" or family not in _HISTORICAL_FAMILIES:
                raise ValueError(f"{path}: malformed historical family field {fields[1]!r}")
            families.append(family)
        if sorted(families) != sorted(_HISTORICAL_FAMILIES):
            raise ValueError(f"{path}: historical families {families} do not name each of {_HISTORICAL_FAMILIES} once")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--probe-source", nargs=2, metavar=("CONFIG", "TREE"))
    mode.add_argument("--validate", action="store_true")
    mode.add_argument("--historical", metavar="TREE")
    mode.add_argument("--verify-report", metavar="PATH")
    parser.add_argument("--combined", metavar="CONFIG")
    parser.add_argument("--coastal", metavar="CONFIG")
    parser.add_argument("--pluvial", metavar="CONFIG")
    parser.add_argument("--statistics", choices=("default",), default="default")
    parser.add_argument("--report", metavar="PATH")
    parser.add_argument("--witness", action="append", default=[], metavar="ROLE=LOG")
    parser.add_argument("--source", action="append", default=[], metavar="ROLE=TREE")
    args = parser.parse_args(argv)
    try:
        if args.probe_source is not None:
            probe(*args.probe_source)
            return
        witnesses = _assignments(args.witness, "--witness")
        sources = _assignments(args.source, "--source")
        if args.historical is not None:
            if args.combined is None or args.report is None:
                raise ValueError("--historical requires --combined CONFIG and --report PATH")
            historical(Path(args.historical), args.combined, args.report)
            return
        missing = [
            name
            for name, value in (("--combined", args.combined), ("--coastal", args.coastal), ("--pluvial", args.pluvial))
            if value is None
        ]
        if missing:
            option = "--validate" if args.validate else "--verify-report"
            raise ValueError(f"{option} requires {', '.join(missing)}")
        paths = (args.combined, args.coastal, args.pluvial)
        if args.validate:
            if args.report is None:
                raise ValueError("--validate requires --report PATH")
            validate(paths, args.report, witnesses, sources)
            return
        verify_report(args.verify_report, paths)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
