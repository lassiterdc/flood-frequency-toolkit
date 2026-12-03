"""Read the mock project schema shared with the private estate."""

import argparse
from dataclasses import dataclass
from pathlib import Path

EXPERIMENT_ROLES = {
    "norfolk_observed_event_v0_3_0": "combined",
    "norfolk_observed_event_coastal_only_v0_3_0": "coastal-only",
    "norfolk_observed_event_pluvial_only_v0_3_0": "pluvial-only",
    "norfolk_observed_event_loose_v0_3_0": "loose",
}

_FIELDS = {
    "project": str,
    "datatree": str,
    "event_index": str,
    "expected_experiment": str,
    "expected_role": str,
    "expected_families": list,
    "coverage_years": list,
    "bundle_dir": str,
}


@dataclass(frozen=True)
class ProjectConfig:
    project: str
    datatree: Path
    event_index: Path
    expected_experiment: str
    expected_role: str
    expected_families: tuple[str, ...]
    coverage_years: tuple[int, ...]
    bundle_dir: Path


def load_config(path: str | Path) -> ProjectConfig:
    import yaml

    path = Path(path)

    def error(field, message):
        return ValueError(f"{path}: {field}: {message}")

    try:
        contents = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"{path}: invalid YAML: {exc}") from exc
    if not isinstance(contents, dict):
        raise ValueError(f"{path}: expected a mapping of project fields")
    for field, expected_type in _FIELDS.items():
        if field not in contents:
            raise error(field, "missing field")
        if type(contents[field]) is not expected_type:
            raise error(field, f"expected {expected_type.__name__}")
    for field in contents.keys() - _FIELDS.keys():
        raise error(field, "unexpected field")
    for field, item_type in (("expected_families", str), ("coverage_years", int)):
        values = contents[field]
        if not values or any(type(value) is not item_type for value in values):
            raise error(field, f"expected a non-empty list of {item_type.__name__} values")
        if len(set(values)) != len(values):
            raise error(field, "duplicate entries")
    if contents["project"] != path.stem:
        raise error("project", f"must match the file stem {path.stem!r}")
    for field in ("datatree", "event_index"):
        if not Path(contents[field]).is_absolute():
            raise error(field, "expected an absolute Rivanna path")
    bundle_dir = Path(contents["bundle_dir"])
    if bundle_dir.is_absolute() or ".." in bundle_dir.parts:
        raise error("bundle_dir", "expected a path within the estate root")
    if contents["expected_experiment"] not in EXPERIMENT_ROLES:
        raise error("expected_experiment", "unknown analysis_id")
    if contents["expected_role"] not in EXPERIMENT_ROLES.values():
        raise error("expected_role", "unknown driver role")
    return ProjectConfig(
        project=contents["project"],
        datatree=Path(contents["datatree"]),
        event_index=Path(contents["event_index"]),
        expected_experiment=contents["expected_experiment"],
        expected_role=contents["expected_role"],
        expected_families=tuple(contents["expected_families"]),
        coverage_years=tuple(contents["coverage_years"]),
        bundle_dir=path.resolve().parent.parent / bundle_dir,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", nargs="+", required=True, metavar="CONFIG")
    args = parser.parse_args(argv)
    for path in args.check:
        try:
            config = load_config(path)
        except (OSError, ValueError) as exc:
            parser.exit(1, f"{exc}\n")
        print(f"{path}: {config.project} OK")


if __name__ == "__main__":
    main()
