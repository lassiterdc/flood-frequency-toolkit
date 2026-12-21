"""Read the mock project schema shared with the private estate."""

import argparse
import re
from dataclasses import dataclass
from pathlib import Path

RESOLUTION_ROLE = "resolution"

EXPERIMENT_ROLES = {
    "norfolk_observed_event_hecras_v0_3_0": "combined",
    "norfolk_observed_event_hecras_landcover_v0_3_0": "combined",
    "norfolk_observed_event_loose_v0_3_0": "combined",
    "norfolk_observed_event_v0_3_0": "combined",
    "norfolk_observed_event_coastal_only_v0_3_0": "coastal-only",
    "norfolk_observed_event_pluvial_only_v0_3_0": "pluvial-only",
}
# DR-52, OI-12 B: a resolution member's analysis id is member_{id}, a rule and not a table, so a producer
# revision of the cohort edits no code. {id} is checked against the config's member and the reducer's --member.
MEMBER_PREFIX = "member_"
_MEMBER_ANALYSIS = re.compile(rf"{MEMBER_PREFIX}[A-Za-z0-9][A-Za-z0-9_]*")
ROLES = (*dict.fromkeys(EXPERIMENT_ROLES.values()), RESOLUTION_ROLE)


def analysis_role(analysis_id: str) -> str | None:
    """The driver role an analysis id resolves to, or None for an id no role admits."""
    if analysis_id in EXPERIMENT_ROLES:
        return EXPERIMENT_ROLES[analysis_id]
    return RESOLUTION_ROLE if _MEMBER_ANALYSIS.fullmatch(analysis_id) else None


_FIELDS = {
    "project": str,
    "datatree": str,
    "event_index": str,
    "expected_experiment": str,
    "expected_role": str,
    "expected_families": list,
    "network_families": list,
    "crs": str,
    "swmm_model": str,
    "coverage_years": list,
    "bundle_dir": str,
}

# Fields only a resolution member config carries (DR-41); each is absent from every other config.
_MEMBER_FIELDS = {"member": str, "variant_table": str}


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
    crs: str
    network_families: tuple[str, ...] = ()
    swmm_model: Path | None = None
    member: str | None = None
    variant_table: Path | None = None


def is_epsg_crs(value: str) -> bool:
    return re.fullmatch(r"EPSG:[0-9]+", value) is not None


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
    for field, expected_type in _MEMBER_FIELDS.items():
        if field in contents and type(contents[field]) is not expected_type:
            raise error(field, f"expected {expected_type.__name__}")
    for field in contents.keys() - _FIELDS.keys() - _MEMBER_FIELDS.keys():
        raise error(field, "unexpected field")
    for field, item_type in (("expected_families", str), ("network_families", str), ("coverage_years", int)):
        values = contents[field]
        if (not values and field != "network_families") or any(type(value) is not item_type for value in values):
            qualifier = "" if field == "network_families" else "non-empty "
            raise error(field, f"expected a {qualifier}list of {item_type.__name__} values")
        if len(set(values)) != len(values):
            raise error(field, "duplicate entries")
    if contents["project"] != path.stem:
        raise error("project", f"must match the file stem {path.stem!r}")
    for field in ("datatree", "event_index", "swmm_model"):
        if not Path(contents[field]).is_absolute():
            raise error(field, "expected an absolute Rivanna path")
    if not is_epsg_crs(contents["crs"]):
        raise error("crs", "expected EPSG:digits")
    bundle_dir = Path(contents["bundle_dir"])
    if bundle_dir.is_absolute() or ".." in bundle_dir.parts:
        raise error("bundle_dir", "expected a path within the estate root")
    if analysis_role(contents["expected_experiment"]) is None:
        raise error("expected_experiment", "unknown analysis_id")
    if contents["expected_role"] not in ROLES:
        raise error("expected_role", "unknown driver role")
    if (analysis_role(contents["expected_experiment"]) == RESOLUTION_ROLE) != (
        contents["expected_role"] == RESOLUTION_ROLE
    ):
        raise error("expected_role", f"{RESOLUTION_ROLE} exactly for a {MEMBER_PREFIX}{{id}} expected_experiment")
    if contents["expected_role"] == RESOLUTION_ROLE and "member" not in contents:
        raise error("member", f"required when expected_role is {RESOLUTION_ROLE}")
    if "member" in contents and contents["expected_role"] != RESOLUTION_ROLE:
        raise error("member", f"refused unless expected_role is {RESOLUTION_ROLE}")
    if not contents.get("member", "x"):
        raise error("member", "expected a non-empty member key")
    if "member" in contents and contents["expected_experiment"] != f"{MEMBER_PREFIX}{contents['member']}":
        raise error(
            "expected_experiment", f"must be {MEMBER_PREFIX}{{member}}, here {MEMBER_PREFIX}{contents['member']}"
        )
    if ("variant_table" in contents) != ("member" in contents):
        raise error("variant_table", "required with member, and refused without it")
    if "variant_table" in contents and not Path(contents["variant_table"]).is_absolute():
        raise error("variant_table", "expected an absolute path (the Rivanna path of the campaign's variant_table.csv)")
    return ProjectConfig(
        project=contents["project"],
        datatree=Path(contents["datatree"]),
        event_index=Path(contents["event_index"]),
        expected_experiment=contents["expected_experiment"],
        expected_role=contents["expected_role"],
        expected_families=tuple(contents["expected_families"]),
        network_families=tuple(contents["network_families"]),
        crs=contents["crs"],
        swmm_model=Path(contents["swmm_model"]),
        coverage_years=tuple(contents["coverage_years"]),
        bundle_dir=path.resolve().parent.parent / bundle_dir,
        member=contents.get("member"),
        variant_table=Path(contents["variant_table"]) if "variant_table" in contents else None,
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
