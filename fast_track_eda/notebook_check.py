"""Check the executed hazard and infrastructure notebook against TO-4.

Display ``{"application/json": notebook_inventory(result)}`` with IPython's
``display(..., raw=True)`` after computing the hazard and optional network.
Give each figure cell its ``figure_cell_id(kind, key, target)`` (for network
maps, use the IDs yielded by ``network_figures``) and call ``display_figure``.
Run ``python -m fast_track_eda.notebook_check PATH``.
"""

import argparse
import json
from pathlib import Path
from re import fullmatch

from .figures import figure_cell_id, record_length_caption
from .hazard import HazardResult
from .network import _RULES, DEFAULT_PAIRED_COMPARISONS, DEFAULT_THRESHOLD_PAIRS, NetworkResult, Statistic
from .network_figures import _network_inventory, _network_maps, _tuples

INVENTORY_KEY = "fast_track_eda_hazard_inventory"
TARGETS = (1, 2, 5, 10)


def notebook_inventory(result: HazardResult, network: NetworkResult | None = None) -> dict:
    """JSON witness of the hazard and, when supplied, network analyses."""
    inventory = {
        "coverage_lengths": {project: len(grid.coverage_years) for project, grid in result.projects.items()},
        "families": [list(key) for key in result.families],
        "contrasts": [[list(left), list(right)] for left, right in result.contrasts],
    }
    if network is not None:
        inventory["network"] = _network_inventory(network)
        inventory["network"]["exchange_projects"] = sorted(
            {project for project, _, item in network.frequency if _is_exchange(item)}
        )
    return {INVENTORY_KEY: inventory}


def _is_exchange(item: Statistic) -> bool:
    return item in _RULES and _RULES[item].absent == "exchange"


def _check_absences(inventory: dict, projects: set[str]) -> None:
    exchange_projects = set(inventory["exchange_projects"])
    seen = set()
    for absence in inventory["absent"]:
        project, collection, variable = (absence[name] for name in ("project", "collection", "variable"))
        item = _tuples(absence["item"])
        key = (project, "tritonswmm", item)
        statistic = None
        if collection == "statistics" and len(item) == 2:
            statistic = Statistic(*item)
        elif collection == "thresholds" and len(item) == 5:
            statistic = Statistic(*item[:2])
        elif collection == "paired_comparisons" and item in DEFAULT_PAIRED_COMPARISONS:
            key = (project, item)
            statistic = Statistic("node", item[0])
        elif collection == "threshold_pairs" and item in DEFAULT_THRESHOLD_PAIRS:
            statistic = Statistic(*item[2][:2])
        identity = (collection, key)
        if (
            statistic is None
            or statistic.variable != variable
            or not _is_exchange(statistic)
            or project not in projects
            or project in exchange_projects
            or identity in seen
            or any(_tuples(row) == key for row in inventory[collection])
        ):
            raise ValueError(f"Invalid recorded network absence for {project}: {collection} {item!r} ({variable})")
        seen.add(identity)


def _add_network_figures(expected: dict, inventory: dict, hazard_lengths: dict) -> None:
    families = [tuple(key) for key in inventory["families"]]
    family_set = set(families)
    lengths = inventory["coverage_lengths"]
    if (
        len(family_set) != len(families)
        or lengths.keys() != {project for project, _ in families}
        or any(type(length) is not int or hazard_lengths.get(project) != length for project, length in lengths.items())
    ):
        raise ValueError("Network inventory families and coverage lengths must match their hazard projects")
    targets = inventory["targets"]
    if len(targets) != len(TARGETS) or set(targets) != set(TARGETS):
        raise ValueError("Network inventory must name the 1-, 2-, 5- and 10-year targets")
    _check_absences(inventory, set(lengths))

    for spec in _network_maps(inventory):
        project, *details = spec.key
        if spec.kind == "network-paired-comparison":
            participating = ("tritonswmm", "swmm_only")
        elif spec.kind in ("network-contrast", "network-threshold-comparison"):
            participating = details[:2]
        else:
            participating = details[:1]
        label = f"{spec.kind} {spec.key!r}" + ("" if spec.target is None else f" at {spec.target:g} years")
        if any((project, family) not in family_set for family in participating):
            raise ValueError(f"Unknown network family in {label}")
        cell_id = spec.cell_id
        if cell_id in expected:
            raise ValueError(f"Duplicate figure in network inventory: {label}")
        expected[cell_id] = label, record_length_caption(lengths[project]) if spec.needs_caption else None


def _expected_figures(inventory: dict) -> dict[str, tuple[str, str | None]]:
    families = [tuple(key) for key in inventory["families"]]
    lengths = inventory["coverage_lengths"]
    if not families or len(families) != len(set(families)):
        raise ValueError("Hazard inventory must name at least one family and must not repeat families")
    if set(lengths) != {project for project, _ in families} or any(
        type(n_years) is not int or n_years <= 0 for n_years in lengths.values()
    ):
        raise ValueError("Hazard inventory must give a positive coverage length for each project")
    expected = {}

    def add(kind, key, target, project):
        label = f"{kind} {key!r}" + ("" if target is None else f" at {target:g} years")
        caption = record_length_caption(lengths[project]) if target == 10 or kind == "area" else None
        cell_id = figure_cell_id(kind, key, target)
        if cell_id in expected:
            raise ValueError(f"Duplicate figure in hazard inventory: {label}")
        expected[cell_id] = (label, caption)

    for key in families:
        for target in TARGETS:
            for kind in ("binned", "continuous", "ci-width"):
                add(kind, key, target, key[0])
        add("area", key, None, key[0])
    contrasted = set()
    for pair in inventory["contrasts"]:
        left, right = map(tuple, pair)
        if left[0] != right[0]:
            raise ValueError(f"Cross-project contrast refused: {left!r} minus {right!r}")
        if left == right or left not in families or right not in families:
            raise ValueError(f"Contrast must name two distinct inventory families: {left!r} minus {right!r}")
        contrasted.update((left, right))
        for target in TARGETS:
            add("contrast", (left, right), target, left[0])
    projects_with_multiple_families = {project for project in lengths if sum(key[0] == project for key in families) > 1}
    missing_contrasts = [key for key in families if key[0] in projects_with_multiple_families and key not in contrasted]
    if missing_contrasts:
        raise ValueError(f"Hazard inventory lacks contrasts for {missing_contrasts!r}")
    if "network" in inventory:
        _add_network_figures(expected, inventory["network"], lengths)
    return expected


def _text(value: str | list[str]) -> str:
    return "".join(value)


def check_notebook(path: str | Path) -> None:
    """Raise ValueError unless the executed notebook has the complete figure set."""
    cells = json.loads(Path(path).read_text(encoding="utf-8"))["cells"]
    if (
        not cells
        or cells[0]["cell_type"] != "markdown"
        or not all(
            phrase in " ".join(_text(cells[0]["source"]).casefold().split())
            for phrase in ("one-off improvisation", "not prior art", "no design momentum")
        )
    ):
        raise ValueError("The first cell must be markdown with the not-prior-art disclaimer")

    inventories = []
    figure_cells = {}
    seen_ids = set()
    for index, cell in enumerate(cells):
        cell_id = cell.get("id")
        if cell_id is not None:
            if not isinstance(cell_id, str) or not fullmatch(r"[A-Za-z0-9_-]{1,64}", cell_id) or cell_id in seen_ids:
                raise ValueError(f"Cell {index} has an invalid or duplicate cell ID: {cell_id!r}")
            seen_ids.add(cell_id)
        if cell["cell_type"] != "code":
            continue
        if _text(cell["source"]).strip() and cell.get("execution_count") is None:
            raise ValueError(f"Cell {index} has not executed")
        images, captions = 0, set()
        for output in cell["outputs"]:
            if output["output_type"] == "error":
                raise ValueError(f"Cell {index} failed: {output['ename']}: {output['evalue']}")
            data = output.get("data", {})
            payload = data.get("application/json")
            if isinstance(payload, dict) and INVENTORY_KEY in payload:
                inventories.append(payload[INVENTORY_KEY])
            images += any(mime.startswith("image/") and content for mime, content in data.items())
            if "text/markdown" in data:
                captions.add(_text(data["text/markdown"]).strip())
        if images:
            if cell_id is None or cell.get("execution_count") is None or images != 1:
                raise ValueError(f"Figure cell {index} needs a cell ID and exactly one executed image output")
            figure_cells[cell_id] = captions

    if len(inventories) != 1 or not isinstance(inventories[0], dict):
        raise ValueError("The executed notebook must emit exactly one hazard inventory")
    expected = _expected_figures(inventories[0])
    for cell_id, (label, caption) in expected.items():
        if cell_id not in figure_cells:
            raise ValueError(f"Missing figure image for {label} in cell {cell_id}")
        if caption is not None and caption not in figure_cells[cell_id]:
            raise ValueError(f"Missing record-length caption for {label} in cell {cell_id}: {caption}")
    if unexpected := figure_cells.keys() - expected.keys():
        raise ValueError(f"Unexpected figure cell IDs: {', '.join(sorted(unexpected))}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", type=Path)
    args = parser.parse_args()
    try:
        check_notebook(args.notebook)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"{args.notebook}: {exc}\n")
    print(f"{args.notebook}: TO-4 notebook structure passed")


if __name__ == "__main__":
    main()
