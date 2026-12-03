"""Check the executed hazard notebook against TO-4.

Display ``{"application/json": notebook_inventory(result)}`` with IPython's
``display(..., raw=True)`` after computing the hazard. Give each figure cell
its ``figure_cell_id(kind, key, target)`` and use ``display_figure`` in it.
The required kinds are binned, continuous, ci-width, contrast and area; the
area cell uses no target. Run ``python -m fast_track_eda.notebook_check PATH``.
"""

import argparse
import json
from pathlib import Path
from re import fullmatch

from .figures import figure_cell_id, record_length_caption
from .hazard import HazardResult

INVENTORY_KEY = "fast_track_eda_hazard_inventory"
TARGETS = (1, 2, 5, 10)


def notebook_inventory(result: HazardResult) -> dict:
    """JSON witness of which families, paired contrasts and rosters actually ran."""
    return {
        INVENTORY_KEY: {
            "coverage_lengths": {project: len(grid.coverage_years) for project, grid in result.projects.items()},
            "families": [list(key) for key in result.families],
            "contrasts": [[list(left), list(right)] for left, right in result.contrasts],
        }
    }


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
