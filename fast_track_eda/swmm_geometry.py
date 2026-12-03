"""Read model geometry for the elements represented in the reduced network."""

import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

_LINK_SECTIONS = {
    "CONDUITS": "conduit",
    "PUMPS": "pump",
    "ORIFICES": "orifice",
    "WEIRS": "weir",
    "OUTLETS": "outlet",
}


@dataclass
class Geometry:
    nodes: dict[str, tuple[float, float]]
    links: dict[str, tuple[str, str, str]]
    vertices: dict[str, list[tuple[float, float]]]
    polygons: dict[str, list[tuple[float, float]]]


def read_geometry(path: Path) -> Geometry:
    geometry = Geometry({}, {}, defaultdict(list), defaultdict(list))
    section = ""
    with path.open(encoding="utf-8-sig") as model:
        for number, line in enumerate(model, 1):
            text = line.partition(";")[0].strip()
            if not text:
                continue
            if text.startswith("[") and text.endswith("]"):
                section = text[1:-1].upper()
                continue
            if section not in _LINK_SECTIONS and section not in {"COORDINATES", "VERTICES", "POLYGONS"}:
                continue
            element, *fields = text.split(maxsplit=3)
            try:
                a, b = fields[:2]
                if section in _LINK_SECTIONS:
                    geometry.links[element] = _LINK_SECTIONS[section], a, b
                else:
                    point = float(a), float(b)
                    if not all(map(math.isfinite, point)):
                        raise ValueError("non-finite coordinate")
                    if section == "COORDINATES":
                        geometry.nodes[element] = point
                    elif section == "VERTICES":
                        geometry.vertices[element].append(point)
                    else:
                        geometry.polygons[element].append(point)
            except ValueError as exc:
                raise ValueError(f"{path}:{number}: invalid [{section}] geometry for {element!r}") from exc
    return geometry
