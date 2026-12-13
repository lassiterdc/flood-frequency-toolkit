from copy import deepcopy

import pytest

from fast_track_eda.figures import figure_cell_id
from fast_track_eda.products import DRIVERS

from .test_notebook_check import _attribution_notebook, _check_attribution


ALL_EVENT_IDS = tuple(figure_cell_id(f"attribution-all-events-{driver}", ()) for driver in DRIVERS)


@pytest.mark.parametrize("cell_id", ALL_EVENT_IDS)
@pytest.mark.parametrize("mutation", ["missing", "duplicate", "two-images", "move-after-event"])
def test_validator_requires_each_all_events_product_at_the_start(tmp_path, cell_id, mutation):
    notebook = _attribution_notebook(tmp_path)
    cells = notebook["cells"]
    index = next(i for i, cell in enumerate(cells) if cell["id"] == cell_id)
    _check_attribution(tmp_path, notebook)
    if mutation == "missing":
        cells.pop(index)
    elif mutation == "duplicate":
        cells.insert(index + 1, deepcopy(cells[index]))
    elif mutation == "two-images":
        cells[index]["outputs"].append(deepcopy(cells[index]["outputs"][0]))
    else:
        cell = cells.pop(index)
        after = next(i for i, current in enumerate(cells) if current["id"].startswith("attribution-event-fraction-"))
        cells.insert(after + 1, cell)
    with pytest.raises(ValueError):
        _check_attribution(tmp_path, notebook)


def test_validator_refuses_swapped_all_events_figures(tmp_path):
    notebook = _attribution_notebook(tmp_path)
    cells = notebook["cells"]
    first, *_, last = (next(i for i, cell in enumerate(cells) if cell["id"] == id_) for id_ in ALL_EVENT_IDS)
    _check_attribution(tmp_path, notebook)
    cells[first], cells[last] = cells[last], cells[first]
    with pytest.raises(ValueError):
        _check_attribution(tmp_path, notebook)
