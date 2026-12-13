"""Where the flood exposure of census blocks, roads and buildings comes from: pluvial, coastal or compound (DR-9).

Both products read the cellwise attribution fractions of one X-year map (``FamilyAttribution.point`` at one target:
planes in pluvial, coastal, compound order, NaN where the cell's combined depth is below the flooding threshold) and
the incidence of the layer on the same grid. A cell is exposed when its three fractions are finite. A fraction is
signed (the compound fraction is negative where a single-driver run is deeper than the combined run), so a cell's
split into the three drivers clips the negative fraction to zero and divides by the sum of the three.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import attribution as _attribution
from .exposure_layers import Incidence

DRIVERS = ("pluvial", "coastal", "compound")
# The classes of ``feature_dominant_driver`` are the dominance codes of the attribution module (0 to 2 the driver
# with the largest fraction, 3 an exact tie) and its code 4, no flooded cell, here ``NOT_EXPOSED``.
DOMINANT_CLASSES = ("pluvial", "coastal", "compound", "tie")
TIE = _attribution._TIE
NOT_EXPOSED = _attribution._BELOW_THRESHOLD
assert (_attribution._PLUVIAL_DOMINANT, _attribution._COASTAL_DOMINANT, _attribution._COMPOUND_DOMINANT) == (0, 1, 2)


def _fraction_planes(incidence: Incidence, fractions: np.ndarray) -> np.ndarray:
    """The (3, used cells) fractions of the incidence's cells, as float64."""
    planes = np.asarray(fractions, dtype=np.float64)
    if planes.shape != (len(DRIVERS), *incidence.grid.shape):
        raise ValueError(
            f"fractions must be the {len(DRIVERS)} driver planes of the grid, shape "
            f"{(len(DRIVERS), *incidence.grid.shape)}, got {planes.shape}"
        )
    return planes.reshape(len(DRIVERS), -1)[:, incidence.used_cells]


def _exposed(planes: np.ndarray) -> np.ndarray:
    return np.isfinite(planes).all(axis=0)


def unit_driver_shares(incidence: Incidence, fractions: np.ndarray) -> pd.DataFrame:
    """Per census unit, the exposed area split into pluvial, coastal and compound shares at one X-year map.

    ``incidence`` is the polygon incidence of the units. Each exposed cell divides its weight among the drivers by
    its fractions, the negative compound fraction clipped to zero and the three divided by their sum; a unit's
    share of a driver is the sum of those parts over its cells divided by its exposed area, so the three shares
    sum to 1. Indexed by feature_id: ``exposed_area_m2`` and one share column per driver, NaN where the unit has no
    exposed cell.
    """
    if incidence.kind != "polygon":
        raise ValueError("driver shares of an area need a polygon incidence")
    planes = _fraction_planes(incidence, fractions)
    usable = _exposed(planes)
    clipped = np.where(usable, np.clip(planes, 0.0, None), 0.0)
    total = clipped.sum(axis=0)
    usable &= total > 0
    split = np.divide(clipped, total, out=np.zeros_like(clipped), where=usable)
    weight = incidence.matrix()
    exposed = weight @ usable.astype(np.float64)
    parts = {driver: weight @ split[i] for i, driver in enumerate(DRIVERS)}
    result = {"exposed_area_m2": exposed}
    for driver, part in parts.items():
        result[driver] = np.divide(part, exposed, out=np.full_like(part, np.nan), where=exposed > 0)
    return pd.DataFrame(result, index=pd.Index(incidence.features["feature_id"].to_numpy(), name="feature_id"))


@dataclass(frozen=True)
class DominantDrivers:
    """``features``: per feature_id the dominance ``driver_class`` (a code of ``DOMINANT_CLASSES``, or
    ``NOT_EXPOSED``) and its ``exposed_measure`` (area in m2 or length in m on exposed cells). ``totals``: the exposed
    measure summed per class of ``DOMINANT_CLASSES``, a class no feature takes at zero."""

    features: pd.DataFrame
    totals: pd.Series


def feature_dominant_driver(incidence: Incidence, fractions: np.ndarray) -> DominantDrivers:
    """Class each exposed road or building by its dominant driver at one X-year map, and total the measure per class.

    A feature's fractions are the means of its exposed cells' fractions weighted by the incidence weight (length or
    area); the attribution module's dominance rule (``attribution._dominance_code``: the largest fraction wins, a
    negative compound fraction never does, an exact tie is its own class) then classes the feature. A feature with
    no exposed cell is ``NOT_EXPOSED`` and counts in no total.
    """
    planes = _fraction_planes(incidence, fractions)
    usable = _exposed(planes)
    weight = incidence.matrix()
    measure = weight @ usable.astype(np.float64)
    mean = [
        np.divide(weight @ np.where(usable, planes[i], 0.0), measure, out=np.full_like(measure, np.nan), where=measure > 0)
        for i in range(len(DRIVERS))
    ]
    with np.errstate(invalid="ignore"):
        winner = _attribution._dominance_code(*mean)
    classes = np.where(measure > 0, winner, NOT_EXPOSED).astype(np.int64)
    features = pd.DataFrame(
        {"driver_class": classes, "exposed_measure": measure},
        index=pd.Index(incidence.features["feature_id"].to_numpy(), name="feature_id"),
    )
    totals = pd.Series(
        [features.loc[features["driver_class"] == code, "exposed_measure"].sum() for code in range(len(DOMINANT_CLASSES))],
        index=pd.Index(DOMINANT_CLASSES, name="driver_class"),
        name="exposed_measure",
    )
    return DominantDrivers(features, totals)
