"""Empirical peak-depth hazard and its event-ID attribution contract."""

from dataclasses import dataclass

import numpy as np
from scipy.stats.mstats import plotting_positions

FamilyKey = tuple[str, str]
ContrastKey = tuple[FamilyKey, FamilyKey]


@dataclass(frozen=True)
class Interval:
    """Point and confidence bounds with a leading target axis for frequency results."""

    point: np.ndarray
    lower: np.ndarray
    upper: np.ndarray


@dataclass(frozen=True)
class FamilyHazard(Interval):
    """Per-target event indices and packed membership with a trailing byte axis."""

    event_index: np.ndarray
    ci_mask: np.ndarray


@dataclass(frozen=True)
class ProjectGrid:
    event_ids: np.ndarray
    coverage_years: tuple[int, ...]
    x: np.ndarray
    y: np.ndarray
    crs: str
    manifest_sha256: str


@dataclass(frozen=True)
class HazardResult:
    """Hazard conditional on each project's coverage-year roster, in target order."""

    targets: tuple[float, ...]
    seed: int
    n_samples: int
    ci_alpha: float
    projects: dict[str, ProjectGrid]
    families: dict[FamilyKey, FamilyHazard]
    contrasts: dict[ContrastKey, Interval]


def calculate_positions(depth: np.ndarray) -> np.ndarray:
    """Weibull positions for a finite event vector, from legacy __utils.py:1555."""
    return np.asarray(plotting_positions(depth, alpha=0, beta=0))


def calculate_return_period(positions: np.ndarray, n_years: int, n_events: int) -> np.ndarray:
    """Convert plotting positions to years, from legacy __utils.py:1594."""
    positions = positions.clip(min=1e-10, max=1 - 1e-10)
    return 1 / ((1 - positions) * (n_events / n_years))


def return_period_axis(n_events: int, n_years: int) -> np.ndarray:
    return calculate_return_period(calculate_positions(np.arange(n_events)), n_years, n_events)


def per_event_return_periods(depth: np.ndarray, n_years: int) -> np.ndarray:
    """Return periods in event order on the last axis, from legacy __utils.py:1739.

    Expect finite cells; the caller masks cells outside the analysis domain.
    Ranking each cell with argsort assigns the same positions as mstats on its
    event vector, including distinct ranks when event depths tie.
    """
    n_events = depth.shape[-1]
    order = depth.argsort(axis=-1)
    periods = np.empty(depth.shape, dtype=np.float64)
    np.put_along_axis(periods, order, return_period_axis(n_events, n_years), axis=-1)
    return periods


def depth_visible(depth: np.ndarray, threshold: float) -> np.ndarray:
    """The cells whose return-period depth is finite and at or above the flooding threshold.

    This is the one mask of every per-cell return-period product: a cell below it has no value, whatever the
    events behind it hold. The threshold must be positive and finite.
    """
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("The flooding threshold must be positive and finite")
    return np.isfinite(depth) & (depth >= threshold)


def select_xyear(depth: np.ndarray, return_periods: np.ndarray, target: float) -> tuple[np.ndarray, np.ndarray]:
    """Select the nearest unquantized period, from legacy __utils.py:682 (701–703)."""
    index = np.abs(return_periods - target).argmin(axis=-1)
    return np.take_along_axis(depth, index[..., None], axis=-1)[..., 0], index


def pack_ci_events(depth: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    """Pack inclusive event membership, from legacy __utils.py:613 (629–631)."""
    return np.packbits((depth >= lower[..., None]) & (depth <= upper[..., None]), axis=-1)


def xyear_event_ids(result: HazardResult, project: str, family: str, target: float) -> np.ndarray:
    """Return a (y, x) array of event-ID strings; out-of-domain cells are empty strings."""
    events = result.projects[project].event_ids
    index = result.families[project, family].event_index[result.targets.index(target)]
    return np.concatenate((events, [""]))[index]


def ci_event_ids(result: HazardResult, project: str, family: str, target: float, y: int, x: int) -> list[str]:
    """Return the CI events of one positional (y, x) cell in events.csv order."""
    events = result.projects[project].event_ids
    packed = result.families[project, family].ci_mask[result.targets.index(target), y, x]
    return events[np.unpackbits(packed, count=len(events)).view(np.bool_)].tolist()
