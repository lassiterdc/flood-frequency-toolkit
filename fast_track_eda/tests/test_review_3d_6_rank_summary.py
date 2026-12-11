"""Independent checks of the dual rank representation and its notebook product contract."""

import numpy as np
import pytest
from matplotlib.container import BarContainer
from scipy.stats import spearmanr

from fast_track_eda.figures import figure_cell_id
from fast_track_eda.figures_resolution import rank_agreement_figure, rank_disagreement_figure
from fast_track_eda.notebook_check import check_resolution_notebook
from fast_track_eda.products import Q1_STATISTICS
from fast_track_eda.resolution import COMPARED, compare_network
from fast_track_eda.spatial_eda import rank_summary

from .test_notebook_check import _code, _output, _resolution_notebook, _save, _without
from .test_resolution import _network


def test_dual_rank_views_use_matched_finite_elements_and_keep_unavailable_gaps():
    families = ("tritonswmm", "swmm_only")
    targets = (1.0, 2.0, 5.0, 10.0)
    members = ("t0p05", "t0p1", "t0p2", "t0p5", "t1p0")
    comparisons = {}
    for family in families:
        for statistic in Q1_STATISTICS:
            full = _network(
                "full", statistic, list("ABCDE"), [[1, 2, 3, 4, 5]] * len(targets), targets=targets, family=family
            )
            for i, member in enumerate(members):
                # The shared axis is reordered; B is removed and E is non-finite.
                # At target 2 only A and D have finite pairs. Ties and negative correlations both matter.
                values = [[1, 2, 4 + i, np.nan], [4, 1, np.nan, np.nan], [4, 4, 1, np.nan], [4, 2, 1, np.nan]]
                other = _network(member, statistic, list("DACE"), values, targets=targets, family=family)
                comparison = compare_network(
                    full, other, reference_project="full", member_project=member, family=family, statistic=statistic
                )
                comparisons[member, family, statistic] = comparison
                for j, rank in enumerate(comparison.rank):
                    mask = comparison.status[j] == COMPARED
                    assert rank.shared == mask.sum()
                    if j == 1:
                        assert rank.rho is None and rank.shared == 2 and rank.reason
                    else:
                        rho = spearmanr(
                            comparison.reference_values[j, mask], comparison.member_values[j, mask]
                        ).statistic
                        assert rank.rho == pytest.approx(rho, abs=1e-12)
            series = {m: comparisons[m, family, statistic].rank for m in members}
            points = rank_agreement_figure(series, targets, label=statistic.variable)
            bars = rank_disagreement_figure(series, targets, label=statistic.variable)
            lines = [line for line in points.axes[0].lines if line.get_marker() == "o"]
            containers = [c for c in bars.axes[0].containers if isinstance(c, BarContainer)]
            assert bars.axes[0].get_ylim()[0] == 0
            for line, container in zip(lines, containers, strict=True):
                expected = 1 - np.asarray(line.get_ydata())
                np.testing.assert_array_equal(container.datavalues, expected)
                assert np.isnan(container[1].get_height())
                assert container.get_label() == line.get_label()
    table = rank_summary(comparisons)
    keys = ["family", "statistic", "member", "target"]
    expected = {(f, s.variable, m, t) for f in families for s in Q1_STATISTICS for m in members for t in targets}
    assert len(table) == len(expected)
    assert set(table[keys].itertuples(index=False, name=None)) == expected
    missing = table[table.target == 2]
    assert missing.rho.isna().all() and missing.shared.eq(2).all() and missing.reason.notna().all()


def test_resolution_validator_rejects_missing_and_extra_rank_products(tmp_path):
    notebook, readiness, entries = _resolution_notebook(tmp_path)

    def check(name, candidate):
        return check_resolution_notebook(_save(tmp_path, name, candidate), readiness, tmp_path)

    assert check("valid.ipynb", notebook)
    for kind in ("resolution-rank", "resolution-rank-disagreement", "resolution-rank-summary", "resolution-provenance"):
        entry = next(e for e in entries if e.kind == kind)
        with pytest.raises(ValueError, match=f"missing required product {entry.cell_id}"):
            check("missing.ipynb", _without(notebook, {entry.cell_id}))

    extra_id = figure_cell_id("resolution-rank-disagreement", ("swmm_only", ("node", "not_a_statistic")))
    extra = _code(extra_id, "show_product()", _output(**{"image/png": "cG5n"}))
    with pytest.raises(ValueError, match=f"Unexpected figure cell IDs: {extra_id}"):
        check("extra.ipynb", {**notebook, "cells": [*notebook["cells"], extra]})
