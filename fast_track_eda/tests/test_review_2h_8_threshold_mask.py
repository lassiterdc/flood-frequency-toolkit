"""Independent review of chunk 2h.8: every per-cell return-period product has no value below the flooding threshold.

The expected values are hand-worked from the raw depths (no module output is read back as an oracle): a cell whose
X-year combined depth is below the base flooding threshold has no value in any product, whatever its confidence
interval members hold; a flooded cell is unchanged; the exceedance class map keeps its class for a flooded cell.
"""

import numpy as np
import pytest

from fast_track_eda import attribution
from fast_track_eda.products import EXCEEDANCE_CLASSES, SensitivitySet, variant_name
from fast_track_eda.tests.test_attribution import _all_members, _hazard, _planes, _run, _three, _value, _xyear

T21 = SensitivitySet.t21()
DEEP = 0.0078125  # 2**-7, below the 0.01 m base threshold and exact in float32

# Three events per cell. Every cell holds E1 and E2 as deep CI members; only the X-year event differs.
#   (0, 0) hidden : X-year event E0 = 2**-7 m (below 0.01 m)
#   (0, 1) shown  : X-year event E1 = 2 m
#   (0, 2) shown  : X-year event E0 = 0.0625 m (above 0.01 m, below the 0.1 m sensitivity threshold)
COMBINED = {(0, 0): [DEEP, 2.0, 1.0], (0, 1): [DEEP, 2.0, 1.0], (0, 2): [0.0625, 2.0, 1.0]}
PLUVIAL = {cell: [0.003, 1.5, 0.5] for cell in COMBINED}
COASTAL = {cell: [0.002, 0.1, 0.5] for cell in COMBINED}
XYEAR = {(0, 0): 0, (0, 1): 1, (0, 2): 0}
HIDDEN, SHOWN, SHOWN_LOW = (0, 0), (0, 1), (0, 2)


@pytest.fixture(scope="module")
def family(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("mask")
    configs = _three(
        tmp_path,
        {"triton_only": _planes(COMBINED)},
        {"triton_only": _planes(COASTAL)},
        {"triton_only": _planes(PLUVIAL)},
    )
    hazard = _hazard("triton_only", _xyear(XYEAR), _all_members())
    # A 5 m band holds every event of every cell in the two band populations.
    result = _run(configs, hazard, sensitivity=T21, population_abs_band_m=5.0, population_rel_band=10.0)
    return _value(result, "triton_only")


def test_a_sub_threshold_cell_with_deep_ci_members_is_no_value_in_every_product_and_variant(family):
    assert family.variants
    for name, array in family.variants.items():
        kind = name.split("|")[0]
        if kind == "driver_map":
            expected = attribution._DRIVER_UNCLASSIFIED
        elif kind in ("any_map", "share_map"):
            expected = attribution._UNCLASSIFIED
        else:
            expected = 0
        assert array[HIDDEN] == expected, name
    assert np.isnan(family.median[(slice(None), *HIDDEN)]).all()
    assert np.isnan(family.spread[(slice(None), *HIDDEN)]).all()
    assert family.eligible[HIDDEN] == 0
    assert set(family.populations) == {"ci", "abs-band", "rel-band"}
    for name, product in family.populations.items():
        assert product.count[HIDDEN] == 0, name
        assert np.isnan(product.fractions[(slice(None), *HIDDEN)]).all(), name
        assert (product.classes[(slice(None), *HIDDEN)] == attribution._POPULATION_NO_FLOOD).all(), name
        assert product.dominance_share[HIDDEN] == attribution._CLASS_NO_FLOOD, name


def test_a_flooded_cell_keeps_the_hand_worked_distribution_and_counts_at_every_sensitivity_threshold(family):
    # E1 and E2 flood at 0.01 m: pluvial fractions 0.75 and 0.5, coastal 0.05 and 0.5, compound 0.25 and 0.5.
    np.testing.assert_allclose(family.median[(slice(None), *SHOWN)], [0.625, 0.275, 0.375], rtol=1e-6)
    depths = np.array(COMBINED[SHOWN])
    for threshold in T21.flooding_threshold_values:
        name = variant_name("eligible", "flooding_threshold_m", threshold)
        assert family.variants[name][SHOWN] == (depths >= threshold).sum(), name
    # A cell shown at 0.0625 m is not hidden by a higher sensitivity threshold: E1 and E2 still flood at 0.1 m.
    assert family.variants[variant_name("eligible", "flooding_threshold_m", 0.1)][SHOWN_LOW] == 2
    for name, product in family.populations.items():
        assert product.count[SHOWN] == 3 and product.count[SHOWN_LOW] >= 1, name  # the X-year event itself
        assert np.isfinite(product.fractions[(slice(None), *SHOWN)]).all(), name


def test_the_sensitivity_variants_hide_the_same_cells_as_the_base(family):
    assert family.eligible[HIDDEN] == 0 and (family.eligible[[SHOWN[0], SHOWN_LOW[0]], [SHOWN[1], SHOWN_LOW[1]]] > 0).all()
    for threshold in T21.flooding_threshold_values:
        names = [variant_name("eligible", "flooding_threshold_m", threshold)]
        names += [variant_name("exceedance", "flooding_threshold_m", threshold, c) for c in EXCEEDANCE_CLASSES]
        for name in names:
            assert family.variants[name][HIDDEN] == 0, name


def test_the_exceedance_class_map_is_not_masked_beyond_its_own_flooded_test(family):
    # Cell (0, 1) at its X-year event E1 = (C 2.0, P 1.5, K 0.1): both single-driver runs flood at 0.01 m, so the
    # class is "neither below" (0). The hidden cell has no flooded X-year event and keeps the below-threshold code.
    assert family.exceedance[SHOWN] == 0
    assert family.exceedance[HIDDEN] == attribution._BELOW_THRESHOLD
    assert family.dominance[HIDDEN] == attribution._BELOW_THRESHOLD
    assert np.isnan(family.point[(slice(None), *HIDDEN)]).all()
    assert np.isfinite(family.point[(slice(None), *SHOWN)]).all()
