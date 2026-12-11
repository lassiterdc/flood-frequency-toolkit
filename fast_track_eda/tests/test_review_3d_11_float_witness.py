"""Independent NB06 witness serialization and exact-pin mutation controls."""

import hashlib
import json
import math

import pytest

from fast_track_eda.notebook_check import check_spatial_exposure_notebook

from .test_notebook_check import _heading, _save, _spatial_exposure_notebook


@pytest.fixture
def candidate(tmp_path):
    notebook, readiness, exposure, _ = _spatial_exposure_notebook(tmp_path)
    witness = _heading(notebook, "provenance-record")["outputs"][0]["data"]["application/json"][
        "fast_track_eda_spatial_exposure_inventory"
    ]
    manifest = json.loads(exposure.read_text())

    def pin_manifest():
        exposure.write_text(json.dumps(manifest))
        witness["exposure_manifest_sha256"] = hashlib.sha256(exposure.read_bytes()).hexdigest()

    def validate():
        check_spatial_exposure_notebook(_save(tmp_path, "06.ipynb", notebook), readiness, tmp_path, exposure)

    return witness, manifest, pin_manifest, validate


@pytest.mark.parametrize(
    "layer,group,field,reference,rounded",
    [
        ("tiger_2020_tracts", "incidence", "domain_centre_outside_weight_share", 0.0018553671110663422, 0.0018553671110663424),
        ("tiger_2020_tracts", "incidence", "unit_centre_outside_weight_share", 0.0018553671110663422, 0.0018553671110663424),
        ("tiger_local_roads", "incidence", "unit_unassigned_measure", 2.8188973193430797e-10, 2.818897319343079e-10),
        ("tiger_secondary_roads", "incidence", "domain_centre_outside_weight_share", 0.0011223626032874903, 0.0011223626032874905),
        ("vgin_parcels", "counts", "equivalent_count", 0.8, math.nextafter(0.8, math.inf)),
    ],
)
def test_derived_witness_accepts_rounding_only(candidate, layer, group, field, reference, rounded):
    witness, manifest, pin_manifest, validate = candidate
    manifest["layers"][layer][group][field] = reference
    pin_manifest()
    pins = witness["layers"][layer][group]
    pins[field] = rounded
    validate()
    pins[field] = reference * (1 + 1e-6)
    with pytest.raises(ValueError, match="inventory layers differs"):
        validate()


@pytest.mark.parametrize(
    "path,replacement,error",
    [
        (("layers", "tiger_2020_tracts", "counts", "n_kept"), 2, "layers"),
        (("layers", "tiger_local_roads", "incidence", "unit_pin"), "f" * 64, "layers"),
        (("layers", "tiger_secondary_roads", "incidence", "unit_layer"), "tiger_2020_tracts", "layers"),
        (("parameters", "seed"), 43, "parameters"),
        (("grid", "spacing_m", 0), math.nextafter(3.5, math.inf), "grid"),
        (("parameters", "map_threshold"), math.nextafter(0.01, math.inf), "parameters"),
        (("exposure_manifest_sha256",), "f" * 64, "exposure_manifest_sha256"),
        (("event_roster", 0, "event_id"), "other", "event_roster"),
    ],
)
def test_other_witnesses_stay_exact(candidate, path, replacement, error):
    witness, _, _, validate = candidate
    parent = witness
    for key in path[:-1]:
        parent = parent[key]
    parent[path[-1]] = replacement
    with pytest.raises(ValueError, match=f"inventory {error} differs"):
        validate()


@pytest.mark.parametrize("group,field", [
    ("counts", "equivalent_count"),
    ("incidence", "domain_centre_outside_weight_share"),
    ("incidence", "unit_centre_outside_weight_share"),
    ("incidence", "unit_unassigned_measure"),
])
def test_non_numeric_witness_values_refused(candidate, group, field):
    witness, manifest, pin_manifest, validate = candidate
    layer = "tiger_2020_tracts"
    manifest["layers"][layer][group][field] = 1.0
    pin_manifest()
    pins = witness["layers"][layer][group]
    pins[field] = 1.0
    validate()
    for invalid in (math.nan, math.inf, -math.inf, None, True):
        pins[field] = invalid
        with pytest.raises(ValueError, match="inventory layers differs"):
            validate()


@pytest.mark.parametrize("group,field", [
    ("counts", "equivalent_count"),
    ("incidence", "domain_centre_outside_weight_share"),
    ("incidence", "unit_centre_outside_weight_share"),
    ("incidence", "unit_unassigned_measure"),
])
def test_boolean_manifest_witness_is_not_a_float(candidate, group, field):
    witness, manifest, pin_manifest, validate = candidate
    layer = "tiger_2020_tracts"
    manifest["layers"][layer][group][field] = True
    pin_manifest()
    # A previously unequal numeric witness must not become accepted simply
    # because math.isclose coerces the independently read boolean to 1.0.
    witness["layers"][layer][group][field] = math.nextafter(1.0, 0.0)
    with pytest.raises(ValueError):
        validate()
