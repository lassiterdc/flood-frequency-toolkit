---
type: integration
title: Norfolk SSFHA and design-storm case study
description: Norfolk driver configurations, external data prerequisites, exposure-year semantics, simulation selector pitfalls, and the boundary between templates and executable workflows.
tags: [norfolk, case-study, triton-swmm]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-26T06:20:52.348Z
sources:
  - id: openwiki-source-9f19744ee6e0ef6058cf4997
    resource: repo://cases/norfolk_ssfha_comparison/analysis_bds_combined.yaml
  - id: openwiki-source-fdf3b15700cf27b73817415b
    resource: repo://cases/norfolk_ssfha_comparison/analysis_bds_rainonly.yaml
  - id: openwiki-source-7d0b32b604106e9966e48d36
    resource: repo://cases/norfolk_ssfha_comparison/analysis_bds_surgeonly.yaml
  - id: openwiki-source-20453dfb428084efb0756546
    resource: repo://cases/norfolk_ssfha_comparison/analysis_ssfha_combined.yaml
  - id: openwiki-source-b83773b8dd390bbde4e26fb8
    resource: repo://cases/norfolk_ssfha_comparison/analysis_ssfha_rainonly.yaml
  - id: openwiki-source-57bf90a91e1f47e6fd104725
    resource: repo://cases/norfolk_ssfha_comparison/analysis_ssfha_surgeonly.yaml
  - id: openwiki-source-3b0d3d4310fb37cbe5143594
    resource: repo://cases/norfolk_ssfha_comparison/analysis_ssfha_triton_only_combined.yaml
  - id: openwiki-source-a30f74d1b741bc70a089923f
    resource: repo://cases/norfolk_ssfha_comparison/README.md
  - id: openwiki-source-2f906889d1cdf7368bc21a8c
    resource: repo://cases/norfolk_ssfha_comparison/system.yaml
  - id: openwiki-source-aeece8411512bb0bf7994d84
    resource: repo://src/flood_frequency_toolkit/__init__.py
  - id: openwiki-source-e0d4b6f216358cdef005953f
    resource: repo://src/flood_frequency_toolkit/analysis/flood_hazard.py
  - id: openwiki-source-e92ab889032e7188896638c2
    resource: repo://src/flood_frequency_toolkit/analysis/uncertainty.py
  - id: openwiki-source-ce59b3ef3242d5b76975c5cb
    resource: repo://src/flood_frequency_toolkit/config/loader.py
  - id: openwiki-source-0197d11f0daf93bb203f1023
    resource: repo://src/flood_frequency_toolkit/examples/case_study_catalog.py
  - id: openwiki-source-81718b62bf6febfb2a03da29
    resource: repo://src/flood_frequency_toolkit/examples/config_templates/norfolk_default.yaml
  - id: openwiki-source-e36ae66d4e03e58bd5a3eada
    resource: repo://src/flood_frequency_toolkit/validation.py
generated: { by: "omp", at: "2026-12-26T06:20:52.348Z" }
---

# Norfolk SSFHA and design-storm case study

## Configuration graph

`cases/norfolk_ssfha_comparison/analysis_ssfha_combined.yaml` is the primary analysis. It references one shared `system.yaml` and six alternatives. Each config represents one FHA result with a distinct `fha_id`, while all share `outputs/norfolk_ssfha_comparison/`. Actual output directories add the analysis ID underneath that root.

| Analysis | Role and input scenario |
| --- | --- |
| `ssfha_combined` | Primary coupled TRITON-SWMM rainfall plus storm-tide ensemble; references the alternatives |
| `ssfha_rainonly` | Comparative rain-only coupled ensemble |
| `ssfha_surgeonly` | Comparative storm-tide-only coupled ensemble |
| `ssfha_triton_only_combined` | Comparative combined forcing without SWMM coupling |
| `bds_combined_24hr` | Comparative deterministic combined design storms; duration documented as 24 hours |
| `bds_rainonly_24hr` | Comparative rain-only design storms; duration documented as 24 hours |
| `bds_surgeonly_6hr` | Comparative surge-only design storms; duration documented as 6 hours |

The three comparative SSFHA configs turn off MCDS, PPCCT, and further design comparison. They retain uncertainty settings. BDS configs point to one design-storm zarr and one time-series NetCDF rather than a synthetic event ensemble. These are configuration relationships, not evidence that a comparison scheduler executes them automatically.

## Upstream artifact boundary

Concrete configs point to `/mnt/d/Dropbox/_GradSchool/repos/ss-fha/hydroshare_data/`, outside the repository. They expect:

- `model_results/`: peak-depth zarrs from upstream TRITON or coupled TRITON-SWMM simulations. Config comments describe `max_wlevel_m`, a shared spatial grid, and SS event-indexed versus BDS return-period-indexed stores.
- `events/`: simulated weather time series, event summaries, and an iloc mapping linking weather-event tuples to flood-output positions; observed and design-storm inputs are separate files.
- `geospatial/`: watershed, roads, sidewalks, buildings, parcels, and a FEMA depth raster. `system.yaml` selects EPSG:32147 and pairs the FEMA raster with a 100-year return period.

The README's dataset dimensions and “present” marks are historical inventory, not a check of this machine or remote publication. Actual availability, CRS, schema, mapping alignment, and memory requirements must be checked at the deployment site. This documentation did not open those external datasets.

## Exposure and event inputs

The primary config explicitly specifies **1000 synthesized years**, including event-free years, not the 954 event-bearing years described for its NetCDF. Preserve the configured exposure denominator in empirical calculations and bootstrap sampling. The YAML still records upstream weather-run metadata confirmation as outstanding; it is not independently verified here.

The primary YAML declares weather-event keys `[event_type, year, event_id]` and retains paths to the simulated and observed event summaries, time series, and index mappings. The flood-hazard runner reads the TRITON store and uses the system watershed and CRS; it does not open those weather-event files. Bootstrap sampling does read the simulated event iloc mapping alongside the flood-probability store.

The configured bootstrap has 500 samples, base seed 42, and quantiles `[0.05, 0.50, 0.95]`. Observed exposure is 18 years under `ppcct`, not at the analysis root. See [bootstrap uncertainty](../workflows/bootstrap-uncertainty.md).

## Runner selector trap

All four concrete SSFHA YAMLs store their selected dataset under **`triton_outputs.combined`**, including rain-only, surge-only, and TRITON-only alternatives. `resolve_triton_zarr_path` maps `--sim-type` directly to a config field; it does not infer a scenario from `fha_id` or the filename.

Consequently, using an alternative YAML as shipped requires `--sim-type combined` to select its configured dataset. Supplying `--sim-type rain_only` with the rain-only YAML fails because `triton_outputs.rain_only` is absent. The output basename is also `combined.zarr`, but the parent `fha_id` keeps it separate from the primary result. This is a selector convention in the current files, not a claim that the physical drivers are combined.

For the primary flood computation, the implemented entrypoint is:

```sh
python -m flood_frequency_toolkit.runners.flood_hazard_runner \
  --config cases/norfolk_ssfha_comparison/analysis_ssfha_combined.yaml \
  --system-config cases/norfolk_ssfha_comparison/system.yaml \
  --sim-type combined
```

Run from the repository root for these relative system/output references, after providing the external inputs. The runner rejects BDS configurations. See [flood hazard](../workflows/flood-hazard.md) for schema and write behavior.

## Template and download limits

`examples/config_templates/norfolk_default.yaml` is a separate portable layout: pass `placeholders={"data_dir": "/absolute/data/root"}` to `load_config`. It expects `system.yaml` at that root, model/event subdirectories, and alternative YAMLs under `configs/`. Replacing the token does not stage files or rewrite the referenced system/alternative configs. Do not assume the concrete case directory already matches that template layout.

The registry identifies `norfolk_ssfha_comparison`, but its HydroShare resource ID is `None`; `NORFOLK_HYDROSHARE_RESOURCE_ID()` raises `ConfigurationError`. Download infrastructure is explicitly deferred. The template's reference to `download_norfolk_case_study()` is aspirational, not an available acquisition command.

## Do not treat planning prose as execution support

The case README still describes an unimplemented schema and recommends `ssfha.run()` with a stale filename. Current models exist, but the top-level package has no `run` API. Enabled PPCCT, risk, MCDS, and comparison toggles do not provide implemented orchestration. In particular, the primary YAML enables flood risk without a `flood_risk` section, which the separate workflow preflight flags; the configured FEMA `.tif` also conflicts with preflight's vector-extension check. Parsing and running a selected implemented workflow are distinct from passing all preflight checks.

Use [configuration and validation](../concepts/configuration-and-validation.md) for these boundaries and [quickstart](../quickstart.md) for task routing. No end-to-end Norfolk run or regression coverage is asserted here.
