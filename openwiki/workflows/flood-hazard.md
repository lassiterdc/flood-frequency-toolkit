---
type: workflow
title: Compute gridded flood hazard
description: Direct execution of TRITON depth-to-probability analysis, watershed masking, empirical return periods, output persistence, and memory/failure boundaries.
tags: [flood-hazard, triton, spatial, return-periods]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-20T05:48:48.861Z
sources:
  - id: openwiki-source-e0d4b6f216358cdef005953f
    resource: repo://src/flood_frequency_toolkit/analysis/flood_hazard.py
  - id: openwiki-source-e3cc5e7e92be73a5fda21e3d
    resource: repo://src/flood_frequency_toolkit/core/bootstrapping.py
  - id: openwiki-source-ed86249c0775dfde6e42ea39
    resource: repo://src/flood_frequency_toolkit/core/empirical_frequency_analysis.py
  - id: openwiki-source-8221d48197932108b4b7bd69
    resource: repo://src/flood_frequency_toolkit/core/flood_probability.py
  - id: openwiki-source-6330b8e02426f086ce60c851
    resource: repo://src/flood_frequency_toolkit/io/gis_io.py
  - id: openwiki-source-80b9ac33f1ba9dfd8a8c2e40
    resource: repo://src/flood_frequency_toolkit/io/zarr_io.py
  - id: openwiki-source-b18234f2f800e2a8550ab942
    resource: repo://src/flood_frequency_toolkit/runners/flood_hazard_runner.py
generated: { by: "omp", at: "2026-12-20T05:48:48.861Z" }
---

# Compute gridded flood hazard

## Supported execution surface

The direct runner loads analysis and system YAMLs, requires an SSFHA configuration, and calls `analysis.flood_hazard.run_flood_hazard(config, system_config, sim_type, overwrite)`. The analysis owns input resolution, schema checks, masking and persistence; `core.flood_probability.compute_emp_cdf_and_return_pds` owns per-cell frequency computation without file I/O.

```bash
python -m flood_frequency_toolkit.runners.flood_hazard_runner \
  --config cases/norfolk/analysis_ssfha_combined.yaml \
  --system-config cases/norfolk/system.yaml \
  --sim-type combined
```

Use `--overwrite` only for intended replacement. The runner emits logs to stdout, including `COMPLETE: flood_hazard {sim_type}` only after the analysis returns an output path. It returns 0 on success, 2 for invalid arguments or missing config files, and 1 for caught runtime failures with a traceback. This is a direct module interface, not evidence of an implemented top-level run command or generated Snakemake execution.

## Input resolution and schema

The four accepted simulation types map directly to fields on `config.triton_outputs`: `combined`, `surge_only`, `rain_only`, and `triton_only_combined`. Unknown values or absent configured paths raise `ConfigurationError` naming the offending field. The shared Zarr reader checks existence and opens the selected store with `chunks="auto"` and unconsolidated metadata access.

The analysis requires `max_wlevel_m` and checks that its dimensions include `event_iloc`, `x`, and `y`; missing structure raises `DataError` with the store path. It does not stack weather dimensions into events, enforce an exact dimension order, reject every extra dimension, or establish depth units by conversion. Provide already flattened peak-depth data with appropriate spatial coordinates and event identity. The current runner does not call the stacking helper suggested by the core docstring.

`ProjectPaths` creates output directories before input resolution. Consequently, an analysis directory can exist even when the computation never ran successfully.

## Watershed mask and coordinate assumptions

The analysis passes `system_config.geospatial.watershed`, the opened dataset and `system_config.crs_epsg` to `create_mask_from_polygon`. File-based polygons are loaded and reprojected to that EPSG. The mask helper requires `x/y` coordinates and rasterizes geometries against the **first dataset variable's** `rio.transform()` and grid shape, returning a Boolean `y × x` mask with inside cells true.

The reference raster is not reprojected by this helper. Ensure its coordinates and transform already match the chosen EPSG and watershed geometry; setting the target polygon CRS is not a raster transformation. Missing coordinate/accessor/transform support or polygon reprojection errors fail at the GIS boundary.

Depths become `da_wlevel.where(mask)`, leaving outside cells as NaN. The output retains the original event axis and spatial grid rather than cropping to a new geometry extent.

## Per-cell empirical computation

The core explicitly requires an `event_iloc` dimension and uses its coordinate length as `n_events`. Two `xr.apply_ufunc` calls process the full event vector independently at every other coordinate, with Dask parallelization:

1. `calculate_positions` ranks event depths with configured `alpha` and `beta`, using a copied input with NaNs filled by `0.0` for ranking. Positions stay aligned to original events, not a depth-sorted output axis.
2. For locations originally NaN, the helper assigns the maximum plotting position **among those originally missing entries**; it does not replace the original depth variable.
3. `calculate_return_period` clips CDF values to `[1e-10, 1-1e-10]` and returns `1 / ((1 - F) * (n_events / n_years))`, using `config.n_years_synthesized` rather than counting observed event-bearing years.

The merged result contains `max_wlevel_m`, `empirical_cdf`, and `return_pd_yrs` indexed by events and the spatial grid. It is an event-wise empirical product, not interpolation to a prescribed design-period raster. Filled ranking inputs do not make `max_wlevel_m` NaN-free, and masked cells can still receive numerical probability values. Carry depth/mask semantics into downstream interpretation.

The generalized ufunc treats events as a core dimension; the analysis opens automatic chunks but supplies no explicit event-axis rechunking or `allow_rechunk` option. If Dask reports a chunked-core-dimension error, inspect input chunk layout rather than assuming automatic spatial chunking satisfies the event-vector requirement.

## Materialization, output and replacement

After building the result, the analysis calls `.compute()` on the **whole Dataset** before writing. The source identifies masked-array/Zarr codec behavior as the reason. Lazy input therefore does not guarantee bounded-memory execution: all output event/cell arrays must fit during materialization. Source comments offer a full-scale memory warning, not a measured capacity guarantee for the current machine.

The destination is:

```text
output_dir/fha_id/flood_probabilities/{sim_type}.zarr
```

The shared writer applies its default numeric Blosc/zstd encoding and writes unconsolidated metadata. Existing destinations fail with overwrite false. That check occurs in the writer **after** computation; an already-existing output does not prevent expensive input loading or ranking. With overwrite true, the writer removes the old store before writing and has no transactional rollback. See [data storage](../operations/data-storage.md).

No QAQC plot is generated here: the analysis contains only a placeholder comment for visualization. Returning the path means this invocation completed its write, not that scientific validity or later bootstrap compatibility has been established.

## Downstream boundaries and verification

[Bootstrap uncertainty](bootstrap-uncertainty.md) consumes these flood-probability stores' depth variable plus an event mapping. It rejects assembled NaNs, whereas this workflow preserves masked NaN depths; a successful hazard write can therefore fail bootstrap's stronger input invariant. The bootstrap preparation helper checks `combined.zarr`, while individual sampling can request other existing simulation stores.

Relevant extension seams are configured simulation paths, polygon/CRS inputs, the pure per-cell kernel, and shared persistence utilities. Keep dataset preparation separate from probability calculations; no automatic TRITON simulation or external data download occurs in this path.

- [Configuration and validation](../concepts/configuration-and-validation.md)
- [Empirical frequency analysis](../concepts/empirical-frequency-analysis.md)
- [Spatial masking and feature impacts](../concepts/spatial-masking-and-feature-impacts.md)

`tests/test_flood_hazard_workflow.py` is tracked at `HEAD` but absent from this working tree. Its synthetic cases check the written Zarr and its event and spatial dimensions, exercise the watershed path, and check both overwrite settings. The mask assertion checks that some depths survive; it does not validate the full mask boundary. Negative cases cover an unknown simulation type, an unset simulation path, and a missing `max_wlevel_m` variable. Runner cases check exit status 0 and `COMPLETE: flood_hazard combined` on success, and status 2 for a missing config file.

This is coverage identified by reading the tracked tests. No tests, external TRITON dataset, watershed resource, or full-scale run were verified in this update.
