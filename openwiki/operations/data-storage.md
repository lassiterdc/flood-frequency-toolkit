---
type: operations
title: Data contracts, output layout, and persistence
description: Input schemas, analysis-scoped artifacts, compression, overwrite semantics, and I/O failure boundaries for flood-frequency analyses.
tags: [storage, zarr, netcdf, operations]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-26T06:20:52.348Z
sources:
  - id: openwiki-source-e0d4b6f216358cdef005953f
    resource: repo://src/flood_frequency_toolkit/analysis/flood_hazard.py
  - id: openwiki-source-e92ab889032e7188896638c2
    resource: repo://src/flood_frequency_toolkit/analysis/uncertainty.py
  - id: openwiki-source-ca2d5c9f2ce27e87216851ea
    resource: repo://src/flood_frequency_toolkit/exceptions.py
  - id: openwiki-source-47b49f789793f950806f97eb
    resource: repo://src/flood_frequency_toolkit/io/netcdf_io.py
  - id: openwiki-source-80b9ac33f1ba9dfd8a8c2e40
    resource: repo://src/flood_frequency_toolkit/io/zarr_io.py
  - id: openwiki-source-5430947841c1bea5a84e8b19
    resource: repo://src/flood_frequency_toolkit/paths.py
generated: { by: "omp", at: "2026-12-26T06:20:52.348Z" }
---

# Data contracts, output layout, and persistence

## Ownership and artifact layout

Input paths belong to configuration; `ProjectPaths` derives output locations from `output_dir / fha_id`. `from_config` rejects an unset output root, and `ensure_dirs_exist` creates every dataclass field ending in `_dir`, including parent directories. This separates analyses sharing one output root, but analyses reusing the same `fha_id` share destinations.

| Artifact | Relative to `output_dir / fha_id` |
|---|---|
| Flood probabilities | `flood_probabilities/{sim_type}.zarr` |
| Bootstrap realization | `bootstrap/samples/{sim_type}_{sample_id:04d}.zarr` |
| Bootstrap confidence intervals | `bootstrap/{sim_type}_ci.zarr` |

The path model also creates `logs`, `ppcct`, `flood_risk`, and `figures`; a directory's existence does not establish an implemented analysis workflow.

## Input boundaries

Flood hazard opens the configured TRITON store with Dask automatic chunks. Its schema check requires `max_wlevel_m` with dimensions containing `event_iloc`, `x`, and `y`; additional dimensions are not rejected by that check. The watershed mask is applied before probability computation.

Bootstrap requires `event_data.sim_event_iloc_mapping`. It reads the configured CSV directly with `pandas.read_csv`, takes the distinct years present in the mapping, and passes both to bootstrap assembly.

## Reads, materialization, and compression

`read_zarr` delegates to `xr.open_dataset(engine="zarr", chunks=chunks, consolidated=False)` after checking existence. `chunks="auto"` enables Dask-backed access; `chunks=None` does not explicitly call `.load()` and should not be interpreted as an eager full-store read. `read_netcdf` similarly delegates to `xr.open_dataset` without materializing the complete dataset.

Lazy input does not imply bounded-memory processing. Flood hazard explicitly computes its complete output before writing. Each bootstrap sample computes the assembled event-depth array before sorting; the combiner opens samples lazily, then computes quantile results before checking for NaNs and writing.

The shared Zarr writer builds Blosc/zstd level-5 encodings for signed integer, unsigned integer, and floating-point data variables when `encoding=None`. Unicode coordinates receive fixed-width string encodings. It writes with `mode="w"` and `consolidated=False`. The shared NetCDF writer uses `h5netcdf`, zlib level 5 and shuffle for numeric data variables when no encoding is supplied. Both accept explicit encoding dictionaries instead.

## Overwrite and failure semantics

The shared Zarr writer requires an explicit `overwrite` decision. Existing destinations fail when false; when true, the old store is deleted **before** encoding construction and writing. This is replacement, not an atomic transaction: a failed write can leave the old result gone or a partial new store. Deletion is a no-op for an absent path; otherwise it retries directory removal with garbage collection and half-second sleeps after failures, raising `DataError` at the deadline. Replacement uses a 30-second deletion timeout.

The shared NetCDF writer has no overwrite guard.

`DataError` records `operation`, `filepath`, and `reason`, with chained causes for caught backend failures. Shared readers wrap open-time failures; deferred Dask failures can occur later outside those wrappers. Bootstrap's direct CSV read is also outside those wrappers and can expose pandas or filesystem exceptions.

For missing bootstrap products, the combiner enumerates every expected sample path before opening stores. It rejects any NaN in the computed confidence-interval result before writing. Existing directories alone are not a completeness or integrity check.

## Related workflows

- [Analysis boundaries](../architecture/analysis-boundaries.md)
- [Flood hazard](../workflows/flood-hazard.md)
- [Bootstrap uncertainty](../workflows/bootstrap-uncertainty.md)

These contracts are grounded in source inspection, not a runtime storage round trip or verified availability of external datasets.
