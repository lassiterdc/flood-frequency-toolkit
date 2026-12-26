---
type: concept
title: Spatial masking and feature-impact primitives
description: Vector input handling, watershed masks, feature-ID rasterization, and low-level impact statistics with their CRS and caller responsibilities.
tags: [geospatial, masking, impacts]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-26T06:20:52.348Z
sources:
  - id: openwiki-source-e0d4b6f216358cdef005953f
    resource: repo://src/flood_frequency_toolkit/analysis/flood_hazard.py
  - id: openwiki-source-b9ac0ff239d30754ba4542a7
    resource: repo://src/flood_frequency_toolkit/config/model.py
  - id: openwiki-source-fddb635d13e8ed1b9d759451
    resource: repo://src/flood_frequency_toolkit/core/geospatial.py
  - id: openwiki-source-6330b8e02426f086ce60c851
    resource: repo://src/flood_frequency_toolkit/io/gis_io.py
generated: { by: "omp", at: "2026-12-26T06:20:52.348Z" }
---

# Spatial masking and feature-impact primitives

## Vector I/O and coordinate ownership

`load_geospatial_data_from_file` accepts `.shp`, `.geojson`, `.json`, and `.gpkg`, checks existence, and wraps read failures in `DataError`. Optional clipping temporarily reprojects the loaded features to the clipping object's CRS, clips, then restores the original CRS; clipping failures are also wrapped. This is vector loading, not a general raster reader. [Source: `src/flood_frequency_toolkit/io/gis_io.py:80-121`]

`create_mask_from_polygon` accepts a path, GeoDataFrame, GeoSeries, or bare Shapely geometry. Metadata-bearing inputs are reprojected to the explicitly supplied `crs_epsg`; bare geometries are assumed already aligned. The reference grid itself is not reprojected. It must have `x`/`y` coordinates and a first data variable from which the rioxarray transform and dimensions can be obtained.

Rasterio `geometry_mask(..., invert=True)` creates the inside-polygon boolean mask, returned with `(y, x)` dimensions and the reference coordinates. Rasterio defaults govern boundary-cell inclusion; the function does not request `all_touched=True`. Missing coordinates and rasterization failures produce contextual `DataError`, but not every possible malformed Dataset error is wrapped: selection of the first data variable occurs outside that try block.

Importing `io.gis_io` imports `rioxarray` and registers `.rio` before the mask reads the first variable's transform. Registration neither supplies `x` and `y` coordinates nor sets or verifies the reference grid's CRS. The fresh-interpreter regression in `tests/test_prc_review_6b.py` imports the mask function without a separate `rioxarray` import, supplies a 3×3 grid and a pre-aligned Shapely box, and expects three inside cells.

## Connection to flood hazard

`run_flood_hazard` builds this mask from `system_config.geospatial.watershed` and `system_config.crs_epsg`, then applies `da_wlevel.where(mask)` before empirical flood statistics. Outside cells therefore become NaN in the original depth array. Ranking's zero-fill policy does not turn those original depths into valid dry observations; see [empirical frequency semantics](empirical-frequency-analysis.md). The masked results are materialized before storage. [Source: `src/flood_frequency_toolkit/analysis/flood_hazard.py:163-208`]

## Rasterized feature identities

`rasterize_features(gdf, reference_ds, field)` does **not** reproject: the caller must align CRS before calling it, despite the broader module-level description. It uses either integer-converted values from `field` or sequential IDs starting at one in row order. Missing fields or spatial coordinates are rejected. Rasterization uses the first reference variable's transform, `int32` output, and background `-9999`, and returns an unnamed `(y, x)` array.

Keep the feature-ID mapping with the raster. Sequential IDs are not GeoDataFrame index labels, and background must not be included in the area-of-interest feature list. The API provides a single integer value per cell, not a multi-feature overlap representation. [Source: `src/flood_frequency_toolkit/io/gis_io.py:263-347`]

## Impact primitives and caller responsibilities

The core functions do not read geospatial files or choose flood-depth thresholds:

1. The caller rasterizes features, aligns them with flood depths, and applies its threshold per event. `return_impacted_features` expects this already-thresholded `(event_iloc, y, x)` feature-ID array.
2. The input must have a name, such as `roads`; this becomes the output feature dimension and the prefix of `<name>_impacted`. An unnamed input raises `ComputationError`.
3. The caller supplies the sorted unique AOI IDs and event chunk size. Each event's spatial array is reduced through `np.unique` and `np.isin`, yielding event-by-feature booleans. Spatial dimensions are rechunked whole; event chunks control parallelism.
4. `return_number_of_impacted_features` eagerly loads that boolean array, assumes the second dimension is the feature dimension, sums it, and names the result `n_<feature_type>_impacted`.
5. `compute_min_return_period_of_feature_impact` returns NaN if a feature is never impacted. Otherwise it applies the shared empirical-series converter to the boolean series and returns the minimum return period among impacted rows, honoring the shared duplicate-value policy.

These are available computation primitives, not a complete risk model. There is no damage/vulnerability calculation in this sequence. The configuration's `FloodRiskConfig` is empty and the implemented analysis modules do not orchestrate this feature-impact chain.

## Grid-size assumption

`grid_cell_size_m` estimates modal spacing from sorted `x` and `y` coordinates and requires the two spacings to be approximately equal. It raises `ComputationError` for a nonsquare grid. The function uses coordinate units directly: its name does not convert degrees to metres or verify the CRS, and modal spacing is not exhaustive proof of grid regularity. [Source: `src/flood_frequency_toolkit/core/geospatial.py:46-84`]

See [flood hazard](../workflows/flood-hazard.md) for the implemented mask consumer and [Norfolk](../integrations/norfolk-case-study.md) for study-specific inputs. This page documents inspected code, not an executed geospatial validation scenario.
