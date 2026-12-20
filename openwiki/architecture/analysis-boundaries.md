---
type: architecture
title: Analysis architecture and implementation boundaries
description: How the installed toolkit runners and their analysis stores differ from the checkout-local fast-track path from hhemt results to checked notebooks.
tags: [architecture, analysis, runners]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-20T05:48:48.861Z
sources:
  - id: openwiki-source-eda1950bd3b04f9acabd6e7c
    resource: repo://fast_track_eda/bundle.py
  - id: openwiki-source-2bf9176878acb85a94a5fda4
    resource: repo://fast_track_eda/notebook_check.py
  - id: openwiki-source-c10ed23849e2f2046f607d7d
    resource: repo://fast_track_eda/README.md
  - id: openwiki-source-bd40dc2f04bbbdc81d23713b
    resource: repo://fast_track_eda/reduce.py
  - id: openwiki-source-aeece8411512bb0bf7994d84
    resource: repo://src/flood_frequency_toolkit/__init__.py
  - id: openwiki-source-035d820212f544551b5fa9c4
    resource: repo://src/flood_frequency_toolkit/analysis/event_comparison.py
  - id: openwiki-source-e0d4b6f216358cdef005953f
    resource: repo://src/flood_frequency_toolkit/analysis/flood_hazard.py
  - id: openwiki-source-e92ab889032e7188896638c2
    resource: repo://src/flood_frequency_toolkit/analysis/uncertainty.py
  - id: openwiki-source-8a93cc18c69caf11002375e6
    resource: repo://src/flood_frequency_toolkit/cli.py
  - id: openwiki-source-ce59b3ef3242d5b76975c5cb
    resource: repo://src/flood_frequency_toolkit/config/loader.py
  - id: openwiki-source-bdc9acad20ca160b1901b9aa
    resource: repo://src/flood_frequency_toolkit/examples/__init__.py
  - id: openwiki-source-5430947841c1bea5a84e8b19
    resource: repo://src/flood_frequency_toolkit/paths.py
  - id: openwiki-source-3a8a78b5d2bcf982015f4feb
    resource: repo://src/flood_frequency_toolkit/runners/event_stats_runner.py
  - id: openwiki-source-b18234f2f800e2a8550ab942
    resource: repo://src/flood_frequency_toolkit/runners/flood_hazard_runner.py
generated: { by: "omp", at: "2026-12-20T05:48:48.861Z" }
---

# Analysis architecture and implementation boundaries

## Installed toolkit execution

The refactored toolkit's execution surface is the individual `flood_frequency_toolkit.runners` modules, not a top-level pipeline API. For example, the flood-hazard runner parses arguments, loads system and analysis YAML, checks for `SsfhaConfig`, and calls `run_flood_hazard`. The event-statistics runner similarly validates the system file, but discards its loaded value: its computation uses the analysis config instead. Both log to stdout, return 2 for bad arguments or missing config files, return 1 on execution exceptions, and emit `COMPLETE:` only after the analysis returns successfully. [Sources: `src/flood_frequency_toolkit/runners/flood_hazard_runner.py`, `src/flood_frequency_toolkit/runners/event_stats_runner.py`]

Configuration loading is a separate boundary: `load_config` optionally merges a referenced system YAML with analysis values winning, dispatches through the discriminated model union, and fills an absent `output_dir` from the analysis YAML parent. Input paths stay on configuration objects; `ProjectPaths` derives output locations. See [configuration and validation](../concepts/configuration-and-validation.md).

## Analysis, computation, and storage

| Analysis entrypoint | Data/control flow | Persisted result |
| --- | --- | --- |
| `run_flood_hazard` | Read TRITON zarr → validate schema → rasterize watershed mask → compute empirical flood statistics → materialize → write zarr | `flood_probabilities/{sim_type}.zarr` |
| `run_event_comparison` | Read weather NetCDF and event mapping CSV → compute univariate and multivariate statistics → join mapping identities → assemble DataTree | `event_statistics/event_comparison.zarr` or `.nc` |
| `run_bootstrap_sample` | Read flood-probability output and mapping → draw years → assemble sample → materialize → calculate return-period depths | `bootstrap/samples/{sim_type}_{sample_id:04d}.zarr` |
| `combine_and_quantile` | Require every configured sample → concatenate lazily → compute configured quantiles → reject NaNs → write | `bootstrap/{sim_type}_ci.zarr` |

Analysis functions own sequencing and serialization; scientific operations are delegated to `core.flood_probability`, `core.event_statistics`, and `core.bootstrapping`. I/O adapters cover zarr, NetCDF, and geospatial inputs, although event-comparison DataTree writes and bootstrap CSV reads also occur directly in analysis code. Do not assume every read/write is mediated by `io/`.

All listed paths are relative to `output_dir/fha_id`. `ProjectPaths.ensure_dirs_exist()` creates every field ending in `_dir`, including reserved PPCCT, risk, and figures directories. A directory's existence does not mean that analysis is implemented. [Source: `src/flood_frequency_toolkit/paths.py:85-139`]

## Failure and resource boundaries

Event comparison rejects non-SSFHA and comparative configs, absent time-series or mapping paths, unsupported output formats, and existing outputs without overwrite. Event identity must come from the mapping CSV, not a newly assigned positional index. Flood hazard passes overwrite policy into zarr I/O. Bootstrap rejects missing upstream flood outputs, zero-event resamples, missing sample stores at combination, and any NaN in the final quantiles. Errors propagate to the runner's broad exception boundary; the shared `SSFHAError` hierarchy does not imply that all third-party failures are wrapped.

Flood hazard calls `.compute()` before writing; bootstrap also materializes each assembled sample and the final quantiles. Lazy input loading therefore does not make these workflows bounded-memory end to end. Plan memory for the full intermediate, especially the event-by-grid flood array. See [data storage](../operations/data-storage.md).

## Refactored toolkit: advertised versus implemented

`architecture.md` describes a broader intended pipeline. The refactored `flood_frequency_toolkit` package has no workflow generator, execution-strategy module, resource manager, sensitivity orchestrator, visualization package, PPCCT analysis, or flood-risk orchestrator. Its initializer contains only a docstring; `cli.py` is a Typer placeholder rather than a pipeline command. The examples package explicitly defers HydroShare download/loading support. Reserved configuration and output fields are not evidence of those capabilities.

This page is based on source inspection, not execution of the external-data workflows. No regression coverage is asserted.

## Checkout-local fast-track exploration

`fast_track_eda` is a separate, temporary exploration path run from the checkout or with the checkout on `PYTHONPATH`. It does not consume the refactored runners' `ProjectPaths` stores or share a scheduler with them. Its reducer runs under the hhemt interpreter: it takes a source datatree, event index and hhemt system configuration, resolves depth-family bindings via the adapter registry, and reads peak depth through `hhemt.comparison.surface_fields`. It requires common ordered event IDs and grid coordinates across the selected depth families.

Transfer the reduced `peak_depth.nc`, `events.csv`, `MANIFEST.json`, and optional `network.nc` to the project's configured bundle directory. Before yielding a lazy depth dataset, the local bundle loader checks file digests and validates the event, family, grid and CRS witnesses. The exploration and figure code consumes those bundles; saved-notebook acceptance inspects the executed notebook artifact, comparing rendered figures with its inventory rather than rerunning the simulation or the notebook. The estate keeps executed notebooks and manifest copies as the record; the temporary package does not promise a rerunnable archive.

See [bundle preparation](../workflows/fast-track-bundle-preparation.md) for the hhemt handoff and [notebook acceptance](../operations/fast-track-notebook-acceptance.md) for delivery checks.

## Workflow neighbors

- [Flood hazard](../workflows/flood-hazard.md): upstream spatial probabilities.
- [Bootstrap uncertainty](../workflows/bootstrap-uncertainty.md): dependent sampling and combination.
- [Event return periods](../workflows/event-return-periods.md): weather-event statistics rather than gridcell flood statistics.
