---
type: guide
title: Quickstart and task routing
description: Set up the scientific environment, run the toolkit flood-hazard entrypoint, or find the separate fast-track exploration and verification workflows.
tags: [quickstart, configuration, flood-hazard, workflows]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-16T06:08:56.118Z
sources:
  - id: openwiki-source-20453dfb428084efb0756546
    resource: repo://cases/norfolk_ssfha_comparison/analysis_ssfha_combined.yaml
  - id: openwiki-source-2f906889d1cdf7368bc21a8c
    resource: repo://cases/norfolk_ssfha_comparison/system.yaml
  - id: openwiki-source-790678b0228405d401f13444
    resource: repo://environment.yaml
  - id: openwiki-source-eedca398bb194794794197dc
    resource: repo://fast_track_eda/attribution_exposure.py
  - id: openwiki-source-a43fa26ba46203ebe5a2356c
    resource: repo://fast_track_eda/attribution.py
  - id: openwiki-source-eda1950bd3b04f9acabd6e7c
    resource: repo://fast_track_eda/bundle.py
  - id: openwiki-source-937fa3f1277ce9e10bb889f6
    resource: repo://fast_track_eda/config.py
  - id: openwiki-source-fc0bb3a268e478de3b138435
    resource: repo://fast_track_eda/exposure_layers.py
  - id: openwiki-source-d0759736224a231faa4f1b8a
    resource: repo://fast_track_eda/figures_event_summary.py
  - id: openwiki-source-f614f234ca7cfe1b02431e41
    resource: repo://fast_track_eda/figures.py
  - id: openwiki-source-2bf9176878acb85a94a5fda4
    resource: repo://fast_track_eda/notebook_check.py
  - id: openwiki-source-4397ade5870c1d80088e2788
    resource: repo://fast_track_eda/products.py
  - id: openwiki-source-c10ed23849e2f2046f607d7d
    resource: repo://fast_track_eda/README.md
  - id: openwiki-source-bd40dc2f04bbbdc81d23713b
    resource: repo://fast_track_eda/reduce.py
  - id: openwiki-source-6a55cf970eb6a07b45aa74fd
    resource: repo://fast_track_eda/resolution_store.py
  - id: openwiki-source-17c5bd844a025646c5d0b1ae
    resource: repo://fast_track_eda/runtime.py
  - id: openwiki-source-05ccef8d4cf1698187f20464
    resource: repo://pyproject.toml
  - id: openwiki-source-e0d4b6f216358cdef005953f
    resource: repo://src/flood_frequency_toolkit/analysis/flood_hazard.py
  - id: openwiki-source-8a93cc18c69caf11002375e6
    resource: repo://src/flood_frequency_toolkit/cli.py
  - id: openwiki-source-5430947841c1bea5a84e8b19
    resource: repo://src/flood_frequency_toolkit/paths.py
  - id: openwiki-source-85baef392e33c7dcfc8cab00
    resource: repo://src/flood_frequency_toolkit/runners/bootstrap_combine_runner.py
  - id: openwiki-source-348691f4f8cb4cd16688c35c
    resource: repo://src/flood_frequency_toolkit/runners/bootstrap_runner.py
  - id: openwiki-source-3a8a78b5d2bcf982015f4feb
    resource: repo://src/flood_frequency_toolkit/runners/event_stats_runner.py
  - id: openwiki-source-b18234f2f800e2a8550ab942
    resource: repo://src/flood_frequency_toolkit/runners/flood_hazard_runner.py
generated: { by: "omp", at: "2026-12-16T06:08:56.118Z" }
---

# Quickstart and task routing

## Start with the scientific environment

For analysis work from a repository checkout:

```bash
conda env create -f environment.yaml
conda activate fft
python -m pip install -e .
```

`environment.yaml` defines the `fft` environment with Python 3.11, scientific and geospatial libraries, NetCDF/Zarr support, and Snakemake plugins. By contrast, `pyproject.toml` declares Python >=3.11 and only `typer` and `rich` as package runtime dependencies. Installing the package alone is not a complete scientific environment setup. Environment solving and external dataset availability have not been verified here.

The installed `flood_frequency_toolkit` console command targets `cli:app`, whose command still prints template messages and calls a utility. It is not the analysis launcher. Use the explicit runner modules below. See [analysis boundaries](architecture/analysis-boundaries.md) before assuming configuration toggles correspond to implemented orchestration.

## Prepare a local configuration and inputs

The checked-in Norfolk example lives under `cases/norfolk_ssfha_comparison/`, not the older `cases/norfolk/` paths shown in some runner docstrings. Start with:

- `analysis_ssfha_combined.yaml`: analysis identity, output directory, synthetic record length, plotting positions, flood inputs and optional workflow settings.
- `system.yaml`: study-area identity, CRS and GIS resources.

These YAMLs contain machine-specific absolute paths under `/mnt/d/Dropbox/...`. Adapt local copies to the resources you actually possess before running analysis; a checked-in configuration is not a bundled dataset or evidence of an available download service. The combined example explicitly uses `n_years_synthesized: 1000`, including synthetic years without events. Do not replace that denominator with the number of years represented in the event-only time series.

For the flood-hazard path, provide the requested `triton_outputs` store and watershed polygon. The depth store must contain `max_wlevel_m` with dimensions including `event_iloc`, `x`, and `y`. The analysis masks the depth grid with the configured watershed and CRS before calculating empirical probabilities and return periods. Missing simulation paths and invalid depth schemas fail rather than being inferred or repaired.

Read [configuration and validation](concepts/configuration-and-validation.md) for model and loader rules, and [Norfolk case study](integrations/norfolk-case-study.md) for data dependencies and example-specific caveats.

## Run one flood-hazard analysis

From the checkout root, after adapting the example paths:

```bash
python -m flood_frequency_toolkit.runners.flood_hazard_runner \
  --config cases/norfolk_ssfha_comparison/analysis_ssfha_combined.yaml \
  --system-config cases/norfolk_ssfha_comparison/system.yaml \
  --sim-type combined
```

The runner requires an SSFHA configuration. Allowed simulation types are `combined`, `surge_only`, `rain_only`, and `triton_only_combined`; the selected type must also have an input store configured. It loads both YAML files, runs one analysis, and logs the output path to stdout. It does not launch every analysis or workflow described in the YAML.

Output is `output_dir/fha_id/flood_probabilities/{sim_type}.zarr`. For the checked-in combined example this is `outputs/norfolk_ssfha_comparison/ssfha_combined/flood_probabilities/combined.zarr`. Existing output is rejected by default; add `--overwrite` only when intentional replacement is appropriate. The analysis explicitly materializes the probability dataset with `.compute()` before writing, so automatic input chunking does not make peak memory demand negligible.

Exit status is 0 on success, 2 for argument errors or missing configuration files, and 1 for analysis failures, including a non-SSFHA configuration. Runtime failures are logged with tracebacks. Consult [flood hazard](workflows/flood-hazard.md) for numerical flow and [storage operations](operations/data-storage.md) for overwrite and I/O behavior.

## Choose the next task

| Task | Read next | Entry point or boundary |
|---|---|---|
| Understand what runs today | [Analysis boundaries](architecture/analysis-boundaries.md) | Distinguish implemented analysis from planned scheduling, visualization, PPCCT and flood-risk orchestration. |
| Change configuration or compare SSFHA/BDS inputs | [Configuration and validation](concepts/configuration-and-validation.md) | Configuration acceptance is not proof of an implemented runner for every approach. |
| Interpret probabilities and return periods | [Empirical frequency analysis](concepts/empirical-frequency-analysis.md) | Plotting positions, record-length denominators and numerical boundaries. |
| Compute watershed flood probabilities | [Flood hazard](workflows/flood-hazard.md) | `python -m flood_frequency_toolkit.runners.flood_hazard_runner` |
| Estimate flood-depth confidence intervals | [Bootstrap uncertainty](workflows/bootstrap-uncertainty.md) | Launch `bootstrap_runner` for each sample, then `bootstrap_combine_runner`; inspect input/mask invariants first. |
| Compute weather-event return periods | [Event return periods](workflows/event-return-periods.md) | `event_stats_runner` takes `--config`, `--system-config`, and `--output-format zarr` or `netcdf`; it requires SSFHA. |
| Understand spatial impact primitives | [Spatial masking and feature impacts](concepts/spatial-masking-and-feature-impacts.md) | GIS masks and feature-depth operations, not a complete flood-risk launcher. |
| Locate or replace result stores | [Data storage](operations/data-storage.md) | Per-analysis output paths, Zarr/NetCDF/CSV boundaries and replacement semantics. |
| Adapt Norfolk examples | [Norfolk case study](integrations/norfolk-case-study.md) | External data paths, event identity mappings and method comparisons. |
| Develop or assess verification | [Development and verification](operations/development-and-verification.md) | Dependency/tooling drift, commands and limits of checked-in coverage. |

For weather-event statistics, the explicit invocation is:

```bash
python -m flood_frequency_toolkit.runners.event_stats_runner \
  --config cases/norfolk_ssfha_comparison/analysis_ssfha_combined.yaml \
  --system-config cases/norfolk_ssfha_comparison/system.yaml \
  --output-format zarr
```

That runner validates the supplied system configuration but does not pass it into the event analysis. This is a separate weather-statistics path, not an automatic prerequisite launched by the flood-hazard runner.

## Start the separate fast-track exploration

`fast_track_eda` is a temporary package run from the toolkit checkout (or with its root on `PYTHONPATH`), not from the installed console command. Start with the private estate's project YAML files and `python -m fast_track_eda.config --check /path/to/estate/projects/*.yaml`. Those files use a different schema from the Norfolk analysis and system YAMLs above. Validate and reduce inputs before running the depth or network notebook analyses; checking an executed notebook afterward does not rerun it.

Keep the three steps separate:

1. **Prepare and verify inputs.** Follow [Fast-track bundle preparation](workflows/fast-track-bundle-preparation.md). On Rivanna, run `python -m fast_track_eda.reduce` with the hhemt interpreter and pass the source analysis's hhemt system YAML as `--system-config`. The estate project YAML supplies paths and expected families for preparation and verification; it is not that system YAML. After transfer, run `python -m fast_track_eda.bundle --check PROJECT.yaml`. For a copied full results tree, `bundle --check-tree` checks family, analysis, and ordered event identity against the bundle manifest without reading flood or SWMM result arrays.
2. **Choose an analysis.** Use the routes below for reduced bundles, copied results trees, or campaign records, as appropriate. These are checkout workflows, not new modes of the installed flood-hazard runner.
3. **Inspect saved outputs.** `python -m fast_track_eda.notebook_check PATH` checks the saved hazard notebook's inventory, figures, and captions. Use one mode per call; the workflow-specific modes can require supporting inputs such as project YAMLs, an estate root, a readiness record, or an exposure manifest. See [Fast-track notebook acceptance](operations/fast-track-notebook-acceptance.md) for exact arguments and what each check proves.

| Task | Read next | Entry point or boundary |
|---|---|---|
| Estimate peak-depth hazard and paired uncertainty | [Fast-track depth hazard](workflows/fast-track-depth-hazard.md) | `fast_track_eda.bootstrap.run_hazard`, not the installed toolkit sample and combine runners. |
| Map SWMM network hazard | [Fast-track network hazard](workflows/fast-track-network-hazard.md) | `fast_track_eda.network.run_network`. |
| Separate coastal, pluvial, and interaction contributions | [Fast-track attribution](workflows/fast-track-attribution.md) | `run_attribution` streams combined, coastal, and pluvial bundles; use `notebook_check --attribution` for saved output. |
| Inspect event evolution or summarize events for comparison | [Fast-track event dynamics](workflows/fast-track-event-dynamics.md) | Saved-output checks: `--timelapse`, `--attribution-timelapse`, or `--event-summary`. |
| Compare SWMM resolution members | [Fast-track resolution](workflows/fast-track-resolution.md) | `resolution_store --readiness` writes a record; `--verify-record` verifies a committed full-delivery record. `notebook_check --resolution-products` does not accept an interim notebook as delivery. |
| Compare spatial differences and aggregate feature exposure | [Fast-track spatial differences and feature exposure](workflows/fast-track-spatial-exposure.md) | Notebook 06 requires full readiness and a staged exposure manifest; inspect the saved outputs with `--spatial-exposure-products`. |
| Find the first target that reaches a depth edge, or measure flooded area by depth band | [Cellwise exposure by feature or block](workflows/fast-track-spatial-exposure.md#summarize-cellwise-return-period-depths-by-feature-or-block) | `feature_first_target` finds the earliest reaching target per feature and edge; `unit_flood_area` sums cell–unit intersection area per target and band. Both take cellwise depth maps. |
| Split exposed area by driver, or classify exposed roads and buildings | [Driver-resolved exposure](workflows/fast-track-attribution.md#turn-one-x-year-fraction-map-into-driver-resolved-exposure) | At one target, `unit_driver_shares` splits exposed area among drivers; `feature_dominant_driver` uses intersection-weighted fractions to assign a class per feature. Both take attribution fraction maps, not depth bands. |
| Deliver static notebook figures or check panel geometry for a deck | [Fast-track figure rendering and panel geometry](operations/fast-track-figure-rendering.md) | `display_figure` and `display_event_figure` emit one PNG with panel boxes in notebook output metadata, measured relative to the stored image. |
| Interpret campaign runtime and computing cost | [Fast-track runtime and computing-cost accounting](operations/fast-track-runtime-cost.md) | `fast_track_eda.runtime.check_cost_notebook` checks saved notebook 05 images and provenance, not the raw scheduler logs. |

## Verification boundary

These commands document source-supported entrypoints; no Conda environment creation, scientific computation, or external-data download was executed for this page. See [development and verification](operations/development-and-verification.md) for the distinction between tracked test sources and local working-tree availability, and for focused workflow smoke checks.
