---
type: concept
title: Configuration, validation, and analysis identity
description: YAML loading, model discrimination, toggle rules, optional preflight validation, and output identity for flood analyses.
tags: [configuration, validation, identity]
verified:
  - by: openwiki/0.9.0
    at: 2026-11-20T05:16:26.868Z
sources:
  - id: openwiki-source-2d676fb6263290f50ea8112f
    resource: repo://src/flood_frequency_toolkit/config/defaults.py
  - id: openwiki-source-ce59b3ef3242d5b76975c5cb
    resource: repo://src/flood_frequency_toolkit/config/loader.py
  - id: openwiki-source-b9ac0ff239d30754ba4542a7
    resource: repo://src/flood_frequency_toolkit/config/model.py
  - id: openwiki-source-5430947841c1bea5a84e8b19
    resource: repo://src/flood_frequency_toolkit/paths.py
  - id: openwiki-source-3a8a78b5d2bcf982015f4feb
    resource: repo://src/flood_frequency_toolkit/runners/event_stats_runner.py
  - id: openwiki-source-b18234f2f800e2a8550ab942
    resource: repo://src/flood_frequency_toolkit/runners/flood_hazard_runner.py
  - id: openwiki-source-e36ae66d4e03e58bd5a3eada
    resource: repo://src/flood_frequency_toolkit/validation.py
generated: { by: "omp", at: "2026-11-20T05:16:26.868Z" }
---

# Configuration, validation, and analysis identity

## Loading and precedence

`load_system_config` parses study-area identity, EPSG CRS, and geospatial paths into `SystemConfig`. FEMA raster and its return-period field must be supplied together or both omitted. `load_config` parses an analysis through the `fha_approach` discriminated union: `ssfha` selects `SsfhaConfig`; `bds` selects `BdsConfig`. A BDS config being loadable does not mean the SSFHA runners can execute it.

YAML loading uses `yaml.safe_load`. Optional `{{key}}` substitutions happen on raw text before parsing; unresolved placeholders raise `ConfigurationError`, including when no substitution dictionary is supplied. File read failures become `DataError`; model validation can raise Pydantic errors or custom configuration errors.

If `study_area_config` is set, the loader reads that YAML and recursively merges dictionaries, with analysis values winning and non-dictionary values replaced. A relative system reference is tried beside the analysis YAML first, then relative to the working directory. Other input paths are not generally rebased by the loader. An absent `output_dir` becomes the analysis YAML parent; dictionary-only loading does not fill it. [Source: `src/flood_frequency_toolkit/config/loader.py`]

## Analysis identity and model rules

`ProjectPaths` places outputs at `output_dir/fha_id`; distinct IDs isolate analyses sharing one output root. A manually constructed config with no output directory is rejected by `ProjectPaths.from_config`. Paths are constructed with `Path` joins, not forced to absolute paths. See [data storage](../operations/data-storage.md).

Primary SSFHA configs require weather-event indices containing a recognized year alias and an event-statistics variable specification. Comparative SSFHA configs forbid event-statistics specifications, nested alternative-analysis references, and MCDS. Event statistics belong to the primary analysis.

Model-enforced dependencies:

| Condition | Required configuration |
| --- | --- |
| SSFHA uncertainty enabled | `uncertainty` section |
| SSFHA PPCCT enabled | `ppcct`, observed TRITON output, observed event summaries |
| SSFHA design comparison enabled | Nonempty `alt_fha_analyses` |
| BDS PPCCT enabled | `ppcct` section |
| Execution mode `slurm` | `execution.slurm` section |

Execution settings describe intended orchestration; they do not launch an executor. `FloodRiskConfig` is currently empty. Configuration acceptance is not proof of implemented PPCCT, flood-risk, design-comparison, or scheduling workflows. [Source: `src/flood_frequency_toolkit/config/model.py:177-345`]

## Defaults are not automatic configuration completion

`config/defaults.py` records method constants: return periods `[1, 2, 10, 100]`, depth thresholds, 500 bootstrap samples, plotting positions `(0, 0)`, and CI alpha `0.10`. The models still require explicit return periods, plotting parameters, bootstrap sample count, seed, and quantiles. Importing the constants does not populate those fields. `UncertaintyConfig` uses plain numeric/list types: its docstring's positive-domain and nonempty-quantile guidance is not enforced by field constraints. Supply scientifically valid values explicitly.

## Preflight is a separate operation

`preflight_validate(config, system_config)` merges structural, file-existence, and workflow-input checks, then raises `SSFHAValidationError` if issues exist. These checks supplement parsing; loading configuration alone does not run them. The flood-hazard and event-statistics runners call loaders directly, not preflight.

Important limits in current preflight implementation:

- Positive synthesized years and, when PPCCT is enabled, positive observed years are checked.
- The empty-return-period check uses `if config.return_periods and len(config.return_periods) == 0`; this cannot flag an empty list.
- Relative file checks use `config.output_dir.parent`, while execution generally uses stored input paths directly. A preflight path result is not a guarantee that a runner resolves the same path.
- Geospatial extension validation accepts `.shp`, `.geojson`, `.json`, and `.gpkg`; it is also applied to the optional FEMA raster field.
- File checks cover combined/observed TRITON outputs and configured event files, but do not check all alternative simulation-type outputs.
- Workflow-input checks require a flood-risk section when that toggle is enabled; the model's own toggle validator does not enforce this.

These are inspection-grounded boundaries, not claims of runtime-tested validation coverage. Consult [analysis boundaries](../architecture/analysis-boundaries.md), [flood hazard](../workflows/flood-hazard.md), and the [Norfolk integration](../integrations/norfolk-case-study.md) before treating a parsed YAML as an executable study.
