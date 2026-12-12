---
type: operations
title: Fast-track runtime and computing-cost accounting
description: Interpret copied runtime records, allocated core-hours, last-attempt preparation spend, and conditional chain bounds for the four-model and resolution campaigns.
tags: [fast-track, runtime, cost, provenance]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-12T06:04:52.266Z
sources:
  - id: openwiki-source-17c5bd844a025646c5d0b1ae
    resource: repo://fast_track_eda/runtime.py
generated: { by: "omp", at: "2026-12-12T06:04:52.266Z" }
---

# Fast-track runtime and computing-cost accounting

## Establish the measured cohort

`fast_track_eda.runtime` accounts for already finished jobs. The copied records sit under `{root}/{four_model,resolution}/{walltime,prepare}/`. Start with `check_manifest(root)`: it rejects duplicate listings, missing records, byte-count or SHA-256 drift, and extra files under the record directories. `allocations.json` supplies positive integer `tasks` and `cpus_per_task` per campaign and job kind; it is not itself one of the checked log records.

`runtime_table(root, events)` reads one JSONL file per job. Each file must have one queue record and one completed attempt numbered zero, with measured `wall_s`. The table requires the four-model campaign's SWMM, TRITON, TRITON-loose and TRITON-SWMM configurations, and SWMM and TRITON-SWMM for each observed resolution member. `prepare_table(root, events)` reads one log per preparation step. Both tables require each observed group to match the supplied event roster exactly; a duplicate, missing, or extra event fails rather than reducing coverage silently.

Measured job core-hours are `wall_s × tasks × cpus_per_task / 3600`. This is allocated capacity held during the run, not CPU utilization; queue time is retained separately and excluded. Compare distributions within a group (median and 10th–90th percentiles) and accumulated spend by summing its events. Resolution speed-up pairs each member with the full member on the same event and configuration, using `full wall_s / member wall_s`.

## Keep preparation separate

Preparation time is the span from the timestamped start marker to the successful end marker of the retained attempt. Its allocated core-hours use the preparation allocation, not the model job's. `prepare_spend` reports campaign totals and counts by what the retained log establishes: both SWMM sources ran, hydrology ran, one unidentified source ran, the scenario was cached, or the sources were not recorded. These totals exclude earlier attempts. A preparation span bounds only work known to have run inside it; it is neither a measured duration of an individual source nor an additive correction to measured job spend.

## Bound a chain only when the source is observed

`chain_table` joins jobs to preparation by campaign, member and event. SWMM alone has no prerequisite; TRITON and TRITON-SWMM need the hydrology-only source; TRITON-loose needs the full SWMM source. A missing preparation row for a job with a prerequisite is an error. Where a row exists, the status determines which bounds can be reported:

| Status | Lower bound | Upper bound |
|---|---|---|
| `job_only` | Measured job | Same job value |
| `bounded` | Measured job | Job plus the retained preparation span; the needed source is known to have run |
| `incomplete` | Measured job | Unknown (`NaN`); a cached, unidentified or unrecorded source is not imputed as zero |

The wall-time and core-hour bounds are separate: core-hour bounds price the job and preparation span at their respective allocations. Multiple chains can reuse one event's preparation span as an upper bound. Do not sum their upper bounds: that would charge the same shared observation more than once. `chain_summary` reports counts, totals, and medians conditional on campaign, configuration, member and preparation stage. Incomplete groups keep unknown upper bounds; the summaries do not pool or rank different groups.

## Read the runtime figures and their provenance

The optional TRITON timing split is a partition of measured job wall time, not another cost. `triton_split` joins the tree's coherent timers to measured jobs by an exact event roster and separates SWMM coupling, the remainder inside TRITON's timers, and time outside those timers. Negative or nonfinite parts fail; tree identity and readiness checks belong to the caller.

Notebook 05's product table fixes the order and wall-time or core-hour view of each figure, including measured and chain cost, speed-up, TRITON split, and cost–fidelity comparisons. `check_cost_notebook` checks the saved image cells and the provenance record, including digest fields, receipt and readiness statuses, coverage (by default 71 events per group, and 71 and 426 preparation steps across the two campaigns), notebook 03 parameters, preparation spend and the conditional chain summaries. It checks reported spend and chain figures for internal consistency; it does not recompute them from the raw logs.

## Related pages

- [Saved notebook acceptance](fast-track-notebook-acceptance.md)
- [Fast-track bundle preparation](../workflows/fast-track-bundle-preparation.md)
- [Fast-track resolution](../workflows/fast-track-resolution.md)
