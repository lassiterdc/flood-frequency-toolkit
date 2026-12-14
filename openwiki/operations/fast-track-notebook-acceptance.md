---
type: operations
title: Fast-track saved notebook acceptance and product contracts
description: Choose the checker for an executed fast-track notebook and identify the records that determine its required products and provenance.
tags: [fast-track, notebooks, verification, provenance]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-14T05:42:14.012Z
sources:
  - id: openwiki-source-d0759736224a231faa4f1b8a
    resource: repo://fast_track_eda/figures_event_summary.py
  - id: openwiki-source-f614f234ca7cfe1b02431e41
    resource: repo://fast_track_eda/figures.py
  - id: openwiki-source-2bf9176878acb85a94a5fda4
    resource: repo://fast_track_eda/notebook_check.py
  - id: openwiki-source-4397ade5870c1d80088e2788
    resource: repo://fast_track_eda/products.py
  - id: openwiki-source-17c5bd844a025646c5d0b1ae
    resource: repo://fast_track_eda/runtime.py
  - id: openwiki-source-07e3cb901ace26e0381efcf2
    resource: repo://fast_track_eda/timelapse.py
generated: { by: "omp", at: "2026-12-14T05:42:14.012Z" }
---

# Fast-track saved notebook acceptance and product contracts

## Choose the check by what it must prove

Run `python -m fast_track_eda.notebook_check` from the toolkit checkout with exactly one mode below. Arguments identify saved notebooks, project YAMLs, and estate records; the checker does not execute notebook cells. Use the baseline and product modes together when you need both manifest binding and figure completeness for notebook 01.

| Arguments | What determines acceptance |
|---|---|
| `PATH` | TO-4: one embedded hazard inventory determines the expected depth and optional network figures and record-length captions. Missing and extra figure IDs fail. A product omitted from the witness is not independently discovered by this check. |
| `--hazard-baseline NB01 --combined C` | The combined config and manifest pin the saved manifest digest and experiment, and determine which loose-coupling and recorded-exchange entries the witness must hold. This does not check the image for each entry. |
| `--hazard-products NB01 --combined C --estate E` | The combined manifest, parsed parameters, estate identity receipt (`head_difference`), and `OUTLINE.json` determine the required products, not the saved inventory. |
| `--attribution NB02 --combined C --coastal K --pluvial P` | The three manifests and parsed parameters determine the products. The all-events plots for pluvial, coastal, and compound must be the first three required figures, in that order; `explore-` views do not count. Each saved PNG must record the expected labels and a `2x6` grid, and be at most 1100 × 650 pixels. |
| `--agreement NB01 NB02` | Compare saved witnesses for the combined manifest digest, roster, ordered targets, seed, samples, confidence level, and shared network statistic rows. Notebook-01-only exchange rows are excluded. If commit pins differ, the relevant producer modules must have identical syntax trees at both commits. |
| `--resolution-products NB03 --readiness R --estate E` | Readiness, member manifests, and parameters determine the products. An unavailable cross-experiment product can still require a cell. An interim record must disclose its missing keys in the opening markdown and is rejected as full delivery by the CLI. |
| `--spatial-exposure-products NB06 --readiness R --estate E --exposure-manifest M` | Full readiness, member manifests, the exposure manifest, and parameters determine ordered products, captions, and provenance pins. The checker compares the saved witness with independently read input records and checked outputs, without opening raw staged feature layers. |
| `--timelapse NB04 --estate E` | One HTML player per named event, at most 32 MiB per player. The checker reads the estate identity receipt and requires a recorded SHA-256 for each family/event series; digest syntax is checked, not the underlying series bytes. |
| `--attribution-timelapse NB07 --estate E` | Six ordered player cells with both image and HTML outputs. Checks extend to live drift: the toolkit commit, boundary inputs, watershed outline, and receipt-bound bundle and consumed-array witnesses. |
| `--event-summary NB` with `--volume-layout 2x3 3x2`, `--scatter`, or both | The requested layouts and scatter determine the exact event-summary figure IDs. The checker verifies one image with no separate text output per product and reads the layout and drawn-label metadata from PNGs. |

Notebook 05 is checked separately by `fast_track_eda.runtime.check_cost_notebook`. It verifies the ordered runtime figures and stored cost provenance, but does not recompute preparation spend or the conditional chain summary from raw logs.

## How saved cells become evidence

The shared scanner checks the opening disclaimer, valid and unique IDs where present, execution counts for nonempty code cells, no saved code errors, and one image per figure cell. Figure IDs are stable hashes of product kind, key, and target, not ordinal positions. For the manifest-derived figure/table checks, required figures need their image at the declared ID, tables need HTML, and extra figure IDs fail unless prefixed `explore-`. Required figure cells cannot carry extra text except an allowed markdown note. Modes can impose stricter ordering, caption, or provenance rules.

The product checks read one tagged parameters cell by parsing its source, not by evaluating notebook code. Recognized assignments must be literals or approved constants; missing required keys fail. The checker takes coverage years from configuration where applicable. A saved caption is not interchangeable with a section heading: the positional check looks for per-figure record-length captions where required, while the named hazard and attribution product checks look for the record statement in the designated section headings when 10-year products are requested.

Notebook 02 checks the all-events image as a whole, not the minimum size of its panels. Those PNGs must label the combined peak depth, the fraction of combined depth, the driver, and the zero-attribution swatch; “compound depth” is rejected. The event-summary mode has a separate `--volume-layout` option. See [figure rendering and panel geometry](fast-track-figure-rendering.md) for the distinction between text chunks embedded in PNGs and panel boxes attached to notebook output metadata for downstream placement.

A pass establishes the contract of the mode used, not scientific validity of all hazard or attribution values. Product completeness, cross-notebook agreement, digest binding, and numerical validation answer different questions.

## Related pages

- [Development environment and verification](development-and-verification.md)
- [Fast-track figure rendering and panel geometry](fast-track-figure-rendering.md)
- [Fast-track runtime and cost](fast-track-runtime-cost.md)
- [Fast-track depth hazard](../workflows/fast-track-depth-hazard.md)
- [Fast-track network hazard](../workflows/fast-track-network-hazard.md)
- [Fast-track attribution](../workflows/fast-track-attribution.md)
- [Fast-track event dynamics](../workflows/fast-track-event-dynamics.md)
- [Fast-track resolution](../workflows/fast-track-resolution.md)
- [Fast-track spatial exposure](../workflows/fast-track-spatial-exposure.md)
