---
type: operation
title: Fast-track figure rendering and panel geometry
description: How Matplotlib layout becomes a notebook PNG, where panel geometry and drawn labels are recorded, and which size limits apply to each.
tags: [fast-track, figures, notebooks, rendering]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-14T05:42:14.012Z
sources:
  - id: openwiki-source-a70ce840aa0ad70ac7f106af
    resource: repo://fast_track_eda/figures_attribution_exposure.py
  - id: openwiki-source-5b6ea90365ebeb9e49ff6ba4
    resource: repo://fast_track_eda/figures_attribution.py
  - id: openwiki-source-d0759736224a231faa4f1b8a
    resource: repo://fast_track_eda/figures_event_summary.py
  - id: openwiki-source-f614f234ca7cfe1b02431e41
    resource: repo://fast_track_eda/figures.py
  - id: openwiki-source-2bf9176878acb85a94a5fda4
    resource: repo://fast_track_eda/notebook_check.py
generated: { by: "omp", at: "2026-12-14T05:42:14.012Z" }
---

## From figure to notebook output

`map_panels` lays out maps in row-major order with a compressed layout. It shares a colorbar across maps using the same `MapScale` object and adds the outline and a scale bar. `figure_png` seats the outer axis labels against the panel group and freezes the layout before saving at the configured output DPI. The tight crop has a 0.04-inch margin and is not the same rectangle as the original figure canvas.

`display_figure` and `display_event_figure` each emit one `image/png`. Both record `metadata["image/png"]["panels"]` on the notebook output. A panel is a visible subplot with a GridSpec position, excluding colorbar axes; standalone axes without a subplot spec do not qualify. Each box is `[x0, y0, x1, y1]` in fractions of the stored PNG measured from its top left. The calculation uses the seated axes' extents, subtracts the padded crop origin, flips the vertical direction, and divides by the actual PNG width and height at save DPI.

Event PNGs also carry text chunks *inside the image*: a JSON list of visible, non-empty drawn strings with duplicates removed, and `fft_layout`, a `rows x columns` grid string such as `2x6`. These chunks let [notebook acceptance](fast-track-notebook-acceptance.md) check wording and grid without OCR. The panel boxes, by contrast, live in the notebook output metadata, not in the PNG payload.

## Two different size limits

- **150 × 150 px minimum per qualifying panel, at stored PNG size.** The revision-tracked figure audit measures seated axes, scales the dimensions from figure DPI to save DPI, and flags a short width or height with a measurement tolerance. The revision also tracks focused tests for panel boxes against the stored PNG. Both test files are absent from this checkout's working tree; the tracked tests describe coverage, not a test run. The notebook output boxes are available to the downstream deck placement check; the stored-size audit does not establish what size a panel has after placement on a slide.
- **1100 × 650 px maximum for each complete all-events image.** Notebook 02 checks the saved PNG dimensions, the `2x6` grid and the drawn labels. There is one figure per driver, with six event columns, combined peak depth above that driver's fraction. The image cap is not a panel-size check.

## Compound color and wording

Okabe–Ito yellow (`#f0e442`) marks the categorical compound class. The event-volume plot reuses that yellow for its dashed, black-cased **Compound interaction (signed)** line; the **Combined** line is the run with both drivers. Compound interaction can be negative and is not combined flood depth. The categorical color is not a rule for numeric fractions: [attribution](../workflows/fast-track-attribution.md) maps use fraction scales, and [spatial exposure](../workflows/fast-track-spatial-exposure.md) unit shares use a continuous 0–1 scale. See [event dynamics](../workflows/fast-track-event-dynamics.md) for the volume products.
