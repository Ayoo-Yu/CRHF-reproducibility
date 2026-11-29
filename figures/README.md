# Figures

The release contains 18 figure sets with stable filenames and matching plot-data keys. PNG and SVG files in [published](published/) preserve the artwork released with those figure sets. Released figures 05, 06 and 12 use a de-identified partial-month footer. Released diagrams 02–04 contain embedded raster layers with editable vector annotations. The SVGs have no external file dependencies.

## Reproduce

From the repository root run the following command.

~~~bash
python scripts/figures.py
~~~

The command reads the 43,721 rows of [test predictions](../results/reference/test_predictions.csv.gz), rebuilds the plot series and checks 20 series tables in [source_data](source_data/). It then writes the plots in PNG and SVG under `outputs/figures/`. Options include `--verify-only` to check the numbers, `--output DIR` for another output directory, and `--predictions FILE` to check an alternate table with the same column schema. To reproduce the archived numerical results, use the published predictions. The four method diagrams have fixed source artwork and are copied on export. The 14 regenerated numerical plots use the same samples, groupings, methods and estimates with portable fonts and a simplified layout. The files under `published/` retain the typeset layout.

The saved plot tables record bootstrap interval endpoints for release figures 11, 14 and S3 (current Figs. 10, S9 and S5, respectively). The computation repeats the synchronized 10,000-replicate target-time block bootstrap and checks the endpoints using the original comparison family. It also recomputes the plotted point estimates, counts, calibration bins, quantiles, histograms and Gaussian kernel densities from the public forecast series. The month labels refer to the forecast origin. May* covers the partial final month. Risk-score groups and observed curtailment transitions have separate columns in the common table.

## Current manuscript figure cross-reference

| Current figure | Related release artwork | Current scope |
| --- | --- | --- |
| Fig. 1 | [figure_01](published/figure_01.svg) | Framework diagram redrawn for the current manuscript |
| Fig. 2 | [figure_04](published/figure_04.svg) | Additional correction and candidate selection |
| Fig. 3 | [figure_S1](published/figure_S1.svg), [released Table 3](../tables/reference/table_3.csv) | Expanded overview includes ten locally corrected direct models; the complete current results are in Supplementary Table H20 |
| Fig. 4 | [figure_05](published/figure_05.svg) | Forecast error reductions at curtailed and non-curtailed targets |
| Fig. 5 | — | Ten-benchmark local correction, online alternatives and ablations reported in the manuscript and Supplementary Tables H1–H3 |
| Fig. 6 | [figure_07](published/figure_07.svg) | Average precision and Brier score |
| Fig. 7 | [figure_08](published/figure_08.svg) | Reliability diagrams and probability-bin counts |
| Fig. 8 | [figure_09](published/figure_09.svg) | Score distributions and risk shifts by observed transition |
| Fig. 9 | [figure_10](published/figure_10.svg) | Spatial inputs and residual correction with or without risk-shift terms |
| Fig. 10 | [figure_11](published/figure_11.svg) | Current versus forecast available power for candidate corrections |
| Fig. 11 | [figure_06](published/figure_06.svg) | Fixed and selected actual-power corrections by farm and month |
| Fig. 12 | — | Forecast horizons on common farm–origin pairs, with comparisons in Supplementary Section H.10 |
| Fig. S1 | [figure_02](published/figure_02.svg) | Pooling and calibration of curtailment scores |
| Fig. S2 | [figure_03](published/figure_03.svg) | Available-power increment and residual models |
| Fig. S3 | [figure_S1](published/figure_S1.svg), panel (c) | Distribution of normalized signed errors |
| Fig. S4 | [figure_S2](published/figure_S2.svg) | Farm-level effect of retaining risk-shift terms |
| Fig. S5 | [figure_S3](published/figure_S3.svg) | Input substitutions and the comparison without risk shift |
| Fig. S6 | [figure_S4](published/figure_S4.svg) | Historical support and gain scores |
| Fig. S7 | [figure_12](published/figure_12.svg) | Additional correction decisions by farm, month and risk regime |
| Fig. S8 | [figure_13](published/figure_13.svg) | Errors at onset, release and persistence of curtailment |
| Fig. S9 | [figure_14](published/figure_14.svg) | Sensitivity to systematic shifts in forecast available power |

Related files use the versioned release labels. The cross-reference describes corresponding analyses, including cases where the current artwork or experiment coverage differs.

## Release figure index

| Figure | Subject | Publication artwork | Plotted series |
|---|---|---|---|
| 1 | Overall forecasting framework | [PNG](published/figure_01.png) · [SVG](published/figure_01.svg) | Method diagram |
| 2 | Pooling and calibration of curtailment scores | [PNG](published/figure_02.png) · [SVG](published/figure_02.svg) | Method diagram |
| 3 | Available-power increment and residual models | [PNG](published/figure_03.png) · [SVG](published/figure_03.svg) | Method diagram |
| 4 | Selection of the actual-power correction | [PNG](published/figure_04.png) · [SVG](published/figure_04.svg) | Method diagram |
| 5 | Errors by target curtailment status | [PNG](published/figure_05.png) · [SVG](published/figure_05.svg) | [group errors](source_data/05_group_errors.csv) |
| 6 | Fixed corrections and CRHF by farm and month | [PNG](published/figure_06.png) · [SVG](published/figure_06.svg) | [group errors](source_data/06_group_errors.csv) |
| 7 | Average precision and Brier score | [PNG](published/figure_07.png) · [SVG](published/figure_07.svg) | [scores](source_data/07_scores.csv) |
| 8 | Reliability diagrams, bin counts and calibration error | [PNG](published/figure_08.png) · [SVG](published/figure_08.svg) | [bins](source_data/08_bins.csv) · [calibration](source_data/08_calibration.csv) |
| 9 | Score and risk-shift distributions by observed transition | [PNG](published/figure_09.png) · [SVG](published/figure_09.svg) | [scores](source_data/09_scores.csv) |
| 10 | Available-power forecasts by input and correction | [PNG](published/figure_10.png) · [SVG](published/figure_10.svg) | [available](source_data/10_available.csv) |
| 11 | Current versus forecast available power in candidate corrections | [PNG](published/figure_11.png) · [SVG](published/figure_11.svg) | [candidates](source_data/11_candidates.csv) |
| 12 | Correction decisions by farm, month and risk regime | [PNG](published/figure_12.png) · [SVG](published/figure_12.svg) | [adoption](source_data/12_adoption.csv) |
| 13 | Errors at onset, release and persistence of curtailment | [PNG](published/figure_13.png) · [SVG](published/figure_13.svg) | [counts](source_data/13_counts.csv) · [transitions](source_data/13_transitions.csv) |
| 14 | Sensitivity to a systematic available-power input shift | [PNG](published/figure_14.png) · [SVG](published/figure_14.svg) | [bias](source_data/14_bias.csv) · [groups](source_data/14_groups.csv) |
| S1 | Overall forecasts, model comparisons and normalized signed errors | [PNG](published/figure_S1.png) · [SVG](published/figure_S1.svg) | [density](source_data/S1_density.csv) · [histogram](source_data/S1_histogram.csv) · [overall](source_data/S1_overall.csv) |
| S2 | Available-power improvement by farm and spatial input | [PNG](published/figure_S2.png) · [SVG](published/figure_S2.svg) | [available](source_data/S2_available.csv) |
| S3 | Forecast changes under auxiliary-input replacement | [PNG](published/figure_S3.png) · [SVG](published/figure_S3.svg) | [auxiliary](source_data/S3_auxiliary.csv) |
| S4 | Historical observation requirements and candidate gain scores | [PNG](published/figure_S4.png) · [SVG](published/figure_S4.svg) | [adoption](source_data/S4_adoption.csv) · [density](source_data/S4_density.csv) |
