# Reproduction tables

The five main-text tables and five supplementary tables from the release are in [reference](reference), under their original filenames. The CSV files use UTF-8. Column headers retain the paper's units, mathematical expressions use inline LaTeX, and record counts are integers without thousands separators.

From the repository root, run `python scripts/tables.py`. The script writes released Tables 1, 3, 4 and 5 to `outputs/tables/` and checks every displayed result against the reference CSVs. To evaluate a new model run that has the same prediction schema and test keys, supply `--predictions PATH --no-check`. Choose a different output directory with `--out PATH`.

## Current manuscript table cross-reference

| Current table | Related release table | Current scope |
| --- | --- | --- |
| Table 1 | [table_1.csv](reference/table_1.csv) | Farm scales, curtailment rates and test counts |
| Table 2 | [table_2.csv](reference/table_2.csv) | Actual-power correction designs, with the common base forecast and the explicit comparison without risk-shift terms |
| Table 3 | [table_4.csv](reference/table_4.csv) | Current Table 3 compares five model fits; the linked release table reports the corresponding single-run control |
| Table 4 | [table_5.csv](reference/table_5.csv) | Forecast errors for corrected records and the HH risk regime |
| Supplementary Tables C1–C4 and G1 | [C1](reference/table_C1.csv), [C2](reference/table_C2.csv), [C3](reference/table_C3.csv), [C4](reference/table_C4.csv), [G1](reference/table_G1.csv) | Corresponding release specifications for features, settings, update schedules and direct benchmarks |
| Supplementary Table H20 | [table_3.csv](reference/table_3.csv) | The current table expands the archived benchmark comparison to ten locally corrected models |

The five-seed intervals in current Table 3 and the additional experiments in Supplementary Section H are reported in the manuscript and supplement. The public reference predictions cover the primary 1-hour evaluation.

## Release table index

| Table | Contents | Source |
| --- | --- | --- |
| [1](reference/table_1.csv) | Farm-specific curtailment rates, fixed scales and test-set counts | Observation grid and verified common-test keys |
| [2](reference/table_2.csv) | Actual-power correction designs | Archived model definitions |
| [3](reference/table_3.csv) | Eleven direct benchmarks and CRHF, including equal-farm-weight metrics | Record-level actual power and forecasts |
| [4](reference/table_4.csv) | Direct CatBoost, individual-farm-input CatBoost, base forecast and full CRHF | Record-level actual power and forecasts |
| [5](reference/table_5.csv) | Corrected records, all HH records and corrected HH records | Forecasts, risk regime and candidate decision on each record |
| [C1](reference/table_C1.csv) | Features and windows for the six model components | Published feature specification |
| [C2](reference/table_C2.csv) | Farm scales, model settings, loss, clipping and seeds | Published parameter specification |
| [C3](reference/table_C3.csv) | Input transformations, local fitting and selection | Published estimation rules |
| [C4](reference/table_C4.csv) | Fit, refit and feedback schedule | Published schedule expressed in common 15-minute slots |
| [G1](reference/table_G1.csv) | Direct benchmark architectures and hyperparameters | Published benchmark settings |

For Table 1, forecast origins and their targets four slots later must both have valid observations. The training/validation curtailment rate uses target labels on these pairs. In the test period the target-consistency check additionally excludes records whose actual power exceeds available power by more than 3% of the farm scale. Table 1 takes the fixed scale from the calibration step in the data preparation pipeline.

In release table 3 (direct benchmarks in current Supplementary Table H20), each reduction uses the unrounded persistence error. The normalized columns average each farm's own MAE or RMSE divided by its fixed scale, giving each farm equal weight. In release table 5 (current Table 4), a record is corrected when the gain rule selects the linear or neural candidate. Each percentage uses the unrounded base error on that same subset. These subsets overlap, and their counts should not be summed.
