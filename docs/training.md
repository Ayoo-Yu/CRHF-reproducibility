# CRHF training and chronological replay

Use the pinned dependencies and run the commands from the repository root. The default configuration uses the study's 1-hour forecast horizon. Each run that writes files needs a fresh output directory. The default workflow in the [repository README](../README.md) saves its trained model at `outputs/reproduction/crhf/models_h4.joblib`.

| Command | Computation and outputs |
| --- | --- |
| `python scripts/train_crhf.py prepare` | Builds the feature grid and sequence histories from `data/observations_15min.csv.gz` and prints their dimensions. |
| `python scripts/train_crhf.py train --output outputs/crhf` | Fits the curtailment-risk, available-power, and actual-power models. Writes `models_h4.joblib`, `stage1_bridges.joblib`, predictions, metrics, and per-stage training files. |
| `python scripts/train_crhf.py replay --bundle outputs/crhf/models_h4.joblib --output outputs/replay` | Generates chronological forecasts using the locally trained model and arriving observations. Writes predictions, metrics, and correction decisions. |
| `python scripts/train_crhf.py stage2 --bridges outputs/crhf/stage1_bridges.joblib --output outputs/stage2` | Fits the nine available-power configurations and writes `available_predictions.csv.gz`. |
| `python scripts/train_crhf.py diagnostics --bundle outputs/crhf/models_h4.joblib --output outputs/diagnostics` | Exports forecast probabilities, candidate forecasts, gate decisions, and input sensitivity diagnostics to `diagnostics.csv.gz`. |

Add `--quick` to `replay` or `diagnostics` to run the first two test days. Match the software environment used to train the bundle when replaying it. Load Joblib bundles only from a trusted source.

## Forecast timing

The 15-minute observation grid uses a relative clock. Each target comes four slots after its forecast origin. Feature construction uses observations available by issue time. The local correction uses forecast errors only after the corresponding outcomes arrive. Forecasts are issued at eligible origins and scored separately after checking target validity and power consistency.

| Forecast component | Main implementation |
| --- | --- |
| Calibrated curtailment probability | [Risk features](../src/crhf/risk_features.py) and [probability estimation](../src/crhf/risk_bridge.py) |
| Available power | [Spatial inputs](../src/crhf/spatial.py), [available-power model](../src/crhf/backbones.py), and [residual correction](../src/crhf/available_residual.py) |
| Direct and locally corrected base forecasts | [Direct model](../src/crhf/backbones.py), [online feedback](../src/crhf/local_feedback.py), and [neighbor selection](../src/crhf/neighborhood.py) |
| Candidate corrections and selection | [Residual models](../src/crhf/residual_models.py), [candidate generation](../src/crhf/proposals.py), and [gain gate](../src/crhf/correction_selection.py) |
