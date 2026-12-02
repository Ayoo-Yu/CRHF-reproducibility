# CRHF wind power forecasting

Code and de-identified wind farm observations for *Online local correction of actual wind power forecasts with unknown future dispatch setpoints and changing curtailment frequency*, by Zhongze Yu, Haoyang Li, and Zhenqing Liu.

The repository implements the study's primary 1-hour forecasting experiment. The curtailment-risk-aware hybrid forecasting framework (CRHF) uses recent forecast errors to adapt the direct forecast to current operating conditions. It also forecasts curtailment probability and available power, and uses recent forecast gains to decide whether to apply an additional correction.

## Run from the observations

Create a Python 3.12 virtual environment from the repository root.

```sh
python -m venv .venv
```

Activate it with `source .venv/bin/activate` on Linux or macOS, or `.\.venv\Scripts\Activate.ps1` in Windows PowerShell. Then run the following commands.

```sh
python -m pip install -r requirements.txt
python scripts/reproduce.py
```

This verifies the released files, rebuilds the 15-minute observation grid, and fits CRHF from the observations. Forecasts, metrics, and the trained bundle are written under `outputs/reproduction/crhf/`.

The optional analysis also fits the direct benchmarks and runs the available-power and correction diagnostics. It generates numerical summaries and plots from the forecasts produced by the run.

```sh
python scripts/reproduce.py --analysis --output outputs/full-analysis
```

Use a fresh output directory for each run. See the [CRHF training guide](docs/training.md) for chronological replay and the [direct benchmark guide](docs/baselines.md) for selecting individual models.

## Data and code

| Location | Contents |
| --- | --- |
| [data/native](data/native/) | Actual power, available power, and historical dispatch setpoints at their original sampling intervals for farms F1–F5 |
| [15-minute observation grid](data/observations_15min.csv.gz) | Aligned power series, quality flags, and curtailment labels |
| [src](src/) and [scripts](scripts/) | Data processing, model fitting, chronological replay, and evaluation code |

The archives preserve measured power values and synchronization across farms. Farm identifiers are replaced with study codes and timestamps use a common relative clock. See the [data dictionary](docs/data_dictionary.md) for field definitions, data preparation, and the scope of de-identification.

## Citation and licenses

Use [CITATION.cff](CITATION.cff) to cite this repository and the accompanying manuscript. The project's software is licensed under [MIT](LICENSE), and the observation data are licensed under [CC BY 4.0](LICENSE-DATA.md). See the [baseline notices](src/baselines/THIRD_PARTY.md) for separately licensed components.
