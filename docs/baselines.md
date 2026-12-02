# Direct actual-power forecasts

The direct benchmarks include persistence and ten learned models. Persistence carries forward the current actual-power observation. The learned models use a 96-step, six-channel history and tabular features. See the [benchmark implementation](../src/baselines/) for model-specific inputs and configuration.

Run the default training command from the repository root after installing the pinned dependencies.

```sh
python scripts/train_baselines.py --out outputs/direct
```

- Use `--models` to select a subset, such as `--models Persistence Ridge`.
- Use `--reselect` to repeat chronological hyperparameter selection before refitting.
- Use `--seed-control` to add the fixed-seed CatBoost control runs.
- Each neural architecture is trained with three seeds. Their forecasts are averaged within each test record before scoring.

Use a fresh output directory for every run. It contains `predictions.csv.gz`, `metrics.csv`, and `run.json` with the run configuration. Runs that include a neural model also write individual seed forecasts to `three_seed_predictions.csv.gz`. See the [third-party notices](../src/baselines/THIRD_PARTY.md) for component licenses.
