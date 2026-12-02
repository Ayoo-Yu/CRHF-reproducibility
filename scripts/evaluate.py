"""Recalculate the paper's stage-specific metrics and paired uncertainty intervals."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd



ROOT = Path(__file__).resolve().parents[1]
KEYS = ["farm_id", "issue_slot", "target_slot"]
GROUPS = ["farm_id", "month", "current_state", "target_state", "risk_regime", "action"]
BASELINES = [
    "Persistence", "Ridge", "MixLinear", "MDLinear", "ExtraTrees", "HGB",
    "CatBoost", "LightGBM", "MLP", "GRU", "PatchTST",
]
POWER_MODELS = BASELINES + [
    "DirectSpatial", "CatBoostMatchedLocal", "CatBoostFixedSeed", "B", "CRHF",
    "linear_forecast_A", "neural_forecast_A", "linear_current_A", "neural_current_A",
    "final_current_A", "final_current_II", "final_observed", "bias_low", "bias_high",
]
AVAILABLE_MODELS = [
    f"{spatial}_{correction}"
    for spatial in ("own", "aggregate", "spatial")
    for correction in ("raw", "current", "full")
]
RISK_MODELS = ["current_score", "pooled_score", "future_probability"]
SEEDED = ("MLP", "GRU", "PatchTST", "MixLinear", "MDLinear")
SEEDS = (20260913, 20260914, 20260915)
BOOTSTRAP_SEED = 20260914
SLOTS_PER_DAY = 96
TEST_START_SLOT = 20640


def metrics(group, actual, forecast):
    if group.empty:
        return {"n": 0, "MAE_MW": np.nan, "RMSE_MW": np.nan, "bias_MW": np.nan}
    error = (group[forecast] - group[actual]).to_numpy()
    return {
        "n": len(group),
        "MAE_MW": np.abs(error).mean(),
        "RMSE_MW": np.sqrt(np.mean(error ** 2)),
        "bias_MW": error.mean(),
    }


def groups(frame):
    yield "overall", "all", frame
    for label in GROUPS:
        for value, group in frame.groupby(label, sort=True):
            yield label, str(value), group
    for (origin, target), group in frame.groupby(["current_state", "target_state"]):
        yield "observed_transition", f"{origin}{target}", group


def power_metrics(frame):
    outcomes = [
        ("actual_mw", [model for model in POWER_MODELS if model in frame]),
        ("observed_available_mw", [model for model in AVAILABLE_MODELS if model in frame]),
    ]
    rows = []
    for key, value, group in groups(frame):
        for target, methods in outcomes:
            for method in methods:
                rows.append({"group_type": key, "group": value, "outcome": target,
                             "method": method, **metrics(group, target, method)})
    return pd.DataFrame(rows)


def average_precision_score(labels, scores):
    # Evaluate precision at the end of each group of ties, weighting by recall increments.
    order = np.argsort(-scores, kind="stable")
    ranked = labels[order]
    if not ranked.sum():
        return 0.0
    ordered_scores = scores[order]
    ends = np.flatnonzero(np.r_[ordered_scores[1:] != ordered_scores[:-1], True])
    cumulative_positive = np.cumsum(ranked)[ends]
    precision = cumulative_positive / (ends + 1)
    recall_increment = np.diff(np.r_[0, cumulative_positive]) / ranked.sum()
    return float(np.sum(precision * recall_increment))


def risk_metrics(frame):
    methods = [model for model in RISK_MODELS if model in frame]
    rows, bins = [], []
    for key, value, group in groups(frame):
        if key not in ("overall", "farm_id", "current_state"):
            continue
        y = group.target_state.to_numpy()
        for method in methods:
            p = group[method].to_numpy()
            indices = np.minimum(np.floor(p * 10).astype(int), 9)
            ece = 0.0
            for i in range(10):
                mask = indices == i
                count = mask.sum()
                mean_p = p[mask].mean() if count else np.nan
                mean_y = y[mask].mean() if count else np.nan
                if count:
                    ece += count * abs(mean_p - mean_y) / len(group)
                bins.append({"group_type": key, "group": value, "method": method,
                             "bin": i, "n": count, "mean_probability": mean_p, "frequency": mean_y})
            rows.append({"group_type": key, "group": value, "method": method, "n": len(group),
                         "positives": y.sum(), "AP": average_precision_score(y, p),
                         "BS": np.mean((p - y) ** 2), "ECE": ece})
    scores = pd.DataFrame(rows, columns=[
        "group_type", "group", "method", "n", "positives", "AP", "BS", "ECE",
    ])
    calibration = pd.DataFrame(bins, columns=[
        "group_type", "group", "method", "bin", "n", "mean_probability", "frequency",
    ])
    return scores, calibration


def paired_intervals(frame):
    # Contrasts and multiplicity families are specified in Supplementary Section D.
    # A positive gain means the second member has smaller absolute errors.
    pairs = [
        ("base_plus_gate", "B", "CRHF", 3),
        ("substitute_current_available", "final_current_A", "CRHF", 3),
        ("substitute_both", "final_observed", "CRHF", 3),
        ("substitute_stage2_risk", "final_current_II", "CRHF", 1),
        ("linear_available_forecast", "linear_current_A", "linear_forecast_A", 2),
        ("neural_available_forecast", "neural_current_A", "neural_forecast_A", 2),
        ("negative_available_shift", "CRHF", "bias_low", 1),
        ("positive_available_shift", "CRHF", "bias_high", 1),
        ("matched_catboost_spatial_input", "CatBoostMatchedLocal", "DirectSpatial", 1),
    ]
    pairs = [pair for pair in pairs if pair[1] in frame and pair[2] in frame]
    block_id = (frame.target_slot.to_numpy() - TEST_START_SLOT) // (7 * SLOTS_PER_DAY)
    ids, index = np.unique(block_id, return_inverse=True)
    counts = np.bincount(index)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = rng.integers(0, len(ids), size=(10_000, len(ids)))
    denominators = counts[draws].sum(axis=1)
    rows = []
    for name, reference, proposed, family_size in pairs:
        delta = (frame[reference] - frame.actual_mw).abs() - (frame[proposed] - frame.actual_mw).abs()
        sums = np.bincount(index, weights=delta.to_numpy(), minlength=len(ids))
        samples = sums[draws].sum(axis=1) / denominators
        q = np.quantile(samples, [0.025, 0.975, 0.025 / family_size, 1 - 0.025 / family_size])
        rows.append({"contrast": name, "reference": reference, "proposed": proposed,
                     "n": len(frame), "blocks": len(ids), "replicates": len(samples),
                     "family_size": family_size, "gain_MW": delta.mean(), "lower_MW": q[0],
                     "upper_MW": q[1], "adjusted_lower_MW": q[2], "adjusted_upper_MW": q[3]})
    return pd.DataFrame(rows, columns=[
        "contrast", "reference", "proposed", "n", "blocks", "replicates", "family_size",
        "gain_MW", "lower_MW", "upper_MW", "adjusted_lower_MW", "adjusted_upper_MW",
    ])


def subset_metrics(frame):
    active = frame.action != "base"
    hh = frame.risk_regime == "HH"
    sets = {"all": np.ones(len(frame), dtype=bool), "all_corrected": active, "all_HH": hh,
            "corrected_HH": active & hh, "corrected_non_HH": active & ~hh}
    rows = []
    for label, mask in sets.items():
        group = frame.loc[mask]
        base, full = [metrics(group, "actual_mw", method) for method in ("B", "CRHF")]
        row = {"subset": label, "n": len(group)}
        for measure in ("MAE", "RMSE"):
            field = f"{measure}_MW"
            gain = base[field] - full[field]
            row.update({f"base_{field}": base[field], f"CRHF_{field}": full[field],
                        f"gain_{field}": gain,
                        f"gain_{measure}_pct": 100 * gain / base[field] if base[field] else np.nan})
        rows.append(row)
    return pd.DataFrame(rows)


def validate(frame):
    observations = ["actual_mw", "observed_available_mw"]
    required = set(KEYS + GROUPS + observations + ["B", "CRHF"])
    missing = required - set(frame)
    if missing:
        raise ValueError(f"Missing evaluation columns: {sorted(missing)}")
    if frame.empty or frame[KEYS + GROUPS].isna().any(axis=None) or frame.duplicated(KEYS).any():
        raise ValueError("Evaluation rows must have complete group fields and unique forecast keys.")
    if not (frame.target_slot - frame.issue_slot).eq(4).all():
        raise ValueError("Forecast keys must correspond to a four-slot horizon.")
    numeric = observations + [
        model for model in POWER_MODELS + AVAILABLE_MODELS + RISK_MODELS if model in frame
    ]
    if not np.isfinite(frame[numeric].to_numpy(dtype=float)).all():
        raise ValueError("Observed power and forecasts must be finite on common evaluation rows.")
    risks = frame[[model for model in RISK_MODELS if model in frame]]
    if ((risks < 0) | (risks > 1)).any(axis=None):
        raise ValueError("Probability scores must be between 0 and 1.")
    if not frame[["current_state", "target_state"]].isin([0, 1]).all(axis=None):
        raise ValueError("Observed curtailment state must be 0 or 1.")
    if not frame.action.isin(["base", "linear", "neural"]).all():
        raise ValueError("Unrecognized correction action.")


def verify(frame, seed_file):
    base = frame.loc[frame.action == "base"]
    np.testing.assert_array_equal(base.B, base.CRHF)
    if seed_file is None:
        return

    seeds = pd.read_csv(seed_file, float_precision="round_trip").set_index(KEYS)
    final = frame.set_index(KEYS)
    if not seeds.index.is_unique or not seeds.index.sort_values().equals(final.index.sort_values()):
        raise ValueError("Per-seed forecast keys do not match the common test records.")
    seeds = seeds.reindex(final.index)
    models = [model for model in SEEDED if model in final]
    if not models:
        raise ValueError("Evaluation rows contain no neural forecast series for checking seed means.")
    for model in models:
        estimate = seeds[[f"{model}_{seed}" for seed in SEEDS]]
        average = estimate.mean(axis=1, skipna=False)
        np.testing.assert_allclose(average, final[model], rtol=0, atol=1e-12)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Combined forecast CSV or CSV.gz.")
    parser.add_argument("--seeds", type=Path, help="Optional CSV of individual neural seed forecasts.")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "evaluation")
    parser.add_argument("--check", action="store_true", help="Check fallback predictions and supplied seed means.")
    args = parser.parse_args()
    frame = pd.read_csv(args.input, float_precision="round_trip")
    validate(frame)
    if args.check or args.seeds is not None:
        verify(frame, args.seeds)
    risks, bins = risk_metrics(frame)
    intervals, subsets = paired_intervals(frame), subset_metrics(frame)
    outputs = {"power_metrics": power_metrics(frame), "risk_metrics": risks, "calibration_bins": bins,
               "paired_MAE_intervals": intervals, "correction_subsets": subsets}
    args.output.mkdir(parents=True, exist_ok=True)
    for name, table in outputs.items():
        table.to_csv(args.output / f"{name}.csv", index=False)
    print(f"Wrote {len(outputs)} tables to {args.output}")


if __name__ == "__main__":
    main()
