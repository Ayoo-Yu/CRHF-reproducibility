"""Rebuild the observation grid and fit CRHF from the released data."""
import argparse
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
KEYS = ["farm_id", "issue_slot", "target_slot"]


def run(script, *arguments):
    print(f"Running {script}", flush=True)
    subprocess.run([sys.executable, ROOT / "scripts" / script, *arguments], check=True)


def assemble_predictions(output):
    import pandas as pd

    from compare_retrained import keyed

    sys.path.insert(0, str(ROOT / "src"))
    from crhf.pipeline import EPOCH, STEP

    direct = keyed(output / "direct" / "predictions.csv.gz").rename(columns={
        "CatBoost_seed14": "CatBoostFixedSeed",
        "CatBoost_common": "CatBoostMatchedLocal",
    }).drop(columns="CatBoost_spatial")
    diagnostics = keyed(output / "diagnostics" / "diagnostics.csv.gz")
    available = keyed(output / "stage2" / "available_predictions.csv.gz")
    if (not direct.index.isin(diagnostics.index).all()
            or not direct.index.isin(available.index).all()):
        raise ValueError("The diagnostics or available-power forecasts are missing common test keys.")
    predictions = direct.join(diagnostics, validate="one_to_one").join(available, validate="one_to_one")
    predictions = predictions.reset_index().sort_values(KEYS)

    observations = pd.read_csv(output / "observations_15min.csv.gz", float_precision="round_trip")
    observations = observations.set_index(["farm", "slot"], verify_integrity=True)
    origin_keys = pd.MultiIndex.from_frame(predictions[["farm_id", "issue_slot"]])
    target_keys = pd.MultiIndex.from_frame(predictions[["farm_id", "target_slot"]])
    origin = observations.reindex(origin_keys)
    target = observations.reindex(target_keys)
    if not origin.input_valid.eq(True).all() or not target.input_valid.eq(True).all():
        raise ValueError("Common test keys must have valid origin and target observations.")
    predictions["actual_mw"] = target.actual_operational.to_numpy()
    predictions["farm_scale_mw"] = origin.capacity_proxy.to_numpy()
    predictions["current_state"] = origin.curtailed.to_numpy(dtype=int)
    predictions["target_state"] = target.curtailed.to_numpy(dtype=int)
    predictions["month"] = (EPOCH + predictions.issue_slot * STEP).dt.month
    predictions["delta_q"] = predictions.future_probability - predictions.current_score
    predictions["risk_regime"] = (
        predictions.current_score.ge(0.5).map({False: "L", True: "H"})
        + predictions.future_probability.ge(0.5).map({False: "L", True: "H"})
    )
    predictions["history_qualified"] = True
    for candidate in ("linear", "neural"):
        predictions["history_qualified"] &= (
            predictions[f"{candidate}_executed"]
            & predictions[f"{candidate}_valid_days"].ge(3)
            & predictions[f"{candidate}_record_count"].ge(32)
        )
    path = output / "test_predictions.csv.gz"
    predictions.to_csv(path, index=False)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "reproduction")
    parser.add_argument("--analysis", action="store_true",
                        help="Also fit the baselines and generate local metrics, tables and plots.")
    args = parser.parse_args()
    output = args.output.resolve()
    if output == ROOT or output.is_relative_to(ROOT) and not output.is_relative_to(ROOT / "outputs"):
        parser.error("Use a directory under outputs/ or outside the repository.")
    run("verify_release.py")
    output.mkdir(parents=True, exist_ok=False)
    run("prepare_observations.py", "--output", output / "observations_15min.csv.gz")
    trained = output / "crhf"
    run("train_crhf.py", "train", "--output", trained)
    if args.analysis:
        run("train_crhf.py", "stage2", "--bridges", trained / "stage1_bridges.joblib",
            "--output", output / "stage2")
        run("train_crhf.py", "diagnostics", "--bundle", trained / "models_h4.joblib",
            "--output", output / "diagnostics")
        run("train_baselines.py", "--seed-control", "--out", output / "direct")
        predictions = assemble_predictions(output)
        run("evaluate.py", "--input", predictions, "--check", "--seeds",
            output / "direct" / "three_seed_predictions.csv.gz", "--output", output / "metrics")
        run("tables.py", "--predictions", predictions, "--out", output / "tables")
        run("figures.py", "--predictions", predictions, "--output", output / "figures")
    print(f"Output: {output}")


if __name__ == "__main__":
    main()
