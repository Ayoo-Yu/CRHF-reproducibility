"""Render diagnostic charts from a locally generated common-test forecast table."""

import argparse
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "figures"))
from plot_statistics import compare_statistics, paper_statistics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/figures")
    parser.add_argument(
        "--reference-dir", type=Path, help="Optional directory of plot-data CSVs for comparison."
    )
    parser.add_argument(
        "--verify-only", action="store_true", help="Compute and check plot values without rendering images."
    )
    args = parser.parse_args()
    data = pd.read_csv(args.predictions, float_precision="round_trip")
    keys = ["farm_id", "issue_slot"]
    if data.empty or data[keys].isna().any(axis=None) or data.duplicated(keys).any():
        raise ValueError("Expected one row per test origin and farm")
    if not data["target_slot"].sub(data["issue_slot"]).eq(4).all():
        raise ValueError("Expected one-hour forecasts on the 15-minute grid")
    summaries = paper_statistics(data)
    if args.reference_dir is not None:
        summaries = compare_statistics(summaries, args.reference_dir)
        print(f"Verified {len(summaries)} plot-data tables against {args.reference_dir}.")
    else:
        print(f"Computed {len(summaries)} plot-data tables.")
    if args.verify_only:
        return
    from draw import DRAW
    import matplotlib.pyplot as plt

    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    for number, draw in DRAW.items():
        fig = draw(summaries)
        if number in {"05", "06", "12"}:
            note = "May* denotes a partial month."
            if number == "12":
                note += "  Low / high: score < 0.5 / ≥ 0.5."
            fig.supxlabel(note, fontsize=8)
        fig.savefig(
            out / f"figure_{number}.png", dpi=180, metadata={"Software": "CRHF reproducibility"}
        )
        fig.savefig(
            out / f"figure_{number}.svg", metadata={"Date": None, "Creator": "CRHF reproducibility"}
        )
        plt.close(fig)
    print(f"Wrote {len(DRAW)} diagnostic charts to {out}.")


if __name__ == "__main__":
    main()
