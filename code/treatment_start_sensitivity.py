"""Compare fitted results across plausible assumed intervention start dates."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from ascm_reusable import SCMConfig, treatment_start_sensitivity
from synthetic_data import generate_synthetic_panel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run treatment-start sensitivity analysis on the simulated panel."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/treatment_start_sensitivity"),
        help="Directory for the sensitivity tables and figure.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    synthetic = generate_synthetic_panel()
    config = SCMConfig(
        time_col="date",
        unit_col="unit",
        outcome_col="outcome",
        treated_unit="treated",
        treatment_start=synthetic.treatment_start,
        donor_units=synthetic.donor_units,
        method="ascm",
        ridge_lambda=1.0,
        outcome_scale="none",
        nonnegative_pre_synthetic=True,
    )

    dates = pd.Index(sorted(synthetic.data["date"].unique()))
    true_position = dates.get_loc(synthetic.treatment_start)
    candidate_positions = [true_position + offset for offset in (-8, -4, 0, 4, 8)]
    candidate_starts = [dates[position] for position in candidate_positions]
    summary, weights = treatment_start_sensitivity(
        synthetic.data, config, candidate_starts
    )
    summary.to_csv(args.output / "treatment_start_sensitivity.csv", index=False)
    weights.to_csv(args.output / "treatment_start_weights.csv", index=False)

    figure, axis = plt.subplots(figsize=(9, 5))
    axis.plot(
        summary["assumed_treatment_start"],
        summary["post_mean_effect"],
        marker="o",
        label="Estimated average post-treatment effect",
    )
    axis.axvline(
        synthetic.treatment_start,
        color="black",
        linestyle="--",
        label="True simulated treatment start",
    )
    axis.axhline(
        synthetic.true_average_post_effect,
        color="tab:green",
        linestyle=":",
        label="Known simulated effect",
    )
    axis.set(
        xlabel="Assumed treatment start",
        ylabel="Estimated average effect",
        title="Sensitivity to the assumed treatment start",
    )
    axis.grid(alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(args.output / "effect_by_treatment_start.png", dpi=200)
    plt.close(figure)

    print(f"Results written to: {args.output}")
    print(summary[["assumed_treatment_start", "post_mean_effect", "pre_rmse"]].to_string(index=False))


if __name__ == "__main__":
    main()
