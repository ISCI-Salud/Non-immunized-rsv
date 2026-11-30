"""Run the complete synthetic-control demonstration on simulated data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ascm_reusable import SCMConfig, fit_scm, placebo_in_time, placebo_pvalue, plot_scm, save_result
from synthetic_data import generate_synthetic_panel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fit constrained augmented SCM to a fully simulated panel."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/synthetic_example"),
        help="Directory for tables, metadata, and the figure.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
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
    result = fit_scm(synthetic.data, config)
    save_result(result, args.output)
    figure, _ = plot_scm(result, args.output / "observed_vs_synthetic.png")
    figure.clear()

    dates = result.series["time"].to_numpy()
    start_positions = (30, 45, 60)
    placebo_windows = [(dates[position], dates[position + 20]) for position in start_positions]
    placebos, placebo_series = placebo_in_time(synthetic.data, config, placebo_windows)
    placebos.to_csv(args.output / "in_time_placebos.csv", index=False)
    placebo_series.to_csv(args.output / "in_time_placebo_series.csv", index=False)

    estimated_effect = result.metrics["post_mean_effect"]
    p_value = placebo_pvalue(
        estimated_effect,
        placebos["post_mean_effect"],
        alternative="less",
    )
    with (args.output / "simulation_truth.json").open("w", encoding="utf-8") as file:
        json.dump(
            {
                "seed": 20261130,
                "true_average_post_effect": synthetic.true_average_post_effect,
                "estimated_average_post_effect": estimated_effect,
                "in_time_placebo_p_value": p_value,
            },
            file,
            indent=2,
        )

    print(f"Results written to: {args.output}")
    print(f"Known average post-intervention effect: {synthetic.true_average_post_effect:.3f}")
    print(f"Estimated average post-intervention effect: {estimated_effect:.3f}")
    print(f"In-time placebo p-value (lower tail): {p_value:.3f}")


if __name__ == "__main__":
    main()
