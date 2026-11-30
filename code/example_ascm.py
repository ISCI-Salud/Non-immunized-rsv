"""Run the complete synthetic-control demonstration on simulated data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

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


def build_non_overlapping_placebo_windows(
    times: pd.Series,
    treatment_start: pd.Timestamp,
    horizon: int,
    n_windows: int,
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Use the latest disjoint pre-treatment windows with a common horizon."""
    if horizon < 1 or n_windows < 1:
        raise ValueError("Placebo horizon and number of windows must be positive.")
    pre_times = pd.DatetimeIndex(times[times < treatment_start])
    required_periods = horizon * n_windows
    if len(pre_times) < required_periods:
        raise ValueError(
            "Insufficient pre-treatment periods for the requested placebo design."
        )
    selected = pre_times[-required_periods:]
    return [
        (selected[position], selected[position + horizon - 1])
        for position in range(0, required_periods, horizon)
    ]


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

    post_horizon = int(result.series["is_post"].sum())
    n_placebo_windows = 3
    placebo_windows = build_non_overlapping_placebo_windows(
        result.series["time"],
        synthetic.treatment_start,
        horizon=post_horizon,
        n_windows=n_placebo_windows,
    )
    placebos, placebo_series = placebo_in_time(synthetic.data, config, placebo_windows)
    placebos.to_csv(args.output / "in_time_placebos.csv", index=False)
    placebo_series.to_csv(args.output / "in_time_placebo_series.csv", index=False)

    estimated_effect = result.metrics["post_mean_effect"]
    p_value = placebo_pvalue(
        estimated_effect,
        placebos["post_mean_effect"],
        alternative="less",
    )
    placebo_metadata = {
        "comparison": "descriptive empirical lower-tail comparison",
        "n_placebo_windows": len(placebos),
        "window_horizon_periods": post_horizon,
        "observed_post_horizon_periods": post_horizon,
        "windows_are_non_overlapping": True,
        "minimum_p_value_resolution": 1 / (len(placebos) + 1),
        "p_value_formula": "(number of placebo statistics at least as extreme + 1) / "
        "(number of placebo windows + 1)",
        "windows": [
            {"start": start.date().isoformat(), "end": end.date().isoformat()}
            for start, end in placebo_windows
        ],
    }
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
    with (args.output / "placebo_comparison.json").open("w", encoding="utf-8") as file:
        json.dump(placebo_metadata, file, indent=2)

    print(f"Results written to: {args.output}")
    print(f"Known average post-intervention effect: {synthetic.true_average_post_effect:.3f}")
    print(f"Estimated average post-intervention effect: {estimated_effect:.3f}")
    print(
        "In-time placebo comparison: "
        f"{len(placebos)} non-overlapping windows of {post_horizon} weeks "
        f"(minimum p-value resolution {placebo_metadata['minimum_p_value_resolution']:.3f}; "
        "descriptive only)."
    )
    print(f"Empirical lower-tail placebo comparison: {p_value:.3f}")


if __name__ == "__main__":
    main()
