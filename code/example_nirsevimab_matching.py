"""Build and inspect a simulated 1:4 nirsevimab matched cohort."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from nirsevimab_matching import (
    PAPER_SPEC,
    PAPER_VARIABLES,
    ROLE_CASE,
    ROLE_CONTROL,
    balance_table,
    match_cases_to_controls,
    matching_input_guide,
    matching_report,
    prepare_matching_frames,
    save_matching_report,
    simulate_cohort,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the published 1:4 matching design on a simulated cohort."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/nirsevimab_matching_example"),
        help="Directory for the simulated cohort, matched cohort, and diagnostics.",
    )
    parser.add_argument(
        "--n",
        type=int,
        default=5_000,
        help="Number of simulated children before matching (default: 5,000).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=PAPER_SPEC.seed,
        help="Tie-breaking seed for the matching algorithm (default: 123).",
    )
    return parser.parse_args()


def matching_checks(result) -> dict[str, int | bool]:
    """Check the structural promises of a fixed-ratio matched cohort."""
    if result.matched.empty:
        raise RuntimeError("The simulated cohort produced no matched sets.")

    grouped = result.matched.groupby("set_id", sort=False)
    set_sizes = grouped.size()
    n_cases = grouped["role"].apply(lambda role: (role == ROLE_CASE).sum())
    n_controls = grouped["role"].apply(lambda role: (role == ROLE_CONTROL).sum())
    controls = result.matched[result.matched["role"] == ROLE_CONTROL]
    no_reused_controls = not controls[result.id_col].duplicated().any()

    exact_mismatches = 0
    for _, matched_set in grouped:
        case = matched_set.loc[matched_set["role"] == ROLE_CASE].iloc[0]
        matched_controls = matched_set.loc[matched_set["role"] == ROLE_CONTROL]
        for variable in result.spec.exact_vars:
            exact_mismatches += int((matched_controls[variable] != case[variable]).sum())

    checks = {
        "all_sets_have_fixed_ratio": bool(
            (set_sizes == result.spec.n_controls + 1).all()
            and (n_cases == 1).all()
            and (n_controls == result.spec.n_controls).all()
        ),
        "no_reused_controls": bool(no_reused_controls),
        "exact_matching_violations": int(exact_mismatches),
    }
    if not all(
        [
            checks["all_sets_have_fixed_ratio"],
            checks["no_reused_controls"],
            checks["exact_matching_violations"] == 0,
        ]
    ):
        raise RuntimeError(f"Matching integrity check failed: {checks}")
    return checks


def plot_balance(balance: pd.DataFrame, destination: Path) -> None:
    """Save a compact before-versus-after balance plot."""
    figure, axis = plt.subplots(figsize=(8, 5))
    positions = range(len(balance))
    axis.scatter(balance["abs_smd_before"], positions, label="Before matching", zorder=3)
    axis.scatter(balance["abs_smd_after"], positions, label="After matching", zorder=3)
    for position, row in balance.reset_index(drop=True).iterrows():
        axis.plot(
            [row["abs_smd_before"], row["abs_smd_after"]],
            [position, position],
            color="0.75",
            zorder=1,
        )
    axis.axvline(0.1, color="tab:red", linestyle="--", label="Reference threshold: 0.1")
    axis.set(
        xlabel="Absolute standardised mean difference",
        yticks=list(positions),
        yticklabels=balance["variable"],
        title="Covariate balance in the simulated matched cohort",
    )
    axis.invert_yaxis()
    axis.legend()
    figure.tight_layout()
    figure.savefig(destination, dpi=200)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    if args.n < 100:
        raise ValueError("Use at least 100 simulated children.")
    args.output.mkdir(parents=True, exist_ok=True)

    cohort = simulate_cohort(n=args.n)
    cases = cohort.loc[cohort["immunised"] == 0].copy()
    controls = cohort.loc[cohort["immunised"] == 1].copy()
    cases, controls = prepare_matching_frames(cases, controls, PAPER_VARIABLES)
    spec = replace(PAPER_SPEC, seed=args.seed)
    result = match_cases_to_controls(cases, controls, spec, id_col="child_id")
    variables = [*spec.distance_vars, *spec.exact_vars]
    balance = balance_table(cases, controls, result, variables)
    report = matching_report(cases, controls, result, PAPER_VARIABLES)
    checks = matching_checks(result)

    cohort.to_csv(args.output / "simulated_cohort.csv", index=False)
    result.matched.to_csv(args.output / "matched_cohort.csv", index=False)
    result.unmatched_cases.to_csv(args.output / "unmatched_cases.csv", index=False)
    balance.to_csv(args.output / "balance.csv", index=False)
    matching_input_guide(PAPER_VARIABLES).to_csv(args.output / "input_schema.csv", index=False)
    plot_balance(balance, args.output / "balance_before_after.png")
    save_matching_report(report, args.output)

    with (args.output / "matching_summary.json").open("w", encoding="utf-8") as file:
        json.dump(
            {
                "purpose": "Simulated cohort construction and balance diagnostics only; no effectiveness model is fit.",
                "case_definition": "Children not immunised in the simulated 2024 campaign.",
                "control_definition": "Children immunised in the simulated 2024 campaign.",
                "matching": {
                    "ratio": spec.ratio,
                    "with_replacement": spec.with_replacement,
                    "case_order": spec.case_order,
                    "caliper": None if math.isinf(spec.caliper) else spec.caliper,
                    "distance_variables": list(spec.distance_vars),
                    "exact_variables": list(spec.exact_vars),
                    "seed": spec.seed,
                },
                "counts": {
                    "input_cases": result.n_cases,
                    "input_controls": result.n_controls,
                    "matched_sets": result.n_sets,
                    "matched_controls": result.n_matched_controls,
                    "unmatched_cases": len(result.unmatched_cases),
                },
                "integrity_checks": checks,
                "report_overview": report.overview,
            },
            file,
            indent=2,
        )

    print(result.summary())
    print("\nMatching integrity checks")
    for name, value in checks.items():
        print(f"  {name}: {value}")
    print("\nAbsolute standardised mean differences")
    print(balance.round(4).to_string(index=False))
    print(f"\n{report.summary()}")
    print(
        "\nThis demonstration creates a matched cohort and balance diagnostics. "
        "It does not estimate effectiveness or fit the stratified Cox model."
    )
    print(f"\nResults written to: {args.output}")


if __name__ == "__main__":
    main()
