# Reproducible methods for the non-immunized RSV study

This repository contains two methodological components used for the
non-immunized RSV study. Its public demonstrations run on data generated from
scratch; no study records or derived study data are included.

1. Synthetic control estimates a population-level counterfactual time series.
2. Exact plus nearest-neighbour matching constructs the individual-level
   1:4 cohort used before the effectiveness outcome model.

## Run the synthetic-control demonstration

The code was tested with Python 3.12.7.

    python3 -m venv .venv
    source .venv/bin/activate
    python3 -m pip install -r requirements.txt
    python3 code/example_ascm.py --output results/synthetic_example

The output directory contains:

    observed_vs_synthetic.png  Observed and synthetic series
    weights.csv                Estimated donor weights
    series.csv                 Observed outcome, counterfactual, effect, and fit-period flag
    metrics.json               Fit diagnostics and complete configuration
    placebo_comparison.json    Placebo design and descriptive comparison details
    simulation_truth.json      Known and estimated simulated effects

Run the test suite with:

    python3 -m pytest

## Run the matching demonstration

    python3 code/example_nirsevimab_matching.py --output results/nirsevimab_matching_example

This produces a simulated matched cohort, the unmatched cases, a covariate
balance table and plot, and a matching report. The report records retention,
reasons for failed matches, pairwise distance summaries, and before/after
variation for every matching variable. It demonstrates cohort construction
and balance only; it does not fit the study's stratified Cox effectiveness
model.

## How weights are calibrated

The code first estimates conventional synthetic-control weights. It chooses a
weighted donor combination that best matches the treated unit before the
intervention, subject to weights summing to one and remaining non-negative.

With method="ascm", the program then adjusts those weights by minimising
pre-intervention outcome error while penalising movement away from the SCM
weights. The adjustment can yield negative weights, so augmented weights are
coefficients rather than donor shares. The relevant diagnostics are the
calibration-period RMSE, the RMSE over the full pre-intervention period, and
the stability of weights and effects in prespecified sensitivity analyses.

## Placebo comparison

The demonstration compares the 30-week observed post-treatment horizon with
three disjoint 30-week in-time placebo windows. The empirical lower-tail
comparison has a minimum resolution of 0.25 and is descriptive, not a
confirmatory p-value. The window dates, horizon, count, formula, and
resolution are saved in placebo_comparison.json.

## Documentation

Start with the [30-minute orientation](docs/project-orientation.md) for the
full workflow and the critical code paths. The [tutorial](docs/tutorial.md)
explains the files created by a run and the treatment-date sensitivity
analysis. The [methods notes](docs/methods.md) give the estimating equations,
calibration diagnostics, and design assumptions. The
[code walkthrough](docs/code-walkthrough.md) maps those steps to the
implementation. The [matching notes](docs/matching-method.md) document the
matched-cohort algorithm and its limits.

## Data and licence

The repository contains no study records or derived study data. The proposed
[data-availability statement](docs/data-availability-statement.md) requires
the archived release URL and DOI before manuscript submission.

Code is released under the MIT License. Confirm that ISCI-Health is the
appropriate copyright holder before publication.
