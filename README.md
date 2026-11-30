# Synthetic control for the non-immunized RSV study

This repository contains the synthetic-control code used for the
non-immunized RSV study. It can be run with simulated data, for which the
estimated effect can be compared with a known value. Study records are
confidential; the example uses observations generated from scratch.

The demonstration builds four donor series and one treated series. It lowers
the treated outcome by 2.5 units after the intervention. In the default run,
the model estimates a reduction close to 2.5 units. The output includes a
plot of the observed and synthetic series, donor weights, fit diagnostics, and
the model settings.

## Run the demonstration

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
implementation.

## Data and licence

The repository contains no study records or derived study data. The proposed
[data-availability statement](docs/data-availability-statement.md) requires
the archived release URL and DOI before manuscript submission.

Code is released under the MIT License. Confirm that ISCI-Health is the
appropriate copyright holder before publication.
