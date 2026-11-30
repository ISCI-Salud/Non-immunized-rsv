# Tutorial

This tutorial runs the simulated example and shows where to inspect the
result. The example is deterministic: every run starts from the same simulated
panel and has the same known intervention effect.

## Run the example

From the repository root:

    python3 -m pip install -r requirements.txt
    python3 code/example_ascm.py --output results/synthetic_example

The terminal reports the known simulated effect, the estimated average effect,
and the in-time placebo comparison. In the default design, the known effect is
-2.500 and the estimate is close to that value.

## Read the result directory

Start with observed_vs_synthetic.png. Before the vertical intervention line,
the observed and synthetic series should follow each other closely. After the
line, their difference is the estimated effect.

Then inspect:

    weights.csv               Donor coefficients
    series.csv                Time series with is_post and is_fit_period flags
    metrics.json              Fit-period RMSE, full pre-period RMSE, and configuration
    simulation_truth.json     Known and estimated average effects
    placebo_comparison.json   Window count, horizon, resolution, and interpretation

is_fit_period identifies the observations used to calibrate the weights. A
pre-intervention observation can be excluded from calibration and still be
shown in the full pre-period diagnostic. For that reason, metrics.json reports
both fit_rmse and pre_rmse. post_fit_rmse_ratio uses fit_rmse as its
denominator; post_pre_rmse_ratio uses pre_rmse.

## Read the donor weights

For SCM, donor weights are non-negative and sum to one. A weight of 0.40 is a
forty-percent contribution to the synthetic outcome. The ASCM fit starts from
those SCM weights and makes a ridge-regularised adjustment. Negative augmented
weights are possible, so they should be interpreted as extrapolative
coefficients rather than proportions.

The weights are useful only alongside the pre-treatment fit. A single dominant
weight or large negative weights do not automatically invalidate an analysis,
but they require a substantive explanation and sensitivity checks.

## Change the assumed treatment date

Run:

    python3 code/treatment_start_sensitivity.py --output results/treatment_start_sensitivity

This refits the model for five assumed dates and writes:

    treatment_start_sensitivity.csv  Effects and diagnostics by assumed date
    treatment_start_weights.csv      Re-estimated weights by assumed date
    effect_by_treatment_start.png    Estimated effect by assumed date

Changing the date changes the fitting data and therefore can change the
weights, counterfactual, RMSE, effect, and placebo comparison. Earlier dates
leave fewer calibration observations and can classify untreated time as
post-treatment. Later dates can include already affected observations in the
calibration period. Candidate dates should be prespecified from substantive
knowledge, not selected for a favourable result.

## Follow the code

1. code/example_ascm.py defines the simulated analysis and its outputs.
2. code/synthetic_data.py creates the weekly donor and treated series.
3. code/ascm_reusable.py validates data, calibrates weights, fits the model,
   and calculates diagnostics.
4. code/treatment_start_sensitivity.py repeats the fit at alternate dates.

The [code walkthrough](code-walkthrough.md) describes the functions. The
[methods notes](methods.md) give the equation and assumptions.
