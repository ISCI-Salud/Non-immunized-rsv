# Tutorial: running and interpreting the simulated example

This tutorial uses simulated data only. It does not download, reconstruct, or
require study data. Its purpose is to show the complete synthetic-control
workflow and to let a reader reproduce the same example from a clean
environment.

## 1. Set up the environment

Open a terminal in the repository root and run:

    python3 -m venv .venv
    source .venv/bin/activate
    python3 -m pip install -r requirements.txt

The first command creates an isolated environment, the second activates it,
and the third installs the library versions used to verify the example.

On Windows, the activation command is usually:

    .venv\Scripts\activate

## 2. Run the main example

Run:

    python3 code/example_ascm.py --output results/synthetic_example

The output option selects the directory in which the tables and figure are
saved. Changing that directory does not alter the analysis.

The script reports the post-intervention effect deliberately introduced in the
simulated data, the average effect estimated by the model, and the empirical
lower-tail p-value from in-time placebo analyses. In the tested example, the
known effect is -2.500 and the estimated effect is close to that value. This
agreement verifies the computational pathway in a setting with a known answer;
it does not establish causal validity for an observed-data application.

## 3. Read the outputs

The output directory contains:

    observed_vs_synthetic.png     Observed and synthetic outcome series
    series.csv                    Outcome, synthetic counterfactual, and effect by week
    weights.csv                   Donor weights
    metrics.json                  Diagnostics and complete model configuration
    in_time_placebos.csv          Summary of in-time placebo analyses
    in_time_placebo_series.csv    Full fitted series for every placebo
    simulation_truth.json         Known and estimated simulated effects

Start with observed_vs_synthetic.png. Before the vertical treatment line, the
observed and synthetic series should track each other closely. After that
line, the difference between them is the estimated effect.

Then inspect simulation_truth.json and compare the known effect with the
estimated effect. metrics.json includes the pre- and post-intervention RMSE.
A poor pre-intervention fit is a design problem to investigate before any
post-intervention difference is interpreted.

## 4. How donor weights are calibrated

The weights in weights.csv are estimated from pre-intervention data, not
entered manually.

For conventional SCM, the program chooses one weight for each donor so that
the weighted donor series resembles the treated unit as closely as possible
before treatment. The weights sum to one and lie between zero and one. A donor
with a weight of 0.40 contributes forty percent of the synthetic series under
this conventional fit.

For the constrained ASCM option used in the example, the program first finds
those conventional SCM weights. It then makes a ridge-regularised adjustment
to improve fit to the pre-intervention outcome series, while retaining a
sum-to-one constraint. This second step can produce negative donor weights.
When that occurs, weights are extrapolative coefficients and should not be
described as donor shares.

The useful checks are:

1. Whether observed and synthetic outcomes fit well before treatment.
2. Whether weights and effects remain reasonably stable across defensible
   donor pools, outcome definitions, and model settings.
3. Whether one donor receives nearly all weight or the augmented fit uses
   extreme negative weights. Either pattern merits explanation.

## 5. Examine alternative treatment start dates

The assumed treatment start determines which observations calibrate the
weights and which observations are considered post-treatment. To run the
included sensitivity analysis:

    python3 code/treatment_start_sensitivity.py --output results/treatment_start_sensitivity

This refits the complete model for five assumed dates around the true simulated
date. It creates:

    treatment_start_sensitivity.csv  Effect and fit diagnostics for each date
    treatment_start_weights.csv      Re-estimated donor weights for each date
    effect_by_treatment_start.png    Estimated effect by assumed start date

Moving the assumed date earlier leaves fewer observations to calibrate the
weights and adds untreated observations to the post-treatment period. Moving
it later increases the fitting period but can contaminate that period with
already treated observations. The synthetic series, donor weights,
pre-intervention RMSE, post-intervention effect, and placebo comparisons can
therefore all change.

Candidate dates should be chosen from substantive knowledge of implementation,
biological timing, and data collection, not from the date that gives the most
favourable estimate. The script is a sensitivity analysis, not a procedure for
selecting an intervention date.

## 6. Read the code in the simplest order

1. Read code/example_ascm.py. It creates the simulation, defines the model,
   fits it, and saves results.
2. Read code/synthetic_data.py. It defines the simulated donors, treated
   series, and known post-treatment effect.
3. Read code/ascm_reusable.py. It prepares the panel, calibrates weights,
   constructs the synthetic series, and calculates placebos and sensitivities.
4. Read code/treatment_start_sensitivity.py. It shows how the same model is
   re-estimated under alternate assumed treatment dates.

docs/code-walkthrough.md provides a more detailed map of the functions and
the changes made to prepare this public demonstration.

## 7. Use the estimator with authorised data

Do not add restricted records to this repository. In an authorised
environment, data should have one row per time and unit, plus an outcome
column. Create an SCMConfig with the actual column names and pass the data to
fit_scm.

Before interpreting an analysis with observed data, document the donor pool,
intervention date, excluded periods, handling of missing outcomes,
covariates, and sensitivity analyses. The software can implement those
decisions but cannot justify them.
