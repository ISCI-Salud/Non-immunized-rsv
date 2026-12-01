# A 30-40 minute orientation to the project

This guide is for a reader who wants to understand the project well enough to
review the model, reproduce the demonstration, and identify the decisions that
would matter in an analysis with authorised data.

It covers the population-level synthetic-control component. For the
individual-level matched-cohort component, use the separate
[matching-method guide](matching-method.md) after this route. It explains the
exact variables, numeric distance variables, caliper, and matching report
used before the effectiveness outcome model.

## What this project does

The project estimates a counterfactual for one treated unit from a weighted
combination of untreated donor units. The demonstration is weekly and fully
simulated:

    Four donor series + one treated series
    Pre-treatment period: treated series follows the donors closely
    Post-treatment period: treated outcome is lowered by 2.5 units

The model does not know the simulated effect. It uses the pre-treatment
relationship to construct a synthetic counterfactual. The estimated effect is:

    observed outcome - synthetic outcome

Negative values therefore indicate a reduction relative to the
counterfactual. The example is a computational check, not a reproduction of
the confidential study estimates.

## The 30-40 minute route

### Minutes 0-5: run the demonstration

From the repository root:

    python3 -m pip install -r requirements.txt
    python3 code/example_ascm.py --output results/synthetic_example

The terminal reports the known simulated effect, the estimated effect, and an
in-time placebo comparison. Open results/synthetic_example after the run.

### Minutes 5-10: inspect the result, not the code

Read these outputs in order:

1. observed_vs_synthetic.png. The two lines should align before treatment and
   separate after it.
2. simulation_truth.json. Compare the programmed -2.5 effect with the
   estimate.
3. weights.csv. These are the donor coefficients used to construct the
   synthetic series.
4. metrics.json. Check fit_rmse before interpreting post-treatment effects.
5. placebo_comparison.json. This states exactly how many placebo windows were
   used, their common horizon, and the limited resolution of the descriptive
   comparison.

### Minutes 10-20: understand the two-step estimator

The implementation has two estimators. Both begin with conventional synthetic
control (SCM). Let Y_1 be the treated outcome before treatment, Y_0 the donor
outcome matrix, X_1 the treated matching features, and X_0 the donor matching
features.

SCM selects donor weights w by minimising the discrepancy between X_1 and
X_0 w, subject to:

    sum(w) = 1
    0 <= w_j <= 1 for each donor j

The matching features include pre-treatment outcomes by default and can also
include covariates. In SCM, the weights are non-negative shares of the
synthetic outcome.

The configured example uses the constrained augmented step (ASCM). It starts
from the SCM weights, w_SCM, and solves:

    ||Y_1,pre - Y_0,pre w||^2 / (2 * ridge_lambda)
    + ||w - w_SCM||^2 / 2

subject to the weights summing to one and, by default in this project, the
pre-treatment synthetic outcome being non-negative. The first term rewards
pre-treatment outcome fit; the second prevents a large departure from SCM.

The direction of ridge_lambda is important:

    Larger ridge_lambda  -> augmented weights stay closer to SCM
    Smaller ridge_lambda -> pre-treatment outcome fit receives more emphasis

ASCM weights may be negative. If they are, they are extrapolative
coefficients, not donor shares. This implementation is the constrained
ridge-regularised method used in the supplied study code; it is not presented
as numerically identical to every package called ASCM.

### Minutes 20-30: read the critical functions

Read code/ascm_reusable.py in this order.

1. SCMConfig: the complete set of analysis choices. In an applied analysis,
   inspect treatment_start, donor_units, method, ridge_lambda,
   exclude_periods, outcome_scale, and nonnegative_pre_synthetic first.

2. _outcome_panel: the data-integrity gate. It selects the treated unit and
   requested donors before constructing the weekly calendar. It stops on
   missing outcomes unless explicitly configured otherwise, and rejects
   non-finite values while naming the affected unit and date.

3. _matching_matrix: defines what the model tries to match. Pre-treatment
   outcomes are included by default; optional FeatureSpec definitions add
   covariates.

4. _optimize_weights: the central optimisation. The first half fits SCM. The
   second half runs only when method="ascm" and performs the constrained ridge
   adjustment.

5. fit_scm: creates the synthetic series and all diagnostics. is_fit_period
   marks the observations actually used to calibrate weights. fit_rmse is
   calculated on those observations, while pre_rmse includes the complete
   pre-treatment period, including any prespecified exclusions.

6. placebo_in_time and placebo_pvalue: refit the model at placebo dates and
   perform the descriptive empirical comparison. These are diagnostics, not
   model-based confidence intervals.

### Minutes 30-40: change one assumption safely

Run:

    python3 code/treatment_start_sensitivity.py --output results/treatment_start_sensitivity

This script refits the model at five assumed treatment dates. Compare the
weights, fit diagnostics, and estimated effects in the output files. The
exercise shows why the treatment date must be grounded in substantive evidence:
an earlier date shortens calibration and can include untreated time in the
post-treatment period; a later date can calibrate on already affected data.

## Where the main decisions live

| Question | Where to look | Why it matters |
| --- | --- | --- |
| Which units define the analysis? | SCMConfig and _outcome_panel | Defines the donor pool and the time calendar. |
| What does the model match? | _matching_matrix and FeatureSpec | Determines the pre-treatment similarity target. |
| How are weights estimated? | _optimize_weights | Contains SCM constraints and the ASCM ridge objective. |
| Which observations calibrated the model? | series.csv, is_fit_period, fit_rmse | Separates calibration quality from the wider pre-period diagnostic. |
| What is the estimated effect? | fit_scm, series.csv, post_mean_effect | The project reports observed minus synthetic. |
| How is uncertainty probed? | placebo_in_time and treatment_start_sensitivity | Provides falsification and date-sensitivity diagnostics. |

## Three questions to ask before trusting an applied result

1. Does the synthetic series fit the treated unit well before treatment, using
   both fit_rmse and the complete pre-treatment diagnostic?
2. Is the donor pool scientifically defensible, and do the result and weights
   remain similar under prespecified donor and treatment-date sensitivities?
3. Could another event, data change, or outcome-definition change explain the
   divergence after treatment?

The code can calculate a counterfactual from the chosen design. It cannot
choose a credible donor pool, establish the intervention date, or remove
unmeasured time-varying confounding. Those are substantive decisions.

## Next references

Use the [tutorial](tutorial.md) for the output files, the
[methods notes](methods.md) for the full equation and diagnostics, and the
[code walkthrough](code-walkthrough.md) as a compact map of the source.
