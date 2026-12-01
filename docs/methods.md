# Methodological notes

## Purpose

This repository makes two computational components of the study inspectable
without exposing confidential records: population-level synthetic control and
individual-level matched-cohort construction. It provides a constrained
augmented synthetic-control implementation and simulated examples for both
components.

The simulated analysis is deliberately illustrative. It should not be read as
a reconstruction of the study dataset or as evidence that the empirical
results would be recovered from any other donor pool.

## Matched-cohort component

The individual-effectiveness workflow constructs fixed 1:4 matched sets with
exact strata and nearest-neighbour distance matching. It is documented in
[matching-method.md](matching-method.md). That component creates the cohort
and evaluates covariate balance; it does not include the stratified Cox model
used for the study outcome analysis.

## Data structure and estimand

The analysis expects a balanced panel with one treated unit and one or more
donor units. Let Y_1t be the observed outcome for the treated unit and let
Y_0t denote the vector of donor outcomes. The synthetic counterfactual at time
t is Y_0t multiplied by a vector of donor weights. The reported effect is:

    observed outcome - synthetic outcome

With this convention, a negative effect represents an outcome lower than its
estimated counterfactual. Whether that quantity has a causal interpretation
depends on the usual synthetic-control design assumptions and on the quality
of the pre-intervention fit.

## Estimation

The first step estimates conventional convex synthetic-control weights. Given
matching features X_1 for the treated unit and X_0 for the donors, the weights
minimise the squared discrepancy between X_1 and X_0 times w, subject to
weights summing to one and each weight lying between zero and one.

The augmented step then estimates adjusted weights by minimising:

    ||Y_1,pre - Y_0,pre w||^2 / (2 lambda) + ||w - w_SCM||^2 / 2

The adjusted weights sum to one. Optionally, the fitted synthetic outcome is
also constrained to be non-negative in every pre-intervention period. That
restriction was present in the source analysis and may be sensible for
non-negative count-like outcomes, but it is not a universal modelling
requirement. Augmented weights can be negative.

The pre-treatment outcome-error term is divided by lambda. A larger
ridge_lambda therefore gives relatively more weight to remaining close to the
convex SCM weights; a smaller value prioritises pre-treatment outcome fit and
can move the augmented weights further from SCM. The parameter is a design
choice and should be prespecified or examined in sensitivity analyses.

This formulation is a constrained, ridge-regularised weight adjustment. It is
related to, but is not asserted to reproduce, every estimator described as
augmented synthetic control in the literature. In particular, users seeking a
different ASCM estimator should use software designed for that estimator and
should not assume numerical equivalence.

## Weights and calibration

The donor weights are estimated from the pre-intervention fit; they are not
entered by the user. Under SCM, they are non-negative and sum to one, so they
can be read as contributions to the synthetic outcome. Under the augmented
fit, the sum-to-one condition remains, but ridge adjustment can yield negative
weights. In that case the weights are extrapolative coefficients and should
not be interpreted as donor shares.

Weight inspection is a diagnostic rather than a conclusion. A convincing
analysis should show good pre-intervention fit and should examine whether the
effect is robust to reasonable changes in the donor pool and other
prespecified design choices. Very concentrated or highly negative weights
need substantive explanation.

## Matching information

Pre-intervention outcomes are included in the matching matrix by default.
Optional covariates can be summarised by period groups and included as
additional matching rows. Periods known to be unsuitable for fitting can be
excluded explicitly.

The code supports two outcome scaling options. Raw-scale analysis is the
default recommended choice for transparent interpretation. The min-max option
reproduces the scaling convention of the source analysis: each unit is scaled
using its fitting-period minimum and range, while the final synthetic series
is returned to the treated unit's scale. This is not equivalent to averaging
donor outcomes in their original units and should be used only when that
convention is substantively intended.

## Diagnostics and falsification

For every fit, the code reports fit_rmse for the observations used to
calibrate the weights, pre_rmse for the complete pre-intervention period, and
post_rmse. post_fit_rmse_ratio uses fit_rmse as its denominator; the separate
post_pre_rmse_ratio uses pre_rmse. The returned series has an is_fit_period
flag so that a reader can identify which observations enter each diagnostic.
The code also saves donor weights and the full configuration used for the fit.

In-time placebo analyses refit the model using observations before each
placebo date and evaluate a prespecified placebo window. The resulting
distribution can be used for empirical lower-tail, upper-tail, or two-sided
comparisons. These quantities are randomisation-style diagnostics; they are
not model-based confidence intervals and do not by themselves resolve design
limitations.

### Excluded pre-treatment shocks

A known pre-treatment disruption can be excluded from weight calibration, but
it should remain visible in the reported full pre-intervention diagnostic. The
test suite includes a simulated 100-unit shock to demonstrate this distinction:
fit_rmse reflects the calibrated periods, whereas pre_rmse reveals the shock.
An exclusion must be justified before results are examined; this feature is not
a way to remove inconvenient observations.

## Sensitivity to treatment start

The treatment start partitions observations into the data used to calibrate
weights and the data used to estimate effects. Changing that date necessarily
changes the fitted weights, synthetic series, diagnostics, post-treatment
effect, and placebo comparisons.

The repository includes treatment_start_sensitivity for a short list of
candidate dates. Earlier dates reduce the calibration period and can label
untreated observations as post-treatment. Later dates increase the calibration
period but can incorporate already affected observations into the fit. The
candidate dates should therefore be determined from substantive knowledge and
reported as a sensitivity analysis, not selected after inspecting results.

## Simulated verification

The example fixes the random seed, so the same input panel and output are
generated on every run in the tested software environment. The treated unit
has a known average post-intervention shift. The script records that known
quantity and the estimated average effect in simulation_truth.json. The test
suite checks that the estimator recovers an effect close to the known shift,
that the weights satisfy their equality constraint, and that exported metadata
can be parsed as ordinary JSON.

## References

Abadie A, Diamond A, Hainmueller J. Synthetic control methods for comparative
case studies: Estimating the effect of California's tobacco control program.
Journal of the American Statistical Association. 2010;105:493-505.

Ben-Michael E, Feller A, Rothstein J. The augmented synthetic control method.
Journal of the American Statistical Association. 2021;116:1789-1803.
