# Code walkthrough

Start with code/example_ascm.py to see how the simulated data, model, and
outputs fit together:

    main
      -> generate_synthetic_panel
      -> SCMConfig
      -> fit_scm
      -> save_result and plot_scm
      -> placebo_in_time

## The analysis script

code/example_ascm.py defines a single model configuration:

    method="ascm"                     Constrained augmented fit
    ridge_lambda=1.0                  Strength of the SCM-weight penalty
    outcome_scale="none"              Original outcome units
    nonnegative_pre_synthetic=True    Non-negative fitted series before treatment
    donor_units=...                   Donor pool

The script fits the model once at the simulated treatment date. It then uses
three disjoint pre-treatment windows with the same 30-week horizon as the
observed post-treatment period. The saved placebo_comparison.json describes
the window count, horizon, p-value resolution, and descriptive interpretation.

## Simulated panel

code/synthetic_data.py creates a weekly panel with four donors and one treated
unit. The treated unit follows a noisy weighted donor combination before
treatment. After treatment, intervention_effect shifts its observed outcome.
The fixed random seed makes this panel reproducible.

## Reusable estimator

code/ascm_reusable.py contains the estimation steps.

1. _prepare checks columns, dates, and duplicate time-by-unit rows.
2. _outcome_panel selects the treated unit and requested donors before
   constructing the calendar. It rejects missing and non-finite outcomes and
   names the affected unit and date.
3. _matching_matrix combines pre-treatment outcomes and optional covariates.
4. _optimize_weights fits the convex SCM weights and, when requested, the
   constrained ridge-regularised adjustment.
5. fit_scm returns the observed and synthetic series, effect, weights, and
   diagnostics. is_fit_period marks the exact calibration observations.
6. placebo_in_time refits the model at each placebo date.
7. treatment_start_sensitivity refits the model at alternate assumed dates.
8. save_result writes series, weights, diagnostics, and configuration.

## Weight calibration

The SCM optimisation chooses non-negative weights that sum to one and minimise
the discrepancy between the treated unit and weighted donors before treatment.
The ASCM step uses the same sum-to-one constraint but minimises pre-treatment
outcome error plus a penalty for departing from the SCM weights.

In the implemented objective, the outcome-error term is divided by
ridge_lambda. Increasing ridge_lambda therefore reduces the relative weight
on fitting pre-treatment outcomes and keeps the augmented weights closer to
the initial SCM weights. Decreasing it emphasises pre-treatment outcome fit
and can move weights further from SCM, including into negative values.

## Treatment-date sensitivity

code/treatment_start_sensitivity.py runs the same configuration at a short
set of alternate dates. It is intended to assess prespecified uncertainty
about when an intervention could have begun. It is not a procedure for
choosing the date that produces the preferred effect.

## Matched-cohort construction

code/nirsevimab_matching.py implements the individual-level matching
component. Its critical functions are _validate_inputs,
_standardised_distance_matrices, _select_controls, and matching_report.
PAPER_SPEC records the published 1:4 design and sorts cases by ascending
identifier before greedy matching. code/example_nirsevimab_matching.py runs a
simulated cohort, exports the matched sets and matching report, and checks the
fixed ratio, exact strata, and non-reuse of controls. matching_report records
retention, reasons for unsuccessful matches, within-set distances, and
before/after covariate variation. See docs/matching-method.md for the design
and limitations.
