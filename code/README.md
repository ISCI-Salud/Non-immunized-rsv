# Code guide

Start with example_ascm.py to see the population-level synthetic-control
workflow, or example_nirsevimab_matching.py for the individual matched-cohort
workflow. The directory contains six main files:

    ascm_reusable.py    Estimation and export functions
    synthetic_data.py   Construction of the simulated demonstration panel
    example_ascm.py     A complete analysis that calls the two modules
    treatment_start_sensitivity.py  Refit across assumed treatment dates
    nirsevimab_matching.py  Exact and nearest-neighbour 1:k matching
    example_nirsevimab_matching.py  Simulated matching cohort and balance diagnostics

## Main interface

SCMConfig defines a single analysis: input columns, treated unit, intervention
date, donor pool, estimator, scaling, and any periods excluded from fitting.
FeatureSpec adds optional covariates to the matching matrix. fit_scm returns a
SCMResult containing the observed and synthetic series, donor weights,
diagnostics, and optimisation details.

The input data must be in long format, with one row per time and unit. Each
unit used in the model must be observed at every analysis time. This strict
requirement avoids silently changing the donor composition across periods.

## Estimator choices

Set method to scm for conventional convex synthetic control. Set it to ascm
for the constrained, ridge-regularised augmentation described in
docs/methods.md. The augmented fit begins from the convex SCM weights and may
assign negative donor weights. Both estimators require weights to sum to one.

Use outcome_scale="none" for an analysis in the original outcome units. The
minmax option exists to reproduce the scaling convention in the source
analysis and is documented in the methodological notes.

The default missing_outcome="error" is intentional. missing_outcome="zero"
should be used only when absence of a record genuinely denotes a zero outcome.

## Outputs

save_result writes:

    series.csv       Observed outcome, synthetic outcome, and estimated effect
    weights.csv      Donor weights
    metrics.json     Diagnostics, optimisation information, and SCMConfig

The example also writes its known simulation truth, in-time placebo summaries,
placebo time series, and a figure. These are generated products and should not
be committed to the repository.

treatment_start_sensitivity.py refits the same configuration at several
assumed treatment dates. Its summary table shows how each date changes the
number of pre- and post-treatment periods, fit diagnostics, estimated effects,
and donor weights.

## Interpretation

The software computes a synthetic-control comparison; it does not choose a
donor pool, define the intervention, or establish causal identification.
Those decisions require substantive knowledge and should be documented before
examining the post-intervention results.
