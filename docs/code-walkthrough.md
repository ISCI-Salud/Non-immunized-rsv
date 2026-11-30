# Code walkthrough and active analysis choices

## The complete path

The clearest reading order starts in code/example_ascm.py:

    main
      -> generate_synthetic_panel
      -> SCMConfig
      -> fit_scm
      -> save_result and plot_scm
      -> placebo_in_time

The main function is the only place needed to understand a specific analysis.
It identifies the treated unit, donor units, treatment start, and estimator.
The reusable module carries out those instructions without assuming a
particular registry, geography, or outcome.

## What each module does

### code/example_ascm.py

This is the entry point for the main demonstration. parse_args selects an
output directory. main constructs the simulated data, defines SCMConfig, fits
the model, writes the results, and runs three in-time placebos.

The active choices appear together in SCMConfig:

    method="ascm"                     Enables the augmented fit
    ridge_lambda=1.0                  Sets the ridge penalty
    outcome_scale="none"              Keeps original outcome units
    nonnegative_pre_synthetic=True    Requires non-negative pre-treatment predictions
    donor_units=...                   Defines the donor pool

Changing any of these options changes the analysis and should be recorded for
an analysis with observed data.

### code/synthetic_data.py

generate_synthetic_panel builds the demonstration. It first generates four
donor series with shared seasonality, a secular trend, and noise. It then
forms the treated unit's counterfactual as a weighted donor combination.
Beginning at treatment_start, it applies intervention_effect to the treated
outcome.

The negative effect is purely illustrative: it represents a reduction in an
outcome and is not a study estimate. A fixed seed makes the example
deterministic.

### code/ascm_reusable.py

This is the methodological module.

1. _prepare validates columns, parses dates, and rejects duplicate
   time-by-unit rows.
2. _outcome_panel creates the time-by-unit matrix and stops if unauthorised
   missing outcomes are present.
3. _matching_matrix gathers pre-treatment outcomes and optional covariates.
4. _optimize_weights computes convex SCM weights and, for ASCM, the
   constrained ridge adjustment.
5. fit_scm constructs the synthetic series, effect, and diagnostics.
6. treatment_start_sensitivity refits the full model for every supplied
   assumed treatment start.
7. placebo_in_time refits the model before each placebo date.
8. save_result writes outputs and the exact configuration to JSON.

### code/treatment_start_sensitivity.py

This script applies treatment_start_sensitivity to five dates around the true
simulated date. It writes a summary table, donor weights for each assumed
date, and a figure of estimated effect against assumed treatment start.

In a real application, replace the simulated candidate dates with a short,
substantively justified set of plausible dates. Do not use this procedure to
search for a preferred result.

## Changes made to the code received

| Area | Change | Reason |
| --- | --- | --- |
| Terminology and comments | Clarified that the implemented ASCM is a constrained ridge-regularised extension, not a claim of numerical equivalence with every ASCM package. | Avoid an overly broad methodological claim. |
| Outcome scale | Set outcome_scale="none" as the default. The minmax option remains available to reproduce the source convention. | Original units are easier to inspect and interpret. |
| Result metadata | save_result now stores SCMConfig with the weights, series, and diagnostics. | A result can be traced to its exact settings. |
| Simulated data | Added synthetic_data.py with a fixed seed and known treatment effect. | Demonstrate the method without disclosing data or study estimates. |
| Main script | Added a command-line output option, effect comparison, placebos, and a figure. | Provide one visible, reproducible workflow. |
| Treatment date sensitivity | Added treatment_start_sensitivity and an executable sensitivity script. | Show directly how alternative dates recalibrate weights and change estimates. |
| Tests | Added automated tests in tests/. | Detect changes that break constraints, exports, effect recovery, or date sensitivity. |
| Documentation | Added README, tutorial, methods guide, code walkthrough, and a data-availability draft. | Support methodological review by readers new to the code. |

## What was not changed

The central calculation was retained: an initial convex SCM fit followed, for
ASCM, by a penalised adjustment based on pre-treatment outcomes. No external
estimation package was introduced, and the code was not altered to reproduce
the confidential study estimates. No restricted data, identifiers, local
paths, or jurisdiction-specific rules were added.

## Recommended modification order

Change the configuration before changing the optimisation code. If the
estimator itself must change, document the equation, add a test expressing the
expected behaviour, and retain a comparison against the current version. This
sequence makes analytical changes visible rather than burying them in software
changes.
