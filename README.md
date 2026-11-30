# Synthetic-control methods with simulated data

This repository documents a constrained augmented synthetic-control workflow
without distributing confidential study data. It provides a transparent
implementation, a deterministic simulated panel, and automated checks of the
computational pathway.

The repository is a methodological companion to the study. It is not a
reproduction of its estimates, and the simulated observations are not
anonymised, resampled, or otherwise derived from participant-level records.

## What the example does

The demonstration creates four donor time series with shared seasonal and
secular structure. Before an intervention, the treated series is constructed
as a noisy convex combination of those donors. After the intervention, the
treated outcome is shifted by a known amount. The analysis estimates the
counterfactual, reports the estimated effect alongside the known simulated
effect, and runs in-time placebo analyses.

This design makes it possible to inspect whether the implementation behaves as
expected while avoiding any disclosure of restricted data.

## Quick start

The code was tested with Python 3.12.7. From the repository root:

    python3 -m venv .venv
    source .venv/bin/activate
    python3 -m pip install -r requirements.txt
    python3 code/example_ascm.py --output results/synthetic_example

The command writes the fitted series, donor weights, model configuration,
in-time placebo results, simulation truth, and a figure to the selected
output directory. The output directory is ignored by Git because every file
can be regenerated.

Run the automated checks with:

    python3 -m pytest

## Repository layout

    code/ascm_reusable.py    Estimation, diagnostics, plotting, and result export
    code/synthetic_data.py   Deterministic simulated panel with a known effect
    code/example_ascm.py     End-to-end analysis script
    code/treatment_start_sensitivity.py  Alternative treatment-date sensitivity
    tests/                   Automated checks of the synthetic workflow
    docs/methods.md          Estimand, optimisation, assumptions, and limitations
    docs/tutorial.md         Step-by-step tutorial
    docs/code-walkthrough.md Guided reading and change log
    docs/data-availability-statement.md  Draft text for the manuscript

## Input data for a different application

The estimator accepts long-format data: one row for each time-by-unit
observation, with columns for time, unit identifier, and outcome. Optional
covariates can be incorporated through FeatureSpec. All units used in a fit
must share the same observation times. By default, missing outcomes stop the
analysis; treating a missing value as zero must be an explicit and defensible
choice.

All study-specific choices belong in SCMConfig: the treated unit, donor pool,
intervention date, outcome scaling, excluded periods, matching covariates, and
regularisation parameter. Result metadata save this configuration next to the
output tables.

## Scope and interpretation

The augmented estimator is the constrained, ridge-regularised weight
adjustment implemented in the accompanying study code. It begins with convex
synthetic-control weights and then refines them against pre-intervention
outcomes. It is not intended as a general replacement for other ASCM software
or estimators. The tutorial includes a treatment-date sensitivity analysis
that refits the model for alternate, prespecified start dates.

The example demonstrates a computational procedure. It does not establish
causal validity for a particular application. Credible interpretation still
depends on the donor pool, absence of important unmeasured time-varying
confounding, pre-intervention fit, outcome definition, and sensitivity
analyses. Further detail is in docs/methods.md.

## Data confidentiality

No study data are included. The recommended manuscript statement is provided
in docs/data-availability-statement.md. Before submission, replace the
repository placeholder in that statement with the archived public URL and
release version.

## Licence

This repository is released under the MIT License. Before publication, confirm
that the copyright notice in LICENSE identifies the appropriate holder.
