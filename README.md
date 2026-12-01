# Reproducible methods for the non-immunized RSV study

This repository makes two analytical components of the non-immunized RSV study
inspectable without releasing confidential health records:

1. Synthetic control estimates a population-level counterfactual time series.
2. Exact plus nearest-neighbour matching constructs the individual-level 1:4
   cohort used before the effectiveness outcome model.

Every public example generates its own simulated data from scratch. The
repository contains no study records, derived study data, or study estimates.

## Start here

The demonstrations were tested with Python 3.12.7. From the repository root:

    python3 -m venv .venv
    source .venv/bin/activate
    python3 -m pip install -r requirements.txt

Choose the workflow that matches your question:

| If you want to... | Run | First output to inspect |
| --- | --- | --- |
| See a population-level synthetic counterfactual | python3 code/example_ascm.py --output results/synthetic_example | observed_vs_synthetic.png |
| See how a 1:4 matched cohort is built and checked | python3 code/example_nirsevimab_matching.py --output results/nirsevimab_matching_example | matching_report.txt and balance_before_after.png |

Both commands are deterministic and safe to run locally. Outputs are written
under results, which is excluded from version control.

## What the demonstrations show

The synthetic-control example creates four donors and one treated series. It
programs a known post-intervention reduction, then estimates the
counterfactual without using that known value. Inspect the figure, the
pre-treatment fit diagnostics, and the donor weights before interpreting the
estimated effect.

The matching example creates a synthetic cohort, matches each retained
non-immunised child to four immunised controls, and reports covariate balance,
matching losses, and within-set distances. It does not fit the study's
stratified Cox effectiveness model.

## Read the project in 30-40 minutes

- [Synthetic-control orientation](docs/project-orientation.md): guided route
  through the simulated panel, estimator, key assumptions, and code.
- [Matching-method guide](docs/matching-method.md): exact variables, numeric
  distance variables, caliper, matching report, and input contract.
- [Tutorial](docs/tutorial.md): synthetic-control outputs and
  treatment-date sensitivity.
- [Code walkthrough](docs/code-walkthrough.md): compact map from each method
  to the implementation.
- [Methods notes](docs/methods.md): estimating equations and design limits.

## Key outputs

The synthetic-control run writes:

    observed_vs_synthetic.png  Observed and synthetic series
    weights.csv                Estimated donor coefficients
    series.csv                 Observed outcome, counterfactual, effect, and fit-period flag
    metrics.json               Fit diagnostics and full configuration
    placebo_comparison.json    Prespecified placebo-window comparison

The matching run writes:

    balance_before_after.png           Visual balance diagnostic
    matching_report.txt                Readable retention, distance, and balance summary
    matching_variable_summary.csv      Before/after variation and SMD by variable
    matching_category_distribution.csv Before/after proportions by discrete level
    matching_unmatched_reasons.csv     Reasons a case was not retained

The method guides describe all generated files and how to interpret them.

## Important design notes

Synthetic-control weights are estimated from the pre-intervention fit. Under
the augmented estimator, weights can be negative and should then be read as
extrapolative coefficients rather than donor shares. The treatment date, donor
pool, and sensitivity analyses require substantive justification; the code
does not choose them.

For matching, exact variables must agree exactly. Numeric distance variables
are standardised and compared using Euclidean distance. The caliper is a
pre-specified maximum distance, not a value learned from outcomes. See the
[matching guide](docs/matching-method.md) for the published specification and
its limits.

## Verify the repository

    python3 -m pytest

The tests cover the simulated synthetic-control workflow, matching integrity,
input validation, diagnostics, and regression cases.

## Data and licence

The proposed [data-availability statement](docs/data-availability-statement.md)
explains the absence of confidential data and must be completed with the
archived release URL and DOI before manuscript submission.

Code is released under the [MIT License](LICENSE). Confirm that ISCI-Health is
the appropriate copyright holder before publication.
