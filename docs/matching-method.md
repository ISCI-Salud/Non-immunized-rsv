# Matched-cohort construction for the nirsevimab effectiveness analysis

This component constructs the matched cohort used for the individual
effectiveness analysis. It is separate from the population-level synthetic
control analysis: synthetic control estimates a counterfactual time series,
whereas matching creates comparable groups of children before an outcome model
is fitted.

## What the matching algorithm does

In the study design, children not immunised during the 2024 campaign are
called cases and children immunised during that campaign are called controls.
Each matched case receives exactly four controls. The implementation follows
five steps.

1. Cases are first restricted to controls with exactly the same sex, region,
   birth month, birth year, maternal-education category, and rurality
   indicator.
2. Gestational age and ISO week of birth are standardised using the pooled
   case-control distribution.
3. Within each exact-matching stratum, the algorithm calculates Euclidean
   distances on those standardised variables.
4. It selects the four nearest eligible controls, subject to the caliper and
   no replacement. A case with fewer than four eligible controls is left
   unmatched.
5. Ties are resolved with a seeded random generator. The published
   specification processes cases in ascending pseudonymised identifier, which
   is now enforced by PAPER_SPEC.

The algorithm is greedy: when matching is without replacement, controls used
by an earlier case are unavailable to later cases. Case order, control order,
and the tie-breaking seed are therefore part of the reproducible
specification.

## What it does not do

The matching code does not estimate nirsevimab effectiveness. It produces the
matched sets and covariate-balance diagnostics. The study's subsequent
stratified Cox model, outcome definitions, follow-up rules, and censoring
decisions are not implemented here.

Balance on the specified observed variables does not establish exchangeability
on unmeasured variables. A matched cohort should be inspected for covariate
balance, matching losses, outcome ascertainment, and any remaining sources of
confounding before an effect estimate is interpreted.

## Run the simulated demonstration

    python3 code/example_nirsevimab_matching.py --output results/nirsevimab_matching_example

The example creates a synthetic cohort, with no study records or values. It
writes:

    simulated_cohort.csv       Input data created from scratch
    matched_cohort.csv         One case and four controls per matched set
    unmatched_cases.csv        Cases not retained and their matching reason
    balance.csv                Absolute standardised mean differences before and after
    balance_before_after.png   Visual balance diagnostic
    matching_summary.json      Design, counts, and integrity checks

The JSON records whether every set has the fixed 1:4 ratio, whether any
control was reused, and whether an exact-matching variable differs within a
set. The demonstration reports balance improvement, but it intentionally does
not fit an outcome or effectiveness model.

## Critical code paths

| Question | Function or file | What to inspect |
| --- | --- | --- |
| Which variables define the design? | PAPER_SPEC in code/nirsevimab_matching.py | Exact variables, distance variables, 1:4 ratio, caliper, seed, and case order. |
| Are data suitable for matching? | _validate_inputs | Identifier uniqueness, numeric finite distance variables, and required columns. |
| How are distance variables scaled? | _standardised_distance_matrices | Pooled standardisation and optional distance-variable weights. |
| How are controls chosen? | _select_controls | Euclidean distance, caliper, no replacement, fixed ratio, and ties. |
| How are matched rows stored? | _assemble_matched | Set identifier, role, set order, and distance to the case. |
| Is balance acceptable? | balance_table | Absolute standardised mean differences before and after matching. |

## Design choices that require substantive justification

The exact variables, nearest-neighbour variables, 1:4 ratio, caliper, case
order, and treatment of missing values should be determined before outcomes
are examined. A narrow caliper or strict exact strata can improve similarity
but leave more cases unmatched. The unmatched_cases.csv output should therefore
be reported and compared with matched cases in a complete analysis.
