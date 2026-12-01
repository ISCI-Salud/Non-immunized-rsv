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

## Discrete and continuous variables

The variable role, rather than how a number happens to be stored in the CSV,
determines the matching rule.

| Role | Variables in the published specification | Matching rule |
| --- | --- | --- |
| Exact, discrete | Sex, region, birth month, birth year, maternal education, and rurality | A case is eligible only for controls with the identical value on every exact variable. Birth month and rurality are numbers in the input, but they are still exact discrete variables. |
| Distance, numeric | Gestational age and ISO week of birth | Values are compared by nearest-neighbour distance, not required to be identical. |

The input contract permits a numeric field to be declared exact, but this
should be reserved for genuine discrete codes. Using a raw continuous
measurement as an exact variable would usually create nearly empty strata and
leave many cases unmatched.

For every distance variable j, the code centres and scales the pooled
case-control values before matching:

    z_ij = (x_ij - pooled_mean_j) / pooled_SD_j
    distance(case, control) = sqrt(sum_j [weight_j * (z_case,j - z_control,j)]^2)

The published specification uses equal weights. A custom larger weight makes
that variable matter more in the Euclidean distance; because it is inside the
square, doubling a weight gives that coordinate four times the squared
contribution. This is a design choice that should be specified before looking
at outcomes.

## Caliper: the acceptable distance

The caliper is not learned from the data. It is the maximum allowed
standardised Euclidean distance for each case-control pair: candidates with a
distance greater than the declared caliper are rejected. A case is retained
only if at least four eligible controls remain after exact matching, the
caliper, and the no-replacement rule.

PAPER_SPEC fixes the caliper at 10. In the published matching run, the
reported maximum pairwise distance was 8.13, so this constraint did not alter
the selected sets. In another cohort or a sensitivity analysis, a smaller
caliper is stricter and will usually improve proximity at the cost of leaving
more cases unmatched. Choose the threshold from a pre-specified clinical and
methodological rationale, then report retention, pair distances, balance, and
unmatched-case reasons. Do not choose it by searching for a preferred outcome
effect.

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
    input_schema.csv           Accepted type, range, and category values for every field
    matching_summary.json      Design, counts, and integrity checks
    matching_report.json       Machine-readable report overview
    matching_report.txt        Readable retention, distance, and balance summary
    matching_variable_summary.csv  Before/after SMDs, means, and variation by variable
    matching_category_distribution.csv  Before/after counts and proportions by discrete level
    matching_unmatched_reasons.csv  Matching losses by recorded reason
    matching_set_distances.csv  Within-set nearest-neighbour distance summaries

The JSON records whether every set has the fixed 1:4 ratio, whether any
control was reused, and whether an exact-matching variable differs within a
set. The demonstration reports balance improvement, but it intentionally does
not fit an outcome or effectiveness model.

## Matching report

The matching_report function provides the same diagnostics to an analysis
script. It records how many cases were retained, why any were not retained,
how often controls were used, the distribution of accepted distances, and the
before/after variation for each declared covariate. Numeric variables receive
means, standard deviations, mean differences, and absolute SMDs. Exact and
categorical variables additionally receive counts, proportions, and absolute
proportion differences at each level.

    report = matching_report(cases, controls, result, PAPER_VARIABLES)
    print(report.summary())
    save_matching_report(report, "results/matching_diagnostics")

The report describes covariate balance, not balance on unmeasured factors and
not treatment effectiveness. Its 0.1 SMD count is a descriptive reference,
not an automatic pass/fail threshold.

## Critical code paths

| Question | Function or file | What to inspect |
| --- | --- | --- |
| Which variables define the design? | PAPER_SPEC in code/nirsevimab_matching.py | Exact variables, distance variables, 1:4 ratio, caliper, seed, and case order. |
| Are data suitable for matching? | _validate_inputs | Identifier uniqueness, numeric finite distance variables, and required columns. |
| How are distance variables scaled? | _standardised_distance_matrices | Pooled standardisation and optional distance-variable weights. |
| How are controls chosen? | _select_controls | Euclidean distance, caliper, no replacement, fixed ratio, and ties. |
| How are matched rows stored? | _assemble_matched | Set identifier, role, set order, and distance to the case. |
| Is balance acceptable? | balance_table | Absolute standardised mean differences before and after matching. |
| How did the design perform? | matching_report and save_matching_report | Retention, losses, distance summaries, and variation by variable. |

## Design choices that require substantive justification

The exact variables, nearest-neighbour variables, 1:4 ratio, caliper, case
order, and treatment of missing values should be determined before outcomes
are examined. A narrow caliper or strict exact strata can improve similarity
but leave more cases unmatched. The matching report and unmatched_cases.csv
should therefore be reported and compared with matched cases in a complete
analysis.

## Input contract and value formats

PAPER_VARIABLES is the machine-readable input contract. Pass it to
prepare_matching_frames before matching; the function returns cleaned case and
control frames or stops with a column-specific error. matching_input_guide
returns the same contract as a table and the public demonstration writes it to
input_schema.csv.

For the published cohort CSV, immunised is the group field: enter 0 for
non-immunised cases and 1 for immunised controls. The command-line interface
splits this column before matching.

Integer fields may be supplied as whole numbers or numeric CSV strings, such
as 38 for gestational_age_weeks. Real fields may use finite decimal values
with a dot, such as 38.5. Category labels are not normalised: female, Female,
and female with trailing space are different values. For the published schema,
sex must be female or male, maternal_education_3cat must be G1, G2, or G3,
and rural_municipality must be 0 or 1. Region labels must use one consistent
coding system; missing residence must be recoded to UNKNOWN before matching.

A custom design can declare its own fields in one place:

    variables = (
        VariableSpec("child_id", role="identifier", kind="category"),
        VariableSpec("exposure", role="group", kind="integer", minimum=0, maximum=1),
        VariableSpec("age", role="distance", kind="real", minimum=0),
        VariableSpec("region", role="exact", kind="category"),
    )
    cases, controls = prepare_matching_frames(cases, controls, variables)

## Edge-case simulations

The matching test module uses small synthetic cohorts to exercise cases that
are easy to miss in a large production dataset. Run it with:

    python3 -m pytest tests/test_nirsevimab_matching.py

The scenarios cover numeric CSV strings that can be safely converted, decimal
values supplied for integer fields, non-finite values, unsupported category
labels, missing exact-match values, an insufficient exact stratum, and seeded
ties. They also verify the fixed 1:4 ratio, exact matching, no control reuse,
and balance improvement in the simulated cohort.
