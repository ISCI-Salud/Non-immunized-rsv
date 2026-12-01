"""Exact plus nearest-neighbour 1:k matching without replacement.

This module implements the matching algorithm used to build the matched cohort of

    "Healthcare Impacts and Effectiveness of a National Universal Nirsevimab Strategy against RSV in
    Children Aged 1 to under 5 years: a Counterfactual and Cohort Analysis" (The Lancet Infectious Diseases).

In that analysis, each child who was not immunised with nirsevimab during the 2024 campaign (a *case*) was matched to
exactly four children who were immunised (*controls*), and RSV-associated outcomes during the 2025 season were then
compared with Cox models stratified on matched set. The code is generic: any two groups and any covariates can be
used, so it can be reused for other matched-cohort or case-control designs.

Algorithm
---------
1. Standardisation. Each distance variable is centred and scaled to unit variance using the pooled distribution of
   cases and controls (population standard deviation), so that no variable dominates the distance because of its
   units. Optional per-variable weights then multiply the standardised values.
2. Exact matching. Cases and controls are grouped into strata defined by the exact-matching variables. A case can be
   matched only to controls of its own stratum; a missing value in any exact-matching variable never matches.
3. Nearest-neighbour selection (greedy). Cases are processed one at a time in the configured case order. For each
   case, every control of its stratum is ranked by its Euclidean distance to the case in the
   standardised space. Controls farther than the caliper, and (without replacement) controls already used by an
   earlier case, are discarded.
4. Fixed ratio. A case is matched only if at least ``k`` controls remain; it then receives exactly ``k`` controls (the
   ``k`` nearest) and is otherwise left unmatched ("all or none": every matched set has one case and ``k`` controls).
5. Ties. Controls at the same distance from the case (equal within ``numpy.isclose``) form a tie group. Tie groups are
   taken whole, nearest first; when a tie group is larger than the number of places left, the required number of
   controls is drawn from it at random with a seeded generator (``numpy.random.default_rng(seed)``), shared by all
   cases.
6. Matched sets. Each case and its ``k`` controls form a matched set, identified by the case's identifier.

Specification used in the paper (``PAPER_SPEC``)
------------------------------------------------
* Cases: children not immunised in the 2024 campaign. Controls: children immunised in the 2024 campaign.
* Ratio 1:4 (``n_controls=4``), without replacement.
* Exact matching on sex, region of residence, calendar month of birth, calendar year of birth, maternal education
  (three categories) and municipal rurality.
* Nearest-neighbour matching on gestational age (completed weeks) and ISO calendar week of birth, standardised on the
  pooled cohort, with equal weights.
* Caliper: 10 units of Euclidean distance in the standardised space. It did not change any matched set: the paper's
  sets are identical with no caliper (median case-control distance 0, 99th percentile 1.74, maximum 8.13).
* Random seed 123 (the appendix reports seeds 7 and 99 as a sensitivity analysis).
* Case order: ascending pseudonymised identifier, which is unrelated to any covariate.

Variable definitions in the paper (column name used by ``PAPER_SPEC`` <- source field of the national registries):

==============================  ==============  =============================================================
Column                          Registry field  Definition
==============================  ==============  =============================================================
``gestational_age_weeks``       SEMANAS         Gestational age at birth, completed weeks (24-42)
``iso_week_of_birth``           FECHA_NAC       ISO 8601 calendar week of the date of birth (1-53)
``sex``                         SEXO            Sex recorded at birth (male / female)
``region``                      region          Region of residence (16 regions; missing coded as its own
                                                category, "UNKNOWN")
``birth_month``                 FECHA_NAC       Calendar month of birth
``birth_year``                  FECHA_NAC       Calendar year of birth
``maternal_education_3cat``     INS_N_M         Maternal education: codes 0-1 -> "G1", code 2 -> "G2", any other
                                                code or missing -> "G3"
``rural_municipality``          COMUNA          1 if more than 50% of the municipality's population is rural,
                                                else 0 (missing -> 0)
==============================  ==============  =============================================================

Reproducibility
---------------
For a given input table, specification and seed, the output is deterministic. Ties are common when the distance
variables are integers, as in the paper, so the matched sets depend on (i) the configured case order, (ii) the seed
and (iii) the order in which controls are supplied to scikit-learn. PAPER_SPEC sorts cases by ascending
pseudonymised identifier. The core uses StandardScaler and NearestNeighbors exactly as the original analysis did
(all neighbours of the stratum are requested, so scikit-learn uses its brute-force search).

The individual-level data of the paper are not public (national registries of the Chilean Ministry of Health); the
built-in demonstration therefore runs on a simulated cohort.

Requirements
------------
Python >= 3.9, numpy, pandas, scikit-learn.

Usage
-----
Python::

    import pandas as pd
    from nirsevimab_matching import PAPER_SPEC, match_cases_to_controls, balance_table

    cohort = pd.read_csv("cohort.csv")                      # one row per child
    cases = cohort[cohort["immunised"] == 0]
    controls = cohort[cohort["immunised"] == 1]
    result = match_cases_to_controls(cases, controls, PAPER_SPEC, id_col="child_id")
    print(result.summary())
    result.matched.to_csv("matched_cohort.csv", index=False)  # one row per matched child, with its set_id

Command line::

    python nirsevimab_matching.py demo
    python nirsevimab_matching.py match cohort.csv matched_cohort.csv --id-col child_id \\
        --group-col immunised --case-value 0 --paper-spec
    python nirsevimab_matching.py match cohort.csv matched_cohort.csv --id-col child_id \\
        --group-col immunised --case-value 0 --distance-vars ga_weeks birth_week \\
        --exact-vars sex region --ratio 2 --caliper 0.5 --seed 1
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, Hashable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

__all__ = [
    "MatchingSpec",
    "MatchingResult",
    "MatchingReport",
    "VariableSpec",
    "PAPER_SPEC",
    "PAPER_VARIABLES",
    "match_cases_to_controls",
    "matching_report",
    "save_matching_report",
    "prepare_matching_frames",
    "matching_input_guide",
    "standardised_mean_difference",
    "balance_table",
    "simulate_cohort",
]
__version__ = "1.0.0"

logger = logging.getLogger(__name__)

# Reasons recorded for cases that could not be matched.
REASON_MISSING_EXACT = "missing value in an exact-matching variable"
REASON_EMPTY_STRATUM = "no control in the exact-matching stratum"
REASON_TOO_FEW = "fewer than k available controls within the caliper"

ROLE_CASE, ROLE_CONTROL = "case", "control"


# ====================================================================================== input schema
@dataclass(frozen=True)
class VariableSpec:
    """Contract for one matching input column.

    Parameters
    ----------
    name:
        Column name in both case and control tables.
    role:
        "identifier", "group", "distance", or "exact". One identifier is
        required; the group separates cases from controls; distance variables
        define nearest-neighbour distance; exact variables define matching
        strata.
    kind:
        "integer", "real", or "category". Numeric strings are converted for
        integer and real fields. Category labels are not normalised: they must
        match the supplied categories exactly.
    categories:
        Optional permitted category labels. Omit to accept any non-missing
        label while retaining exact-match semantics.
    minimum, maximum:
        Inclusive limits for integer and real fields.
    allow_missing:
        Missing values are allowed only for exact variables. Such a case will
        be recorded as unmatched; a control with a missing exact value cannot
        enter an exact-matching stratum.
    description:
        Human-readable guidance included by matching_input_guide.
    """

    name: str
    role: str
    kind: str
    categories: Optional[Tuple[Any, ...]] = None
    minimum: Optional[float] = None
    maximum: Optional[float] = None
    allow_missing: bool = False
    description: str = ""

    def __post_init__(self) -> None:
        if self.role not in {"identifier", "group", "distance", "exact"}:
            raise ValueError("Variable role must be 'identifier', 'group', 'distance', or 'exact'.")
        if self.kind not in {"integer", "real", "category"}:
            raise ValueError("Variable kind must be 'integer', 'real', or 'category'.")
        if self.role == "distance" and self.kind == "category":
            raise ValueError("Distance variables must be integer or real.")
        if self.allow_missing and self.role != "exact":
            raise ValueError("Only exact-matching variables may allow missing values.")
        if self.categories is not None:
            object.__setattr__(self, "categories", tuple(self.categories))
            if self.kind != "category":
                raise ValueError("Permitted categories can be specified only for category variables.")
        if self.minimum is not None and self.maximum is not None and self.minimum > self.maximum:
            raise ValueError("minimum must not exceed maximum.")


# =================================================================================== specification
@dataclass(frozen=True)
class MatchingSpec:
    """Specification of a matching run.

    Attributes
    ----------
    distance_vars:
        Numeric columns used for the nearest-neighbour distance. They are standardised on the pooled cases and
        controls before the Euclidean distance is computed.
    exact_vars:
        Columns on which cases and controls must agree exactly (the matching strata). May be empty.
    n_controls:
        Number of controls per case (``k`` in a 1:k design). A case receives exactly ``k`` controls or none.
    caliper:
        Maximum Euclidean distance, in standardised units, between a case and any of its controls. ``math.inf``
        means no caliper.
    weights:
        Optional multiplicative weight per distance variable, applied after standardisation (default 1 for every
        variable). ``None`` means equal weights.
    with_replacement:
        If ``False`` (the paper's choice), each control can belong to at most one matched set.
    seed:
        Seed of the random generator used only to break ties between equidistant controls.
    case_order:
        "input" retains the supplied case order. "id_ascending" sorts cases by id_col before greedy matching.
        PAPER_SPEC uses ascending pseudonymised identifiers.
    """

    distance_vars: Tuple[str, ...]
    exact_vars: Tuple[str, ...] = ()
    n_controls: int = 1
    caliper: float = math.inf
    weights: Optional[Mapping[str, float]] = None
    with_replacement: bool = False
    seed: int = 123
    case_order: str = "input"

    def __post_init__(self) -> None:
        # Accept any sequence of names but store tuples, so that the specification is immutable and hashable.
        object.__setattr__(self, "distance_vars", tuple(self.distance_vars))
        object.__setattr__(self, "exact_vars", tuple(self.exact_vars))
        if not self.distance_vars:
            raise ValueError("At least one distance variable is required.")
        if len(set(self.distance_vars)) != len(self.distance_vars):
            raise ValueError("Distance variables must be unique.")
        if set(self.distance_vars) & set(self.exact_vars):
            raise ValueError("A variable cannot be both a distance and an exact-matching variable.")
        if not isinstance(self.n_controls, (int, np.integer)) or self.n_controls < 1:
            raise ValueError("n_controls must be a positive integer.")
        if not (self.caliper > 0):
            raise ValueError("The caliper must be positive (use math.inf for no caliper).")
        if self.case_order not in {"input", "id_ascending"}:
            raise ValueError("case_order must be 'input' or 'id_ascending'.")
        if self.weights is not None:
            unknown = set(self.weights) - set(self.distance_vars)
            if unknown:
                raise ValueError(f"Weights given for variables that are not distance variables: {sorted(unknown)}")

    @property
    def ratio(self) -> str:
        """Matching ratio as text, e.g. ``'1:4'``."""
        return f"1:{self.n_controls}"


PAPER_VARIABLES: Tuple[VariableSpec, ...] = (
    VariableSpec(
        "child_id",
        role="identifier",
        kind="category",
        description="Unique pseudonymised child identifier; one non-missing value per child.",
    ),
    VariableSpec(
        "immunised",
        role="group",
        kind="integer",
        minimum=0,
        maximum=1,
        description="Campaign group: 0 for a non-immunised case and 1 for an immunised control.",
    ),
    VariableSpec(
        "gestational_age_weeks",
        role="distance",
        kind="integer",
        minimum=24,
        maximum=42,
        description="Completed gestational weeks at birth.",
    ),
    VariableSpec(
        "iso_week_of_birth",
        role="distance",
        kind="integer",
        minimum=1,
        maximum=53,
        description="ISO 8601 calendar week of the date of birth.",
    ),
    VariableSpec(
        "sex",
        role="exact",
        kind="category",
        categories=("female", "male"),
        description="Birth sex recorded as the exact lowercase label female or male.",
    ),
    VariableSpec(
        "region",
        role="exact",
        kind="category",
        description="Stable region label; encode missing residence as UNKNOWN before matching.",
    ),
    VariableSpec(
        "birth_month",
        role="exact",
        kind="integer",
        minimum=1,
        maximum=12,
        description="Calendar month of birth, from 1 to 12.",
    ),
    VariableSpec(
        "birth_year",
        role="exact",
        kind="integer",
        description="Four-digit calendar year of birth.",
    ),
    VariableSpec(
        "maternal_education_3cat",
        role="exact",
        kind="category",
        categories=("G1", "G2", "G3"),
        description="Derived three-level maternal education category.",
    ),
    VariableSpec(
        "rural_municipality",
        role="exact",
        kind="integer",
        minimum=0,
        maximum=1,
        description="Municipality rurality indicator: 0 or 1.",
    ),
)
"""Input contract for the variables used by PAPER_SPEC."""


PAPER_SPEC = MatchingSpec(
    distance_vars=("gestational_age_weeks", "iso_week_of_birth"),
    exact_vars=("sex", "region", "birth_month", "birth_year", "maternal_education_3cat", "rural_municipality"),
    n_controls=4,
    caliper=10.0,
    weights=None,
    with_replacement=False,
    seed=123,
    case_order="id_ascending",
)
"""Specification of the published analysis (see the module docstring for the variable definitions)."""


# ========================================================================================== result
@dataclass
class MatchingResult:
    """Output of :func:`match_cases_to_controls`.

    Attributes
    ----------
    matched:
        One row per matched child: every input column plus ``set_id`` (identifier of the matched set, equal to the
        case's identifier), ``role`` (``"case"`` or ``"control"``), ``set_order`` (order in which the set was formed,
        starting at 0) and ``distance_to_case`` (standardised Euclidean distance; 0 for the case). Rows are ordered by
        set, with each case followed by its controls from nearest to farthest.
    unmatched_cases:
        One row per case that could not be matched: its identifier and the reason.
    spec:
        The specification used.
    n_cases, n_controls:
        Number of cases and controls given as input.
    id_col:
        Name of the identifier column.
    """

    matched: pd.DataFrame
    unmatched_cases: pd.DataFrame
    spec: MatchingSpec
    n_cases: int
    n_controls: int
    id_col: str = "id"

    @property
    def n_sets(self) -> int:
        """Number of matched sets (= number of matched cases)."""
        return int((self.matched["role"] == ROLE_CASE).sum())

    @property
    def n_matched_controls(self) -> int:
        """Number of control rows in the matched cohort (distinct controls when matching without replacement)."""
        return int((self.matched["role"] == ROLE_CONTROL).sum())

    def set_map(self) -> pd.DataFrame:
        """Two-column table (identifier, ``set_id``) mapping each matched child to its matched set."""
        return self.matched[[self.id_col, "set_id"]].copy()

    def summary(self) -> str:
        """Human-readable summary of the run."""
        reasons = self.unmatched_cases["reason"].value_counts()
        lines = [
            f"Matching {self.spec.ratio} {'with' if self.spec.with_replacement else 'without'} replacement, "
            f"caliper {self.spec.caliper:g}, seed {self.spec.seed}, case order {self.spec.case_order}",
            f"  input:     {self.n_cases:,} cases, {self.n_controls:,} controls",
            f"  matched:   {self.n_sets:,} sets = {self.n_sets:,} cases + {self.n_matched_controls:,} controls "
            f"({self.n_sets + self.n_matched_controls:,} children)",
            f"  unmatched: {len(self.unmatched_cases):,} cases",
        ]
        lines += [f"    - {reason}: {count:,}" for reason, count in reasons.items()]
        return "\n".join(lines)


@dataclass
class MatchingReport:
    """Audit-ready diagnostics for a completed matching run.

    The report deliberately describes cohort construction and balance only. It
    does not estimate an outcome effect or determine whether a design is
    causally adequate.

    Attributes
    ----------
    overview:
        Counts, retention, design settings, control use and pairwise-distance
        summaries.
    unmatched_reasons:
        Number and percentage of input cases not retained for each recorded
        reason.
    variable_summary:
        Before/after sample summaries and absolute standardised mean
        differences (SMDs), one row per matching covariate.
    category_distribution:
        Before/after counts and proportions for categorical and exact
        discrete variables, one row per variable level.
    set_distances:
        Minimum, mean, median and maximum control distance within every
        matched set.
    """

    overview: Dict[str, Any]
    unmatched_reasons: pd.DataFrame
    variable_summary: pd.DataFrame
    category_distribution: pd.DataFrame
    set_distances: pd.DataFrame

    def summary(self) -> str:
        """Return a concise human-readable version of the main diagnostics."""
        overview = self.overview
        lines = [
            "Matching report",
            (
                f"  retained cases: {overview['matched_cases']:,}/{overview['input_cases']:,} "
                f"({overview['case_retention']:.1%}); "
                f"matched controls: {overview['matched_controls']:,}"
            ),
            (
                f"  control use: {overview['unique_matched_controls']:,} unique controls; "
                f"{overview['reused_control_rows']:,} reused control rows"
            ),
        ]
        if overview["median_distance"] is not None:
            lines.append(
                f"  pair distance: median {overview['median_distance']:.3f}; "
                f"maximum {overview['max_distance']:.3f}"
            )
        if overview["max_abs_smd_after"] is not None:
            lines.append(
                f"  balance: maximum absolute SMD {overview['max_abs_smd_after']:.3f} "
                f"after matching ({overview['n_variables_abs_smd_after_le_0_1']}/"
                f"{overview['n_balance_variables']} variables at or below 0.1)"
            )
        return "\n".join(lines)


# ============================================================================================ core
def match_cases_to_controls(
    cases: pd.DataFrame,
    controls: pd.DataFrame,
    spec: MatchingSpec,
    id_col: str = "id",
) -> MatchingResult:
    """Match each case to exactly ``spec.n_controls`` controls (see the module docstring for the algorithm).

    Parameters
    ----------
    cases, controls:
        One row per individual. Both must contain ``id_col``, every distance variable and every exact-matching
        variable. Cases are processed according to spec.case_order. The order of controls determines the order in
        which equidistant controls are considered, so keep the control order fixed to reproduce a run.
    spec:
        Matching specification, e.g. :data:`PAPER_SPEC`.
    id_col:
        Column holding a unique identifier, unique across cases and controls.

    Returns
    -------
    MatchingResult
    """
    _validate_inputs(cases, controls, spec, id_col)
    cases = _ordered_cases(cases, id_col, spec.case_order)
    controls = controls.reset_index(drop=True)
    case_x, control_x = _standardised_distance_matrices(cases, controls, spec)
    strata = _control_strata(controls, spec.exact_vars)
    case_keys = _row_keys(cases, spec.exact_vars)

    rng = np.random.default_rng(spec.seed)
    used = np.zeros(len(controls), dtype=bool)            # controls already in a matched set
    sets: List[Tuple[int, List[int], List[float]]] = []   # (case position, control positions, their distances)
    unmatched: List[Tuple[Hashable, str]] = []

    for i in range(len(cases)):
        key = case_keys[i]
        if key is None:
            unmatched.append((cases.at[i, id_col], REASON_MISSING_EXACT))
            continue
        pool = strata.get(key)
        if pool is None:
            unmatched.append((cases.at[i, id_col], REASON_EMPTY_STRATUM))
            continue
        chosen = _select_controls(case_x[i], control_x, pool, used, spec, rng)
        if chosen is None:
            unmatched.append((cases.at[i, id_col], REASON_TOO_FEW))
            continue
        positions = [p for p, _ in chosen]
        sets.append((i, positions, [d for _, d in chosen]))
        if not spec.with_replacement:
            used[positions] = True

    matched = _assemble_matched(cases, controls, sets, id_col)
    unmatched_df = pd.DataFrame(unmatched, columns=[id_col, "reason"])
    result = MatchingResult(matched=matched, unmatched_cases=unmatched_df, spec=spec, n_cases=len(cases),
                            n_controls=len(controls), id_col=id_col)
    logger.info("%s", result.summary())
    return result


def _select_controls(
    case_point: np.ndarray,
    control_x: np.ndarray,
    pool: np.ndarray,
    used: np.ndarray,
    spec: MatchingSpec,
    rng: np.random.Generator,
) -> Optional[List[Tuple[int, float]]]:
    """Choose ``spec.n_controls`` controls for one case among the controls of its stratum.

    Returns a list of (control position, distance), nearest first, or ``None`` when fewer than ``k`` controls are
    available within the caliper. The neighbour search runs on the whole stratum (including controls already used),
    and the used controls are dropped afterwards: this keeps scikit-learn's ordering of equidistant neighbours, and
    hence the tie-breaking, identical to the original analysis.
    """
    k = spec.n_controls
    search = NearestNeighbors(
        n_neighbors=len(pool),
        algorithm="auto",
        n_jobs=1,
    ).fit(control_x[pool])
    distances, neighbours = search.kneighbors(case_point.reshape(1, -1))

    candidates: List[Tuple[int, float]] = []
    for neighbour, distance in zip(neighbours[0], distances[0]):
        position = int(pool[neighbour])
        if distance <= spec.caliper and (spec.with_replacement or not used[position]):
            candidates.append((position, float(distance)))
    if len(candidates) < k:
        return None
    candidates.sort(key=lambda c: c[1])                   # stable: equidistant controls keep their search order

    chosen: List[Tuple[int, float]] = []
    start = 0
    while len(chosen) < k and start < len(candidates):
        # Tie group: the consecutive candidates whose distance equals (np.isclose) that of the first of the group.
        group_distance = candidates[start][1]
        end = start
        while end < len(candidates) and np.isclose(candidates[end][1], group_distance):
            end += 1
        tie_group = candidates[start:end]
        places_left = k - len(chosen)
        if len(tie_group) <= places_left:
            chosen.extend(tie_group)
        else:
            drawn = rng.choice([p for p, _ in tie_group], size=places_left, replace=False)
            distance_of = dict(tie_group)
            chosen.extend((int(p), distance_of[int(p)]) for p in drawn)
        start = end
    return chosen


# ========================================================================================= helpers
def matching_input_guide(variables: Sequence[VariableSpec]) -> pd.DataFrame:
    """Return a table describing accepted matching-input values."""
    _validate_variable_specs(variables)
    rows = []
    for variable in variables:
        if variable.kind == "integer":
            input_format = "Whole number, for example 38"
        elif variable.kind == "real":
            input_format = "Finite decimal using a dot, for example 38.5"
        else:
            input_format = "Exact category label; labels are case-sensitive"
        bounds = []
        if variable.minimum is not None:
            bounds.append(f">= {variable.minimum:g}")
        if variable.maximum is not None:
            bounds.append(f"<= {variable.maximum:g}")
        rows.append(
            {
                "column": variable.name,
                "role": variable.role,
                "type": variable.kind,
                "input_format": input_format,
                "allowed_values": ", ".join(map(str, variable.categories))
                if variable.categories is not None
                else "",
                "range": " and ".join(bounds),
                "missing_allowed": variable.allow_missing,
                "description": variable.description,
            }
        )
    return pd.DataFrame(rows)


def prepare_matching_frames(
    cases: pd.DataFrame,
    controls: pd.DataFrame,
    variables: Sequence[VariableSpec],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Validate and type cases and controls according to declared variables.

    Integer and real fields may arrive from a CSV as numeric strings and are
    converted after validation. Categories are retained verbatim because even
    a small spelling or case difference changes exact-matching strata.
    """
    _validate_variable_specs(variables)
    return (
        _prepare_matching_frame(cases, variables, "cases"),
        _prepare_matching_frame(controls, variables, "controls"),
    )


def _validate_variable_specs(variables: Sequence[VariableSpec]) -> None:
    names = [variable.name for variable in variables]
    if not variables:
        raise ValueError("Provide at least one VariableSpec.")
    if len(names) != len(set(names)):
        raise ValueError("Variable names must be unique.")
    identifier_count = sum(variable.role == "identifier" for variable in variables)
    if identifier_count != 1:
        raise ValueError("Provide exactly one identifier VariableSpec.")


def _prepare_matching_frame(
    frame: pd.DataFrame,
    variables: Sequence[VariableSpec],
    frame_name: str,
) -> pd.DataFrame:
    missing_columns = [variable.name for variable in variables if variable.name not in frame.columns]
    if missing_columns:
        raise KeyError(f"Columns missing from {frame_name}: {missing_columns}")
    prepared = frame.copy()
    for variable in variables:
        values = prepared[variable.name]
        if not variable.allow_missing and values.isna().any():
            raise ValueError(f"'{variable.name}' has missing values in {frame_name}.")
        if variable.kind == "category":
            if variable.categories is not None:
                invalid = values.notna() & ~values.isin(variable.categories)
                if invalid.any():
                    examples = values[invalid].head(3).tolist()
                    raise ValueError(
                        f"'{variable.name}' has unsupported categories in {frame_name}: {examples}."
                    )
            continue

        numeric = pd.to_numeric(values, errors="coerce")
        invalid_format = values.notna() & numeric.isna()
        if invalid_format.any():
            examples = values[invalid_format].head(3).tolist()
            raise ValueError(
                f"'{variable.name}' must contain {variable.kind} values in {frame_name}; "
                f"examples of invalid input: {examples}."
            )
        finite = numeric.notna() & np.isfinite(numeric.to_numpy(dtype=float, na_value=np.nan))
        if values.notna().any() and not finite[values.notna()].all():
            raise ValueError(f"'{variable.name}' has non-finite values in {frame_name}.")
        if variable.kind == "integer":
            non_integer = numeric.notna() & ~np.isclose(
                numeric.to_numpy(dtype=float, na_value=np.nan),
                np.round(numeric.to_numpy(dtype=float, na_value=np.nan)),
            )
            if non_integer.any():
                examples = values[non_integer].head(3).tolist()
                raise ValueError(
                    f"'{variable.name}' must contain whole numbers in {frame_name}; "
                    f"examples of invalid input: {examples}."
                )
        if variable.minimum is not None and (numeric.dropna() < variable.minimum).any():
            raise ValueError(f"'{variable.name}' contains values below {variable.minimum:g} in {frame_name}.")
        if variable.maximum is not None and (numeric.dropna() > variable.maximum).any():
            raise ValueError(f"'{variable.name}' contains values above {variable.maximum:g} in {frame_name}.")
        if variable.kind == "integer":
            prepared[variable.name] = numeric.astype("Int64")
        else:
            prepared[variable.name] = numeric.astype(float)
    return prepared


def _validate_inputs(cases: pd.DataFrame, controls: pd.DataFrame, spec: MatchingSpec, id_col: str) -> None:
    """Fail early, with a clear message, on inputs that would make the matching ill-defined."""
    required = [id_col, *spec.distance_vars, *spec.exact_vars]
    for name, frame in (("cases", cases), ("controls", controls)):
        missing = [c for c in required if c not in frame.columns]
        if missing:
            raise KeyError(f"Columns missing from {name}: {missing}")
        for column in spec.distance_vars:
            if not pd.api.types.is_numeric_dtype(frame[column]):
                raise TypeError(f"Distance variable '{column}' must be numeric in {name}.")
            if frame[column].isna().any():
                raise ValueError(f"Distance variable '{column}' has missing values in {name}; impute or drop them.")
            if not np.isfinite(frame[column].to_numpy(dtype=float)).all():
                raise ValueError(
                    f"Distance variable '{column}' has non-finite values in {name}; resolve them before matching."
                )
    if cases.empty or controls.empty:
        raise ValueError("Both cases and controls must contain at least one row.")
    ids = pd.concat([cases[id_col], controls[id_col]], ignore_index=True)
    if ids.isna().any() or ids.duplicated().any():
        raise ValueError(f"'{id_col}' must be non-missing and unique across cases and controls.")
    reserved = {"set_id", "role", "set_order", "distance_to_case"} & set(cases.columns).union(controls.columns)
    if reserved:
        raise ValueError(f"Input columns clash with output columns: {sorted(reserved)}")


def _ordered_cases(cases: pd.DataFrame, id_col: str, case_order: str) -> pd.DataFrame:
    """Return cases in the configured greedy-matching order."""
    if case_order == "input":
        return cases.reset_index(drop=True)
    return cases.sort_values(id_col, kind="stable").reset_index(drop=True)


def _standardised_distance_matrices(
    cases: pd.DataFrame, controls: pd.DataFrame, spec: MatchingSpec
) -> Tuple[np.ndarray, np.ndarray]:
    """Standardise the distance variables on the pooled cases and controls, then apply the optional weights."""
    variables = list(spec.distance_vars)
    scaler = StandardScaler().fit(pd.concat([cases[variables], controls[variables]]))
    case_x = scaler.transform(cases[variables])
    control_x = scaler.transform(controls[variables])
    if spec.weights:
        w = np.array([spec.weights.get(v, 1.0) for v in variables], dtype=float)
        case_x, control_x = case_x * w, control_x * w
    return case_x, control_x


def _row_keys(frame: pd.DataFrame, exact_vars: Sequence[str]) -> List[Optional[Tuple]]:
    """Exact-matching key of every row as a tuple; ``None`` when any exact-matching variable is missing."""
    if not exact_vars:
        return [()] * len(frame)
    missing = frame[list(exact_vars)].isna().any(axis=1).to_numpy()
    keys = list(zip(*(frame[v].tolist() for v in exact_vars)))
    return [None if m else k for k, m in zip(keys, missing)]


def _control_strata(controls: pd.DataFrame, exact_vars: Sequence[str]) -> Dict[Tuple, np.ndarray]:
    """Map each exact-matching key to the row positions of its controls, in input order."""
    buckets: Dict[Tuple, List[int]] = {}
    for position, key in enumerate(_row_keys(controls, exact_vars)):
        if key is not None:
            buckets.setdefault(key, []).append(position)
    return {key: np.asarray(positions, dtype=np.intp) for key, positions in buckets.items()}


def _assemble_matched(
    cases: pd.DataFrame,
    controls: pd.DataFrame,
    sets: Sequence[Tuple[int, List[int], List[float]]],
    id_col: str,
) -> pd.DataFrame:
    """Stack each case and its controls into one long table (one row per matched child)."""
    columns = list(dict.fromkeys([*cases.columns, *controls.columns]))
    if not sets:
        return pd.DataFrame(columns=["set_id", "role", "set_order", "distance_to_case", *columns])
    blocks = []
    for order, (case_pos, control_pos, distances) in enumerate(sets):
        set_id = cases.at[case_pos, id_col]
        case_row = cases.iloc[[case_pos]].assign(role=ROLE_CASE, distance_to_case=0.0)
        control_rows = controls.iloc[control_pos].assign(role=ROLE_CONTROL, distance_to_case=distances)
        blocks.append(pd.concat([case_row, control_rows]).assign(set_id=set_id, set_order=order))
    matched = pd.concat(blocks, ignore_index=True)
    return matched[["set_id", "role", "set_order", "distance_to_case", *columns]]


# ========================================================================================= balance
def standardised_mean_difference(treated: pd.Series, untreated: pd.Series) -> float:
    """Standardised mean difference (SMD) between two groups, as reported in the paper's appendix (Figure S1).

    Numeric variable: (mean_1 - mean_0) / sqrt((var_1 + var_0) / 2), with sample variances.
    Categorical variable: for each category, the SMD of the indicator,
    (p_1 - p_0) / sqrt((p_1 (1 - p_1) + p_0 (1 - p_0)) / 2); the value returned is the largest absolute one.
    Returns 0 when the pooled standard deviation is 0.
    """
    if pd.api.types.is_numeric_dtype(treated) and pd.api.types.is_numeric_dtype(untreated):
        pooled_sd = np.sqrt((treated.var() + untreated.var()) / 2)
        return 0.0 if pooled_sd == 0 else float((treated.mean() - untreated.mean()) / pooled_sd)
    differences = []
    for level in pd.unique(pd.concat([treated, untreated]).dropna()):
        p1, p0 = (treated == level).mean(), (untreated == level).mean()
        pooled_sd = np.sqrt((p1 * (1 - p1) + p0 * (1 - p0)) / 2)
        differences.append(0.0 if pooled_sd == 0 else (p1 - p0) / pooled_sd)
    return float(np.max(np.abs(differences))) if differences else 0.0


def balance_table(
    before_cases: pd.DataFrame,
    before_controls: pd.DataFrame,
    result: MatchingResult,
    variables: Sequence[str],
) -> pd.DataFrame:
    """Absolute standardised mean differences before and after matching, one row per variable."""
    matched_cases = result.matched[result.matched["role"] == ROLE_CASE]
    matched_controls = result.matched[result.matched["role"] == ROLE_CONTROL]
    rows = [
        {
            "variable": v,
            "abs_smd_before": abs(standardised_mean_difference(before_cases[v], before_controls[v])),
            "abs_smd_after": abs(standardised_mean_difference(matched_cases[v], matched_controls[v])),
        }
        for v in variables
    ]
    return pd.DataFrame(rows)


def matching_report(
    before_cases: pd.DataFrame,
    before_controls: pd.DataFrame,
    result: MatchingResult,
    variables: Sequence[VariableSpec],
) -> MatchingReport:
    """Summarise matching retention, distances and covariate change.

    The variables argument supplies each field's declared role and type.
    Identifier and group fields are intentionally excluded from balance
    diagnostics. Numeric distance variables are summarised by mean, standard
    deviation, and SMD. Categorical fields and variables used for exact
    matching also receive a level-by-level count and proportion table.

    The function reports what happened under a specified design; it does not
    select a caliper, optimise the design, or make an outcome comparison.
    """
    _validate_variable_specs(variables)
    balance_variables = [
        variable
        for variable in variables
        if variable.role in {"distance", "exact"}
    ]
    missing = [
        variable.name
        for variable in balance_variables
        if variable.name not in before_cases.columns or variable.name not in before_controls.columns
    ]
    if missing:
        raise KeyError(f"Columns needed for the matching report are missing: {missing}")

    matched_cases = result.matched.loc[result.matched["role"] == ROLE_CASE].copy()
    matched_controls = result.matched.loc[result.matched["role"] == ROLE_CONTROL].copy()
    variable_summary = _variable_summary(
        before_cases,
        before_controls,
        matched_cases,
        matched_controls,
        balance_variables,
    )
    category_distribution = _category_distribution(
        before_cases,
        before_controls,
        matched_cases,
        matched_controls,
        balance_variables,
    )
    unmatched_reasons = _unmatched_reason_table(result)
    set_distances = _set_distance_table(result)

    control_ids = matched_controls[result.id_col] if not matched_controls.empty else pd.Series(dtype=object)
    distances = matched_controls["distance_to_case"].dropna()
    after_smd = variable_summary["abs_smd_after"].dropna()
    caliper = None if math.isinf(result.spec.caliper) else float(result.spec.caliper)
    overview: Dict[str, Any] = {
        "ratio": result.spec.ratio,
        "with_replacement": result.spec.with_replacement,
        "case_order": result.spec.case_order,
        "caliper": caliper,
        "seed": result.spec.seed,
        "distance_variables": list(result.spec.distance_vars),
        "exact_variables": list(result.spec.exact_vars),
        "input_cases": result.n_cases,
        "input_controls": result.n_controls,
        "matched_cases": result.n_sets,
        "matched_controls": result.n_matched_controls,
        "unmatched_cases": int(len(result.unmatched_cases)),
        "case_retention": float(result.n_sets / result.n_cases),
        "control_utilisation": float(result.n_matched_controls / result.n_controls),
        "unique_matched_controls": int(control_ids.nunique()),
        "reused_control_rows": int(len(control_ids) - control_ids.nunique()),
        "median_distance": _finite_or_none(distances.median()) if not distances.empty else None,
        "max_distance": _finite_or_none(distances.max()) if not distances.empty else None,
        "n_balance_variables": int(len(variable_summary)),
        "n_variables_abs_smd_after_le_0_1": int((after_smd <= 0.1).sum()),
        "max_abs_smd_before": _finite_or_none(variable_summary["abs_smd_before"].max())
        if not variable_summary.empty
        else None,
        "max_abs_smd_after": _finite_or_none(after_smd.max()) if not after_smd.empty else None,
    }
    return MatchingReport(
        overview=overview,
        unmatched_reasons=unmatched_reasons,
        variable_summary=variable_summary,
        category_distribution=category_distribution,
        set_distances=set_distances,
    )


def save_matching_report(report: MatchingReport, directory: Union[Path, str]) -> None:
    """Write a MatchingReport as concise CSV, JSON and text files.

    The destination contains no individual outcomes. It may contain
    individual-level matched-set identifiers in matching_set_distances.csv;
    for a public release, use pseudonymised identifiers or omit that file.
    """
    destination = Path(directory)
    destination.mkdir(parents=True, exist_ok=True)
    report.unmatched_reasons.to_csv(destination / "matching_unmatched_reasons.csv", index=False)
    report.variable_summary.to_csv(destination / "matching_variable_summary.csv", index=False)
    report.category_distribution.to_csv(destination / "matching_category_distribution.csv", index=False)
    report.set_distances.to_csv(destination / "matching_set_distances.csv", index=False)
    (destination / "matching_report.txt").write_text(report.summary() + "\n", encoding="utf-8")
    payload = {
        "overview": report.overview,
        "files": {
            "unmatched_reasons": "matching_unmatched_reasons.csv",
            "variable_summary": "matching_variable_summary.csv",
            "category_distribution": "matching_category_distribution.csv",
            "set_distances": "matching_set_distances.csv",
        },
    }
    with (destination / "matching_report.json").open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, allow_nan=False)


def _variable_summary(
    before_cases: pd.DataFrame,
    before_controls: pd.DataFrame,
    matched_cases: pd.DataFrame,
    matched_controls: pd.DataFrame,
    variables: Sequence[VariableSpec],
) -> pd.DataFrame:
    """Return one balance row per covariate with numeric change where meaningful."""
    rows = []
    for variable in variables:
        case_before, control_before = before_cases[variable.name], before_controls[variable.name]
        case_after, control_after = matched_cases[variable.name], matched_controls[variable.name]
        numeric = variable.kind in {"integer", "real"}
        case_before_stats = _series_statistics(case_before) if numeric else {}
        control_before_stats = _series_statistics(control_before) if numeric else {}
        case_after_stats = _series_statistics(case_after) if numeric else {}
        control_after_stats = _series_statistics(control_after) if numeric else {}
        rows.append(
            {
                "variable": variable.name,
                "role": variable.role,
                "type": variable.kind,
                "abs_smd_before": _absolute_smd(case_before, control_before),
                "abs_smd_after": _absolute_smd(case_after, control_after),
                "case_n_before": int(case_before.notna().sum()),
                "control_n_before": int(control_before.notna().sum()),
                "case_n_after": int(case_after.notna().sum()),
                "control_n_after": int(control_after.notna().sum()),
                "case_mean_before": case_before_stats.get("mean"),
                "control_mean_before": control_before_stats.get("mean"),
                "mean_difference_before": _difference(case_before_stats, control_before_stats),
                "case_mean_after": case_after_stats.get("mean"),
                "control_mean_after": control_after_stats.get("mean"),
                "mean_difference_after": _difference(case_after_stats, control_after_stats),
                "case_sd_before": case_before_stats.get("sd"),
                "control_sd_before": control_before_stats.get("sd"),
                "case_sd_after": case_after_stats.get("sd"),
                "control_sd_after": control_after_stats.get("sd"),
            }
        )
    return pd.DataFrame(rows)


def _category_distribution(
    before_cases: pd.DataFrame,
    before_controls: pd.DataFrame,
    matched_cases: pd.DataFrame,
    matched_controls: pd.DataFrame,
    variables: Sequence[VariableSpec],
) -> pd.DataFrame:
    """Describe category-level variation for categories and exact variables."""
    rows = []
    for variable in variables:
        if variable.kind != "category" and variable.role != "exact":
            continue
        series = (
            before_cases[variable.name],
            before_controls[variable.name],
            matched_cases[variable.name],
            matched_controls[variable.name],
        )
        levels = _report_levels(series)
        for level, label in levels:
            counts = [_level_count(values, level) for values in series]
            totals = [len(values) for values in series]
            proportions = [count / total if total else math.nan for count, total in zip(counts, totals)]
            rows.append(
                {
                    "variable": variable.name,
                    "role": variable.role,
                    "type": variable.kind,
                    "level": label,
                    "case_n_before": counts[0],
                    "control_n_before": counts[1],
                    "case_proportion_before": proportions[0],
                    "control_proportion_before": proportions[1],
                    "absolute_proportion_difference_before": abs(proportions[0] - proportions[1]),
                    "case_n_after": counts[2],
                    "control_n_after": counts[3],
                    "case_proportion_after": proportions[2],
                    "control_proportion_after": proportions[3],
                    "absolute_proportion_difference_after": abs(proportions[2] - proportions[3]),
                }
            )
    return pd.DataFrame(rows)


def _unmatched_reason_table(result: MatchingResult) -> pd.DataFrame:
    """Count unmatched cases by reason, including their share of input cases."""
    columns = ["reason", "n_cases", "percent_of_input_cases"]
    if result.unmatched_cases.empty:
        return pd.DataFrame(columns=columns)
    counts = result.unmatched_cases["reason"].value_counts().rename_axis("reason").reset_index(name="n_cases")
    counts["percent_of_input_cases"] = counts["n_cases"] / result.n_cases
    return counts[columns]


def _set_distance_table(result: MatchingResult) -> pd.DataFrame:
    """Summarise control-to-case distances within each matched set."""
    columns = [
        "set_id",
        "n_controls",
        "min_distance",
        "mean_distance",
        "median_distance",
        "max_distance",
    ]
    controls = result.matched.loc[result.matched["role"] == ROLE_CONTROL]
    if controls.empty:
        return pd.DataFrame(columns=columns)
    return (
        controls.groupby("set_id", sort=False)["distance_to_case"]
        .agg(
            n_controls="size",
            min_distance="min",
            mean_distance="mean",
            median_distance="median",
            max_distance="max",
        )
        .reset_index()[columns]
    )


def _absolute_smd(cases: pd.Series, controls: pd.Series) -> float:
    """Return an absolute SMD, or NaN when no matched comparison exists."""
    if cases.empty or controls.empty:
        return math.nan
    return abs(standardised_mean_difference(cases, controls))


def _series_statistics(series: pd.Series) -> Dict[str, Optional[float]]:
    """Return finite numeric sample size, mean and sample standard deviation."""
    values = pd.to_numeric(series, errors="coerce").dropna()
    if values.empty:
        return {"mean": None, "sd": None}
    return {
        "mean": float(values.mean()),
        "sd": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
    }


def _difference(left: Mapping[str, Optional[float]], right: Mapping[str, Optional[float]]) -> Optional[float]:
    """Subtract two optional numeric means."""
    if left.get("mean") is None or right.get("mean") is None:
        return None
    return float(left["mean"] - right["mean"])


def _finite_or_none(value: Any) -> Optional[float]:
    """Convert a scalar to a finite float, or represent missing values as None."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _report_levels(series: Sequence[pd.Series]) -> List[Tuple[Any, str]]:
    """Return observed categories once, retaining a separate missing level."""
    non_missing = pd.concat(series, ignore_index=True).dropna()
    levels = [(level, str(level)) for level in pd.unique(non_missing)]
    if any(values.isna().any() for values in series):
        levels.append((None, "[missing]"))
    return levels


def _level_count(values: pd.Series, level: Any) -> int:
    """Count a reported category level, including the explicit missing level."""
    if level is None:
        return int(values.isna().sum())
    return int((values == level).sum())


# =================================================================================== demonstration
def simulate_cohort(n: int = 20_000, case_share: float = 0.06, seed: int = 2026) -> pd.DataFrame:
    """Simulated cohort with the columns of :data:`PAPER_SPEC` (for demonstration and testing only).

    Children are born over twelve months; immunisation (the control group in the paper) is less likely at low
    gestational age and in some strata, so that the two groups differ before matching.
    """
    rng = np.random.default_rng(seed)
    birth_date = pd.Timestamp("2023-10-01") + pd.to_timedelta(rng.integers(0, 366, n), unit="D")
    iso = birth_date.isocalendar()
    cohort = pd.DataFrame({
        "child_id": [f"C{i:06d}" for i in range(n)],
        "gestational_age_weeks": np.clip(np.round(rng.normal(38.5, 1.8, n)), 24, 42).astype(int),
        "iso_week_of_birth": iso.week.to_numpy().astype(int),
        "sex": rng.choice(["female", "male"], n),
        "region": rng.choice([f"R{r:02d}" for r in range(1, 5)], n, p=[0.4, 0.3, 0.2, 0.1]),
        "birth_month": birth_date.month,
        "birth_year": birth_date.year,
        "maternal_education_3cat": rng.choice(["G1", "G2", "G3"], n, p=[0.3, 0.5, 0.2]),
        "rural_municipality": rng.binomial(1, 0.12, n),
    })
    logit = (np.log(case_share / (1 - case_share)) + 0.12 * (38.5 - cohort["gestational_age_weeks"])
             + 0.4 * cohort["rural_municipality"] + 0.3 * (cohort["maternal_education_3cat"] == "G3"))
    cohort["immunised"] = (rng.random(n) >= 1 / (1 + np.exp(-logit))).astype(int)
    return cohort


# ========================================================================== command-line interface
def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Exact plus nearest-neighbour 1:k matching without replacement.")
    commands = parser.add_subparsers(dest="command", required=True)

    demo = commands.add_parser("demo", help="Run the paper's specification on a simulated cohort.")
    demo.add_argument("--n", type=int, default=20_000, help="Number of simulated children (default 20,000).")
    demo.add_argument("--seed", type=int, default=PAPER_SPEC.seed, help="Matching seed (default 123).")

    match = commands.add_parser("match", help="Match the cases of a CSV file to its controls.")
    match.add_argument("input", help="CSV file, one row per individual.")
    match.add_argument("output", help="CSV file for the matched cohort (one row per matched individual).")
    match.add_argument("--unmatched-output", help="Optional CSV file for the unmatched cases and their reasons.")
    match.add_argument("--id-col", required=True, help="Unique identifier column.")
    match.add_argument("--group-col", required=True, help="Column that separates cases from controls.")
    match.add_argument("--case-value", required=True, help="Value of --group-col that identifies the cases.")
    match.add_argument("--paper-spec", action="store_true",
                       help="Use the published specification (columns named as in PAPER_SPEC).")
    match.add_argument("--distance-vars", nargs="+", help="Numeric columns for the nearest-neighbour distance.")
    match.add_argument("--exact-vars", nargs="*", default=[], help="Columns matched exactly.")
    match.add_argument("--ratio", type=int, default=1, help="Controls per case, k (default 1).")
    match.add_argument("--caliper", type=float, default=math.inf, help="Maximum standardised distance (default none).")
    match.add_argument("--with-replacement", action="store_true", help="Allow a control in several matched sets.")
    match.add_argument(
        "--seed",
        type=int,
        default=123,
        help="Tie-breaking seed; overrides the PAPER_SPEC seed when requested (default 123).",
    )
    return parser


def _run_demo(n: int, seed: int) -> None:
    cohort = simulate_cohort(n=n)
    cases, controls = cohort[cohort["immunised"] == 0], cohort[cohort["immunised"] == 1]
    spec = replace(PAPER_SPEC, seed=seed)
    result = match_cases_to_controls(cases, controls, spec, id_col="child_id")
    print(result.summary())
    variables = [*spec.distance_vars, *spec.exact_vars]
    print("\nAbsolute standardised mean differences")
    print(balance_table(cases, controls, result, variables).round(4).to_string(index=False))


def _run_match(args: argparse.Namespace) -> None:
    if args.paper_spec:
        spec = replace(PAPER_SPEC, seed=args.seed)
    elif args.distance_vars:
        spec = MatchingSpec(distance_vars=tuple(args.distance_vars), exact_vars=tuple(args.exact_vars),
                            n_controls=args.ratio, caliper=args.caliper, with_replacement=args.with_replacement,
                            seed=args.seed)
    else:
        raise SystemExit("Give --distance-vars, or --paper-spec to use the published specification.")
    data = pd.read_csv(args.input)
    if args.group_col not in data.columns:
        raise SystemExit(f"Column '{args.group_col}' not found in {args.input}.")
    is_case = data[args.group_col].astype(str) == str(args.case_value)
    if not is_case.any() or is_case.all():
        raise SystemExit(f"--case-value {args.case_value!r} must select some, but not all, rows.")
    cases, controls = data[is_case], data[~is_case]
    if args.paper_spec:
        cases, controls = prepare_matching_frames(cases, controls, PAPER_VARIABLES)
    result = match_cases_to_controls(cases, controls, spec, id_col=args.id_col)
    result.matched.to_csv(args.output, index=False)
    if args.unmatched_output:
        result.unmatched_cases.to_csv(args.unmatched_output, index=False)
    print(result.summary())


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Command-line entry point; returns the process exit code."""
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    args = _build_parser().parse_args(argv)
    if args.command == "demo":
        _run_demo(args.n, args.seed)
    else:
        _run_match(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
