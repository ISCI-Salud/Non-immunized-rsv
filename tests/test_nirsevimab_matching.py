from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import nirsevimab_matching as matching_module
from example_nirsevimab_matching import matching_checks
from nirsevimab_matching import (
    PAPER_SPEC,
    MatchingSpec,
    _build_parser,
    balance_table,
    match_cases_to_controls,
    simulate_cohort,
)


def test_paper_spec_matches_fixed_ratio_without_reused_controls_and_improves_balance():
    cohort = simulate_cohort(n=4_000, seed=2026)
    cases = cohort.loc[cohort["immunised"] == 0]
    controls = cohort.loc[cohort["immunised"] == 1]

    result = match_cases_to_controls(cases, controls, PAPER_SPEC, id_col="child_id")
    checks = matching_checks(result)
    balance = balance_table(
        cases,
        controls,
        result,
        [*PAPER_SPEC.distance_vars, *PAPER_SPEC.exact_vars],
    )

    assert result.n_sets > 0
    assert checks == {
        "all_sets_have_fixed_ratio": True,
        "no_reused_controls": True,
        "exact_matching_violations": 0,
    }
    gestational_age = balance.loc[
        balance["variable"] == "gestational_age_weeks"
    ].iloc[0]
    assert gestational_age["abs_smd_after"] < gestational_age["abs_smd_before"]
    exact = balance[balance["variable"].isin(PAPER_SPEC.exact_vars)]
    assert (exact["abs_smd_after"] == 0).all()


def test_paper_spec_sorts_cases_by_identifier_before_greedy_matching():
    cases = pd.DataFrame({"id": ["case_b", "case_a"], "distance": [0.0, 1.0]})
    controls = pd.DataFrame({"id": ["control_1"], "distance": [0.0]})
    spec = MatchingSpec(
        distance_vars=("distance",),
        n_controls=1,
        case_order="id_ascending",
    )

    result = match_cases_to_controls(cases, controls, spec, id_col="id")

    assert result.matched.loc[result.matched["role"] == "case", "id"].tolist() == [
        "case_a"
    ]
    assert result.unmatched_cases["id"].tolist() == ["case_b"]


@pytest.mark.parametrize("nonfinite", [np.inf, -np.inf])
def test_nonfinite_distance_values_are_rejected(nonfinite):
    cases = pd.DataFrame({"id": ["case"], "distance": [nonfinite]})
    controls = pd.DataFrame({"id": ["control"], "distance": [0.0]})
    spec = MatchingSpec(distance_vars=("distance",))

    with pytest.raises(ValueError, match="non-finite values in cases"):
        match_cases_to_controls(cases, controls, spec, id_col="id")


def test_paper_spec_command_applies_a_tie_breaking_seed_override(tmp_path, monkeypatch):
    input_path = tmp_path / "cohort.csv"
    output_path = tmp_path / "matched.csv"
    pd.DataFrame(
        {"child_id": ["case", "control"], "immunised": [0, 1]}
    ).to_csv(input_path, index=False)
    args = _build_parser().parse_args(
        [
            "match",
            str(input_path),
            str(output_path),
            "--id-col",
            "child_id",
            "--group-col",
            "immunised",
            "--case-value",
            "0",
            "--paper-spec",
            "--seed",
            "99",
        ]
    )

    captured = {}

    def fake_match(cases, controls, spec, id_col):
        captured["seed"] = spec.seed
        return SimpleNamespace(
            matched=pd.DataFrame({"child_id": []}),
            unmatched_cases=pd.DataFrame({"child_id": [], "reason": []}),
            summary=lambda: "simulated summary",
        )

    monkeypatch.setattr(matching_module, "match_cases_to_controls", fake_match)
    matching_module._run_match(args)

    assert captured["seed"] == 99
