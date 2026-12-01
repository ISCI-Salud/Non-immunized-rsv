import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pandas.testing as pdt
import pytest

import nirsevimab_matching as matching_module
from example_nirsevimab_matching import matching_checks
from nirsevimab_matching import (
    PAPER_SPEC,
    PAPER_VARIABLES,
    MatchingSpec,
    VariableSpec,
    _build_parser,
    balance_table,
    match_cases_to_controls,
    matching_input_guide,
    matching_report,
    prepare_matching_frames,
    save_matching_report,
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


def test_matching_report_describes_retention_distances_and_variable_change(tmp_path):
    cohort = simulate_cohort(n=2_000, seed=2027)
    cases = cohort.loc[cohort["immunised"] == 0]
    controls = cohort.loc[cohort["immunised"] == 1]
    result = match_cases_to_controls(cases, controls, PAPER_SPEC, id_col="child_id")

    report = matching_report(cases, controls, result, PAPER_VARIABLES)
    gestational_age = report.variable_summary.loc[
        report.variable_summary["variable"] == "gestational_age_weeks"
    ].iloc[0]
    sex = report.category_distribution.loc[
        report.category_distribution["variable"] == "sex"
    ]

    assert report.overview["matched_cases"] == result.n_sets
    assert report.overview["unmatched_cases"] == len(result.unmatched_cases)
    assert report.overview["reused_control_rows"] == 0
    assert report.overview["max_distance"] <= PAPER_SPEC.caliper
    assert gestational_age["case_mean_before"] != gestational_age["control_mean_before"]
    assert len(report.set_distances) == result.n_sets
    assert (report.set_distances["n_controls"] == PAPER_SPEC.n_controls).all()
    assert (sex["absolute_proportion_difference_after"] == 0).all()
    assert report.unmatched_reasons["n_cases"].sum() == len(result.unmatched_cases)

    save_matching_report(report, tmp_path)
    payload = json.loads((tmp_path / "matching_report.json").read_text(encoding="utf-8"))
    assert payload["overview"]["matched_cases"] == result.n_sets
    for name in (
        "matching_report.txt",
        "matching_unmatched_reasons.csv",
        "matching_variable_summary.csv",
        "matching_category_distribution.csv",
        "matching_set_distances.csv",
    ):
        assert (tmp_path / name).exists()


def test_matching_report_handles_a_design_with_no_matched_sets(tmp_path):
    variables = (
        VariableSpec("id", role="identifier", kind="category"),
        VariableSpec("score", role="distance", kind="real"),
        VariableSpec("stratum", role="exact", kind="category"),
    )
    cases = pd.DataFrame({"id": ["case"], "score": [0.0], "stratum": ["A"]})
    controls = pd.DataFrame({"id": ["control"], "score": [0.0], "stratum": ["B"]})
    result = match_cases_to_controls(
        cases,
        controls,
        MatchingSpec(distance_vars=("score",), exact_vars=("stratum",)),
        id_col="id",
    )

    report = matching_report(cases, controls, result, variables)
    save_matching_report(report, tmp_path)

    assert report.overview["matched_cases"] == 0
    assert report.overview["median_distance"] is None
    assert report.set_distances.empty
    assert report.unmatched_reasons.to_dict("records") == [
        {
            "reason": "no control in the exact-matching stratum",
            "n_cases": 1,
            "percent_of_input_cases": 1.0,
        }
    ]
    assert json.loads((tmp_path / "matching_report.json").read_text(encoding="utf-8"))[
        "overview"
    ]["max_abs_smd_after"] is None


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
    monkeypatch.setattr(
        matching_module,
        "prepare_matching_frames",
        lambda cases, controls, variables: (cases, controls),
    )
    matching_module._run_match(args)

    assert captured["seed"] == 99


def test_paper_input_schema_coerces_valid_numeric_csv_values():
    cohort = simulate_cohort(n=500, seed=7)
    cases = cohort.loc[cohort["immunised"] == 0].copy()
    controls = cohort.loc[cohort["immunised"] == 1].copy()
    for column in ("gestational_age_weeks", "iso_week_of_birth", "birth_month", "birth_year"):
        cases[column] = cases[column].astype(str)
        controls[column] = controls[column].astype(str)

    prepared_cases, prepared_controls = prepare_matching_frames(
        cases, controls, PAPER_VARIABLES
    )

    assert pd.api.types.is_integer_dtype(prepared_cases["gestational_age_weeks"])
    assert pd.api.types.is_integer_dtype(prepared_controls["birth_year"])


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("gestational_age_weeks", "37.5", "whole numbers"),
        ("gestational_age_weeks", np.inf, "non-finite"),
        ("sex", "Female", "unsupported categories"),
        ("rural_municipality", "1.5", "whole numbers"),
        ("region", None, "missing values"),
    ],
)
def test_paper_input_schema_rejects_invalid_edge_values(column, value, message):
    cohort = simulate_cohort(n=500, seed=8)
    cases = cohort.loc[cohort["immunised"] == 0].copy()
    controls = cohort.loc[cohort["immunised"] == 1].copy()
    cases[column] = cases[column].astype(object)
    cases.loc[cases.index[0], column] = value

    with pytest.raises(ValueError, match=message):
        prepare_matching_frames(cases, controls, PAPER_VARIABLES)


def test_input_schema_table_describes_expected_values():
    guide = matching_input_guide(PAPER_VARIABLES)
    sex = guide.loc[guide["column"] == "sex"].iloc[0]
    gestational_age = guide.loc[guide["column"] == "gestational_age_weeks"].iloc[0]

    assert sex["allowed_values"] == "female, male"
    assert gestational_age["type"] == "integer"
    assert gestational_age["range"] == ">= 24 and <= 42"


def test_edge_scenarios_handle_missing_exact_values_and_seeded_ties():
    variables = (
        VariableSpec("id", role="identifier", kind="category"),
        VariableSpec("score", role="distance", kind="real"),
        VariableSpec("stratum", role="exact", kind="category", allow_missing=True),
    )
    cases = pd.DataFrame(
        {
            "id": ["missing_exact", "tied_case"],
            "score": [0.0, 0.0],
            "stratum": [None, "A"],
        }
    )
    controls = pd.DataFrame(
        {
            "id": [f"control_{index}" for index in range(5)],
            "score": [0.0] * 5,
            "stratum": ["A"] * 5,
        }
    )
    cases, controls = prepare_matching_frames(cases, controls, variables)
    spec = MatchingSpec(
        distance_vars=("score",),
        exact_vars=("stratum",),
        n_controls=4,
        seed=17,
    )

    first = match_cases_to_controls(cases, controls, spec, id_col="id")
    second = match_cases_to_controls(cases, controls, spec, id_col="id")

    assert first.unmatched_cases.to_dict("records") == [
        {"id": "missing_exact", "reason": "missing value in an exact-matching variable"}
    ]
    pdt.assert_frame_equal(first.matched, second.matched)
    assert len(first.matched) == 5
