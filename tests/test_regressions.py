from dataclasses import replace

import numpy as np
import pandas as pd
import pandas.testing as pdt
import pytest

from ascm_reusable import SCMConfig, fit_scm, placebo_pvalue
from example_ascm import build_non_overlapping_placebo_windows
from synthetic_data import generate_synthetic_panel


def simulated_config(panel):
    return SCMConfig(
        time_col="date",
        unit_col="unit",
        outcome_col="outcome",
        treated_unit="treated",
        treatment_start=panel.treatment_start,
        donor_units=panel.donor_units,
        method="ascm",
        ridge_lambda=1.0,
        outcome_scale="none",
        nonnegative_pre_synthetic=True,
    )


@pytest.mark.parametrize("nonfinite_value", [np.inf, -np.inf])
@pytest.mark.parametrize("period", ["pre", "post"])
def test_nonfinite_outcome_identifies_treated_unit_and_date(nonfinite_value, period):
    panel = generate_synthetic_panel()
    config = simulated_config(panel)
    data = panel.data.copy()
    dates = sorted(data["date"].unique())
    date = dates[10] if period == "pre" else panel.treatment_start
    selector = (data["unit"] == "treated") & (data["date"] == date)
    data.loc[selector, "outcome"] = nonfinite_value

    with pytest.raises(ValueError, match=r"non-finite values.*'treated' at"):
        fit_scm(data, config)


def test_missing_outcome_still_requires_explicit_handling():
    panel = generate_synthetic_panel()
    config = simulated_config(panel)
    data = panel.data.copy()
    data.loc[data.index[0], "outcome"] = np.nan

    with pytest.raises(ValueError, match="missing observations"):
        fit_scm(data, config)


@pytest.mark.parametrize(
    ("observed", "placebos", "message"),
    [
        (np.nan, [0.0, 1.0], "Observed statistic"),
        (np.inf, [0.0, 1.0], "Observed statistic"),
        (-1.0, [], "nonempty one-dimensional"),
        (-1.0, [0.0, np.nan], "only finite"),
        (-1.0, [0.0, np.inf], "only finite"),
        (-1.0, [0.0, -np.inf], "only finite"),
        (-1.0, [[0.0, 1.0]], "one-dimensional"),
    ],
)
def test_placebo_pvalue_rejects_invalid_statistics(observed, placebos, message):
    with pytest.raises(ValueError, match=message):
        placebo_pvalue(observed, placebos)


def test_placebo_pvalue_uses_nonempty_finite_vector():
    assert placebo_pvalue(-2.0, [-1.0, 0.0, 1.0]) == pytest.approx(0.25)


def test_demo_placebo_windows_match_horizon_and_do_not_overlap():
    panel = generate_synthetic_panel()
    times = panel.data["date"].drop_duplicates().sort_values()
    horizon = int((times >= panel.treatment_start).sum())
    windows = build_non_overlapping_placebo_windows(
        times,
        panel.treatment_start,
        horizon=horizon,
        n_windows=3,
    )

    assert len(windows) == 3
    assert all((end - start).days == 7 * (horizon - 1) for start, end in windows)
    assert all(left[1] < right[0] for left, right in zip(windows, windows[1:]))


def test_fit_period_rmse_excludes_a_preperiod_shock_but_pre_rmse_reports_it():
    panel = generate_synthetic_panel()
    config = simulated_config(panel)
    data = panel.data.copy()
    shock_date = min(data["date"])
    selector = (data["unit"] == "treated") & (data["date"] == shock_date)
    data.loc[selector, "outcome"] += 100.0
    config = replace(config, exclude_periods=((shock_date, shock_date),))

    result = fit_scm(data, config)
    shock_row = result.series.loc[result.series["time"] == shock_date].iloc[0]

    assert not shock_row["is_post"]
    assert not shock_row["is_fit_period"]
    assert result.metrics["fit_rmse"] < 0.2
    assert 9.0 < result.metrics["pre_rmse"] < 10.0
    assert result.metrics["post_fit_rmse_ratio"] == pytest.approx(
        result.metrics["post_rmse"] / result.metrics["fit_rmse"]
    )
    assert result.metrics["post_pre_rmse_ratio"] == pytest.approx(
        result.metrics["post_rmse"] / result.metrics["pre_rmse"]
    )


def test_unrelated_unit_does_not_change_explicit_donor_analysis():
    panel = generate_synthetic_panel()
    config = simulated_config(panel)
    baseline = fit_scm(panel.data, config)
    foreign_row = pd.DataFrame(
        {
            "date": [pd.Timestamp("2024-01-01")],
            "unit": ["unrelated_region"],
            "outcome": [999.0],
            "is_simulated": [True],
        }
    )

    with_foreign_unit = fit_scm(pd.concat([panel.data, foreign_row]), config)

    pdt.assert_frame_equal(baseline.series, with_foreign_unit.series)
    pdt.assert_frame_equal(baseline.weights, with_foreign_unit.weights)
    assert baseline.metrics == with_foreign_unit.metrics


def test_missing_requested_donor_is_named_explicitly():
    panel = generate_synthetic_panel()
    config = replace(simulated_config(panel), donor_units=("donor_a", "not_present"))

    with pytest.raises(ValueError, match="Requested donor units were not found.*not_present"):
        fit_scm(panel.data, config)
