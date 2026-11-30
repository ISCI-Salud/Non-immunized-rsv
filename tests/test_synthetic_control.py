import json

import numpy as np
import pytest

from ascm_reusable import (
    SCMConfig,
    fit_scm,
    placebo_in_time,
    save_result,
    treatment_start_sensitivity,
)
from synthetic_data import generate_synthetic_panel


def simulated_config():
    panel = generate_synthetic_panel()
    config = SCMConfig(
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
    return panel, config


def test_constrained_ascm_recovers_known_simulated_reduction():
    panel, config = simulated_config()
    result = fit_scm(panel.data, config)

    assert np.isclose(result.weights["weight"].sum(), 1.0, atol=1e-8)
    assert result.metrics["post_mean_effect"] < -2.0
    assert abs(result.metrics["post_mean_effect"] - panel.true_average_post_effect) < 0.35
    assert result.metrics["post_pre_rmse_ratio"] > 1.0


def test_saved_results_include_portable_configuration(tmp_path):
    panel, config = simulated_config()
    result = fit_scm(panel.data, config)
    save_result(result, tmp_path)

    metadata = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    assert metadata["config"]["treated_unit"] == "treated"
    assert metadata["config"]["treatment_start"].startswith("2021-")
    assert metadata["metrics"]["post_mean_effect"] < 0


def test_in_time_placebos_refit_three_windows():
    panel, config = simulated_config()
    dates = sorted(panel.data["date"].unique())
    windows = [(dates[start], dates[start + 20]) for start in (30, 45, 60)]

    summaries, series = placebo_in_time(panel.data, config, windows)

    assert len(summaries) == 3
    assert summaries["post_mean_effect"].notna().all()
    assert series["placebo_start"].nunique() == 3


def test_treatment_start_sensitivity_refits_weights_for_each_date():
    panel, config = simulated_config()
    dates = sorted(panel.data["date"].unique())
    true_position = dates.index(panel.treatment_start)
    candidate_starts = [dates[true_position + offset] for offset in (-4, 0, 4)]

    summary, weights = treatment_start_sensitivity(
        panel.data, config, candidate_starts
    )

    assert len(summary) == 3
    assert summary["n_pre_periods"].tolist() == [100, 104, 108]
    assert summary["n_post_periods"].tolist() == [34, 30, 26]
    assert len(weights) == len(candidate_starts) * len(panel.donor_units)
    assert weights.groupby("assumed_treatment_start")["weight"].sum().pipe(
        lambda sums: np.allclose(sums.to_numpy(), 1.0)
    )


def test_missing_outcome_requires_explicit_handling():
    panel, config = simulated_config()
    incomplete = panel.data.copy()
    incomplete.loc[incomplete.index[0], "outcome"] = np.nan

    with pytest.raises(ValueError, match="missing observations"):
        fit_scm(incomplete, config)
