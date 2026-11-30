import numpy as np
import pytest

from ascm_reusable import SCMConfig, fit_scm, save_result, treatment_start_sensitivity
from synthetic_data import generate_synthetic_panel


def weekly_config(panel):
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


@pytest.mark.parametrize("intervention_effect", [-2.5, 1.75])
def test_weekly_panel_recovers_effect_sign_and_order_of_magnitude(intervention_effect):
    panel = generate_synthetic_panel(intervention_effect=intervention_effect)
    result = fit_scm(panel.data, weekly_config(panel))

    assert np.sign(result.metrics["post_mean_effect"]) == np.sign(intervention_effect)
    assert abs(result.metrics["post_mean_effect"] - intervention_effect) < 0.35
    assert result.metrics["fit_rmse"] < 0.2


def test_weekly_panel_exports_fit_indicator_and_complete_metadata(tmp_path):
    panel = generate_synthetic_panel()
    result = fit_scm(panel.data, weekly_config(panel))
    save_result(result, tmp_path)

    assert "is_fit_period" in result.series
    assert (tmp_path / "metrics.json").is_file()
    assert (tmp_path / "series.csv").is_file()


def test_weekly_panel_refits_for_each_assumed_treatment_start():
    panel = generate_synthetic_panel()
    config = weekly_config(panel)
    dates = sorted(panel.data["date"].unique())
    true_position = dates.index(panel.treatment_start)
    starts = [dates[true_position + offset] for offset in (-4, 0, 4)]

    summary, weights = treatment_start_sensitivity(panel.data, config, starts)

    assert summary["n_pre_periods"].tolist() == [100, 104, 108]
    assert summary["n_post_periods"].tolist() == [34, 30, 26]
    assert len(weights) == len(starts) * len(panel.donor_units)
    assert np.allclose(
        weights.groupby("assumed_treatment_start")["weight"].sum().to_numpy(),
        1.0,
    )
