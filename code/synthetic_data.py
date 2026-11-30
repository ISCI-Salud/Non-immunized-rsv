"""Construct a small, transparent panel for a synthetic-control demonstration.

The data in this module are simulated. They are not resampled, anonymised, or
otherwise derived from the study data. The treated series has a known
counterfactual after the intervention date, which permits a direct check of
the estimator in an environment where the answer is available.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SyntheticPanel:
    """Simulated observations and the design quantities used to create them."""

    data: pd.DataFrame
    treatment_start: pd.Timestamp
    donor_units: tuple[str, ...]
    true_average_post_effect: float


def generate_synthetic_panel(
    *,
    seed: int = 20261130,
    n_pre_periods: int = 104,
    n_post_periods: int = 30,
    intervention_effect: float = -2.5,
) -> SyntheticPanel:
    """Generate weekly outcomes with a known post-intervention effect.

    Four donor units share seasonal and secular variation. Before treatment,
    the treated unit is a noisy convex combination of those donor trajectories.
    After treatment, its observed outcome is shifted by intervention_effect.
    A negative effect is used here because the motivating application concerns
    a reduction in health-care use; it has no substantive interpretation.
    """
    if n_pre_periods < 20:
        raise ValueError("Use at least 20 pre-intervention periods.")
    if n_post_periods < 4:
        raise ValueError("Use at least four post-intervention periods.")

    rng = np.random.default_rng(seed)
    n_periods = n_pre_periods + n_post_periods
    dates = pd.date_range("2019-01-07", periods=n_periods, freq="W-MON")
    donor_units = ("donor_a", "donor_b", "donor_c", "donor_d")
    donor_offsets = np.array([0.9, -0.6, 0.35, -0.25])
    donor_noise = rng.normal(0, 0.16, size=(n_periods, len(donor_units)))
    t = np.arange(n_periods)
    seasonal = 1.8 * np.sin(2 * np.pi * t / 52) + 0.7 * np.cos(2 * np.pi * t / 26)
    secular = 0.025 * t
    donor_outcomes = 16 + secular[:, None] + seasonal[:, None] + donor_offsets + donor_noise

    generating_weights = np.array([0.42, 0.28, 0.18, 0.12])
    counterfactual = donor_outcomes @ generating_weights + rng.normal(0, 0.10, n_periods)
    treatment_start = dates[n_pre_periods]
    is_post = dates >= treatment_start
    observed = counterfactual.copy()
    observed[is_post] += intervention_effect

    records: list[dict[str, object]] = []
    for position, date in enumerate(dates):
        for donor_index, donor in enumerate(donor_units):
            records.append(
                {
                    "date": date,
                    "unit": donor,
                    "outcome": donor_outcomes[position, donor_index],
                    "is_simulated": True,
                }
            )
        records.append(
            {
                "date": date,
                "unit": "treated",
                "outcome": observed[position],
                "is_simulated": True,
            }
        )

    return SyntheticPanel(
        data=pd.DataFrame.from_records(records),
        treatment_start=treatment_start,
        donor_units=donor_units,
        true_average_post_effect=float(intervention_effect),
    )
