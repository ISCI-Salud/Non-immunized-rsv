"""Reusable synthetic-control estimators for a panel with one treated unit.

The module deliberately works with a plain long-format pandas DataFrame. It
does not assume a particular health registry, geography, outcome definition,
or calendar. This makes the computational steps inspectable with simulated
data when the study data themselves cannot be distributed.

The augmented estimator follows the constrained, ridge-regularised weight
adjustment used in the study code. It should therefore be described as that
specific implementation, rather than as a substitute for every estimator
called "augmented synthetic control" in the methodological literature.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, is_dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Sequence
import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize


@dataclass(frozen=True)
class FeatureSpec:
    """Rule for turning an observed covariate into matching rows.

    ``column`` is the source covariate; ``by`` defines optional period groups
    (e.g., ("year", "month")); ``aggregation`` is 'mean' or 'first'.
    ``weight`` scales matching rows and ``normalize`` applies min-max scaling
    separately to each unit, matching the behavior of the original script.
    For raw comparable levels across units, set ``normalize=False``.
    """

    column: str
    by: tuple[str, ...] = ()
    aggregation: str = "mean"
    weight: float = 1.0
    normalize: bool = False


@dataclass(frozen=True)
class SCMConfig:
    """All data-specific parameters for one SCM/ASCM experiment."""

    time_col: str
    unit_col: str
    outcome_col: str
    treated_unit: Any
    treatment_start: Any
    method: str = "ascm"                 # 'scm' or 'ascm'
    ridge_lambda: float = 1.0            # Larger values keep ASCM weights closer to SCM
    donor_units: tuple[Any, ...] | None = None
    exclude_periods: tuple[tuple[Any, Any], ...] = ()
    feature_specs: tuple[FeatureSpec, ...] = ()
    include_pre_outcomes: bool = True
    outcome_scale: str = "none"          # 'none' or source-style 'minmax'
    missing_outcome: str = "error"       # 'error' or 'zero'
    nonnegative_pre_synthetic: bool = True
    solver_tolerance: float = 1e-9
    max_iterations: int = 5000


@dataclass
class SCMResult:
    """Fitted series, weights, fitting metrics and settings."""

    series: pd.DataFrame
    weights: pd.DataFrame
    metrics: dict[str, float]
    config: SCMConfig
    optimization: dict[str, Any] = field(default_factory=dict)


def _check_columns(data: pd.DataFrame, columns: Sequence[str]) -> None:
    missing = [column for column in columns if column not in data.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def _prepare(data: pd.DataFrame, config: SCMConfig) -> pd.DataFrame:
    required = [config.time_col, config.unit_col, config.outcome_col]
    required += [spec.column for spec in config.feature_specs]
    required += [column for spec in config.feature_specs for column in spec.by]
    _check_columns(data, required)
    df = data.copy()
    df[config.time_col] = pd.to_datetime(df[config.time_col])
    if df[config.time_col].isna().any():
        raise ValueError("All observation times must be valid dates.")
    if df.duplicated([config.time_col, config.unit_col]).any():
        raise ValueError("Duplicate (time, unit) rows detected; aggregate them first.")
    return df.sort_values([config.time_col, config.unit_col]).reset_index(drop=True)


def _feature_vector(unit_data: pd.DataFrame, specs: Sequence[FeatureSpec]) -> pd.Series:
    """Create an aligned, labeled covariate summary for one unit."""
    values: dict[str, float] = {}
    for spec in specs:
        if spec.aggregation not in {"mean", "first"}:
            raise ValueError("Feature aggregation must be 'mean' or 'first'.")
        if spec.by:
            grouped = unit_data.groupby(list(spec.by), dropna=False, sort=True)[spec.column]
            summary = grouped.mean() if spec.aggregation == "mean" else grouped.first()
        else:
            numeric = pd.to_numeric(unit_data[spec.column], errors="raise")
            summary = pd.Series({"all": numeric.mean() if spec.aggregation == "mean" else numeric.iloc[0]})
        summary = summary.astype(float)
        if spec.normalize:
            min_val, max_val = summary.min(), summary.max()
            summary = (summary - min_val) / (max_val - min_val) if max_val > min_val else summary * 0
        for index, value in summary.items():
            label_values = index if isinstance(index, tuple) else (index,)
            key = json.dumps([spec.column, *[str(x) for x in label_values]])
            if key in values:
                raise ValueError(f"Duplicate feature label: {key}")
            values[key] = float(value * spec.weight)
    return pd.Series(values, dtype=float)


def _outcome_panel(df: pd.DataFrame, config: SCMConfig) -> tuple[pd.DataFrame, list[Any]]:
    observed_units = pd.Index(df[config.unit_col].dropna().unique())
    if config.treated_unit not in observed_units:
        raise ValueError(f"Treated unit {config.treated_unit!r} was not found.")
    donors = list(config.donor_units) if config.donor_units is not None else [
        unit for unit in observed_units if unit != config.treated_unit
    ]
    if len(donors) == 0 or len(donors) != len(set(donors)) or config.treated_unit in donors:
        raise ValueError("Provide unique donor units excluding the treated unit.")
    missing_donors = [donor for donor in donors if donor not in observed_units]
    if missing_donors:
        raise ValueError(f"Requested donor units were not found: {missing_donors}.")

    # Restrict to the analysed units before pivoting. Observations from an
    # unrelated unit must not create extra dates or missing values in the panel.
    analysis_units = [config.treated_unit, *donors]
    analysis_data = df[df[config.unit_col].isin(analysis_units)]
    panel = analysis_data.pivot(
        index=config.time_col,
        columns=config.unit_col,
        values=config.outcome_col,
    )[analysis_units]
    try:
        panel = panel.astype(float)
    except (TypeError, ValueError) as error:
        raise ValueError("Outcome values must be numeric.") from error

    if panel.isna().any().any():
        if config.missing_outcome == "zero":
            panel = panel.fillna(0.0)
        elif config.missing_outcome == "error":
            missing = np.argwhere(panel.isna().to_numpy())
            examples = ", ".join(
                f"{panel.columns[column]!r} at {panel.index[row].date()}"
                for row, column in missing[:5]
            )
            raise ValueError(
                "The outcome panel has missing observations "
                f"({examples}); resolve them or use missing_outcome='zero'."
            )
        else:
            raise ValueError("missing_outcome must be 'error' or 'zero'.")

    nonfinite = np.argwhere(~np.isfinite(panel.to_numpy()))
    if nonfinite.size:
        examples = ", ".join(
            f"{panel.columns[column]!r} at {panel.index[row].date()}"
            for row, column in nonfinite[:5]
        )
        raise ValueError(
            "The outcome panel has non-finite values "
            f"({examples}); replace +inf or -inf before fitting."
        )
    return panel, donors


def _pre_mask(index: pd.DatetimeIndex, config: SCMConfig, treatment_start: pd.Timestamp) -> np.ndarray:
    mask = np.asarray(index < treatment_start, dtype=bool)
    for start, end in config.exclude_periods:
        a, b = pd.Timestamp(start), pd.Timestamp(end)
        if b < a:
            raise ValueError("Excluded period end precedes its start.")
        mask &= ~np.asarray((index >= a) & (index <= b))
    return mask


def _matching_matrix(
    df: pd.DataFrame, panel: pd.DataFrame, donors: list[Any],
    config: SCMConfig, fit_mask: np.ndarray
) -> np.ndarray:
    """Return matching matrix with units as columns and matching features as rows."""
    units = [config.treated_unit, *donors]
    rows: list[np.ndarray] = []
    if config.include_pre_outcomes:
        rows.append(panel.loc[fit_mask, units].to_numpy(dtype=float))
    if config.feature_specs:
        max_date = pd.Timestamp(config.treatment_start)
        cov_df = df[df[config.time_col] < max_date]
        for a, b in config.exclude_periods:
            cov_df = cov_df[~cov_df[config.time_col].between(pd.Timestamp(a), pd.Timestamp(b))]
        vectors = {}
        for unit in units:
            unit_df = cov_df[cov_df[config.unit_col] == unit]
            if unit_df.empty:
                raise ValueError(f"No pre-treatment covariates for {unit!r}.")
            vectors[unit] = _feature_vector(unit_df, config.feature_specs)
        features = pd.DataFrame(vectors)
        if features.isna().any().any() or not np.isfinite(features.to_numpy()).all():
            raise ValueError("Covariate groups are missing or non-finite for some units.")
        rows.append(features[units].to_numpy(dtype=float))
    if not rows:
        raise ValueError("Enable pre-outcome matching and/or provide feature_specs.")
    return np.vstack(rows)


def _optimize_weights(
    X1: np.ndarray, X0: np.ndarray, Y1pre: np.ndarray, Y0pre: np.ndarray,
    config: SCMConfig
) -> tuple[np.ndarray, dict[str, Any]]:
    """Fit convex SCM, then optionally augment weights around the SCM fit."""
    j = X0.shape[1]
    initial = np.full(j, 1.0 / j)
    eq = {"type": "eq", "fun": lambda w: np.sum(w) - 1,
          "jac": lambda w: np.ones(j)}
    objective_scm = lambda w: float(np.sum((X1 - X0 @ w) ** 2))
    gradient_scm = lambda w: 2 * X0.T @ (X0 @ w - X1)
    scm_fit = minimize(objective_scm, initial, jac=gradient_scm,
                       method="SLSQP", bounds=[(0, 1)] * j,
                       constraints=[eq], options={"ftol": config.solver_tolerance,
                                                  "maxiter": config.max_iterations})
    if not scm_fit.success:
        raise RuntimeError(f"SCM solver failed: {scm_fit.message}")
    w_scm = scm_fit.x
    diagnostics: dict[str, Any] = {"scm_objective": objective_scm(w_scm)}
    if config.method == "scm":
        return w_scm, diagnostics
    if config.method != "ascm":
        raise ValueError("method must be 'scm' or 'ascm'.")
    lam = config.ridge_lambda
    if not np.isfinite(lam) or lam <= 0:
        raise ValueError("ridge_lambda must be strictly positive.")

    # The convex fit is both an interpretable reference and a stable centre for
    # the augmentation. The second step only uses pre-intervention outcomes.
    def objective(w: np.ndarray) -> float:
        return float(np.sum((Y1pre - Y0pre @ w) ** 2) / (2 * lam)
                     + np.sum((w - w_scm) ** 2) / 2)

    def gradient(w: np.ndarray) -> np.ndarray:
        return Y0pre.T @ (Y0pre @ w - Y1pre) / lam + (w - w_scm)

    constraints = [eq]
    if config.nonnegative_pre_synthetic:
        # The original analysis excluded a synthetic series below zero during
        # the fitting period. This is optional because it is not appropriate
        # for every outcome scale.
        constraints.append({"type": "ineq", "fun": lambda w: Y0pre @ w,
                            "jac": lambda w: Y0pre})
    fit = minimize(objective, w_scm, jac=gradient, method="SLSQP",
                   constraints=constraints,
                   options={"ftol": config.solver_tolerance,
                            "maxiter": config.max_iterations})
    if not fit.success:
        raise RuntimeError(f"ASCM solver failed: {fit.message}")
    diagnostics["ascm_objective"] = objective(fit.x)
    diagnostics["negative_weights"] = int(np.sum(fit.x < -1e-8))
    return fit.x, diagnostics


def fit_scm(data: pd.DataFrame, config: SCMConfig) -> SCMResult:
    """Fit SCM/ASCM and return observed, counterfactual and effect in original units.

    The effect is observed minus synthetic. Negative effects correspond to
    reductions in the treated outcome. Only pre-treatment observations and
    explicitly supplied covariates are used in optimization.
    """
    df = _prepare(data, config)
    panel, donors = _outcome_panel(df, config)
    treatment_start = pd.Timestamp(config.treatment_start)
    pre = np.asarray(panel.index < treatment_start)
    post = ~pre
    fit_mask = _pre_mask(panel.index, config, treatment_start)
    if not fit_mask.any() or not post.any():
        raise ValueError("At least one fitting observation and one post-treatment observation are required.")
    if config.outcome_scale == "minmax":
        train = panel.loc[fit_mask]
        mins = train.min()
        spans = train.max() - mins
        spans = spans.where(spans > 0, 1.0)
        panel_fit = (panel - mins) / spans
    elif config.outcome_scale == "none":
        panel_fit = panel.copy()
    else:
        raise ValueError("outcome_scale must be 'minmax' or 'none'.")
    matching = _matching_matrix(df, panel_fit, donors, config, fit_mask)
    X1, X0 = matching[:, 0], matching[:, 1:]
    Y1pre = panel_fit.loc[fit_mask, config.treated_unit].to_numpy()
    Y0pre = panel_fit.loc[fit_mask, donors].to_numpy()
    weights, optimization = _optimize_weights(X1, X0, Y1pre, Y0pre, config)

    # When min-max scaling is requested, the source analysis returned to the
    # original scale with the treated unit's pre-period minimum and range.
    # That is not the same operation as averaging donor outcomes in raw units.
    synthetic_scaled = panel_fit[donors].to_numpy() @ weights
    if config.outcome_scale == "minmax":
        synthetic = synthetic_scaled * float(spans[config.treated_unit]) + float(mins[config.treated_unit])
    else:
        synthetic = synthetic_scaled
    observed = panel[config.treated_unit].to_numpy()
    effect = observed - synthetic
    series = pd.DataFrame(
        {
            "time": panel.index,
            "observed": observed,
            "synthetic": synthetic,
            "effect": effect,
            "is_post": post,
            "is_fit_period": fit_mask,
        }
    ).reset_index(drop=True)
    before, fitting, after = effect[pre], effect[fit_mask], effect[post]
    pre_rmse = float(np.sqrt(np.mean(before ** 2)))
    fit_rmse = float(np.sqrt(np.mean(fitting ** 2)))
    post_rmse = float(np.sqrt(np.mean(after ** 2)))
    metrics = {
        "fit_rmse": fit_rmse,
        "pre_rmse": pre_rmse,
        "post_rmse": post_rmse,
        "post_fit_rmse_ratio": post_rmse / fit_rmse if fit_rmse > 0 else float("nan"),
        "post_pre_rmse_ratio": post_rmse / pre_rmse if pre_rmse > 0 else float("nan"),
        "pre_mean_effect": float(np.mean(before)),
        "post_mean_effect": float(np.mean(after)),
        "post_minus_pre_mean_effect": float(np.mean(after) - np.mean(before)),
        "post_cumulative_effect": float(np.sum(after)),
    }
    weights_df = pd.DataFrame({"donor": donors, "weight": weights})
    return SCMResult(series=series, weights=weights_df,
                     metrics=metrics, config=config, optimization=optimization)


def treatment_start_sensitivity(
    data: pd.DataFrame,
    config: SCMConfig,
    candidate_starts: Sequence[Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Refit the model under several assumed intervention start dates.

    Each assumed date changes both the fitting period and the evaluation
    period. The returned summary is therefore a design sensitivity analysis,
    not a request to choose the date that gives a preferred result.
    """
    if len(candidate_starts) == 0:
        raise ValueError("Provide at least one candidate treatment start date.")
    df = _prepare(data, config)
    summaries = []
    weight_frames = []
    for start in candidate_starts:
        assumed_start = pd.Timestamp(start)
        candidate_config = replace(config, treatment_start=assumed_start)
        fitted = fit_scm(df, candidate_config)
        n_pre = int((fitted.series["time"] < assumed_start).sum())
        n_post = int((fitted.series["time"] >= assumed_start).sum())
        summaries.append(
            {
                "assumed_treatment_start": assumed_start,
                "n_pre_periods": n_pre,
                "n_post_periods": n_post,
                **fitted.metrics,
            }
        )
        weight_frames.append(
            fitted.weights.assign(assumed_treatment_start=assumed_start)
        )
    return pd.DataFrame(summaries), pd.concat(weight_frames, ignore_index=True)


def placebo_in_time(
    data: pd.DataFrame, config: SCMConfig,
    placebo_windows: Sequence[tuple[Any, Any]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Refit on each placebo start and evaluate its specified inclusive window.

    Each placebo's model uses only observations before that placebo start.
    Returns summary statistics and a long-format set of placebo time series.
    The supplied windows should be pre-intervention to represent falsification
    tests, although this function leaves that design choice to the caller.
    """
    df = _prepare(data, config)
    summaries = []
    series_frames = []
    for start, end in placebo_windows:
        start, end = pd.Timestamp(start), pd.Timestamp(end)
        if start > end:
            raise ValueError("Placebo window start must not exceed its end.")
        temp = df[df[config.time_col] <= end]
        placebo_config = replace(config, treatment_start=start)
        fitted = fit_scm(temp, placebo_config)
        post = fitted.series[fitted.series["is_post"]]
        pre = fitted.series[~fitted.series["is_post"]]
        summary = {"placebo_start": start, "placebo_end": end, **fitted.metrics}
        summary["pre_mae"] = float(pre.effect.abs().mean())
        summary["post_mae"] = float(post.effect.abs().mean())
        summary["post_pre_mae_ratio"] = (summary["post_mae"] / summary["pre_mae"]
                                           if summary["pre_mae"] > 0 else float("nan"))
        summaries.append(summary)
        series_frames.append(fitted.series.assign(placebo_start=start, placebo_end=end))
    if not summaries:
        return pd.DataFrame(), pd.DataFrame()
    return pd.DataFrame(summaries), pd.concat(series_frames, ignore_index=True)


def placebo_pvalue(observed_statistic: float, placebo_statistics: Sequence[float],
                   alternative: str = "less", include_observed: bool = True) -> float:
    """Calculate a descriptive empirical comparison against placebo statistics.

    'less' tests unusually negative effects; 'greater' tests positive effects.
    With include_observed=True the observed statistic contributes one comparison
    and the denominator is N_placebos + 1 (as in the source script).
    """
    observed = np.asarray(observed_statistic, dtype=float)
    if observed.ndim != 0 or not np.isfinite(observed.item()):
        raise ValueError("Observed statistic must be a finite scalar.")
    values = np.asarray(placebo_statistics, dtype=float)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("Placebo statistics must be a nonempty one-dimensional array.")
    if not np.isfinite(values).all():
        raise ValueError("Placebo statistics must contain only finite values.")
    if alternative == "less":
        extreme = np.sum(values <= observed.item())
    elif alternative == "greater":
        extreme = np.sum(values >= observed.item())
    elif alternative == "two-sided":
        extreme = np.sum(np.abs(values) >= abs(observed.item()))
    else:
        raise ValueError("alternative must be 'less', 'greater' or 'two-sided'.")
    return float((extreme + int(include_observed)) / (len(values) + int(include_observed)))


def placebo_interval(placebo_statistics: Sequence[float], confidence: float = 0.95,
                     alternative: str = "less") -> tuple[float, float]:
    """Return empirical placebo quantile bounds (not a parametric confidence interval).

    For a one-sided lower-tail test, the lower bound is the alpha quantile;
    for an upper-tail test the upper bound is the 1-alpha quantile.
    """
    values = np.asarray(placebo_statistics, dtype=float)
    if values.size == 0 or not np.isfinite(values).all() or not (0 < confidence < 1):
        raise ValueError("Pass nonempty finite placebos and confidence in (0, 1).")
    alpha = 1 - confidence
    if alternative == "less":
        return float(np.quantile(values, alpha)), float(np.quantile(values, 1))
    if alternative == "greater":
        return float(np.quantile(values, 0)), float(np.quantile(values, 1 - alpha))
    if alternative == "two-sided":
        return (float(np.quantile(values, alpha / 2)),
                float(np.quantile(values, 1 - alpha / 2)))
    raise ValueError("Unknown alternative.")


def plot_scm(result: SCMResult, destination: str | Path | None = None):
    """Plot observed and synthetic outcomes; optionally save to a path."""

    fig, ax = plt.subplots(figsize=(11, 5))
    df = result.series
    ax.plot(df.time, df.observed, label="Observed")
    ax.plot(df.time, df.synthetic, label="Synthetic")
    ax.axvline(pd.Timestamp(result.config.treatment_start), linestyle="--",
               label="Treatment start")
    ax.set(xlabel="Time", ylabel=result.config.outcome_col,
           title=f"{result.config.method.upper()} — {result.config.treated_unit}")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    if destination is not None:
        path = Path(destination)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=200)
    return fig, ax


def _json_ready(value: Any) -> Any:
    """Convert model metadata to portable JSON without silently retaining NaNs."""
    if is_dataclass(value):
        return _json_ready(asdict(value))
    if isinstance(value, Mapping):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return _json_ready(value.item())
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if value is None or isinstance(value, (str, int, bool)):
        return value
    return str(value)


def save_result(result: SCMResult, directory: str | Path) -> None:
    """Write fitted series, weights, and the complete model specification."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    result.series.to_csv(directory / "series.csv", index=False)
    result.weights.to_csv(directory / "weights.csv", index=False)
    with (directory / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(
            _json_ready(
                {
                    "metrics": result.metrics,
                    "optimization": result.optimization,
                    "config": result.config,
                }
            ),
            file,
            indent=2,
            allow_nan=False,
        )
