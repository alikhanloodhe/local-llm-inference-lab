"""Small statistics helpers (numpy only). Ported from the pilot (Local-LLM-Analysis@51fbae0, app/stats.py).

Unit of analysis: the prompt. Repeated runs of the same prompt are not
independent samples, so every confidence interval here first averages runs
within a prompt and then bootstraps over prompts. With 30 prompts the CIs are
honest about how little a 30-item benchmark can distinguish.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import combinations

import numpy as np
import pandas as pd


def bootstrap_ci(
    values: Sequence[float] | np.ndarray,
    *,
    statistic=np.mean,
    n_boot: int = 5000,
    confidence: float = 0.95,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Percentile bootstrap: (point estimate, low, high). NaNs are dropped."""

    array = np.asarray(values, dtype=float)
    array = array[~np.isnan(array)]
    if array.size == 0:
        return (float("nan"), float("nan"), float("nan"))
    point = float(statistic(array))
    if array.size == 1:
        return (point, point, point)
    rng = np.random.default_rng(seed)
    samples = rng.choice(array, size=(n_boot, array.size), replace=True)
    stats = np.apply_along_axis(statistic, 1, samples)
    alpha = (1 - confidence) / 2
    return (point, float(np.quantile(stats, alpha)), float(np.quantile(stats, 1 - alpha)))


def per_unit_means(data: pd.DataFrame, value: str, group: str = "model_id", unit: str = "prompt_id") -> pd.DataFrame:
    """Average repeated observations within each (group, unit)."""

    return data.groupby([group, unit], as_index=False)[value].mean()


def summarize_metric(
    data: pd.DataFrame,
    value: str,
    *,
    group: str = "model_id",
    unit: str = "prompt_id",
    statistic=np.mean,
    n_boot: int = 5000,
) -> pd.DataFrame:
    """Per group: point estimate + 95% CI over units, plus raw median/std."""

    rows = []
    clean = data.dropna(subset=[value])
    units = per_unit_means(clean, value, group, unit)
    for name, part in units.groupby(group):
        point, lo, hi = bootstrap_ci(part[value].to_numpy(), statistic=statistic, n_boot=n_boot)
        raw = clean.loc[clean[group] == name, value]
        rows.append(
            {
                group: name,
                f"{value}_estimate": point,
                f"{value}_ci_low": lo,
                f"{value}_ci_high": hi,
                f"{value}_median_raw": float(raw.median()),
                f"{value}_std_raw": float(raw.std(ddof=1)) if len(raw) > 1 else float("nan"),
                "n_units": int(part[unit].nunique()),
                "n_obs": int(len(raw)),
            }
        )
    return pd.DataFrame(rows)


def paired_difference(
    data: pd.DataFrame,
    value: str,
    model_a: str,
    model_b: str,
    *,
    group: str = "model_id",
    unit: str = "prompt_id",
    n_boot: int = 5000,
) -> dict[str, object]:
    """Mean of (A - B) over units both models share, with a bootstrap CI.

    `distinguishable` is True only when the 95% CI excludes zero. Win/tie/loss
    counts are per unit (prompt) after averaging runs.
    """

    units = per_unit_means(data.dropna(subset=[value]), value, group, unit)
    pivot = units.pivot(index=unit, columns=group, values=value)
    if model_a not in pivot or model_b not in pivot:
        return {}
    paired = pivot[[model_a, model_b]].dropna()
    diff = (paired[model_a] - paired[model_b]).to_numpy()
    point, lo, hi = bootstrap_ci(diff, n_boot=n_boot)
    return {
        "metric": value,
        "model_a": model_a,
        "model_b": model_b,
        "mean_diff_a_minus_b": point,
        "ci_low": lo,
        "ci_high": hi,
        "n_units": int(len(diff)),
        "a_better": int((diff > 1e-12).sum()),
        "b_better": int((diff < -1e-12).sum()),
        "ties": int((np.abs(diff) <= 1e-12).sum()),
        "distinguishable": bool(not np.isnan(lo) and (lo > 0 or hi < 0)),
    }


def all_pairwise(
    data: pd.DataFrame,
    values: Sequence[str],
    models: Sequence[str],
    **kwargs,
) -> pd.DataFrame:
    rows = [
        paired_difference(data, value, a, b, **kwargs)
        for value in values
        for a, b in combinations(models, 2)
    ]
    return pd.DataFrame([row for row in rows if row])
