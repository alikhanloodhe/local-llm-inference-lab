"""Bootstrap CIs and paired comparisons over prompts (ported from the pilot)."""

from __future__ import annotations

import pandas as pd

from lab.analysis.stats import bootstrap_ci, paired_difference, summarize_metric


def test_bootstrap_ci_brackets_the_mean() -> None:
    point, lo, hi = bootstrap_ci([1, 2, 3, 4, 5])
    assert point == 3.0 and lo < 3.0 < hi


def test_runs_are_averaged_within_prompt_before_bootstrap() -> None:
    data = pd.DataFrame({
        "model_id": ["m"] * 4, "prompt_id": ["p1", "p1", "p2", "p2"], "x": [1.0, 3.0, 10.0, 10.0],
    })
    row = summarize_metric(data, "x").iloc[0]
    assert row["x_estimate"] == 6.0      # mean of prompt means (2 and 10)
    assert row["n_units"] == 2 and row["n_obs"] == 4


def test_paired_difference_detects_consistent_gap_and_rejects_noise() -> None:
    prompts = [f"p{i}" for i in range(20)]
    clear = pd.DataFrame(
        [{"model_id": "a", "prompt_id": p, "v": 10 + i} for i, p in enumerate(prompts)]
        + [{"model_id": "b", "prompt_id": p, "v": 5 + i} for i, p in enumerate(prompts)]
    )
    result = paired_difference(clear, "v", "a", "b")
    assert result["mean_diff_a_minus_b"] == 5 and result["distinguishable"] is True

    noisy = pd.DataFrame(
        [{"model_id": "a", "prompt_id": p, "v": i % 2} for i, p in enumerate(prompts)]
        + [{"model_id": "b", "prompt_id": p, "v": (i + 1) % 2} for i, p in enumerate(prompts)]
    )
    assert paired_difference(noisy, "v", "a", "b")["distinguishable"] is False
