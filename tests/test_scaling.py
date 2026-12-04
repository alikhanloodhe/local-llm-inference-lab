"""M3 Task 3: paired stratified bootstrap, quantities and H1.3 verdicts on synthetic data with known answers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from lab.analysis.scaling import (Analysis, analyze, category_scores, containment_rescore, disagreements, quantities,
                                  score_matrix, stratified_draws, verdicts)

CATS = ["math", "qa", "extraction", "summarization", "grounded", "instruction"]
PARAMS = np.array([0.49e9, 1.54e9, 3.09e9, 7.62e9, 14.7e9])


def _cats(n_per: int = 20) -> np.ndarray:
    return np.repeat(CATS, n_per)


def test_draws_are_stratified():
    cats = _cats(20)
    draws = stratified_draws(cats, n_boot=200, seed=0)
    for c, idx in draws.items():
        assert idx.shape == (200, 20)                      # every draw keeps the category's size
        assert (cats[idx] == c).all()                      # and only uses that category's rows
    assert len(np.unique(draws["math"][0])) < 20          # with replacement: duplicates occur


def test_paired_draws_score_every_model_on_the_same_items():
    """If two models are identical item by item, every draw gives them exactly the same score."""
    rng = np.random.default_rng(1)
    cats = _cats(25)
    a = rng.integers(0, 2, size=len(cats)).astype(float)
    S = np.column_stack([a, a])
    boot = category_scores(S, cats, stratified_draws(cats, 500, seed=0))
    assert np.array_equal(boot[..., 0], boot[..., 1])


def test_identical_models_give_a_ci_containing_zero():
    rng = np.random.default_rng(2)
    cats = _cats(25)
    base = rng.integers(0, 2, size=len(cats)).astype(float)
    S = np.column_stack([base] * 5)
    a = analyze(S, cats, [f"m{i}" for i in range(5)], PARAMS, n_boot=2000, seed=0)
    assert np.allclose(a.point["step"], 0) and (a.lo["step"] <= 0).all() and (a.hi["step"] >= 0).all()


def test_a_model_that_is_never_worse_gets_a_ci_above_zero():
    """B equals A plus 6 extra correct items per category, and is never worse: the paired CI is > 0."""
    cats = _cats(25)
    A = np.zeros(len(cats))
    B = A.copy()
    for c in CATS:
        B[np.flatnonzero(cats == c)[:6]] = 1.0
    S = np.column_stack([A, B])
    q = quantities(category_scores(S, cats, stratified_draws(cats, 2000, 0)), CATS, PARAMS[:2])
    diff = q["step"][..., 0]
    assert diff.min() >= 0                     # never negative: no item where A beats B
    assert np.percentile(diff, 2.5) > 0


def test_quantities_macro_average_and_doublings():
    cat = np.array([[0.0, 1.0], [0.5, 0.5]])          # 2 categories x 2 models
    q = quantities(cat, ["math", "qa"], np.array([1e9, 4e9]))
    assert np.allclose(q["overall"], [0.25, 0.75])
    assert np.allclose(q["per_doubling"], [0.5 / 2])  # 4x = 2 doublings
    assert np.allclose(q["category_gain_total"], [1.0, 0.0])


def _analysis(step, step_lo, per_doubling, eml, eml_lo, gains_total, gains_total_lo, gains_last, gains_last_hi):
    n = len(step) + 1
    zeros = np.zeros(len(CATS))
    point = {"step": np.array(step), "per_doubling": np.array(per_doubling), "early_minus_late": np.float64(eml),
             "category_gain_total": np.array(gains_total), "category_gain_last": np.array(gains_last)}
    lo = {"step": np.array(step_lo), "early_minus_late": np.float64(eml_lo),
          "category_gain_total": np.array(gains_total_lo), "category_gain_last": zeros}
    hi = {"step": np.array(step) + 0.1, "early_minus_late": np.float64(eml + 0.1),
          "category_gain_total": np.array(gains_total) + 0.1, "category_gain_last": np.array(gains_last_hi)}
    return Analysis([f"qwen{i}b-q4" for i in range(n)], CATS, {c: 20 for c in CATS}, PARAMS[:n], point, lo, hi)


#                  math  qa   extr  summ  grnd  instr
GAINS_QA_FIRST = [0.30, 0.40, 0.10, 0.05, 0.20, 0.25]
GAINS_QA_SECOND = [0.45, 0.40, 0.10, 0.05, 0.20, 0.25]
GAINS_QA_THIRD = [0.45, 0.40, 0.10, 0.05, 0.42, 0.25]


@pytest.mark.parametrize("step,step_lo,expected", [
    ([0.2, 0.1, 0.1, 0.05], [0.1, 0.05, 0.02, 0.01], "supported"),
    ([0.2, 0.1, 0.1, 0.02], [0.1, 0.05, 0.02, -0.02], "partly supported"),
    ([0.2, 0.1, 0.1, -0.01], [0.1, 0.05, 0.02, -0.05], "not supported"),
])
def test_h13a(step, step_lo, expected):
    a = _analysis(step, step_lo, [0.1] * 4, 0.1, 0.05, GAINS_QA_FIRST, [0.1] * 6, [0.0] * 6, [0.04] * 6)
    assert verdicts(a)["H1.3a"][0] == expected


@pytest.mark.parametrize("eml,eml_lo,expected", [
    (0.12, 0.05, "supported"), (0.05, -0.02, "partly supported"), (-0.01, -0.08, "not supported")])
def test_h13b(eml, eml_lo, expected):
    a = _analysis([0.1] * 4, [0.05] * 4, [0.15, 0.1, 0.05, 0.02], eml, eml_lo, GAINS_QA_FIRST, [0.1] * 6,
                  [0.0] * 6, [0.04] * 6)
    assert verdicts(a)["H1.3b"][0] == expected


@pytest.mark.parametrize("gains,qa_lo,expected", [
    (GAINS_QA_FIRST, 0.2, "supported"),
    (GAINS_QA_FIRST, -0.01, "partly supported"),       # largest, but its CI includes 0
    (GAINS_QA_SECOND, 0.2, "partly supported"),
    (GAINS_QA_THIRD, 0.2, "not supported"),
])
def test_h13c(gains, qa_lo, expected):
    lo = [0.1] * 6
    lo[1] = qa_lo
    a = _analysis([0.1] * 4, [0.05] * 4, [0.1] * 4, 0.1, 0.05, gains, lo, [0.0] * 6, [0.04] * 6)
    assert verdicts(a)["H1.3c"][0] == expected


@pytest.mark.parametrize("gain,hi,expected", [
    (0.01, 0.04, "supported"), (0.01, 0.07, "partly supported"), (0.06, 0.12, "not supported")])
def test_h13d(gain, hi, expected):
    last, last_hi = [0.0] * 6, [0.04] * 6
    last[2], last_hi[2] = gain, hi                     # extraction is category 2
    a = _analysis([0.1] * 4, [0.05] * 4, [0.1] * 4, 0.1, 0.05, GAINS_QA_FIRST, [0.1] * 6, last, last_hi)
    assert verdicts(a)["H1.3d"][0] == expected


def _scores():
    return pd.DataFrame([
        {"record_id": "r1", "model_id": "a", "item_id": "g1", "category": "grounded", "score": 0.2, "answerable": True},
        {"record_id": "r2", "model_id": "a", "item_id": "g2", "category": "grounded", "score": 0.0, "answerable": False},
        {"record_id": "r3", "model_id": "a", "item_id": "g3", "category": "grounded", "score": 0.0, "answerable": True},
        {"record_id": "r4", "model_id": "a", "item_id": "q1", "category": "qa", "score": 1.0, "answerable": None},
    ])


def test_containment_rescore_changes_only_answerable_grounded_items():
    items = {"g1": {"gold": {"answers": ["Oxygen"]}}, "g2": {"gold": {"answers": []}},
             "g3": {"gold": {"answers": ["Lek"]}}, "q1": {"gold": {"aliases": ["x"]}}}
    texts = {"r1": "Oxygen is more soluble in water than nitrogen is.", "r2": "four",
             "r3": "unanswerable", "r4": "x"}
    out = containment_rescore(_scores(), texts, items)
    assert list(out["score"]) == [1.0, 0.0, 0.0, 1.0]   # full sentence now credited; abstention still 0


def test_score_matrix_excludes_items_and_requires_pairing():
    df = pd.concat([_scores(), _scores().assign(model_id="b", record_id=lambda d: d["record_id"] + "b")])
    S, cats, ids = score_matrix(df, ["a", "b"], exclude=["g2"])
    assert "g2" not in ids and S.shape == (3, 2)
    assert list(cats) == ["qa", "grounded", "grounded"]          # ordered by category
    with pytest.raises(ValueError, match="paired"):
        score_matrix(df[~((df["model_id"] == "b") & (df["item_id"] == "g1"))], ["a", "b"])


def test_disagreements_count_wins_and_uninformative_items():
    cats = np.array(["qa"] * 5)
    S = np.array([[1, 1, 1],      # all right: no information
                  [0, 0, 0],      # all wrong: no information
                  [0, 0, 1],      # only the largest wins
                  [0, 1, 0],      # only the second-largest wins
                  [0, 1, 1]], dtype=float)
    (r,) = disagreements(S, cats)
    assert (r["largest_wins"], r["second_wins"], r["all_right"], r["all_wrong"]) == (1, 1, 1, 1)
    assert r["second_score"] == pytest.approx(0.6)
