"""M3 Task 6a: E2 quality analysis. Agreement, paired differences and H2.4/H2.5 verdicts on synthetic data."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from lab.analysis.quantization import agreement, category_drop, diff, estimates, first_divergence, verdicts

CATS = ["math", "qa", "extraction", "summarization", "grounded", "instruction"]
MODELS = ["bf16", "q8", "q6", "q4", "q3", "3b-bf16"]
TESTS = {"reference": "bf16", "H2.4a": "q8", "H2.4b": "q4", "H2.4c": "q3", "H2.4d": "q3",
         "H2.4e": ["q8", "q6", "q4", "q3"], "H2.5": ["q4", "3b-bf16"]}


def test_first_divergence():
    assert first_divergence([1, 2, 3], [1, 2, 3]) is None
    assert first_divergence([1, 2, 3], [1, 9, 3]) == 1
    assert first_divergence([1, 2], [1, 2, 3]) == 2           # a strict prefix diverges where it ends


def test_agreement_counts_identical_texts_and_divergence_positions():
    texts = pd.DataFrame([
        {"model_id": "ref", "item_id": "a", "record_id": "1", "text": "x y z"},
        {"model_id": "ref", "item_id": "b", "record_id": "2", "text": "x y z"},
        {"model_id": "q", "item_id": "a", "record_id": "3", "text": "x y z"},
        {"model_id": "q", "item_id": "b", "record_id": "4", "text": "x w z"},
    ])
    a = agreement(texts, "ref", "q", str.split)
    assert (a["identical"], a["n"], a["share"]) == (1, 2, 0.5)
    assert a["first_divergence_median"] == 1 and a["identical_items"] == ["a"]


def _est(columns: dict[str, np.ndarray], n_per: int = 25):
    cats = np.repeat(CATS, n_per)
    S = np.column_stack([columns[m] for m in MODELS])
    return estimates(S, cats, MODELS, n_boot=2000, seed=0), cats


def _flip(base: np.ndarray, cats: np.ndarray, per_cat: dict[str, int]) -> np.ndarray:
    """Copy of base with the first k correct items of each category set to 0."""
    out = base.copy()
    for c, k in per_cat.items():
        rows = [i for i in np.flatnonzero(cats == c) if out[i] == 1][:k]
        out[rows] = 0
    return out


def _scenario():
    cats = np.repeat(CATS, 25)
    bf16 = np.ones(len(cats))
    bf16[np.flatnonzero(cats == "summarization")[:10]] = 0       # some headroom
    cols = {"bf16": bf16, "q8": bf16.copy(),
            "q6": _flip(bf16, cats, {"qa": 1}),
            "q4": _flip(bf16, cats, {"qa": 1, "math": 1}),
            "q3": _flip(bf16, cats, {"math": 8, "qa": 5, "grounded": 4, "instruction": 3, "summarization": 2}),
            "3b-bf16": _flip(bf16, cats, {"math": 5, "qa": 10, "grounded": 6, "instruction": 6})}
    return cols


def _agree(shares):
    return {m: {"share": s} for m, s in zip(["q8", "q6", "q4", "q3"], shares)}


def test_verdicts_on_a_known_scenario():
    est, _ = _est(_scenario())
    v = verdicts(est, _agree([0.9, 0.7, 0.5, 0.2]), TESTS)
    assert v["H2.4a"][0] == "supported"           # identical to bf16: CI = [0, 0]
    assert v["H2.4b"][0] == "supported"           # tiny loss
    assert v["H2.4c"][0] == "supported"           # clear loss, CI below 0
    assert v["H2.4d"][0] == "supported"           # math drops most (8/25); extraction does not drop
    assert v["H2.4e"][0] == "supported"
    assert v["H2.5"][0] == "supported"


def test_h24d_and_h24e_partial_cases():
    cols = _scenario()
    cats = np.repeat(CATS, 25)
    cols["q3"] = _flip(cols["bf16"], cats, {"qa": 8, "math": 3, "extraction": 6})   # QA drops most, extraction 2nd
    est, _ = _est(cols)
    assert verdicts(est, _agree([0.9, 0.7, 0.5, 0.2]), TESTS)["H2.4d"][0] == "not supported"
    cols["q3"] = _flip(cols["bf16"], cats, {"math": 8, "qa": 2, "extraction": 6})   # math top, extraction 2nd-largest
    est, _ = _est(cols)
    assert verdicts(est, _agree([0.9, 0.7, 0.5, 0.2]), TESTS)["H2.4d"][0] == "partly supported"
    assert verdicts(est, _agree([0.9, 0.5, 0.6, 0.2]), TESTS)["H2.4e"][0] == "partly supported"
    assert verdicts(est, _agree([0.2, 0.5, 0.6, 0.9]), TESTS)["H2.4e"][0] == "not supported"


def test_paired_difference_and_category_drop():
    est, _ = _est(_scenario())
    d, lo, hi = diff(est, "q8", "bf16")
    assert d == lo == hi == 0                      # identical item scores: every draw gives exactly 0
    drop = category_drop(est, "bf16", "q3")
    assert drop["math"][0] == pytest.approx(8 / 25) and drop["extraction"][0] == 0


def test_h24d_no_drop_anywhere_is_not_support():
    cols = _scenario()
    cols["q3"] = cols["bf16"].copy()
    est, _ = _est(cols)
    assert verdicts(est, _agree([0.9, 0.7, 0.5, 0.2]), TESTS)["H2.4d"][0] == "partly supported"   # only extraction holds
