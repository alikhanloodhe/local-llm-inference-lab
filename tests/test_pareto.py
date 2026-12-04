import pandas as pd
import pytest

from lab.analysis import pareto


def test_frontier_basic():
    pts = {"tiny": (0.3, 0.2), "small": (1.0, 0.5), "big_worse": (4.0, 0.45), "big": (8.0, 0.7), "huge": (16.0, 0.69)}
    assert pareto.frontier(pts) == ["tiny", "small", "big"]


def test_frontier_ties():
    # same memory: only the more accurate one; same accuracy: only the smaller one
    pts = {"a": (2.0, 0.60), "b": (2.0, 0.62), "c": (3.0, 0.62), "d": (4.0, 0.7)}
    assert pareto.frontier(pts) == ["b", "d"]


def test_all_scores_rejects_duplicates_and_item_mismatch(monkeypatch):
    frames = {
        "r1": pd.DataFrame({"model_id": ["m1", "m1"], "item_id": ["i1", "i2"], "score": [1, 0], "category": ["qa"] * 2}),
        "r2": pd.DataFrame({"model_id": ["m1", "m1"], "item_id": ["i1", "i2"], "score": [1, 1], "category": ["qa"] * 2}),
        "r3": pd.DataFrame({"model_id": ["m2"], "item_id": ["i1"], "score": [1], "category": ["qa"]}),
        "r4": pd.DataFrame({"model_id": ["m2", "m2"], "item_id": ["i1", "i2"], "score": [0, 1], "category": ["qa"] * 2}),
    }
    monkeypatch.setattr(pareto, "load_scores", lambda d: frames[d.name])
    with pytest.raises(ValueError, match="two eval runs"):
        pareto.all_scores(["r1", "r2"])
    with pytest.raises(ValueError, match="different items"):
        pareto.all_scores(["r1", "r3"])
    assert len(pareto.all_scores(["r1", "r4"])) == 4
