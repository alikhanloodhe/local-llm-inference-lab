import json
import math

import numpy as np
import pytest
import yaml

from lab.analysis import decoding as D

mx = pytest.importorskip("mlx.core")


def test_step_stats_worked_example():
    # z = (2, 1, 0): p = 0.665, 0.245, 0.090 at T = 1; 0.867 at T = 0.5; 0.506 at T = 2 (module docstring)
    st = D.step_stats(mx.array([[2.0, 1.0, 0.0]]), [0], temps=[0.5, 1.0, 2.0])
    assert st["p_token"][0] == pytest.approx(0.6652, abs=1e-4)
    assert st["p_top2"][0] == pytest.approx(0.2447, abs=1e-4)
    assert st["is_argmax"] == [True]
    p = np.array([0.6652, 0.2447, 0.0900])
    assert st["entropy"][0] == pytest.approx(-(p * np.log(p)).sum(), abs=1e-3)
    # p = 0.5: the 2nd token has 0.665 of the mass above it -> dropped; p = 0.9: 3rd has 0.910 above -> dropped
    assert st["nucleus_0.5"] == [1] and st["nucleus_0.9"] == [2]
    assert math.exp(st["logp_sum"]["0.5"]) == pytest.approx(0.8668, abs=1e-4)
    assert math.exp(st["logp_sum"]["2.0"]) == pytest.approx(0.5065, abs=1e-4)
    assert st["entropy_mean"]["0.5"] < st["entropy_mean"]["1.0"] < st["entropy_mean"]["2.0"]


def test_nucleus_matches_mlx_lm_top_p():
    from mlx_lm.sample_utils import apply_top_p

    rng = np.random.default_rng(0)
    z = mx.array(rng.normal(0, 3, size=(20, 500)).astype(np.float32))
    st = D.step_stats(z, [0] * 20, temps=[1.0], top_ps=(0.5, 0.9))
    lp = z - mx.logsumexp(z, axis=-1, keepdims=True)
    for q in (0.5, 0.9):
        kept = [int(mx.isfinite(apply_top_p(lp[i:i + 1], q)).sum()) for i in range(20)]
        assert st[f"nucleus_{q:g}"] == kept


def test_teacher_forced_logits_align_with_output_tokens():
    vocab = 20

    def model(x):        # predicts "previous token + 1" at every position
        nxt = (np.array(x[0]) + 1) % vocab
        return mx.array(np.eye(vocab, dtype=np.float32)[nxt] * 10)[None]

    prompt, out = [3, 4, 5], [6, 7, 8, 9]
    logits = D.teacher_forced_logits(model, prompt, out)
    assert logits.shape == (4, vocab)
    assert D.step_stats(logits, out, temps=[1.0])["is_argmax"] == [True] * 4


def test_predicted_identical_expected_and_interval():
    r = D.predicted_identical(np.log([1.0, 1e-300]), n_seeds=5)
    assert r["expected"] == pytest.approx(0.5)
    assert r["lo"] == pytest.approx(0.5) and r["hi"] == pytest.approx(0.5)     # no randomness at p = 0 or 1
    r = D.predicted_identical(np.log([0.5] * 100), n_seeds=5)
    assert r["lo"] < 0.5 < r["hi"] and r["hi"] - r["lo"] < 0.15


def test_bootstrap_diff_and_diversity_helpers():
    draws = D.stratified_bootstrap_diff(np.full(6, 0.9), np.full(6, 0.7), ["a", "a", "b", "b", "b", "c"], 200, 0)
    assert np.allclose(draws, 0.2)
    assert D.first_divergence([1, 2, 3], [1, 2, 3]) is None
    assert D.first_divergence([1, 2, 3], [1, 5, 3]) == 1
    assert D.first_divergence([1, 2], [1, 2, 3]) == 2
    assert D.identical_share(["a", "b", "a", "a"], "a") == 0.75
    assert D.distinct_outputs(["a", "b", "a"]) == 2
    assert D.majority_vote([3, 5, 5, 3, None]) == 3          # tie: the answer seen first
    assert D.majority_vote([None, 4, 7, 7]) == 7
    assert D.majority_vote([None, None]) is None


def _rec(model, pid, cat, p_greedy, n):
    lp = {str(t): n * math.log(p_greedy) / t for t in (0.3, 0.7, 1.0, 1.3)}   # rough: sharper at low T
    lp = {k: min(v, 0.0) for k, v in lp.items()}
    return {"model_id": model, "prompt_id": pid, "category": cat, "finish_reason": "stop", "n_tokens": n,
            "text": f"{model}-{pid}", "p_token": [p_greedy] * n, "p_top1": [p_greedy] * n, "p_top2": [1 - p_greedy] * n,
            "entropy": [0.3] * n, "is_argmax": [True] * n, "nucleus_0.5": [1] * n, "nucleus_0.9": [2] * n,
            "logp_sum": lp, "entropy_mean": {str(t): 0.1 * t for t in (0.3, 0.7, 1.0, 1.3)}}


def test_render_from_stored_files(tmp_path):
    from lab.experiments import e3_predict as E

    cfg = {"name": "e3_predict", "source_run": "x", "models": ["s", "l"], "temperatures": [0.3, 0.7, 1.0, 1.3],
           "n_seeds": 5, "confidence_check": ["s", "l"], "bootstrap": {"n": 500, "seed": 0}}
    (tmp_path / "config.yaml").write_text(yaml.safe_dump({"config_hash": "abc", **cfg}))
    rng = np.random.default_rng(1)
    with (tmp_path / "records.jsonl").open("w") as f:
        for i in range(12):
            cat = ["math", "qa", "extraction"][i % 3]
            n = {"math": 300, "qa": 5, "extraction": 60}[cat]
            for m, base in (("s", 0.95), ("l", 0.98)):
                f.write(json.dumps(_rec(m, f"{cat}-{i}", cat, min(base + rng.normal(0, 0.005), 0.999), n)) + "\n")
    z = [3.0, 2.8, 1.0, 0.5, 0.0, -1.0, -1.5, -2.0]
    lse = {str(t): float(np.log(np.exp(np.array(z) / t).sum())) for t in (1.0, 0.3, 0.7, 1.3)}
    (tmp_path / "mechanism.json").write_text(json.dumps(
        {"model_id": "l", "prompt_id": "math-0", "step": 12, "rule": "auto", "prefix_tail": "so the total is",
         "greedy_token": " $", "tokens": [" $", " ", "\n", "a", "b", "c", "d", "e"], "logits": z, "logsumexp": lse}))
    text = E.render(tmp_path).read_text()
    assert "**supported**" in text                      # l is more confident than s on every item
    pred = json.loads((tmp_path / "predictions.json").read_text())
    qa, math_ = pred["identical"]["l"]["1.0"]["qa"]["expected"], pred["identical"]["l"]["1.0"]["math"]["expected"]
    assert qa > math_                                    # short answers repeat more often than long ones
    assert (tmp_path / "predicted_identical.png").exists() and (tmp_path / "mechanism_distribution.png").exists()


def test_mechanism_step_rule_skips_two_way_ties():
    from lab.experiments.e3_predict import choose_step

    # step 0: exact 50/50 tie (no tail) -> excluded; step 2: top 0.55 with a 0.25 tail -> chosen over step 1 (0.8)
    j, d = choose_step([0.5, 0.8, 0.55], [0.5, 0.05, 0.2])
    assert j == 2 and d == pytest.approx(0.05)
    assert choose_step([0.99], [0.01]) == (None, np.inf)
