import json
import math

import numpy as np
import pandas as pd
import pytest
import yaml

from lab.experiments import perplexity as P

mx = pytest.importorskip("mlx.core")


def test_window_nll_uniform_logits_give_ln_vocab():
    vocab = 50
    model = lambda x: mx.zeros((1, x.shape[1], vocab))     # every token has p = 1/50
    nll, n = P.window_nll(model, list(range(10)))
    assert n == 9
    assert nll / n == pytest.approx(math.log(vocab), rel=1e-6)


def test_window_nll_worked_example_perplexity_4():
    # true next tokens get p = 0.5, 0.25, 0.125 -> mean -ln p = 1.386 -> perplexity 4
    tokens = [0, 1, 2, 3]
    probs = [0.5, 0.25, 0.125]

    def model(x):
        rows = []
        for i, p in enumerate(probs):
            row = np.full(4, (1 - p) / 3)
            row[tokens[i + 1]] = p
            rows.append(np.log(row))
        return mx.array(np.array(rows, dtype=np.float32))[None]

    nll, n = P.window_nll(model, tokens)
    assert math.exp(nll / n) == pytest.approx(4.0, rel=1e-5)


def test_make_windows_non_overlapping_and_checks_length():
    w = P.make_windows(list(range(10)), 3, 3)
    assert w == [[0, 1, 2], [3, 4, 5], [6, 7, 8]]
    with pytest.raises(ValueError):
        P.make_windows(list(range(5)), 3, 2)


def _records(nll_per_token: dict[str, float], n_windows=20, n=99, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.normal(0, 0.3, n_windows)            # shared window difficulty: pairing removes it
    rows = []
    for m, v in nll_per_token.items():
        for w in range(n_windows):
            rows.append({"model_id": m, "window": w, "nll_sum": (v + base[w] + rng.normal(0, 0.002)) * n,
                         "n_tokens": n, "seconds": 0.1})
    return rows


FAM = {"bf16": 2.0, "q8": 2.0005, "q6": 2.003, "q4": 2.05, "q3": 2.25, "s16": 2.2, "s8": 2.2008, "s4": 2.27}
TESTS = {"H2.6a": [["bf16", "q8", "q6", "q4", "q3"], ["s16", "s8", "s4"]],
         "H2.6b": {"reference": "bf16", "q4": "q4", "q3": "q3"}, "H2.6c": ["q4", "s16"]}


def test_verdicts_supported_and_not():
    df = pd.DataFrame(_records(FAM))
    point, draws = P.mean_nll(df), P.bootstrap(df, 2000, 0)
    v = P.verdicts(point, draws, {"noise_ratio_3_over_4": 4.4}, TESTS)
    assert v["H2.6a"]["verdict"] == "supported"
    assert v["H2.6b"]["ratio"] == pytest.approx(5.0, rel=0.05)
    assert v["H2.6b"]["verdict"] == "supported"
    assert v["H2.6c"]["verdict"] == "supported"
    # the ratio is far outside the factor-2 band -> partly; a 3B model better than 7B 4-bit -> not supported
    v = P.verdicts(point, draws, {"noise_ratio_3_over_4": 20.0}, {**TESTS, "H2.6c": ["q3", "bf16"]})
    assert v["H2.6b"]["verdict"] == "partly supported"
    assert v["H2.6c"]["verdict"] == "not supported"


def test_verdict_order_broken_is_partly():
    df = pd.DataFrame(_records({**FAM, "q8": 1.999}))          # 8-bit slightly below bf16
    point, draws = P.mean_nll(df), P.bootstrap(df, 500, 0)
    assert P.verdicts(point, draws, {"noise_ratio_3_over_4": 4.4}, TESTS)["H2.6a"]["verdict"] == "partly supported"


def test_render_from_stored_files(tmp_path):
    cfg = {"dataset": {"repo": "x/wikitext", "revision": "abc123def4567"}, "window": 100, "n_windows": 20,
           "bootstrap": {"n": 500, "seed": 0}, "tests": TESTS,
           "families": {"7B": {"reference": "bf16", "models": ["bf16", "q8", "q6", "q4", "q3"], "side": [],
                               "bits": {"bf16": 16, "q8": 8, "q6": 6, "q4": 4, "q3": 3}},
                        "3B": {"reference": "s16", "models": ["s16", "s8", "s4"], "side": [],
                               "bits": {"s16": 16, "s8": 8, "s4": 4}}}}
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(cfg))
    (tmp_path / "predictions.json").write_text(json.dumps(
        {"noise_mse": {"8": 3e-5, "6": 5e-4, "4": 8.5e-3, "3": 3.7e-2}, "noise_ratio_3_over_4": 4.35,
         "noise_layers": [0, 7], "token_hash": "abcd"}))
    with (tmp_path / "records.jsonl").open("w") as f:
        for r in _records(FAM):
            f.write(json.dumps(r) + "\n")
    text = P.render(tmp_path).read_text()
    assert "| H2.6a |" in text and "**supported**" in text
    assert (tmp_path / "perplexity_vs_bits.png").exists()
    assert json.loads((tmp_path / "summary.json").read_text())["models"]["q3"]["bits"] == 3
