import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from lab.experiments import e4_predict as E4  # noqa: E402

SETTINGS = [{"name": "T1.3", "temperature": 1.3}, {"name": "p0.9", "temperature": 1.3, "top_p": 0.9},
            {"name": "k10", "temperature": 1.3, "top_k": 10}, {"name": "k40", "temperature": 1.3, "top_k": 40}]


def test_worked_example_from_docstring():
    # top token 0.99, 39 runners-up at 0.00025 each, 160 more sharing the last 0.00025 (all "unlikely")
    p = np.array([0.99] + [0.00025] * 39 + [0.00025 / 160] * 160)
    st = E4.step_risk(mx.array(np.log(p)[None].astype(np.float32)), SETTINGS)
    w = p ** (1 / 1.3)
    assert st["mass"]["k40"][0] == pytest.approx(w[1:40].sum() / w[:40].sum(), rel=1e-3)     # ~6%
    assert st["mass"]["k40"][0] == pytest.approx(0.063, abs=0.003)
    assert st["mass"]["p0.9"][0] == pytest.approx(0.0, abs=1e-7)                              # keeps the top token only
    assert st["mass"]["T1.3"][0] > st["mass"]["k40"][0] > st["mass"]["k10"][0] > 0
    assert st["nucleus_0.9"] == [1] and st["nucleus_0.9_tfirst"] == [1]       # top still holds 0.93 after T = 1.3
    # a less confident step: top 0.92 keeps 1 token in mlx-lm's order, but T = 1.3 first drops it to ~0.80 -> more kept
    q = np.array([0.92] + [0.08 / 199] * 199)
    st2 = E4.step_risk(mx.array(np.log(q)[None].astype(np.float32)), SETTINGS)
    assert st2["nucleus_0.9"] == [1] and st2["nucleus_0.9_tfirst"][0] > 1


def test_mass_matches_mlx_lm_sampler_frequencies():
    from mlx_lm.sample_utils import make_sampler

    rng = np.random.default_rng(0)
    z = rng.normal(0, 2.5, size=(3, 400)).astype(np.float32)
    z[:, 0] += 6.0                                             # a confident top token with a long tail
    lp = mx.array(z) - mx.logsumexp(mx.array(z), axis=-1, keepdims=True)
    st = E4.step_risk(mx.array(z), SETTINGS)
    junk = np.array(mx.exp(lp)) < E4.UNLIKELY
    n = 20000
    for s in SETTINGS:
        sampler = make_sampler(temp=s["temperature"], top_p=s.get("top_p", 0.0), top_k=s.get("top_k", 0))
        for i in range(3):
            mx.random.seed(i)
            draws = np.array(sampler(mx.broadcast_to(lp[i:i + 1], (n, 400))))
            freq = junk[i][draws].mean()
            assert freq == pytest.approx(st["mass"][s["name"]][i], abs=4 * np.sqrt(0.25 / n) + 1e-3), s["name"]


def test_expected_and_p_any():
    st = E4.step_risk(mx.array(np.log(np.array([[0.99] + [0.01 / 99] * 99] * 3, dtype=np.float32))),
                      [{"name": "T1", "temperature": 1.0}])
    m = st["mass"]["T1"][0]
    assert m == pytest.approx(0.01, abs=1e-4)
    assert st["expected"]["T1"] == pytest.approx(3 * m, rel=1e-4)
    assert st["p_any"]["T1"] == pytest.approx(1 - (1 - m) ** 3, rel=1e-3)


def test_order_violations_with_ties():
    from lab.analysis.truncation import order_violations

    risk = {"a": 3.0, "b": 2.0, "c": 0.1, "d": 0.0}
    assert order_violations(risk, {"a": 0.9, "b": 0.5, "c": 0.0, "d": 0.02}) == []          # c vs d within 3 points
    assert order_violations(risk, {"a": 0.4, "b": 0.5, "c": 0.0, "d": 0.0}) == [("a", "b")]


def test_truncation_report_end_to_end(tmp_path, monkeypatch):
    import json

    import yaml

    from lab.analysis import truncation as TR
    from lab.core.config import ROOT
    from lab.evaluation.datasets import load_items

    items = load_items(ROOT / "datasets/manifests/core_v1.json", "all", ["math", "qa"])[:30]
    monkeypatch.setattr(TR, "RUNS", tmp_path)

    def ans(it, good):
        if not good:
            return "ok 保险公司 Number 语言 混合 文字" * 20
        return f"Final answer: {it['gold']['answer']:g}" if it["category"] == "math" else it["gold"]["aliases"][0]

    def rec(it, t, good, seed, p=1.0, k=0):
        return {"is_warmup": False, "model_id": "m", "prompt_id": it["id"], "temperature": t, "top_p": p, "top_k": k,
                "seed": seed, "text": ans(it, good), "finish_reason": "stop" if good else "length", "output_tokens": 9}

    def write(run, recs):
        (tmp_path / run).mkdir()
        (tmp_path / run / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))

    write("g", [rec(it, 0.0, True, 1) for it in items])
    write("ref", [rec(it, 1.3, s > 3, s) for it in items for s in range(5)])            # 80% derail
    e4 = []
    for it in items:
        for s in range(5):
            e4 += [rec(it, 1.3, True, s, p=0.5), rec(it, 1.3, True, s, p=0.9),
                   rec(it, 1.3, s > 1, s, k=10), rec(it, 1.3, s > 2, s, k=40)]            # 40% / 60% derail
    write("e4", e4)
    names = ["T1.3", "T1.3 top-k 40", "T1.3 top-k 10", "T1.3 top-p 0.9", "T1.3 top-p 0.5"]
    risk = dict(zip(names, [3.0, 2.3, 1.4, 0.1, 0.0]))
    (tmp_path / "pa").mkdir()
    (tmp_path / "pa" / "predictions.json").write_text(json.dumps(
        {"risk": {n: {"all": {"expected": r}} for n, r in risk.items()}, "order": names}))
    cfg = {"analysis": "e4_test", "model": "m", "greedy_run": "g", "reference_run": "ref", "sampling_run": "e4",
           "predict_run": "pa", "manifest": "datasets/manifests/core_v1.json", "categories": ["math", "qa"],
           "bootstrap": {"n": 300, "seed": 0}, "audit_n": 2, "audit_notes": ["read by hand"]}
    (tmp_path / "e4.yaml").write_text(yaml.safe_dump(cfg))
    out = TR.run_truncation(tmp_path / "e4.yaml", out_root=tmp_path / "analysis")
    s = json.loads((out / "summary.json").read_text())
    assert s["verdicts"] == {"H4.1": "supported", "H4.2": "supported", "H4.3": "supported"}
    assert s["accuracy"]["T1.3 top-p 0.9"] == 1.0 and abs(s["accuracy"]["T1.3"] - 0.2) < 1e-9
    text = (out / "report.md").read_text()
    assert "read by hand" in text and (out / "truncation.png").exists() and (out / "audit.md").exists()
