import json

import pytest

import lab.analysis.kv_precision as kp
from lab.analysis.kv_precision import crossover, needle_outcome


def test_needle_outcomes():
    assert needle_outcome("The code is K7MXQ2P.", "K7MXQ2P") == "correct"
    assert needle_outcome("K7MXQ2B", "K7MXQ2P") == "forgot"                     # a different code-shaped string
    assert needle_outcome("The text does not mention a secret code.", "K7MXQ2P") == "no code"
    assert needle_outcome("   ", "K7MXQ2P") == "broke"
    assert needle_outcome("", "K7MXQ2P") == "broke"
    assert needle_outcome("ののののののの", "K7MXQ2P") == "broke"                # unreadable
    assert needle_outcome("k7mxq2p", "K7MXQ2P") == "no code"                    # case-sensitive, as written


def test_crossover_rule():
    L = [128, 512, 1024, 2048, 4096]
    assert crossover(L, [0.3, 0.2, 0.1, -0.1, -0.3]) == (1536.0, "interpolated")
    assert crossover(L, [0.3, -0.1, -0.2, -0.3, -0.4])[0] == 1024              # already faster before 1k
    assert crossover(L, [0.1, 0.2, 0.3, 0.4, 0.5])[0] is None
    assert crossover(L, [0.3, -0.1, 0.2, -0.2, -0.3]) == (pytest.approx(1024 + 1024 * 0.2 / 0.4), "interpolated")


def test_e6_report_from_synthetic_runs(tmp_path, monkeypatch):
    """8-bit identical to bf16; 4-bit loses needles only at 16k; 4-bit faster past ~3k; memory spike inside bounds."""
    import yaml

    from lab.evaluation.datasets import load_items
    from lab.core.config import ROOT

    runs = tmp_path / "runs"
    needles = load_items(ROOT / "datasets/manifests/context_v1.json", "all", ["needle"])
    maths = load_items(ROOT / "datasets/manifests/e10_math_v1.json")

    def rec(**kw):
        return {"model_id": "qwen7b-q4", "is_warmup": False, "finish_reason": "stop", "output_tokens": 5,
                "output_token_ids": [1, 2, 3], **kw}

    nd = []
    for it in needles:
        L = it["gold"]["prompt_tokens"]
        for b in (None, 8, 4):
            wrong = b == 4 and L == 16384 and int(it["id"][-2:]) < 15
            nd.append(rec(prompt_id=it["id"], kv_bits=b, prompt_tokens=L,
                          text="ZZZZZZZ" if wrong else f"The code is {it['gold']['answer']}."))
    mt = [rec(prompt_id=it["id"], kv_bits=b, text=f"Final answer: {it['gold']['answer']}")
          for it in maths for b in (8, 4)]
    bf = [rec(prompt_id=it["id"], condition="c1_text_reasoning", kv_bits=None, text=f"Final answer: {it['gold']['answer']}")
          for it in maths]
    lens = [128, 512, 1024, 2048, 4096, 8192, 16384]
    peak_extra = {4096: 0.5e9, 8192: 1.0e9, 16384: 2.0e9}
    sp = []
    for L in lens:
        for b, kvb in ((None, 57344), (8, 30464), (4, 16128)):
            step = 18 + L * kvb / 236e9 * 1000 + (0.0 if b is None else 0.3)
            for r in range(3):
                sp.append(rec(prompt_id=f"ctx-{L}-0", kv_bits=b, prompt_tokens=L, repetition=r, decode_tps=1000 / step,
                              ttft_s=L / 500, active_memory_bytes=4e9 + kvb * L,
                              peak_memory_bytes=5e9 + (0 if b is None else peak_extra.get(L, 0))))
    for name, recs in (("needle", nd), ("math", mt), ("bf16", bf), ("repro", bf[:10]), ("speed", sp)):
        (runs / name).mkdir(parents=True)
        (runs / name / "records.jsonl").write_text("".join(json.dumps(x) + "\n" for x in recs))
    pred = {"e6": {"model_id": "qwen7b-q4", "kv_bytes_per_token": {"16": 57344, "8": 30464, "4": 16128},
                   "crossover": [{"bits": 8, "crossover_L": 3000.0}, {"bits": 4, "crossover_L": 2000.0}],
                   "memory": [{"L": L, "bits": b, "extra_peak_low": 0.2e9 * L / 4096, "extra_peak_high": 1.5e9 * L / 4096}
                              for L in (4096, 8192, 16384) for b in (8, 4)]}}
    (runs / "pred").mkdir()
    (runs / "pred" / "predictions.json").write_text(json.dumps(pred))
    (runs / "abl").mkdir()
    (runs / "abl" / "ablation.json").write_text(json.dumps({"gold": {}, "results": [
        {"variant": v, "prompt_id": p, "text": "ok" if v != "fake 4-bit K only" else "two two"}
        for v in ("bf16", "fake 4-bit K only", "fake 4-bit V only") for p in ("a", "b")]}))
    monkeypatch.setattr(kp, "RUNS", runs)
    cfg = tmp_path / "e6.yaml"
    cfg.write_text(yaml.safe_dump({"analysis": "e6_test", "speed_run": "speed", "needle_run": "needle", "math_run": "math",
                                   "math_bf16_run": "bf16", "repro_run": "repro", "predict_run": "pred",
                                   "ablation_run": "abl", "bootstrap": {"n": 2000, "seed": 0}}))
    out = kp.run_kv(cfg, out_root=tmp_path / "out")
    s = json.loads((out / "summary.json").read_text())
    assert {h: x[0] for h, x in s["verdicts"].items()} == {"H6.1": "supported", "H6.2": "supported", "H6.3": "supported"}
    assert s["repro"] == {"n": 10, "identical": 10}
    assert s["needle"]["4@16384"]["diff"] == pytest.approx(-0.5)
    report = (out / "report.md").read_text()
    assert "| 16,384 | 4-bit | 15/30 | 15 | 0 | 0 |" in report and "**pass**" in report
    assert "| fake 4-bit K only | 0/2 |" in report and "| fake 4-bit V only | 2/2 |" in report
    assert (out / "needle.png").exists() and (out / "speed_memory.png").exists()
