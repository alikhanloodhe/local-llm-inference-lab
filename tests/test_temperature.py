import json

import numpy as np
import pytest
import yaml

from lab.analysis import temperature as TA
from lab.core.config import ROOT
from lab.evaluation.datasets import load_items

MANIFEST = "datasets/manifests/core_v1.json"


def _answer(item, right: bool, variant: int) -> str:
    if item["category"] == "math":
        v = item["gold"]["answer"] if right else item["gold"]["answer"] + 1
        return f"Working {variant}.\nFinal answer: {v:g}"
    return (item["gold"]["aliases"][0] if right else "no idea") + " " * variant


def _write(run_dir, recs):
    run_dir.mkdir(parents=True)
    with (run_dir / "records.jsonl").open("w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")


def test_temperature_report_end_to_end(tmp_path, monkeypatch):
    items = load_items(ROOT / MANIFEST, "all", ["math", "qa"])[:40]
    monkeypatch.setattr(TA, "RUNS", tmp_path)
    temps = [0.3, 0.7, 1.0, 1.3]
    models = ["small", "large"]
    rng = np.random.default_rng(0)
    base = {"is_warmup": False, "finish_reason": "stop", "output_tokens": 10}
    greedy, samples = [], []
    for m in models:
        for it in items:
            greedy.append({**base, "model_id": m, "prompt_id": it["id"], "temperature": 0.0, "seed": 1234,
                           "text": _answer(it, True, 0), "output_token_ids": [1, 2, 3]})
            for t in temps:
                # the small model loses accuracy fast with T, the large one barely
                p_wrong = t * (0.4 if m == "small" else 0.05) if t > 0.5 else 0.0
                for s in range(5):
                    wrong = rng.random() < p_wrong
                    variant = 0 if rng.random() < 0.5 else s + 1             # half the samples reworded
                    samples.append({**base, "model_id": m, "prompt_id": it["id"], "temperature": t, "seed": 1234 + s,
                                    "text": _answer(it, not wrong, variant), "output_token_ids": [1, 2, 3 + variant]})
    _write(tmp_path / "g", greedy)
    _write(tmp_path / "s", samples)
    pred = {"identical": {m: {str(t): {c: {"expected": 0.5, "lo": 0.3, "hi": 0.7} for c in ("all", "math", "qa")}
                              for t in temps} for m in models}}
    (tmp_path / "p").mkdir()
    (tmp_path / "p" / "predictions.json").write_text(json.dumps(pred))
    cfg = {"analysis": "e3_test", "greedy_run": "g", "sampling_run": "s", "predict_run": "p", "manifest": MANIFEST,
           "categories": ["math", "qa"], "models": models, "bootstrap": {"n": 500, "seed": 0}, "audit_n": 4,
           "audit_notes": ["checked by hand"]}
    (tmp_path / "e3.yaml").write_text(yaml.safe_dump(cfg))
    out = TA.run_temperature(tmp_path / "e3.yaml", out_root=tmp_path / "analysis")
    summary = json.loads((out / "summary.json").read_text())
    v = summary["verdicts"]
    assert v["H3.3"] == "supported"                    # flat at 0.3, small drops at 1.3, more than large
    assert "H3.2" not in v                             # reclassified as a validity check
    assert summary["checks"]["sampler_chain_rule"] == "passes"   # half the samples reworded -> ~0.5, inside 0.3-0.7
    assert v["H3.4"] in ("supported", "partly supported")
    assert summary["overall"]["small@0"] == pytest.approx(1.0)
    text = (out / "report.md").read_text()
    assert "| H3.5 |" in text and "checked by hand" in text and "| H3.2 |" not in text
    assert "## 3. Unreadable output" in text and "Check 1: does sampling follow the chain rule?" in text
    assert (out / "accuracy_vs_temperature.png").exists() and (out / "audit_t1.3_wrong.md").exists()


def test_ratio_bootstrap_pooled_share():
    d = TA.ratio_bootstrap(np.array([2.0, 3.0]), np.array([4.0, 6.0]), np.array(["a", "a"]), 100, 0)
    assert np.allclose(d, 0.5)


def test_jsonl_reader_keeps_unicode_line_separators(tmp_path):
    # A sampled answer contained U+2029; str.splitlines() treats it as a line break and broke the JSON line.
    import json as _json

    from lab.analysis.scaling import _read_jsonl

    p = tmp_path / "records.jsonl"
    rows = [{"text": "a b c\x85d"}, {"text": "e"}]
    p.write_text("".join(_json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    assert _read_jsonl(p) == rows
