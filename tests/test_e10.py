import json

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("llguidance")

from lab.evaluation.json_schema import conforms, spec_to_schema  # noqa: E402


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer

    from lab.core.config import load_registry
    from lab.runtimes.mlx_runtime import ModelNotDownloaded, resolve_model_path

    try:
        path = resolve_model_path(load_registry().get("qwen0.5b-q4"))
    except (ModelNotDownloaded, Exception):
        pytest.skip("Qwen tokenizer not available locally")
    return AutoTokenizer.from_pretrained(str(path), use_fast=True)


def _constraint(tok, schema):
    from lab.runtimes.constrained import JsonConstraint, ll_tokenizer_for

    return JsonConstraint(ll_tokenizer_for(tok, 151936), schema)


def _accepts(tok, schema, text: str) -> bool:
    """Feed `text`'s tokens through the processor; False as soon as a token is masked; True if JSON can end."""
    c = _constraint(tok, schema)
    prompt = [1, 2, 3]
    ids = tok.encode(text, add_special_tokens=False)
    seq = list(prompt)
    for t in ids + [tok.convert_tokens_to_ids("<|im_end|>")]:
        out = c(mx.array(seq), mx.zeros((1, 151936)))
        if not bool(mx.isfinite(out[0, t])):
            return False
        seq.append(t)
    return True


SCHEMA = {"type": "object", "properties": {"reasoning": {"type": "string"}, "answer": {"type": "number"}},
          "required": ["reasoning", "answer"], "additionalProperties": False}


def test_mask_allows_valid_json_and_blocks_invalid(tok):
    assert _accepts(tok, SCHEMA, '{"reasoning": "48 / 2 = 24, 48 + 24 = 72", "answer": 72}')
    assert _accepts(tok, SCHEMA, '{\n  "reasoning": "x",\n  "answer": 3.5\n}')          # whitespace is free
    assert not _accepts(tok, SCHEMA, '```json\n{"reasoning": "x", "answer": 1}')        # no code fence
    assert not _accepts(tok, SCHEMA, '{"answer": 72, "reasoning": "x"}')                # key order enforced
    assert not _accepts(tok, SCHEMA, '{"reasoning": "x", "answer": 48 + 24}')           # answer must be a number


def test_mask_only_eos_after_complete_json(tok):
    c = _constraint(tok, {"type": "object", "properties": {"answer": {"type": "number"}}, "required": ["answer"],
                          "additionalProperties": False})
    seq = [1, 2, 3] + tok.encode('{"answer": 7}', add_special_tokens=False)
    c(mx.array([1, 2, 3]), mx.zeros((1, 151936)))
    out = c(mx.array(seq), mx.zeros((1, 151936)))
    allowed = np.flatnonzero(np.isfinite(np.array(out[0])))
    names = {tok.convert_ids_to_tokens(int(i)) for i in allowed}
    assert "<|im_end|>" in names and not any(n.strip() not in ("", "<|im_end|>", "<|endoftext|>") for n in names)


@pytest.mark.parametrize("obj", [
    {"vendor": "Maple", "date": "2026-04-30", "total_amount": 8132.66, "attendees": ["A", "B"], "time": "09:45"},
    {"vendor": None, "date": None, "total_amount": None, "attendees": None, "time": None},
    {"vendor": "Maple", "date": "April 30", "total_amount": 1, "attendees": [], "time": "09:45"},      # bad date
    {"vendor": "Maple", "date": "2026-04-30", "total_amount": "$5", "attendees": [], "time": "09:45"},  # bad number
    {"vendor": "Maple", "date": "2026-04-30", "total_amount": 5, "attendees": [], "time": "9:45 AM"},  # bad time
    {"vendor": "Maple", "date": "2026-04-30", "total_amount": 5, "attendees": []},                     # missing key
])
def test_extraction_schema_accepts_exactly_what_the_grader_accepts(tok, obj):
    spec = {"vendor": "string", "date": "date", "total_amount": "number", "attendees": "list", "time": "time"}
    ordered = {k: obj[k] for k in spec if k in obj}
    assert _accepts(tok, spec_to_schema(spec), json.dumps(ordered)) == conforms(obj, spec)


def test_json_answer_parsing():
    from lab.analysis.structured import json_answer

    assert json_answer('{"reasoning": "x", "answer": 72}') == (72.0, True, True, ["reasoning", "answer"])
    assert json_answer('```json\n{"answer": "$1,200"}\n```')[:3] == (1200.0, False, True)
    assert json_answer('{"answer": 48 + (48 / 2) = 72}')[:3] == (None, False, False)       # the 0.5B smoke-test case
    assert json_answer('{"answer": true}')[0] is None


def test_structured_report_end_to_end(tmp_path, monkeypatch):
    import yaml

    from lab.analysis import structured as S
    from lab.core.config import ROOT
    from lab.evaluation.datasets import load_items

    monkeypatch.setattr(S, "RUNS", tmp_path)
    maths = load_items(ROOT / "datasets/manifests/e10_math_v1.json")[:40]
    exts = load_items(ROOT / "datasets/manifests/core_v1.json", "all", ["extraction"])
    models = ["a", "b", "c", "d"]

    def mrec(m, c, it, ok, schema=None):
        g = it["gold"]["answer"] + (0 if ok else 1)
        text = (f"Steps.\nFinal answer: {g:g}" if c.startswith(("c1", "c2"))
                else json.dumps({"reasoning": "r", "answer": g} if "reasoning" in c else {"answer": g}))
        return {"is_warmup": False, "model_id": m, "condition": c, "prompt_id": it["id"], "text": text,
                "finish_reason": "stop", "output_tokens": 50, "decode_tps": 100.0, "json_schema": schema}

    rng = np.random.default_rng(0)
    recs = []
    for m in models:
        for i, it in enumerate(maths):
            reason_ok = rng.random() < 0.8           # with reasoning: 80% right; without: 20%
            blind_ok = rng.random() < 0.2
            for c in S.CONDITIONS:
                ok = reason_ok if c.startswith(("c1", "c3", "c4")) else blind_ok
                recs.append(mrec(m, c, it, ok, {"type": "object"} if "constrained" in c else None))
    (tmp_path / "math").mkdir()
    (tmp_path / "math" / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    for run in ("po", "con"):
        (tmp_path / run).mkdir()
        rows = [{"is_warmup": False, "model_id": m, "prompt_id": it["id"], "decode_tps": 1.0,
                 "text": json.dumps(it["gold"]["fields"])} for m in models for it in exts]
        (tmp_path / run / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    cfg = {"analysis": "e10_test", "models": models, "math_manifest": "datasets/manifests/e10_math_v1.json",
           "math_run": "math", "extraction_manifest": "datasets/manifests/core_v1.json", "extraction_run": "con",
           "extraction_prompt_only_runs": ["po"], "bootstrap": {"n": 300, "seed": 0}, "audit_n": 2,
           "audit_notes": ["read by hand"]}
    (tmp_path / "e10.yaml").write_text(yaml.safe_dump(cfg))
    out = S.run_structured(tmp_path / "e10.yaml", out_root=tmp_path / "out")
    s = json.loads((out / "summary.json").read_text())
    assert s["control_check"] is True
    assert s["verdicts"]["H10.2"] == "supported" and s["verdicts"]["H10.3"] == "supported"
    assert s["verdicts"]["H10.1"] in ("supported", "partly supported")    # 5 == 6 exactly; 5 < 3 by ~0.6
    assert "read by hand" in (out / "report.md").read_text() and (out / "format_cost.png").exists()

