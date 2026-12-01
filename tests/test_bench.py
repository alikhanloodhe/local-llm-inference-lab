"""M1 benchmark engine: predictions arithmetic, schedule, synthetic prompts, report."""

from __future__ import annotations

import json
from collections import Counter

import pytest

from lab.analysis.predictions import (ModelFacts, decode_bytes_per_token, kv_bytes_per_token, param_counts,
                                      predict, prefill_flops_per_token)
from lab.analysis.report import render
from lab.core.config import ROOT, SyntheticPrompts, load_experiment, synthetic_prompts
from lab.experiments.bench import run_bench
from lab.experiments.runner import make_schedule
from lab.runtimes.fake import FakeRuntime

BENCH = ROOT / "configs/experiments/bench_stage_a.yaml"
NO_PREFLIGHT = {"ac_power": True, "cpu_percent": 0.0}

QWEN = {  # config.json values (DESIGN.md §4.2)
    "0.5B": dict(hidden_size=896, num_hidden_layers=24, num_attention_heads=14, num_key_value_heads=2, head_dim=64,
                 intermediate_size=4864, vocab_size=151936, tie_word_embeddings=True),
    "1.5B": dict(hidden_size=1536, num_hidden_layers=28, num_attention_heads=12, num_key_value_heads=2, head_dim=128,
                 intermediate_size=8960, vocab_size=151936, tie_word_embeddings=True),
    "3B": dict(hidden_size=2048, num_hidden_layers=36, num_attention_heads=16, num_key_value_heads=2, head_dim=128,
               intermediate_size=11008, vocab_size=151936, tie_word_embeddings=True),
    "7B": dict(hidden_size=3584, num_hidden_layers=28, num_attention_heads=28, num_key_value_heads=4, head_dim=128,
               intermediate_size=18944, vocab_size=152064, tie_word_embeddings=False),
}
CONSTANTS = {"bandwidth_gbs": 250.0, "per_token_overhead_ms": 1.0, "matmul_tflops_bf16": 7.0}


@pytest.mark.parametrize("size,total,non_emb", [("0.5B", 0.49, 0.36), ("1.5B", 1.54, 1.31), ("3B", 3.09, 2.77), ("7B", 7.61, 6.53)])
def test_param_counts_match_published_sizes(size, total, non_emb):
    p = param_counts(QWEN[size])
    assert p["total"] / 1e9 == pytest.approx(total, abs=0.01)
    assert p["non_embedding"] / 1e9 == pytest.approx(non_emb, abs=0.01)


def test_kv_bytes_match_design_table():
    # DESIGN.md §4.2 (fp16/bf16): 12 KB, 28 KB, 36 KB, 56 KB per token
    assert [kv_bytes_per_token(QWEN[s]) // 1024 for s in ("0.5B", "1.5B", "3B", "7B")] == [12, 28, 36, 56]


def test_untied_embedding_is_not_read_per_token():
    tensors = {"model.embed_tokens.weight": 300, "lm_head.weight": 300, "model.layers.0.w": 400}
    untied = ModelFacts("u", QWEN["7B"], tensors)
    tied = ModelFacts("t", QWEN["3B"], tensors)
    assert decode_bytes_per_token(untied, 0)["weights"] == 700
    assert decode_bytes_per_token(tied, 0)["weights"] == 1000


def test_decode_prediction_arithmetic():
    facts = ModelFacts("m", QWEN["0.5B"], {"w": 250_000_000})
    p = predict(facts, CONSTANTS, prompt_tokens=0, output_tokens=0)
    assert p["decode"]["ceiling_tps"] == pytest.approx(1000.0)           # 250 GB/s / 250 MB
    assert p["decode"]["overhead_adjusted_tps"] == pytest.approx(500.0)  # 1 / (1 ms + 1 ms)
    assert p["decode"]["overhead_share"] == pytest.approx(0.5)


def test_prefill_flops_grow_with_context():
    a = QWEN["7B"]
    short, long = prefill_flops_per_token(a, 128), prefill_flops_per_token(a, 8192)
    assert short == pytest.approx(2 * param_counts(a)["non_embedding"], rel=0.01)
    assert 0.05 < (long - short) / long < 0.25        # DESIGN H5.1: attention ~10-20% of prefill FLOPs at 8k


def test_synthetic_prompts_are_deterministic():
    spec = SyntheticPrompts(n=3, words=50, seed=1)
    a, b = synthetic_prompts(spec), synthetic_prompts(spec)
    assert [p.text for p in a] == [p.text for p in b]
    assert len({p.text for p in a}) == 3
    assert all(p.text.endswith(spec.instruction) for p in a)


def test_randomized_blocks_schedule():
    resolved = load_experiment(BENCH)
    blocks = make_schedule(resolved)
    reps, n_models = resolved.config.benchmark.repetitions, len(resolved.models)
    assert len(blocks) == reps * n_models
    assert [b.index for b in blocks] == list(range(len(blocks)))     # unique, consecutive block ids
    assert Counter(b.model.id for b in blocks) == {m.id: reps for m in resolved.models}
    orders = [tuple(b.model.id for b in blocks[r * n_models:(r + 1) * n_models]) for r in range(reps)]
    assert all(len(set(o)) == n_models for o in orders)       # each repetition runs every model once
    assert len(set(orders)) > 1                               # and the order actually changes
    assert [b.model.id for b in make_schedule(resolved)] == [b.model.id for b in blocks]   # seeded


def test_bench_end_to_end_with_fake(tmp_path):
    hw = tmp_path / "hw.json"
    hw.write_text(json.dumps({"constants": CONSTANTS, "per_token_overhead": {"model_id": "qwen0.5b-q4"}}))
    resolved = load_experiment(BENCH, runtime="fake")
    sleeps = []
    store = run_bench(resolved, runtime=FakeRuntime(), results_dir=tmp_path, hardware_path=hw,
                      preflight_overrides=NO_PREFLIGHT, log=lambda _: None, sleep=sleeps.append)
    cfg = resolved.config
    n_blocks = cfg.benchmark.repetitions * len(resolved.models)
    assert len(sleeps) == n_blocks - 1
    records = list(store.records())
    assert len(records) == n_blocks * (cfg.benchmark.warmup_runs + cfg.synthetic_prompts.n)
    timed = [r for r in records if not r["is_warmup"]]
    assert all(r["output_tokens"] == cfg.generation.max_tokens for r in timed)   # ignore_eos -> fixed length
    assert sum(r["cold_request"] for r in records) == n_blocks
    assert len((store.run_dir / "loads.jsonl").read_text().splitlines()) == n_blocks

    report = (store.run_dir / "report.md").read_text()
    assert (store.run_dir / "decode_vs_bytes.png").stat().st_size > 10_000
    for h in ("H1.1", "H1.2", "H1.4"):
        assert h in report
    assert "100.0" in report          # FakeRuntime decodes at exactly 100 tok/s
    assert render(store.run_dir) == report     # regeneration is deterministic


def test_rules_over_empty_sets_are_not_testable():
    import pandas as pd

    from lab.analysis.report import NOT_TESTABLE, verdicts

    one = pd.DataFrame([{"model_id": "small", "bytes_per_token": 1.0, "k_spec": 0.4, "decode_vs_adjusted": 0.97,
                         "is_calibration_model": True, "prefill_to_decode": 15.0, "memory_ratio": 1.02}])
    v = verdicts(one)
    assert v["H1.1"][0] == NOT_TESTABLE and v["H1.1-overhead"][0] == NOT_TESTABLE
    assert v["H1.2"][0] == "supported" and v["H1.4"][0] == "supported"
