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
    for h in ("H1.1", "H1.2", "H1.2b", "H1.4"):
        assert h in report
    assert "100.0" in report          # FakeRuntime decodes at exactly 100 tok/s
    assert render(store.run_dir) == report     # regeneration is deterministic


def test_rules_over_empty_sets_are_not_testable():
    import pandas as pd

    from lab.analysis.report import NOT_TESTABLE, verdicts

    one = pd.DataFrame([{"model_id": "small", "bytes_per_token": 1.0, "k_spec": 0.4, "decode_vs_adjusted": 0.97,
                         "is_calibration_model": True, "prefill_to_decode": 15.0, "memory_ratio": 1.02,
                         "pred_prefill_to_decode": 12.0, "non_embedding_params": 0.4e9}])
    v = verdicts(one)
    assert v["H1.1"][0] == NOT_TESTABLE and v["H1.1-overhead"][0] == NOT_TESTABLE
    assert v["H1.2b"][0] == NOT_TESTABLE          # only a small model: reported, not tested
    assert v["H1.2"][0] == "supported" and v["H1.4"][0] == "supported"


def test_h12b_tests_only_large_models_against_a_15_percent_band():
    import pandas as pd

    from lab.analysis.report import verdicts

    def row(model_id, non_emb, measured, predicted):
        return {"model_id": model_id, "bytes_per_token": non_emb, "k_spec": 0.85, "decode_vs_adjusted": 1.0,
                "is_calibration_model": False, "prefill_to_decode": measured, "memory_ratio": 1.0,
                "pred_prefill_to_decode": predicted, "non_embedding_params": non_emb}

    small_far_off = row("small", 1.3e9, 20.0, 10.0)               # +100%, but not tested
    inside = row("big", 6.5e9, 8.6, 9.6)                          # -10%: inside the band
    outside = row("bigger", 13e9, 7.9, 9.6)                       # -18%: outside the band
    assert verdicts(pd.DataFrame([small_far_off, inside]))["H1.2b"][0] == "supported"
    assert verdicts(pd.DataFrame([small_far_off, inside, outside]))["H1.2b"][0] == "partly supported"
    assert verdicts(pd.DataFrame([small_far_off, outside]))["H1.2b"][0] == "not supported"
    assert "(not tested)" in verdicts(pd.DataFrame([small_far_off, inside]))["H1.2b"][1]


def _h2_row(model_id, bits, prefill, non_emb=6.5e9, derived_from=None, decode_vs_adjusted=1.0, memory_ratio=1.0):
    return {"model_id": model_id, "quant_bits": bits, "derived_from": derived_from, "non_embedding_params": non_emb,
            "prefill_tps": prefill, "decode_tps": 50.0, "resident_bytes": 1e9, "pred_adjusted_tps": 50.0,
            "pred_memory_bytes": 1e9, "decode_vs_adjusted": decode_vs_adjusted, "memory_ratio": memory_ratio}


def test_h23_tests_the_largest_bf16_family_with_a_5_percent_margin():
    import pandas as pd

    from lab.analysis.report import h2_verdicts

    bf16 = _h2_row("7b-bf16", 16, 1000.0)
    q4_equal = _h2_row("7b-q4", 4, 1040.0, derived_from="7b-bf16")              # +4%: within the noise margin
    q8_faster = _h2_row("7b-q8", 8, 1100.0, derived_from="7b-bf16")             # +10%: faster than bf16
    side = _h2_row("7b-q4-hub", 4, 2000.0)                                       # not converted from it: reported only
    small_bf16 = _h2_row("3b-bf16", 16, 2000.0, non_emb=2.8e9)
    small_q4 = _h2_row("3b-q4", 4, 3000.0, non_emb=2.8e9, derived_from="3b-bf16")   # reported only
    base = [bf16, side, small_bf16, small_q4]
    assert h2_verdicts(pd.DataFrame(base + [q4_equal]))["H2.3"][0] == "supported"
    assert h2_verdicts(pd.DataFrame(base + [q4_equal, q8_faster]))["H2.3"][0] == "partly supported"
    assert h2_verdicts(pd.DataFrame(base + [q8_faster]))["H2.3"][0] == "not supported"
    detail = h2_verdicts(pd.DataFrame(base + [q4_equal]))["H2.3"][1]
    tested, reported = detail.split("; reported: ")
    assert tested == "7b-q4 1.04x"                                                # only converted 7B models are tested
    assert reported == "7b-q4-hub 2.00x, 3b-q4 1.50x"


def test_h21_h22_use_10_percent_bands_and_h23_needs_a_bf16_model():
    import pandas as pd

    from lab.analysis.report import NOT_TESTABLE, h2_verdicts

    rows = [_h2_row("a", 4, 1.0, decode_vs_adjusted=0.92, memory_ratio=1.08),
            _h2_row("b", 8, 1.0, decode_vs_adjusted=0.85, memory_ratio=1.02)]
    v = h2_verdicts(pd.DataFrame(rows))
    assert v["H2.1"][0] == "supported" and v["H2.2"][0] == "partly supported"
    assert v["H2.3"][0] == NOT_TESTABLE


def test_time_estimate_matches_the_schedule():
    from lab.experiments.bench import estimate_minutes

    resolved = load_experiment(BENCH, runtime="fake")
    p = predict(FakeRuntime().facts(resolved.models[0]), CONSTANTS, 700, 256)
    cfg = resolved.config
    request = 700 / p["prefill"]["ceiling_tps"] + 256 / p["decode"]["overhead_adjusted_tps"]
    reps = cfg.benchmark.repetitions
    expected = reps * (p["weight_bytes"] / 3e9 + cfg.benchmark.warmup_runs * request) + reps * cfg.synthetic_prompts.n * request
    expected += cfg.benchmark.cooldown_s * (reps - 1)
    one_model = resolved.model_copy(update={"models": resolved.models[:1]})
    assert estimate_minutes(one_model, {"m": p}) == pytest.approx(expected / 60)
