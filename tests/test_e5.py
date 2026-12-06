import json

import pytest

from lab.experiments.e5_predict import (calibration, chunks, kv_bytes_quantized, predict_crossover, prefill_flops,
                                        score_table_bytes)

ARCH_7B = {"num_hidden_layers": 28, "num_attention_heads": 28, "num_key_value_heads": 4, "head_dim": 128,
           "hidden_size": 3584, "intermediate_size": 18944, "vocab_size": 152064, "tie_word_embeddings": False}


def test_prefill_schedule_matches_mlx_lm():
    # generate_step: chunks of 2,048 while more than one token remains, then the last token in the sampling step
    assert chunks(128) == [127, 1]
    assert chunks(2049) == [2048, 1]
    assert chunks(16384) == [2048] * 7 + [2047, 1]
    assert sum(chunks(5000)) == 5000


def test_score_table_only_after_the_first_chunk():
    assert score_table_bytes(ARCH_7B, 2048) == 0                       # one chunk: runs on the bf16 cache
    assert score_table_bytes(ARCH_7B, 4096) == 28 * 2047 * 4095 * 2    # chunk 2 (2,047 tokens) over 4,095 keys
    assert score_table_bytes(ARCH_7B, 16384) == 28 * 2047 * 16383 * 2


def test_kv_bytes_and_flops_arithmetic():
    assert kv_bytes_quantized(ARCH_7B, None) == 57344                  # 2 x 28 x 4 x 128 x 2
    assert kv_bytes_quantized(ARCH_7B, 8) == 57344 * (0.5 + 1 / 32)    # codes + bf16 scale and bias per 64 values
    assert kv_bytes_quantized(ARCH_7B, 4) == 16128
    f = prefill_flops(ARCH_7B, 3)                                       # 3 tokens: 3 attention pairs (1-0, 2-0, 2-1)
    assert f["attention"] == 4 * 28 * 28 * 128 * 3


def test_crossover_from_calibration(tmp_path):
    from lab.analysis.predictions import ModelFacts

    recs = []
    for bits, ms in ((None, 10.0), (8, 10.4), (4, 10.3)):
        for L in (128, 512):
            recs.append({"is_warmup": False, "model_id": "m", "kv_bits": bits, "prompt_tokens": L,
                         "decode_tps": 1000 / ms})
    (tmp_path / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    cal = calibration(tmp_path, "m")
    assert cal["8@128"] == pytest.approx(10.4)
    out = {r["bits"]: r for r in predict_crossover(ModelFacts("m", ARCH_7B, {}), {"bandwidth_gbs": 200.0}, cal)}
    saved8 = (57344 - 57344 * (0.5 + 1 / 32)) / 200e9 * 1000          # ms saved per step per cached token
    assert out[8]["crossover_L"] == pytest.approx(0.4 / saved8)


def test_strata_filter_and_context_set():
    from lab.core.config import ROOT, DatasetRef, ExperimentConfig
    from lab.evaluation.datasets import load_items

    cfg = ExperimentConfig(experiment="x", models=["m"], dataset=DatasetRef(
        manifest="datasets/manifests/context_v1.json", split="all", categories=["context"], strata=["128", "512"]))
    assert sorted(p.id for p in cfg.all_prompts()) == ["ctx-128-0", "ctx-128-1", "ctx-512-0", "ctx-512-1"]
    items = load_items(ROOT / "datasets/manifests/context_v1.json")
    needles = [it for it in items if it["category"] == "needle"]
    assert len(needles) == 90 and all(it["prompt"].count(it["gold"]["answer"]) == 1 for it in needles)
    assert all(int(it["stratum"]) == it["gold"]["prompt_tokens"] for it in items if it["category"] != "cache")


@pytest.fixture(scope="module")
def runtime():
    pytest.importorskip("mlx.core")
    from lab.core.config import load_registry
    from lab.runtimes.mlx_runtime import MLXRuntime, ModelNotDownloaded

    rt = MLXRuntime()
    try:
        rt.load(load_registry().get("qwen0.5b-q4"))
    except ModelNotDownloaded:
        pytest.skip("qwen0.5b-q4 not downloaded")
    yield rt
    rt.unload()


def test_prompt_cache_reuses_the_shared_prefix_and_keeps_greedy_output(runtime):
    from lab.core.config import WORDS, GenerationConfig
    from lab.runtimes.base import GenerationRequest

    doc = " ".join(WORDS[i % len(WORDS)] for i in range(600))
    qs = ["Name one word from the text.", "Write a title for the text."]
    plain = [runtime.generate(GenerationRequest("p", f"{doc}\n\n{q}", GenerationConfig(max_tokens=12), 0)) for q in qs]
    g = GenerationConfig(max_tokens=12, prompt_cache=True)
    runtime.reset_prompt_cache()
    cached = [runtime.generate(GenerationRequest("p", f"{doc}\n\n{q}", g, 0)) for q in qs]
    assert cached[0].cached_prompt_tokens == 0
    assert 0.9 * cached[1].prompt_tokens < cached[1].cached_prompt_tokens < cached[1].prompt_tokens
    assert [r.text for r in cached] == [r.text for r in plain]
    # the same prompt twice: everything but the last token is reused
    runtime.reset_prompt_cache()
    a = runtime.generate(GenerationRequest("p", qs[0], g, 0))
    b = runtime.generate(GenerationRequest("p", qs[0], g, 0))
    assert b.cached_prompt_tokens == a.prompt_tokens - 1 and b.text == a.text


def test_kv_bits_reaches_the_cache(runtime, monkeypatch):
    import importlib

    G = importlib.import_module("mlx_lm.generate")       # `mlx_lm.generate` the attribute is the function

    from lab.core.config import GenerationConfig
    from lab.runtimes.base import GenerationRequest

    seen = {}
    orig = G.maybe_quantize_kv_cache

    def spy(prompt_cache, quantized_kv_start, kv_group_size, kv_bits):
        seen.update(start=quantized_kv_start, bits=kv_bits)
        return orig(prompt_cache, quantized_kv_start, kv_group_size, kv_bits)

    monkeypatch.setattr(G, "maybe_quantize_kv_cache", spy)
    runtime.generate(GenerationRequest("p", "Say hi.", GenerationConfig(max_tokens=4, kv_bits=4), 0))
    assert seen == {"start": 0, "bits": 4}


def test_e5_report_from_synthetic_runs(tmp_path, monkeypatch):
    """A model that behaves exactly as predicted: TTFT = FLOPs / R, decode ratio as predicted, memory grows by the KV
    bytes. Every hypothesis must be supported, every check pass; one changed cached answer must show up in C5.2."""
    import yaml

    import lab.analysis.context_cost as cc
    from lab.analysis.predictions import param_counts
    from lab.evaluation.context import LENGTHS

    arch = {**ARCH_7B, "hidden_size": 3584, "intermediate_size": 18944, "vocab_size": 152064}
    kvb, R = 57344, 20e12
    rows = [{"L": L, "ttft_ratio_vs_2048": prefill_flops(arch, L)["total"] / prefill_flops(arch, 2048)["total"],
             "linear_ratio_vs_2048": L / 2048, "attention_share": 0.1, "decode_ratio_vs_128": 1 - L / 100000,
             "decode_tps": 50 * (1 - L / 100000)} for L in LENGTHS]
    runs = tmp_path / "runs"
    (runs / "pred").mkdir(parents=True)
    (runs / "pred" / "predictions.json").write_text(json.dumps({"e5": {"m": {"rows": rows, "kv_bytes_per_token": kvb}}}))

    def rec(**kw):
        return {"model_id": "m", "is_warmup": False, "output_tokens": 128, **kw}

    ctx = [rec(prompt_id=f"ctx-{L}-{i}", prompt_tokens=L, repetition=r, ttft_s=prefill_flops(arch, L)["total"] / R,
               decode_tps=50 * (1 - L / 100000), active_memory_bytes=4e9 + kvb * L)
           for L in LENGTHS for i in range(2) for r in range(3)]
    n_lin, q_dim = 2 * param_counts(arch)["non_embedding"], 28 * 128
    lens = {"cache-q0": 8192, "cache-q1": 8190, "cache-q2": 8186, "cache-q3": 8191, "cache-q4": 8185}
    cache = []
    for pid, n in lens.items():
        for r in range(3):
            for on in (False, True):
                cached = 8172 if on and pid != "cache-q0" else 0
                q = n - cached
                cache.append(rec(prompt_id=pid, prompt_tokens=n, repetition=r, prompt_cache=on, cached_prompt_tokens=cached,
                                 ttft_s=(q * n_lin + q * 4 * 28 * q_dim * n) / R,
                                 text="changed" if (on and pid == "cache-q1" and r == 0) else f"answer {pid}"))
    for name, recs in (("ctx", ctx), ("cache", cache)):
        (runs / name).mkdir()
        (runs / name / "records.jsonl").write_text("".join(json.dumps(x) + "\n" for x in recs))
    (runs / "probe").mkdir()
    (runs / "probe" / "probe.json").write_text(json.dumps({"item": "cache-q0", "base_tokens": 8172, "models": {"m": [
        {"M": M, "ms": 30.0 if M <= 8 else 70.0 if M <= 16 else 105.0} for M in (1, 8, 12, 17, 18)]}}))
    monkeypatch.setattr(cc, "RUNS", runs)
    cfg = tmp_path / "e5.yaml"
    cfg.write_text(yaml.safe_dump({"analysis": "e5_test", "context_run": "ctx", "cache_run": "cache", "predict_run": "pred",
                                    "small_batch_run": "probe"}))
    out = cc.run_context(cfg, out_root=tmp_path / "out", archs={"m": arch})
    s = json.loads((out / "summary.json").read_text())
    assert {h: v[0] for h, v in s["verdicts"].items()} == {"H5.1": "supported", "H5.3": "supported", "H5.6": "supported"}
    assert s["sweep"]["m"]["R"] == pytest.approx(R) and abs(s["sweep"]["m"]["t0"]) < 1e-9
    assert s["sweep"]["m"]["mem_slope"] == pytest.approx(kvb)
    assert s["cache"]["m"]["identical_followups"] == pytest.approx(11 / 12)
    report = (out / "report.md").read_text()
    assert "exact token count: yes" in report and "**pass**" in report and (out / "context_cost.png").exists()
    assert "cache-q1 | 18 | 105 ms (M = 17)" in report            # q = 18 new tokens: pass of 17 lands in the 17+ band
    assert (out / "small_batch.png").exists()
