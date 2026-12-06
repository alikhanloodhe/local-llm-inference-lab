"""M5 predictions (DESIGN.md §8 E5, E6), computed before the E5/E6 runs: `lab e5-predict <config>`.

Everything here comes from config.json, the safetensors headers, the E0 hardware constants, the context_v1 prompt
lengths and mlx-lm 0.32.2's prefill schedule. One measurement is allowed, and named as such: the short KV calibration
run (E6 at 128 and 512 tokens), which supplies the fixed cost of a quantized cache for H6.2.

Plain-English summary of each prediction:
- H5.1 prefill time. Prefill does 2 FLOPs per weight per prompt token (linear part, proportional to L), plus attention:
  each token compares itself with every earlier token, 4 · layers · q_dim FLOPs per pair, about L²/2 pairs. If the GPU
  runs both at the same efficiency, TTFT(L) / TTFT(2,048) = FLOPs(L) / FLOPs(2,048). Pure linear growth would give
  L / 2,048.
- H5.3 decode slowdown. A decode step reads the weights once plus the whole KV cache, t = overhead + bytes / bandwidth,
  so tok/s at context L relative to tok/s at 128 is t(128) / t(L).
- Check (was H5.4). The cache stores 2 · layers · KV heads · head_dim · 2 bytes per token, allocated in steps of 256.
- H6.2 crossover. A quantized cache reads fewer bytes per cached token, (16 − b)/16 of the bf16 cache minus scale
  overhead, but pays a fixed extra cost per step (measured at short L). The crossover is the L at which the saved
  bytes / bandwidth equal that fixed cost.
- H6.3 prefill memory. After the first 2,048-token chunk, attention over a quantized cache writes the full score table:
  query heads x chunk tokens x cached tokens x 2 bytes (bf16). The bf16 path uses the fused kernel and writes none.
  Predicted extra peak memory = 1 to 3 such tables (scores, masked scores, softmax output may coexist), minus the
  bytes the smaller cache saves.
"""

from __future__ import annotations

import hashlib
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any, Callable

import yaml

from lab.analysis.predictions import decode_bytes_per_token, kv_bytes_per_token, load_constants, param_counts
from lab.core.config import ROOT, PreflightConfig, load_registry
from lab.core.storage import RunStore, results_root

CHUNK = 2048                 # mlx-lm 0.32.2 generate_step prefill_step_size
CACHE_STEP = 256             # KVCache.step
GROUP = 64


def kv_bytes_quantized(arch: dict[str, Any], bits: int | None, group: int = GROUP) -> float:
    """Bytes per cached token: bf16, or b-bit codes plus a bf16 scale and bias per group of `group` elements."""
    full = kv_bytes_per_token(arch)
    if bits is None:
        return float(full)
    return full * (bits / 16 + (2 * 2) / (group * 2))


def prefill_flops(arch: dict[str, Any], L: int) -> dict[str, float]:
    """Total prefill FLOPs for an L-token prompt (exact pair count L(L-1)/2 for attention)."""
    q_dim = arch["num_attention_heads"] * arch["head_dim"]
    linear = 2 * param_counts(arch)["non_embedding"] * L
    attention = 4 * arch["num_hidden_layers"] * q_dim * L * (L - 1) / 2
    return {"linear": linear, "attention": attention, "total": linear + attention}


def chunks(L: int, step: int = CHUNK) -> list[int]:
    """mlx-lm's prefill schedule: chunks of `step` while more than one token remains, then the last token alone."""
    out, rem = [], L
    while rem > 1:
        n = min(step, rem - 1)
        out.append(n)
        rem -= n
    return out + [1]


def score_table_bytes(arch: dict[str, Any], L: int) -> int:
    """Largest attention-score table written by the quantized path during prefill: every chunk after the first
    (the first runs on a bf16 cache) of n tokens attending to all keys cached so far, including its own."""
    seen, best = 0, 0
    for i, n in enumerate(chunks(L)):
        seen += n
        if i > 0 and n > 1:
            best = max(best, arch["num_attention_heads"] * n * seen * 2)
    return best


def predict_model(facts, constants: dict[str, Any], lengths: list[int], out_tokens: int) -> dict[str, Any]:
    arch = facts.arch
    bw = constants["bandwidth_gbs"] * 1e9
    over = constants["per_token_overhead_ms"] / 1e3
    ref = prefill_flops(arch, 2048)["total"]

    def t_decode(L):
        return over + decode_bytes_per_token(facts, L + out_tokens / 2)["total"] / bw

    weights = sum(facts.tensor_bytes.values())
    kvt = kv_bytes_per_token(arch)
    rows = []
    for L in lengths:
        f = prefill_flops(arch, L)
        held = math.ceil((L + out_tokens - 1) / CACHE_STEP) * CACHE_STEP
        rows.append({"L": L, "ttft_ratio_vs_2048": f["total"] / ref, "linear_ratio_vs_2048": L / 2048,
                     "attention_share": f["attention"] / f["total"],
                     "decode_ratio_vs_128": t_decode(128) / t_decode(L), "decode_tps": 1 / t_decode(L),
                     "kv_bytes": kvt * L, "active_bytes": weights + kvt * held})
    return {"model_id": facts.model_id, "kv_bytes_per_token": kvt, "weight_bytes": weights, "rows": rows,
            "arch": {k: arch[k] for k in ("num_hidden_layers", "num_attention_heads", "num_key_value_heads", "head_dim")}}


def predict_kv_memory(facts, lengths: list[int]) -> list[dict[str, Any]]:
    arch = facts.arch
    out = []
    for L in lengths:
        s = score_table_bytes(arch, L)
        for bits in (8, 4):
            saved = (kv_bytes_quantized(arch, None) - kv_bytes_quantized(arch, bits)) * L
            out.append({"L": L, "bits": bits, "score_table_bytes": s, "kv_saved_bytes": saved,
                        "extra_peak_low": s - saved, "extra_peak_high": 3 * s - saved})
    return out


def calibration(run: Path, model_id: str) -> dict[str, Any]:
    """Median ms per decode step at each (kv_bits, L) from the short calibration run."""
    recs = [json.loads(x) for x in (run / "records.jsonl").read_text(encoding="utf-8").split("\n") if x.strip()]
    cells: dict[tuple, list[float]] = {}
    for r in recs:
        if r["is_warmup"] or r["model_id"] != model_id or not r.get("decode_tps"):
            continue
        cells.setdefault((r.get("kv_bits"), r["prompt_tokens"]), []).append(1000 / r["decode_tps"])
    return {f"{b or 16}@{L}": statistics.median(v) for (b, L), v in sorted(cells.items(), key=lambda x: (str(x[0][0]), x[0][1]))}


def predict_crossover(facts, constants, cal: dict[str, float]) -> list[dict[str, Any]]:
    """Fixed extra ms per step of a b-bit cache = mean over calibration lengths of (t_b − t_16); bytes saved per cached
    token / bandwidth = ms saved per step per token of context. Crossover L* = fixed cost / saving per token."""
    bw = constants["bandwidth_gbs"] * 1e9
    lens = sorted({int(k.split("@")[1]) for k in cal})
    out = []
    for bits in (8, 4):
        fixed = statistics.mean(cal[f"{bits}@{L}"] - cal[f"16@{L}"] for L in lens)
        per_tok = (kv_bytes_quantized(facts.arch, None) - kv_bytes_quantized(facts.arch, bits)) / bw * 1000
        out.append({"bits": bits, "fixed_extra_ms": fixed, "saving_ms_per_1k_context": per_tok * 1000,
                    "crossover_L": fixed / per_tok if fixed > 0 else 0.0, "calibration_lengths": lens})
    return out


def kv_error(model_id: str, prompt: str, system: str) -> list[dict[str, Any]]:
    """Mechanism measurement (descriptive): relative quantization error ||x − deq(q(x))|| / ||x|| of the real keys
    and values of one prompt, per layer, at 8 and 4 bits (group 64 along head_dim, as mlx-lm does)."""
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.models.cache import make_prompt_cache

    from lab.runtimes.mlx_runtime import resolve_model_path

    model, tok = load(str(resolve_model_path(load_registry().get(model_id))))
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
    ids = tok.encode(tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False), add_special_tokens=False)
    cache = make_prompt_cache(model)
    for i in range(0, len(ids), CHUNK):
        model(mx.array(ids[i:i + CHUNK])[None], cache=cache)
        mx.eval([c.state for c in cache])
    out = []
    for layer, c in enumerate(cache):
        row = {"layer": layer}
        for name, x in (("keys", c.keys[..., : c.offset, :]), ("values", c.values[..., : c.offset, :])):
            x = x.astype(mx.float32)
            for bits in (8, 4):
                xq = mx.dequantize(*mx.quantize(x, group_size=GROUP, bits=bits), group_size=GROUP, bits=bits)
                row[f"{name}_{bits}"] = (mx.linalg.norm(x - xq) / mx.linalg.norm(x)).item()
            ch = mx.abs(x).max(axis=(0, 1, 2))                       # per head_dim channel, max |x|
            row[f"{name}_outlier_ratio"] = (ch.max() / mx.median(ch) if hasattr(mx, "median")
                                            else ch.max() / mx.sort(ch)[ch.shape[0] // 2]).item()
        out.append(row)
    del model
    mx.clear_cache()
    return out


def small_batch_probe(model_id: str, prompt: str, system: str, base_tokens: int, sizes: list[int], reps: int) -> list[dict]:
    """Exploratory (added after the E5 cache run): median time of one forward pass of M new tokens over a cache already
    holding `base_tokens` tokens of a real prompt, as a follow-up question with a reused cache does. The cache is
    trimmed back after every pass, so each pass sees the same cache."""
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache

    from lab.runtimes.mlx_runtime import resolve_model_path

    model, tok = load(str(resolve_model_path(load_registry().get(model_id))))
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
    ids = tok.encode(tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False), add_special_tokens=False)
    cache = make_prompt_cache(model)
    for i in range(0, base_tokens, CHUNK):
        model(mx.array(ids[i:min(i + CHUNK, base_tokens)])[None], cache=cache)
        mx.eval([c.state for c in cache])
    out = []
    for M in sizes:
        x = mx.array(ids[:M])[None]                       # token content does not change the arithmetic
        ts = []
        for _ in range(reps + 1):                         # the first pass at each M is a warm-up
            t = time.perf_counter()
            mx.eval(model(x, cache=cache))
            ts.append(time.perf_counter() - t)
            trim_prompt_cache(cache, M)
        out.append({"M": M, "ms": statistics.median(ts[1:]) * 1000, "min_ms": min(ts[1:]) * 1000})
    del model
    mx.clear_cache()
    return out


def run_small_batch(cfg: dict[str, Any], *, log: Callable[[str], None] = print, allow_battery: bool = False) -> Path:
    from lab.core.environment import capture_environment
    from lab.core.preflight import run_preflight
    from lab.evaluation.datasets import load_items

    pre = run_preflight(PreflightConfig(), allow_battery=allow_battery)
    store = RunStore.create(cfg["name"])
    store.write_config(cfg, hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12])
    log(f"run {store.run_id}")
    item = {it["id"]: it for it in load_items(ROOT / cfg["manifest"])}[cfg["item"]]
    pr = cfg["probe"]
    res = {}
    for m in cfg["models"]:
        log(f"{m}: forward passes of M = {pr['sizes'][0]}..{pr['sizes'][-1]} new tokens over {pr['base_tokens']:,} cached")
        res[m] = small_batch_probe(m, item["prompt"], cfg["system_prompt"], pr["base_tokens"], pr["sizes"], pr["reps"])
    store.write_json("probe.json", {"item": cfg["item"], "base_tokens": pr["base_tokens"], "models": res})
    store.write_json("environment.json", capture_environment({"preflight": {"on_ac_power": pre.on_ac_power,
                                                                            "warnings": pre.warnings}}))
    return store.run_dir


def kv_ablation(model_id: str, prompts: list[tuple[str, str]], system: str, variants: list[dict], max_tokens: int) -> list[dict]:
    """Exploratory (added after the E6 runs): is the 4-bit failure the rounding itself or MLX's quantized-attention path?
    Each variant runs greedy decoding with mlx-lm's normal bf16 KVCache, but every key and/or value is rounded to `bits`
    and back (mx.quantize/dequantize, group 64) before it is stored, so attention runs in the fused bf16 kernel on
    rounded numbers. `real` variants use mlx-lm's own QuantizedKVCache (kv_bits) for comparison."""
    import mlx.core as mx
    from mlx_lm import load, stream_generate
    from mlx_lm.models import cache as cache_mod
    from mlx_lm.sample_utils import make_sampler

    from lab.runtimes.mlx_runtime import resolve_model_path

    model, tok = load(str(resolve_model_path(load_registry().get(model_id))))
    orig = cache_mod.KVCache.update_and_fetch
    out = []

    def fq(x, bits):
        return mx.dequantize(*mx.quantize(x, group_size=GROUP, bits=bits), group_size=GROUP, bits=bits).astype(x.dtype)

    for v in variants:
        def patched(self, keys, values, _v=v):
            if _v.get("keys"):
                keys = fq(keys, _v["keys"])
            if _v.get("values"):
                values = fq(values, _v["values"])
            return orig(self, keys, values)

        cache_mod.KVCache.update_and_fetch = patched if not v.get("real") else orig
        try:
            for pid, prompt in prompts:
                msgs = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
                ids = tok.encode(tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False),
                                 add_special_tokens=False)
                kw = {"kv_bits": v["real"], "kv_group_size": GROUP, "quantized_kv_start": 0} if v.get("real") else {}
                text = "".join(r.text for r in stream_generate(model, tok, ids, max_tokens=max_tokens,
                                                               sampler=make_sampler(temp=0.0), **kw))
                out.append({"variant": v["name"], "prompt_id": pid, "text": text})
        finally:
            cache_mod.KVCache.update_and_fetch = orig
    del model
    mx.clear_cache()
    return out


def run_kv_ablation(cfg: dict[str, Any], *, log: Callable[[str], None] = print, allow_battery: bool = False) -> Path:
    from lab.core.environment import capture_environment
    from lab.core.preflight import run_preflight
    from lab.evaluation.datasets import load_items

    pre = run_preflight(PreflightConfig(), allow_battery=allow_battery)
    store = RunStore.create(cfg["name"])
    store.write_config(cfg, hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12])
    log(f"run {store.run_id}")
    items = {}
    for man in cfg["manifests"]:
        items |= {it["id"]: it for it in load_items(ROOT / man)}
    prompts = [(i, items[i]["prompt"]) for i in cfg["items"]]
    ab = cfg["ablation"]
    res = kv_ablation(cfg["model"], prompts, cfg["system_prompt"], ab["variants"], ab["max_tokens"])
    gold = {i: str(items[i]["gold"].get("answer")) for i in cfg["items"]}
    store.write_json("ablation.json", {"gold": gold, "results": res})
    store.write_json("environment.json", capture_environment({"preflight": {"on_ac_power": pre.on_ac_power,
                                                                            "warnings": pre.warnings}}))
    return store.run_dir


def run_e5_predict(config_path: Path, *, log: Callable[[str], None] = print, allow_battery: bool = False) -> Path:
    from lab.core.environment import capture_environment
    from lab.core.preflight import run_preflight
    from lab.evaluation.datasets import load_items
    from lab.runtimes.mlx_runtime import MLXRuntime

    cfg = yaml.safe_load(Path(config_path).read_text())
    if "probe" in cfg:                                    # exploratory small-batch timing (configs/.../e5_small_batch.yaml)
        return run_small_batch(cfg, log=log, allow_battery=allow_battery)
    if "ablation" in cfg:                                 # exploratory 4-bit KV diagnosis (configs/.../e6_kv_ablation.yaml)
        return run_kv_ablation(cfg, log=log, allow_battery=allow_battery)
    pre = run_preflight(PreflightConfig(), allow_battery=allow_battery)
    constants = load_constants()
    reg = load_registry()
    rt = MLXRuntime()
    store = RunStore.create(cfg["name"])
    store.write_config(cfg, hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12])
    log(f"run {store.run_id}")
    t0 = time.perf_counter()
    facts = {m: rt.facts(reg.get(m)) for m in cfg["e5_models"] + [cfg["e6_model"]]}
    pred: dict[str, Any] = {"constants": constants, "chunk": CHUNK, "e5": {}, "rules": cfg.get("rules", {})}
    for m in cfg["e5_models"]:
        pred["e5"][m] = predict_model(facts[m], constants, cfg["lengths"], cfg["e5_output_tokens"])
    f6 = facts[cfg["e6_model"]]
    pred["e6"] = {"model_id": cfg["e6_model"],
                  "kv_bytes_per_token": {str(b or 16): kv_bytes_quantized(f6.arch, b) for b in (None, 8, 4)},
                  "memory": predict_kv_memory(f6, cfg["e6_memory_lengths"]),
                  "speed": predict_model(f6, constants, cfg["lengths"], cfg["e5_output_tokens"])}
    if cfg.get("kv_calibration_run"):
        cal_run = resolve_run(cfg["kv_calibration_run"])
        cal = calibration(cal_run, cfg["e6_model"])
        pred["e6"]["calibration"] = {"run": cal_run.name, "ms_per_step": cal}
        pred["e6"]["crossover"] = predict_crossover(f6, constants, cal)
    item = {it["id"]: it for it in load_items(ROOT / cfg["manifest"])}[cfg["kv_error_item"]]
    log(f"measuring K/V quantization error on {cfg['kv_error_item']} ({item['gold']['prompt_tokens']} tokens)")
    pred["e6"]["kv_error"] = {"item": cfg["kv_error_item"],
                              "layers": kv_error(cfg["e6_model"], item["prompt"], cfg["system_prompt"])}
    store.write_json("predictions.json", pred)
    env = capture_environment({"preflight": {"on_ac_power": pre.on_ac_power, "warnings": pre.warnings}})
    env["elapsed_s"] = time.perf_counter() - t0
    store.write_json("environment.json", env)
    render(store.run_dir)
    return store.run_dir


def _gb(x: float) -> str:
    return f"{x / 1e9:.2f} GB"


def render(run_dir: Path) -> Path:
    pred = json.loads((run_dir / "predictions.json").read_text())
    c = pred["constants"]
    L = [f"# M5 predictions: {run_dir.name}", "", "*Generated by `lab e5-predict` before the E5/E6 runs. Do not edit.*", "",
         f"- Inputs: config.json and tensor sizes of each model; E0 constants (bandwidth {c['bandwidth_gbs']:.1f} GB/s, "
         f"fixed overhead {c['per_token_overhead_ms']:.2f} ms per token); mlx-lm 0.32.2 prefill chunk {pred['chunk']:,} "
         f"tokens, cache step {CACHE_STEP}.", ""]
    for m, p in pred["e5"].items():
        a = p["arch"]
        L += [f"## E5: {m}", "",
              f"{a['num_hidden_layers']} layers, {a['num_attention_heads']} query heads, {a['num_key_value_heads']} KV heads, "
              f"head dim {a['head_dim']}. KV cache: **{p['kv_bytes_per_token']:,} bytes per token** "
              f"(2 × {a['num_hidden_layers']} × {a['num_key_value_heads']} × {a['head_dim']} × 2). Weights {_gb(p['weight_bytes'])}.", "",
              "| L | H5.1 TTFT ÷ TTFT(2k) | if purely linear | attention share of prefill FLOPs | H5.3 decode tok/s ÷ tok/s(128) | "
              "predicted decode tok/s | KV cache | check: resident memory at the end |",
              "|---|---|---|---|---|---|---|---|"]
        for r in p["rows"]:
            L.append(f"| {r['L']:,} | {r['ttft_ratio_vs_2048']:.2f} | {r['linear_ratio_vs_2048']:.2f} | "
                     f"{r['attention_share']:.1%} | {r['decode_ratio_vs_128']:.3f} | {r['decode_tps']:.1f} | "
                     f"{_gb(r['kv_bytes'])} | {_gb(r['active_bytes'])} |")
        L.append("")
    ms = list(pred["e5"].values())
    if len(ms) == 2:
        L += [f"Check: KV bytes per token, {ms[1]['model_id']} ÷ {ms[0]['model_id']} = "
              f"{ms[1]['kv_bytes_per_token'] / ms[0]['kv_bytes_per_token']:.3f}.", ""]
    e6 = pred["e6"]
    kb = e6["kv_bytes_per_token"]
    L += [f"## E6: {e6['model_id']}", "",
          f"KV bytes per token: bf16 {kb['16']:,.0f}, 8-bit {kb['8']:,.0f} ({kb['8'] / kb['16']:.3f}×), 4-bit {kb['4']:,.0f} "
          f"({kb['4'] / kb['16']:.3f}×), including a bf16 scale and bias per group of {GROUP}.", "",
          "**H6.3: extra peak memory of a quantized cache during prefill** (quantized − bf16 at the same L).", "",
          "| L | bits | largest score table | KV bytes saved | predicted extra peak (1 table) | (3 tables) |", "|---|---|---|---|---|---|"]
    for r in e6["memory"]:
        L.append(f"| {r['L']:,} | {r['bits']} | {_gb(r['score_table_bytes'])} | {_gb(r['kv_saved_bytes'])} | "
                 f"{_gb(r['extra_peak_low'])} | {_gb(r['extra_peak_high'])} |")
    if "crossover" in e6:
        cal = e6["calibration"]
        L += ["", f"**H6.2: decode crossover**, from the calibration run `{cal['run']}` (ms per decode step: " +
              ", ".join(f"{k} {v:.2f}" for k, v in cal["ms_per_step"].items()) + ").", "",
              "| bits | fixed extra cost per step | bytes saving per 1k tokens of context | predicted crossover L |",
              "|---|---|---|---|"]
        for r in e6["crossover"]:
            cross = "faster already at the calibration lengths" if r["fixed_extra_ms"] <= 0 else f"{r['crossover_L']:,.0f} tokens"
            L.append(f"| {r['bits']} | {r['fixed_extra_ms']:+.2f} ms | {r['saving_ms_per_1k_context']:.3f} ms | {cross} |")
    else:
        L += ["", "**H6.2:** pending: give `kv_calibration_run` in the config."]
    ke = e6["kv_error"]["layers"]
    mean = {k: statistics.mean(r[k] for r in ke) for k in ke[0] if k != "layer"}
    L += ["", f"**Mechanism measurement (descriptive):** relative error of the real keys and values of "
          f"`{e6['kv_error']['item']}` after quantization, mean over {len(ke)} layers.", "",
          "| | 8-bit | 4-bit | largest channel ÷ median channel |", "|---|---|---|---|",
          f"| keys | {mean['keys_8']:.2%} | {mean['keys_4']:.2%} | {mean['keys_outlier_ratio']:.1f} |",
          f"| values | {mean['values_8']:.2%} | {mean['values_4']:.2%} | {mean['values_outlier_ratio']:.1f} |",
          "", "| layer | keys 4-bit | values 4-bit | key outlier ratio |", "|---|---|---|---|"]
    for r in ke:
        L.append(f"| {r['layer']} | {r['keys_4']:.2%} | {r['values_4']:.2%} | {r['keys_outlier_ratio']:.1f} |")
    out = run_dir / "report.md"
    out.write_text("\n".join(L) + "\n")
    return out


def resolve_run(run: str) -> Path:
    p = Path(run)
    return p if p.is_dir() else results_root() / "runs" / run
