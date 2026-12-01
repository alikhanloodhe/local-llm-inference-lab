"""E0: hardware calibration (docs/DESIGN.md §3, §8 E0).

Measures the constants every later prediction uses, and writes `results/hardware_constants.json`.

1. Memory bandwidth, three ways:
   - reduce:   sum a 1 GiB float32 array      -> bytes moved = 1 GiB read
   - copy:     a + 1 on the same array        -> 1 GiB read + 1 GiB written
   - qmatvec:  4-bit quantized matrix x vector, the exact kernel shape of decode
               (weights + scales + biases read once per call)
   The decode-relevant number is qmatvec: it shows how close the real 4-bit kernel gets to the
   memory system's limit, not just how fast a streaming loop runs.
2. Matmul throughput: bf16 square matmuls (2·n³ FLOPs). This is the ceiling for prefill.
3. Per-token fixed overhead: decode time per token of the 0.5B 4-bit model, minus the time it
   would take to stream its weights at the measured qmatvec bandwidth. What is left is work that
   does not shrink with model size: kernel launches, sampling, detokenization, Python.
   This assumes t_token = overhead + bytes / BW. M1 checks that model across four sizes.
4. GPU memory limits: `iogpu.wired_limit_mb` (0 = macOS default) and MLX's recommended working set.
"""

from __future__ import annotations

import statistics
import time
from typing import Any, Callable

GiB = 2**30
SPEC_BANDWIDTH_GBS = 273.0     # Apple's M4 Pro spec


def _time(fn: Callable[[], Any], reps: int, warmup: int = 3) -> list[float]:
    import mlx.core as mx

    for _ in range(warmup):
        mx.eval(fn())
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        mx.eval(fn())
        times.append(time.perf_counter() - t0)
    return times


def _summary(values: list[float]) -> dict[str, float]:
    return {"median": statistics.median(values), "min": min(values), "max": max(values), "n": len(values)}


def measure_bandwidth(reps: int = 20) -> dict[str, Any]:
    import mlx.core as mx

    a = mx.random.uniform(shape=(GiB // 4,), dtype=mx.float32)
    mx.eval(a)
    reduce_t = _time(lambda: mx.sum(a), reps)
    copy_t = _time(lambda: a + 1, reps)
    del a

    # Quantized matvec. 65536 x 8192 bf16 -> 4-bit is ~302 MB, far larger than any on-chip cache.
    # 8 independent matvecs per timed call amortize the ~tens-of-µs synchronization cost.
    w = mx.random.normal(shape=(65536, 8192), dtype=mx.bfloat16)
    wq, scales, biases = mx.quantize(w, group_size=64, bits=4)
    del w
    xs = [mx.random.normal(shape=(1, 8192), dtype=mx.bfloat16) for _ in range(8)]
    mx.eval(wq, scales, biases, *xs)
    q_bytes = wq.nbytes + scales.nbytes + biases.nbytes
    qmv_t = _time(lambda: [mx.quantized_matmul(x, wq, scales, biases, transpose=True, group_size=64, bits=4)
                           for x in xs], reps)

    def gbs(nbytes: int, times: list[float]) -> dict[str, float]:
        s = _summary([nbytes / t / 1e9 for t in times])
        return {"gb_per_s": s["median"], "gb_per_s_max": s["max"], "n": s["n"]}

    return {
        "reduce": {**gbs(GiB, reduce_t), "bytes_moved": GiB},
        "copy": {**gbs(2 * GiB, copy_t), "bytes_moved": 2 * GiB},
        "qmatvec_4bit": {**gbs(8 * q_bytes, qmv_t), "bytes_moved": 8 * q_bytes, "weight_bytes": q_bytes,
                         "shape": [65536, 8192], "group_size": 64},
    }


def measure_matmul(sizes: tuple[int, ...] = (2048, 4096, 8192), reps: int = 10) -> dict[str, Any]:
    import mlx.core as mx

    out = {}
    for n in sizes:
        a = mx.random.normal(shape=(n, n), dtype=mx.bfloat16)
        b = mx.random.normal(shape=(n, n), dtype=mx.bfloat16)
        mx.eval(a, b)
        t = _time(lambda: a @ b, reps)
        tflops = [2 * n**3 / x / 1e12 for x in t]
        out[str(n)] = {"tflops": statistics.median(tflops), "tflops_max": max(tflops), "n": len(t)}
    return out


def per_token_overhead_ms(ms_per_token: float, weight_bytes: int, bandwidth_gbs: float) -> dict[str, float]:
    """Split measured decode time per token into weight streaming time + fixed overhead."""

    stream_ms = weight_bytes / (bandwidth_gbs * 1e9) * 1e3
    return {
        "ms_per_token": ms_per_token,
        "weight_stream_ms": stream_ms,
        "overhead_ms": ms_per_token - stream_ms,
        "overhead_share": (ms_per_token - stream_ms) / ms_per_token,
        "implied_bandwidth_gbs": weight_bytes / (ms_per_token / 1e3) / 1e9,
    }


# A counting prompt was tried first; the 0.5B model abbreviated it ("1, 2, ..., 300") and stopped at 41 tokens.
OVERHEAD_PROMPT = "Write a long story about a lighthouse keeper. Do not stop early."


def measure_overhead(model_id: str, bandwidth_gbs: float, reps: int = 5, max_tokens: int = 128) -> dict[str, Any]:
    from lab.core.config import GenerationConfig, load_registry
    from lab.runtimes.base import GenerationRequest
    from lab.runtimes.mlx_runtime import MLXRuntime

    rt = MLXRuntime()
    load = rt.load(load_registry().get(model_id))
    gen = GenerationConfig(temperature=0.0, max_tokens=max_tokens)
    req = GenerationRequest("overhead", OVERHEAD_PROMPT, gen, gen.seed)
    rt.generate(req)                                    # warm-up: compiles kernels, fills caches
    results = [rt.generate(req) for _ in range(reps)]
    rt.unload()
    ms = [1e3 / r.decode_tps for r in results]
    med = statistics.median(ms)
    return {
        "model_id": model_id,
        "weight_bytes": load.weight_bytes,
        "output_tokens": [r.output_tokens for r in results],
        "ms_per_token_runs": ms,
        "mlx_reported_generation_tps": [r.runtime_reported["generation_tps"] for r in results],
        "bandwidth_used_gbs": bandwidth_gbs,
        **per_token_overhead_ms(med, load.weight_bytes, bandwidth_gbs),
    }


def memory_limits() -> dict[str, Any]:
    import mlx.core as mx

    from lab.core.environment import sysctl

    info = mx.device_info()
    wired = sysctl("iogpu.wired_limit_mb")
    return {
        "iogpu_wired_limit_mb": int(wired) if wired and wired.isdigit() else None,
        "max_recommended_working_set_bytes": info["max_recommended_working_set_size"],
        "memory_size_bytes": info["memory_size"],
        "recommended_share": info["max_recommended_working_set_size"] / info["memory_size"],
        "device_name": info["device_name"],
    }


def run_calibration(model_id: str = "qwen0.5b-q4", log: Callable[[str], None] = print) -> dict[str, Any]:
    log("E0 1/4  memory bandwidth ...")
    bw = measure_bandwidth()
    log("E0 2/4  bf16 matmul throughput ...")
    mm = measure_matmul()
    log(f"E0 3/4  per-token overhead ({model_id}) ...")
    overhead = measure_overhead(model_id, bw["qmatvec_4bit"]["gb_per_s"])
    log("E0 4/4  GPU memory limits ...")
    mem = memory_limits()
    return {
        "spec": {"bandwidth_gbs": SPEC_BANDWIDTH_GBS},
        "bandwidth": bw,
        "matmul_bf16": mm,
        "per_token_overhead": overhead,
        "memory_limits": mem,
        # The constants later predictions read. Bandwidth: the decode-shaped kernel.
        "constants": {
            "bandwidth_gbs": bw["qmatvec_4bit"]["gb_per_s"],
            "bandwidth_share_of_spec": bw["qmatvec_4bit"]["gb_per_s"] / SPEC_BANDWIDTH_GBS,
            "matmul_tflops_bf16": max(v["tflops"] for v in mm.values()),
            "per_token_overhead_ms": overhead["overhead_ms"],
            "gpu_working_set_bytes": mem["max_recommended_working_set_bytes"],
        },
    }
