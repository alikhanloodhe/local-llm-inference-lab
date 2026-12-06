"""M6 / E7: batching in serving (DESIGN.md §8 E7). Predictions first (`lab e7-predict`), then the load run (`lab e7-serve`).

The question is not how fast one library is. It is why serving several users at once is almost free during decode:
one decode step reads every weight once, whether it produces 1 token or B tokens (one per user). So the step time
should barely grow with B and total throughput should grow almost B-fold, until each user's own KV cache, compute, or
the scheduler starts to cost. Prefill is the opposite: it is already compute-bound, so B prompts cost B times one.

Predictions (all computed before the run):
- H7.1 (bandwidth model, as pre-registered): step(B, L) = overhead + (decode weight bytes + B · KV bytes(L)) / bandwidth.
  E0 constants and config.json only.
- H7.1b (E5 staircase): the E5 small-batch probe measured one forward pass of M new tokens over an 8,172-token cache
  (one sequence). Its weight and compute part, probe(M) − KV(8,172) / bandwidth, is reused with M = B, plus B
  separate KV caches: step(B, L) = probe(B) − KV(8,172) / bandwidth + B · KV bytes(L) / bandwidth.
- H7.2 (prefill does not batch for free): B prompts of L tokens arrive together; mlx-lm prefills them as one batch,
  so every request waits for all of them: TTFT(B, L) = B · prefill FLOPs(L) / R + t0, with R and t0 measured in E5.

Measurement: `mlx_lm.server` 0.32.2 in its own process (prompt cache off, so every request prefills fully), and a
standard-library client that sends B streaming requests at the same instant per block. Per request: TTFT (send to
first text chunk), step time ((last chunk − first chunk) / (tokens − 1)), and the server's usage counts. The server
sends a chunk only when a token adds visible text, so token counts come from its usage report, not from chunks.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import random
import socket
import statistics
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator

import yaml

from lab.analysis.predictions import decode_bytes_per_token, kv_bytes_per_token, load_constants
from lab.core.config import ROOT, PreflightConfig, load_registry
from lab.core.storage import RunStore, results_root
from lab.experiments.e5_predict import prefill_flops

CONNECT_GAP_S = 0.005       # pause between opening connections (listen backlog, see open_connections)
EOS_BIAS = -1e9              # logit bias on every EOS token id: each request decodes exactly max_tokens


# --- predictions -----------------------------------------------------------------------------------------------------

def predict_cells(facts, constants: dict[str, Any], *, lengths: list[int], batch_sizes: list[int], out_tokens: int,
                  R: float, t0: float, probe_ms: dict[int, float], probe_base: int) -> list[dict[str, Any]]:
    """One row per (L, B): predicted step time by both models, aggregate tok/s, TTFT and request latency."""
    bw = constants["bandwidth_gbs"] * 1e9
    over = constants["per_token_overhead_ms"] / 1e3
    kvt = kv_bytes_per_token(facts.arch)
    weights = decode_bytes_per_token(facts, 0)["weights"]           # untied input embedding excluded (only indexed)
    probe_kv = kvt * probe_base / bw
    rows = []
    for L in lengths:
        ctx = L + out_tokens / 2                                     # mean cache length over the decode
        f = prefill_flops(facts.arch, L)["total"]
        for B in batch_sizes:
            kv_s = B * kvt * ctx / bw
            bw_step = over + weights / bw + kv_s
            st_step = probe_ms[B] / 1e3 - probe_kv + kv_s if B in probe_ms else None
            ttft = B * f / R + t0
            rows.append({
                "L": L, "B": B,
                "step_ms_bw": bw_step * 1e3, "tps_bw": B / bw_step,
                "step_ms_stair": st_step * 1e3 if st_step else None, "tps_stair": B / st_step if st_step else None,
                "kv_share_bw": kv_s / bw_step,
                "ttft_s": ttft, "latency_s_bw": ttft + (out_tokens - 1) * bw_step,
                "latency_s_stair": ttft + (out_tokens - 1) * st_step if st_step else None,
            })
    return rows


def _load_e5(cfg: dict[str, Any], model_id: str) -> tuple[float, float, dict[int, float], int, dict[str, str]]:
    summ = json.loads((ROOT / cfg["e5_summary"]).read_text())["sweep"][model_id]
    probe_run = resolve_run(cfg["probe_run"])
    probe = json.loads((probe_run / "probe.json").read_text())
    ms = {int(r["M"]): float(r["ms"]) for r in probe["models"][model_id]}
    return summ["R"], summ["t0"], ms, int(probe["base_tokens"]), {"e5_summary": cfg["e5_summary"], "probe_run": probe_run.name}


def run_e7_predict(config_path: Path, *, log: Callable[[str], None] = print) -> Path:
    from lab.core.environment import capture_environment
    from lab.runtimes.mlx_runtime import MLXRuntime

    cfg = yaml.safe_load(Path(config_path).read_text())
    constants = load_constants()
    facts = MLXRuntime().facts(load_registry().get(cfg["model"]))
    R, t0, probe_ms, base, sources = _load_e5(cfg, cfg["model"])
    store = RunStore.create(cfg["name"])
    store.write_config(cfg, hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12])
    log(f"run {store.run_id}")
    rows = predict_cells(facts, constants, lengths=cfg["lengths"], batch_sizes=cfg["batch_sizes"],
                         out_tokens=cfg["output_tokens"], R=R, t0=t0, probe_ms=probe_ms, probe_base=base)
    store.write_json("predictions.json", {
        "model_id": cfg["model"], "constants": constants, "sources": sources, "R": R, "t0": t0,
        "probe_base_tokens": base, "probe_ms": {str(k): v for k, v in probe_ms.items() if k in cfg["batch_sizes"]},
        "kv_bytes_per_token": kv_bytes_per_token(facts.arch),
        "decode_weight_bytes": decode_bytes_per_token(facts, 0)["weights"],
        "output_tokens": cfg["output_tokens"], "rules": cfg.get("rules", {}), "rows": rows})
    store.write_json("environment.json", capture_environment())
    render_predictions(store.run_dir)
    return store.run_dir


def render_predictions(run_dir: Path) -> Path:
    p = json.loads((run_dir / "predictions.json").read_text())
    c = p["constants"]
    L = [f"# E7 predictions: {run_dir.name}", "", "*Generated by `lab e7-predict` before the E7 run. Do not edit.*", "",
         f"- Model {p['model_id']}: decode weight bytes {p['decode_weight_bytes'] / 1e9:.3f} GB, KV cache "
         f"{p['kv_bytes_per_token']:,} bytes per token per user.",
         f"- E0: bandwidth {c['bandwidth_gbs']:.1f} GB/s, fixed overhead {c['per_token_overhead_ms']:.2f} ms per step.",
         f"- E5 (`{p['sources']['e5_summary']}`): prefill rate R = {p['R'] / 1e12:.2f} TFLOP/s, t0 = {p['t0'] * 1e3:.0f} ms.",
         f"- E5 probe (`{p['sources']['probe_run']}`, {p['probe_base_tokens']:,}-token cache), one pass of M tokens: " +
         ", ".join(f"M={k}: {v:.1f} ms" for k, v in p["probe_ms"].items()) + ".",
         f"- Every request: {p['output_tokens']} output tokens (EOS masked). Step = one decode pass for all B users.", "",
         "| L | users B | H7.1 step (bandwidth) | H7.1b step (E5 staircase) | total tok/s (bw / stair) | KV share of step "
         "| H7.2 TTFT | request latency (bw / stair) |",
         "|---|---|---|---|---|---|---|---|"]
    for r in p["rows"]:
        st = f"{r['step_ms_stair']:.1f} ms" if r["step_ms_stair"] else "n/a"
        tps_st = f"{r['tps_stair']:.0f}" if r["tps_stair"] else "n/a"
        lat_st = f"{r['latency_s_stair']:.1f} s" if r["latency_s_stair"] else "n/a"
        L.append(f"| {r['L']:,} | {r['B']} | {r['step_ms_bw']:.1f} ms | {st} | {r['tps_bw']:.0f} / {tps_st} | "
                 f"{r['kv_share_bw']:.0%} | {r['ttft_s']:.2f} s | {r['latency_s_bw']:.1f} s / {lat_st} |")
    out = run_dir / "report.md"
    out.write_text("\n".join(L) + "\n")
    return out


# --- server driver and load generator --------------------------------------------------------------------------------

def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_healthy(port: int, proc: subprocess.Popen | None = None, timeout: float = 180.0) -> None:
    end = time.time() + timeout
    while time.time() < end:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"server exited with code {proc.returncode}")
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
            conn.request("GET", "/health")
            if conn.getresponse().status == 200:
                return
        except OSError:
            pass
        time.sleep(0.5)
    raise TimeoutError(f"server on port {port} not healthy after {timeout:.0f} s")


def server_command(model_path: str, port: int, server: dict[str, Any]) -> list[str]:
    return [sys.executable, "-m", "mlx_lm", "server", "--model", model_path, "--port", str(port),
            "--prompt-cache-size", str(server.get("prompt_cache_size", 0)),
            "--decode-concurrency", str(server.get("decode_concurrency", 32)),
            "--prompt-concurrency", str(server.get("prompt_concurrency", 8)),
            "--log-level", server.get("log_level", "WARNING")]


@contextmanager
def mlx_server(model_path: str, server: dict[str, Any], log_path: Path) -> Iterator[tuple[int, subprocess.Popen]]:
    port = free_port()
    cmd = server_command(model_path, port, server)
    with log_path.open("w") as logf:
        proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT)
        try:
            wait_healthy(port, proc)
            yield port, proc
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()


def stream_chat(port: int, body: dict[str, Any], t_ref: float, timeout: float = 600.0,
                conn: http.client.HTTPConnection | None = None) -> dict[str, Any]:
    """One streaming chat request. Times are seconds since `t_ref` (time.perf_counter of the block start).
    `conn`: an already-open connection (see run_block)."""
    conn = conn or http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    data = json.dumps(body).encode()
    t_send = time.perf_counter() - t_ref
    conn.request("POST", "/v1/chat/completions", body=data,
                 headers={"Content-Type": "application/json", "Content-Length": str(len(data))})
    resp = conn.getresponse()
    if resp.status != 200:
        raise RuntimeError(f"server returned {resp.status}: {resp.read()[:300]!r}")
    times: list[float] = []
    parts: list[str] = []
    usage, finish = None, None
    for raw in resp:
        line = raw.strip()
        if not line.startswith(b"data:"):
            continue
        payload = line[5:].strip()
        if payload == b"[DONE]":
            break
        obj = json.loads(payload)
        if obj.get("usage"):
            usage = obj["usage"]
            continue
        if not obj.get("choices"):
            continue
        ch = obj["choices"][0]
        delta = (ch.get("delta") or {}).get("content") or ""
        if delta:
            times.append(time.perf_counter() - t_ref)
            parts.append(delta)
        if ch.get("finish_reason"):
            finish = ch["finish_reason"]
    conn.close()
    return {"t_send": t_send, "chunk_times": times, "text": "".join(parts), "usage": usage, "finish_reason": finish}


def request_metrics(r: dict[str, Any]) -> dict[str, Any]:
    """TTFT and mean step time of one request. Steps between the first and the last text chunk = tokens − 1."""
    ts = r["chunk_times"]
    n = (r.get("usage") or {}).get("completion_tokens") or len(ts)
    ttft = ts[0] - r["t_send"] if ts else None
    step = (ts[-1] - ts[0]) / (n - 1) if len(ts) >= 2 and n > 1 else None
    return {"ttft_s": ttft, "step_ms": step * 1e3 if step else None,
            "latency_s": ts[-1] - r["t_send"] if ts else None, "output_tokens": n}


def open_connections(port: int, n: int, gap_s: float = CONNECT_GAP_S, timeout: float = 600.0) -> list[Any]:
    """Open n connections one at a time. mlx_lm.server is a ThreadingHTTPServer with the socketserver default listen
    backlog of 5: 8 simultaneous connects overflow it and macOS resets the extra ones (found in the first E7 run,
    20261206-125205-e7_serving). Connecting ahead, a few ms apart, lets the accept loop keep up; the requests are then
    sent together. A failed connect is kept as an exception and recorded for that request."""
    out: list[Any] = []
    for _ in range(n):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
        try:
            conn.connect()
            out.append(conn)
        except OSError as e:
            out.append(e)
        time.sleep(gap_s)
    return out


def run_block(port: int, bodies: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Open every connection first, then send all requests at the same instant (a barrier releases all threads)."""
    conns = open_connections(port, len(bodies))
    barrier = threading.Barrier(len(bodies) + 1)
    out: list[Any] = [None] * len(bodies)
    t_ref = time.perf_counter()

    def worker(i: int) -> None:
        barrier.wait()
        try:
            if isinstance(conns[i], Exception):
                raise conns[i]
            out[i] = stream_chat(port, bodies[i], t_ref, conn=conns[i])
        except Exception as e:                       # recorded, never silently dropped
            out[i] = {"error": repr(e)}

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(len(bodies))]
    for t in threads:
        t.start()
    barrier.wait()
    for t in threads:
        t.join()
    return out


def schedule(lengths: list[int], batch_sizes: list[int], reps: int, seed: int) -> list[tuple[int, int, int]]:
    """(repetition, L, B) blocks; the cell order is shuffled independently in every repetition (rule 3)."""
    rng = random.Random(seed)
    out = []
    for rep in range(reps):
        cells = [(L, B) for L in lengths for B in batch_sizes]
        rng.shuffle(cells)
        out += [(rep, L, B) for L, B in cells]
    return out


def _server_rss(proc: subprocess.Popen) -> int | None:
    try:
        import psutil

        return psutil.Process(proc.pid).memory_info().rss
    except Exception:
        return None


def run_e7_serve(config_path: Path, *, log: Callable[[str], None] = print, allow_battery: bool = False) -> Path:
    from mlx_lm.utils import load_tokenizer

    from lab.core.environment import capture_environment
    from lab.core.preflight import run_preflight
    from lab.evaluation.datasets import load_items
    from lab.runtimes.mlx_runtime import resolve_model_path

    cfg = yaml.safe_load(Path(config_path).read_text())
    pre = run_preflight(PreflightConfig(), allow_battery=allow_battery)
    spec = load_registry().get(cfg["model"])
    model_path = resolve_model_path(spec)
    eos = sorted(load_tokenizer(model_path).eos_token_ids)
    items = {it["id"]: it for it in load_items(ROOT / cfg["manifest"])}
    prompts = {int(L): [items[i] for i in ids] for L, ids in cfg["prompts"].items()}
    store = RunStore.create(cfg["name"])
    store.write_config({**cfg, "eos_token_ids": eos, "model_path": str(model_path)},
                       hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12])
    log(f"run {store.run_id}")
    out_tokens = cfg["output_tokens"]

    def bodies(L: int, B: int) -> list[dict[str, Any]]:
        ps = prompts[L]
        return [{"messages": [{"role": "system", "content": cfg["system_prompt"]},
                              {"role": "user", "content": ps[i % len(ps)]["prompt"]}],
                 "max_tokens": out_tokens, "temperature": 0.0, "stream": True,
                 "stream_options": {"include_usage": True},
                 "logit_bias": {str(t): EOS_BIAS for t in eos}} for i in range(B)]

    def record_block(block: int, rep: int, L: int, B: int, warmup: bool, results, t_block: float, rss) -> None:
        ps = prompts[L]
        for slot, r in enumerate(results):
            rec = {"run_id": store.run_id, "experiment": cfg["name"], "model_id": cfg["model"], "block": block,
                   "repetition": rep, "is_warmup": warmup, "L": L, "B": B, "slot": slot,
                   "prompt_id": ps[slot % len(ps)]["id"], "block_wall_s": t_block, "server_rss_bytes": rss,
                   "created_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
            if "error" in r:
                rec["error"] = r["error"]
            else:
                u = r.get("usage") or {}
                rec |= {"prompt_tokens": u.get("prompt_tokens"), "cached_tokens":
                        (u.get("prompt_tokens_details") or {}).get("cached_tokens"),
                        "finish_reason": r["finish_reason"], "text": r["text"], "t_send": r["t_send"],
                        "chunk_times": r["chunk_times"]} | request_metrics(r)
            store.append(rec)

    t_start = time.perf_counter()
    with mlx_server(str(model_path), cfg.get("server", {}), store.run_dir / "server.log") as (port, proc):
        log(f"server up on port {port} ({time.perf_counter() - t_start:.0f} s)")
        block = 0
        for L, B in [(L, B) for L in cfg["lengths"] for B in cfg.get("warmup_batch_sizes", [1])]:
            t = time.perf_counter()
            res = run_block(port, bodies(L, B))
            record_block(block, -1, L, B, True, res, time.perf_counter() - t, _server_rss(proc))
            log(f"warm-up L={L} B={B}: {time.perf_counter() - t:.1f} s")
            block += 1
        sched = schedule(cfg["lengths"], cfg["batch_sizes"], cfg["repetitions"], cfg.get("order_seed", 0))
        for rep, L, B in sched:
            time.sleep(cfg.get("cooldown_s", 0))
            t = time.perf_counter()
            res = run_block(port, bodies(L, B))
            wall = time.perf_counter() - t
            record_block(block, rep, L, B, False, res, wall, _server_rss(proc))
            m = [request_metrics(r) for r in res if "error" not in r]
            steps = [x["step_ms"] for x in m if x["step_ms"]]
            ttfts = [x["ttft_s"] for x in m if x["ttft_s"] is not None]
            log(f"[{block - len(cfg['lengths']) * len(cfg.get('warmup_batch_sizes', [1])) + 1}/{len(sched)}] "
                f"rep {rep} L={L} B={B}: step {statistics.median(steps) if steps else float('nan'):.1f} ms, "
                f"TTFT {statistics.median(ttfts) if ttfts else float('nan'):.2f} s, errors {len(res) - len(m)}")
            block += 1
    env = capture_environment({"preflight": {"on_ac_power": pre.on_ac_power, "warnings": pre.warnings}})
    env["elapsed_s"] = time.perf_counter() - t_start
    env["server_command"] = server_command(str(model_path), 0, cfg.get("server", {}))
    store.write_json("environment.json", env)
    return store.run_dir


def resolve_run(run: str) -> Path:
    p = Path(run)
    return p if p.is_dir() else results_root() / "runs" / run
