"""Generic experiment runner (`lab run`, `lab bench`).

The schedule is a list of blocks. A block loads one model, runs untimed warm-ups, runs its timed
repetitions over every prompt, then unloads (methodology rules 2-3).
- order=sequential: one block per model containing all repetitions (smoke tests).
- order=randomized_blocks: one block per (model, repetition); model order reshuffled every
  repetition with a seeded RNG, so drift (thermal, background load) is spread over all models
  instead of hitting whichever model runs last.

Run directory files written here: config.yaml, environment.json, records.jsonl (one line per
generation), loads.jsonl (one line per block: load time, thermal state before/after), summary.json.
"""

from __future__ import annotations

import hashlib
import json
import random
import statistics
import time
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from lab.core.config import ModelSpec, ResolvedExperiment
from lab.core.environment import capture_environment, thermal_state
from lab.core.preflight import run_preflight
from lab.core.storage import RunStore, connect, index_run
from lab.runtimes.base import GenerationRequest, Runtime, get_runtime


@dataclass(frozen=True)
class Block:
    index: int
    model: ModelSpec
    repetitions: tuple[int, ...]


def make_schedule(resolved: ResolvedExperiment) -> list[Block]:
    b = resolved.config.benchmark
    reps = range(b.repetitions)
    if b.order == "sequential":
        return [Block(i, m, tuple(reps)) for i, m in enumerate(resolved.models)]
    rng = random.Random(b.order_seed)
    pairs: list[tuple[ModelSpec, int]] = []
    for r in reps:
        order = list(resolved.models)
        rng.shuffle(order)
        pairs.extend((m, r) for m in order)
    return [Block(i, m, (r,)) for i, (m, r) in enumerate(pairs)]


def sample_seed(base: int, rep: int, prompt_id: str, scheme: str = "per_prompt") -> int:
    """Seed of one generation. shared: base + rep (the same for every prompt). per_prompt: a 31-bit hash of
    (base, rep, prompt id), so different prompts never share a random stream."""

    if scheme == "shared":
        return base + rep
    digest = hashlib.sha256(f"{base}:{rep}:{prompt_id}".encode()).digest()
    return int.from_bytes(digest[:4], "big") >> 1


def run_experiment(resolved: ResolvedExperiment, *, runtime: Runtime | None = None, results_dir: Path | None = None,
                   allow_battery: bool = False, preflight_overrides: dict | None = None,
                   before_run: Callable[[RunStore, Runtime], None] | None = None,
                   log: Callable[[str], None] = print, sleep: Callable[[float], None] = time.sleep) -> RunStore:
    cfg = resolved.config
    report = run_preflight(cfg.preflight, allow_battery=allow_battery, **(preflight_overrides or {}))
    for w in report.warnings:
        log(f"WARNING: {w}")

    runtime = runtime or get_runtime(cfg.runtime)
    store = RunStore.create(cfg.experiment, results_dir)
    store.write_config(resolved.to_dict(), resolved.config_hash)
    env = capture_environment({"runtime": runtime.environment(), "preflight": report.__dict__})
    store.write_json("environment.json", env)
    log(f"run {store.run_id}  (config {resolved.config_hash}, runtime {runtime.name})")
    if before_run:
        before_run(store, runtime)       # e.g. write predictions.json before any measurement

    base = {"run_id": store.run_id, "experiment": cfg.experiment, "config_hash": resolved.config_hash,
            "runtime": runtime.name, "runtime_version": env["runtime"].get("runtime_version")}
    gens = cfg.generations()
    prompts = cfg.all_prompts()
    schedule = make_schedule(resolved)
    loads_path = store.run_dir / "loads.jsonl"
    seen_models: set[str] = set()

    for block in schedule:
        model = block.model
        thermal_before = thermal_state()
        load = runtime.load(model)
        first_load = model.id not in seen_models
        seen_models.add(model.id)
        log(f"  block {block.index + 1}/{len(schedule)}  {model.id} rep {','.join(map(str, block.repetitions))}: "
            f"loaded in {load.load_time_s:.2f}s")

        def record(res, *, g, prompt, rep, is_warmup, cold_request, seed, text, schema):
            store.append({
                **base, "record_id": uuid.uuid4().hex[:12], "created_at": datetime.now().isoformat(timespec="seconds"),
                "block": block.index, "model_id": model.id, "model_repo": model.repo or model.path,
                "model_revision": load.resolved_revision, "quant": model.quant_label, "prompt_id": prompt.id,
                "user_text": text, "repetition": rep, "is_warmup": is_warmup, "cold_request": cold_request,
                **g.model_dump(), "json_schema": schema,           # the schema actually applied (resolved per item)
                "seed": seed, **res.to_dict(),                     # the seed actually used
            })

        g0 = gens[0]
        for w in range(cfg.benchmark.warmup_runs):
            prompt = prompts[w % len(prompts)]
            text, schema = cfg.request_for(g0, prompt)
            res = runtime.generate(GenerationRequest(prompt.id, text, g0, g0.seed, schema))
            record(res, g=g0, prompt=prompt, rep=-1, is_warmup=True, cold_request=(w == 0), seed=g0.seed,
                   text=text, schema=schema)
        for gi, g in enumerate(gens):
            for rep in block.repetitions:
                if hasattr(runtime, "reset_prompt_cache"):
                    runtime.reset_prompt_cache()           # E5: the first prompt of every (variant, rep) group is cold
                for prompt in prompts:
                    # Distinct streams per repetition (and, with per_prompt, per prompt); greedy ignores the seed.
                    # Every generation variant reuses the same seeds, so temperatures are compared on the same draws.
                    seed = sample_seed(g.seed, rep, prompt.id, cfg.benchmark.seed_scheme)
                    text, schema = cfg.request_for(g, prompt)
                    res = runtime.generate(GenerationRequest(prompt.id, text, g, seed, schema))
                    record(res, g=g, prompt=prompt, rep=rep, is_warmup=False,
                           cold_request=(cfg.benchmark.warmup_runs == 0 and gi == 0 and rep == block.repetitions[0]
                                         and prompt is prompts[0]),
                           seed=seed, text=text, schema=schema)
        runtime.unload()
        with loads_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"block": block.index, "repetitions": list(block.repetitions), "first_load_in_run": first_load,
                                "thermal_before": thermal_before, "thermal_after": thermal_state(), **load.__dict__},
                               default=str) + "\n")
        if cfg.benchmark.cooldown_s and block is not schedule[-1]:
            sleep(cfg.benchmark.cooldown_s)

    summary = summarize(list(store.records()))
    summary["finished_at"] = datetime.now().isoformat(timespec="seconds")
    store.write_json("summary.json", summary)
    con = connect((results_dir / "lab.db") if results_dir else None)
    n = index_run(con, store.run_dir)
    con.close()
    log(f"wrote {n} records to {store.records_path} and indexed them in lab.db")
    return store


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Per-model medians over timed records. The full statistics live in analysis/report.py."""

    out: dict[str, Any] = {"n_records": len(records), "models": {}}
    for model_id in dict.fromkeys(r["model_id"] for r in records):
        timed = [r for r in records if r["model_id"] == model_id and not r["is_warmup"]]
        decode = [r["decode_tps"] for r in timed if r["decode_tps"] is not None]
        out["models"][model_id] = {
            "n_timed": len(timed),
            "median_ttft_s": statistics.median(r["ttft_s"] for r in timed) if timed else None,
            "median_decode_tps": statistics.median(decode) if decode else None,
            "max_peak_memory_bytes": max((r["peak_memory_bytes"] or 0) for r in timed) if timed else None,
        }
    return out
