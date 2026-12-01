"""Generic experiment runner used by `lab run <config>`.

M0 keeps the schedule simple: models run one at a time in config order, with warm-up generations
(flagged `is_warmup`, never analyzed) before the timed repetitions. M1 adds randomized blocks.
"""

from __future__ import annotations

import statistics
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from lab.core.config import ResolvedExperiment
from lab.core.environment import capture_environment
from lab.core.preflight import run_preflight
from lab.core.storage import RunStore, connect, index_run
from lab.runtimes.base import GenerationRequest, Runtime, get_runtime


def run_experiment(resolved: ResolvedExperiment, *, runtime: Runtime | None = None, results_dir: Path | None = None,
                   allow_battery: bool = False, preflight_overrides: dict | None = None,
                   log: Callable[[str], None] = print) -> RunStore:
    cfg = resolved.config
    report = run_preflight(cfg.preflight, allow_battery=allow_battery, **(preflight_overrides or {}))
    for w in report.warnings:
        log(f"WARNING: {w}")

    runtime = runtime or get_runtime(cfg.runtime)
    store = RunStore.create(cfg.experiment, results_dir)
    store.write_config(resolved.to_dict(), resolved.config_hash)
    env = capture_environment({"runtime": runtime.environment(), "preflight": report.__dict__, "loads": []})
    store.write_json("environment.json", env)
    log(f"run {store.run_id}  (config {resolved.config_hash}, runtime {runtime.name})")

    base = {"run_id": store.run_id, "experiment": cfg.experiment, "config_hash": resolved.config_hash,
            "runtime": runtime.name, "runtime_version": env["runtime"].get("runtime_version")}
    g = cfg.generation
    for model in resolved.models:
        load = runtime.load(model)
        env["loads"].append(load.__dict__)
        store.write_json("environment.json", env)
        log(f"  {model.id}: loaded in {load.load_time_s:.2f}s, {load.weight_bytes / 1e9:.2f} GB on disk")
        schedule = [(True, i) for i in range(cfg.benchmark.warmup_runs)] + \
                   [(False, r) for r in range(cfg.benchmark.repetitions)]
        for is_warmup, rep in schedule:
            for prompt in cfg.prompts:
                # Repetition r uses seed + r: identical under greedy, distinct streams under sampling.
                seed = g.seed + rep
                res = runtime.generate(GenerationRequest(prompt.id, prompt.text, g, seed))
                store.append({
                    **base, "record_id": uuid.uuid4().hex[:12], "created_at": datetime.now().isoformat(timespec="seconds"),
                    "model_id": model.id, "model_repo": model.repo or model.path, "model_revision": load.resolved_revision,
                    "quant": model.quant_label, "prompt_id": prompt.id, "user_text": prompt.text,
                    "repetition": rep, "is_warmup": is_warmup, "seed": seed, **g.model_dump(),
                    **res.to_dict(),
                })
        runtime.unload()

    summary = summarize(list(store.records()))
    summary["finished_at"] = datetime.now().isoformat(timespec="seconds")
    store.write_json("summary.json", summary)
    con = connect((results_dir / "lab.db") if results_dir else None)
    n = index_run(con, store.run_dir)
    con.close()
    log(f"wrote {n} records to {store.records_path} and indexed them in lab.db")
    return store


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Per-model medians over timed (non-warm-up) records. Full statistics arrive in M1."""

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
