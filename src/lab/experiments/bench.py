"""`lab bench`: predictions first, then the timed run, then the report (docs/DESIGN.md §11.1)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

from lab.analysis.predictions import predict
from lab.analysis.report import RULES, render
from lab.core.config import ROOT, ResolvedExperiment
from lab.core.storage import RunStore
from lab.experiments.runner import run_experiment
from lab.runtimes.base import Runtime, get_runtime

TEMPLATE_TOKENS = 30     # system prompt + chat-template tokens, for the nominal prompt length


def nominal_lengths(resolved: ResolvedExperiment) -> tuple[int, int]:
    """Prompt length before any tokenizer runs: ~1 token per common English word plus one per sentence."""

    cfg = resolved.config
    syn = cfg.synthetic_prompts
    words = syn.words + syn.words // 12 + len(syn.instruction.split()) if syn else 0
    return words + TEMPLATE_TOKENS, cfg.generation.max_tokens


def estimate_minutes(resolved: ResolvedExperiment, models: dict[str, Any]) -> float:
    """Wall time from the predictions: every block re-loads its model, runs the warm-ups and one repetition."""

    cfg = resolved.config
    bench = cfg.benchmark
    n_prompts = len(cfg.all_prompts())
    reps = bench.repetitions
    blocks = reps if bench.order == "randomized_blocks" else 1
    total = 0.0
    for p in models.values():
        prompt, out = p["inputs"]["prompt_tokens"], p["inputs"]["output_tokens"]
        request = prompt / p["prefill"]["ceiling_tps"] + out / p["decode"]["overhead_adjusted_tps"]
        load = p["weight_bytes"] / 3e9                       # page-cache / SSD read, ~3 GB/s
        total += blocks * (load + bench.warmup_runs * request) + reps * n_prompts * request
    total += bench.cooldown_s * (blocks * len(models) - 1)
    return total / 60


def build_predictions(resolved: ResolvedExperiment, runtime: Runtime, hardware: dict[str, Any]) -> dict[str, Any]:
    prompt_tokens, output_tokens = nominal_lengths(resolved)
    constants = hardware["constants"]
    models = {}
    for m in resolved.models:
        models[m.id] = predict(runtime.facts(m), constants, prompt_tokens, output_tokens)
        models[m.id]["derived_from"] = m.derived_from
    return {
        "constants": constants,
        "calibration_model": hardware.get("per_token_overhead", {}).get("model_id"),
        "nominal": {"prompt_tokens": prompt_tokens, "output_tokens": output_tokens},
        "rules": RULES,
        "estimated_minutes": estimate_minutes(resolved, models),
        "models": models,
    }


def print_predictions(pred: dict[str, Any], log: Callable[[str], None]) -> None:
    log(f"\nPREDICTIONS (written before the run; {pred['nominal']['prompt_tokens']} prompt + "
        f"{pred['nominal']['output_tokens']} output tokens)")
    log(f"  {'model':16s} {'bytes/tok':>10s} {'ceiling':>8s} {'adjusted':>9s} {'overhead':>9s} {'prefill≤':>9s} {'weights+KV':>11s}")
    for model_id, p in pred["models"].items():
        d = p["decode"]
        log(f"  {model_id:16s} {d['bytes_per_token']['total'] / 1e9:8.3f}GB {d['ceiling_tps']:7.0f}  "
            f"{d['overhead_adjusted_tps']:8.0f}  {d['overhead_share']:8.0%}  {p['prefill']['ceiling_tps']:8.0f}  "
            f"{p['memory']['weights_plus_kv'] / 1e9:9.3f}GB")
    log("  (tok/s; ceiling = E0 bandwidth / bytes; adjusted adds the E0 per-token overhead)")
    if "estimated_minutes" in pred:
        log(f"  estimated wall time: {pred['estimated_minutes']:.0f} min\n")


def run_bench(resolved: ResolvedExperiment, *, runtime: Runtime | None = None, results_dir: Path | None = None,
              hardware_path: Path | None = None, log: Callable[[str], None] = print, **kwargs) -> RunStore:
    hardware_path = hardware_path or ROOT / "results" / "hardware_constants.json"
    if not hardware_path.exists():
        raise SystemExit(f"{hardware_path} not found: run `lab calibrate` (E0) first")
    hardware = json.loads(hardware_path.read_text())
    runtime = runtime or get_runtime(resolved.config.runtime)

    def before_run(store: RunStore, rt: Runtime) -> None:
        pred = build_predictions(resolved, rt, hardware)
        store.write_json("predictions.json", pred)
        print_predictions(pred, log)

    store = run_experiment(resolved, runtime=runtime, results_dir=results_dir, before_run=before_run, log=log, **kwargs)
    render(store.run_dir)
    log(f"report: {store.run_dir / 'report.md'}")
    return store
