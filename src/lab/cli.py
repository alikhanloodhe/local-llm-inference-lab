"""Command-line entry point: `lab <command>`.

The `lab` command: one subcommand per stage (run, bench, eval, analyze, publish, ...).
M0: info, env, models, run, calibrate, db rebuild. M1: bench, report. M2: data, eval, score. M3: analyze, convert.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

from lab import __version__

SUBPACKAGES = ("core", "runtimes", "benchmarking", "evaluation", "experiments", "analysis")


def _info(_: argparse.Namespace) -> int:
    print(f"local-llm-inference-lab {__version__}")
    print(f"python {platform.python_version()} on {platform.platform()}")
    print("subpackages: " + ", ".join(SUBPACKAGES))
    return 0


def _env(_: argparse.Namespace) -> int:
    from lab.core.environment import capture_environment

    print(json.dumps(capture_environment(), indent=2, default=str))
    return 0


def _models(args: argparse.Namespace) -> int:
    from lab.core.config import load_registry
    from lab.runtimes.mlx_runtime import ModelNotDownloaded, resolve_model_path, weight_bytes

    registry = load_registry()
    if args.download:
        from huggingface_hub import snapshot_download

        for model_id in args.download:
            m = registry.get(model_id)
            print(f"downloading {m.repo}@{m.revision[:10]} ...")
            print("  ->", snapshot_download(m.repo, revision=m.revision))
        return 0
    for m in registry.models:
        try:
            status = f"downloaded  {weight_bytes(resolve_model_path(m)) / 1e9:5.2f} GB"
        except ModelNotDownloaded:
            status = "-"
        print(f"{m.id:16s} stage {m.stage}  {m.quant_label:8s} {m.repo or m.path:45s} {status}")
    return 0


def _run(args: argparse.Namespace) -> int:
    from lab.core.config import load_experiment
    from lab.experiments.runner import run_experiment

    resolved = load_experiment(Path(args.config), runtime=args.runtime)
    store = run_experiment(resolved, results_dir=Path(args.results_dir) if args.results_dir else None,
                           allow_battery=args.allow_battery)
    summary = json.loads((store.run_dir / "summary.json").read_text())
    for model_id, s in summary["models"].items():
        mem = s["max_peak_memory_bytes"]
        print(f"  {model_id}: n={s['n_timed']}  median TTFT {s['median_ttft_s'] * 1e3:.1f} ms  "
              f"median decode {s['median_decode_tps']:.1f} tok/s  peak memory {mem / 1e9:.3f} GB")
    return 0


def _bench(args: argparse.Namespace) -> int:
    from lab.core.config import load_experiment
    from lab.experiments.bench import run_bench

    resolved = load_experiment(Path(args.config), runtime=args.runtime)
    run_bench(resolved, results_dir=Path(args.results_dir) if args.results_dir else None,
              hardware_path=Path(args.hardware) if args.hardware else None, allow_battery=args.allow_battery)
    return 0


def _report(args: argparse.Namespace) -> int:
    from lab.analysis.report import render
    from lab.core.storage import results_root

    run_dir = Path(args.run)
    if not run_dir.is_dir():
        run_dir = (Path(args.results_dir) if args.results_dir else results_root()) / "runs" / args.run
    render(run_dir)
    print(f"wrote {run_dir / 'report.md'}")
    return 0


def _data(args: argparse.Namespace) -> int:
    from lab.evaluation import datasets

    manifest = datasets.MANIFESTS / f"{args.name}.json"
    if args.action == "download":
        datasets.download_sources()
        print("downloaded pinned sources to datasets/raw/")
    elif args.action == "build":
        if args.name.startswith("context"):
            from lab.evaluation.context import build_context

            m = build_context(args.name)
        elif args.name.startswith("e10_math"):
            m = datasets.build_e10_math(args.name)
        else:
            m = datasets.build_core_v1(args.name)
        print(f"built {len(m['items'])} items -> datasets/processed/{args.name}.jsonl + {manifest.relative_to(datasets.ROOT)}")
    elif args.action == "verify":
        print(f"{datasets.verify(manifest)} items match their manifest hashes")
    return 0


def _eval(args: argparse.Namespace) -> int:
    from lab.core.config import load_experiment
    from lab.evaluation.scoring import render_eval
    from lab.experiments.runner import run_experiment

    resolved = load_experiment(Path(args.config), runtime=args.runtime)
    ds = resolved.config.dataset
    if ds is None:
        raise SystemExit("eval configs need a `dataset:` section")
    if ds.split in ("test", "all") and not args.allow_test:
        raise SystemExit("refusing to touch the held-out test split without --allow-test (final runs only)")
    store = run_experiment(resolved, results_dir=Path(args.results_dir) if args.results_dir else None,
                           allow_battery=args.allow_battery)
    print(render_eval(store.run_dir))
    return 0


def _score(args: argparse.Namespace) -> int:
    from lab.core.storage import results_root
    from lab.evaluation.scoring import render_eval

    run_dir = Path(args.run)
    if not run_dir.is_dir():
        run_dir = (Path(args.results_dir) if args.results_dir else results_root()) / "runs" / args.run
    print(render_eval(run_dir))
    return 0


def _analyze(args: argparse.Namespace) -> int:
    import yaml

    kind = yaml.safe_load(Path(args.config).read_text())["analysis"]
    if kind.startswith("e7"):
        from lab.analysis.serving_report import run_serving as run_analysis
    elif kind.startswith("e6"):
        from lab.analysis.kv_precision import run_kv as run_analysis
    elif kind.startswith("e5"):
        from lab.analysis.context_cost import run_context as run_analysis
    elif kind.startswith("e10"):
        from lab.analysis.structured import run_structured as run_analysis
    elif kind.startswith("e4"):
        from lab.analysis.truncation import run_truncation as run_analysis
    elif kind.startswith("e3"):
        from lab.analysis.temperature import run_temperature as run_analysis
    elif kind.startswith("e2"):
        from lab.analysis.quantization import run_quantization as run_analysis
    else:
        from lab.analysis.scaling import run_analysis

    out = run_analysis(Path(args.config))
    print((out / "report.md").read_text())
    print(f"report: {out / 'report.md'}")
    return 0


def _ppl(args: argparse.Namespace) -> int:
    import yaml

    from lab.experiments import perplexity

    if args.report:
        print(perplexity.render(perplexity.resolve_run(args.report)).read_text())
        return 0
    if not args.config:
        raise SystemExit("give a config, or --report RUN_ID")
    path = Path(args.config)
    if args.download:
        print(f"downloaded {perplexity.download(yaml.safe_load(path.read_text())['dataset'])}")
        return 0
    run_dir = perplexity.run_perplexity(path, allow_battery=args.allow_battery)
    print((run_dir / "report.md").read_text())
    return 0


def _e3_predict(args: argparse.Namespace) -> int:
    from lab.experiments import e3_predict

    if args.report:
        print(e3_predict.render(e3_predict.resolve_run(args.report)).read_text())
        return 0
    if not args.config:
        raise SystemExit("give a config, or --report RUN_ID")
    run_dir = e3_predict.run_e3_predict(Path(args.config), allow_battery=args.allow_battery)
    print((run_dir / "report.md").read_text())
    return 0


def _e4_predict(args: argparse.Namespace) -> int:
    from lab.experiments import e3_predict, e4_predict

    if args.report:
        print(e4_predict.render(e3_predict.resolve_run(args.report)).read_text())
        return 0
    if not args.config:
        raise SystemExit("give a config, or --report RUN_ID")
    run_dir = e4_predict.run_e4_predict(Path(args.config), allow_battery=args.allow_battery)
    print((run_dir / "report.md").read_text())
    return 0


def _e5_predict(args: argparse.Namespace) -> int:
    from lab.experiments import e5_predict

    if args.report:
        print(e5_predict.render(e5_predict.resolve_run(args.report)).read_text())
        return 0
    if not args.config:
        raise SystemExit("give a config, or --report RUN_ID")
    run_dir = e5_predict.run_e5_predict(Path(args.config), allow_battery=args.allow_battery)
    rep = run_dir / "report.md"
    print(rep.read_text() if rep.exists() else f"wrote {run_dir}")
    return 0


def _e7_predict(args: argparse.Namespace) -> int:
    from lab.experiments import serving

    if args.report:
        print(serving.render_predictions(serving.resolve_run(args.report)).read_text())
        return 0
    if not args.config:
        raise SystemExit("give a config, or --report RUN_ID")
    print((serving.run_e7_predict(Path(args.config)) / "report.md").read_text())
    return 0


def _e7_serve(args: argparse.Namespace) -> int:
    from lab.experiments import serving

    print(f"wrote {serving.run_e7_serve(Path(args.config), allow_battery=args.allow_battery)}")
    return 0


def _publish(args: argparse.Namespace) -> int:
    from lab.publish import run_publish

    out = run_publish(Path(args.config), check_only=args.check)
    if not args.check:
        led = out["ledger"]
        counts = {v: sum(r["verdict"] == v for r in led) for v in ("supported", "partly", "not supported")}
        print(f"ledger: {len(led)} hypotheses {counts}; {out['pages']} pages -> {out['site']}; "
              f"README block {'updated' if out['readme_changed'] else 'unchanged'}")
        for m in out["missing"]:
            print(f"MISSING: {m}")
    bad = out["unmatched_numbers"]
    for f, toks in bad.items():
        print(f"number check FAILED in {f}: {', '.join(toks)}")
    if not bad:
        print("number check passed: every number in the hand-written texts appears in a generated file")
    return 1 if bad or out.get("missing") else 0


def _convert(args: argparse.Namespace) -> int:
    from lab.core.config import load_registry
    from lab.core.convert import (compare_weights, convert_model, derived_models, output_dir, predict_bytes,
                                  source_tensors)
    from lab.runtimes.mlx_runtime import resolve_model_path, weight_bytes

    registry = load_registry()
    if args.compare:
        a, b = (registry.get(i) for i in args.compare)
        r = compare_weights(resolve_model_path(a), resolve_model_path(b))
        print(f"{a.id} vs {b.id}: {r['identical']} tensors byte-identical, {len(r['differ'])} differ, "
              f"{len(r['dtype_or_shape_differ'])} differ in dtype/shape, {len(r['only_a'])}/{len(r['only_b'])} only in one")
        for name, frac in r["differ"][:10]:
            print(f"  differ: {name}  ({100 * frac:.3f}% of elements)")
        for name, x, y in r["dtype_or_shape_differ"][:10]:
            print(f"  dtype/shape: {name}  {x} vs {y}")
        return 0
    targets = derived_models(registry) if args.all or not args.ids else [registry.get(i) for i in args.ids]
    if not args.check:
        for m in targets:
            if output_dir(m).exists():
                print(f"{m.id}: already converted ({output_dir(m)}), skipped")
                continue
            print(f"{m.id}: converting {m.derived_from} -> {m.quant_label} ...")
            rec = convert_model(m, registry)
            print(f"  done in {rec['seconds']:.0f} s, {rec['weight_bytes'] / 1e9:.3f} GB")
    print(f"\n{'model':16s} {'bits/w':>6s} {'predicted GB':>12s} {'measured GB':>11s} {'error':>8s}  load test")
    for m in targets:
        src = resolve_model_path(registry.get(m.derived_from))
        pred = predict_bytes(source_tensors(src), m.quant.bits, m.quant.group_size)["exact"]
        try:
            got = weight_bytes(resolve_model_path(m))
        except Exception:
            print(f"{m.id:16s} not converted")
            continue
        line = f"{m.id:16s} {m.quant.bits + 32 / m.quant.group_size:6.2f} {pred / 1e9:12.3f} {got / 1e9:11.3f} {100 * (got / pred - 1):+7.3f}%"
        if args.check:
            line += "  " + _load_test(m)
        print(line)
    return 0


def _load_test(model) -> str:
    """Load the model and answer one short greedy prompt (no timing)."""
    from lab.core.config import GenerationConfig
    from lab.runtimes.base import GenerationRequest
    from lab.runtimes.mlx_runtime import MLXRuntime

    rt = MLXRuntime()
    rt.load(model)
    gen = GenerationConfig(temperature=0.0, max_tokens=24, system_prompt="You are a helpful assistant.")
    res = rt.generate(GenerationRequest("load-test", "What is the capital of France? Answer in one sentence.", gen, 0))
    rt.unload()
    return repr(res.text.strip()[:70])


def _calibrate(args: argparse.Namespace) -> int:
    from lab.benchmarking.calibration import run_calibration
    from lab.core.config import PreflightConfig, ROOT
    from lab.core.environment import capture_environment
    from lab.core.preflight import run_preflight

    report = run_preflight(PreflightConfig(), allow_battery=args.allow_battery)
    for w in report.warnings:
        print(f"WARNING: {w}")
    result = run_calibration(args.model)
    result["environment"] = capture_environment({"preflight": report.__dict__})
    out = Path(args.out) if args.out else ROOT / "results" / "hardware_constants.json"
    out.write_text(json.dumps(result, indent=2, default=str) + "\n")
    c, bw, o = result["constants"], result["bandwidth"], result["per_token_overhead"]
    print(f"\nbandwidth  reduce {bw['reduce']['gb_per_s']:.0f}  copy {bw['copy']['gb_per_s']:.0f}  "
          f"4-bit matvec {bw['qmatvec_4bit']['gb_per_s']:.0f} GB/s   (spec 273; matvec = {c['bandwidth_share_of_spec']:.0%})")
    print(f"matmul     bf16 {c['matmul_tflops_bf16']:.2f} TFLOPS (best size)")
    print(f"overhead   {o['ms_per_token']:.2f} ms/token measured = {o['weight_stream_ms']:.2f} ms weight streaming "
          f"+ {o['overhead_ms']:.2f} ms fixed ({o['overhead_share']:.0%})")
    print(f"GPU limit  {c['gpu_working_set_bytes'] / 1e9:.1f} GB working set "
          f"(iogpu.wired_limit_mb = {result['memory_limits']['iogpu_wired_limit_mb']})")
    print(f"wrote {out}")
    return 0


def _db(args: argparse.Namespace) -> int:
    from lab.core.storage import rebuild

    counts = rebuild(Path(args.results_dir) if args.results_dir else None)
    print(f"rebuilt lab.db from {len(counts)} runs, {sum(counts.values())} records")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="lab", description="Local LLM Inference Lab")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("info", help="show version and environment").set_defaults(func=_info)
    sub.add_parser("env", help="print the environment capture as JSON").set_defaults(func=_env)

    p = sub.add_parser("models", help="list registry models and download status")
    p.add_argument("--download", nargs="+", metavar="ID", help="download these model ids (ask before large ones)")
    p.set_defaults(func=_models)

    p = sub.add_parser("run", help="run an experiment config")
    p.add_argument("config")
    p.add_argument("--runtime", choices=["mlx", "fake"], help="override the config's runtime")
    p.add_argument("--results-dir", help="default: results/")
    p.add_argument("--allow-battery", action="store_true", help="run on battery (timings flagged invalid)")
    p.set_defaults(func=_run)

    p = sub.add_parser("bench", help="predictions, timed run, predicted-vs-measured report")
    p.add_argument("config")
    p.add_argument("--runtime", choices=["mlx", "fake"])
    p.add_argument("--results-dir")
    p.add_argument("--hardware", help="default: results/hardware_constants.json")
    p.add_argument("--allow-battery", action="store_true")
    p.set_defaults(func=_bench)

    p = sub.add_parser("report", help="regenerate a run's report from its stored files")
    p.add_argument("run", help="run id or run directory")
    p.add_argument("--results-dir")
    p.set_defaults(func=_report)

    p = sub.add_parser("data", help="evaluation datasets")
    p.add_argument("action", choices=["download", "build", "verify"])
    p.add_argument("--name", default="core_v1")
    p.set_defaults(func=_data)

    p = sub.add_parser("eval", help="generate on a dataset split, then score")
    p.add_argument("config")
    p.add_argument("--runtime", choices=["mlx", "fake"])
    p.add_argument("--results-dir")
    p.add_argument("--allow-test", action="store_true", help="allow the held-out test split (final runs only)")
    p.add_argument("--allow-battery", action="store_true")
    p.set_defaults(func=_eval)

    p = sub.add_parser("score", help="re-score an eval run from its stored records")
    p.add_argument("run", help="run id or run directory")
    p.add_argument("--results-dir")
    p.set_defaults(func=_score)

    p = sub.add_parser("analyze", help="cross-run analysis report (e.g. E1 scaling) from stored runs")
    p.add_argument("config", help="e.g. configs/analysis/e1.yaml")
    p.set_defaults(func=_analyze)

    p = sub.add_parser("ppl", help="M3/E2: perplexity on WikiText-2 (pinned), predictions first")
    p.add_argument("config", nargs="?", help="e.g. configs/experiments/e2_perplexity.yaml")
    p.add_argument("--download", action="store_true", help="download the pinned dataset file and stop")
    p.add_argument("--report", metavar="RUN_ID", help="re-render a stored perplexity run's report")
    p.add_argument("--allow-battery", action="store_true")
    p.set_defaults(func=_ppl)

    p = sub.add_parser("e3-predict", help="M4/E3: next-token probabilities of a greedy run -> E3 predictions")
    p.add_argument("config", nargs="?", help="e.g. configs/experiments/e3_predict.yaml")
    p.add_argument("--report", metavar="RUN_ID", help="re-render a stored e3-predict run's report")
    p.add_argument("--allow-battery", action="store_true")
    p.set_defaults(func=_e3_predict)
    p = sub.add_parser("e4-predict", help="M4/E4 Part A: risk of an unlikely token per sampler setting")
    p.add_argument("config", nargs="?", help="e.g. configs/experiments/e4_predict.yaml")
    p.add_argument("--report", metavar="RUN_ID", help="re-render a stored e4-predict run's report")
    p.add_argument("--allow-battery", action="store_true")
    p.set_defaults(func=_e4_predict)
    p = sub.add_parser("e5-predict", help="M5: E5/E6 predictions from config.json, E0 constants and a KV calibration run")
    p.add_argument("config", nargs="?", help="e.g. configs/experiments/e5_predict.yaml")
    p.add_argument("--report", metavar="RUN_ID", help="re-render a stored e5-predict run's report")
    p.add_argument("--allow-battery", action="store_true")
    p.set_defaults(func=_e5_predict)

    p = sub.add_parser("e7-predict", help="M6: E7 serving predictions (E0 constants, E5 prefill rate and small-batch probe)")
    p.add_argument("config", nargs="?", help="e.g. configs/experiments/e7_predict.yaml")
    p.add_argument("--report", metavar="RUN_ID", help="re-render a stored e7-predict run's report")
    p.set_defaults(func=_e7_predict)
    p = sub.add_parser("e7-serve", help="M6: E7 load run against mlx_lm.server (B simultaneous streaming requests)")
    p.add_argument("config", help="e.g. configs/experiments/e7_serving.yaml")
    p.add_argument("--allow-battery", action="store_true", help="non-timing test run on battery")
    p.set_defaults(func=_e7_serve)

    p = sub.add_parser("publish", help="M8: hypothesis ledger, static site, README block, number check")
    p.add_argument("config", nargs="?", default="configs/publish.yaml")
    p.add_argument("--check", action="store_true", help="only run the number check on the hand-written texts")
    p.set_defaults(func=_publish)

    p = sub.add_parser("convert", help="M3/E2: quantize bf16 checkpoints locally (mlx_lm.convert) and check them")
    p.add_argument("ids", nargs="*", help="derived model ids (default: all derived models)")
    p.add_argument("--all", action="store_true", help="every derived model in the registry")
    p.add_argument("--check", action="store_true", help="no conversion: sizes vs prediction + a load test")
    p.add_argument("--compare", nargs=2, metavar="ID", help="tensor-by-tensor comparison of two models")
    p.set_defaults(func=_convert)

    p = sub.add_parser("calibrate", help="E0: measure hardware constants")
    p.add_argument("--model", default="qwen0.5b-q4", help="model for the per-token overhead floor")
    p.add_argument("--out", help="default: results/hardware_constants.json")
    p.add_argument("--allow-battery", action="store_true")
    p.set_defaults(func=_calibrate)

    p = sub.add_parser("db", help="SQLite index")
    p.add_argument("action", choices=["rebuild"])
    p.add_argument("--results-dir")
    p.set_defaults(func=_db)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
