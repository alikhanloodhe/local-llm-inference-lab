"""Command-line entry point: `lab <command>`.

Commands are added module by module (docs/DESIGN.md §11).
M0: info, env, models, run, calibrate, db rebuild. M1: bench, report. M2: data, eval, score.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

from lab import __version__

SUBPACKAGES = ("core", "runtimes", "benchmarking", "evaluation", "experiments", "analysis", "api")


def _info(_: argparse.Namespace) -> int:
    print(f"open-llm-systems-lab {__version__}")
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
        print(f"{m.id:14s} stage {m.stage}  {m.quant_label:8s} {m.repo or m.path:45s} {status}")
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
    parser = argparse.ArgumentParser(prog="lab", description="Open LLM Systems Lab")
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
