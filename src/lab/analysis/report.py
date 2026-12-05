"""Benchmark report: predicted vs measured, generated only from stored files (never edited by hand).

Inputs in the run directory: records.jsonl, loads.jsonl, predictions.json (written before the run).
Outputs: report.md and decode_vs_bytes.png in the same directory. `lab report <run>` regenerates both.

Statistics (DESIGN.md §6.3, §11.1): the unit is the prompt. Throughputs are averaged over
repetitions within a prompt, then the median over prompts gets a 95% bootstrap CI.
TTFT and latency are reported as median and p95 over all timed requests.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from lab.analysis.stats import bootstrap_ci

SPEC_BANDWIDTH_GBS = 273.0
H12B_TOLERANCE = 0.15
H12B_MIN_NON_EMBEDDING = 2e9     # 3B and up; below this the per-token overhead inflates the ratio
H21_TOLERANCE = 0.10
H22_TOLERANCE = 0.10
H23_MARGIN = 0.05                # measurement noise allowed before "faster than bf16" counts

# Pre-registered thresholds (DESIGN.md §8 E1). Written into predictions.json before every run.
RULES = {
    "H1.1": "decode reaches k = 0.8-0.9 of the spec-bandwidth ceiling (273 GB/s / bytes per token); "
            "0.5B falls well below (k < 0.6) because fixed per-token overhead dominates",
    "H1.1-overhead": "decode within ±10% of the overhead-adjusted prediction (1 / (overhead + bytes/BW_E0)); "
                     "the model used to calibrate the overhead in E0 is not a test",
    "H1.2": "prefill throughput (prompt_tokens / TTFT) >= 10x decode throughput at every size",
    "H1.2b": "prefill / decode within ±15% of the predicted ratio (prefill ceiling / E0 decode ceiling) for every "
             "model with >= 2B non-embedding parameters; smaller models are reported, not tested "
             "(added 2026-12-03 after M1, see DESIGN.md §8 E1)",
    "H1.4": "resident memory at the last token (MLX active memory) within 10% of weights + KV cache at the "
            "final context; peak memory, which adds the prefill transient, is reported separately",
    # E2 (DESIGN.md §8 E2), written 2026-12-04 before the E2 speed run.
    "H2.1": "resident memory at the last token within ±10% of weights + KV cache, for every model; "
            "the memory saved vs the bf16 model of the same size is reported",
    "H2.2": "decode within ±10% of the overhead-adjusted prediction (1 / (overhead + bytes/BW_E0)), for every model; "
            "the spec-bandwidth ceilings are reported alongside",
    "H2.3": "no quantized model converted from the largest bf16 model in the run (7B) has prefill throughput more "
            "than 5% above that bf16 model's; other sizes are reported, not tested",
}
H1_RULES = [h for h in RULES if h.startswith("H1")]
H2_RULES = [h for h in RULES if h.startswith("H2")]


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()] if path.exists() else []


def _median_ci(per_prompt: pd.Series) -> tuple[float, float, float]:
    return bootstrap_ci(per_prompt.to_numpy(), statistic=np.median)


def model_stats(records: pd.DataFrame, loads: pd.DataFrame) -> pd.DataFrame:
    rows = []
    timed = records[~records["is_warmup"]]
    for model_id, part in timed.groupby("model_id", sort=False):
        per_prompt = part.groupby("prompt_id")[["decode_tps", "prefill_tps"]].mean()
        dec, dec_lo, dec_hi = _median_ci(per_prompt["decode_tps"])
        pre, pre_lo, pre_hi = _median_ci(per_prompt["prefill_tps"])
        cold = records[(records["model_id"] == model_id) & records["cold_request"]]
        model_loads = loads[loads["model_id"] == model_id] if len(loads) else loads
        rows.append({
            "model_id": model_id, "n_requests": len(part), "n_prompts": part["prompt_id"].nunique(),
            "n_blocks": part["block"].nunique(),
            "prompt_tokens": float(part["prompt_tokens"].median()), "output_tokens": float(part["output_tokens"].median()),
            "decode_tps": dec, "decode_ci": (dec_lo, dec_hi),
            "prefill_tps": pre, "prefill_ci": (pre_lo, pre_hi),
            "ttft_ms_median": 1e3 * part["ttft_s"].median(), "ttft_ms_p95": 1e3 * part["ttft_s"].quantile(0.95),
            "latency_s_median": part["t_last_token"].median(), "latency_s_p95": part["t_last_token"].quantile(0.95),
            "cold_ttft_ms_median": 1e3 * cold["ttft_s"].median() if len(cold) else float("nan"),
            "peak_memory_bytes": int(part["peak_memory_bytes"].max()),
            "resident_bytes": float(part["active_memory_bytes"].median()),
            "load_s_median": float(model_loads["load_time_s"].median()) if len(model_loads) else float("nan"),
            "load_n": len(model_loads),
        })
    return pd.DataFrame(rows)


def evaluate(stats: pd.DataFrame, predictions: dict[str, Any]) -> pd.DataFrame:
    """Join measurements with predictions and apply the pre-registered rules."""

    calib = predictions.get("calibration_model")
    rows = []
    for s in stats.to_dict("records"):
        p = predictions["models"][s["model_id"]]
        bytes_tok = p["decode"]["bytes_per_token"]["total"]
        spec_ceiling = SPEC_BANDWIDTH_GBS * 1e9 / bytes_tok
        k_spec = s["decode_tps"] / spec_ceiling
        vs_adjusted = s["decode_tps"] / p["decode"]["overhead_adjusted_tps"]
        mem_pred = p["memory"]["weights_plus_kv"]
        mem_ratio = s["resident_bytes"] / mem_pred
        prefill_ratio = s["prefill_tps"] / s["decode_tps"]
        pred_prefill_ratio = p["prefill"]["ceiling_tps"] / p["decode"]["ceiling_tps"]
        rows.append({
            **s,
            "quant_bits": p.get("quant_bits", 16),
            "derived_from": p.get("derived_from"),
            "bytes_per_token": bytes_tok,
            "pred_ceiling_spec_tps": spec_ceiling,
            "pred_ceiling_e0_tps": p["decode"]["ceiling_tps"],
            "pred_adjusted_tps": p["decode"]["overhead_adjusted_tps"],
            "pred_prefill_ceiling_tps": p["prefill"]["ceiling_tps"],
            "pred_memory_bytes": mem_pred,
            "non_embedding_params": p["params"]["non_embedding"],
            "k_spec": k_spec, "decode_vs_adjusted": vs_adjusted, "prefill_to_decode": prefill_ratio,
            "pred_prefill_to_decode": pred_prefill_ratio,
            "memory_ratio": mem_ratio,
            "is_calibration_model": s["model_id"] == calib,
        })
    return pd.DataFrame(rows)


NOT_TESTABLE = "not testable"


def verdicts(ev: pd.DataFrame) -> dict[str, tuple[str, str]]:
    """A rule over an empty set is not testable, never vacuously 'supported'."""

    smallest = ev.loc[ev["bytes_per_token"].idxmin()]
    larger = ev[ev["model_id"] != smallest["model_id"]]
    in_band = larger["k_spec"].between(0.8, 0.9)
    h11 = in_band.all() and smallest["k_spec"] < 0.6
    h11_detail = ", ".join(f"{r.model_id} k={r.k_spec:.2f}" for r in ev.itertuples())

    tested = ev[~ev["is_calibration_model"]]
    within = (tested["decode_vs_adjusted"] - 1).abs() <= 0.10
    h11o_detail = ", ".join(f"{r.model_id} {r.decode_vs_adjusted - 1:+.1%}" for r in tested.itertuples()) or \
        "only the calibration model was run"

    h12 = (ev["prefill_to_decode"] >= 10).all()
    h12_detail = ", ".join(f"{r.model_id} {r.prefill_to_decode:.1f}x" for r in ev.itertuples())

    ratio_dev = ev["prefill_to_decode"] / ev["pred_prefill_to_decode"] - 1
    h12b_tested = ev["non_embedding_params"] >= H12B_MIN_NON_EMBEDDING
    h12b_within = ratio_dev[h12b_tested].abs() <= H12B_TOLERANCE
    h12b_detail = ", ".join(
        f"{r.model_id} {r.prefill_to_decode:.1f}x vs {r.pred_prefill_to_decode:.1f}x ({d:+.0%})"
        + ("" if t else " (not tested)")
        for r, d, t in zip(ev.itertuples(), ratio_dev, h12b_tested))

    h14 = ((ev["memory_ratio"] - 1).abs() <= 0.10).all()
    h14_detail = ", ".join(f"{r.model_id} {r.memory_ratio - 1:+.0%}" for r in ev.itertuples())

    def label(ok: bool, partial: bool = False) -> str:
        return "supported" if ok else ("partly supported" if partial else "not supported")

    return {
        "H1.1": (label(h11, in_band.any() or smallest["k_spec"] < 0.6) if len(larger) else NOT_TESTABLE, h11_detail),
        "H1.1-overhead": (label(within.all(), within.any()) if len(tested) else NOT_TESTABLE, h11o_detail),
        "H1.2": (label(h12, (ev["prefill_to_decode"] >= 10).any()), h12_detail),
        "H1.2b": (label(h12b_within.all(), h12b_within.any()) if h12b_tested.any() else NOT_TESTABLE, h12b_detail),
        "H1.4": (label(h14, ((ev["memory_ratio"] - 1).abs() <= 0.10).any()), h14_detail),
    }


def with_reference(ev: pd.DataFrame) -> pd.DataFrame:
    """Each model's bf16 model of the same architecture (same non-embedding parameter count), if in the run."""

    refs = ev[ev["quant_bits"] == 16].set_index("non_embedding_params")
    out = ev.copy()
    out["reference"] = [refs.loc[n, "model_id"] if n in refs.index and b != 16 else None
                        for n, b in zip(ev["non_embedding_params"], ev["quant_bits"])]
    ref_of = refs.reset_index().set_index("model_id")
    for col in ("prefill_tps", "decode_tps", "resident_bytes", "pred_adjusted_tps", "pred_memory_bytes"):
        out[f"ref_{col}"] = [ref_of.loc[r, col] if isinstance(r, str) else np.nan for r in out["reference"]]
    return out


def h2_verdicts(ev: pd.DataFrame) -> dict[str, tuple[str, str]]:
    def label(ok: bool, partial: bool = False) -> str:
        return "supported" if ok else ("partly supported" if partial else "not supported")

    mem_ok = (ev["memory_ratio"] - 1).abs() <= H21_TOLERANCE
    h21_detail = ", ".join(f"{r.model_id} {r.memory_ratio - 1:+.1%}" for r in ev.itertuples())

    dec_ok = (ev["decode_vs_adjusted"] - 1).abs() <= H22_TOLERANCE
    h22_detail = ", ".join(f"{r.model_id} {r.decode_vs_adjusted - 1:+.1%}" for r in ev.itertuples())

    ev = with_reference(ev)
    refs = ev[ev["quant_bits"] == 16]
    if len(refs):
        largest = refs.loc[refs["non_embedding_params"].idxmax(), "model_id"]
        tested = ev[ev["derived_from"] == largest]
        reported = ev[ev["reference"].notna() & (ev["derived_from"] != largest)]
        pre_ok = tested["prefill_tps"] <= (1 + H23_MARGIN) * tested["ref_prefill_tps"]
        h23_detail = ", ".join(f"{r.model_id} {r.prefill_tps / r.ref_prefill_tps:.2f}x" for r in tested.itertuples())
        if len(reported):
            h23_detail += "; reported: " + ", ".join(
                f"{r.model_id} {r.prefill_tps / r.ref_prefill_tps:.2f}x" for r in reported.itertuples())
        h23 = (label(pre_ok.all(), pre_ok.any()) if len(tested) else NOT_TESTABLE, h23_detail or "no converted models")
    else:
        h23 = (NOT_TESTABLE, "no bf16 model in the run")
    return {
        "H2.1": (label(mem_ok.all(), mem_ok.any()), h21_detail),
        "H2.2": (label(dec_ok.all(), dec_ok.any()), h22_detail),
        "H2.3": h23,
    }


# --- chart ---------------------------------------------------------------------------------------

# Reference categorical palette, slots 1-3 in fixed order (validated: CVD and normal-vision pass on
# white; slots 2-3 are below 3:1 contrast, so every series is also direct-labeled and differs in style).
SERIES = {"measured": "#257de0", "ceiling": "#f47230", "adjusted": "#00b894"}
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def decode_chart(ev: pd.DataFrame, constants: dict[str, Any], out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bw = constants["bandwidth_gbs"] * 1e9
    overhead = constants["per_token_overhead_ms"] / 1e3
    x = np.geomspace(ev["bytes_per_token"].min() * 0.6, ev["bytes_per_token"].max() * 1.6, 200)

    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=150)
    ax.plot(x / 1e9, SPEC_BANDWIDTH_GBS * 1e9 / x, color=SERIES["ceiling"], lw=2, ls="--",
            label="Ceiling: 273 GB/s spec ÷ bytes")
    ax.plot(x / 1e9, 1 / (overhead + x / bw), color=SERIES["adjusted"], lw=2,
            label=f"Prediction: {overhead * 1e3:.2f} ms + bytes ÷ {bw / 1e9:.0f} GB/s")
    ax.scatter(ev["bytes_per_token"] / 1e9, ev["decode_tps"], s=64, color=SERIES["measured"], zorder=3,
               edgecolors="white", linewidths=2, label="Measured (median over prompts)")
    for r in ev.itertuples():
        lo, hi = r.decode_ci
        ax.vlines(r.bytes_per_token / 1e9, lo, hi, color=SERIES["measured"], lw=2, zorder=2)
    # One label per position: models with the same bytes/token share it. Neighbours closer than 15%
    # in bytes alternate between above-right and below-left so their labels do not overlap.
    groups: list[list] = []
    for r in ev.sort_values("bytes_per_token").itertuples():
        if groups and r.bytes_per_token / groups[-1][0].bytes_per_token < 1.02:
            groups[-1].append(r)
        else:
            groups.append([r])
    flip = False
    for i, g in enumerate(groups):
        close = i > 0 and g[0].bytes_per_token / groups[i - 1][0].bytes_per_token < 1.15
        flip = (not flip) if close else False
        names = " / ".join(r.model_id for r in g)
        speeds = " / ".join(f"{r.decode_tps:.0f}" for r in g)
        ax.annotate(f"{names}  {speeds} tok/s", (g[0].bytes_per_token / 1e9, g[0].decode_tps),
                    xytext=(-8, -12) if flip else (8, 6), ha="right" if flip else "left",
                    textcoords="offset points", fontsize=8.5, color=INK,
                    bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none", "alpha": 0.85})
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Bytes read per decode token (GB, log)", color=INK2, fontsize=9)
    ax.set_ylabel("Decode throughput (tok/s, log)", color=INK2, fontsize=9)
    ax.set_title("Decode speed vs bytes read per token", color=INK, fontsize=11, loc="left")
    ax.grid(True, which="major", color=GRID, lw=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    from matplotlib.ticker import FuncFormatter, LogLocator

    plain = FuncFormatter(lambda v, _: f"{v:g}")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
        axis.set_major_formatter(plain)
        axis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
    ax.tick_params(colors=INK2, labelsize=8)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="lower left")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


# --- markdown ------------------------------------------------------------------------------------

def _gb(b: float) -> str:
    return f"{b / 1e9:.3f}"


def _hypotheses(run_dir: Path) -> list[str]:
    import yaml

    path = run_dir / "config.yaml"
    cfg = yaml.safe_load(path.read_text()) if path.exists() else {}
    cfg = cfg.get("config", cfg) if isinstance(cfg, dict) else {}
    return list(cfg.get("hypotheses") or [])


def _quantization_section(ev: pd.DataFrame) -> list[str]:
    """E2: every quantized model next to the bf16 model of the same size (H2.1-H2.3)."""

    q = with_reference(ev)
    q = q[q["reference"].notna()].sort_values(["non_embedding_params", "quant_bits"], ascending=[False, False])
    L = ["", "## Quantization vs bf16 (same size)", "",
         "Ratios are quantized ÷ bf16. *Predicted* uses the same formulas as the tables above.", "",
         "| Model | Bits | Resident memory saved: predicted / measured | Decode speed-up: predicted / measured | "
         "Prefill ratio (measured) |", "|---|---|---|---|---|"]
    for r in q.itertuples():
        saved_pred = 1 - r.pred_memory_bytes / r.ref_pred_memory_bytes
        saved_meas = 1 - r.resident_bytes / r.ref_resident_bytes
        L.append(f"| {r.model_id} (vs {r.reference}) | {r.quant_bits} | {saved_pred:.1%} / {saved_meas:.1%} | "
                 f"{r.pred_adjusted_tps / r.ref_pred_adjusted_tps:.2f}x / {r.decode_tps / r.ref_decode_tps:.2f}x | "
                 f"{r.prefill_tps / r.ref_prefill_tps:.2f}x |")
    return L


def render(run_dir: Path) -> str:
    records = pd.DataFrame(_read_jsonl(run_dir / "records.jsonl"))
    loads = pd.DataFrame(_read_jsonl(run_dir / "loads.jsonl"))
    predictions = json.loads((run_dir / "predictions.json").read_text())
    constants = predictions["constants"]
    ev = evaluate(model_stats(records, loads), predictions)
    ev = ev.sort_values("bytes_per_token")
    decode_chart(ev, constants, run_dir / "decode_vs_bytes.png")
    env = json.loads((run_dir / "environment.json").read_text())
    listed = _hypotheses(run_dir)
    has_h1 = not listed or any(h.startswith("H1") for h in listed)
    has_h2 = any(h.startswith("H2") for h in listed)
    v = {**(verdicts(ev) if has_h1 else {}), **(h2_verdicts(ev) if has_h2 else {})}

    L = [f"# Benchmark report: {run_dir.name}", "",
         "*Generated by `lab report` from records.jsonl, loads.jsonl and predictions.json. Do not edit.*", "",
         f"- Config hash `{records['config_hash'].iloc[0]}`, runtime {records['runtime'].iloc[0]} "
         f"{records['runtime_version'].iloc[0]}, greedy, ignore_eos={bool(records['ignore_eos'].iloc[0])}",
         f"- Power: on AC = {env.get('on_ac_power')}; background CPU at preflight "
         f"{env.get('preflight', {}).get('background_cpu_percent')}%; thermal: {env.get('thermal_state')}",
         f"- Hardware constants (E0): bandwidth {constants['bandwidth_gbs']:.0f} GB/s (4-bit matvec), "
         f"overhead {constants['per_token_overhead_ms']:.2f} ms/token, matmul {constants['matmul_tflops_bf16']:.2f} TFLOPS",
         f"- Predictions were written before the run at nominal lengths "
         f"{predictions['nominal']['prompt_tokens']} prompt + {predictions['nominal']['output_tokens']} output tokens.", "",
         "## Hypotheses (preliminary; formal test in E1 / M3)" if not has_h2 else "## Hypotheses (rules written before the run)", "",
         "| Hypothesis | Rule (pre-registered) | Verdict | Evidence |", "|---|---|---|---|"]
    for h, (verdict, detail) in v.items():
        L.append(f"| {h} | {RULES[h]} | **{verdict}** | {detail} |")

    L += ["", "## Decode: predicted vs measured", "", "![decode vs bytes](decode_vs_bytes.png)", "",
          "| Model | Bytes/token (GB) | Spec ceiling | E0 ceiling | Overhead-adjusted | **Measured** (95% CI) | k (vs spec) | vs adjusted |",
          "|---|---|---|---|---|---|---|---|"]
    for r in ev.itertuples():
        mark = " (calibration point)" if r.is_calibration_model else ""
        L.append(f"| {r.model_id} | {_gb(r.bytes_per_token)} | {r.pred_ceiling_spec_tps:.0f} | {r.pred_ceiling_e0_tps:.0f} | "
                 f"{r.pred_adjusted_tps:.0f} | **{r.decode_tps:.1f}** ({r.decode_ci[0]:.1f}–{r.decode_ci[1]:.1f}) | "
                 f"{r.k_spec:.2f} | {r.decode_vs_adjusted - 1:+.1%}{mark} |")

    L += ["", "## Prefill, latency, memory", "",
          "| Model | Prompt tok | Prefill tok/s (95% CI) | Prefill ceiling | Achieved linear TFLOPS | Prefill ÷ decode | "
          "TTFT median / p95 (ms) | Cold-request TTFT (ms) | Latency median / p95 (s) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in ev.itertuples():
        L.append(f"| {r.model_id} | {r.prompt_tokens:.0f} | {r.prefill_tps:.0f} ({r.prefill_ci[0]:.0f}–{r.prefill_ci[1]:.0f}) | "
                 f"{r.pred_prefill_ceiling_tps:.0f} | {2 * r.prefill_tps * r.non_embedding_params / 1e12:.2f} | "
                 f"{r.prefill_to_decode:.1f}x | {r.ttft_ms_median:.0f} / {r.ttft_ms_p95:.0f} | {r.cold_ttft_ms_median:.0f} | "
                 f"{r.latency_s_median:.2f} / {r.latency_s_p95:.2f} |")
    L += ["", "| Model | Weights (GB) | Predicted weights + KV (GB) | Resident at last token (GB) | vs predicted | "
          "Peak (GB) | Prefill transient (GB) | Load time median (s, n) |",
          "|---|---|---|---|---|---|---|---|"]
    for r in ev.itertuples():
        w = predictions["models"][r.model_id]["memory"]["weights"]
        L.append(f"| {r.model_id} | {_gb(w)} | {_gb(r.pred_memory_bytes)} | {_gb(r.resident_bytes)} | {r.memory_ratio - 1:+.1%} | "
                 f"{_gb(r.peak_memory_bytes)} | {_gb(r.peak_memory_bytes - r.resident_bytes)} | {r.load_s_median:.2f} ({r.load_n}) |")

    if has_h2:
        L += _quantization_section(ev)

    n = ev.iloc[0]
    L += ["", "## Notes and limitations", "",
          f"- n per model: {int(n.n_requests)} timed requests = {int(n.n_prompts)} prompts × {int(n.n_blocks)} blocks. "
          "CIs resample prompts; with identical-length synthetic prompts they mostly reflect run-to-run noise.",
          "- Prefill tok/s = prompt_tokens / TTFT, which includes templating, tokenization and one sampling step. "
          "It is a lower bound on true prefill speed.",
          "- Achieved linear TFLOPS = 2 · prefill tok/s · non-embedding params: the achieved linear-layer TFLOPS. "
          "If prefill were purely compute-bound at a fixed efficiency, this column would be constant across sizes.",
          "- Load times after a model's first load come from the OS page cache (warm disk). Cold-disk loads need `sudo purge` and are not measured.",
          "- Peak memory exceeds resident memory by a prefill transient: mlx-lm evaluates the whole prefill graph "
          "in one call, so every layer's activations coexist. Evaluating layer by layer cut it from 823 MB to 51 MB "
          "for 1000 tokens on 0.5B (M1 investigation). It grows with prompt length up to the 2048-token prefill chunk.",
          "- The cold-request TTFT is the first request after each load: it includes Metal kernel compilation and buffer allocation.",
          ]
    if ev["is_calibration_model"].any():
        L.append(f"- {predictions.get('calibration_model')} was used to calibrate the per-token overhead in E0, so its "
                 "overhead-adjusted prediction is a fit, not a test.")
    L.append("")
    text = "\n".join(L)
    (run_dir / "report.md").write_text(text, encoding="utf-8")
    return text
