"""E7 report (M6 Task 2, DESIGN.md §8 E7): batching in serving. `lab analyze configs/analysis/e7.yaml`.

From stored runs only: the serving run (`lab e7-serve`, one record per request) and the prediction run
(`lab e7-predict`, computed before it).

Measures, per cell (L, B) = (prompt tokens, simultaneous users), medians over all requests of all repetitions:
- H7.1 step time vs the bandwidth model (±15%, 8 cells; supported ≥ 7, partly 4–6).
- H7.1b step time vs the E5 small-batch staircase (same rule).
- H7.2 TTFT vs B · prefill FLOPs / R + t0 (±25%, B ≥ 2, 6 cells; supported ≥ 5, partly 3–4).
- Validity: exact prompt tokens, 0 cached, 128 output tokens, no errors, first chunks of a block within 2 step times.
- C7.1 (reported): batched answers identical to the B = 1 answer for the same prompt.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from lab.analysis.scaling import RUNS, _read_jsonl, _style
from lab.core.config import ROOT

STEP_TOL, TTFT_TOL = 0.15, 0.25
L_COLORS = {128: "#2a6fdb", 4096: "#e07b39"}
RULES = {
    "H7.1": "median step time within ±15% of the bandwidth model, overhead + (weights + B · KV(L)) / bandwidth, in each "
            "of the 8 cells. Supported ≥ 7/8, partly 4–6, not ≤ 3",
    "H7.1b": "median step time within ±15% of the E5 staircase, probe(B) − KV(8,172) / bandwidth + B · KV(L) / "
             "bandwidth, in each of the 8 cells. Supported ≥ 7/8, partly 4–6, not ≤ 3",
    "H7.2": "median TTFT within ±25% of B · prefill FLOPs(L) / R + t0 at B ∈ {2, 4, 8} × both lengths (6 cells). "
            "Supported ≥ 5/6, partly 3–4, not ≤ 2",
}


def load_requests(run: str) -> pd.DataFrame:
    return pd.DataFrame(_read_jsonl(RUNS / run / "records.jsonl"))


def _q95(x: pd.Series) -> float:
    return float(np.percentile(x, 95)) if len(x) >= 20 else float(x.max())


def cells(df: pd.DataFrame, pred: dict[str, Any]) -> pd.DataFrame:
    p = pd.DataFrame(pred["rows"]).set_index(["L", "B"])
    ok = df[df.error.isna()] if "error" in df else df
    g = ok.groupby(["L", "B"])
    c = pd.DataFrame({
        "n": g.size(),
        "step_ms": g.step_ms.median(), "step_min": g.step_ms.min(), "step_max": g.step_ms.max(),
        "ttft_s": g.ttft_s.median(), "ttft_min": g.ttft_s.min(), "ttft_max": g.ttft_s.max(),
        "latency_s": g.latency_s.median(), "latency_p95": g.latency_s.agg(_q95),
        "block_wall_s": ok.groupby(["L", "B", "block"]).block_wall_s.first().groupby(["L", "B"]).median(),
    })
    c = c.join(p[["step_ms_bw", "step_ms_stair", "ttft_s"]].rename(columns={"ttft_s": "ttft_pred"}))
    B = c.index.get_level_values("B")
    c["tps"] = B / (c.step_ms / 1e3)
    c["tps_bw"] = B / (c.step_ms_bw / 1e3)
    c["tps_stair"] = B / (c.step_ms_stair / 1e3)
    c["tps_end_to_end"] = B * pred["output_tokens"] / c.block_wall_s
    c["err_bw"] = c.step_ms / c.step_ms_bw - 1
    c["err_stair"] = c.step_ms / c.step_ms_stair - 1
    c["err_ttft"] = c.ttft_s / c.ttft_pred - 1
    return c


def _count(c: pd.DataFrame, col: str, tol: float, sup: int, partly: int, label) -> tuple[str, str]:
    ok = c[col].abs() <= tol
    n_ok, n = int(ok.sum()), len(c)
    v = "supported" if n_ok >= sup else "partly" if n_ok >= partly else "not supported"
    ev = "; ".join(f"L={L:,} B={B} {label(r)} ({r[col]:+.0%}{'' if ok[(L, B)] else ' ✗'})" for (L, B), r in c.iterrows())
    return v, f"{n_ok}/{n} within ±{tol:.0%}: {ev}"


def verdicts(c: pd.DataFrame) -> dict[str, tuple[str, str]]:
    return {
        "H7.1": _count(c, "err_bw", STEP_TOL, 7, 4, lambda r: f"{r.step_ms:.1f} vs {r.step_ms_bw:.1f} ms"),
        "H7.1b": _count(c, "err_stair", STEP_TOL, 7, 4, lambda r: f"{r.step_ms:.1f} vs {r.step_ms_stair:.1f} ms"),
        "H7.2": _count(c[c.index.get_level_values("B") >= 2], "err_ttft", TTFT_TOL, 5, 3,
                       lambda r: f"{r.ttft_s:.2f} vs {r.ttft_pred:.2f} s"),
    }


def validity(df: pd.DataFrame, out_tokens: int) -> dict[str, Any]:
    err = int(df.error.notna().sum()) if "error" in df else 0
    ok = df[df.error.isna()] if "error" in df else df
    spread = []
    for _, b in ok.groupby("block"):
        firsts = [ct[0] for ct in b.chunk_times if ct]
        spread.append((max(firsts) - min(firsts)) * 1e3 / max(b.step_ms.median(), 1e-9))
    return {"errors": err, "bad_prompt_tokens": int((ok.prompt_tokens != ok.L).sum()),
            "cached": int((ok.cached_tokens.fillna(0) != 0).sum()),
            "bad_output_tokens": int((ok.output_tokens != out_tokens).sum()),
            "max_first_chunk_spread_steps": float(max(spread)) if spread else 0.0, "n_blocks": len(spread)}


def identical_to_single(df: pd.DataFrame) -> pd.DataFrame:
    """C7.1: share of answers at each B identical to the B = 1 answer for the same prompt (most common B = 1 text).
    Only requests whose prompt also ran at B = 1 are compared."""
    ok = df[df.error.isna()] if "error" in df else df
    ref = ok[ok.B == 1].groupby(["L", "prompt_id"]).text.agg(lambda s: s.mode().iloc[0])
    x = ok.join(ref.rename("ref"), on=["L", "prompt_id"])
    x = x[x.ref.notna()].copy()                      # B = 1 sends only the first prompt: compare requests that use it
    x["same"] = x.text == x.ref
    return x.groupby(["L", "B"]).same.agg(["mean", "size"])


def chart(c: pd.DataFrame, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from lab.analysis.report import GRID, INK, INK2

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), dpi=150)
    Bs = sorted(set(c.index.get_level_values("B")))
    for L in sorted(set(c.index.get_level_values("L"))):
        r = c.loc[L]
        col = L_COLORS.get(L, INK)
        lab = f"{L:,} tokens"
        for ax, meas, bw, st in ((axes[0], "step_ms", "step_ms_bw", "step_ms_stair"), (axes[1], "tps", "tps_bw", "tps_stair")):
            ax.plot(r.index, r[meas], "o-", color=col, lw=2, ms=6, zorder=3, label=f"{lab} measured")
            ax.plot(r.index, r[bw], "--", color=col, lw=1.3, label=f"{lab} bandwidth model (H7.1)")
            ax.plot(r.index, r[st], ":", color=col, lw=1.6, label=f"{lab} E5 staircase (H7.1b)")
        axes[2].plot(r.index, r.ttft_s, "o-", color=col, lw=2, ms=6, zorder=3, label=f"{lab} measured")
        axes[2].plot(r.index, r.ttft_pred, "--", color=col, lw=1.3, label=f"{lab} predicted, B × one prefill (H7.2)")
    axes[2].set_yscale("log")
    titles = ("Decode: time of one step for all users", "Total decode throughput", "Time to first token (log scale)")
    ylabels = ("ms per step", "tokens per second, all users", "seconds")
    for ax, t, y in zip(axes, titles, ylabels):
        ax.set_xticks(Bs, [str(b) for b in Bs])
        ax.set_xlabel("simultaneous users B", color=INK2, fontsize=9)
        ax.set_ylabel(y, color=INK2, fontsize=9)
        ax.set_title(t, color=INK, fontsize=10, loc="left")
        _style(ax, INK2, GRID)
    axes[0].set_ylim(bottom=0)
    axes[1].set_ylim(bottom=0)
    axes[0].legend(frameon=False, fontsize=7, labelcolor=INK)
    axes[2].legend(frameon=False, fontsize=7, labelcolor=INK)
    fig.suptitle("E7: mlx_lm.server, 7B 4-bit, B users at once: measured (solid) vs predicted (dashed, dotted)",
                 color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def run_serving(config_path: Path, out_root: Path | None = None) -> Path:
    cfg = yaml.safe_load(Path(config_path).read_text())
    out = (out_root or ROOT / "results" / "analysis") / cfg["analysis"]
    out.mkdir(parents=True, exist_ok=True)
    pred = json.loads((RUNS / cfg["predict_run"] / "predictions.json").read_text())
    allreq = load_requests(cfg["serving_run"])
    df = allreq[~allreq.is_warmup].copy()
    c = cells(df, pred)
    v = verdicts(c)
    val = validity(df, pred["output_tokens"])
    same = identical_to_single(df)
    chart(c, out / "serving.png")
    reps = df.repetition.nunique()

    L = [f"# E7 report: {cfg['analysis']}", "", "*Generated by `lab analyze` from the stored runs below. Do not edit.*", "",
         "- Question: one decode step reads every weight once, whether it makes 1 token or one token for each of B users. "
         "Does serving B users at once therefore cost almost nothing extra, as the bandwidth model predicts? And where "
         "does it stop being free?",
         f"- Runs: serving `{cfg['serving_run']}` (`mlx_lm.server` 0.32.2, prompt cache off), predictions "
         f"`{cfg['predict_run']}` (computed before it). Model {pred['model_id']}. Greedy, EOS masked, "
         f"{pred['output_tokens']} output tokens per request; B requests sent at the same instant per block; "
         f"{reps} repetitions, cell order shuffled per repetition; medians over all requests.",
         f"- Validity: errors {val['errors']}; wrong prompt token count {val['bad_prompt_tokens']}; cached tokens "
         f"{val['cached']}; wrong output length {val['bad_output_tokens']}; largest spread of first tokens within a block "
         f"{val['max_first_chunk_spread_steps']:.2f} step times over {val['n_blocks']} blocks (rule: ≤ 2): "
         f"**{'pass' if not any(val[k] for k in ('errors', 'bad_prompt_tokens', 'cached', 'bad_output_tokens')) and val['max_first_chunk_spread_steps'] <= 2 else 'FAIL'}**.",
         "", "## Hypotheses (rules written before the run, DESIGN.md §8 E7)", "",
         "| Hypothesis | Rule | Verdict | Evidence |", "|---|---|---|---|"]
    for h in ("H7.1", "H7.1b", "H7.2"):
        L.append(f"| {h} | {RULES[h]} | **{v[h][0]}** | {v[h][1]} |")
    L += ["", "![serving](serving.png)", "", "## Decode", "",
          "| L | B | step (min–max) | H7.1 bandwidth | H7.1b staircase | total tok/s | predicted (bw / stair) | "
          "tok/s per user |", "|---|---|---|---|---|---|---|---|"]
    for (Lx, B), r in c.iterrows():
        L.append(f"| {Lx:,} | {B} | {r.step_ms:.1f} ms ({r.step_min:.1f}–{r.step_max:.1f}) | {r.step_ms_bw:.1f} ms "
                 f"({r.err_bw:+.0%}) | {r.step_ms_stair:.1f} ms ({r.err_stair:+.0%}) | {r.tps:.0f} | "
                 f"{r.tps_bw:.0f} / {r.tps_stair:.0f} | {1e3 / r.step_ms:.1f} |")
    L += ["", "## Prefill and what a user waits for", "",
          "| L | B | requests | TTFT (min–max) | H7.2 predicted | latency median | p95 (max if < 20) | "
          "end-to-end tok/s (all tokens ÷ block time) |", "|---|---|---|---|---|---|---|---|"]
    for (Lx, B), r in c.iterrows():
        L.append(f"| {Lx:,} | {B} | {int(r.n)} | {r.ttft_s:.2f} s ({r.ttft_min:.2f}–{r.ttft_max:.2f}) | {r.ttft_pred:.2f} s "
                 f"({r.err_ttft:+.0%}) | {r.latency_s:.2f} s | {r.latency_p95:.2f} s | {r.tps_end_to_end:.0f} |")
    L += ["", "## Check C7.1: batched answers vs the B = 1 answer (reported, no rule)", "",
          "| L | B | identical to B = 1 | requests compared (prompt 0 only) |", "|---|---|---|---|"]
    for (Lx, B), r in same.iterrows():
        L.append(f"| {Lx:,} | {B} | {r['mean']:.0%} | {int(r['size'])} |")
    for Lx in sorted(df.L.unique()):
        okx = df[df.error.isna()] if "error" in df else df
        s = okx[(okx.L == Lx) & (okx.B == okx.B.max())].iloc[0]
        L += ["", f"Sample answer, L = {Lx:,}, B = {s.B}, {s.prompt_id}: {s.text[:300]!r}"]
    if cfg.get("audit_notes"):
        L += ["", "## Hand audit", ""] + [f"- {n}" for n in cfg["audit_notes"]]
    (out / "report.md").write_text("\n".join(L) + "\n")
    summary = {"verdicts": v, "validity": val,
               "cells": [{"L": int(Lx), "B": int(B), **{k: float(x) for k, x in r.items()}} for (Lx, B), r in c.iterrows()],
               "identical_to_single": [{"L": int(Lx), "B": int(B), "share": float(r["mean"]), "n": int(r["size"])}
                                       for (Lx, B), r in same.iterrows()]}
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    return out
