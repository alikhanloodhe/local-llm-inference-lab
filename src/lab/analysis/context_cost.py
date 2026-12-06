"""E5 report (M5 Task 2, DESIGN.md §8 E5): what does context cost? `lab analyze configs/analysis/e5.yaml`.

From stored runs only: the length sweep (context prompts, 128-16k tokens, 7B and 14B), the prompt-cache run (one
8,192-token document, 5 questions, with and without reusing the cache) and the prediction run (`lab e5-predict`).
Architecture facts (config.json) are read from the model folders, without loading weights.

Measures:
- H5.1 TTFT(L) / TTFT(2,048) vs the FLOPs ratio, at 8k and 16k (±10%).
- H5.3 decode tok/s(L) / tok/s(128) vs the bytes model, at 8k and 16k (±0.05).
- C5.1 check: slope of resident memory at the last token over L ≥ 1k vs KV bytes per token (±5%).
- H5.6 follow-up TTFT with a reused cache vs (q · 2N + q · 4 · layers · q_dim · L) / R + t0 (factor of 2). R and t0 are
  solved from TTFT(L) = FLOPs(L) / R + t0 at L = 128 and 2,048 of the same model's length sweep.
- C5.2 check: cached and uncached greedy outputs identical.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from lab.analysis.scaling import RUNS, _read_jsonl, _style
from lab.core.config import ROOT
from lab.experiments.e5_predict import prefill_flops

TTFT_TOL, DECODE_TOL, MEM_TOL, CACHE_FACTOR = 0.10, 0.05, 0.05, 2.0
TEST_L = (8192, 16384)
MODEL_COLORS = ["#2a6fdb", "#e07b39"]
RULES = {
    "H5.1": "TTFT(L) ÷ TTFT(2k) within ±10% of the FLOPs prediction at 8k and 16k, both models (4 comparisons). "
            "Supported 4/4, partly 2–3, not ≤ 1",
    "H5.3": "decode tok/s(L) ÷ tok/s(128) within ±0.05 of the bytes prediction at 8k and 16k, both models. "
            "Supported 4/4, partly 2–3, not ≤ 1",
    "H5.6": "median follow-up TTFT (questions 2–5, all repetitions) within a factor of 2 of the prediction, both models",
}


def _short(m: str) -> str:
    return m.replace("qwen", "").replace("-q4", "").upper()


def load_records(run: str) -> pd.DataFrame:
    df = pd.DataFrame(_read_jsonl(RUNS / run / "records.jsonl"))
    return df[~df.is_warmup].copy()


def model_arch(model_id: str) -> dict[str, Any]:
    from lab.core.config import load_registry
    from lab.runtimes.mlx_runtime import read_architecture, resolve_model_path

    return read_architecture(resolve_model_path(load_registry().get(model_id)))


def _verdict(n_ok: int, n: int, partly_min: int = 2) -> str:
    return "supported" if n_ok == n else "partly" if n_ok >= partly_min else "not supported"


def length_sweep(ctx: pd.DataFrame, pred: dict[str, Any], archs: dict[str, dict]) -> dict[str, Any]:
    """Per model and L: median TTFT, decode tok/s and resident memory; ratios vs predictions; R and t0; memory slope."""
    out: dict[str, Any] = {}
    for m, p in pred["e5"].items():
        d = ctx[ctx.model_id == m]
        g = d.groupby("prompt_tokens")
        ttft, tps, mem = g.ttft_s.median(), g.decode_tps.median(), g.active_memory_bytes.median()
        rows = []
        for r in p["rows"]:
            L = r["L"]
            rows.append({"L": L, "n": int(g.size()[L]), "ttft_s": ttft[L], "ttft_min": g.ttft_s.min()[L],
                         "ttft_max": g.ttft_s.max()[L], "decode_tps": tps[L], "active_bytes": mem[L],
                         "ttft_ratio": ttft[L] / ttft[2048], "ttft_ratio_pred": r["ttft_ratio_vs_2048"],
                         "linear_ratio": r["linear_ratio_vs_2048"], "attention_share": r["attention_share"],
                         "decode_ratio": tps[L] / tps[128], "decode_ratio_pred": r["decode_ratio_vs_128"],
                         "decode_tps_pred": r["decode_tps"]})
        f128, f2k = prefill_flops(archs[m], 128)["total"], prefill_flops(archs[m], 2048)["total"]
        R = (f2k - f128) / (ttft[2048] - ttft[128])                      # FLOP/s
        t0 = ttft[128] - f128 / R
        big = d[d.prompt_tokens >= 1024]
        slope = float(np.polyfit(big.prompt_tokens, big.active_memory_bytes, 1)[0])
        out[m] = {"rows": rows, "R": R, "t0": t0, "mem_slope": slope, "kv_bytes_per_token": p["kv_bytes_per_token"]}
    return out


def cache_effect(cache: pd.DataFrame, sweep: dict[str, Any], archs: dict[str, dict]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for m, s in sweep.items():
        a = archs[m]
        from lab.analysis.predictions import param_counts

        n_lin = 2 * param_counts(a)["non_embedding"]
        q_dim = a["num_attention_heads"] * a["head_dim"]
        d = cache[cache.model_id == m].copy()
        d["q"] = d.prompt_tokens - d.cached_prompt_tokens
        # Exact pair count for q new tokens after L − q cached ones: q(L − q) + q(q − 1)/2. DESIGN.md writes q · L, the
        # same to < 0.2% for follow-ups (q ≈ 16); the exact count also makes the cold question's prediction right.
        pairs = d.q * (d.prompt_tokens - d.q) + d.q * (d.q - 1) / 2
        d["pred_ttft"] = (d.q * n_lin + 4 * a["num_hidden_layers"] * q_dim * pairs) / s["R"] + s["t0"]
        on, off = d[d.prompt_cache.astype(bool)], d[~d.prompt_cache.astype(bool)]
        fol_on = on[on.prompt_id != "cache-q0"]
        fol_off = off[off.prompt_id != "cache-q0"]
        key = ["prompt_id", "repetition"]
        pair = on.merge(off, on=key, suffixes=("_on", "_off"))
        fol_pair = pair[pair.prompt_id != "cache-q0"]
        out[m] = {
            "n_followups": len(fol_on), "cached_tokens_median": float(fol_on.cached_prompt_tokens.median()),
            "q_median": float(fol_on.q.median()), "q_max": int(fol_on.q.max()),
            "ttft_on": float(fol_on.ttft_s.median()), "ttft_off": float(fol_off.ttft_s.median()),
            "ttft_pred": float(fol_on.pred_ttft.median()), "ttft_cold_on": float(on[on.prompt_id == "cache-q0"].ttft_s.median()),
            "first_q_cached_tokens": int(on[on.prompt_id == "cache-q0"].cached_prompt_tokens.max()),
            "identical_followups": float((fol_pair.text_on == fol_pair.text_off).mean()),
            "identical_all": float((pair.text_on == pair.text_off).mean()), "n_pairs": len(pair),
            "per_question": [{"q": pid, "tokens": int(g.prompt_tokens.iloc[0]), "cached": int(g.cached_prompt_tokens.median()),
                              "ttft_on": float(g.ttft_s.median()),
                              "ttft_off": float(off[off.prompt_id == pid].ttft_s.median()),
                              "pred": float(g.pred_ttft.median())} for pid, g in on.groupby("prompt_id")],
            "differing": fol_pair[fol_pair.text_on != fol_pair.text_off][key + ["text_on", "text_off"]].to_dict("records"),
        }
        out[m]["ratio_to_pred"] = out[m]["ttft_on"] / out[m]["ttft_pred"]
        out[m]["speedup"] = out[m]["ttft_off"] / out[m]["ttft_on"]
    return out


def small_batch_section(run: str, cache: pd.DataFrame, out: Path) -> list[str]:
    """Exploratory: forward-pass time vs number of new tokens over an 8k cache, and the follow-up TTFT it implies."""
    import json

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from lab.analysis.report import GRID, INK, INK2

    probe = json.loads((RUNS / run / "probe.json").read_text())
    ms = {m: {r["M"]: r["ms"] for r in rows} for m, rows in probe["models"].items()}
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    for (m, t), col in zip(ms.items(), MODEL_COLORS):
        ax.step(list(t), list(t.values()), where="post", color=col, lw=1.2, alpha=0.5)
        ax.plot(list(t), list(t.values()), "o", color=col, ms=5, label=_short(m), zorder=3)
    ax.set_xlabel("new tokens in one forward pass (M), over 8,172 cached tokens", color=INK2, fontsize=9)
    ax.set_ylabel("time of the pass (ms, median of 5)", color=INK2, fontsize=9)
    ax.set_title("E5 (exploratory): a short prefill is priced in steps of tokens, not per FLOP", color=INK, fontsize=10,
                 loc="left")
    _style(ax, INK2, GRID)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(out / "small_batch.png")
    plt.close(fig)

    models = list(ms)
    sizes = list(ms[models[0]])
    L = ["", "## Exploratory: why follow-ups miss the FLOP prediction (defined after the cache run)", "",
         f"Run `{run}`: one forward pass of M new tokens over the {probe['base_tokens']:,} cached tokens of "
         f"`{probe['item']}`, the situation of a follow-up question; median of 5 passes after a warm-up. Time is flat "
         "inside bands of M and jumps between them, so a 9-token prefill costs as much as a 16-token one. The FLOP model "
         "assumes cost proportional to tokens, which holds only for long prompts.", "",
         "![small batch](small_batch.png)", "",
         "| M | " + " | ".join(f"{_short(m)} ms" for m in models) + " | " + " ÷ ".join(_short(m) for m in models[::-1]) + " |",
         "|---|" + "---|" * (len(models) + 1)]
    for M in sizes:
        v = [ms[m][M] for m in models]
        L.append(f"| {M} | " + " | ".join(f"{x:.1f}" for x in v) + f" | {v[-1] / v[0]:.2f} |")
    L += ["", "Follow-up TTFT rebuilt from the probe: mlx-lm prefills q − 1 tokens in one pass, then samples the first "
          "token from a 1-token step (M = 1). The remainder is fixed per-request work (tokenizing the 8k-token prompt, "
          "finding the shared prefix, trimming the cache).", "",
          "| Model | question | new tokens q | pass of q − 1 | + step of 1 | = probe total | measured TTFT | remainder |",
          "|---|---|---|---|---|---|---|---|"]
    on = cache[cache.prompt_cache.astype(bool) & (cache.prompt_id != "cache-q0")]
    for m in models:
        for pid, g in on[on.model_id == m].groupby("prompt_id"):
            q = int((g.prompt_tokens - g.cached_prompt_tokens).iloc[0])
            near = min(ms[m], key=lambda k: (abs(k - (q - 1)), k))          # nearest probed M (bands are flat)
            tot = ms[m][near] + ms[m][1]
            meas = g.ttft_s.median() * 1000
            L.append(f"| {_short(m)} | {pid} | {q} | {ms[m][near]:.0f} ms (M = {near}) | {ms[m][1]:.0f} ms | {tot:.0f} ms | "
                     f"{meas:.0f} ms | {meas - tot:+.0f} ms |")
    return L


def verdicts(sweep: dict[str, Any], cache: dict[str, Any]) -> dict[str, tuple[str, str]]:
    v: dict[str, tuple[str, str]] = {}
    ok, ev = 0, []
    for m, s in sweep.items():
        for r in s["rows"]:
            if r["L"] in TEST_L:
                err = r["ttft_ratio"] / r["ttft_ratio_pred"] - 1
                ok += abs(err) <= TTFT_TOL
                ev.append(f"{_short(m)} {r['L'] // 1024}k {r['ttft_ratio']:.2f} vs {r['ttft_ratio_pred']:.2f} ({err:+.1%})")
    v["H5.1"] = (_verdict(ok, len(ev)), f"{ok}/{len(ev)} within ±10%: " + "; ".join(ev))
    ok, ev = 0, []
    for m, s in sweep.items():
        for r in s["rows"]:
            if r["L"] in TEST_L:
                err = r["decode_ratio"] - r["decode_ratio_pred"]
                ok += abs(err) <= DECODE_TOL
                ev.append(f"{_short(m)} {r['L'] // 1024}k {r['decode_ratio']:.3f} vs {r['decode_ratio_pred']:.3f} ({err:+.3f})")
    v["H5.3"] = (_verdict(ok, len(ev)), f"{ok}/{len(ev)} within ±0.05: " + "; ".join(ev))
    ok = sum(1 / CACHE_FACTOR <= c["ratio_to_pred"] <= CACHE_FACTOR for c in cache.values())
    v["H5.6"] = ("supported" if ok == len(cache) else "not supported",
                 "; ".join(f"{_short(m)} {c['ttft_on'] * 1000:.0f} ms vs {c['ttft_pred'] * 1000:.0f} ms predicted "
                           f"(× {c['ratio_to_pred']:.2f})" for m, c in cache.items()))
    return v


def chart(sweep: dict[str, Any], out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from lab.analysis.report import GRID, INK, INK2

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.6), dpi=150)
    for (m, s), col in zip(sweep.items(), MODEL_COLORS):
        L = np.array([r["L"] for r in s["rows"]])
        a1.plot(L, [r["ttft_ratio"] for r in s["rows"]], "o-", color=col, lw=2, ms=6, label=f"{_short(m)} measured", zorder=3)
        a1.plot(L, [r["ttft_ratio_pred"] for r in s["rows"]], "--", color=col, lw=1.5, label=f"{_short(m)} predicted (FLOPs)")
        a2.plot(L, [r["decode_ratio"] for r in s["rows"]], "o-", color=col, lw=2, ms=6, label=f"{_short(m)} measured", zorder=3)
        a2.plot(L, [r["decode_ratio_pred"] for r in s["rows"]], "--", color=col, lw=1.5, label=f"{_short(m)} predicted (bytes)")
    L = np.array([r["L"] for r in next(iter(sweep.values()))["rows"]])
    a1.plot(L, L / 2048, ":", color=INK2, lw=1.2, label="purely linear (L ÷ 2k)")
    for ax in (a1, a2):
        ax.set_xscale("log", base=2)
        ax.set_xticks(L, [f"{x // 1024}k" if x >= 1024 else str(x) for x in L])
        ax.set_xlabel("prompt length L (tokens, log scale)", color=INK2, fontsize=9)
        _style(ax, INK2, GRID)
        ax.legend(frameon=False, fontsize=7.5, labelcolor=INK)
    a1.set_yscale("log", base=2)
    a1.set_ylabel("TTFT(L) ÷ TTFT(2k)  (log scale)", color=INK2, fontsize=9)
    a1.set_title("Prefill: time to first token vs length", color=INK, fontsize=10, loc="left")
    a2.set_ylabel("decode tok/s(L) ÷ tok/s(128)", color=INK2, fontsize=9)
    a2.set_title("Decode: speed of every later token vs length", color=INK, fontsize=10, loc="left")
    fig.suptitle("E5: what context costs, measured (solid) vs predicted from FLOPs and bytes (dashed)",
                 color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def run_context(config_path: Path, out_root: Path | None = None, archs: dict[str, dict] | None = None) -> Path:
    import json

    cfg = yaml.safe_load(Path(config_path).read_text())
    out = (out_root or ROOT / "results" / "analysis") / cfg["analysis"]
    out.mkdir(parents=True, exist_ok=True)
    pred = json.loads((RUNS / cfg["predict_run"] / "predictions.json").read_text())
    ctx, cache = load_records(cfg["context_run"]), load_records(cfg["cache_run"])
    archs = archs or {m: model_arch(m) for m in pred["e5"]}

    items = {}
    for line in (ROOT / "datasets/processed/context_v1.jsonl").read_text(encoding="utf-8").split("\n"):
        if line.strip():
            it = json.loads(line)
            items[it["id"]] = it["gold"]["prompt_tokens"]
    both = pd.concat([ctx, cache])
    bad_len = both[both.prompt_tokens != both.prompt_id.map(items)]
    short = ctx[ctx.output_tokens != cfg.get("output_tokens", 128)]

    sweep = length_sweep(ctx, pred, archs)
    ce = cache_effect(cache, sweep, archs)
    v = verdicts(sweep, ce)
    chart(sweep, out / "context_cost.png")

    models = list(sweep)
    L = [f"# E5 report: {cfg['analysis']}", "", "*Generated by `lab analyze` from the stored runs below. Do not edit.*", "",
         "- Question: what does context cost? Where prefill time goes as the prompt grows, how much a long cache slows "
         "every later token, and how much reusing a cache saves.",
         f"- Runs: length sweep `{cfg['context_run']}`, prompt cache `{cfg['cache_run']}`, predictions "
         f"`{cfg['predict_run']}` (computed before both runs). Models: {', '.join(models)} (4-bit). Greedy, EOS masked in "
         "the sweep (128 output tokens); 2 prompts per length × 3 repetitions; medians.",
         f"- Validity: every record's prompt has the dataset's exact token count: "
         f"{'yes' if bad_len.empty else f'NO ({len(bad_len)} records differ)'}; every sweep answer has 128 tokens: "
         f"{'yes' if short.empty else f'NO ({len(short)} records)'}.", "",
         "## Hypotheses (rules written before the runs, DESIGN.md §8 E5)", "",
         "| Hypothesis | Rule | Verdict | Evidence |", "|---|---|---|---|"]
    for h in ("H5.1", "H5.3", "H5.6"):
        L.append(f"| {h} | {RULES[h]} | **{v[h][0]}** | {v[h][1]} |")
    L += ["", "**Checks (arithmetic, true by construction; they validate the measurement, not the model):**", ""]
    for m, s in sweep.items():
        err = s["mem_slope"] / s["kv_bytes_per_token"] - 1
        L.append(f"- C5.1 {_short(m)}: resident memory grows by {s['mem_slope']:,.0f} bytes per prompt token over L ≥ 1k "
                 f"vs {s['kv_bytes_per_token']:,} KV bytes per token ({err:+.1%}): **{'pass' if abs(err) <= MEM_TOL else 'FAIL'}**.")
    if len(models) == 2:
        a, b = (sweep[m]["mem_slope"] for m in models)
        L.append(f"- C5.1 ratio {_short(models[1])} ÷ {_short(models[0])}: {b / a:.3f} measured vs "
                 f"{sweep[models[1]]['kv_bytes_per_token'] / sweep[models[0]]['kv_bytes_per_token']:.3f} predicted.")
    for m, c in ce.items():
        L.append(f"- C5.2 {_short(m)}: cached and uncached answers identical in {c['identical_followups']:.0%} of follow-ups "
                 f"({c['identical_all']:.0%} of all {c['n_pairs']} pairs, including the cold first question).")
    L += ["", "![context cost](context_cost.png)", ""]
    for m, s in sweep.items():
        L += [f"## Length sweep: {m}", "",
              f"Effective prefill rate R = {s['R'] / 1e12:.2f} TFLOP/s and fixed cost t0 = {s['t0'] * 1000:.0f} ms, "
              "solved from TTFT at 128 and 2k (used by H5.6).", "",
              "| L | TTFT (min–max) | TTFT ÷ TTFT(2k) | predicted | linear | attention share of FLOPs | prefill tok/s | "
              "decode tok/s | predicted | ratio vs 128 | predicted | resident memory |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in s["rows"]:
            L.append(f"| {r['L']:,} | {r['ttft_s']:.3f} s ({r['ttft_min']:.3f}–{r['ttft_max']:.3f}) | {r['ttft_ratio']:.2f} | "
                     f"{r['ttft_ratio_pred']:.2f} | {r['linear_ratio']:.2f} | {r['attention_share']:.1%} | "
                     f"{r['L'] / r['ttft_s']:,.0f} | {r['decode_tps']:.1f} | {r['decode_tps_pred']:.1f} | "
                     f"{r['decode_ratio']:.3f} | {r['decode_ratio_pred']:.3f} | {r['active_bytes'] / 1e9:.2f} GB |")
        L.append("")
    L += ["## Prompt cache", "",
          "The runtime keeps the KV cache of the previous request, finds the longest shared token prefix, trims the rest "
          "and prefills only the new tokens (q). Questions 2–5 share the 8,172-token document with the question before.", "",
          "| Model | follow-ups | tokens reused (median) | new tokens q (median, max) | TTFT without cache | with cache | "
          "predicted | speedup |", "|---|---|---|---|---|---|---|---|"]
    for m, c in ce.items():
        L.append(f"| {m} | {c['n_followups']} | {c['cached_tokens_median']:,.0f} | {c['q_median']:.0f}, {c['q_max']} | "
                 f"{c['ttft_off'] * 1000:,.0f} ms | {c['ttft_on'] * 1000:,.0f} ms | {c['ttft_pred'] * 1000:,.0f} ms | "
                 f"{c['speedup']:.1f}× |")
    L += ["", "| Model | question | prompt tokens | reused | TTFT without | with | predicted |", "|---|---|---|---|---|---|---|"]
    for m, c in ce.items():
        for r in c["per_question"]:
            L.append(f"| {_short(m)} | {r['q']} | {r['tokens']:,} | {r['cached']:,} | {r['ttft_off'] * 1000:,.0f} ms | "
                     f"{r['ttft_on'] * 1000:,.0f} ms | {r['pred'] * 1000:,.0f} ms |")
    for m, c in ce.items():
        for d in c["differing"][:3]:
            L += ["", f"Differing follow-up, {_short(m)} {d['prompt_id']} rep {d['repetition']}:",
                  f"- without cache: {d['text_off'][:300]!r}", f"- with cache: {d['text_on'][:300]!r}"]
    if cfg.get("small_batch_run"):
        L += small_batch_section(cfg["small_batch_run"], cache, out)
    if cfg.get("audit_notes"):
        L += ["", "## Hand audit", ""] + [f"- {n}" for n in cfg["audit_notes"]]
    (out / "report.md").write_text("\n".join(L) + "\n")
    summary = {"verdicts": v, "sweep": sweep, "cache": {m: {k: x for k, x in c.items() if k != "differing"} for m, c in ce.items()}}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float) + "\n")
    return out
