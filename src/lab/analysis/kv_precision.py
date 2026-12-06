"""E6 report (M5 Task 3, DESIGN.md §8 E6): what does compressing the KV cache cost? `lab analyze configs/analysis/e6.yaml`.

From stored runs only:
- speed run: context prompts 128-16k tokens, bf16 / 8-bit / 4-bit cache, 128 tokens, EOS masked, 3 repetitions;
- needle run: 30 codes at 1k, 4k, 16k tokens, three cache precisions, greedy, max 16 tokens;
- math run: the 120 e10_math_v1 items at 8-bit and 4-bit; the bf16 answers are E10's 7B text-reasoning answers
  (reproduction run checked here, 10 items byte for byte);
- the prediction run (`lab e5-predict`): crossover lengths (H6.2) and extra-peak bounds (H6.3).

Rules: DESIGN.md §8 E6, written before the runs. Needle outcomes (correct / forgot / no code / broke) are defined there
too, before the results.
"""

from __future__ import annotations

import json
import re
import string
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from lab.analysis.decoding import first_divergence, stratified_bootstrap_diff
from lab.analysis.scaling import RUNS, _read_jsonl, _style
from lab.core.config import ROOT

BITS = (16, 8, 4)                    # 16 = bf16 cache (kv_bits null)
LABEL = {16: "bf16", 8: "8-bit", 4: "4-bit"}
COLORS = {16: "#6b6b6b", 8: "#2a6fdb", 4: "#e07b39"}
OUTCOME_COLORS = {"correct": "#2a6fdb", "forgot": "#e07b39", "no code": "#b9b9b9", "broke": "#7a1f5c"}
NEEDLE_POINT, MATH_POINT, MATH_CI, MEM_TOL = 0.10, 0.05, 0.10, 0.05
CODE_RE = re.compile(r"(?<![A-Za-z0-9])[A-Z0-9]{5,9}(?![A-Za-z0-9])")
READABLE = set(string.ascii_letters + string.digits + string.punctuation + string.whitespace)
RULES = {
    "H6.1": "(a) 8-bit: needle accuracy within ±0.10 of bf16 at 1k, 4k, 16k, and math accuracy within ±0.05 with CI inside "
            "±0.10. (b) 4-bit: CI of needle accuracy (4-bit − bf16) at 16k below 0, and the drop at 16k larger than at 1k. "
            "Supported if (a) and (b); partly if one; not if neither",
    "H6.2": "measured crossover (first L ≥ 1k where the median b-bit step time ≤ bf16, interpolated) within a factor of 2 "
            "of the predicted L*. Supported for both widths; partly for one; not if neither (including no crossover by 16k)",
    "H6.3": "measured median extra peak memory (b-bit − bf16) within the predicted bounds at 4k, 8k, 16k × 8/4-bit. "
            "Supported ≥ 5/6, partly 3–4, not ≤ 2",
}


def bits_of(r: dict[str, Any]) -> int:
    return r.get("kv_bits") or 16


def readable(text: str) -> bool:
    t = text.strip()
    return bool(t) and sum(c in READABLE for c in t) / len(t) >= 0.5


def needle_outcome(text: str, gold: str) -> str:
    if gold in text:
        return "correct"
    if not readable(text):
        return "broke"
    return "forgot" if CODE_RE.search(text) else "no code"


def _records(run: str) -> list[dict[str, Any]]:
    return [r for r in _read_jsonl(RUNS / run / "records.jsonl") if not r["is_warmup"]]


def load_needle(run: str) -> pd.DataFrame:
    from lab.evaluation.datasets import load_items

    gold = {it["id"]: it["gold"] for it in load_items(ROOT / "datasets/manifests/context_v1.json", "all", ["needle"])}
    rows = []
    for r in _records(run):
        g = gold[r["prompt_id"]]
        rows.append({"item_id": r["prompt_id"], "L": g["prompt_tokens"], "bits": bits_of(r), "text": r["text"],
                     "gold": g["answer"], "depth": g["depth"], "outcome": needle_outcome(r["text"], g["answer"]),
                     "prompt_tokens": r["prompt_tokens"]})
    df = pd.DataFrame(rows)
    df["correct"] = (df.outcome == "correct").astype(float)
    return df


def load_math(run: str, bf16_run: str, model: str) -> pd.DataFrame:
    from lab.evaluation.datasets import load_items
    from lab.evaluation.numeric import numeric_match

    gold = {it["id"]: it["gold"]["answer"] for it in load_items(ROOT / "datasets/manifests/e10_math_v1.json")}
    recs = [r for r in _records(run) if r["model_id"] == model]
    recs += [r for r in _records(bf16_run) if r["model_id"] == model and r.get("condition") == "c1_text_reasoning"]
    rows = []
    for r in recs:
        g = gold[r["prompt_id"]]
        v = numeric_match(r["text"], g)["predicted"]
        rows.append({"item_id": r["prompt_id"], "bits": bits_of(r), "text": r["text"], "gold": g, "value": v,
                     "correct": float(v is not None and abs(v - g) <= 1e-6 * max(1.0, abs(g))),
                     "truncated": r["finish_reason"] == "length", "broke": not readable(r["text"]),
                     "token_ids": json.loads(r["output_token_ids"]) if isinstance(r["output_token_ids"], str)
                     else r["output_token_ids"], "output_tokens": r["output_tokens"]})
    return pd.DataFrame(rows)


def repro_check(repro_run: str, bf16_run: str, model: str) -> dict[str, Any]:
    new = {r["prompt_id"]: r for r in _records(repro_run)}
    old = {r["prompt_id"]: r for r in _records(bf16_run)
           if r["model_id"] == model and r.get("condition") == "c1_text_reasoning"}
    same = [k for k, r in new.items() if r["text"] == old[k]["text"] and r["output_token_ids"] == old[k]["output_token_ids"]]
    return {"n": len(new), "identical": len(same)}


def _ci(draws: np.ndarray) -> tuple[float, float]:
    return float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def paired(df: pd.DataFrame, b: int, ref: int, value: str, n: int, seed: int) -> dict[str, float]:
    p = df.pivot_table(index="item_id", columns="bits", values=value)
    draws = stratified_bootstrap_diff(p[b].to_numpy(), p[ref].to_numpy(), ["all"] * len(p), n, seed)
    lo, hi = _ci(draws)
    return {"diff": float((p[b] - p[ref]).mean()), "lo": lo, "hi": hi, "n": len(p)}


def crossover(lengths: list[int], diff: list[float], start: int = 1024) -> tuple[float | None, str]:
    """First L ≥ start where diff = t_b − t_bf16 ≤ 0, linearly interpolated from the previous grid point."""
    for i, L in enumerate(lengths):
        if L >= start and diff[i] <= 0:
            if i == 0 or diff[i - 1] <= 0:
                return float(L), "already faster at the previous grid point"
            L0, d0 = lengths[i - 1], diff[i - 1]
            return L0 + (L - L0) * d0 / (d0 - diff[i]), "interpolated"
    return None, f"no crossover up to {lengths[-1]:,}"


def speed(run: str, pred: dict[str, Any]) -> dict[str, Any]:
    df = pd.DataFrame(_records(run))
    df["bits"] = df.kv_bits.fillna(16).astype(int)
    df["step_ms"] = 1000 / df.decode_tps
    g = df.groupby(["bits", "prompt_tokens"])
    med = g[["step_ms", "ttft_s", "peak_memory_bytes", "active_memory_bytes"]].median()
    lengths = sorted(df.prompt_tokens.unique().tolist())
    out: dict[str, Any] = {"lengths": lengths, "table": [], "crossover": {}, "memory": [], "kv_slope": {}}
    for L in lengths:
        row = {"L": L}
        for b in BITS:
            m = med.loc[(b, L)]
            row |= {f"step_{b}": m.step_ms, f"ttft_{b}": m.ttft_s, f"peak_{b}": m.peak_memory_bytes,
                    f"active_{b}": m.active_memory_bytes}
        out["table"].append(row)
    pc = {r["bits"]: r for r in pred["e6"]["crossover"]}
    for b in (8, 4):
        d = [r[f"step_{b}"] - r["step_16"] for r in out["table"]]
        L_meas, how = crossover(lengths, d)
        Ls = pc[b]["crossover_L"]
        ok = L_meas is not None and Ls / 2 <= L_meas <= Ls * 2
        out["crossover"][b] = {"measured": L_meas, "how": how, "predicted": Ls, "ok": ok, "diff_ms": d}
    for r in pred["e6"]["memory"]:
        t = next(x for x in out["table"] if x["L"] == r["L"])
        extra = t[f"peak_{r['bits']}"] - t["peak_16"]
        out["memory"].append({**r, "measured": extra,
                              "ok": r["extra_peak_low"] <= extra <= r["extra_peak_high"]})
    kvb = pred["e6"]["kv_bytes_per_token"]
    big = df[df.prompt_tokens >= 1024]
    for b in BITS:
        s = big[big.bits == b]
        out["kv_slope"][b] = float(np.polyfit(s.prompt_tokens, s.active_memory_bytes, 1)[0])
    out["kv_ratio"] = {b: {"measured": out["kv_slope"][b] / out["kv_slope"][16], "predicted": kvb[str(b)] / kvb["16"]}
                       for b in (8, 4)}
    return out


def verdicts(nd: dict, md: dict, sp: dict) -> dict[str, tuple[str, str]]:
    v = {}
    a_needle = all(abs(nd[(8, L)]["diff"]) <= NEEDLE_POINT for L in nd["lengths"])
    m8 = md[8]
    a_math = abs(m8["diff"]) <= MATH_POINT and -MATH_CI <= m8["lo"] and m8["hi"] <= MATH_CI
    a = a_needle and a_math
    L1, L16 = nd["lengths"][0], nd["lengths"][-1]
    d16, d1 = nd[(4, L16)], nd[(4, L1)]
    b_ = d16["hi"] < 0 and d16["diff"] < d1["diff"]
    v["H6.1"] = ("supported" if a and b_ else "partly" if a or b_ else "not supported",
                 f"(a) {'holds' if a else 'fails'}: 8-bit needle Δ " +
                 ", ".join(f"{L // 1024}k {nd[(8, L)]['diff']:+.2f}" for L in nd["lengths"]) +
                 f"; math Δ {m8['diff']:+.3f} (CI {m8['lo']:+.3f} to {m8['hi']:+.3f}). (b) {'holds' if b_ else 'fails'}: "
                 f"4-bit needle Δ at {L16 // 1024}k {d16['diff']:+.2f} (CI {d16['lo']:+.2f} to {d16['hi']:+.2f}), "
                 f"at {L1 // 1024}k {d1['diff']:+.2f}")
    ok = [b for b, c in sp["crossover"].items() if c["ok"]]
    v["H6.2"] = ("supported" if len(ok) == 2 else "partly" if ok else "not supported",
                 "; ".join(f"{LABEL[b]}: measured {c['measured']:,.0f} ({c['how']})" if c["measured"] else
                           f"{LABEL[b]}: {c['how']}" for b, c in sp["crossover"].items()) +
                 " vs predicted " + ", ".join(f"{c['predicted']:,.0f}" for c in sp["crossover"].values()))
    n = sum(r["ok"] for r in sp["memory"])
    v["H6.3"] = ("supported" if n >= 5 else "partly" if n >= 3 else "not supported",
                 f"{n}/6 within bounds: " + "; ".join(
                     f"{r['L'] // 1024}k {r['bits']}-bit {r['measured'] / 1e9:+.2f} GB" for r in sp["memory"]))
    return v


def charts(sp: dict, needle: pd.DataFrame, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from lab.analysis.report import GRID, INK, INK2

    Ls = sp["lengths"]
    ticks = [f"{x // 1024}k" if x >= 1024 else str(x) for x in Ls]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.6), dpi=150)
    a1.axhline(0, color=INK2, lw=1)
    for b in (8, 4):
        c = sp["crossover"][b]
        a1.plot(Ls, c["diff_ms"], "o-", color=COLORS[b], lw=2, ms=6, label=f"{LABEL[b]} measured", zorder=3)
        a1.axvline(c["predicted"], color=COLORS[b], ls="--", lw=1.2, label=f"{LABEL[b]} predicted crossover")
    a1.set_xscale("log", base=2)
    a1.set_xticks(Ls, ticks)
    a1.set_xlabel("prompt length L (tokens, log scale)", color=INK2, fontsize=9)
    a1.set_ylabel("decode step time − bf16 (ms); below 0 = faster", color=INK2, fontsize=9)
    a1.set_title("Speed: quantized cache vs bf16 per decode step", color=INK, fontsize=10, loc="left")
    mem = pd.DataFrame(sp["memory"])
    x = np.arange(len(mem))
    a2.bar(x, (mem.extra_peak_high - mem.extra_peak_low) / 1e9, bottom=mem.extra_peak_low / 1e9, width=0.6,
           color="#e6e6e6", label="predicted range (1-3 score tables − KV saved)", zorder=2)
    a2.scatter(x, mem.measured / 1e9, c=[COLORS[b] for b in mem.bits], s=50, zorder=3, label="measured")
    a2.axhline(0, color=INK2, lw=1)
    a2.set_xticks(x, [f"{r.L // 1024}k\n{r.bits}-bit" for r in mem.itertuples()])
    a2.set_ylabel("extra peak memory vs bf16 (GB)", color=INK2, fontsize=9)
    a2.set_title("Memory: extra peak during prefill", color=INK, fontsize=10, loc="left")
    for ax in (a1, a2):
        _style(ax, INK2, GRID)
        ax.legend(frameon=False, fontsize=7.5, labelcolor=INK)
    fig.suptitle("E6: is a compressed KV cache faster and smaller? Measured vs predicted", color=INK, fontsize=11,
                 x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "speed_memory.png")
    plt.close(fig)

    lengths = sorted(needle.L.unique())
    fig, ax = plt.subplots(figsize=(9, 4.4), dpi=150)
    w = 0.26
    for j, L in enumerate(lengths):
        for k, b in enumerate(BITS):
            sh = needle[(needle.L == L) & (needle.bits == b)].outcome.value_counts(normalize=True)
            bottom = 0.0
            for o, col in OUTCOME_COLORS.items():
                h = float(sh.get(o, 0.0))
                if h:
                    ax.bar(j + (k - 1) * w, h, w * 0.92, bottom=bottom, color=col, zorder=3,
                           label=o if (j, k) == (0, 0) or o not in ax.get_legend_handles_labels()[1] else None)
                bottom += h
            ax.text(j + (k - 1) * w, 1.02, LABEL[b], ha="center", fontsize=7, color=INK2)
    ax.set_xticks(range(len(lengths)), [f"{L // 1024}k tokens" for L in lengths])
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("share of 30 needle prompts", color=INK2, fontsize=9)
    ax.set_title("E6: recalling one code from a long prompt, by KV cache precision\n(by hand, every 4-bit answer is "
                 "degenerate text; the classifier's readability test only catches non-ASCII)", color=INK, fontsize=10,
                 loc="left")
    _style(ax, INK2, GRID)
    h, lab = ax.get_legend_handles_labels()
    ax.legend(h, lab, frameon=False, fontsize=8, labelcolor=INK, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout()
    fig.savefig(out / "needle.png")
    plt.close(fig)


def ablation_section(run: str) -> list[str]:
    """Exploratory: fake quantization of keys and/or values inside the bf16 cache vs mlx-lm's real quantized cache."""
    d = json.loads((RUNS / run / "ablation.json").read_text())
    res = pd.DataFrame(d["results"])
    ref = res[res.variant == "bf16"].set_index("prompt_id").text
    L = ["", "## Exploratory: is 4-bit failure the rounding or the kernel, keys or values? (defined after the E6 runs)", "",
         f"Run `{run}`: greedy, {len(ref)} prompts (math and needle), first 60 tokens. *Fake* variants round keys and/or "
         "values to b bits and back (group 64) inside mlx-lm's normal bf16 cache, so attention runs in the fused bf16 "
         "kernel on rounded numbers; *real* variants use mlx-lm's quantized cache. A variant that matches bf16 on every "
         "prompt changes nothing the model writes.", "",
         "| variant | prompts identical to bf16 | example (first prompt) |", "|---|---|---|"]
    for v, g in res.groupby("variant", sort=False):
        same = sum(g.set_index("prompt_id").text[p] == ref[p] for p in ref.index)
        ex = g.text.iloc[0][:70].replace("|", "\\|").replace("\n", " ")
        L.append(f"| {v} | {same}/{len(ref)} | `{ex}` |")
    return L


def run_kv(config_path: Path, out_root: Path | None = None) -> Path:
    cfg = yaml.safe_load(Path(config_path).read_text())
    out = (out_root or ROOT / "results" / "analysis") / cfg["analysis"]
    out.mkdir(parents=True, exist_ok=True)
    bs = cfg.get("bootstrap", {"n": 10000, "seed": 0})
    pred = json.loads((RUNS / cfg["predict_run"] / "predictions.json").read_text())
    model = pred["e6"]["model_id"]

    needle = load_needle(cfg["needle_run"])
    math = load_math(cfg["math_run"], cfg["math_bf16_run"], model)
    repro = repro_check(cfg["repro_run"], cfg["math_bf16_run"], model)
    sp = speed(cfg["speed_run"], pred)
    lengths = sorted(needle.L.unique().tolist())
    nd: dict[Any, Any] = {"lengths": lengths}
    for b in (8, 4):
        for L in lengths:
            nd[(b, L)] = paired(needle[needle.L == L], b, 16, "correct", bs["n"], bs["seed"])
    md = {b: paired(math, b, 16, "correct", bs["n"], bs["seed"]) for b in (8, 4)}
    v = verdicts(nd, md, sp)
    charts(sp, needle, out)

    piv = math.pivot_table(index="item_id", columns="bits", values="text", aggfunc="first")
    ids = math.pivot_table(index="item_id", columns="bits", values="token_ids", aggfunc="first")
    agree = {}
    for b in (8, 4):
        div = [first_divergence(ids.loc[i, b], ids.loc[i, 16]) for i in ids.index]
        d = [x for x in div if x is not None]
        flips = math.pivot_table(index="item_id", columns="bits", values="correct")
        agree[b] = {"identical": float((piv[b] == piv[16]).mean()), "median_divergence": float(np.median(d)) if d else None,
                    "gained": int(((flips[b] == 1) & (flips[16] == 0)).sum()),
                    "lost": int(((flips[b] == 0) & (flips[16] == 1)).sum())}
    bad_len = needle[needle.prompt_tokens != needle.L]

    with (out / "audit.md").open("w") as f:                    # input for the hand audit, not part of the report
        rs = bs["seed"]
        for b in BITS:
            part = needle[(needle.bits == b) & (needle.outcome != "correct")]
            for _, r in part.sample(min(cfg.get("audit_n", 8), len(part)), random_state=rs).iterrows():
                f.write(f"## needle {LABEL[b]} {r.item_id} gold={r.gold} outcome={r.outcome}\n\n{r.text!r}\n\n---\n\n")
        for b in (4, 8):
            changed = [i for i in piv.index if piv.loc[i, b] != piv.loc[i, 16]]
            for i in pd.Series(changed).sample(min(4, len(changed)), random_state=rs) if changed else []:
                for bb in (16, b):
                    r = math[(math.item_id == i) & (math.bits == bb)].iloc[0]
                    f.write(f"## math {LABEL[bb]} {i} gold={r.gold:g} value={r.value} correct={r.correct:g}\n\n"
                            f"{r.text[:1500]}\n\n---\n\n")

    L = [f"# E6 report: {cfg['analysis']}", "", "*Generated by `lab analyze` from the stored runs below. Do not edit.*", "",
         "- Question: what does compressing the model's working memory (the KV cache) cost? Does it change what the model "
         "recalls and how it reasons, and is it actually faster or smaller?",
         f"- Model {model}. Runs: speed `{cfg['speed_run']}`, needle `{cfg['needle_run']}`, math `{cfg['math_run']}` "
         f"(bf16 answers: `{cfg['math_bf16_run']}`, E10 c1), predictions `{cfg['predict_run']}`. KV cache quantized from "
         f"token 0 (`quantized_kv_start` 0), group 64. CIs: paired bootstrap over items ({bs['n']:,} draws, seed {bs['seed']}).",
         f"- Validity: bf16 reproduction `{cfg['repro_run']}`: {repro['identical']}/{repro['n']} E10 answers identical "
         f"byte for byte; needle prompts have their exact token counts: {'yes' if bad_len.empty else 'NO'}.", "",
         "## Hypotheses (rules written before the runs, DESIGN.md §8 E6)", "",
         "| Hypothesis | Rule | Verdict | Evidence |", "|---|---|---|---|"]
    for h in ("H6.1", "H6.2", "H6.3"):
        L.append(f"| {h} | {RULES[h]} | **{v[h][0]}** | {v[h][1]} |")
    L += ["", "**Check (arithmetic):** resident KV memory per token relative to bf16, slope over L ≥ 1k: " + "; ".join(
        f"{LABEL[b]} {r['measured']:.3f} vs {r['predicted']:.3f} "
        f"(**{'pass' if abs(r['measured'] / r['predicted'] - 1) <= MEM_TOL else 'FAIL'}**)" for b, r in sp["kv_ratio"].items())
        + f". bf16 slope {sp['kv_slope'][16]:,.0f} bytes per token.", "",
        "## Recall: needle in a long prompt", "", "![needle](needle.png)", "",
        "Outcomes (defined in DESIGN.md before the results): correct = gold code in the answer; forgot = a different "
        "code-shaped string; no code = readable text without one; broke = empty or unreadable.", "",
        "| L | cache | correct | forgot | no code | broke | Δ accuracy vs bf16 (95% CI) |", "|---|---|---|---|---|---|---|"]
    for Lk in lengths:
        for b in BITS:
            sh = needle[(needle.L == Lk) & (needle.bits == b)].outcome.value_counts()
            n = int(sh.sum())
            d = "" if b == 16 else f"{nd[(b, Lk)]['diff']:+.2f} ({nd[(b, Lk)]['lo']:+.2f} to {nd[(b, Lk)]['hi']:+.2f})"
            L.append(f"| {Lk:,} | {LABEL[b]} | {sh.get('correct', 0)}/{n} | {sh.get('forgot', 0)} | "
                     f"{sh.get('no code', 0)} | {sh.get('broke', 0)} | {d} |")
    L += ["", "## Reasoning: 120 GSM8K items", "",
          "| cache | accuracy | Δ vs bf16 (95% CI) | answers identical to bf16 | first differing token (median) | "
          "items gained / lost | truncated | broke |", "|---|---|---|---|---|---|---|---|"]
    for b in BITS:
        s = math[math.bits == b]
        row = f"| {LABEL[b]} | {s.correct.mean():.3f} | "
        if b == 16:
            row += "| | | | "
        else:
            m, a = md[b], agree[b]
            dv = f"{a['median_divergence']:.0f}" if a["median_divergence"] is not None else "–"
            row += (f"{m['diff']:+.3f} ({m['lo']:+.3f} to {m['hi']:+.3f}) | {a['identical']:.0%} | {dv} | "
                    f"{a['gained']} / {a['lost']} | ")
        L.append(row + f"{s.truncated.mean():.0%} | {s.broke.mean():.0%} |")
    L += ["", "## Speed and memory", "", "![speed and memory](speed_memory.png)", "",
          "| L | step ms bf16 | 8-bit | 4-bit | TTFT bf16 | 8-bit | 4-bit | peak bf16 | 8-bit | 4-bit | resident bf16 | 8-bit | 4-bit |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in sp["table"]:
        L.append(f"| {r['L']:,} | " + " | ".join(f"{r[f'step_{b}']:.2f}" for b in BITS) + " | " +
                 " | ".join(f"{r[f'ttft_{b}']:.2f} s" for b in BITS) + " | " +
                 " | ".join(f"{r[f'peak_{b}'] / 1e9:.2f}" for b in BITS) + " | " +
                 " | ".join(f"{r[f'active_{b}'] / 1e9:.2f}" for b in BITS) + " |")
    L += ["", "Memory in GB. H6.3 detail (extra peak = quantized − bf16 at the same L):", "",
          "| L | bits | measured | predicted range | within |", "|---|---|---|---|---|"]
    for r in sp["memory"]:
        L.append(f"| {r['L']:,} | {r['bits']} | {r['measured'] / 1e9:+.2f} GB | {r['extra_peak_low'] / 1e9:+.2f} to "
                 f"{r['extra_peak_high'] / 1e9:+.2f} GB | {'yes' if r['ok'] else 'no'} |")
    if cfg.get("ablation_run"):
        L += ablation_section(cfg["ablation_run"])
    if cfg.get("audit_notes"):
        L += ["", "## Hand audit", ""] + [f"- {n}" for n in cfg["audit_notes"]]
    (out / "report.md").write_text("\n".join(L) + "\n")
    summary = {"verdicts": v, "repro": repro, "math": {str(b): x for b, x in md.items()}, "agreement": agree,
               "needle": {f"{b}@{Lk}": nd[(b, Lk)] for b in (8, 4) for Lk in lengths},
               "crossover": {str(b): {k: x for k, x in c.items()} for b, c in sp["crossover"].items()},
               "memory": sp["memory"], "kv_ratio": {str(b): r for b, r in sp["kv_ratio"].items()}}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float) + "\n")
    return out
