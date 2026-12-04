"""E2 memory-quality trade-off across every E1 and E2 configuration (M3 Task 7, DESIGN.md §8 E2).

One table (memory, decode speed, accuracy, perplexity) and one Pareto chart, built only from stored runs:
the E1 and E2 test-split eval runs (accuracy), the E1 and E2 speed runs (memory, decode speed) and the E2
perplexity run. Accuracy for all configurations is bootstrapped together (same 150 items, same draws).

Pareto rule (chosen by the user: point estimates, CIs drawn): a configuration is on the frontier if no
other configuration uses no more memory and has a higher accuracy. Sort by memory (ties: higher accuracy
first) and keep each configuration whose accuracy beats every one before it.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

from lab.analysis.scaling import RUNS, _read_jsonl, load_scores, score_matrix


def frontier(points: dict[str, tuple[float, float]]) -> list[str]:
    """points: id -> (memory, accuracy). Returns the Pareto-optimal ids in increasing memory."""

    best = -math.inf
    out = []
    for m in sorted(points, key=lambda k: (points[k][0], -points[k][1])):
        if points[m][1] > best:
            out.append(m)
            best = points[m][1]
    return out


def speed_stats(runs: list[str]) -> pd.DataFrame:
    """Memory and decode speed per model; a model in several runs takes its values from the last one listed."""

    from lab.analysis.report import model_stats

    rows = {}
    for run in runs:
        d = RUNS / run
        s = model_stats(pd.DataFrame(_read_jsonl(d / "records.jsonl")), pd.DataFrame(_read_jsonl(d / "loads.jsonl")))
        for _, r in s.iterrows():
            rows[r["model_id"]] = {"memory_gb": r["resident_bytes"] / 1e9, "decode_tps": r["decode_tps"], "speed_run": run}
    return pd.DataFrame.from_dict(rows, orient="index")


def all_scores(eval_runs: list[str]) -> pd.DataFrame:
    """Scores of every model in the given eval runs; a model must appear in only one of them."""

    frames = [load_scores(RUNS / r) for r in eval_runs]
    seen: set[str] = set()
    for f in frames:
        dup = seen & set(f["model_id"])
        if dup:
            raise ValueError(f"models scored in two eval runs: {sorted(dup)}")
        seen |= set(f["model_id"])
    items = [set(f["item_id"]) for f in frames]
    if any(i != items[0] for i in items):
        raise ValueError("the eval runs were scored on different items")
    return pd.concat(frames, ignore_index=True)


def build(cfg: dict[str, Any], estimates, overall, n_boot: int, seed: int) -> dict[str, Any]:
    p = cfg["pareto"]
    configs = p["configurations"]                           # id -> {label, group}
    models = list(configs)
    S, cats, _ = score_matrix(all_scores(p["eval_runs"]), models)
    est = estimates(S, cats, models, n_boot, seed)
    speed = speed_stats(p["speed_runs"])
    ppl = json.loads((RUNS / p["perplexity_run"] / "summary.json").read_text())["models"]
    rows = {}
    for m in models:
        acc, lo, hi = overall(est, m)
        rows[m] = {**configs[m], "accuracy": acc, "ci": (lo, hi), "memory_gb": float(speed.loc[m, "memory_gb"]),
                   "decode_tps": float(speed.loc[m, "decode_tps"]), "speed_run": speed.loc[m, "speed_run"],
                   "perplexity": ppl[m]["perplexity"] if m in ppl else None}
    front = frontier({m: (r["memory_gb"], r["accuracy"]) for m, r in rows.items()})
    return {"rows": rows, "frontier": front, "groups": p["groups"]}


def chart(res: dict[str, Any], out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from lab.analysis.report import GRID, INK, INK2
    from lab.analysis.scaling import _style

    rows, front, groups = res["rows"], res["frontier"], res["groups"]
    fig, ax = plt.subplots(figsize=(10, 6), dpi=150)
    fx = [rows[m]["memory_gb"] for m in front]
    fy = [rows[m]["accuracy"] for m in front]
    ax.step(fx + [17], fy + [fy[-1]], where="post", color=INK2, lw=1.2, ls="--", zorder=1, label="Pareto frontier")
    for g, spec in groups.items():
        ms = sorted([m for m, r in rows.items() if r["group"] == g], key=lambda m: rows[m]["memory_gb"])
        x = [rows[m]["memory_gb"] for m in ms]
        y = [rows[m]["accuracy"] for m in ms]
        if spec.get("line"):
            ax.plot(x, y, color=spec["color"], lw=1.6, alpha=0.8, zorder=2)
        ax.vlines(x, [rows[m]["ci"][0] for m in ms], [rows[m]["ci"][1] for m in ms], color=spec["color"],
                  lw=2, alpha=0.35, zorder=1)
        hollow = spec.get("hollow", False)
        ax.scatter(x, y, s=60, facecolors="white" if hollow else spec["color"], edgecolors=spec["color"] if hollow else "white",
                   linewidths=2, zorder=3, label=spec["label"])
    # label placement is chosen per configuration in the config (`pos`), checked by eye on the rendered chart
    offsets = {"r": ((8, 0), "left", "center"), "l": ((-8, 0), "right", "center"), "a": ((0, 9), "center", "bottom"),
               "b": ((0, -9), "center", "top"), "br": ((7, -7), "left", "top"), "ar": ((7, 7), "left", "bottom")}
    for m, r in rows.items():
        xy, ha, va = offsets[r.get("pos", "r")]
        ax.annotate(r["label"], (r["memory_gb"], r["accuracy"]), xytext=xy, textcoords="offset points",
                    ha=ha, va=va, fontsize=8, color=INK, fontweight="bold" if m in front else "normal")
    ax.set_xscale("log")
    ticks = [0.25, 0.5, 1, 2, 4, 8, 16]
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.set_xlim(0.2, 22)
    ax.set_ylim(0.1, 0.8)
    ax.set_xlabel("Resident memory after load (GB, log scale)", color=INK2, fontsize=9)
    ax.set_ylabel("Overall accuracy (macro mean of 6 categories)", color=INK2, fontsize=9)
    ax.set_title("Accuracy vs memory, every E1 and E2 configuration (Qwen2.5-Instruct)", color=INK, fontsize=11,
                 loc="left", pad=22)
    ax.text(0, 1.02, "Bars: 95% paired bootstrap CI over 150 test items. Bold: on the frontier (point estimates).",
            transform=ax.transAxes, fontsize=8, color=INK2, va="bottom")
    _style(ax, INK2, GRID)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="lower right")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def render(res: dict[str, Any], cfg: dict[str, Any]) -> list[str]:
    p = cfg["pareto"]
    rows, front = res["rows"], res["frontier"]
    L = ["", "## Memory–quality trade-off: every E1 and E2 configuration (M3 Task 7)", "",
         f"- Accuracy: runs {', '.join(f'`{r}`' for r in p['eval_runs'])}, bootstrapped together (same items and draws).",
         f"- Memory (resident after load) and decode speed: runs {', '.join(f'`{r}`' for r in p['speed_runs'])}; "
         "a model measured in both comes from the E2 run. Speeds from different sessions differ by up to ~4% "
         "(the same model drifted 4.4% from E1 to E2).",
         f"- Perplexity: run `{p['perplexity_run']}` (WikiText-2, E2 models only).",
         "- Frontier: no other configuration uses no more memory with a higher accuracy (point estimates).", "",
         "![accuracy vs memory](pareto_accuracy_memory.png)", "",
         "| Configuration | Memory (GB) | Decode (tok/s) | Accuracy (95% CI) | Perplexity | Frontier |",
         "|---|---|---|---|---|---|"]
    for m in sorted(rows, key=lambda k: rows[k]["memory_gb"]):
        r = rows[m]
        ppl = f"{r['perplexity']:.2f}" if r["perplexity"] else "–"
        L.append(f"| {r['label']} (`{m}`) | {r['memory_gb']:.2f} | {r['decode_tps']:.1f} | **{r['accuracy']:.3f}** "
                 f"({r['ci'][0]:.3f} to {r['ci'][1]:.3f}) | {ppl} | {'yes' if m in front else ''} |")
    L += ["", "Frontier, in increasing memory: " + " → ".join(f"{rows[m]['label']} ({rows[m]['memory_gb']:.2f} GB, "
                                                               f"{rows[m]['accuracy']:.3f})" for m in front) + ".", "",
          "Reading it:",
          "- The frontier is decided on point estimates; neighbouring frontier points often have overlapping CIs, "
          "so it shows where the trade-off lies, not a ranking.",
          "- Two 4-bit conversions of the same model sit at the same memory. Which of the two lands on the frontier is "
          "noise: their perplexities are equal to 0.001 nats (Task 6b), and their accuracy gap comes from near-tie "
          "token flips on 150 items."]
    return L
