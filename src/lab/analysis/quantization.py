"""E2 quality analysis: accuracy vs precision and agreement with bf16 (DESIGN.md §8 E2, H2.4a-e, H2.5).

Inputs (configs/analysis/e2.yaml): the E2 test-split eval run (local conversions), the E2 speed run (memory),
and the E1 test-split eval run, whose mlx-community 4-bit answers are a side comparison only.
`lab analyze` writes results/analysis/<name>/report.md, accuracy_vs_bits.png and summary.json.

Statistics are those of E1 (scaling.py): macro overall over six categories, paired stratified bootstrap,
every model on the same draws, 95% percentile CI. Δ = quantized − bf16 of the same size.

Agreement with bf16: an item agrees when the output text is identical to the bf16 model's (greedy, same
prompt). For items that differ, the first differing token position is found with the shared Qwen2.5 tokenizer.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from lab.analysis.scaling import (RUNS, _read_jsonl, categories_in, category_scores, ci, containment_rescore,
                                  load_config, load_scores, score_matrix, stratified_draws)
from lab.core.config import ROOT

EQUIVALENCE = 0.05       # H2.4a: "lossless" = CI of Δ inside ±0.05
SMALL_LOSS = 0.05        # H2.4b: Δ >= -0.05 ...
SMALL_LOSS_CI = 0.10     # ... and CI lower end > -0.10

RULES = {   # short form; the full rules are in DESIGN.md §8 E2
    "H2.4a": "7B 8-bit ≈ bf16: supported if the paired 95% CI of Δ lies inside ±0.05",
    "H2.4b": "7B 4-bit small loss: supported if Δ ≥ −0.05 and the CI lower end > −0.10",
    "H2.4c": "7B 3-bit clear loss: supported if the whole CI of Δ is below 0",
    "H2.4d": "bf16 → 3-bit drop per category (7B): supported if math drops most (ties count; its drop must be > 0) "
             "and extraction is among the two smallest drops",
    "H2.4e": "share of outputs identical to bf16 strictly decreases 8 > 6 > 4 > 3-bit (7B)",
    "H2.5": "7B 4-bit (4.3 GB) beats 3B bf16 (6.2 GB): supported if the CI of the difference is above 0",
}


def _label(ok: bool, partial: bool) -> str:
    return "supported" if ok else ("partly supported" if partial else "not supported")


# --- loading -------------------------------------------------------------------------------------

def load_texts(eval_dir: Path) -> pd.DataFrame:
    """model_id, item_id, record_id, text of the timed (non-warm-up) records."""

    rows = [r for r in _read_jsonl(eval_dir / "records.jsonl") if not r["is_warmup"]]
    df = pd.DataFrame(rows)[["model_id", "prompt_id", "record_id", "text"]].rename(columns={"prompt_id": "item_id"})
    if df.duplicated(["model_id", "item_id"]).any():
        raise ValueError(f"repeated (model, item) records in {eval_dir.name}; expected one pass")
    return df


def combined(cfg: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Scores and texts of the E2 models plus the side models from the side run, same test items."""

    main, side = RUNS / cfg["eval_run"], RUNS / cfg["side_eval_run"]
    scores = [load_scores(main), load_scores(side)]
    texts = [load_texts(main), load_texts(side)]
    side_models = cfg.get("side_models", [])
    scores[1] = scores[1][scores[1]["model_id"].isin(side_models)]
    texts[1] = texts[1][texts[1]["model_id"].isin(side_models)]
    if set(scores[0]["item_id"]) != set(scores[1]["item_id"]):
        raise ValueError("the side run was scored on different items")
    return pd.concat(scores, ignore_index=True), pd.concat(texts, ignore_index=True)


# --- agreement -----------------------------------------------------------------------------------

def first_divergence(a: list[int], b: list[int]) -> int | None:
    """Index of the first differing token; None if identical. A strict prefix diverges at its end."""

    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def agreement(texts: pd.DataFrame, reference: str, model: str, tokenize) -> dict[str, Any]:
    wide = texts.pivot(index="item_id", columns="model_id", values="text")
    ref, other = wide[reference], wide[model]
    same = ref == other
    positions = [first_divergence(tokenize(r), tokenize(o)) for r, o in zip(ref[~same], other[~same])]
    positions = [p for p in positions if p is not None]
    return {"model": model, "reference": reference, "n": int(len(same)), "identical": int(same.sum()),
            "share": float(same.mean()), "identical_items": sorted(same.index[same]),
            "first_divergence_median": float(np.median(positions)) if positions else None,
            "first_divergence_q1": float(np.percentile(positions, 25)) if positions else None,
            "first_divergence_q3": float(np.percentile(positions, 75)) if positions else None}


def qwen_tokenizer(model_id: str):
    from transformers import AutoTokenizer

    from lab.core.config import load_registry
    from lab.runtimes.mlx_runtime import resolve_model_path

    tok = AutoTokenizer.from_pretrained(str(resolve_model_path(load_registry().get(model_id))))
    return lambda text: tok.encode(text, add_special_tokens=False)


# --- bootstrap quantities ------------------------------------------------------------------------

def estimates(S: np.ndarray, cats: np.ndarray, models: list[str], n_boot: int, seed: int) -> dict[str, Any]:
    """Point and bootstrap category scores, (n_cat, n_models) and (n_boot, n_cat, n_models), same draws."""

    return {"models": models, "names": categories_in(cats),
            "n_items": {c: int((cats == c).sum()) for c in categories_in(cats)},
            "point": category_scores(S, cats), "boot": category_scores(S, cats, stratified_draws(cats, n_boot, seed))}


def diff(est: dict[str, Any], a: str, b: str) -> tuple[float, float, float]:
    """Macro overall of a − b, with its paired 95% CI."""

    i, j = est["models"].index(a), est["models"].index(b)
    point = est["point"].mean(axis=0)
    boot = est["boot"].mean(axis=1)
    lo, hi = ci(boot[:, i] - boot[:, j])
    return float(point[i] - point[j]), float(lo), float(hi)


def overall(est: dict[str, Any], model: str) -> tuple[float, float, float]:
    i = est["models"].index(model)
    lo, hi = ci(est["boot"].mean(axis=1)[:, i])
    return float(est["point"].mean(axis=0)[i]), float(lo), float(hi)


def category_drop(est: dict[str, Any], reference: str, model: str) -> dict[str, tuple[float, float, float]]:
    """Per category: reference − model (a positive drop = the quantized model is worse)."""

    i, j = est["models"].index(reference), est["models"].index(model)
    out = {}
    for k, c in enumerate(est["names"]):
        lo, hi = ci(est["boot"][:, k, i] - est["boot"][:, k, j])
        out[c] = (float(est["point"][k, i] - est["point"][k, j]), float(lo), float(hi))
    return out


# --- verdicts (rules in DESIGN.md §8 E2) ---------------------------------------------------------

def verdicts(est: dict[str, Any], agree: dict[str, dict[str, Any]], tests: dict[str, Any]) -> dict[str, tuple[str, str]]:
    ref = tests["reference"]
    v: dict[str, tuple[str, str]] = {}

    d, lo, hi = diff(est, tests["H2.4a"], ref)
    v["H2.4a"] = (_label(-EQUIVALENCE <= lo and hi <= EQUIVALENCE, abs(d) <= EQUIVALENCE),
                  f"Δ = {d:+.3f} (CI {lo:+.3f} to {hi:+.3f})")

    d, lo, hi = diff(est, tests["H2.4b"], ref)
    a, b = d >= -SMALL_LOSS, lo > -SMALL_LOSS_CI
    v["H2.4b"] = (_label(a and b, a or b), f"Δ = {d:+.3f} (CI {lo:+.3f} to {hi:+.3f})")

    d, lo, hi = diff(est, tests["H2.4c"], ref)
    v["H2.4c"] = (_label(hi < 0, d < 0), f"Δ = {d:+.3f} (CI {lo:+.3f} to {hi:+.3f})")

    drops = {c: x[0] for c, x in category_drop(est, ref, tests["H2.4d"]).items()}
    ranked = sorted(drops, key=lambda c: drops[c])                 # smallest drop first
    math_top = drops["math"] > 0 and drops["math"] >= max(drops.values()) - 1e-12    # a drop of 0 is not "most sensitive"
    extraction_low = drops["extraction"] <= drops[ranked[1]] + 1e-12
    v["H2.4d"] = (_label(math_top and extraction_low, math_top or extraction_low),
                  ", ".join(f"{c} {drops[c]:+.2f}" for c in sorted(drops, key=lambda c: -drops[c])))

    shares = [agree[m]["share"] for m in tests["H2.4e"]]
    strict = all(x > y for x, y in zip(shares, shares[1:]))
    v["H2.4e"] = (_label(strict, shares[0] > shares[-1]),
                  ", ".join(f"{m} {agree[m]['share']:.0%}" for m in tests["H2.4e"]))

    big, small = tests["H2.5"]
    d, lo, hi = diff(est, big, small)
    v["H2.5"] = (_label(lo > 0, d > 0), f"Δ = {d:+.3f} (CI {lo:+.3f} to {hi:+.3f})")
    return v


# --- chart ---------------------------------------------------------------------------------------

def bits_chart(est: dict[str, Any], families: dict[str, Any], bits: dict[str, int], out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from lab.analysis.report import GRID, INK, INK2, SERIES
    from lab.analysis.scaling import _style

    levels = [3, 4, 6, 8, 16]
    xpos = {b: k for k, b in enumerate(levels)}
    colors = [SERIES["measured"], SERIES["ceiling"]]
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=150)
    for (name, fam), color in zip(families.items(), colors):
        members = sorted([fam["reference"], *fam["quantized"]], key=lambda m: bits[m])
        x = [xpos[bits[m]] for m in members]
        vals = [overall(est, m) for m in members]
        y = [p for p, _, _ in vals]
        ax.plot(x, y, color=color, lw=2, zorder=2, label=f"{name} (local conversions)")
        ax.vlines(x, [lo for _, lo, _ in vals], [hi for _, _, hi in vals], color=color, lw=2, alpha=0.45, zorder=1)
        ax.scatter(x, y, s=56, color=color, edgecolors="white", linewidths=2, zorder=3)
        ax.annotate(name, (x[0], y[0]), xytext=(-10, 0), textcoords="offset points", ha="right", va="center",
                    fontsize=9, color=INK)
        for m in fam.get("side", []):
            p, _, _ = overall(est, m)
            ax.scatter([xpos[bits[m]] + 0.12], [p], s=48, facecolors="white", edgecolors=color, linewidths=2,
                       zorder=3)
    ax.scatter([], [], s=48, facecolors="white", edgecolors=INK2, linewidths=2, label="mlx-community 4-bit (E1 run)")
    ax.set_xticks(range(len(levels)), [f"{b}-bit" if b < 16 else "bf16" for b in levels])
    ax.set_xlim(-0.8, len(levels) - 0.6)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Weight precision", color=INK2, fontsize=9)
    ax.set_ylabel("Overall accuracy (macro mean of 6 categories)", color=INK2, fontsize=9)
    ax.set_title("Accuracy vs weight precision, Qwen2.5 7B and 3B", color=INK, fontsize=11, loc="left", pad=22)
    ax.text(0, 1.02, "Bars: 95% paired bootstrap CI over test items", transform=ax.transAxes, fontsize=8,
            color=INK2, va="bottom")
    _style(ax, INK2, GRID)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="lower right")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


# --- run -----------------------------------------------------------------------------------------

def _memory(speed_run: str, models: list[str]) -> dict[str, float]:
    from lab.analysis.report import model_stats

    d = RUNS / speed_run
    stats = model_stats(pd.DataFrame(_read_jsonl(d / "records.jsonl")),
                        pd.DataFrame(_read_jsonl(d / "loads.jsonl"))).set_index("model_id")
    return {m: float(stats.loc[m, "resident_bytes"]) / 1e9 for m in models if m in stats.index}


def run_quantization(config_path: Path, out_root: Path | None = None, tokenizer=None) -> Path:
    cfg = load_config(config_path)
    families, tests = cfg["families"], cfg["tests"]
    n_boot, seed = cfg["bootstrap"]["n"], cfg["bootstrap"]["seed"]
    out = (out_root or ROOT / "results" / "analysis") / cfg["analysis"]
    out.mkdir(parents=True, exist_ok=True)

    models = [m for fam in families.values() for m in [fam["reference"], *fam["quantized"], *fam.get("side", [])]]
    scores, texts = combined(cfg)

    variants = {"primary": (scores, [])}
    sens = cfg.get("sensitivity", {})
    if sens.get("exclude_items"):
        variants["without flawed items"] = (scores, sens["exclude_items"])
    if sens.get("grounded_answerable_metric") == "containment":
        from lab.evaluation.datasets import load_items
        from lab.evaluation.scoring import _manifest_of

        manifest, split = _manifest_of(RUNS / cfg["eval_run"])
        items = {it["id"]: it for it in load_items(manifest, split)}
        variants["grounded by containment"] = (
            containment_rescore(scores, dict(zip(texts["record_id"], texts["text"])), items), [])

    tokenize = tokenizer or qwen_tokenizer(tests["reference"])
    agree = {}
    for fam in families.values():
        for m in [*fam["quantized"], *fam.get("side", [])]:
            agree[m] = agreement(texts, fam["reference"], m, tokenize)
    pairs = cfg.get("agreement_pairs", [])
    pair_agree = [agreement(texts, a, b, tokenize) for a, b in pairs]

    results = {}
    for name, (df, exclude) in variants.items():
        S, cats, _ = score_matrix(df, models, exclude)
        est = estimates(S, cats, models, n_boot, seed)
        results[name] = (est, verdicts(est, agree, tests))

    bits = {m: b for fam in families.values() for m, b in fam["bits"].items()}
    est, v = results["primary"]
    bits_chart(est, families, bits, out / "accuracy_vs_bits.png")
    memory = _memory(cfg["speed_run"], models)
    report = render(cfg, results, agree, pair_agree, memory, bits, n_boot, seed)
    summ = summary(results, agree, pair_agree, memory, families)
    if "pareto" in cfg:                                  # M3 Task 7
        from lab.analysis import pareto

        res = pareto.build(cfg, estimates, overall, n_boot, seed)
        pareto.chart(res, out / "pareto_accuracy_memory.png")
        report = report.rstrip("\n") + "\n" + "\n".join(pareto.render(res, cfg)) + "\n"
        summ["pareto"] = {"frontier": res["frontier"],
                          "configurations": {m: {k: v for k, v in r.items() if k != "group"} for m, r in res["rows"].items()}}
    (out / "report.md").write_text(report)
    (out / "summary.json").write_text(json.dumps(summ, indent=2, default=float))
    return out


def summary(results, agree, pair_agree, memory, families) -> dict[str, Any]:
    out: dict[str, Any] = {"memory_gb": memory, "agreement": {m: {k: x for k, x in a.items() if k != "identical_items"}
                                                              for m, a in agree.items()},
                           "agreement_pairs": [{k: x for k, x in a.items() if k != "identical_items"} for a in pair_agree],
                           "variants": {}}
    for name, (est, v) in results.items():
        refs = {m: fam["reference"] for fam in families.values() for m in [*fam["quantized"], *fam.get("side", [])]}
        out["variants"][name] = {
            "verdicts": {h: list(x) for h, x in v.items()},
            "overall": {m: overall(est, m) for m in est["models"]},
            "delta_vs_bf16": {m: diff(est, m, r) for m, r in refs.items()},
            "category": {m: dict(zip(est["names"], est["point"][:, i].tolist())) for i, m in enumerate(est["models"])},
        }
    return out


# --- report --------------------------------------------------------------------------------------

def _ci(v: tuple[float, float, float], sign: bool = True) -> str:
    s = "+" if sign else ""
    return f"**{v[0]:{s}.3f}** ({v[1]:{s}.3f} to {v[2]:{s}.3f})"


def render(cfg, results, agree, pair_agree, memory, bits, n_boot, seed) -> str:
    est, v = results["primary"]
    families, tests = cfg["families"], cfg["tests"]
    n = sum(est["n_items"].values())
    L = [f"# E2 quantization quality report: {cfg['analysis']}", "",
         "*Generated by `lab analyze` from the stored runs below. Do not edit.*", "",
         f"- Accuracy: run `{cfg['eval_run']}` (local conversions, bf16 scales; test split, {n} items, greedy). "
         f"Side comparison: mlx-community 4-bit answers from `{cfg['side_eval_run']}` (same items and settings). "
         f"Memory: run `{cfg['speed_run']}`.",
         f"- CIs: paired, stratified bootstrap over items ({n_boot:,} draws, seed {seed}); every model on the same draws. "
         "Δ = quantized − bf16 of the same size (macro overall).",
         "- Agreement: share of items whose output text is identical to the bf16 model's. First divergence: token "
         "position of the first difference (Qwen2.5 tokenizer), median and quartiles over the items that differ.", "",
         "## Hypotheses (rules written before the run, DESIGN.md §8 E2)", "",
         "| Hypothesis | Rule | Verdict | Evidence |", "|---|---|---|---|"]
    for h, (verdict, detail) in v.items():
        L.append(f"| {h} | {RULES[h]} | **{verdict}** | {detail} |")

    L += ["", "![accuracy vs bits](accuracy_vs_bits.png)", "",
          "## Overall accuracy and agreement with bf16", "",
          "| Model | Bits | Memory (GB) | Overall (95% CI) | Δ vs bf16 (95% CI) | Identical to bf16 | First divergence (median, IQR) |",
          "|---|---|---|---|---|---|---|"]
    for fam in families.values():
        ref = fam["reference"]
        for m in [ref, *fam["quantized"], *fam.get("side", [])]:
            side = " (side)" if m in fam.get("side", []) else ""
            mem = f"{memory[m]:.2f}" if m in memory else "–"
            if m == ref:
                L.append(f"| {m} | {bits[m]} | {mem} | {_ci(overall(est, m), False)} | reference | – | – |")
                continue
            a = agree[m]
            fd = (f"token {a['first_divergence_median']:.0f} ({a['first_divergence_q1']:.0f}–{a['first_divergence_q3']:.0f})"
                  if a["first_divergence_median"] is not None else "–")
            L.append(f"| {m}{side} | {bits[m]} | {mem} | {_ci(overall(est, m), False)} | {_ci(diff(est, m, ref))} | "
                     f"{a['identical']}/{a['n']} ({a['share']:.0%}) | {fd} |")
    for a in pair_agree:
        L.append(f"\n{a['model']} vs {a['reference']}: {a['identical']}/{a['n']} identical ({a['share']:.0%}).")

    ref7 = tests["reference"]
    q7 = [m for m in families[next(iter(families))]["quantized"]]
    L += ["", "## Per category (7B)", "",
          "| Category | n | " + " | ".join([ref7, *q7]) + f" | Drop bf16 → {tests['H2.4d']} (95% CI) |",
          "|---|---|" + "---|" * (len(q7) + 2)]
    drops = category_drop(est, ref7, tests["H2.4d"])
    for k, c in enumerate(est["names"]):
        row = [f"{est['point'][k, est['models'].index(m)]:.2f}" for m in [ref7, *q7]]
        L.append(f"| {c} | {est['n_items'][c]} | " + " | ".join(row) + f" | {_ci(drops[c])} |")

    L += ["", "## Sensitivity analysis (added after the E1 test audit)", "",
          "| Hypothesis | " + " | ".join(results) + " |", "|---|" + "---|" * len(results)]
    for h in v:
        L.append(f"| {h} | " + " | ".join(results[name][1][h][0] for name in results) + " |")
    changed = [h for h in v if len({results[name][1][h][0] for name in results}) > 1]
    L += ["", f"Verdicts that change in a sensitivity variant: {', '.join(changed) if changed else 'none'}.",
          "", "## Notes and limitations", "",
          f"- {n} items (" + ", ".join(f"{c} {k}" for c, k in est["n_items"].items()) + "): one item moves a category "
          f"score by 1/n (math: {1 / est['n_items'].get('math', 1):.3f}) and the macro overall by 1/(6n).",
          "- Greedy decoding: agreement measures how often quantization changes the argmax token sequence, not how "
          "the output distribution changes.",
          "- The side models were run on 2026-12-03 in another session; their answers are deterministic (greedy), so "
          "the session does not affect accuracy. They store scales in float16 and were made with mlx-lm 0.18.1.",
          "- 7B math was 1.00 in E1, so math can only drop: this is a sensitivity test, not a symmetric comparison.", ""]
    return "\n".join(L)
