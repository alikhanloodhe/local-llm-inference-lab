"""E3 temperature report (M4 Task 2, DESIGN.md §8 E3; verdict rules written before the sampling run).

`lab analyze configs/analysis/e3.yaml` -> results/analysis/e3_temperature/, from stored runs only:
the greedy run (T = 0), the sampling run (T = 0.3-1.3, 5 seeds) and the Task 1 prediction run.

- Accuracy: each sample scored by the frozen M2 evaluators; an item's score at a temperature is the mean over its
  samples; macro mean over categories; paired, stratified bootstrap over items, all (model, T) on the same draws.
- H3.2: measured share identical to greedy vs the Task 1 predicted interval.
- H3.3: accuracy change from greedy at T = 0.3 (flat?) and T = 1.3 (decline, steeper for the smaller model).
- H3.4: at T = 0.7, samples worded differently from a correct greedy answer: how many are still correct.
- H3.5: majority vote over 5 samples (1.5B math) vs greedy.
"""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from lab.analysis.decoding import first_divergence, majority_vote
from lab.analysis.scaling import CATEGORY_ORDER as CAT_ORDER, RUNS, _read_jsonl, _style, categories_in, category_scores, stratified_draws
from lab.core.config import ROOT

CORRECT = 0.999          # score 1 (math, QA) or field F1 = 1 (extraction)
MODEL_COLORS = ["#f47230", "#257de0"]
# Formerly H3.2; reclassified as a validity check on 2026-12-05 (the chain rule is true by definition; what can fail
# is whether the sampler, our probability measurement and the run design match its assumptions). Rule unchanged.
SAMPLER_CHECK = ("measured share identical to greedy inside the Task 1 predicted 95% interval (Π_t p_T(greedy tokens)): "
                 "passes if ≥ 7 of 8 (model, T) cells, partly if 5–6, fails if ≤ 4")
NONASCII_LIMIT = 0.05

RULES = {
    "H3.3": "Δ(T) = acc(T) − acc(greedy). (i) CI of Δ(0.3) inside ±0.05 for both models; (ii) CI of Δ(1.3) below 0 "
            "for the smaller model; (iii) drop at 1.3 (smaller − larger) with CI above 0. Supported if all three; partly "
            "if (iii)'s difference > 0 but a condition fails; not supported if ≤ 0",
    "H3.4": "T = 0.7, items whose greedy answer is correct, samples worded differently from greedy: share still correct "
            "≥ 0.80 with CI lower end ≥ 0.70 for both models → supported; ≥ 0.50 for both → partly; else not supported",
    "H3.5": "smaller model, math: majority vote of 5 samples at T = 0.7 − greedy accuracy; CI above 0 → supported; "
            "≥ 0 → partly; < 0 → not supported",
}


# --- data -----------------------------------------------------------------------------------------

def _parses(text: str) -> bool:
    """True if a JSON object can be read from the answer at all (the M2 lenient parser; schema not checked)."""
    from lab.evaluation.json_schema import parse_json_lenient

    try:
        return isinstance(parse_json_lenient(text), dict)
    except ValueError:
        return False


def load_samples(cfg: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, dict]]:
    """One row per answer: model, T (0 = greedy), seed, item, category, text, tokens, score, correct, number."""

    from lab.evaluation.datasets import load_items
    from lab.evaluation.scoring import score_item

    items = {it["id"]: it for it in load_items(ROOT / cfg["manifest"], "all", cfg["categories"])}
    rows = []
    for run, greedy in ((cfg["greedy_run"], True), (cfg["sampling_run"], False)):
        for r in _read_jsonl(RUNS / run / "records.jsonl"):
            if r["is_warmup"] or r["model_id"] not in cfg["models"] or r["prompt_id"] not in items:
                continue
            item = items[r["prompt_id"]]
            s = score_item(item, r["text"])
            rows.append({"model_id": r["model_id"], "T": 0.0 if greedy else float(r["temperature"]),
                         "seed": None if greedy else r["seed"], "item_id": item["id"], "category": item["category"],
                         "text": r["text"], "tokens": r.get("output_token_ids") or [], "score": float(s["score"]),
                         "number": s.get("predicted"), "json_parsed": _parses(r["text"]) if item["category"] == "extraction" else None, "truncated": r["finish_reason"] == "length",
                         "output_tokens": r["output_tokens"]})
    df = pd.DataFrame(rows)
    df["correct"] = df["score"] >= CORRECT
    return df, items


def configs(df: pd.DataFrame, models: list[str]) -> list[tuple[str, float]]:
    temps = sorted(df["T"].unique())
    return [(m, t) for m in models for t in temps]


# --- statistics -----------------------------------------------------------------------------------

def accuracy(df: pd.DataFrame, cfgs: list[tuple[str, float]], n_boot: int, seed: int) -> dict[str, Any]:
    """Item × (model, T) matrix of mean scores; macro overall and per-category, point and bootstrap draws."""

    item_scores = df.groupby(["item_id", "model_id", "T"])["score"].mean()
    cats = df.drop_duplicates("item_id").set_index("item_id")["category"]
    ids = [i for c in categories_in(cats.to_numpy()) for i in sorted(cats[cats == c].index)]
    S = np.array([[item_scores[(i, m, t)] for (m, t) in cfgs] for i in ids])
    c = cats.loc[ids].to_numpy()
    cat_point = category_scores(S, c)                                  # (n_cat, n_cfg)
    cat_boot = category_scores(S, c, stratified_draws(c, n_boot, seed))  # (n_boot, n_cat, n_cfg)
    return {"names": categories_in(c), "n": {k: int((c == k).sum()) for k in categories_in(c)},
            "cat_point": cat_point, "cat_boot": cat_boot,
            "overall_point": cat_point.mean(axis=0), "overall_boot": cat_boot.mean(axis=1)}


def _ci(x: np.ndarray) -> tuple[float, float]:
    return float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))


def identical(df: pd.DataFrame, pred: dict[str, Any]) -> pd.DataFrame:
    greedy = df[df["T"] == 0].set_index(["model_id", "item_id"])["text"]
    s = df[df["T"] > 0].copy()
    s["identical"] = [t == greedy[(m, i)] for m, i, t in zip(s["model_id"], s["item_id"], s["text"])]
    rows = []
    for (m, t), g in s.groupby(["model_id", "T"]):
        for c, gc in [("all", g), *g.groupby("category")]:
            p = pred["identical"][m][str(float(t))][c]
            meas = float(gc["identical"].mean())
            rows.append({"model_id": m, "T": t, "category": c, "measured": meas, "expected": p["expected"],
                         "lo": p["lo"], "hi": p["hi"], "inside": p["lo"] <= meas <= p["hi"]})
    return pd.DataFrame(rows)


def ratio_bootstrap(num: np.ndarray, den: np.ndarray, strata: np.ndarray, n: int, seed: int) -> np.ndarray:
    """Draws of Σnum / Σden over items resampled with replacement within each stratum (a pooled share)."""

    rng = np.random.default_rng(seed)
    tn, td = np.zeros(n), np.zeros(n)
    for c in np.unique(strata):
        k = np.flatnonzero(strata == c)
        pick = k[rng.integers(0, len(k), size=(n, len(k)))]
        tn += num[pick].sum(axis=1)
        td += den[pick].sum(axis=1)
    with np.errstate(invalid="ignore"):
        return tn / td


def preserved(df: pd.DataFrame, model: str, t: float, n_boot: int, seed: int) -> dict[str, Any]:
    """H3.4 for one model: on items with a correct greedy answer, share of differently worded samples still correct."""

    greedy = df[(df["T"] == 0) & (df.model_id == model)].set_index("item_id")
    s = df[(df["T"] == t) & (df.model_id == model)].copy()
    s["differs"] = [txt != greedy.loc[i, "text"] for i, txt in zip(s["item_id"], s["text"])]
    ok_items = greedy.index[greedy["correct"]]
    pool = s[s["item_id"].isin(ok_items) & s["differs"]]
    per = pool.groupby("item_id").agg(num=("correct", "sum"), den=("correct", "size"))
    draws = ratio_bootstrap(per["num"].to_numpy(float), per["den"].to_numpy(float),
                            greedy.loc[per.index, "category"].to_numpy(), n_boot, seed)
    pairs = []
    for _, g in s.groupby("item_id"):
        rec = list(zip(g["text"], g["correct"]))
        pairs.append(np.mean([a[0] != b[0] and a[1] and b[1] for a, b in combinations(rec, 2)]))
    return {"share": float(pool["correct"].mean()) if len(pool) else np.nan,
            "ci": _ci(draws[np.isfinite(draws)]) if np.isfinite(draws).any() else (np.nan, np.nan),
            "n_samples": int(len(pool)), "n_items": int(len(per)), "greedy_correct_items": int(len(ok_items)),
            "differs_share": float(s["differs"].mean()), "pair_share": float(np.mean(pairs))}


def self_consistency(df: pd.DataFrame, items: dict[str, dict], model: str, t: float, n_boot: int, seed: int) -> dict[str, Any]:
    s = df[(df.model_id == model) & (df["T"] == t) & (df.category == "math")].sort_values("seed")
    g = df[(df.model_id == model) & (df["T"] == 0) & (df.category == "math")].set_index("item_id")
    rows = []
    for i, gi in s.groupby("item_id"):
        gold = float(items[i]["gold"]["answer"])
        vote = majority_vote([None if v is None or (isinstance(v, float) and np.isnan(v)) else float(v)
                              for v in gi["number"]])
        ok = vote is not None and abs(vote - gold) <= 1e-6 * max(1.0, abs(gold))
        rows.append({"item_id": i, "vote": float(ok), "greedy": float(g.loc[i, "score"]),
                     "mean_sample": float(gi["score"].mean())})
    r = pd.DataFrame(rows)
    d = (r["vote"] - r["greedy"]).to_numpy()
    rng = np.random.default_rng(seed)
    draws = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    return {"n": len(r), "vote": float(r["vote"].mean()), "greedy": float(r["greedy"].mean()),
            "mean_sample": float(r["mean_sample"].mean()), "diff": float(d.mean()), "ci": _ci(draws),
            "vote_only": int(((r.vote == 1) & (r.greedy == 0)).sum()), "greedy_only": int(((r.vote == 0) & (r.greedy == 1)).sum())}


def diversity(df: pd.DataFrame) -> pd.DataFrame:
    greedy = df[df["T"] == 0].set_index(["model_id", "item_id"])["tokens"]
    rows = []
    for (m, t), g in df.groupby(["model_id", "T"]):
        div = [first_divergence(tok, greedy[(m, i)]) for i, tok in zip(g["item_id"], g["tokens"])] if t > 0 else []
        div = [x for x in div if x is not None]
        rows.append({"model_id": m, "T": t, "distinct": float(g.groupby("item_id")["text"].nunique().mean()),
                     "first_div_median": float(np.median(div)) if div else None,
                     "truncated": float(g["truncated"].mean()), "mean_tokens": float(g["output_tokens"].mean())})
    return pd.DataFrame(rows)


def seed_check(df: pd.DataFrame, models, n_perm: int = 1000, seed: int = 0) -> pd.DataFrame:
    """Are samples with the same seed independent across items? mlx-lm draws each step's random numbers from the
    seed and the step index only, and every item uses seeds base + rep, so seed s gives every item the same noise.
    Per (model, T), on items with free-form answers (math excluded: identical share is 0 there), compare the
    seed-to-seed spread of (a) the share identical to greedy and (b) macro accuracy with the spread expected if
    seeds were exchangeable within each item (seed labels permuted within item). Ratio > 1: correlated draws."""

    greedy = df[df["T"] == 0].set_index(["model_id", "item_id"])["text"]
    rng = np.random.default_rng(seed)
    rows = []
    for m in models:
        for t in sorted(x for x in df["T"].unique() if x > 0):
            s = df[(df.model_id == m) & (df["T"] == t)].copy()
            s["identical"] = [x == greedy[(m, i)] for i, x in zip(s["item_id"], s["text"])]
            free = s[s.category != "math"]
            row = {"model_id": m, "T": float(t)}
            for name, frame, stat in (
                    ("identical", free, lambda f, lab: f["identical"].groupby(lab).mean()),
                    ("accuracy", s, lambda f, lab: f["score"].groupby([lab, f["category"]]).mean().unstack().mean(axis=1))):
                obs = float(stat(frame, frame["seed"]).std())
                labels = frame["seed"].to_numpy()
                groups = [np.flatnonzero(frame["item_id"].to_numpy() == i) for i in frame["item_id"].unique()]
                null = []
                for _ in range(n_perm):
                    lab = labels.copy()
                    for gi in groups:
                        lab[gi] = rng.permutation(lab[gi])
                    null.append(float(stat(frame, pd.Series(lab, index=frame.index)).std()))
                null = np.array(null)
                row[f"{name}_sd"], row[f"{name}_null_sd"] = obs, float(null.mean())
                row[f"{name}_p"] = float((null >= obs).mean())
            row["identical_by_seed"] = [float(x) for x in free["identical"].groupby(free["seed"]).mean()]
            rows.append(row)
    return pd.DataFrame(rows)


def unreadable(df: pd.DataFrame, nonascii: float = NONASCII_LIMIT) -> pd.DataFrame:
    """Exploratory (added after the hand audit found degenerate text): signs that an answer stopped being readable.
    - limit: the answer ran to max_tokens without stopping;
    - no JSON: extraction answers from which no JSON object can be parsed (defined for extraction only; for math the
      'Final answer:' line is missing on ~10% of correct greedy answers too, so it does not measure readability);
    - non-ASCII: more than `nonascii` of the characters are non-ASCII. The prompts and gold answers are English, so
      this flags the multilingual fragments seen in degenerate text (a rough heuristic, not a grader)."""

    d = df.copy()
    d["non_ascii"] = d["text"].map(lambda t: sum(ord(c) > 127 for c in t) / max(len(t), 1) > nonascii)
    d["no_answer"] = np.where(d.category == "extraction", d["json_parsed"].map(lambda v: v is False), np.nan)
    rows = []
    for (m, t, c), g in d.groupby(["model_id", "T", "category"]):
        rows.append({"model_id": m, "T": float(t), "category": c, "n": len(g), "limit": float(g["truncated"].mean()),
                     "no_answer": float(g["no_answer"].mean()) if c == "extraction" else np.nan,
                     "non_ascii": float(g["non_ascii"].mean())})
    return pd.DataFrame(rows)


# --- verdicts -------------------------------------------------------------------------------------

def verdicts(acc, cfgs, ident, pres, sc, models) -> dict[str, tuple[str, str]]:
    idx = {c: k for k, c in enumerate(cfgs)}
    small, large = models
    ob = acc["overall_boot"]
    op = acc["overall_point"]
    out = {}

    cells = ident[ident.category == "all"]
    k = int(cells["inside"].sum())
    v = "passes" if k >= 7 else ("partly passes" if k >= 5 else "fails")
    out["sampler_check"] = (v, f"{k}/{len(cells)} cells inside the predicted interval")

    def delta(m, t):
        return op[idx[(m, t)]] - op[idx[(m, 0.0)]], ob[:, idx[(m, t)]] - ob[:, idx[(m, 0.0)]]

    flat = all(-0.05 <= _ci(delta(m, 0.3)[1])[0] and _ci(delta(m, 0.3)[1])[1] <= 0.05 for m in models)
    ds, dsb = delta(small, 1.3)
    dl, dlb = delta(large, 1.3)
    decline = _ci(dsb)[1] < 0
    steeper, steeper_b = (-ds) - (-dl), (-dsb) - (-dlb)
    steeper_ci = _ci(steeper_b)
    if steeper <= 0:
        v = "not supported"
    elif flat and decline and steeper_ci[0] > 0:
        v = "supported"
    else:
        v = "partly supported"
    d03 = "; ".join(f"{m} Δ(0.3) {delta(m, 0.3)[0]:+.3f} [{_ci(delta(m, 0.3)[1])[0]:+.3f}, {_ci(delta(m, 0.3)[1])[1]:+.3f}]"
                    for m in models)
    out["H3.3"] = (v, f"(i) {'yes' if flat else 'no'}: {d03}. (ii) {'yes' if decline else 'no'}: {small} Δ(1.3) {ds:+.3f} "
                      f"[{_ci(dsb)[0]:+.3f}, {_ci(dsb)[1]:+.3f}]; {large} {dl:+.3f} [{_ci(dlb)[0]:+.3f}, {_ci(dlb)[1]:+.3f}]. "
                      f"(iii) {'yes' if steeper_ci[0] > 0 else 'no'}: drop difference {steeper:+.3f} "
                      f"[{steeper_ci[0]:+.3f}, {steeper_ci[1]:+.3f}]")

    good = all(pres[m]["share"] >= 0.80 and pres[m]["ci"][0] >= 0.70 for m in models)
    half = all(pres[m]["share"] >= 0.50 for m in models)
    v = "supported" if good else ("partly supported" if half else "not supported")
    out["H3.4"] = (v, "; ".join(f"{m} {pres[m]['share']:.2f} [{pres[m]['ci'][0]:.2f}, {pres[m]['ci'][1]:.2f}] "
                                f"of {pres[m]['n_samples']} differing samples" for m in models))

    v = "supported" if sc["ci"][0] > 0 else ("partly supported" if sc["diff"] >= 0 else "not supported")
    out["H3.5"] = (v, f"vote {sc['vote']:.3f} vs greedy {sc['greedy']:.3f}: {sc['diff']:+.3f} "
                      f"[{sc['ci'][0]:+.3f}, {sc['ci'][1]:+.3f}] (n = {sc['n']})")
    return out


# --- charts ---------------------------------------------------------------------------------------

def accuracy_chart(acc, cfgs, models, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from lab.analysis.report import GRID, INK, INK2

    panels = [("overall (macro)", acc["overall_point"], acc["overall_boot"])]
    panels += [(c, acc["cat_point"][k], acc["cat_boot"][:, k]) for k, c in enumerate(acc["names"])]
    fig, axes = plt.subplots(1, len(panels), figsize=(12, 3.8), dpi=150, sharey=True)
    for ax, (name, point, boot) in zip(axes, panels):
        for m, color in zip(models, MODEL_COLORS):
            ks = [k for k, c in enumerate(cfgs) if c[0] == m]
            x = [cfgs[k][1] for k in ks]
            lo, hi = np.percentile(boot[:, ks], 2.5, axis=0), np.percentile(boot[:, ks], 97.5, axis=0)
            ax.fill_between(x, lo, hi, color=color, alpha=0.12, lw=0)
            ax.plot(x, point[ks], color=color, lw=2, marker="o", ms=5, label=m, zorder=3)
        ax.set_title(f"{name}" + (f" (n = {acc['n'][name]})" if name in acc["n"] else ""), color=INK, fontsize=10, loc="left")
        ax.set_xlabel("Temperature T", color=INK2, fontsize=9)
        ax.set_ylim(0, 1.03)
        _style(ax, INK2, GRID)
    axes[0].set_ylabel("Accuracy (mean over 5 samples)", color=INK2, fontsize=9)
    axes[-1].legend(frameon=False, fontsize=8, labelcolor=INK, loc="lower left")
    fig.suptitle("E3: accuracy vs temperature (T = 0 is greedy). Bands: 95% paired bootstrap CI over items.",
                 color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def _cat_order(ident: pd.DataFrame) -> list[str]:
    """Categories in the order used everywhere else (math, qa, extraction), then any others."""
    present = [c for c in ident.category.unique() if c != "all"]
    return [c for c in CAT_ORDER if c in present] + sorted(c for c in present if c not in CAT_ORDER)


def identical_chart(ident: pd.DataFrame, models, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from lab.analysis.report import GRID, INK, INK2

    cats = ["all", *_cat_order(ident)]
    fig, axes = plt.subplots(1, len(cats), figsize=(12, 3.8), dpi=150, sharey=True)
    for ax, c in zip(axes, cats):
        for m, color in zip(models, MODEL_COLORS):
            g = ident[(ident.model_id == m) & (ident.category == c)].sort_values("T")
            x = [0.0, *g["T"]]
            ax.fill_between(x, [1.0, *g["lo"]], [1.0, *g["hi"]], color=color, alpha=0.15, lw=0)
            ax.plot(x, [1.0, *g["expected"]], color=color, lw=1.5, ls="--", zorder=2)
            ax.scatter(g["T"], g["measured"], s=40, color=color, edgecolors="white", linewidths=1.5, zorder=3, label=m)
        ax.set_title(c, color=INK, fontsize=10, loc="left")
        ax.set_xlabel("Temperature T", color=INK2, fontsize=9)
        ax.set_ylim(-0.03, 1.03)
        _style(ax, INK2, GRID)
    axes[0].set_ylabel("Share of samples identical to greedy", color=INK2, fontsize=9)
    axes[-1].legend(frameon=False, fontsize=8, labelcolor=INK)
    fig.suptitle("H3.2: measured (dots) vs predicted from the greedy answer's probabilities (dashed, band = 95% interval)",
                 color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


# --- report ---------------------------------------------------------------------------------------

def audit_sample(df: pd.DataFrame, t: float, n: int, seed: int) -> pd.DataFrame:
    wrong = df[(df["T"] == t) & ~df["correct"]]
    return wrong.sample(min(n, len(wrong)), random_state=seed).sort_values(["model_id", "category", "item_id"])


def run_temperature(config_path: Path, out_root: Path | None = None) -> Path:
    cfg = yaml.safe_load(Path(config_path).read_text())
    out = (out_root or ROOT / "results" / "analysis") / cfg["analysis"]
    out.mkdir(parents=True, exist_ok=True)
    b = cfg.get("bootstrap", {"n": 10000, "seed": 0})
    models = cfg["models"]
    df, items = load_samples(cfg)
    pred = json.loads((RUNS / cfg["predict_run"] / "predictions.json").read_text())
    cfgs = configs(df, models)
    acc = accuracy(df, cfgs, b["n"], b["seed"])
    ident = identical(df, pred)
    pres = {m: preserved(df, m, 0.7, b["n"], b["seed"]) for m in models}
    sc = self_consistency(df, items, models[0], 0.7, b["n"], b["seed"])
    div = diversity(df)
    v = verdicts(acc, cfgs, ident, pres, sc, models)
    sch = seed_check(df, models, seed=b["seed"])
    accuracy_chart(acc, cfgs, models, out / "accuracy_vs_temperature.png")
    identical_chart(ident, models, out / "identical_vs_temperature.png")

    with (out / "audit_t1.3_wrong.md").open("w") as f:            # input for the hand audit, not part of the report
        for _, r in audit_sample(df, 1.3, cfg.get("audit_n", 16), b["seed"]).iterrows():
            f.write(f"## {r.model_id} T={r['T']} seed={r.seed} {r.item_id} score={r.score:.2f}\n\n{r.text}\n\n---\n\n")

    unr = unreadable(df)
    temps = sorted(df["T"].unique())
    hot = [t for t in temps if t > 0]
    L = [f"# E3 temperature report: {cfg['analysis']}", "", "*Generated by `lab analyze` from the stored runs below. Do not edit.*", "",
         f"- Runs: greedy `{cfg['greedy_run']}` (T = 0), sampling `{cfg['sampling_run']}` (T = "
         f"{', '.join(f'{t:g}' for t in hot)}; 5 seeds; top-p 1.0, top-k off), predictions `{cfg['predict_run']}` "
         "(written before the sampling run).",
         f"- Items: {', '.join(f'{c} {n}' for c, n in acc['n'].items())} (dev + test). Accuracy = macro mean over categories of "
         "the per-item mean over samples. CIs: paired, stratified bootstrap over items "
         f"({b['n']:,} draws, seed {b['seed']}).",
         "- What temperature does: the model's scores z for the next token are divided by T before softmax. T < 1 sharpens "
         "the distribution, T > 1 flattens it, and the weights never change. The report follows three consequences: "
         "(1) answers become random, (2) they drift away from the right answer, (3) at high T they stop being readable.", "",
         "## Hypotheses (rules written before the run, DESIGN.md §8 E3)", "",
         "| Hypothesis | Rule | Verdict | Evidence |", "|---|---|---|---|"]
    for h in ("H3.3", "H3.4", "H3.5"):
        L.append(f"| {h} | {RULES[h]} | **{v[h][0]}** | {v[h][1]} |")

    L += ["", "## 1. Randomness: how far samples move from the greedy answer", "",
          "| Model | T | Samples identical to greedy (QA + extraction) | Distinct outputs per item (of 5) | "
          "First divergence from greedy (median token) | Mean output tokens |", "|---|---|---|---|---|---|"]
    free = ident[ident.category.isin(["qa", "extraction"])]
    for r in div.sort_values(["model_id", "T"]).itertuples():
        fd = "–" if r.first_div_median is None or pd.isna(r.first_div_median) else f"{r.first_div_median:.0f}"
        dist = "1 (greedy)" if r.T == 0 else f"{r.distinct:.2f}"
        f = free[(free.model_id == r.model_id) & (free["T"] == r.T)]
        same = "1 (greedy)" if r.T == 0 else f"{f['measured'].mean():.2f}"
        L.append(f"| {r.model_id} | {r.T:g} | {same} | {dist} | {fd} | {r.mean_tokens:.0f} |")
    L += ["", "Math answers (~300 tokens) never repeat greedy at any T > 0: one different token among hundreds is enough."]

    L += ["", "## 2. Drifting from the right answer: accuracy vs temperature", "", "![accuracy](accuracy_vs_temperature.png)", "",
          "| Model | T | Overall (95% CI) | Δ vs greedy (95% CI) | " + " | ".join(acc["names"]) + " |",
          "|---|---|---|---|" + "---|" * len(acc["names"])]
    for k, (m, t) in enumerate(cfgs):
        g = cfgs.index((m, 0.0))
        lo, hi = _ci(acc["overall_boot"][:, k])
        d = acc["overall_point"][k] - acc["overall_point"][g]
        dlo, dhi = _ci(acc["overall_boot"][:, k] - acc["overall_boot"][:, g])
        delta = "reference" if t == 0 else f"**{d:+.3f}** ({dlo:+.3f} to {dhi:+.3f})"
        L.append(f"| {m} | {t:g} | **{acc['overall_point'][k]:.3f}** ({lo:.3f} to {hi:.3f}) | {delta} | " +
                 " | ".join(f"{acc['cat_point'][j][k]:.2f}" for j in range(len(acc["names"]))) + " |")

    L += ["", "### H3.4: different wording, same correctness (T = 0.7)", "",
          "| Model | Items with correct greedy | Samples ≠ greedy (all items) | Of those on correct-greedy items: still correct (95% CI) | Item pairs: differ but both correct |",
          "|---|---|---|---|---|"]
    for m in models:
        p = pres[m]
        L.append(f"| {m} | {p['greedy_correct_items']} | {p['differs_share']:.0%} | **{p['share']:.2f}** ({p['ci'][0]:.2f} to "
                 f"{p['ci'][1]:.2f}), {p['n_samples']} samples on {p['n_items']} items | {p['pair_share']:.0%} |")

    L += ["", f"### H3.5: self-consistency ({models[0]}, math, T = 0.7)", "",
          f"- Majority vote over 5 samples: **{sc['vote']:.3f}**; greedy: {sc['greedy']:.3f}; a single sample on average: "
          f"{sc['mean_sample']:.3f} (n = {sc['n']}).",
          f"- Items the vote gets right and greedy wrong: {sc['vote_only']}; the reverse: {sc['greedy_only']}."]

    L += ["", "## 3. Unreadable output (exploratory, added after the hand audit)", "",
          f"Share of samples that ran to the 1,024-token limit / contain no parseable JSON object (extraction only; – elsewhere) / are more than {NONASCII_LIMIT:.0%} non-ASCII characters (a rough sign of the multilingual "
          "fragments seen in degenerate text). Not a pre-registered test.", "",
          "| Model | Category | " + " | ".join(f"T = {t:g}" for t in temps) + " |", "|---|---|" + "---|" * len(temps)]
    for m in models:
        for c in [x for x in CAT_ORDER if x in set(unr.category)]:
            g = unr[(unr.model_id == m) & (unr.category == c)].sort_values("T")
            cell = lambda r: f"{r.limit:.0%} / {'–' if pd.isna(r.no_answer) else f'{r.no_answer:.0%}'} / {r.non_ascii:.0%}"
            L.append(f"| {m} | {c} | " + " | ".join(cell(r) for r in g.itertuples()) + " |")

    if cfg.get("audit_notes"):
        L += ["", "### Hand audit of T = 1.3 answers scored wrong", ""] + [f"- {n}" for n in cfg["audit_notes"]]

    L += ["", "## Validity checks", "",
          "### Check 1: does sampling follow the chain rule? (formerly H3.2, reclassified 2026-12-05)", "",
          "The chance that a sample repeats the greedy answer is Π_t p_T(greedy token t). That is true by definition; the "
          "check is whether mlx-lm's sampler, our recomputed probabilities and the run design satisfy its assumptions "
          "(sampler draws softmax(z/T) and nothing else; generation-time logits equal the recomputed ones; same text = same "
          "tokens; independent draws).", "",
          f"- Rule (written before the run): {SAMPLER_CHECK}.",
          f"- Result: **{v['sampler_check'][0]}** ({v['sampler_check'][1]}). Measured repeats exceed the prediction in nearly "
          "every cell. Check 2 shows why: the draws were not independent (DESIGN.md §8 E3 has the full diagnosis; the other "
          "assumptions were confirmed directly).", "",
          "![identical](identical_vs_temperature.png)", "",
          "| Model | Category | " + " | ".join(f"T = {t:g}" for t in hot) + " |",
          "|---|---|" + "---|" * len(hot)]
    for m in models:
        for c in ["all", *_cat_order(ident)]:
            g = ident[(ident.model_id == m) & (ident.category == c)].sort_values("T")
            L.append(f"| {m} | {c} | " + " | ".join(
                f"{'**' if r.inside else ''}{r.measured:.3f}{'**' if r.inside else ''} (pred {r.expected:.3f}, {r.lo:.3f}–{r.hi:.3f})"
                for r in g.itertuples()) + " |")
    L += ["", "Bold: inside the predicted interval."]

    L += ["", "### Check 2: are the 5 seeds independent across items?", "",
          "mlx-lm draws each step's random numbers from the seed and the step index only, and this run gave every item seeds "
          "1234–1238 (`seed_scheme: shared`), so a given seed applies the same noise to every item. Below: seed-to-seed "
          "standard deviation of each statistic, measured vs expected under independence (seed labels permuted within each "
          "item, 1,000 times; p = share of permutations at least as spread). Identical share excludes math. Runs from now on "
          "use `seed_scheme: per_prompt` (a separate seed per item and repetition).", "",
          "| Model | T | Identical share by seed | SD identical: measured / independent (p) | SD macro accuracy: measured / independent (p) |",
          "|---|---|---|---|---|"]
    for r in sch.itertuples():
        L.append(f"| {r.model_id} | {r.T:g} | {' '.join(f'{x:.2f}' for x in r.identical_by_seed)} | "
                 f"{r.identical_sd:.3f} / {r.identical_null_sd:.3f} ({r.identical_p:.3f}) | "
                 f"{r.accuracy_sd:.3f} / {r.accuracy_null_sd:.3f} ({r.accuracy_p:.3f}) |")
    flagged = [f"{r.model_id} at T = {r.T:g}" for r in sch.itertuples() if r.accuracy_p < 0.05]
    L += ["", "Macro accuracy spreads between seeds no more than independent draws would" +
          (f", except {', '.join(flagged)} (p < 0.05): CIs involving those cells are somewhat too narrow." if flagged else ".")]

    (out / "report.md").write_text("\n".join(L) + "\n")
    summary = {"verdicts": {h: x[0] for h, x in v.items() if h.startswith("H")},
               "checks": {"sampler_chain_rule": v["sampler_check"][0]}, "unreadable": unr.to_dict(orient="records"),
               "overall": {f"{m}@{t:g}": float(acc["overall_point"][k]) for k, (m, t) in enumerate(cfgs)},
               "identical": ident.to_dict(orient="records"), "seed_check": sch.to_dict(orient="records"), "preserved": pres, "self_consistency": sc}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    return out
