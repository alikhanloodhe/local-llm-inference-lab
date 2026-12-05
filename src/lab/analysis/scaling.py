"""E1 scaling analysis: accuracy vs size and cost, with paired, stratified bootstrap CIs (DESIGN.md §8 E1).

Inputs are two stored runs named in configs/analysis/e1.yaml: a speed run (memory, decode speed) and a
test-split eval run (per-item scores). `lab analyze` writes results/analysis/<name>/report.md, three
charts and summary.json from those files only, so the report is never edited by hand.

Paired, stratified bootstrap (agreed 2026-12-03):
- one draw = for every category, its items drawn with replacement, keeping the category's size;
- every model is scored on the SAME draw (paired), and every quantity (category scores, macro overall,
  step gains, gain per doubling, ...) is computed on that draw;
- the 95% CI of a quantity is the 2.5th-97.5th percentile of its values over all draws.
The bootstrap covers only the uncertainty from which items were sampled: not prompts, not other benchmarks.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from lab.core.config import ROOT

RUNS = ROOT / "results" / "runs"
CATEGORY_ORDER = ["math", "qa", "extraction", "summarization", "grounded", "instruction"]
SATURATION_THRESHOLD = 0.05                 # H1.3d
CEILING = 0.9           # exploratory: a category is "at the ceiling" if the second-largest model scores >= this
WIN_MARGIN = 0.05       # exploratory: an item counts as a win if one model's item score is higher by more than this

RULES = {   # short form; the full rules are in DESIGN.md §8 E1
    "H1.3a": "overall (macro) accuracy rises at every size step; supported if every step's paired 95% CI > 0",
    "H1.3b": "gain per doubling of parameters is smaller for 7B→14B than for 0.5B→1.5B; "
             "supported if the paired 95% CI of (early − late) > 0",
    "H1.3c": "QA has the largest 0.5B→14B gain of the six categories; supported if largest and its CI > 0",
    "H1.3d": "extraction gains < 0.05 from 7B→14B; supported if the upper end of the paired 95% CI < 0.05",
}


# --- loading -------------------------------------------------------------------------------------

def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]


def load_config(path: Path) -> dict[str, Any]:
    return yaml.safe_load(Path(path).read_text())


def load_scores(eval_dir: Path) -> pd.DataFrame:
    """One row per (model, item) from scores.jsonl. Refuses repeated scores for the same pair."""

    df = pd.DataFrame(_read_jsonl(eval_dir / "scores.jsonl"))
    dup = df.duplicated(["model_id", "item_id"])
    if dup.any():
        raise ValueError(f"{int(dup.sum())} repeated (model, item) scores in {eval_dir.name}; expected one pass")
    return df


def containment_rescore(scores: pd.DataFrame, texts: dict[str, str], items: dict[str, dict]) -> pd.DataFrame:
    """Sensitivity variant: grounded ANSWERABLE items scored by gold containment (whole tokens, as in QA)
    instead of token F1; an abstention on an answerable item still scores 0. Unanswerable items unchanged."""

    from lab.evaluation.abstention import abstained
    from lab.evaluation.exact_match import contains_answer

    out = scores.copy()
    mask = (out["category"] == "grounded") & (out["answerable"] == True)  # noqa: E712 (column may hold None)
    for i in out.index[mask]:
        text = texts[out.at[i, "record_id"]]
        golds = items[out.at[i, "item_id"]]["gold"]["answers"]
        out.at[i, "score"] = 0.0 if abstained(text) else contains_answer(text, golds)
    return out


def score_matrix(scores: pd.DataFrame, models: list[str], exclude: list[str] = ()) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """(S, categories, item_ids): S[item, model] in [0, 1], items ordered by category."""

    df = scores[~scores["item_id"].isin(list(exclude))]
    wide = df.pivot(index="item_id", columns="model_id", values="score")
    missing = [m for m in models if m not in wide.columns]
    if missing:
        raise ValueError(f"models without scores: {missing}")
    wide = wide[models]
    if wide.isna().any().any():
        raise ValueError("some models lack scores for some items: the comparison would not be paired")
    cats = df.drop_duplicates("item_id").set_index("item_id")["category"].reindex(wide.index)
    order = np.argsort([CATEGORY_ORDER.index(c) for c in cats], kind="stable")
    return wide.to_numpy(dtype=float)[order], cats.to_numpy()[order], list(wide.index[order])


# --- bootstrap -----------------------------------------------------------------------------------

def categories_in(cats: np.ndarray) -> list[str]:
    return [c for c in CATEGORY_ORDER if c in set(cats)]


def stratified_draws(cats: np.ndarray, n_boot: int, seed: int) -> dict[str, np.ndarray]:
    """For each category: an (n_boot, n_c) array of row indices into S, drawn with replacement
    from that category's rows only, so every draw keeps every category's size."""

    rng = np.random.default_rng(seed)
    draws = {}
    for c in categories_in(cats):
        rows = np.flatnonzero(cats == c)
        draws[c] = rows[rng.integers(0, len(rows), size=(n_boot, len(rows)))]
    return draws


def category_scores(S: np.ndarray, cats: np.ndarray, draws: dict[str, np.ndarray] | None = None) -> np.ndarray:
    """Point: (n_cat, n_models). With draws: (n_boot, n_cat, n_models), all models on the same draw."""

    names = categories_in(cats)
    if draws is None:
        return np.stack([S[cats == c].mean(axis=0) for c in names])
    return np.stack([S[draws[c]].mean(axis=1) for c in names], axis=1)


def quantities(cat: np.ndarray, names: list[str], params: np.ndarray) -> dict[str, np.ndarray]:
    """Every reported quantity from category scores with shape (..., n_cat, n_models): works the same
    on the point estimate and on all bootstrap draws at once."""

    overall = cat.mean(axis=-2)                              # macro average over categories
    doublings = np.log2(params[1:] / params[:-1])            # real parameter counts (D2, 2026-12-03)
    q: dict[str, np.ndarray] = {"overall": overall}
    steps = overall[..., 1:] - overall[..., :-1]
    q["step"] = steps
    q["per_doubling"] = steps / doublings
    q["early_minus_late"] = q["per_doubling"][..., 0] - q["per_doubling"][..., -1]
    q["category"] = cat
    q["category_gain_total"] = cat[..., :, -1] - cat[..., :, 0]          # smallest -> largest
    q["category_gain_last"] = cat[..., :, -1] - cat[..., :, -2]          # second largest -> largest
    return q


def ci(boot: np.ndarray, level: float = 0.95) -> tuple[np.ndarray, np.ndarray]:
    a = (1 - level) / 2 * 100
    return np.percentile(boot, a, axis=0), np.percentile(boot, 100 - a, axis=0)


@dataclass
class Analysis:
    models: list[str]
    names: list[str]                 # categories present
    n_items: dict[str, int]
    params: np.ndarray
    point: dict[str, np.ndarray]
    lo: dict[str, np.ndarray]
    hi: dict[str, np.ndarray]


def analyze(S: np.ndarray, cats: np.ndarray, models: list[str], params: np.ndarray, n_boot: int, seed: int) -> Analysis:
    names = categories_in(cats)
    point = quantities(category_scores(S, cats), names, params)
    boot = quantities(category_scores(S, cats, stratified_draws(cats, n_boot, seed)), names, params)
    lo, hi = {}, {}
    for k, v in boot.items():
        lo[k], hi[k] = ci(v)
    return Analysis(models, names, {c: int((cats == c).sum()) for c in names}, params, point, lo, hi)


# --- verdicts (rules in DESIGN.md §8 E1) ---------------------------------------------------------

def _short(model_id: str) -> str:
    return model_id.replace("qwen", "").replace("-q4", "").upper()


def verdicts(a: Analysis) -> dict[str, tuple[str, str]]:
    m = [_short(x) for x in a.models]
    out = {}

    steps, lo = a.point["step"], a.lo["step"]
    if (lo > 0).all():
        v = "supported"
    elif (steps > 0).all():
        v = "partly supported"
    else:
        v = "not supported"
    out["H1.3a"] = (v, ", ".join(f"{m[i]}→{m[i + 1]} {steps[i]:+.3f} [{lo[i]:+.3f}, {a.hi['step'][i]:+.3f}]"
                                 for i in range(len(steps))))

    pd_, d, dlo, dhi = a.point["per_doubling"], a.point["early_minus_late"], a.lo["early_minus_late"], a.hi["early_minus_late"]
    v = "supported" if dlo > 0 else ("partly supported" if d > 0 else "not supported")
    out["H1.3b"] = (v, f"per doubling: {m[0]}→{m[1]} {pd_[0]:+.3f}, {m[-2]}→{m[-1]} {pd_[-1]:+.3f}; "
                       f"early − late {d:+.3f} [{dlo:+.3f}, {dhi:+.3f}]")

    gains = a.point["category_gain_total"]
    rank = list(np.argsort(-gains, kind="stable"))
    qa = a.names.index("qa")
    qa_rank, qa_lo = rank.index(qa) + 1, a.lo["category_gain_total"][qa]
    if qa_rank == 1 and qa_lo > 0:
        v = "supported"
    elif qa_rank == 2 or (qa_rank == 1 and qa_lo <= 0):
        v = "partly supported"
    else:
        v = "not supported"
    out["H1.3c"] = (v, f"QA ranks #{qa_rank} of {len(gains)}; " + ", ".join(
        f"{a.names[i]} {gains[i]:+.2f}" for i in rank))

    ex = a.names.index("extraction")
    g, glo, ghi = a.point["category_gain_last"][ex], a.lo["category_gain_last"][ex], a.hi["category_gain_last"][ex]
    if ghi < SATURATION_THRESHOLD:
        v = "supported"
    elif g < SATURATION_THRESHOLD:
        v = "partly supported"
    else:
        v = "not supported"
    out["H1.3d"] = (v, f"extraction {m[-2]}→{m[-1]} {g:+.3f} [{glo:+.3f}, {ghi:+.3f}] (threshold {SATURATION_THRESHOLD})")
    return out


# --- exploratory: can the benchmark separate the two largest models? (added 2026-12-04) ----------

def disagreements(S: np.ndarray, cats: np.ndarray) -> list[dict[str, Any]]:
    """Per category, for the two largest models (last two columns): items only the largest wins, items only
    the second-largest wins, and items every model gets right or wrong (no information for a comparison)."""

    rows = []
    for c in categories_in(cats):
        x = S[cats == c]
        d = x[:, -1] - x[:, -2]
        rows.append({"category": c, "n": len(x), "second_score": float(x[:, -2].mean()),
                     "largest_wins": int((d > WIN_MARGIN).sum()), "second_wins": int((d < -WIN_MARGIN).sum()),
                     "all_right": int((x >= 0.999).all(axis=1).sum()), "all_wrong": int((x <= 0.001).all(axis=1).sum())})
    return rows


def headroom_categories(a: Analysis) -> list[str]:
    """Categories where the second-largest model is below CEILING, so the largest one has room to gain."""

    return [c for k, c in enumerate(a.names) if a.point["category"][k][-2] < CEILING]


# --- cost side (speed run) -----------------------------------------------------------------------

def load_costs(speed_dir: Path, models: list[str]) -> pd.DataFrame:
    """Parameters (config.json counts, from predictions.json), resident memory and decode speed per model."""

    from lab.analysis.report import model_stats

    records = pd.DataFrame(_read_jsonl(speed_dir / "records.jsonl"))
    loads = pd.DataFrame(_read_jsonl(speed_dir / "loads.jsonl"))
    pred = json.loads((speed_dir / "predictions.json").read_text())
    stats = model_stats(records, loads).set_index("model_id")
    missing = [m for m in models if m not in stats.index]
    if missing:
        raise ValueError(f"speed run {speed_dir.name} has no measurements for {missing}")
    rows = []
    for mid in models:
        s = stats.loc[mid]
        rows.append({"model_id": mid, "params": pred["models"][mid]["params"]["total"],
                     "memory_gb": s["resident_bytes"] / 1e9, "decode_tps": s["decode_tps"],
                     "ms_per_token": 1e3 / s["decode_tps"]})
    return pd.DataFrame(rows).set_index("model_id")


# --- charts --------------------------------------------------------------------------------------

def _style(ax, INK2: str, GRID: str) -> None:
    ax.grid(True, which="major", axis="y", color=GRID, lw=0.8)
    ax.minorticks_off()
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8.5)


def overall_chart(a: Analysis, x: np.ndarray, xlabel: str, title: str, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from lab.analysis.report import GRID, INK, INK2, SERIES

    color = SERIES["measured"]
    y, lo, hi = a.point["overall"], a.lo["overall"], a.hi["overall"]
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=150)
    ax.plot(x, y, color=color, lw=2, zorder=2)
    ax.vlines(x, lo, hi, color=color, lw=2, alpha=0.45, zorder=1)
    ax.scatter(x, y, s=64, color=color, edgecolors="white", linewidths=2, zorder=3)
    for xi, yi, mid in zip(x, y, a.models):
        ax.annotate(f"{_short(mid)}  {yi:.2f}", (xi, yi), xytext=(8, -12), textcoords="offset points",
                    fontsize=8.5, color=INK)
    ax.set_xscale("log")
    ax.set_xticks(x, [f"{v:.2g}" if v < 10 else f"{v:.0f}" for v in x])   # one tick per model, at its value
    ax.set_ylim(0, 1)
    ax.set_xlabel(xlabel, color=INK2, fontsize=9)
    ax.set_ylabel("Overall accuracy (macro mean of 6 categories)", color=INK2, fontsize=9)
    ax.set_title(title, color=INK, fontsize=11, loc="left", pad=22)
    ax.text(0, 1.02, "Bars: 95% paired bootstrap CI over test items", transform=ax.transAxes, fontsize=8,
            color=INK2, va="bottom")
    _style(ax, INK2, GRID)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def category_chart(a: Analysis, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from lab.analysis.report import GRID, INK, INK2, SERIES

    color = SERIES["measured"]
    x = a.params / 1e9
    ncol = 3
    nrow = int(np.ceil(len(a.names) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(9.6, 3.0 * nrow), dpi=150, sharex=True, sharey=True)
    for k, ax in enumerate(np.ravel(axes)):
        if k >= len(a.names):
            ax.set_visible(False)
            continue
        y, lo, hi = a.point["category"][k], a.lo["category"][k], a.hi["category"][k]
        ax.plot(x, y, color=color, lw=2, zorder=2)
        ax.vlines(x, lo, hi, color=color, lw=2, alpha=0.45, zorder=1)
        ax.scatter(x, y, s=36, color=color, edgecolors="white", linewidths=1.5, zorder=3)
        ax.set_title(f"{a.names[k]}  (n={a.n_items[a.names[k]]})", color=INK, fontsize=9.5, loc="left")
        ax.set_xscale("log")
        ax.set_xticks(x, [_short(mid) for mid in a.models])
        ax.set_ylim(0, 1.02)
        _style(ax, INK2, GRID)
    fig.supxlabel("Model size (log scale of real parameter count)", color=INK2, fontsize=9)
    fig.supylabel("Score (category primary metric)", color=INK2, fontsize=9)
    fig.suptitle("Accuracy vs size, per category (bars: 95% paired bootstrap CI)", color=INK, fontsize=11,
                 x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


# --- report --------------------------------------------------------------------------------------

def _f(v: float, lo: float, hi: float, d: int = 2, sign: bool = False) -> str:
    s = "+" if sign else ""
    return f"**{v:{s}.{d}f}** ({lo:{s}.{d}f} to {hi:{s}.{d}f})"


def run_analysis(config_path: Path, out_root: Path | None = None) -> Path:
    cfg = load_config(config_path)
    models = cfg["models"]
    n_boot, seed = cfg["bootstrap"]["n"], cfg["bootstrap"]["seed"]
    speed_dir, eval_dir = RUNS / cfg["speed_run"], RUNS / cfg["eval_run"]
    out = (out_root or ROOT / "results" / "analysis") / cfg["analysis"]
    out.mkdir(parents=True, exist_ok=True)

    costs = load_costs(speed_dir, models)
    params = costs["params"].to_numpy(dtype=float)
    if not (np.diff(params) > 0).all():
        raise ValueError("models must be listed in ascending size")

    scores = load_scores(eval_dir)
    sens = cfg.get("sensitivity", {})
    variants = {"primary": (scores, [])}
    if sens.get("exclude_items"):
        variants["without flawed items"] = (scores, sens["exclude_items"])
    if sens.get("grounded_answerable_metric") == "containment":
        from lab.evaluation.datasets import load_items
        from lab.evaluation.scoring import _manifest_of

        manifest, split = _manifest_of(eval_dir)
        items = {it["id"]: it for it in load_items(manifest, split)}
        texts = {r["record_id"]: r["text"] for r in _read_jsonl(eval_dir / "records.jsonl")}
        variants["grounded by containment"] = (containment_rescore(scores, texts, items), [])

    results, matrices = {}, {}
    for name, (df, exclude) in variants.items():
        S, cats, _ = score_matrix(df, models, exclude)
        a = analyze(S, cats, models, params, n_boot, seed)
        results[name] = (a, verdicts(a))
        matrices[name] = (S, cats)
    a, v = results["primary"]

    S, cats = matrices["primary"]
    keep = headroom_categories(a)
    mask = np.isin(cats, keep)
    explore = {"disagreements": disagreements(S, cats), "headroom_categories": keep,
               "headroom": analyze(S[mask], cats[mask], models, params, n_boot, seed) if keep else None}

    overall_chart(a, costs["memory_gb"].to_numpy(), "Resident memory at the last token (GB, log)",
                  "Accuracy vs memory, Qwen2.5 4-bit", out / "accuracy_vs_memory.png")
    overall_chart(a, costs["ms_per_token"].to_numpy(), "Decode time per token (ms, log)",
                  "Accuracy vs decode time per token, Qwen2.5 4-bit", out / "accuracy_vs_latency.png")
    category_chart(a, out / "category_panels.png")

    report = render_report(cfg, a, v, results, costs, n_boot, seed, explore)
    (out / "report.md").write_text(report)
    (out / "summary.json").write_text(json.dumps(summary(results, costs), indent=2))
    return out


def summary(results: dict, costs: pd.DataFrame) -> dict[str, Any]:
    def tolist(x):
        return np.asarray(x).tolist()

    return {
        "costs": costs.reset_index().to_dict("records"),
        "variants": {name: {"verdicts": {h: list(vd) for h, vd in v.items()},
                            "categories": a.names, "n_items": a.n_items,
                            "point": {k: tolist(x) for k, x in a.point.items()},
                            "ci_low": {k: tolist(x) for k, x in a.lo.items()},
                            "ci_high": {k: tolist(x) for k, x in a.hi.items()}}
                     for name, (a, v) in results.items()},
    }


def render_report(cfg, a: Analysis, v, results, costs: pd.DataFrame, n_boot: int, seed: int,
                  explore: dict[str, Any] | None = None) -> str:
    m = [_short(x) for x in a.models]
    L = [f"# E1 scaling report: {cfg['analysis']}", "",
         "*Generated by `lab analyze` from the stored runs below. Do not edit.*", "",
         f"- Accuracy: run `{cfg['eval_run']}` (test split, {sum(a.n_items.values())} items, greedy). "
         f"Cost: run `{cfg['speed_run']}` (resident memory, decode speed).",
         f"- CIs: paired, stratified bootstrap over items ({n_boot:,} draws, seed {seed}); every model and every "
         "quantity on the same draws. 'Overall' = mean of the six category scores.",
         "- Models: Qwen2.5-Instruct, MLX 4-bit (group 64). Sizes use real parameter counts from config.json.", "",
         "## Hypotheses (rules pre-registered in DESIGN.md §8 E1)", "",
         "| Hypothesis | Rule | Verdict | Evidence (point [95% CI]) |", "|---|---|---|---|"]
    for h, (verdict, detail) in v.items():
        L.append(f"| {h} | {RULES[h]} | **{verdict}** | {detail} |")

    if len(results) > 1:
        names = list(results)
        L += ["", "## Sensitivity (added after the test audit; the primary verdicts above are unchanged)", "",
              "- *without flawed items*: drops " + ", ".join(f"`{i}`" for i in cfg["sensitivity"].get("exclude_items", []))
              + " (impossible or borderline word counts within 1024 tokens; QA item that credits echoing the question).",
              "- *grounded by containment*: answerable grounded items scored by gold containment instead of token F1, "
              "so full-sentence answers are not penalized.", "",
              "| Hypothesis | " + " | ".join(names) + " | Verdict changes? |", "|---|" + "---|" * (len(names) + 1)]
        for h in v:
            vs = [results[n][1][h][0] for n in names]
            L.append(f"| {h} | " + " | ".join(vs) + f" | {'**yes**' if len(set(vs)) > 1 else 'no'} |")
        L += ["", "| Variant | Overall: " + " | ".join(m) + " |", "|---|" + "---|" * len(m)]
        for n in names:
            L.append(f"| {n} | " + " | ".join(f"{x:.3f}" for x in results[n][0].point["overall"]) + " |")

    L += ["", "## Accuracy by size", "", "![accuracy vs memory](accuracy_vs_memory.png)", "",
          "| Model | " + " | ".join(f"{c} (n={a.n_items[c]})" for c in a.names) + " | **Overall** |",
          "|---|" + "---|" * (len(a.names) + 1)]
    for j, mid in enumerate(a.models):
        cells = [f"{a.point['category'][k][j]:.2f} ({a.lo['category'][k][j]:.2f}–{a.hi['category'][k][j]:.2f})"
                 for k in range(len(a.names))]
        L.append(f"| {m[j]} | " + " | ".join(cells) + f" | {_f(a.point['overall'][j], a.lo['overall'][j], a.hi['overall'][j])} |")

    L += ["", "![category panels](category_panels.png)", "",
          "| Category | Gain " + f"{m[0]}→{m[-1]}" + " (95% CI) | Gain " + f"{m[-2]}→{m[-1]}" + " (95% CI) |", "|---|---|---|"]
    for k, c in enumerate(a.names):
        L.append(f"| {c} | {_f(a.point['category_gain_total'][k], a.lo['category_gain_total'][k], a.hi['category_gain_total'][k], sign=True)} "
                 f"| {_f(a.point['category_gain_last'][k], a.lo['category_gain_last'][k], a.hi['category_gain_last'][k], sign=True)} |")

    L += ["", "## Is the bigger model worth it? Accuracy vs cost", "", "![accuracy vs latency](accuracy_vs_latency.png)", "",
          "| Model | Parameters (B) | Resident memory (GB) | Decode (tok/s) | ms / token | Overall (95% CI) |",
          "|---|---|---|---|---|---|"]
    for j, mid in enumerate(a.models):
        c = costs.loc[mid]
        L.append(f"| {m[j]} | {c['params'] / 1e9:.2f} | {c['memory_gb']:.2f} | {c['decode_tps']:.1f} | {c['ms_per_token']:.1f} "
                 f"| {_f(a.point['overall'][j], a.lo['overall'][j], a.hi['overall'][j])} |")
    L += ["", "| Step | Doublings | Δ overall (paired 95% CI) | Δ per doubling | + GB | + ms/token | Δ overall per GB | Δ overall per ms/token |",
          "|---|---|---|---|---|---|---|---|"]
    mem, ms = costs["memory_gb"].to_numpy(), costs["ms_per_token"].to_numpy()
    for i in range(len(m) - 1):
        dgb, dms = mem[i + 1] - mem[i], ms[i + 1] - ms[i]
        st = a.point["step"][i]
        L.append(f"| {m[i]}→{m[i + 1]} | {np.log2(a.params[i + 1] / a.params[i]):.2f} "
                 f"| {_f(st, a.lo['step'][i], a.hi['step'][i], d=3, sign=True)} | {a.point['per_doubling'][i]:+.3f} "
                 f"| {dgb:+.2f} | {dms:+.1f} | {st / dgb:+.3f} | {st / dms:+.4f} |")

    if explore:
        big, second = m[-1], m[-2]
        L += ["", f"## Exploratory: can this benchmark separate {second} from {big}? (added after the analysis, not pre-registered)", "",
              f"An item can only separate two models if one gets it right and the other does not. Items every model gets right "
              f"(too easy) or wrong (too hard) carry no information, and a category where {second} is already near 1.0 leaves "
              f"{big} no room to gain (a ceiling effect). A win = item score higher by more than {WIN_MARGIN}.", "",
              f"| Category | n | {second} score | Only {big} wins | Only {second} wins | All {len(m)} right | All {len(m)} wrong |",
              "|---|---|---|---|---|---|---|"]
        for r in explore["disagreements"]:
            flag = " (ceiling)" if r["second_score"] >= CEILING else ""
            L.append(f"| {r['category']} | {r['n']} | {r['second_score']:.2f}{flag} | {r['largest_wins']} | {r['second_wins']} "
                     f"| {r['all_right']} | {r['all_wrong']} |")
        h = explore["headroom"]
        if h is not None:
            keep = explore["headroom_categories"]
            L += ["", f"Restricted to the categories where {second} scores below {CEILING} ({', '.join(keep)}; "
                      f"{sum(h.n_items.values())} items), the {second}→{big} step is "
                      f"{_f(h.point['step'][-1], h.lo['step'][-1], h.hi['step'][-1], d=3, sign=True)} (paired 95% CI). "
                      "The categories were chosen after seeing the scores, so this is exploratory.",
                  "", f"Reading: the result is *no evidence of a gain* on this item mix, not *evidence of no gain*. "
                      f"Ceiling categories cannot show a {big} advantage, and with 22–30 items per category only differences of "
                      "roughly ±0.15 are detectable. A harder item set would be needed to settle the question."]

    L += ["", "## Notes and limitations", "",
          "- The CIs cover only the uncertainty from which test items were sampled (22–30 per category). They do not cover "
          "other prompt wordings, other benchmarks, or other decoding settings.",
          "- Scores are for comparing configurations within this study; the subsets are too small to compare with published leaderboards.",
          "- All sizes are Instruct models (same post-training recipe), so 'size' includes how well post-training worked at each size.",
          "- GSM8K and TriviaQA may be in the training data (contamination); the synthetic extraction set cannot be.",
          "- Summarization uses ROUGE-L, which measures wording overlap, not faithfulness; it barely separates the sizes.",
          "- Grounded 'hallucinations' of 3B–14B all come from two SQuAD 2.0 false-premise questions (accepting a wrong premise).",
          "- Memory and speed come from a separate benchmark run (583-token prompts, 256 output tokens), not from the eval run.",
          "- Δ per GB and per ms/token are point estimates; their uncertainty is dominated by the accuracy CI in the same row.",
          "- Ceiling effects: math and extraction are near 1.0 for the larger models, so they cannot separate them and they dilute "
          "the overall difference between the largest sizes (see the exploratory section)."]
    return "\n".join(L) + "\n"
