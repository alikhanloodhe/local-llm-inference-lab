"""E4 report (M4 Task 3, DESIGN.md §8 E4): does cutting off unlikely tokens stop high temperature from derailing 1.5B?

`lab analyze configs/analysis/e4.yaml`. Settings: greedy (E3 greedy run), untruncated T = 1.3 (E3 sampling run),
and T = 1.3 with top-p 0.5 / 0.9, top-k 10 / 40 (E4 run). Every sample is scored with the frozen M2 graders.
- accuracy: macro mean over categories of the per-item mean over samples; paired, stratified bootstrap CIs;
- unreadable: the sample hit max_tokens or is more than 5% non-ASCII characters (E3's heuristic, checked by hand);
- H4.3 compares the measured unreadable order with Part A's predicted risk (`lab e4-predict`).
Rules: DESIGN.md §8 E4, written before the run.
"""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from lab.analysis import temperature as TA
from lab.analysis.scaling import RUNS, _read_jsonl, _style
from lab.core.config import ROOT

GREEDY, UNTRUNC = "greedy", "T1.3"
TIE = 0.03                      # H4.3: unreadable shares within 3 points count as tied
RULES = {
    "H4.1": "top-p 0.9 at T = 1.3: (i) CI of acc − acc(untruncated T = 1.3) above 0; (ii) acc − acc(greedy) ≥ −0.05 "
            "with CI lower end ≥ −0.10; (iii) unreadable share on math ≤ 5%. Supported if all three; partly if (i) "
            "holds but (ii) or (iii) fails; not supported if (i) fails",
    "H4.2": "(i) CI of acc(top-p 0.9) − acc(top-k 40) above 0; (ii) unreadable share on math ≥ 10 points higher for "
            "top-k 40 than top-p 0.9. Supported if both; partly if the accuracy difference > 0 but a condition fails; "
            "not supported if ≤ 0",
    "H4.3": "across the 5 T = 1.3 settings, unreadable share (all items) ordered as Part A's predicted risk: a pair "
            "violates if the higher-risk setting is more than 3 points less unreadable. Supported with 0 violations, "
            "partly with 1, not supported with ≥ 2",
}
SETTING_COLORS = {GREEDY: "#7a7a7a", UNTRUNC: "#c4501a", "T1.3 top-k 40": "#f47230", "T1.3 top-k 10": "#f7a072",
                  "T1.3 top-p 0.9": "#257de0", "T1.3 top-p 0.5": "#8fb8ee"}


def setting_name(r: dict[str, Any]) -> str:
    if r["temperature"] == 0:
        return GREEDY
    name = f"T{r['temperature']:g}"
    if 0 < r.get("top_p", 1.0) < 1.0:
        name += f" top-p {r['top_p']:g}"
    if r.get("top_k", 0) > 0:
        name += f" top-k {r['top_k']}"
    return name


def load(cfg: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, dict]]:
    from lab.evaluation.datasets import load_items
    from lab.evaluation.scoring import score_item

    items = {it["id"]: it for it in load_items(ROOT / cfg["manifest"], "all", cfg["categories"])}
    rows = []
    sources = [(cfg["greedy_run"], {GREEDY}), (cfg["reference_run"], {UNTRUNC}), (cfg["sampling_run"], None)]
    for run, keep in sources:
        for r in _read_jsonl(RUNS / run / "records.jsonl"):
            if r["is_warmup"] or r["model_id"] != cfg["model"] or r["prompt_id"] not in items:
                continue
            name = setting_name(r)
            if keep is not None and name not in keep:
                continue
            item = items[r["prompt_id"]]
            text = r["text"]
            rows.append({"setting": name, "seed": r["seed"], "item_id": item["id"], "category": item["category"],
                         "text": text, "score": float(score_item(item, text)["score"]),
                         "truncated": r["finish_reason"] == "length", "output_tokens": r["output_tokens"],
                         "non_ascii": sum(ord(c) > 127 for c in text) / max(len(text), 1) > TA.NONASCII_LIMIT})
    df = pd.DataFrame(rows)
    df["unreadable"] = df["truncated"] | df["non_ascii"]
    df["correct"] = df["score"] >= TA.CORRECT
    return df, items


def unreadable_table(df: pd.DataFrame, settings: list[str]) -> pd.DataFrame:
    rows = []
    for s in settings:
        g = df[df.setting == s]
        rows.append({"setting": s, "all": float(g["unreadable"].mean()),
                     **{c: float(g[g.category == c]["unreadable"].mean()) for c in TA.CAT_ORDER if c in set(g.category)},
                     "truncated": float(g["truncated"].mean()), "non_ascii": float(g["non_ascii"].mean()),
                     "mean_tokens": float(g["output_tokens"].mean()), "n": len(g)})
    return pd.DataFrame(rows).set_index("setting")


def order_violations(risk: dict[str, float], unread: dict[str, float], tie: float = TIE) -> list[tuple[str, str]]:
    """Pairs (a, b) where a has the higher predicted risk but is more than `tie` less unreadable than b."""
    out = []
    for a, b in combinations(risk, 2):
        hi, lo = (a, b) if risk[a] > risk[b] else (b, a)
        if unread[hi] < unread[lo] - tie:
            out.append((hi, lo))
    return out


def verdicts(acc, settings, unr, risk) -> dict[str, tuple[str, str]]:
    idx = {s: k for k, s in enumerate(settings)}
    op, ob = acc["overall_point"], acc["overall_boot"]

    def diff(a, b):
        return op[idx[a]] - op[idx[b]], TA._ci(ob[:, idx[a]] - ob[:, idx[b]])

    out = {}
    p9, k40 = "T1.3 top-p 0.9", "T1.3 top-k 40"
    (d1, c1), (d2, c2) = diff(p9, UNTRUNC), diff(p9, GREEDY)
    i, ii, iii = c1[0] > 0, d2 >= -0.05 and c2[0] >= -0.10, unr.loc[p9, "math"] <= 0.05
    v = "supported" if i and ii and iii else ("partly supported" if i else "not supported")
    out["H4.1"] = (v, f"(i) {'yes' if i else 'no'}: vs untruncated {d1:+.3f} [{c1[0]:+.3f}, {c1[1]:+.3f}]; "
                      f"(ii) {'yes' if ii else 'no'}: vs greedy {d2:+.3f} [{c2[0]:+.3f}, {c2[1]:+.3f}]; "
                      f"(iii) {'yes' if iii else 'no'}: unreadable on math {unr.loc[p9, 'math']:.0%}")
    d3, c3 = diff(p9, k40)
    gap = unr.loc[k40, "math"] - unr.loc[p9, "math"]
    i, ii = c3[0] > 0, gap >= 0.10
    v = "supported" if i and ii else ("partly supported" if d3 > 0 else "not supported")
    out["H4.2"] = (v, f"(i) {'yes' if i else 'no'}: top-p 0.9 − top-k 40 {d3:+.3f} [{c3[0]:+.3f}, {c3[1]:+.3f}]; "
                      f"(ii) {'yes' if ii else 'no'}: unreadable on math {unr.loc[k40, 'math']:.0%} vs "
                      f"{unr.loc[p9, 'math']:.0%} ({gap * 100:+.0f} points)")
    hot = [s for s in risk if s in unr.index]
    viol = order_violations({s: risk[s] for s in hot}, {s: unr.loc[s, "all"] for s in hot})
    v = "supported" if not viol else ("partly supported" if len(viol) == 1 else "not supported")
    out["H4.3"] = (v, f"{len(viol)} violation(s) of 10 pairs" +
                   (": " + "; ".join(f"{a} (higher risk) less unreadable than {b}" for a, b in viol) if viol else ""))
    return out


def chart(acc, settings, unr, risk, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from lab.analysis.report import GRID, INK, INK2

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.4), dpi=150)
    y = np.arange(len(settings))[::-1]
    for k, s in enumerate(settings):
        lo, hi = TA._ci(acc["overall_boot"][:, k])
        c = SETTING_COLORS.get(s, INK2)
        a1.plot([lo, hi], [y[k]] * 2, color=c, lw=2.5, solid_capstyle="round")
        a1.scatter([acc["overall_point"][k]], [y[k]], s=48, color=c, edgecolors="white", linewidths=1.5, zorder=3)
        a1.text(hi + 0.012, y[k], f"{acc['overall_point'][k]:.2f}", va="center", fontsize=8, color=INK)
    a1.set_yticks(y, settings, fontsize=8.5, color=INK)
    a1.set_xlabel("Accuracy (macro over math, QA, extraction; 95% CI)", color=INK2, fontsize=9)
    a1.set_title("Accuracy per sampler setting (1.5B)", color=INK, fontsize=10, loc="left")
    _style(a1, INK2, GRID)
    hot = [s for s in settings if s in risk]
    xs = np.array([max(risk[s], 1e-3) for s in hot])
    ys = np.array([unr.loc[s, "all"] for s in hot])
    for s, x_, y_ in zip(hot, xs, ys):
        a2.scatter([x_], [y_], s=60, color=SETTING_COLORS.get(s, INK2), edgecolors="white", linewidths=1.5, zorder=3)
        a2.annotate(s.replace("T1.3 ", "") if s != UNTRUNC else "no truncation", (x_, y_), textcoords="offset points",
                    xytext=(7, -3), fontsize=8, color=INK)
    a2.set_xscale("log")
    a2.set_xlim(min(xs) / 2, max(xs) * 4)
    a2.set_ylim(-0.03, max(0.3, ys.max() * 1.15))
    a2.set_xlabel("Predicted unlikely tokens per answer (Part A, before the run)", color=INK2, fontsize=9)
    a2.set_ylabel("Measured unreadable share (all items)", color=INK2, fontsize=9)
    a2.set_title("H4.3: does the predicted risk order the derailment? (T = 1.3)", color=INK, fontsize=10, loc="left")
    _style(a2, INK2, GRID)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def run_truncation(config_path: Path, out_root: Path | None = None) -> Path:
    cfg = yaml.safe_load(Path(config_path).read_text())
    out = (out_root or ROOT / "results" / "analysis") / cfg["analysis"]
    out.mkdir(parents=True, exist_ok=True)
    b = cfg.get("bootstrap", {"n": 10000, "seed": 0})
    df, _ = load(cfg)
    pred = json.loads((RUNS / cfg["predict_run"] / "predictions.json").read_text())
    risk = {k: v["all"]["expected"] for k, v in pred["risk"].items()}
    settings = [GREEDY, *pred["order"]]                     # greedy, then highest predicted risk first
    missing = [s for s in settings if s not in set(df.setting)]
    if missing:
        raise SystemExit(f"no samples for {missing}")
    acc = TA.accuracy(df.assign(model_id=cfg["model"], T=df["setting"]), [(cfg["model"], s) for s in settings],
                      b["n"], b["seed"])
    unr = unreadable_table(df, settings)
    v = verdicts(acc, settings, unr, risk)
    chart(acc, settings, unr, risk, out / "truncation.png")

    with (out / "audit.md").open("w") as f:                  # input for the hand audit, not part of the report
        k40 = df[(df.setting == "T1.3 top-k 40") & df.unreadable]
        p9 = df[(df.setting == "T1.3 top-p 0.9") & ~df.correct]
        for title, part in (("top-k 40, unreadable", k40), ("top-p 0.9, scored wrong", p9)):
            for _, r in part.sample(min(cfg.get("audit_n", 8), len(part)), random_state=b["seed"]).iterrows():
                f.write(f"## {title}: {r.item_id} seed={r.seed} score={r.score:.2f}\n\n{r.text[:2500]}\n\n---\n\n")

    names = acc["names"]
    L = [f"# E4 report: {cfg['analysis']}", "", "*Generated by `lab analyze` from the stored runs below. Do not edit.*", "",
         f"- Question: E3 found that at T = 1.3 {cfg['model']} derails (one unlikely token, then collapse). Top-p and "
         "top-k cut off unlikely tokens. Does that stop the derailment?",
         f"- Runs: greedy `{cfg['greedy_run']}`, untruncated T = 1.3 `{cfg['reference_run']}` (E3; shared seeds), "
         f"truncated `{cfg['sampling_run']}` (per-item seeds), Part A predictions `{cfg['predict_run']}` (before the run). "
         "5 samples per item at every T = 1.3 setting; mlx-lm 0.32.2 stock sampler (filter, then temperature).",
         f"- Items: {', '.join(f'{c} {n}' for c, n in acc['n'].items())}. Accuracy = macro mean of per-item mean scores; "
         f"CIs: paired, stratified bootstrap over items ({b['n']:,} draws, seed {b['seed']}). Unreadable = hit the "
         f"1,024-token limit or > {TA.NONASCII_LIMIT:.0%} non-ASCII characters.", "",
         "## Hypotheses (rules written before the run, DESIGN.md §8 E4)", "",
         "| Hypothesis | Rule | Verdict | Evidence |", "|---|---|---|---|"]
    for h in ("H4.1", "H4.2", "H4.3"):
        L.append(f"| {h} | {RULES[h]} | **{v[h][0]}** | {v[h][1]} |")
    L += ["", "![truncation](truncation.png)", "",
          "## Accuracy and readability per setting", "",
          "| Setting | Predicted unlikely tokens / answer | Accuracy (95% CI) | Δ vs greedy (95% CI) | " +
          " | ".join(names) + " | Unreadable: all | math | qa | extraction | Mean tokens |",
          "|---|---|---|---|" + "---|" * len(names) + "---|---|---|---|---|"]
    g = settings.index(GREEDY)
    for k, s in enumerate(settings):
        lo, hi = TA._ci(acc["overall_boot"][:, k])
        d = acc["overall_point"][k] - acc["overall_point"][g]
        dlo, dhi = TA._ci(acc["overall_boot"][:, k] - acc["overall_boot"][:, g])
        delta = "reference" if s == GREEDY else f"{d:+.3f} ({dlo:+.3f} to {dhi:+.3f})"
        r = unr.loc[s]
        L.append(f"| {s} | {'–' if s not in risk else f'{risk[s]:.2f}'} | **{acc['overall_point'][k]:.3f}** "
                 f"({lo:.3f} to {hi:.3f}) | {delta} | " + " | ".join(f"{acc['cat_point'][j][k]:.2f}" for j in range(len(names))) +
                 f" | **{r['all']:.0%}** | {r.get('math', np.nan):.0%} | {r.get('qa', np.nan):.0%} | "
                 f"{r.get('extraction', np.nan):.0%} | {r['mean_tokens']:.0f} |")
    L += ["", "Rows: greedy, then the T = 1.3 settings from highest to lowest predicted risk."]
    hot = [x for x in settings if x in risk]
    ties = sum(abs(unr.loc[a, "all"] - unr.loc[b, "all"]) <= TIE for a, b in combinations(hot, 2))
    accs = {x: float(acc["overall_point"][settings.index(x)]) for x in hot}
    rho = float(np.corrcoef(pd.Series([risk[x] for x in hot]).rank(), pd.Series([accs[x] for x in hot]).rank())[0, 1])
    L += ["", "## Reading H4.3 and an exploratory observation", "",
          f"- H4.3 counts a pair as tied when unreadable shares are within {TIE * 100:.0f} points: {ties} of "
          f"{len(hot) * (len(hot) - 1) // 2} pairs are tied, so the verdict rests mainly on the pairs involving the "
          "setting(s) that stand apart.",
          "- Exploratory, not pre-registered: accuracy at T = 1.3, from highest to lowest predicted risk: " +
          ", ".join(f"{x.replace('T1.3 ', '') if x != UNTRUNC else 'no truncation'} {accs[x]:.3f}" for x in hot) +
          f" (Spearman ρ between risk and accuracy = {rho:+.2f})."]
    if cfg.get("audit_notes"):
        L += ["", "## Hand audit", ""] + [f"- {n}" for n in cfg["audit_notes"]]
    (out / "report.md").write_text("\n".join(L) + "\n")
    summary = {"verdicts": {h: x[0] for h, x in v.items()}, "risk": risk,
               "accuracy": {s: float(acc["overall_point"][k]) for k, s in enumerate(settings)},
               "unreadable": unr.reset_index().to_dict(orient="records")}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    return out
