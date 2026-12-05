"""E10 report (M4 Task 4, DESIGN.md §8 E10): what does a structured output format cost a model, and why?

`lab analyze configs/analysis/e10.yaml`, from stored runs only.
Math (e10_math_v1, 120 GSM8K items), six conditions per size:
  c1 text + reasoning (E1's prompt)        c2 text, answer only
  c3 JSON reasoning -> answer, constrained  c4 the same prompt, prompt-only (no mask)
  c5 JSON answer -> reasoning, constrained  c6 JSON answer only, constrained
Text answers are scored by the M2 math grader. JSON answers: the `answer` field of the leniently parsed object
(a number, or a string holding one), correct if it equals the gold within 1e-6 relative; no parse or no field = wrong.
Extraction (40 core_v1 items): prompt-only = the E1 runs, constrained = the E10 run, scored by the M2 field-F1 grader.
Rules: DESIGN.md §8 E10, written before the runs.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from lab.analysis.decoding import stratified_bootstrap_diff
from lab.analysis.scaling import RUNS, _read_jsonl, _style
from lab.core.config import ROOT

CONDITIONS = {
    "c1_text_reasoning": "1 text, reasoning",
    "c2_text_answer_only": "2 text, answer only",
    "c3_json_reasoning_first_constrained": "3 JSON reasoning→answer, constrained",
    "c4_json_reasoning_first_prompt_only": "4 JSON reasoning→answer, prompt-only",
    "c5_json_answer_first_constrained": "5 JSON answer→reasoning, constrained",
    "c6_json_answer_only_constrained": "6 JSON answer only, constrained",
}
C = {k[:2]: k for k in CONDITIONS}                 # "c1" -> full name
EQ_POINT, EQ_CI, EQ_CI_F1 = 0.05, 0.10, 0.05
RULES = {
    "H10.1": "per size: (i) CI of acc(5) − acc(3) below 0; (ii) acc(5) − acc(6) within ±0.05 with CI inside ±0.10. "
             "Supported if (i) and (ii) at ≥ 3 of 4 sizes; partly if (i) at ≥ 3 sizes but (ii) fails at more than one; "
             "not supported otherwise",
    "H10.2": "per size, equivalent if acc(3) − acc(1) within ±0.05 with CI inside ±0.10. Supported if equivalent at "
             "≥ 3 of 4 sizes; not supported if the CI of acc(3) − acc(1) is entirely below 0 at ≥ 2 sizes; partly otherwise",
    "H10.3": "8 comparisons (4 sizes × 2 tasks): math acc(3) − acc(4) with CI inside ±0.10; extraction mean field F1 "
             "constrained − prompt-only with CI inside ±0.05. Supported if ≥ 7 of 8 inside; partly if 5–6; not if ≤ 4",
}
SIZE_COLORS = ["#c6dbf7", "#8fb8ee", "#5793e4", "#1b4a8a"]      # one hue, light -> dark = small -> large


def json_answer(text: str) -> tuple[float | None, bool, bool, list[str] | None]:
    """(answer, strict_valid, lenient_valid, keys in order) of a JSON math answer."""
    from lab.evaluation.numeric import parse_number
    from lab.evaluation.text import parse_json_lenient

    try:
        json.loads(text)
        strict = True
    except json.JSONDecodeError:
        strict = False
    try:
        obj = parse_json_lenient(text)
    except ValueError:
        return None, strict, False, None
    if not isinstance(obj, dict):
        return None, strict, False, None
    v = obj.get("answer")
    if isinstance(v, bool):
        v = None
    elif isinstance(v, str):
        v = parse_number(v)
    elif not isinstance(v, (int, float)):
        v = None
    return (float(v) if v is not None else None), strict, True, list(obj)


_CALC = None


def shows_work(text: str, condition: str) -> bool:
    """Exploratory (defined after the run): the reasoning writes out at least one calculation "a op b =".
    Text conditions: the whole response; JSON: the `reasoning` field (whole text if it doesn't parse). Crude: LaTeX
    working (\\times, \\frac) is missed, so read it as a lower bound and compare conditions, not absolute levels."""
    import re

    from lab.evaluation.text import parse_json_lenient

    global _CALC
    _CALC = _CALC or re.compile(r"\d[\d,.]*\s*[-+*/×x÷]\s*\d[\d,.]*\s*=")
    body = text
    if not condition.startswith(("c1", "c2")):
        try:
            obj = parse_json_lenient(text)
            body = str(obj.get("reasoning", "")) if isinstance(obj, dict) else text
        except ValueError:
            pass
    return bool(_CALC.search(body))


def reasoning_reaches_gold(text: str, gold: float) -> bool:
    """Exploratory (defined after the run): one of the last three numbers in the `reasoning` field equals the gold."""
    import re

    from lab.evaluation.text import parse_json_lenient

    try:
        obj = parse_json_lenient(text)
    except ValueError:
        return False
    if not isinstance(obj, dict):
        return False
    nums = [float(x.replace(",", "")) for x in re.findall(r"\d+(?:,\d{3})*(?:\.\d+)?", str(obj.get("reasoning", "")))]
    return any(abs(n - gold) <= 1e-6 * max(1.0, abs(gold)) for n in nums[-3:])


def load_math(cfg: dict[str, Any]) -> pd.DataFrame:
    from lab.evaluation.datasets import load_items
    from lab.evaluation.numeric import numeric_match

    items = {it["id"]: it for it in load_items(ROOT / cfg["math_manifest"])}
    rows = []
    for r in _read_jsonl(RUNS / cfg["math_run"] / "records.jsonl"):
        if r["is_warmup"] or r["model_id"] not in cfg["models"]:
            continue
        gold = items[r["prompt_id"]]["gold"]["answer"]
        cond = r["condition"]
        text = r["text"]
        if cond.startswith(("c1", "c2")):
            m = numeric_match(text, gold)
            value, strict, lenient, keys = m["predicted"], None, None, None
        else:
            value, strict, lenient, keys = json_answer(text)
        ok = value is not None and abs(value - gold) <= 1e-6 * max(1.0, abs(gold))
        rows.append({"model_id": r["model_id"], "condition": cond, "item_id": r["prompt_id"], "text": text,
                     "gold": gold, "value": value, "correct": float(ok), "strict_valid": strict,
                     "lenient_valid": lenient, "keys": keys, "truncated": r["finish_reason"] == "length",
                     "output_tokens": r["output_tokens"], "decode_tps": r.get("decode_tps"),
                     "constrained": r.get("json_schema") is not None})
    return pd.DataFrame(rows)


def load_extraction(cfg: dict[str, Any]) -> pd.DataFrame:
    from lab.evaluation.datasets import load_items
    from lab.evaluation.scoring import score_item

    items = {it["id"]: it for it in load_items(ROOT / cfg["extraction_manifest"], "all", ["extraction"])}
    rows = []
    for mode, runs in (("prompt-only", cfg["extraction_prompt_only_runs"]), ("constrained", [cfg["extraction_run"]])):
        for run in runs:
            for r in _read_jsonl(RUNS / run / "records.jsonl"):
                if r["is_warmup"] or r["model_id"] not in cfg["models"] or r["prompt_id"] not in items:
                    continue
                s = score_item(items[r["prompt_id"]], r["text"])
                rows.append({"model_id": r["model_id"], "mode": mode, "item_id": r["prompt_id"],
                             "stratum": items[r["prompt_id"]]["stratum"], "f1": float(s["score"]),
                             "strict_valid": bool(s["strict_valid"]), "lenient_valid": bool(s["lenient_valid"]),
                             "text": r["text"], "decode_tps": r.get("decode_tps")})
    return pd.DataFrame(rows)


def _diff(df, key, a, b, value, n, seed, strata_col=None):
    """Paired difference mean(a) − mean(b) over items, with a bootstrap CI (stratified if strata_col)."""
    piv = df.pivot_table(index="item_id", columns=key, values=value, aggfunc="mean").dropna(subset=[a, b])
    strata = (df.drop_duplicates("item_id").set_index("item_id").loc[piv.index, strata_col].to_numpy()
              if strata_col else np.zeros(len(piv)))
    draws = stratified_bootstrap_diff(piv[a].to_numpy(), piv[b].to_numpy(), strata, n, seed)
    return float((piv[a] - piv[b]).mean()), (float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))), len(piv)


def _equiv(d, ci, point=EQ_POINT, width=EQ_CI):
    return abs(d) <= point and -width <= ci[0] and ci[1] <= width


def analyse(math: pd.DataFrame, ext: pd.DataFrame, models: list[str], n: int, seed: int) -> dict[str, Any]:
    out: dict[str, Any] = {"per_size": {}}
    for m in models:
        mm, ee = math[math.model_id == m], ext[ext.model_id == m]
        row = {"acc": {c: float(mm[mm.condition == c]["correct"].mean()) for c in CONDITIONS}}
        for name, (a, b) in {"5-3": ("c5", "c3"), "5-6": ("c5", "c6"), "3-1": ("c3", "c1"), "3-4": ("c3", "c4"),
                             "1-2": ("c1", "c2"), "3-6": ("c3", "c6")}.items():
            row[name] = _diff(mm, "condition", C[a], C[b], "correct", n, seed)
        row["ext"] = _diff(ee, "mode", "constrained", "prompt-only", "f1", n, seed, "stratum")
        row["ext_f1"] = {k: float(ee[ee["mode"] == k]["f1"].mean()) for k in ("prompt-only", "constrained")}
        out["per_size"][m] = row
    return out


def verdicts(res: dict[str, Any], models: list[str]) -> dict[str, tuple[str, str]]:
    ps = res["per_size"]
    v = {}
    i_ok = {m: ps[m]["5-3"][1][1] < 0 for m in models}
    ii_ok = {m: _equiv(ps[m]["5-6"][0], ps[m]["5-6"][1]) for m in models}
    both = sum(i_ok[m] and ii_ok[m] for m in models)
    if both >= 3:
        verdict = "supported"
    elif sum(i_ok.values()) >= 3:
        verdict = "partly supported"
    else:
        verdict = "not supported"
    v["H10.1"] = (verdict, "; ".join(
        f"{_short(m)}: 5−3 {ps[m]['5-3'][0]:+.3f} [{ps[m]['5-3'][1][0]:+.3f}, {ps[m]['5-3'][1][1]:+.3f}] "
        f"({'yes' if i_ok[m] else 'no'}), 5−6 {ps[m]['5-6'][0]:+.3f} [{ps[m]['5-6'][1][0]:+.3f}, "
        f"{ps[m]['5-6'][1][1]:+.3f}] ({'yes' if ii_ok[m] else 'no'})" for m in models))
    eq = {m: _equiv(ps[m]["3-1"][0], ps[m]["3-1"][1]) for m in models}
    below = sum(ps[m]["3-1"][1][1] < 0 for m in models)
    verdict = "supported" if sum(eq.values()) >= 3 else ("not supported" if below >= 2 else "partly supported")
    v["H10.2"] = (verdict, "; ".join(
        f"{_short(m)}: 3−1 {ps[m]['3-1'][0]:+.3f} [{ps[m]['3-1'][1][0]:+.3f}, {ps[m]['3-1'][1][1]:+.3f}] "
        f"({'equivalent' if eq[m] else 'not equivalent'})" for m in models))
    inside = []
    for m in models:
        d, ci, _ = ps[m]["3-4"]
        inside.append(("math", m, -EQ_CI <= ci[0] and ci[1] <= EQ_CI, d, ci))
        d, ci, _ = ps[m]["ext"]
        inside.append(("extraction", m, -EQ_CI_F1 <= ci[0] and ci[1] <= EQ_CI_F1, d, ci))
    k = sum(x[2] for x in inside)
    verdict = "supported" if k >= 7 else ("partly supported" if k >= 5 else "not supported")
    v["H10.3"] = (verdict, f"{k}/8 inside. " + "; ".join(
        f"{t} {_short(m)} {d:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]{'' if ok else ' ✗'}" for t, m, ok, d, ci in inside))
    return v


def _short(m: str) -> str:
    return m.replace("qwen", "").replace("-q4", "").upper()


def chart(res: dict[str, Any], models: list[str], out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from lab.analysis.report import GRID, INK, INK2

    conds = list(CONDITIONS)
    fig, ax = plt.subplots(figsize=(11, 5.0), dpi=150)
    w = 0.8 / len(models)
    x = np.arange(len(conds))
    for k, (m, col) in enumerate(zip(models, SIZE_COLORS)):
        vals = [res["per_size"][m]["acc"][c] for c in conds]
        bars = ax.bar(x + (k - (len(models) - 1) / 2) * w, vals, w * 0.92, color=col, label=_short(m), zorder=3)
        for b_, v_ in zip(bars, vals):
            ax.text(b_.get_x() + b_.get_width() / 2, v_ + 0.012, f"{v_:.2f}", ha="center", fontsize=6.5, color=INK)
    ax.set_xticks(x, [CONDITIONS[c].replace(" ", "\n", 1).replace(", ", ",\n") for c in conds], fontsize=8, color=INK)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Math accuracy (120 GSM8K items, greedy)", color=INK2, fontsize=9)
    ax.set_title("E10: math accuracy under six output formats. Reasoning written after the answer is worth nothing; "
                 "inside JSON, small models reason less", 
                 color=INK, fontsize=10, loc="left")
    _style(ax, INK2, GRID)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK, ncol=4, loc="upper right")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def run_structured(config_path: Path, out_root: Path | None = None) -> Path:
    cfg = yaml.safe_load(Path(config_path).read_text())
    out = (out_root or ROOT / "results" / "analysis") / cfg["analysis"]
    out.mkdir(parents=True, exist_ok=True)
    b = cfg.get("bootstrap", {"n": 10000, "seed": 0})
    models = cfg["models"]
    math, ext = load_math(cfg), load_extraction(cfg)
    res = analyse(math, ext, models, b["n"], b["seed"])
    v = verdicts(res, models)
    chart(res, models, out / "format_cost.png")

    cons = math[math.constrained]
    ctrl_math = cons.groupby(["model_id", "condition"])["strict_valid"].mean()
    ctrl_ext = ext[ext["mode"] == "constrained"].groupby("model_id")["strict_valid"].mean()
    control_ok = bool((ctrl_math == 1).all() and (ctrl_ext == 1).all())
    bad = cons[~cons.strict_valid.astype(bool)]
    finished = cons[~cons.truncated]

    with (out / "audit.md").open("w") as f:                  # input for the hand audit, not part of the report
        rs = b["seed"]
        c5 = math[(math.condition == C["c5"]) & (math.correct == 0)]
        c4bad = math[(math.condition == C["c4"]) & (math.lenient_valid == False)]   # noqa: E712
        p = math[math.condition.isin([C["c3"], C["c4"]])].pivot_table(index=["model_id", "item_id"], columns="condition",
                                                                       values="correct")
        dis = p[p[C["c3"]] != p[C["c4"]]].reset_index()
        for title, part in (("answer-first (5), scored wrong", c5), ("prompt-only JSON (4), unparseable", c4bad)):
            for _, r in part.sample(min(cfg.get("audit_n", 8), len(part)), random_state=rs).iterrows():
                f.write(f"## {title}: {r.model_id} {r.item_id} gold={r.gold:g} value={r.value}\n\n{r.text[:1800]}\n\n---\n\n")
        for _, d in dis.sample(min(cfg.get("audit_n", 8), len(dis)), random_state=rs).iterrows():
            for c in (C["c3"], C["c4"]):
                r = math[(math.model_id == d.model_id) & (math.item_id == d.item_id) & (math.condition == c)].iloc[0]
                f.write(f"## 3 vs 4 disagree, {CONDITIONS[c]}: {r.model_id} {r.item_id} gold={r.gold:g} "
                        f"value={r.value} correct={r.correct:g}\n\n{r.text[:1500]}\n\n---\n\n")

    L = [f"# E10 report: {cfg['analysis']}", "", "*Generated by `lab analyze` from the stored runs below. Do not edit.*", "",
         "- Question: what does a structured output format cost a model, and why? The conditions separate the JSON format, "
         "the loss of reasoning tokens, and the decoding mask (llguidance: tokens that would break the schema get logit −∞).",
         f"- Runs: math `{cfg['math_run']}` (e10_math_v1, 120 GSM8K items), constrained extraction `{cfg['extraction_run']}`, "
         f"prompt-only extraction {', '.join(f'`{x}`' for x in cfg['extraction_prompt_only_runs'])} (E1). Greedy, max 1,024 "
         f"tokens. CIs: paired bootstrap over items ({b['n']:,} draws, seed {b['seed']}).", "",
         f"**Control check (constrained output strictly valid at every size and condition): "
         f"{'passed' if control_ok else 'FAILED'}** "
         f"(math {ctrl_math.min():.0%}–{ctrl_math.max():.0%}, extraction {ctrl_ext.min():.0%}–{ctrl_ext.max():.0%}). "
         f"Diagnosis: {len(bad)} constrained math outputs are invalid, and {int(bad.truncated.sum())} of them stopped at "
         f"the 1,024-token limit while still inside the JSON (the mask cannot close a string the model never stops "
         f"writing). Among constrained outputs that finished, {finished.strict_valid.astype(bool).mean():.0%} are strictly "
         f"valid ({len(finished)} outputs). The rule as written counts the truncated ones, so the verdict stays as computed.", "",
         "## Hypotheses (rules written before the run, DESIGN.md §8 E10)", "",
         "| Hypothesis | Rule | Verdict | Evidence |", "|---|---|---|---|"]
    for h in ("H10.1", "H10.2", "H10.3"):
        L.append(f"| {h} | {RULES[h]} | **{v[h][0]}** | {v[h][1]} |")

    L += ["", "![format cost](format_cost.png)", "", "## Math accuracy by condition", "",
          "| Condition | " + " | ".join(_short(m) for m in models) + " |", "|---|" + "---|" * len(models)]
    for c, label in CONDITIONS.items():
        L.append(f"| {label} | " + " | ".join(f"{res['per_size'][m]['acc'][c]:.3f}" for m in models) + " |")
    L += ["", "| Difference (95% CI) | " + " | ".join(_short(m) for m in models) + " |", "|---|" + "---|" * len(models)]
    for name, label in (("1-2", "reasoning gain in text (1 − 2)"), ("3-6", "reasoning gain in JSON (3 − 6)"),
                        ("5-3", "answer first vs reasoning first (5 − 3)"), ("5-6", "answer first vs no reasoning (5 − 6)"),
                        ("3-1", "JSON vs text, both reasoning first (3 − 1)"), ("3-4", "mask vs no mask (3 − 4)")):
        L.append(f"| {label} | " + " | ".join(
            f"{res['per_size'][m][name][0]:+.3f} ({res['per_size'][m][name][1][0]:+.3f} to {res['per_size'][m][name][1][1]:+.3f})"
            for m in models) + " |")

    L += ["", "## Extraction: constrained vs prompt-only (40 items)", "",
          "| Model | Field F1 prompt-only | Field F1 constrained | Δ (95% CI) | Strictly valid: prompt-only | constrained |",
          "|---|---|---|---|---|---|"]
    for m in models:
        e = ext[ext.model_id == m]
        d, ci, _ = res["per_size"][m]["ext"]
        L.append(f"| {_short(m)} | {res['per_size'][m]['ext_f1']['prompt-only']:.3f} | "
                 f"{res['per_size'][m]['ext_f1']['constrained']:.3f} | {d:+.3f} ({ci[0]:+.3f} to {ci[1]:+.3f}) | "
                 f"{e[e['mode'] == 'prompt-only']['strict_valid'].mean():.0%} | {e[e['mode'] == 'constrained']['strict_valid'].mean():.0%} |")

    L += ["", "## Format details (reported, not tested)", "",
          "| Model | Condition | Strictly valid | Leniently parsed | Truncated at 1,024 | Mean output tokens | Median decode tok/s |",
          "|---|---|---|---|---|---|---|"]
    for m in models:
        for c, label in CONDITIONS.items():
            g = math[(math.model_id == m) & (math.condition == c)]
            sv = "–" if c.startswith(("c1", "c2")) else f"{g['strict_valid'].mean():.0%}"
            lv = "–" if c.startswith(("c1", "c2")) else f"{g['lenient_valid'].mean():.0%}"
            tps = pd.to_numeric(g["decode_tps"], errors="coerce").median()
            L.append(f"| {_short(m)} | {label} | {sv} | {lv} | {g['truncated'].mean():.0%} | "
                     f"{g['output_tokens'].mean():.0f} | {tps:.0f} |")
    math = math.assign(work=[shows_work(t, c) for t, c in zip(math.text, math.condition)])
    L += ["", "## Why the format costs accuracy (exploratory, measures defined after the run)", "",
          "**Does the reasoning show its working?** Share of answers whose reasoning writes out at least one calculation "
          "(`a op b =`; a crude lower bound that misses LaTeX working), and accuracy with and without it.", "",
          "| Model | Condition | Shows working | Accuracy if it does | Accuracy if not |", "|---|---|---|---|---|"]
    for m in models:
        for c in (C["c1"], C["c3"], C["c4"]):
            g = math[(math.model_id == m) & (math.condition == c)]
            yes, no = g[g.work], g[~g.work]
            L.append(f"| {_short(m)} | {CONDITIONS[c]} | {g.work.mean():.0%} | "
                     f"{yes.correct.mean() if len(yes) else float('nan'):.2f} (n={len(yes)}) | "
                     f"{no.correct.mean() if len(no) else float('nan'):.2f} (n={len(no)}) |")
    w5 = math[(math.condition == C["c5"]) & (math.correct == 0) & (math.lenient_valid == True)]   # noqa: E712
    w5 = w5.assign(reach=[reasoning_reaches_gold(t, g) for t, g in zip(w5.text, w5.gold)])
    L += ["", "**Answer first: does the reasoning written after a wrong answer find the right one?** Wrong, parseable "
          "answers in condition 5 whose reasoning ends (last three numbers) on the gold value.", "",
          "| Model | Wrong answers | Reasoning reaches the gold | Share |", "|---|---|---|---|"]
    for m in models:
        g = w5[w5.model_id == m]
        L.append(f"| {_short(m)} | {len(g)} | {int(g.reach.sum())} | {g.reach.mean():.0%} |")
    if cfg.get("audit_notes"):
        L += ["", "## Hand audit", ""] + [f"- {x}" for x in cfg["audit_notes"]]
    (out / "report.md").write_text("\n".join(L) + "\n")
    summary = {"verdicts": {h: x[0] for h, x in v.items()}, "control_check": control_ok,
               "accuracy": {m: res["per_size"][m]["acc"] for m in models},
               "extraction_f1": {m: res["per_size"][m]["ext_f1"] for m in models}}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    return out
