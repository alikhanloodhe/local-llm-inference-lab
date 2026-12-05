"""E3 predictions, before any sampling run (M4 Task 1, DESIGN.md §8 E3): `lab e3-predict <config>`.

Input: a stored greedy (T = 0) eval run of the E3 items. For every answer, one forward pass over prompt + answer
recomputes the model's next-token distribution at each step (`analysis/decoding.py`). From it:
- H3.2 prediction: share of samples at temperature T that repeat the greedy answer = mean over items of
  Π_t p_T(y_t), with the 95% interval that 5 seeds per item would show if the prediction is exact.
- H3.3 mechanism check: the greedy token's mean probability is higher for 7B than for 1.5B
  (paired, stratified bootstrap over items).
- The mechanism figure: one prefix, its next-token distribution at each T.

Validation in the report: greedy outputs must match the E1 runs of the same models and settings (determinism),
and the forward pass must give the generated token as its arg-max at almost every step.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import yaml

from lab.analysis.decoding import predicted_identical, stratified_bootstrap_diff, step_stats, teacher_forced_logits
from lab.core.config import PreflightConfig, load_registry
from lab.core.storage import RunStore, results_root

RULES = {
    "H3.3-check": "the mean probability of the greedy token (over each answer's steps, then over items) is higher "
                  "for 7B than for 1.5B: supported if the paired, stratified 95% CI of 7B − 1.5B is above 0; "
                  "partly if the difference is positive but the CI includes 0; not supported if it is ≤ 0",
}
MODEL_COLORS = ["#f47230", "#257de0", "#00b894", "#6c5ce7"]
TEMP_RAMP = ["#c6dbf7", "#8fb8ee", "#5793e4", "#2f6fc4", "#1b4a8a"]   # one hue, light -> dark = low -> high T


def _runs_dir() -> Path:
    return results_root() / "runs"


def resolve_run(run: str) -> Path:
    p = Path(run)
    return p if p.is_dir() else _runs_dir() / run


def greedy_records(run_dir: Path) -> list[dict[str, Any]]:
    recs = [json.loads(l) for l in (run_dir / "records.jsonl").read_text(encoding="utf-8").split("\n") if l.strip()]
    recs = [r for r in recs if not r["is_warmup"]]
    if any(r["temperature"] != 0 for r in recs):
        raise SystemExit(f"{run_dir.name}: not a greedy run")
    if any(not r.get("output_token_ids") for r in recs):
        raise SystemExit(f"{run_dir.name}: records lack output_token_ids (generated before M4)")
    return recs


def _item_categories(run_dir: Path) -> dict[str, str]:
    from lab.evaluation.datasets import load_items
    from lab.evaluation.scoring import _manifest_of

    manifest, split = _manifest_of(run_dir)
    return {it["id"]: it["category"] for it in load_items(manifest, split)}


def _show(tok: str) -> str:
    return tok.replace("\n", "\\n").replace(" ", "␣") or "∅"


# --- measurement (needs the models) -------------------------------------------------------------

def run_e3_predict(config_path: Path, *, log: Callable[[str], None] = print, allow_battery: bool = False) -> Path:
    import mlx.core as mx
    from mlx_lm import load

    from lab.core.environment import capture_environment
    from lab.core.preflight import run_preflight
    from lab.runtimes.mlx_runtime import resolve_model_path

    cfg = yaml.safe_load(config_path.read_text())
    pre = run_preflight(PreflightConfig(), allow_battery=allow_battery)
    for w in pre.warnings:
        log(f"WARNING: {w}")
    src = resolve_run(cfg["source_run"])
    recs = greedy_records(src)
    cats = _item_categories(src)
    registry = load_registry()
    temps = [float(t) for t in cfg["temperatures"]]

    store = RunStore.create(cfg["name"])
    cfg_hash = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]
    store.write_config(cfg, cfg_hash)
    log(f"run {store.run_id}  (config {cfg_hash}, source {src.name})")
    env = capture_environment({"preflight": {"on_ac_power": pre.on_ac_power,
                                             "background_cpu_percent": pre.background_cpu_percent,
                                             "warnings": pre.warnings}})
    mech_cfg = cfg.get("mechanism", {})
    loads = []
    for i, mid in enumerate(cfg["models"], 1):
        mine = [r for r in recs if r["model_id"] == mid]
        if not mine:
            raise SystemExit(f"{mid} is not in {src.name}")
        t0 = time.perf_counter()
        model, tok = load(str(resolve_model_path(registry.get(mid))))
        mx.synchronize()
        loads.append({"model_id": mid, "load_time_s": time.perf_counter() - t0})
        log(f"  model {i}/{len(cfg['models'])}  {mid}: {len(mine)} answers")
        t_model = time.perf_counter()
        best = (np.inf, None, None)                     # (|p_top1 - 0.5|, prompt_id, step) for the mechanism figure
        for r in mine:
            prompt_ids = tok.encode(r["rendered_prompt"], add_special_tokens=False)
            if len(prompt_ids) != r["prompt_tokens"]:
                raise SystemExit(f"{mid} {r['prompt_id']}: prompt re-tokenizes to {len(prompt_ids)} tokens, "
                                 f"generation saw {r['prompt_tokens']}")
            out_ids = r["output_token_ids"]
            st = step_stats(teacher_forced_logits(model, prompt_ids, out_ids), out_ids, temps)
            store.append({"run_id": store.run_id, "record_id": f"{mid}-{r['prompt_id']}", "model_id": mid,
                          "prompt_id": r["prompt_id"], "category": cats[r["prompt_id"]],
                          "finish_reason": r["finish_reason"], "n_tokens": len(out_ids), "text": r["text"],
                          **{k: ([round(x, 6) for x in v] if k in ("p_token", "p_top1", "p_top2", "entropy") else v)
                             for k, v in st.items()}})
            if mid == mech_cfg.get("model"):
                j, dist = choose_step(st["p_top1"], st["p_top2"])
                if j is not None and dist < best[0]:
                    best = (dist, r["prompt_id"], j)
            mx.clear_cache()
        log(f"    done in {time.perf_counter() - t_model:.0f}s")
        if mid == mech_cfg.get("model"):
            pid, step = mech_cfg.get("prompt_id", best[1]), mech_cfg.get("step", best[2])
            r = next(x for x in mine if x["prompt_id"] == pid)
            store.write_json("mechanism.json", mechanism_data(model, tok, r, step, temps,
                                                                auto=("prompt_id" not in mech_cfg)))
        del model
        mx.clear_cache()
    env["loads"] = loads
    store.write_json("environment.json", env)
    report = render(store.run_dir)
    log(f"report: {report}")
    return store.run_dir


MECH_RULE = ("auto: among steps where the two most likely tokens hold < 85% of the probability (a visible tail), "
             "the step whose top token is closest to p = 0.5")


def choose_step(p_top1, p_top2, tail: float = 0.85) -> tuple[int | None, float]:
    """Mechanism-figure step within one answer: (index, |p_top1 - 0.5|), or (None, inf) if no step qualifies.
    The first rule (largest 2nd probability) picked an exact two-way tie, which stays 50/50 at every T and so
    shows no flattening; replaced on 2026-12-05 (the figure is an illustration, not a test)."""

    a, b = np.asarray(p_top1), np.asarray(p_top2)
    ok = np.flatnonzero(a + b < tail)
    if len(ok) == 0:
        return None, np.inf
    j = int(ok[np.argmin(np.abs(a[ok] - 0.5))])
    return j, float(abs(a[j] - 0.5))


def mechanism_data(model, tok, rec: dict[str, Any], step: int, temps: list[float], top: int = 8,
                   auto: bool = True) -> dict[str, Any]:
    """Next-token distribution after prompt + the first `step` answer tokens: the top tokens' logits and the
    log-sum-exp at each T, so probabilities at any listed T can be drawn without the model."""

    import mlx.core as mx

    prompt_ids = tok.encode(rec["rendered_prompt"], add_special_tokens=False)
    prefix = rec["output_token_ids"][:step]
    z = model(mx.array(prompt_ids + prefix)[None])[0, -1].astype(mx.float32)
    order = np.argsort(-np.array(z))[:top]
    lse = {str(t): float(mx.logsumexp(z / t)) for t in [1.0, *temps]}
    return {"model_id": rec["model_id"], "prompt_id": rec["prompt_id"], "step": step,
            "rule": MECH_RULE if auto else "chosen in the config",
            "prefix_tail": tok.decode(prefix)[-90:], "greedy_token": tok.decode([rec["output_token_ids"][step]]),
            "tokens": [tok.decode([int(i)]) for i in order], "logits": [float(z[int(i)]) for i in order],
            "logsumexp": lse}


# --- analysis and report (stored files only) ----------------------------------------------------

def predictions(df: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, Any]:
    temps = [str(float(t)) for t in cfg["temperatures"]]
    out: dict[str, Any] = {"n_seeds": cfg["n_seeds"], "identical": {}, "rules": RULES}
    for mid, g in df.groupby("model_id", sort=False):
        out["identical"][mid] = {}
        for t in temps:
            lp = np.array([d[t] for d in g["logp_sum"]])
            row = {"all": predicted_identical(lp, cfg["n_seeds"])}
            for c, gc in g.groupby("category"):
                row[c] = predicted_identical(np.array([d[t] for d in gc["logp_sum"]]), cfg["n_seeds"])
            out["identical"][mid][t] = row
    return out


def confidence_check(df: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, Any]:
    small, large = cfg["confidence_check"]
    m = df.assign(mean_p=df["p_token"].map(np.mean))
    piv = m.pivot(index="prompt_id", columns="model_id", values="mean_p")
    strata = m.drop_duplicates("prompt_id").set_index("prompt_id").loc[piv.index, "category"]
    b = cfg.get("bootstrap", {"n": 10000, "seed": 0})
    draws = stratified_bootstrap_diff(piv[large].to_numpy(), piv[small].to_numpy(), strata.to_numpy(), b["n"], b["seed"])
    d = float((piv[large] - piv[small]).mean())
    lo, hi = float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))
    verdict = "supported" if lo > 0 else ("partly supported" if d > 0 else "not supported")
    return {"small": small, "large": large, "mean_small": float(piv[small].mean()), "mean_large": float(piv[large].mean()),
            "diff": d, "ci": (lo, hi), "verdict": verdict,
            "by_category": {c: {mid: float(m[(m.category == c) & (m.model_id == mid)]["mean_p"].mean())
                                for mid in (small, large)} for c in sorted(m["category"].unique())}}


def validation(df: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {"argmax": {}, "e1_identical": {}}
    for mid, g in df.groupby("model_id", sort=False):
        steps = np.concatenate([np.asarray(v, bool) for v in g["is_argmax"]])
        out["argmax"][mid] = {"steps": int(len(steps)), "not_argmax": int((~steps).sum()),
                              "answers_affected": int(sum(not all(v) for v in g["is_argmax"]))}
    ref: dict[tuple[str, str], str] = {}
    for run in cfg.get("compare_runs", []):
        for line in (_runs_dir() / run / "records.jsonl").read_text(encoding="utf-8").split("\n"):
            if not line.strip():
                continue
            r = json.loads(line)
            if not r["is_warmup"]:
                ref[(r["model_id"], r["prompt_id"])] = r["text"]
    for mid, g in df.groupby("model_id", sort=False):
        both = [(t, ref[(mid, p)]) for p, t in zip(g["prompt_id"], g["text"]) if (mid, p) in ref]
        out["e1_identical"][mid] = {"compared": len(both), "identical": sum(a == b for a, b in both)}
    return out


def mechanism_chart(mech: dict[str, Any], temps: list[float], out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from lab.analysis.report import GRID, INK, INK2
    from lab.analysis.scaling import _style

    z = np.array(mech["logits"])
    series = [("T = 0 (greedy)", np.eye(len(z))[0])]
    series += [(f"T = {t:g}", np.exp(z / t - mech["logsumexp"][str(t)])) for t in temps]
    fig, ax = plt.subplots(figsize=(10, 5), dpi=150)
    w = 0.8 / len(series)
    x = np.arange(len(z))
    for k, ((label, p), color) in enumerate(zip(series, TEMP_RAMP)):
        ax.bar(x + (k - (len(series) - 1) / 2) * w, p, w * 0.9, color=color, label=label, zorder=2)
    ax.set_xticks(x, [_show(t) for t in mech["tokens"]], fontsize=9, color=INK)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Probability of the next token", color=INK2, fontsize=9)
    ax.set_xlabel("The model's 8 most likely next tokens (␣ = space)", color=INK2, fontsize=9)
    ax.set_title(f"Temperature reshapes one next-token distribution ({mech['model_id']})", color=INK, fontsize=11,
                 loc="left", pad=30)
    ax.text(0, 1.02, f"Prefix (…end of the answer so far): “{_show(mech['prefix_tail'][-70:])}”\n"
                     f"Item {mech['prompt_id']}, step {mech['step']}. Same logits at every T; only z/T changes.",
            transform=ax.transAxes, fontsize=7.5, color=INK2, va="bottom")
    _style(ax, INK2, GRID)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="upper right")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def identical_chart(pred: dict[str, Any], out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from lab.analysis.report import GRID, INK, INK2
    from lab.analysis.scaling import _style

    models = list(pred["identical"])
    cats = [c for c in next(iter(next(iter(pred["identical"].values())).values())) if c != "all"]
    fig, axes = plt.subplots(1, len(cats), figsize=(10, 3.6), dpi=150, sharey=True)
    for ax, c in zip(axes, cats):
        for mid, color in zip(models, MODEL_COLORS):
            ts = sorted(pred["identical"][mid], key=float)
            x = [0.0] + [float(t) for t in ts]
            y = [1.0] + [pred["identical"][mid][t][c]["expected"] for t in ts]
            ax.plot(x, y, color=color, lw=2, marker="o", ms=5, label=mid, zorder=3)
        ax.set_title(c, color=INK, fontsize=10, loc="left")
        ax.set_xlabel("Temperature T", color=INK2, fontsize=9)
        ax.set_ylim(-0.03, 1.03)
        _style(ax, INK2, GRID)
    axes[0].set_ylabel("Predicted share identical to greedy", color=INK2, fontsize=9)
    axes[-1].legend(frameon=False, fontsize=8, labelcolor=INK)
    fig.suptitle("H3.2 prediction: chance that a sample repeats the greedy answer, Π p_T(greedy tokens)",
                 color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def render(run_dir: Path) -> Path:
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    if "config" in cfg and "source_run" not in cfg:
        cfg = cfg["config"]
    df = pd.DataFrame([json.loads(l) for l in (run_dir / "records.jsonl").read_text(encoding="utf-8").split("\n") if l.strip()])
    temps = [float(t) for t in cfg["temperatures"]]
    pred = predictions(df, cfg)
    conf = confidence_check(df, cfg)
    val = validation(df, cfg)
    pred["confidence_check"] = conf
    pred["validation"] = val
    (run_dir / "predictions.json").write_text(json.dumps(pred, indent=2, default=float))
    identical_chart(pred, run_dir / "predicted_identical.png")
    mech = json.loads((run_dir / "mechanism.json").read_text()) if (run_dir / "mechanism.json").exists() else None
    if mech:
        mechanism_chart(mech, temps, run_dir / "mechanism_distribution.png")

    models = list(pred["identical"])
    L = [f"# E3 predictions (before any sampling run): {run_dir.name}", "",
         "*Generated by `lab e3-predict` from stored files. Do not edit.*", "",
         f"- Source: greedy run `{cfg['source_run']}` (T = 0, max 1024 tokens). Probabilities recomputed by one forward "
         "pass over prompt + answer per item (float32 softmax).",
         f"- Predicted share identical to greedy at temperature T = mean over items of Π_t p_T(greedy token t), "
         f"including the final EOS. Interval: what {cfg['n_seeds']} seeds per item would show (95%) if the prediction "
         "is exact (Binomial draws per item, 10,000 simulations).", "",
         "## H3.2 prediction: share of samples identical to the greedy answer", "",
         "| Model | Category | n | " + " | ".join(f"T = {t:g}" for t in temps) + " |",
         "|---|---|---|" + "---|" * len(temps)]
    for mid in models:
        for c in ["all", *sorted(k for k in pred["identical"][mid][str(temps[0])] if k != "all")]:
            cells = [pred["identical"][mid][str(t)][c] for t in temps]
            L.append(f"| {mid} | {c} | {cells[0]['n_items']} | " +
                     " | ".join(f"**{x['expected']:.3f}** ({x['lo']:.3f}–{x['hi']:.3f})" for x in cells) + " |")
    L += ["", "![predicted identical](predicted_identical.png)", "",
          "Why long answers diverge: the product multiplies one probability per token. Mean answer length (tokens): " +
          ", ".join(f"{mid} " + ", ".join(f"{c} {g['n_tokens'].mean():.0f}" for c, g in df[df.model_id == mid].groupby('category'))
                    for mid in models) + ".", "",
          "## H3.3 mechanism check: how peaked is each model's distribution?", "",
          f"Rule (written before the run): {RULES['H3.3-check']}.", "",
          "| | " + " | ".join(models) + " | 7B − 1.5B (95% CI) | Verdict |", "|---|" + "---|" * (len(models) + 2),
          f"| Mean probability of the greedy token | {conf['mean_small']:.3f} | {conf['mean_large']:.3f} | "
          f"**{conf['diff']:+.3f}** ({conf['ci'][0]:+.3f} to {conf['ci'][1]:+.3f}) | **{conf['verdict']}** |"]
    for c, v in conf["by_category"].items():
        L.append(f"| {c} | {v[conf['small']]:.3f} | {v[conf['large']]:.3f} | {v[conf['large']] - v[conf['small']]:+.3f} | |")
    L += ["", "Mean entropy of p_T along the greedy answers (nats; reported, not tested: it rises with T by the softmax formula):", "",
          "| Model | " + " | ".join(f"T = {t:g}" for t in temps) + " |", "|---|" + "---|" * len(temps)]
    for mid, g in df.groupby("model_id", sort=False):
        L.append(f"| {mid} | " + " | ".join(f"{np.mean([d[str(t)] for d in g['entropy_mean']]):.3f}" for t in temps) + " |")
    if mech:
        p1 = np.exp(np.array(mech["logits"]) - mech["logsumexp"]["1.0"])
        L += ["", "## Mechanism figure", "",
              f"Prefix chosen by rule ({mech['rule']}): {mech['model_id']}, item `{mech['prompt_id']}`, step {mech['step']}; "
              f"greedy token `{_show(mech['greedy_token'])}`. At T = 1 the top two tokens have p = {p1[0]:.3f} and {p1[1]:.3f}.", "",
              "![mechanism](mechanism_distribution.png)"]
    L += ["", "## Validation", ""]
    for mid in models:
        a, e = val["argmax"][mid], val["e1_identical"][mid]
        L.append(f"- {mid}: the forward pass ranks the generated token first at {a['steps'] - a['not_argmax']}/{a['steps']} "
                 f"steps ({a['answers_affected']} answer(s) have a step where it does not: near-ties computed slightly "
                 f"differently with and without the KV cache). Same text as E1 for {e['identical']}/{e['compared']} items.")
    path = run_dir / "report.md"
    path.write_text("\n".join(L) + "\n")
    return path
