"""E4 Part A, before the sampling run (M4 Task 3, DESIGN.md §8 E4): `lab e4-predict <config>`.

E3 found that at T = 1.3 the 1.5B model derails: one unlikely token is sampled and the answer collapses. Top-p and
top-k cut off unlikely tokens. Part A computes, from the model's own next-token distributions along its greedy
answers, how much probability each sampler setting still puts on unlikely tokens:

- unlikely token: probability < 1% at T = 1, before any filter (the model's own judgement);
- the sampler as mlx-lm 0.32.2 runs it: filter the untempered log-probs (mlx-lm's own apply_top_p / apply_top_k),
  then sample from softmax(filtered / T);
- risk of a setting = Σ_t (mass on unlikely tokens at step t): the expected number of unlikely tokens per answer.
  Also P(at least one) = 1 − Π_t (1 − mass_t). Computed along the greedy path, so a lower bound on real exposure.

Worked example (one confident step, T = 1.3): top token p = 0.99, 39 others at 0.00025 each (all "unlikely").
Tempered weights are p^(1/1.3): 0.99^0.77 = 0.992 and 0.00025^0.77 = 0.0017; 39 × 0.0017 = 0.067, so top-k 40
puts ~6% of the mass on unlikely tokens at this step; top-p 0.9 keeps only the top token (mass above the 2nd token
is 0.99 ≥ 0.9), so 0%.

Descriptive (not tested): nucleus size against step entropy, and the nucleus at T = 1.3 under the stock order
(filter, then temperature) vs temperature first.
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

from lab.analysis.decoding import teacher_forced_logits
from lab.core.config import PreflightConfig, load_registry
from lab.core.storage import RunStore
from lab.experiments.e3_predict import _item_categories, greedy_records, resolve_run

UNLIKELY = 0.01
CAT_ORDER = ["math", "qa", "extraction"]


def _filter(lp, setting: dict[str, Any]):
    """mlx-lm 0.32.2 make_sampler order: top-p (if 0 < p < 1), then top-k (if k > 0), on untempered log-probs."""
    from mlx_lm.sample_utils import apply_top_k, apply_top_p

    p, k = setting.get("top_p", 1.0), setting.get("top_k", 0)
    if 0 < p < 1.0:
        lp = apply_top_p(lp, p)
    if k > 0:
        lp = apply_top_k(lp, k)
    return lp


def step_risk(logits, settings: list[dict[str, Any]], top_ps=(0.5, 0.9), t_desc: float = 1.3,
              unlikely: float = UNLIKELY, chunk: int = 128) -> dict[str, Any]:
    """Per step: mass on unlikely tokens for every setting, entropy (T = 1), nucleus size for each top-p under the
    stock order and with temperature t_desc applied first."""

    import mlx.core as mx

    n = logits.shape[0]
    mass = {s["name"]: [] for s in settings}
    out: dict[str, list] = {"entropy": [], "p_top1": [],
                            **{f"nucleus_{q:g}": [] for q in top_ps}, **{f"nucleus_{q:g}_tfirst": [] for q in top_ps}}
    for a in range(0, n, chunk):
        z = logits[a:a + chunk].astype(mx.float32)
        lp = z - mx.logsumexp(z, axis=-1, keepdims=True)
        p1 = mx.exp(lp)
        junk = p1 < unlikely
        cols = {"entropy": -(p1 * lp).sum(axis=-1), "p_top1": p1.max(axis=-1)}
        zt = lp / t_desc
        lpt = zt - mx.logsumexp(zt, axis=-1, keepdims=True)
        from mlx_lm.sample_utils import apply_top_p
        for q in top_ps:
            cols[f"nucleus_{q:g}"] = mx.isfinite(apply_top_p(lp, q)).sum(axis=-1)
            cols[f"nucleus_{q:g}_tfirst"] = mx.isfinite(apply_top_p(lpt, q)).sum(axis=-1)
        for s in settings:
            f = _filter(lp, s) / s["temperature"]
            q = mx.softmax(f, axis=-1)
            cols["mass:" + s["name"]] = (q * junk).sum(axis=-1)
        mx.eval(cols)
        for k, v in cols.items():
            (mass[k[5:]] if k.startswith("mass:") else out[k]).extend(np.array(v).tolist())
    m = {k: np.clip(np.array(v), 0.0, 1.0) for k, v in mass.items()}
    return {**out, "mass": {k: v.tolist() for k, v in m.items()},
            "expected": {k: float(v.sum()) for k, v in m.items()},
            "p_any": {k: float(1.0 - np.exp(np.log1p(-np.minimum(v, 1 - 1e-12)).sum())) for k, v in m.items()}}


# --- measurement (needs the model) --------------------------------------------------------------

def run_e4_predict(config_path: Path, *, log: Callable[[str], None] = print, allow_battery: bool = False) -> Path:
    import mlx.core as mx
    from mlx_lm import load

    from lab.core.environment import capture_environment
    from lab.core.preflight import run_preflight
    from lab.runtimes.mlx_runtime import resolve_model_path

    cfg = yaml.safe_load(Path(config_path).read_text())
    pre = run_preflight(PreflightConfig(), allow_battery=allow_battery)
    for w in pre.warnings:
        log(f"WARNING: {w}")
    src = resolve_run(cfg["source_run"])
    recs = [r for r in greedy_records(src) if r["model_id"] == cfg["model"]]
    if not recs:
        raise SystemExit(f"{cfg['model']} is not in {src.name}")
    cats = _item_categories(src)
    store = RunStore.create(cfg["name"])
    cfg_hash = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]
    store.write_config(cfg, cfg_hash)
    log(f"run {store.run_id}  (config {cfg_hash}, source {src.name}, {len(recs)} answers)")
    env = capture_environment({"preflight": {"on_ac_power": pre.on_ac_power,
                                             "background_cpu_percent": pre.background_cpu_percent,
                                             "warnings": pre.warnings}})
    t0 = time.perf_counter()
    model, tok = load(str(resolve_model_path(load_registry().get(cfg["model"]))))
    for r in recs:
        prompt_ids = tok.encode(r["rendered_prompt"], add_special_tokens=False)
        if len(prompt_ids) != r["prompt_tokens"]:
            raise SystemExit(f"{r['prompt_id']}: prompt re-tokenizes to {len(prompt_ids)} tokens, "
                             f"generation saw {r['prompt_tokens']}")
        st = step_risk(teacher_forced_logits(model, prompt_ids, r["output_token_ids"]), cfg["settings"],
                       unlikely=cfg.get("unlikely", UNLIKELY))
        store.append({"run_id": store.run_id, "record_id": r["prompt_id"], "model_id": cfg["model"],
                      "prompt_id": r["prompt_id"], "category": cats[r["prompt_id"]], "n_tokens": len(r["output_token_ids"]),
                      **{k: ([round(x, 6) for x in v] if isinstance(v, list) else v) for k, v in st.items() if k != "mass"},
                      "mass": {k: [round(x, 6) for x in v] for k, v in st["mass"].items()}})
        mx.clear_cache()
    env["elapsed_s"] = time.perf_counter() - t0
    store.write_json("environment.json", env)
    report = render(store.run_dir)
    log(f"report: {report}  ({env['elapsed_s']:.0f}s)")
    return store.run_dir


# --- analysis and report (stored files only) ----------------------------------------------------

def predictions(df: pd.DataFrame, settings: list[dict[str, Any]]) -> dict[str, Any]:
    names = [s["name"] for s in settings]
    out: dict[str, Any] = {"settings": settings, "risk": {}, "order": []}
    for name in names:
        row = {"all": {"expected": float(df["expected"].map(lambda d: d[name]).mean()),
                       "p_any": float(df["p_any"].map(lambda d: d[name]).mean())}}
        for c, g in df.groupby("category"):
            row[c] = {"expected": float(g["expected"].map(lambda d: d[name]).mean()),
                      "p_any": float(g["p_any"].map(lambda d: d[name]).mean())}
        out["risk"][name] = row
    out["order"] = sorted(names, key=lambda n: -out["risk"][n]["all"]["expected"])    # highest risk first
    return out


def descriptive(df: pd.DataFrame, bins=(0, 0.1, 0.5, 1.0, 2.0, np.inf)) -> pd.DataFrame:
    """Nucleus size by entropy band (all steps of all answers)."""
    steps = pd.DataFrame({k: np.concatenate([np.asarray(v, float) for v in df[k]])
                          for k in ("entropy", "nucleus_0.5", "nucleus_0.9", "nucleus_0.5_tfirst", "nucleus_0.9_tfirst")})
    steps["band"] = pd.cut(steps["entropy"], bins=list(bins), right=False)
    g = steps.groupby("band", observed=True)
    return pd.DataFrame({"steps": g.size(), "share": g.size() / len(steps),
                         **{f"median_{k}": g[k].median() for k in ("nucleus_0.5", "nucleus_0.9", "nucleus_0.5_tfirst",
                                                                     "nucleus_0.9_tfirst")},
                         "one_token_0.9": g["nucleus_0.9"].apply(lambda x: float((x == 1).mean()))}).reset_index()


def nucleus_chart(df: pd.DataFrame, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from lab.analysis.report import GRID, INK, INK2
    from lab.analysis.scaling import _style

    floor = 1e-4                                   # entropies below this are drawn in the first bin
    ent = np.maximum(np.concatenate([np.asarray(v, float) for v in df["entropy"]]), floor)
    edges = np.geomspace(floor, ent.max() * 1.0001, 17)
    mids = np.sqrt(edges[1:] * edges[:-1])
    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=150)
    series = [("nucleus_0.9", "top-p 0.9 (mlx-lm order: same at every T)", "#257de0", "-"),
              ("nucleus_0.5", "top-p 0.5 (mlx-lm order)", "#8fb8ee", "-"),
              ("nucleus_0.9_tfirst", "top-p 0.9 if T = 1.3 were applied first", "#257de0", "--")]
    for key, label, color, ls in series:
        v = np.concatenate([np.asarray(x, float) for x in df[key]])
        idx = np.clip(np.digitize(ent, edges[1:-1]), 0, len(mids) - 1)
        ok = [i for i in range(len(mids)) if (idx == i).sum() >= 20]          # skip near-empty bins
        med = [np.median(v[idx == i]) for i in ok]
        ax.plot(mids[ok], med, color=color, ls=ls, lw=2, marker="o", ms=3.5, label=label)
    for k, color in ((10, "#f47230"), (40, "#c4501a")):
        ax.axhline(k, color=color, lw=1.5, ls=":", label=f"top-k {k} (fixed)")
    ax.set_yscale("log")
    ax.set_xscale("log")
    ax.set_ylim(0.8, 70)
    ax.set_xlabel("Entropy of the next-token distribution at the step (nats, T = 1; bins with ≥ 20 steps)",
                  color=INK2, fontsize=9)
    ax.set_ylabel("Tokens the filter keeps (median)", color=INK2, fontsize=9)
    ax.set_title("E4: top-p adapts to the model's certainty, top-k does not (1.5B, its greedy answers)",
                 color=INK, fontsize=10, loc="left")
    _style(ax, INK2, GRID)
    ax.legend(frameon=False, fontsize=7.5, labelcolor=INK, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def render(run_dir: Path) -> Path:
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    if "config" in cfg and "settings" not in cfg:
        cfg = cfg["config"]
    df = pd.DataFrame([json.loads(l) for l in (run_dir / "records.jsonl").read_text(encoding="utf-8").split("\n")
                       if l.strip()])
    pred = predictions(df, cfg["settings"])
    desc = descriptive(df)
    pred["descriptive"] = desc.astype({"band": str}).to_dict(orient="records")
    (run_dir / "predictions.json").write_text(json.dumps(pred, indent=2, default=float))
    nucleus_chart(df, run_dir / "nucleus_vs_entropy.png")

    names = [s["name"] for s in cfg["settings"]]
    cats = [c for c in CAT_ORDER if c in set(df["category"])]
    L = [f"# E4 Part A: risk of an unlikely token, before the sampling run: {run_dir.name}", "",
         "*Generated by `lab e4-predict` from stored files. Do not edit.*", "",
         f"- Source: greedy run `{cfg['source_run']}`, {cfg['model']}, {len(df)} answers "
         f"({', '.join(f'{c} {int((df.category == c).sum())}' for c in cats)}). One forward pass per answer recomputes "
         "every step's next-token distribution (float32).",
         f"- Unlikely token: probability < {cfg.get('unlikely', UNLIKELY):.0%} at T = 1 before any filter. Each setting is "
         "applied as mlx-lm 0.32.2 samples: top-p / top-k on the untempered log-probs (mlx-lm's own functions), then "
         "softmax(· / T).",
         "- Risk = expected number of unlikely tokens per answer = Σ over steps of the mass the sampler puts on unlikely "
         "tokens. Along the greedy path, so a lower bound: after a derailment the distributions get flatter.", "",
         "## Predicted risk per setting (H4.3 compares this order with the measured unreadable share)", "",
         "| Setting | Expected unlikely tokens per answer: all | " + " | ".join(cats) +
         " | P(at least one): all | " + " | ".join(cats) + " |",
         "|---|---|" + "---|" * len(cats) + "---|" + "---|" * len(cats)]
    for n in names:
        r = pred["risk"][n]
        L.append(f"| {n} | **{r['all']['expected']:.2f}** | " + " | ".join(f"{r[c]['expected']:.2f}" for c in cats) +
                 f" | {r['all']['p_any']:.2f} | " + " | ".join(f"{r[c]['p_any']:.2f}" for c in cats) + " |")
    L += ["", f"Predicted order, highest risk first: **{' > '.join(pred['order'])}**.", "",
          "## Descriptive: how many tokens each filter keeps", "",
          "![nucleus vs entropy](nucleus_vs_entropy.png)", "",
          "| Entropy band (nats) | Share of steps | Median kept, top-p 0.5 | Median kept, top-p 0.9 | Steps where top-p 0.9 "
          "keeps 1 token | Median kept, top-p 0.9 with T = 1.3 first |", "|---|---|---|---|---|---|"]
    for _, r in desc.iterrows():
        L.append(f"| {r['band']} | {r['share']:.1%} | {r['median_nucleus_0.5']:.0f} | {r['median_nucleus_0.9']:.0f} | "
                 f"{r['one_token_0.9']:.0%} | {r['median_nucleus_0.9_tfirst']:.0f} |")
    ent = np.concatenate([np.asarray(v, float) for v in df["entropy"]])
    n09 = np.concatenate([np.asarray(v, float) for v in df["nucleus_0.9"]])
    L += ["", f"- Over all {len(ent):,} steps, top-p 0.9 keeps a single token at {np.mean(n09 == 1):.0%} of them; top-k "
          "keeps 10 or 40 at every step.",
          "- mlx-lm filters before applying temperature, so its top-p set is the same at every T; temperature only "
          "reweights the survivors. Applying T = 1.3 first would enlarge the set (last column)."]
    (run_dir / "report.md").write_text("\n".join(L) + "\n")
    return run_dir / "report.md"
