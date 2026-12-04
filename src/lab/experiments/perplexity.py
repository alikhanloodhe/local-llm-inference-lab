"""E2 perplexity (M3 Task 6b, docs/DESIGN.md §8 E2, H2.6a-c): `lab ppl <config>`.

Perplexity = exp(mean negative log-likelihood of the true next token) over a fixed text.
Example: true-token probabilities 0.5, 0.25, 0.125 -> -ln p = 0.693, 1.386, 2.079 -> mean 1.386
-> perplexity e^1.386 = 4 ("as unsure as a uniform choice among 4 tokens"). Lower is better.

Protocol: WikiText-2 raw test split (pinned revision), rows joined as stored, tokenized once with the
Qwen2.5 tokenizer (identical across sizes and quantizations; checked), the first `n_windows` non-overlapping
windows of `window` tokens. In a window of L tokens, positions 0..L-2 predict tokens 1..L-1: L-1 scored
tokens, each with at most L-1 tokens of context (no context crosses a window boundary).

Prediction (H2.6b), computed before any model is loaded: rounding noise is independent of the loss
gradient, so its first-order effect on the loss averages to ~0 and the increase in mean NLL is
second-order, proportional to the noise power (mean squared weight error). The ratio
ΔNLL(3-bit) / ΔNLL(4-bit) is therefore predicted as MSE(3-bit) / MSE(4-bit), measured on the bf16 weights.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import yaml

from lab.core.config import ROOT, PreflightConfig, load_registry
from lab.core.storage import RunStore, results_root

NOISE_LAYERS = (0, 7, 14, 21, 27)
LINEAR = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


# --- data ---------------------------------------------------------------------------------------

def dataset_path(ds: dict[str, Any]) -> Path:
    return ROOT / "datasets" / "raw" / ds["local_dir"] / ds["file"]


def download(ds: dict[str, Any]) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(ds["repo"], ds["file"], repo_type="dataset", revision=ds["revision"],
                                local_dir=ROOT / "datasets" / "raw" / ds["local_dir"]))


def load_text(ds: dict[str, Any]) -> str:
    path = dataset_path(ds)
    if not path.exists():
        raise SystemExit(f"{path} not found: run `lab ppl <config> --download` first")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != ds["sha256"]:
        raise SystemExit(f"{path}: sha256 {digest} does not match the config's {ds['sha256']}")
    return "".join(pd.read_parquet(path)["text"].tolist())     # rows already end in "\n"


def make_windows(tokens: list[int], window: int, n_windows: int) -> list[list[int]]:
    if len(tokens) < window * n_windows:
        raise ValueError(f"text has {len(tokens)} tokens, need {window * n_windows}")
    return [tokens[i * window:(i + 1) * window] for i in range(n_windows)]


def token_hash(tokens: list[int]) -> str:
    return hashlib.sha256(np.asarray(tokens, dtype=np.int64).tobytes()).hexdigest()[:16]


# --- model side ---------------------------------------------------------------------------------

def window_nll(model, tokens: list[int]) -> tuple[float, int]:
    """Sum of -ln p(true next token) over the window, and the number of scored tokens (L-1)."""

    import mlx.core as mx

    x = mx.array(tokens)[None]
    logits = model(x[:, :-1]).astype(mx.float32)                     # (1, L-1, vocab)
    logz = mx.logsumexp(logits, axis=-1)
    true = mx.take_along_axis(logits, x[:, 1:, None], axis=-1)[..., 0]
    nll = mx.sum(logz - true)
    mx.eval(nll)
    return float(nll.item()), len(tokens) - 1


def quant_noise(bf16_dir: Path, bits: list[int], group_size: int = 64,
                layers: tuple[int, ...] = NOISE_LAYERS) -> dict[int, float]:
    """Relative mean squared rounding error sum((W - Q(W))^2) / sum(W^2) of MLX affine quantization,
    on every linear weight of the sampled layers (the same mx.quantize mlx_lm.convert uses)."""

    import mlx.core as mx

    index = json.loads((bf16_dir / "model.safetensors.index.json").read_text())["weight_map"]
    names = [f"model.layers.{i}.{blk}.{p}.weight" for i in layers
             for blk, ps in (("self_attn", LINEAR[:4]), ("mlp", LINEAR[4:])) for p in ps]
    shards: dict[str, dict] = {}
    err = {b: 0.0 for b in bits}
    power = 0.0
    for name in names:
        shard = index[name]
        if shard not in shards:
            shards[shard] = mx.load(str(bf16_dir / shard))
        w = shards[shard][name]
        w32 = w.astype(mx.float32)
        power += float(mx.sum(w32 * w32).item())
        for b in bits:
            q = mx.dequantize(*mx.quantize(w, group_size=group_size, bits=b), group_size=group_size, bits=b)
            d = q.astype(mx.float32) - w32
            err[b] += float(mx.sum(d * d).item())
    return {b: err[b] / power for b in bits}


# --- statistics ---------------------------------------------------------------------------------

def mean_nll(df: pd.DataFrame) -> pd.Series:
    g = df.groupby("model_id")
    return g.nll_sum.sum() / g.n_tokens.sum()


def bootstrap(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Paired bootstrap over windows: every model on the same resampled windows. Rows = draws."""

    nll = df.pivot(index="window", columns="model_id", values="nll_sum")
    cnt = df.pivot(index="window", columns="model_id", values="n_tokens")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(nll), size=(n, len(nll)))
    a, c = nll.to_numpy(), cnt.to_numpy()
    return pd.DataFrame(a[idx].sum(axis=1) / c[idx].sum(axis=1), columns=nll.columns)


def ci(x: pd.Series | np.ndarray) -> tuple[float, float]:
    return float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))


def verdicts(point: pd.Series, draws: pd.DataFrame, pred: dict[str, Any], tests: dict[str, Any]) -> dict[str, dict]:
    out: dict[str, dict] = {}

    # H2.6a: strict ordering of point estimates in every family.
    orders = tests["H2.6a"]
    strict = all(all(point[a] < point[b] for a, b in zip(o, o[1:])) for o in orders)
    loose = all(point[o[-1]] == max(point[m] for m in o) and point[o[1]] <= min(point[m] for m in o[1:]) for o in orders)
    out["H2.6a"] = {"verdict": "supported" if strict else "partly supported" if loose else "not supported",
                    "evidence": "; ".join(" < ".join(f"{m} {math.exp(point[m]):.3f}" for m in o) for o in orders)}

    # H2.6b: ΔNLL(3)/ΔNLL(4) within a factor 2 of the predicted noise-power ratio.
    ref, q4, q3 = tests["H2.6b"]["reference"], tests["H2.6b"]["q4"], tests["H2.6b"]["q3"]
    d4, d3 = point[q4] - point[ref], point[q3] - point[ref]
    ratio = d3 / d4 if d4 > 0 else float("inf")
    r_draws = (draws[q3] - draws[ref]) / (draws[q4] - draws[ref])
    p = pred["noise_ratio_3_over_4"]
    lo, hi = p / 2, p * 2
    v = ("supported" if lo <= ratio <= hi else "partly supported" if ratio > 1 and d4 > 0 else "not supported")
    r_lo, r_hi = ci(r_draws)
    out["H2.6b"] = {"verdict": v, "ratio": ratio, "ci": (r_lo, r_hi), "predicted": p, "band": (lo, hi),
                    "evidence": f"ΔNLL 3-bit {d3:+.4f} / 4-bit {d4:+.4f} = {ratio:.2f} (CI {r_lo:.2f} to {r_hi:.2f}); "
                                f"predicted {p:.2f}, band {lo:.2f}–{hi:.2f}"}

    # H2.6c: 7B 4-bit has lower NLL than 3B bf16 (paired CI of the difference below 0).
    big, small = tests["H2.6c"]
    d = point[big] - point[small]
    dl, dh = ci(draws[big] - draws[small])
    v = "supported" if dh < 0 else "partly supported" if d < 0 else "not supported"
    out["H2.6c"] = {"verdict": v, "evidence": f"ΔNLL {big} − {small} = {d:+.4f} (CI {dl:+.4f} to {dh:+.4f}); "
                                              f"perplexity {math.exp(point[big]):.3f} vs {math.exp(point[small]):.3f}"}
    return out


# --- report ---------------------------------------------------------------------------------------

RULES = {
    "H2.6a": "perplexity strictly increases as bits fall, in both families (point estimates)",
    "H2.6b": "ΔNLL(7B 3-bit) / ΔNLL(7B 4-bit) within a factor 2 of the measured noise-power ratio MSE(3)/MSE(4)",
    "H2.6c": "7B 4-bit has lower NLL than 3B bf16: supported if the paired CI of the difference is below 0",
}


def chart(point: pd.Series, draws: pd.DataFrame, cfg: dict[str, Any], out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pos = {3: 0, 4: 1, 6: 2, 8: 3, 16: 4}
    colors = {"7B": "#2a78d6", "3B": "#eb6e2d"}
    fig, ax = plt.subplots(figsize=(9, 5.2), dpi=120)
    for fam, f in cfg["families"].items():
        ms = sorted(f["models"], key=lambda m: f["bits"][m])
        xs = [pos[f["bits"][m]] for m in ms]
        ys = [math.exp(point[m]) for m in ms]
        lo = [math.exp(point[m]) - math.exp(ci(draws[m])[0]) for m in ms]
        hi = [math.exp(ci(draws[m])[1]) - math.exp(point[m]) for m in ms]
        ax.errorbar(xs, ys, yerr=[lo, hi], color=colors[fam], lw=2, marker="o", ms=7, capsize=0,
                    elinewidth=2, ecolor=colors[fam] + "66", label=f"{fam} (local conversions)",
                    markeredgecolor="white", markeredgewidth=1.5)
        ax.annotate(fam, (xs[-1], ys[-1]), textcoords="offset points", xytext=(10, 0), ha="left", va="center")
        for m in f.get("side", []):
            if m in point:
                ax.plot(pos[f["bits"][m]] + 0.06, math.exp(point[m]), "o", ms=9, mfc="white", mec=colors[fam], mew=2)
    ax.plot([], [], "o", ms=9, mfc="white", mec="#666", mew=2, label="mlx-community 4-bit (float16 scales)")
    ax.set_xticks(list(pos.values()), ["3-bit", "4-bit", "6-bit", "8-bit", "bf16"])
    ax.set_xlim(-0.3, 4.45)
    ax.set_xlabel("Weight precision", color="#555")
    ax.set_ylabel("Perplexity on WikiText-2 (lower is better)", color="#555")
    fig.suptitle(f"Perplexity vs weight precision, Qwen2.5 7B and 3B", x=0.085, ha="left", fontsize=14)
    ax.set_title(f"{cfg['n_windows']} windows × {cfg['window']} tokens. Bars: each model's 95% CI (mostly window difficulty);\n"
                 "paired differences are far tighter, see the table",
                 loc="left", fontsize=10, color="#666")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6")
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def render(run_dir: Path) -> Path:
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    pred = json.loads((run_dir / "predictions.json").read_text())
    df = pd.DataFrame(list(RunStore(run_dir).records()))
    point = mean_nll(df)
    draws = bootstrap(df, cfg["bootstrap"]["n"], cfg["bootstrap"]["seed"])
    v = verdicts(point, draws, pred, cfg["tests"])
    chart(point, draws, cfg, run_dir / "perplexity_vs_bits.png")

    lines = [f"# E2 perplexity report: {run_dir.name}", "",
             "*Generated by `lab ppl` from records.jsonl and predictions.json. Do not edit.*", "",
             f"- Text: WikiText-2 raw test (`{cfg['dataset']['repo']}` @ `{cfg['dataset']['revision'][:12]}`), "
             f"first {cfg['n_windows']} non-overlapping windows of {cfg['window']} tokens "
             f"({df.groupby('model_id').n_tokens.sum().iloc[0]:,} scored tokens per model; token hash `{pred['token_hash']}`).",
             "- NLL = mean −ln p(true next token), in nats. Perplexity = e^NLL. CIs: paired bootstrap over windows "
             f"({cfg['bootstrap']['n']:,} draws, seed {cfg['bootstrap']['seed']}).", "",
             "## Prediction (written before the run)", "",
             "Relative mean squared rounding error of MLX affine quantization (group 64, bf16 scales), "
             f"on all linear weights of 7B layers {', '.join(map(str, pred['noise_layers']))}:", "",
             "| Bits | MSE / mean W² | RMS error | ratio to 4-bit |", "|---|---|---|---|"]
    mse = {int(k): x for k, x in pred["noise_mse"].items()}
    for b in sorted(mse, reverse=True):
        lines.append(f"| {b} | {mse[b]:.2e} | {math.sqrt(mse[b]):.1%} | {mse[b] / mse[4]:.3f} |")
    lines += ["", f"Predicted ΔNLL(3-bit) / ΔNLL(4-bit) = MSE ratio = **{pred['noise_ratio_3_over_4']:.2f}**.", "",
              "## Hypotheses (rules written before the run, DESIGN.md §8 E2)", "",
              "| Hypothesis | Rule | Verdict | Evidence |", "|---|---|---|---|"]
    for h, r in v.items():
        lines.append(f"| {h} | {RULES[h]} | **{r['verdict']}** | {r['evidence']} |")
    lines += ["", "![perplexity vs bits](perplexity_vs_bits.png)", "",
              "## Per model", "",
              "| Model | Bits | NLL (nats) | Perplexity (95% CI) | ΔNLL vs bf16 (95% CI) | ΔNLL / ΔNLL(4-bit) | predicted (MSE ratio) | s per window |",
              "|---|---|---|---|---|---|---|---|"]
    secs = df.groupby("model_id").seconds.median()
    summary: dict[str, Any] = {"verdicts": v, "models": {}}
    for fam, f in cfg["families"].items():
        ref = f["reference"]
        q4 = next((m for m in f["models"] if f["bits"][m] == 4), None)
        d4 = point[q4] - point[ref] if q4 else None
        for m in sorted(f["models"] + [s for s in f.get("side", []) if s in point], key=lambda m: -f["bits"][m]):
            b = f["bits"][m]
            plo, phi = ci(draws[m])
            if m == ref:
                delta, rel, prd = "reference", "–", "–"
            else:
                d = point[m] - point[ref]
                dlo, dhi = ci(draws[m] - draws[ref])
                delta = f"{d:+.4f} ({dlo:+.4f} to {dhi:+.4f})"
                rel = f"{d / d4:.3f}" if d4 else "–"
                prd = f"{mse[b] / mse[4]:.3f}" if b in mse else "–"
            side = " (side)" if m in f.get("side", []) else ""
            lines.append(f"| {m}{side} | {b} | {point[m]:.4f} | **{math.exp(point[m]):.3f}** "
                         f"({math.exp(plo):.3f} to {math.exp(phi):.3f}) | {delta} | {rel} | {prd} | {secs[m]:.2f} |")
            summary["models"][m] = {"bits": b, "nll": point[m], "perplexity": math.exp(point[m]),
                                    "ci": [math.exp(plo), math.exp(phi)]}
    lines += ["", "## Notes and limitations", "",
              "- The models are instruction-tuned and scored on raw Wikipedia text with no chat template, so absolute "
              "perplexities are higher than published base-model numbers. Only differences between models are used.",
              f"- Context restarts every {cfg['window']} tokens (non-overlapping windows): the first tokens of a window "
              "have little context, which raises every model's NLL by a similar amount. A sliding window would lower "
              "all values but cost ~2× the time.",
              "- Windows are consecutive pieces of the same articles, so they are not fully independent; the bootstrap "
              "CIs are somewhat too narrow.",
              "- The noise-power prediction uses 5 of 28 layers; sampled layers were fixed before the run.", ""]
    (run_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=float) + "\n")
    return run_dir / "report.md"


# --- run --------------------------------------------------------------------------------------

def run_perplexity(config_path: Path, *, log: Callable[[str], None] = print, allow_battery: bool = False) -> Path:
    import mlx.core as mx
    from mlx_lm import load

    from lab.core.environment import capture_environment
    from lab.core.preflight import run_preflight
    from lab.runtimes.mlx_runtime import resolve_model_path

    cfg = yaml.safe_load(config_path.read_text())
    pre = run_preflight(PreflightConfig(), allow_battery=allow_battery)
    for w in pre.warnings:
        log(f"WARNING: {w}")
    registry = load_registry()
    models = [registry.get(m) for m in cfg["models"]]

    text = load_text(cfg["dataset"])
    store = RunStore.create(cfg["name"], cfg.get("results_root") and Path(cfg["results_root"]))
    cfg_out = {**cfg, "models_resolved": {m.id: {"repo": m.repo, "revision": m.revision, "path": str(m.path) if m.path else None,
                                                 "derived_from": m.derived_from} for m in models}}
    cfg_hash = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]
    store.write_config(cfg_out, cfg_hash)
    log(f"run {store.run_id}  (config {cfg_hash})")

    # Prediction first: rounding-noise power on the bf16 weights, before any model is loaded.
    ref_dir = resolve_model_path(registry.get(cfg["noise_reference"]))
    t0 = time.perf_counter()
    mse = quant_noise(ref_dir, [8, 6, 4, 3])
    pred = {"noise_reference": cfg["noise_reference"], "noise_layers": list(NOISE_LAYERS), "noise_mse": mse,
            "noise_ratio_3_over_4": mse[3] / mse[4], "rules": RULES}
    log(f"PREDICTION ({time.perf_counter() - t0:.1f}s): relative MSE " +
        ", ".join(f"{b}-bit {v:.2e}" for b, v in mse.items()) +
        f"; ΔNLL(3)/ΔNLL(4) predicted {pred['noise_ratio_3_over_4']:.2f} (supported in {pred['noise_ratio_3_over_4']/2:.2f}–"
        f"{pred['noise_ratio_3_over_4']*2:.2f})")

    env = capture_environment({"preflight": {"on_ac_power": pre.on_ac_power,
                                             "background_cpu_percent": pre.background_cpu_percent,
                                             "warnings": pre.warnings}})
    loads = []
    windows = None
    for i, m in enumerate(models, 1):
        t0 = time.perf_counter()
        model, tok = load(str(resolve_model_path(m)))
        mx.synchronize()
        load_s = time.perf_counter() - t0
        tokens = tok.encode(text)
        h = token_hash(tokens)
        if windows is None:
            windows = make_windows(tokens, cfg["window"], cfg["n_windows"])
            pred["token_hash"] = h
            pred["text_tokens"] = len(tokens)
            store.write_json("predictions.json", pred)
        elif h != pred["token_hash"]:
            raise SystemExit(f"{m.id}: tokenizer gives different tokens ({h} vs {pred['token_hash']})")
        loads.append({"model_id": m.id, "load_time_s": load_s})
        log(f"  model {i}/{len(models)}  {m.id}: loaded in {load_s:.2f}s")
        t_model = time.perf_counter()
        for w, toks in enumerate(windows):
            t1 = time.perf_counter()
            nll, n = window_nll(model, toks)
            store.append({"run_id": store.run_id, "record_id": f"{m.id}-{w}", "model_id": m.id, "window": w,
                          "nll_sum": nll, "n_tokens": n, "seconds": time.perf_counter() - t1})
        total = sum(r["nll_sum"] for r in store.records() if r["model_id"] == m.id)
        log(f"    {len(windows)} windows in {time.perf_counter() - t_model:.0f}s, "
            f"perplexity {math.exp(total / (len(windows) * (cfg['window'] - 1))):.3f}")
        del model
        mx.clear_cache()
    env["loads"] = loads
    store.write_json("environment.json", env)
    report = render(store.run_dir)
    log(f"report: {report}")
    return store.run_dir


def resolve_run(run: str) -> Path:
    p = Path(run)
    return p if p.is_dir() else results_root() / "runs" / run
