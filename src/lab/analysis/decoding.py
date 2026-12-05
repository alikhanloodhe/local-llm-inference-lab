"""Decoding measurements (M4, DESIGN.md §8 E3/E4): the model's next-token probabilities and diversity metrics.

The model gives a score (logit) z_i for every vocabulary token at every step. Temperature T turns them into
probabilities p_T(i) = exp(z_i / T) / Σ_j exp(z_j / T) (softmax). Example with z = (2, 1, 0):
- T = 1:   exp(2), exp(1), exp(0) = 7.39, 2.72, 1.00 -> p = 0.665, 0.245, 0.090
- T = 0.5: z / T = (4, 2, 0) -> p = 0.867, 0.117, 0.016 (sharper)
- T = 2:   z / T = (1, 0.5, 0) -> p = 0.506, 0.307, 0.186 (flatter)

Probabilities are recomputed after generation with one forward pass over prompt + answer (teacher forcing),
so generation timings stay clean and any statistic can be added later without re-generating (user's choice D1).

H3.2 prediction: sampling at temperature T repeats the greedy answer y only if it draws y_t at every step,
so P(identical) = Π_t p_T(y_t | y_<t), i.e. exp(Σ_t log p_T(y_t)). The product includes the final EOS token
(the sample must also stop where greedy stopped); an answer cut at max_tokens has no EOS factor.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Sequence

import numpy as np

TOP_PS = (0.5, 0.9)


# --- per-step statistics (MLX) ------------------------------------------------------------------

def teacher_forced_logits(model, prompt_ids: Sequence[int], out_ids: Sequence[int]):
    """Logits that predicted each output token: shape (len(out_ids), vocab).

    Input = prompt + answer without its last token; position len(prompt) - 1 predicts out_ids[0]."""

    import mlx.core as mx

    x = mx.array(list(prompt_ids) + list(out_ids[:-1]))[None]
    return model(x)[0, len(prompt_ids) - 1:]


def step_stats(logits, tokens: Sequence[int], temps: Sequence[float], top_ps: Sequence[float] = TOP_PS,
               chunk: int = 256) -> dict[str, Any]:
    """Statistics of each step's next-token distribution, for the given (generated) tokens.

    Per step (T = 1, the model's own distribution): probability of the generated token, the two largest
    probabilities, entropy in nats, whether the generated token is the arg-max, and the nucleus size for
    each p (mlx-lm's rule: a token is kept if the tokens ranked above it hold less than p of the mass).
    Per temperature: Σ_t log p_T(token_t) and the mean entropy of p_T."""

    import mlx.core as mx

    n = len(tokens)
    tok = mx.array(list(tokens))
    out: dict[str, list] = {k: [] for k in ("p_token", "p_top1", "p_top2", "entropy", "is_argmax",
                                             *(f"nucleus_{p:g}" for p in top_ps))}
    logp_sum = {t: 0.0 for t in temps}
    ent_sum = {t: 0.0 for t in temps}
    for s in range(0, n, chunk):
        z = logits[s:s + chunk].astype(mx.float32)
        tk = tok[s:s + chunk]
        lp = z - mx.logsumexp(z, axis=-1, keepdims=True)
        p = mx.exp(lp)
        lp_tok = mx.take_along_axis(lp, tk[:, None], axis=-1)[:, 0]
        srt = -mx.sort(-p, axis=-1)                          # probabilities, largest first
        above = mx.cumsum(srt, axis=-1) - srt                # mass held by higher-ranked tokens
        ent = -(p * lp).sum(axis=-1)
        cols = {"p_token": mx.exp(lp_tok), "p_top1": srt[:, 0], "p_top2": srt[:, 1], "entropy": ent,
                "is_argmax": mx.argmax(z, axis=-1) == tk}
        for q in top_ps:
            cols[f"nucleus_{q:g}"] = (above < q).sum(axis=-1)
        for t in temps:
            zt = z / t
            lpt = zt - mx.logsumexp(zt, axis=-1, keepdims=True)
            logp_sum[t] += float(mx.take_along_axis(lpt, tk[:, None], axis=-1).sum())
            ent_sum[t] += float(-(mx.exp(lpt) * lpt).sum())
        mx.eval(cols)
        for k, v in cols.items():
            out[k].extend(np.array(v).tolist())
    return {**out, "logp_sum": {str(t): logp_sum[t] for t in temps},
            "entropy_mean": {str(t): ent_sum[t] / n for t in temps}}


# --- H3.2: probability of repeating the greedy answer -------------------------------------------

def predicted_identical(logp_sums: np.ndarray, n_seeds: int, n_sim: int = 10000, seed: int = 0) -> dict[str, float]:
    """logp_sums: Σ log p_T(greedy tokens) per item. Expected share of samples identical to greedy, and the
    95% interval of the share that n_seeds samples per item would show if the prediction is exactly right
    (each item: Binomial(n_seeds, P_i), simulated)."""

    p = np.exp(np.asarray(logp_sums, dtype=float))
    rng = np.random.default_rng(seed)
    share = rng.binomial(n_seeds, p, size=(n_sim, len(p))).sum(axis=1) / (n_seeds * len(p))
    return {"expected": float(p.mean()), "lo": float(np.percentile(share, 2.5)),
            "hi": float(np.percentile(share, 97.5)), "n_items": int(len(p)), "n_seeds": n_seeds}


# --- statistics over items ----------------------------------------------------------------------

def stratified_bootstrap_diff(a: np.ndarray, b: np.ndarray, strata: Sequence[str], n: int, seed: int) -> np.ndarray:
    """Draws of mean(a - b), resampling items with replacement within each stratum (paired: same items)."""

    d = np.asarray(a, float) - np.asarray(b, float)
    strata = np.asarray(strata)
    rng = np.random.default_rng(seed)
    total = np.zeros(n)
    for s in np.unique(strata):
        ds = d[strata == s]
        total += ds[rng.integers(0, len(ds), size=(n, len(ds)))].sum(axis=1)
    return total / len(d)


# --- diversity (used from Task 2 on) ------------------------------------------------------------

def identical_share(texts: Sequence[str], reference: str) -> float:
    return sum(t == reference for t in texts) / len(texts)


def distinct_outputs(texts: Sequence[str]) -> int:
    return len(set(texts))


def first_divergence(a: Sequence[int], b: Sequence[int]) -> int | None:
    """Index of the first differing token; None if identical. A strict prefix diverges where it ends."""

    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def majority_vote(answers: Sequence[Any]) -> Any:
    """Most frequent answer, ignoring None (no answer found). Ties: the answer that appeared first (lowest seed),
    fixed before any sampling run. None if no sample gave an answer."""

    valid = [a for a in answers if a is not None]
    if not valid:
        return None
    counts = Counter(valid)
    best = max(counts.values())
    return next(a for a in valid if counts[a] == best)
