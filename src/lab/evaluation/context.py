"""Long-context prompt sets for M5 (E5, E6): `lab data build --name context_v1`.

Every prompt's length L is exact: the chat-rendered prompt (system + user + template tokens), tokenized the way the
MLX runtime tokenizes it, has exactly L tokens. Filler text is WikiText-2 raw test (the pinned E2 file), cut at token
boundaries from seeded random offsets, with the Qwen2.5 tokenizer (identical across sizes; the analysis re-checks the
recorded prompt_tokens of every generation).

Categories:
- context: filler + "Summarize the text above in detail." at L in LENGTHS, N_CONTEXT offsets each (E5 timing, E6 speed).
- needle: filler with "The secret code is XXXXXXX." inserted at a sentence end near 50% depth, then a question asking
  for the code (E6, H6.1). Codes: 7 characters from an alphabet without look-alikes (no 0/O, 1/I/L).
- cache: one fixed document followed by CACHE_QUESTIONS (E5, H5.6). The first prompt has exactly CACHE_L tokens; the
  others differ only after the document.
"""

from __future__ import annotations

import json
import random
from datetime import date
from typing import Any

import yaml

from lab.core.config import ROOT

NAME = "context_v1"
SEED = 20261201 + 50
SYSTEM_PROMPT = "You are a helpful assistant."
TOKENIZER_MODEL = "qwen7b-q4"
LENGTHS = [128, 512, 1024, 2048, 4096, 8192, 16384]
N_CONTEXT = 2
NEEDLE_LENGTHS = [1024, 4096, 16384]
N_NEEDLE = 30
DEPTH = 0.5
CACHE_L = 8192
SUMMARY = "Summarize the text above in detail."
NEEDLE_Q = "What is the secret code mentioned in the text above? Reply with the code only."
CACHE_QUESTIONS = [
    "What is the main topic of the text above? Answer in one sentence.",
    "List three names of people or places mentioned in the text above.",
    "Which years are mentioned in the text above?",
    "Summarize the last paragraph of the text above in one sentence.",
    "Give the text above a short title.",
]
CODE_ALPHABET = "ABCDEFGHJKMNPQRSTUVWXYZ23456789"


class Builder:
    def __init__(self, tokenizer, wiki_tokens: list[int]):
        self.tok = tokenizer
        self.wiki = wiki_tokens

    def n_tokens(self, user: str) -> int:
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]
        rendered = self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        return len(self.tok.encode(rendered, add_special_tokens=False))

    def filler(self, offset: int, k: int) -> str:
        return self.tok.decode(self.wiki[offset:offset + k]).strip()

    def exact(self, offset: int, L: int, make_user) -> tuple[str, int]:
        """User text of exactly L rendered tokens: adjust the filler token count k until it fits. make_user(k)."""
        k = L - self.n_tokens(make_user(0)[0])               # first guess: one filler token per missing token
        seen = set()
        for _ in range(40):
            user, extra = make_user(k)
            n = self.n_tokens(user)
            if n == L:
                return user, extra
            if k in seen:                                   # oscillating at a merge boundary: try a nearby offset
                raise ValueError("no exact fit")
            seen.add(k)
            k += L - n
        raise ValueError("no exact fit")

    def fit(self, rng: random.Random, L: int, make_user) -> tuple[str, int, Any]:
        for _ in range(20):
            offset = rng.randrange(0, len(self.wiki) - L - 64)
            try:
                user, extra = self.exact(offset, L, lambda k: make_user(offset, k))
                return user, offset, extra
            except ValueError:
                continue
        raise RuntimeError(f"could not build an exact {L}-token prompt")


def needle_user(b: Builder, offset: int, k: int, code: str) -> tuple[str, float]:
    """Filler of k tokens with the needle after the first sentence end at or past DEPTH. Returns (text, depth)."""
    cut = round(k * DEPTH)
    for j in range(cut, min(k, cut + 50)):
        if "." in b.tok.decode([b.wiki[offset + j]]):
            cut = j + 1
            break
    head = b.tok.decode(b.wiki[offset:offset + cut]).strip()
    tail = b.tok.decode(b.wiki[offset + cut:offset + k]).strip()
    needle = f"The secret code is {code}."
    return f"{head} {needle} {tail}\n\n{NEEDLE_Q}", len(head) / max(1, len(head) + len(tail))


def build_context(name: str = NAME) -> dict[str, Any]:
    from transformers import AutoTokenizer

    from lab.core.config import load_registry
    from lab.evaluation.datasets import MANIFESTS, PROCESSED, item_hash
    from lab.experiments.perplexity import load_text
    from lab.runtimes.mlx_runtime import resolve_model_path

    ds = yaml.safe_load((ROOT / "configs/experiments/e2_perplexity.yaml").read_text())["dataset"]
    spec = load_registry().get(TOKENIZER_MODEL)
    tok = AutoTokenizer.from_pretrained(str(resolve_model_path(spec)), use_fast=True)
    b = Builder(tok, tok.encode(load_text(ds), add_special_tokens=False))
    rng = random.Random(SEED)
    items: list[dict[str, Any]] = []

    def add(item_id, category, L, user, gold):
        rec = {"id": item_id, "category": category, "split": "test", "stratum": str(L), "prompt": user,
               "gold": {"prompt_tokens": L, **gold}}
        rec["sha256"] = item_hash(rec)
        items.append(rec)

    for L in LENGTHS:
        for i in range(N_CONTEXT):
            user, off, _ = b.fit(rng, L, lambda o, k: (f"{b.filler(o, k)}\n\n{SUMMARY}", None))
            add(f"ctx-{L}-{i}", "context", L, user, {"offset": off})
    for L in NEEDLE_LENGTHS:
        for i in range(N_NEEDLE):
            code = "".join(rng.choice(CODE_ALPHABET) for _ in range(7))
            user, off, depth = b.fit(rng, L, lambda o, k, c=code: needle_user(b, o, k, c))
            add(f"needle-{L}-{i:02d}", "needle", L, user, {"answer": code, "offset": off, "depth": round(depth, 4)})
    doc_user, off, _ = b.fit(rng, CACHE_L, lambda o, k: (f"{b.filler(o, k)}\n\n{CACHE_QUESTIONS[0]}", None))
    doc = doc_user[: -len(CACHE_QUESTIONS[0])]
    for i, q in enumerate(CACHE_QUESTIONS):
        user = doc + q
        add(f"cache-q{i}", "cache", b.n_tokens(user), user, {"offset": off, "document_chars": len(doc)})

    PROCESSED.mkdir(parents=True, exist_ok=True)
    (PROCESSED / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in items))
    counts: dict[str, dict[str, int]] = {}
    for r in items:
        counts.setdefault(r["category"], {"total": 0, "dev": 0})["total"] += 1
    manifest = {
        "name": name, "built": date.today().isoformat(), "seed": SEED,
        "sources": {"wikitext": {k: ds[k] for k in ("repo", "revision", "file", "sha256")}},
        "tokenizer": {"model": TOKENIZER_MODEL, "repo": spec.repo, "revision": spec.revision},
        "system_prompt": SYSTEM_PROMPT, "lengths": LENGTHS, "needle_lengths": NEEDLE_LENGTHS, "depth": DEPTH,
        "counts": counts,
        "items": [{"id": r["id"], "category": r["category"], "split": r["split"], "sha256": r["sha256"]} for r in items],
    }
    (MANIFESTS / f"{name}.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest
