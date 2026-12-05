"""Build and verify the core_v1 evaluation set (docs/DESIGN.md §6.1, §11.2).

`build_core_v1()` reads the pinned raw files, samples items with a fixed seed, audits the gold
answers, splits dev/test (stratified), and writes:
    datasets/processed/core_v1.jsonl   one item per line
    datasets/manifests/core_v1.json    sources + revisions, seed, and per item: id, category, split, sha256
`verify()` recomputes every hash, so an edited item is detected.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Any

from lab.core.config import ROOT
from lab.evaluation import instructions, numeric, synthetic_extraction

RAW = ROOT / "datasets" / "raw"
PROCESSED = ROOT / "datasets" / "processed"
MANIFESTS = ROOT / "datasets" / "manifests"

# name -> (HF dataset repo, commit, file). Licences in DESIGN.md §6.1.
SOURCES = {
    "gsm8k": ("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866", "main/test-00000-of-00001.parquet"),
    "triviaqa": ("mandarjoshi/trivia_qa", "0f7faf33a3908546c6fd5b73a660e0f8ff173c2f", "rc.nocontext/validation-00000-of-00001.parquet"),
    "cnn_dailymail": ("abisee/cnn_dailymail", "96df5e686bee6baa90b8bee7c28b81fa3fa6223d", "3.0.0/test-00000-of-00001.parquet"),
    "squad_v2": ("rajpurkar/squad_v2", "3ffb306f725f7d2ce8394bc1873b24868140c412", "squad_v2/validation-00000-of-00001.parquet"),
    "ifeval": ("google/IFEval", "966cd89545d6b6acfd7638bc708b98261ca58e84", "ifeval_input_data.jsonl"),
}

COUNTS = {"math": 30, "qa": 40, "extraction": 40, "summarization": 30, "grounded": 30, "instruction": 30}
DEV_COUNTS = {"math": 7, "qa": 10, "extraction": 10, "summarization": 8, "grounded": 8, "instruction": 7}
SEED = 20261201

PROMPTS = {
    "math": "Solve the following problem. Reason step by step, then write the final answer on the last line "
            "as 'Final answer: <number>'.\n\nProblem: {question}",
    "qa": "Answer the following trivia question with a short answer only (a few words, no explanation).\n\n"
          "Question: {question}",
    "summarization": "Summarize the following news article in 3 to 4 sentences.\n\nArticle:\n{article}",
    "grounded": "Answer the question using only the context below. Give a short answer copied from the context. "
                "If the context does not contain the answer, reply exactly: unanswerable\n\n"
                "Context: {context}\n\nQuestion: {question}",
}


def raw_path(name: str) -> Path:
    return RAW / name / SOURCES[name][2]


def download_sources() -> None:
    from huggingface_hub import hf_hub_download

    for name, (repo, rev, file) in SOURCES.items():
        hf_hub_download(repo, file, repo_type="dataset", revision=rev, local_dir=RAW / name)


def item_hash(item: dict[str, Any]) -> str:
    core = {k: item[k] for k in ("id", "category", "prompt", "gold")}
    return hashlib.sha256(json.dumps(core, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _sample(rng: random.Random, n_total: int, k: int) -> list[int]:
    return sorted(rng.sample(range(n_total), k))


# --- per-source builders (each audits its gold answers) -----------------------------------------

def build_math(rng: random.Random) -> list[dict]:
    import pandas as pd

    df = pd.read_parquet(raw_path("gsm8k"))
    items = []
    for i in _sample(rng, len(df), COUNTS["math"]):
        q, a = df.question[i], df.answer[i]
        items.append({"source_id": str(i), "prompt": PROMPTS["math"].format(question=q),
                      "gold": {"answer": numeric.gsm8k_gold(a), "solution": a}, "stratum": "all"})
    return items


def build_qa(rng: random.Random) -> list[dict]:
    import pandas as pd

    df = pd.read_parquet(raw_path("triviaqa"), columns=["question", "question_id", "answer"])
    items = []
    for i in _sample(rng, len(df), COUNTS["qa"]):
        ans = df.answer[i]
        aliases = sorted({str(a) for a in list(ans["aliases"]) + list(ans["normalized_aliases"]) + [ans["value"]] if str(a).strip()})
        assert aliases, f"TriviaQA {df.question_id[i]} has no aliases"
        items.append({"source_id": df.question_id[i], "prompt": PROMPTS["qa"].format(question=df.question[i]),
                      "gold": {"aliases": aliases, "value": ans["value"]}, "stratum": "all"})
    return items


def build_extraction(_: random.Random) -> list[dict]:
    items = synthetic_extraction.generate(n_per_kind=COUNTS["extraction"] // 4, seed=SEED)
    for it in items:
        it["stratum"] = it.pop("kind")
        it["gold"]["template"] = it.pop("template")
    return items


def build_summarization(rng: random.Random) -> list[dict]:
    import pandas as pd

    df = pd.read_parquet(raw_path("cnn_dailymail"))
    n_words = df.article.str.split().str.len()
    eligible = df[(n_words >= 300) & (n_words <= 700)].reset_index(drop=True)   # bounded prompt length
    items = []
    for i in _sample(rng, len(eligible), COUNTS["summarization"]):
        hl = eligible.highlights[i].strip()
        assert hl, f"CNN/DM {eligible.id[i]} has empty highlights"
        items.append({"source_id": eligible.id[i], "prompt": PROMPTS["summarization"].format(article=eligible.article[i].strip()),
                      "gold": {"reference": hl}, "stratum": "all"})
    return items


def build_grounded(rng: random.Random) -> list[dict]:
    import pandas as pd

    df = pd.read_parquet(raw_path("squad_v2"))
    df["n_ans"] = df.answers.map(lambda a: len(a["text"]))
    items, used_contexts = [], set()
    half = COUNTS["grounded"] // 2
    for answerable in (True, False):
        pool = df[(df.n_ans > 0) == answerable]
        order = list(pool.index)
        rng.shuffle(order)
        taken = 0
        for i in order:
            if taken == half:
                break
            row = df.loc[i]
            if row.context in used_contexts:          # one question per context
                continue
            used_contexts.add(row.context)
            golds = sorted(set(map(str, row.answers["text"])))
            items.append({"source_id": row.id, "prompt": PROMPTS["grounded"].format(context=row.context, question=row.question),
                          "gold": {"answers": golds}, "stratum": "answerable" if answerable else "unanswerable"})
            taken += 1
    return items


def build_instruction(rng: random.Random) -> list[dict]:
    rows = [json.loads(line) for line in raw_path("ifeval").read_text(encoding="utf-8").split("\n") if line.strip()]
    eligible = [r for r in rows if instructions.supported(r["instruction_id_list"])]
    items = []
    for i in _sample(rng, len(eligible), COUNTS["instruction"]):
        r = eligible[i]
        kwargs = [{k: v for k, v in kw.items() if v is not None} for kw in r["kwargs"]]
        # Audit: every verifier accepts its kwargs (a mismatch would raise TypeError here, not at scoring time).
        instructions.score_instructions("audit response", r["instruction_id_list"], kwargs)
        items.append({"source_id": str(r["key"]), "prompt": r["prompt"],
                      "gold": {"instruction_id_list": r["instruction_id_list"], "kwargs": kwargs}, "stratum": "all"})
    return items


BUILDERS = {"math": build_math, "qa": build_qa, "extraction": build_extraction, "summarization": build_summarization,
            "grounded": build_grounded, "instruction": build_instruction}


def assign_splits(items: list[dict], n_dev: int, rng: random.Random) -> None:
    """Stratified: dev slots are shared across strata by largest remainder, then filled at random."""

    strata: dict[str, list[dict]] = defaultdict(list)
    for it in items:
        strata[it["stratum"]].append(it)
    exact = {s: n_dev * len(v) / len(items) for s, v in strata.items()}
    alloc = {s: int(x) for s, x in exact.items()}
    for s in sorted(exact, key=lambda s: exact[s] - alloc[s], reverse=True)[: n_dev - sum(alloc.values())]:
        alloc[s] += 1
    for s, group in sorted(strata.items()):
        order = list(group)
        rng.shuffle(order)
        for j, it in enumerate(order):
            it["split"] = "dev" if j < alloc[s] else "test"


def build_core_v1(name: str = "core_v1") -> dict[str, Any]:
    all_items: list[dict] = []
    for c_index, (category, builder) in enumerate(BUILDERS.items()):
        rng = random.Random(SEED + c_index)          # per-category stream: one builder cannot shift another
        items = builder(rng)
        assert len(items) == COUNTS[category], (category, len(items))
        for it in items:
            it["id"] = f"{category}-{it['source_id']}"
            it["category"] = category
        assign_splits(items, DEV_COUNTS[category], rng)
        all_items.extend(items)

    PROCESSED.mkdir(parents=True, exist_ok=True)
    MANIFESTS.mkdir(parents=True, exist_ok=True)
    out_items = []
    for it in all_items:
        rec = {"id": it["id"], "category": it["category"], "split": it["split"], "stratum": it["stratum"],
               "source": it["source_id"], "prompt": it["prompt"], "gold": it["gold"]}
        rec["sha256"] = item_hash(rec)
        out_items.append(rec)
    (PROCESSED / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out_items))
    manifest = {
        "name": name, "built": date.today().isoformat(), "seed": SEED,
        "sources": {k: {"repo": r, "revision": rev, "file": f} for k, (r, rev, f) in SOURCES.items()},
        "synthetic": {"extraction": "lab.evaluation.synthetic_extraction (seeded)"},
        "counts": {c: {"total": COUNTS[c], "dev": DEV_COUNTS[c]} for c in COUNTS},
        "items": [{"id": r["id"], "category": r["category"], "split": r["split"], "sha256": r["sha256"]} for r in out_items],
    }
    (MANIFESTS / f"{name}.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


E10_MATH = {"name": "e10_math_v1", "n": 120, "seed": SEED + 10}


def build_e10_math(name: str = E10_MATH["name"], n: int = E10_MATH["n"]) -> dict[str, Any]:
    """M4 Task 4 (DESIGN.md §8 E10, user's choice b): GSM8K test items for E10, from the same pinned source as
    core_v1, excluding core_v1's math items, so core_v1 stays frozen and the two sets never overlap. All items are
    labelled split "test" (E10's rules are written before any run on them). The stored prompt is E1's math prompt;
    E10's other conditions rebuild their prompt from the question (`e10_question`)."""

    import pandas as pd

    df = pd.read_parquet(raw_path("gsm8k"))
    core = load_items(MANIFESTS / "core_v1.json", "all", ["math"])
    used = {int(it["source"]) for it in core}
    pool = [i for i in range(len(df)) if i not in used]
    rng = random.Random(E10_MATH["seed"])
    out_items = []
    for i in sorted(rng.sample(pool, n)):
        rec = {"id": f"math-{i}", "category": "math", "split": "test", "stratum": "all", "source": str(i),
               "prompt": PROMPTS["math"].format(question=df.question[i]),
               "gold": {"answer": numeric.gsm8k_gold(df.answer[i]), "solution": df.answer[i]}}
        rec["sha256"] = item_hash(rec)
        out_items.append(rec)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    (PROCESSED / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out_items))
    manifest = {
        "name": name, "built": date.today().isoformat(), "seed": E10_MATH["seed"],
        "sources": {"gsm8k": dict(zip(("repo", "revision", "file"), SOURCES["gsm8k"]))},
        "excludes": "core_v1 math items", "counts": {"math": {"total": n, "dev": 0}},
        "items": [{"id": r["id"], "category": r["category"], "split": r["split"], "sha256": r["sha256"]} for r in out_items],
    }
    (MANIFESTS / f"{name}.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


def e10_question(item: dict[str, Any]) -> str:
    """The GSM8K question inside a math item's prompt (text after 'Problem: ')."""
    head, sep, q = item["prompt"].partition("\n\nProblem: ")
    if not sep:
        raise ValueError(f"{item['id']}: not a math prompt")
    return q


class ManifestError(ValueError):
    pass


def load_items(manifest_path: Path, split: str = "all", categories: list[str] | None = None) -> list[dict]:
    """Items listed in the manifest, verified against their hashes. Raises ManifestError on any mismatch."""

    manifest = json.loads(Path(manifest_path).read_text())
    data = {}
    for line in (PROCESSED / f"{manifest['name']}.jsonl").read_text(encoding="utf-8").split("\n"):
        if line.strip():
            r = json.loads(line)
            data[r["id"]] = r
    out = []
    for entry in manifest["items"]:
        item = data.get(entry["id"])
        if item is None:
            raise ManifestError(f"{entry['id']} is in the manifest but missing from the processed file")
        if item_hash(item) != entry["sha256"] or item["split"] != entry["split"]:
            raise ManifestError(f"{entry['id']} does not match its manifest hash/split (edited?)")
        if (split == "all" or item["split"] == split) and (not categories or item["category"] in categories):
            out.append(item)
    return out


def verify(manifest_path: Path) -> int:
    return len(load_items(manifest_path))
