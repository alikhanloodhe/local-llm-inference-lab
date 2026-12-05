"""Score stored generations against the verified items, and summarize per category with CIs.

Scores are derived data: `lab score <run>` recomputes scores.jsonl and eval_report.md from
records.jsonl + the manifest, so fixing an evaluator never requires re-running a model.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from lab.analysis.stats import bootstrap_ci
from lab.core.config import ROOT
from lab.evaluation import abstention, exact_match, extraction, f1, instructions, numeric, rouge
from lab.evaluation.datasets import load_items

PRIMARY = {
    "math": "numeric match of the final answer",
    "qa": "gold alias contained (whole tokens)",
    "extraction": "field F1 (lenient parse)",
    "summarization": "ROUGE-L F1",
    "grounded": "token F1 if answerable; 1 if abstained when unanswerable",
    "instruction": "all instructions obeyed (strict)",
}


def score_item(item: dict[str, Any], response: str) -> dict[str, Any]:
    c, g = item["category"], item["gold"]
    if c == "math":
        return numeric.numeric_match(response, g["answer"])
    if c == "qa":
        return {"score": exact_match.contains_answer(response, g["aliases"]),
                "em": exact_match.exact_match(response, g["aliases"]), "f1": f1.max_f1(response, g["aliases"])}
    if c == "extraction":
        return extraction.score_extraction(response, g["fields"], g["spec"])
    if c == "summarization":
        return rouge.rouge_l(response, g["reference"])
    if c == "grounded":
        return abstention.score_grounded(response, g["answers"])
    if c == "instruction":
        return instructions.score_instructions(response, g["instruction_id_list"], g["kwargs"])
    raise ValueError(f"unknown category {c!r}")


def _manifest_of(run_dir: Path) -> tuple[Path, str]:
    """The run's manifest, refusing if it changed since the run: scoring old responses against
    edited items would silently mix dataset versions."""
    import hashlib

    import yaml

    stored = yaml.safe_load((run_dir / "config.yaml").read_text())
    ds = stored["config"].get("dataset")
    if not ds:
        raise ValueError(f"{run_dir.name} is not an eval run (no dataset in config)")
    manifest = ROOT / ds["manifest"]
    current = hashlib.sha256(manifest.read_bytes()).hexdigest()
    if stored.get("dataset_sha256") != current:
        raise ValueError(f"{run_dir.name} was generated from a different version of {ds['manifest']}; "
                         "re-run it instead of re-scoring")
    return manifest, ds["split"]


def score_run(run_dir: Path) -> pd.DataFrame:
    manifest, split = _manifest_of(run_dir)
    items = {it["id"]: it for it in load_items(manifest, split)}
    rows = []
    for line in (run_dir / "records.jsonl").read_text(encoding="utf-8").split("\n"):
        if not line.strip():
            continue
        r = json.loads(line)
        if r["is_warmup"]:
            continue
        item = items[r["prompt_id"]]
        s = score_item(item, r["text"])
        rows.append({"record_id": r["record_id"], "model_id": r["model_id"], "item_id": item["id"],
                     "category": item["category"], "stratum": item["stratum"], "repetition": r["repetition"],
                     "truncated": r["finish_reason"] == "length", "output_tokens": r["output_tokens"], **s})
    with (run_dir / "scores.jsonl").open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, default=str, ensure_ascii=False) + "\n")
    return pd.DataFrame(rows)


def _ci(values) -> tuple[float, float, float]:
    return bootstrap_ci(np.asarray(values, dtype=float))


def category_table(scores: pd.DataFrame) -> pd.DataFrame:
    """Unit = item: repetitions are averaged within an item first (DESIGN.md §6.3)."""

    rows = []
    for (model, cat), part in scores.groupby(["model_id", "category"], sort=False):
        per_item = part.groupby("item_id")["score"].mean()
        est, lo, hi = _ci(per_item)
        row = {"model_id": model, "category": cat, "n_items": len(per_item), "score": est, "ci_low": lo, "ci_high": hi,
               "truncated": int(part["truncated"].sum())}
        if cat == "math":
            row["extra"] = f"answer line present {part['has_final_answer_line'].mean():.0%}"
        elif cat == "qa":
            row["extra"] = f"EM {part['em'].mean():.2f}, F1 {part['f1'].mean():.2f}"
        elif cat == "extraction":
            row["extra"] = (f"strict valid {part['strict_valid'].mean():.0%}, lenient valid {part['lenient_valid'].mean():.0%}, "
                            f"P {part['precision'].mean():.2f}, R {part['recall'].mean():.2f}")
        elif cat == "summarization":
            row["extra"] = f"ROUGE-L P {part['precision'].mean():.2f}, R {part['recall'].mean():.2f}"
        elif cat == "grounded":
            # Cast first: in the mixed-category frame these columns are object dtype, where ~True == -2.
            answerable, abstained = part["answerable"].astype(bool), part["abstained"].astype(bool)
            ans, unans = part[answerable], part[~answerable]
            prec = (~answerable[abstained]).mean() if abstained.any() else float("nan")
            row["extra"] = (f"answerable F1 {ans['f1'].mean():.2f} (n={len(ans)}), hallucination rate "
                            f"{unans['hallucinated'].astype(bool).mean():.0%} (n={len(unans)}), abstention precision {prec:.2f}, "
                            f"recall {unans['abstained'].astype(bool).mean():.2f}")
        elif cat == "instruction":
            row["extra"] = f"instruction-level pass {part['instruction_pass_rate'].mean():.0%}"
        rows.append(row)
    return pd.DataFrame(rows)


def render_eval(run_dir: Path) -> str:
    scores = score_run(run_dir)
    table = category_table(scores)
    manifest, split = _manifest_of(run_dir)
    lines = [f"# Evaluation report: {run_dir.name}", "",
             "*Generated by `lab score` from records.jsonl and the verified manifest. Do not edit.*", "",
             f"- Dataset `{manifest.relative_to(ROOT)}`, split **{split}**, greedy decoding.",
             "- Score = mean over items of the primary metric, with a 95% bootstrap CI over items.", ""]
    for model, part in table.groupby("model_id", sort=False):
        lines += [f"## {model}", "", "| Category | n | Score (95% CI) | Primary metric | Secondary | Truncated |",
                  "|---|---|---|---|---|---|"]
        for r in part.itertuples():
            lines.append(f"| {r.category} | {r.n_items} | **{r.score:.2f}** ({r.ci_low:.2f}–{r.ci_high:.2f}) | "
                         f"{PRIMARY[r.category]} | {r.extra} | {r.truncated} |")
        lines.append("")
    lines += ["## Notes and limitations", "",
              "- Dev has 7–10 items per category, so the CIs are wide. The dev split exists for checking prompts and evaluators, not for conclusions.",
              "- QA containment is lenient by design. Read it next to EM: a large gap means verbose or hedged answers.",
              "- GSM8K and TriviaQA may be in the training data (contamination). The synthetic extraction set cannot be.",
              "- ROUGE-L measures wording overlap with the reference highlights, not faithfulness. Human ratings come in M8.",
              "- The IFEval verifiers are a re-implementation (see `evaluation/instructions.py` for the deviations).", ""]
    text = "\n".join(lines)
    (run_dir / "eval_report.md").write_text(text, encoding="utf-8")
    return text
