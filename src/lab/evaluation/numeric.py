"""Numeric final-answer matching for GSM8K-style math.

The pilot's lesson: a too-strict regex rejected Qwen's correct "3.25". So numbers are parsed
tolerantly ("$1,250.00", "18.", "−3") and compared as values, not strings.
"""

from __future__ import annotations

import re

_NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?|-?\.\d+")
_FINAL = re.compile(r"final answer\s*(?:is)?\s*[:\-–]?\s*(.+)", re.IGNORECASE)


def parse_number(text: str) -> float | None:
    text = text.replace("−", "-").replace(" ", "")
    m = _NUMBER.findall(text)
    if not m:
        return None
    try:
        return float(m[0].replace(",", ""))
    except ValueError:
        return None


def gsm8k_gold(answer_field: str) -> float:
    """GSM8K stores the solution, then `#### <answer>` on the last line."""

    value = parse_number(answer_field.split("####")[-1])
    if value is None:
        raise ValueError(f"no number after ####: {answer_field[-60:]!r}")
    return value


def extract_final_number(response: str) -> tuple[float | None, bool]:
    """(value, had_final_answer_line). Uses the last 'Final answer:' line; else the last number."""

    lines = _FINAL.findall(response)
    if lines:
        return parse_number(lines[-1]), True
    numbers = _NUMBER.findall(response.replace("−", "-"))
    return (float(numbers[-1].replace(",", "")) if numbers else None), False


def numeric_match(response: str, gold: float, tol: float = 1e-6) -> dict:
    value, has_line = extract_final_number(response)
    correct = value is not None and abs(value - gold) <= tol * max(1.0, abs(gold))
    return {"score": float(correct), "predicted": value, "has_final_answer_line": has_line}
