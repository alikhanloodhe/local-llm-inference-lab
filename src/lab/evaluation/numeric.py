"""Numeric final-answer matching for GSM8K-style math.

The pilot's lesson: a too-strict regex rejected Qwen's correct "3.25". So numbers are parsed
tolerantly ("$1,250.00", "18.", "−3") and compared as values, not strings.
"""

from __future__ import annotations

import re

_NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?|-?\.\d+")
_MARKER = re.compile(r"final answer", re.IGNORECASE)
_BOXED = re.compile(r"\\boxed\{([^{}]*)\}")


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
    """(value, had_final_answer_marker).

    After the last "Final answer" marker: the first \\boxed{} number, else the first number, even on
    the following lines (models often write "**Final answer:**" and put the number below it, in
    markdown or LaTeX; fixed 2026-12-03 after the E1 dev audit). With no number after the marker,
    or no marker at all: the last number in the response.
    """

    text = response.replace("−", "-")
    markers = list(_MARKER.finditer(text))
    if markers:
        after = text[markers[-1].end():]
        for boxed in _BOXED.findall(after):
            value = parse_number(boxed)
            if value is not None:
                return value, True
        value = parse_number(after)
        if value is not None:
            return value, True
    numbers = _NUMBER.findall(text)
    return (float(numbers[-1].replace(",", "")) if numbers else None), bool(markers)


def numeric_match(response: str, gold: float, tol: float = 1e-6) -> dict:
    value, has_line = extract_final_number(response)
    correct = value is not None and abs(value - gold) <= tol * max(1.0, abs(gold))
    return {"score": float(correct), "predicted": value, "has_final_answer_line": has_line}
