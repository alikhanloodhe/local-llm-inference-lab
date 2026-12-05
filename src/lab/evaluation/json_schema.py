"""JSON validity against a flat field spec: {field: type}, type in string|number|date|time|list.

- strict:  the whole response is a JSON object with exactly the spec's keys, each of the right type.
- lenient: the same, after `parse_json_lenient` strips code fences or surrounding prose.
Both are reported because they answer different questions: strict = "is the output machine-usable
as is?", lenient = "did the model produce the right structure at all?" (pilot lesson).
"""

from __future__ import annotations

import re
from typing import Any

from lab.evaluation.text import parse_json_lenient, parse_json_strict

_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_TIME = re.compile(r"^\d{2}:\d{2}$")


def type_ok(value: Any, kind: str) -> bool:
    if value is None:
        return True                      # null = "not found"; allowed, scored as a missing field
    if kind == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if kind == "list":
        return isinstance(value, list) and all(isinstance(v, str) for v in value)
    if not isinstance(value, str):
        return False
    if kind == "date":
        return bool(_DATE.match(value))
    if kind == "time":
        return bool(_TIME.match(value))
    return True


def conforms(obj: Any, spec: dict[str, str]) -> bool:
    return isinstance(obj, dict) and set(obj) == set(spec) and all(type_ok(obj[k], t) for k, t in spec.items())


def validity(response: str, spec: dict[str, str]) -> dict[str, Any]:
    try:
        strict_obj = parse_json_strict(response)
    except ValueError:
        strict_obj = None
    try:
        lenient_obj = parse_json_lenient(response)
    except ValueError:
        lenient_obj = None
    return {
        "strict_valid": conforms(strict_obj, spec),
        "lenient_valid": conforms(lenient_obj, spec),
        "lenient_parsed": lenient_obj if isinstance(lenient_obj, dict) else None,
    }


def spec_to_schema(spec: dict[str, str]) -> dict[str, Any]:
    """JSON schema that accepts exactly what `conforms` accepts (E10 constrained extraction): every key required and
    in spec order, no extra keys, each value its type or null; date/time use the same patterns as `type_ok`."""

    def one(kind: str) -> dict[str, Any]:
        base = {"string": {"type": "string"}, "number": {"type": "number"},
                "date": {"type": "string", "pattern": _DATE.pattern}, "time": {"type": "string", "pattern": _TIME.pattern},
                "list": {"type": "array", "items": {"type": "string"}}}[kind]
        return {"anyOf": [base, {"type": "null"}]}

    return {"type": "object", "properties": {k: one(t) for k, t in spec.items()}, "required": list(spec),
            "additionalProperties": False}
