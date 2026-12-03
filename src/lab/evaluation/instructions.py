"""IFEval instruction verifiers, re-implemented from the published rules
(google-research/instruction_following_eval, Apache-2.0), "strict" variant.

Deviations from the reference implementation, all documented:
- word count uses the same \\w+ tokenizer, sentence count uses a regex splitter instead of NLTK punkt;
- `change_case:english_lowercase` does not run language detection;
- `language:response_language` is not implemented (needs a language detector); items using it are
  excluded from the subset.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Callable
from typing import Any


def _rel(count: int, relation: str, n: int) -> bool:
    if relation == "less than":
        return count < n
    if relation == "at least":
        return count >= n
    raise ValueError(f"unknown relation {relation!r}")


def _count_words(t: str) -> int:
    return len(re.findall(r"\w+", t))


def _count_sentences(t: str) -> int:
    parts = re.split(r"(?<=[.!?])\s+|\n+", t.strip())
    return len([p for p in parts if re.search(r"\w", p)])


def no_comma(t, **_):
    return "," not in t


def lowercase(t, **_):
    return t == t.lower()


def uppercase(t, **_):
    return t == t.upper()


def capital_word_frequency(t, capital_frequency, capital_relation, **_):
    return _rel(len([w for w in re.findall(r"\b\w+\b", t) if w.isupper()]), capital_relation, capital_frequency)


def number_words(t, num_words, relation, **_):
    return _rel(_count_words(t), relation, num_words)


def number_sentences(t, num_sentences, relation, **_):
    return _rel(_count_sentences(t), relation, num_sentences)


def number_paragraphs(t, num_paragraphs, **_):
    paras = re.split(r"\s?\*\*\*\s?", t)
    n = len(paras)
    for i, p in enumerate(paras):
        if not p.strip():
            if i in (0, len(paras) - 1):
                n -= 1
            else:
                return False
    return n == num_paragraphs


def nth_paragraph_first_word(t, num_paragraphs, nth_paragraph, first_word, **_):
    paras = [p for p in re.split(r"\n\n", t) if p.strip()]
    if len(paras) != num_paragraphs or nth_paragraph > len(paras):
        return False
    words = paras[nth_paragraph - 1].strip().split()
    if not words:
        return False
    word = re.sub(r"[^\w]", "", words[0]).lower()
    return word == first_word.lower()


def number_bullet_lists(t, num_bullets, **_):
    stars = re.findall(r"^\s*\*[^\*].*$", t, re.MULTILINE)
    dashes = re.findall(r"^\s*-.*$", t, re.MULTILINE)
    return len(stars) + len(dashes) == num_bullets


def constrained_response(t, **_):
    return any(opt in t.strip() for opt in ("My answer is yes.", "My answer is no.", "My answer is maybe."))


def number_highlighted_sections(t, num_highlights, **_):
    single = re.findall(r"\*[^\n\*]*\*", t)
    double = re.findall(r"\*\*[^\n\*]*\*\*", t)
    n = sum(1 for h in single if h.strip("*").strip()) + sum(1 for h in double if h.removeprefix("**").removesuffix("**").strip())
    return n >= num_highlights


def multiple_sections(t, section_spliter, num_sections, **_):
    sections = re.split(r"\s?" + re.escape(section_spliter) + r"\s?\d+\s?", t)
    return len(sections) - 1 >= num_sections


def json_format(t, **_):
    body = t.strip()
    for prefix in ("```json", "```Json", "```JSON", "```"):
        body = body.removeprefix(prefix)
    body = body.removesuffix("```").strip()
    try:
        json.loads(body)
        return True
    except ValueError:
        return False


def title(t, **_):
    return any(x.lstrip("<").rstrip(">").strip() for x in re.findall(r"<<[^\n]+>>", t))


def postscript(t, postscript_marker, **_):
    marker = postscript_marker.strip()
    if marker == "P.S.":
        pattern = r"\s*p\.\s?s\..*$"
    elif marker == "P.P.S":
        pattern = r"\s*p\.\s?p\.\s?s.*$"
    else:
        pattern = r"\s*" + re.escape(marker.lower()) + r".*$"
    return bool(re.findall(pattern, t.lower(), re.MULTILINE))


def number_placeholders(t, num_placeholders, **_):
    return len(re.findall(r"\[.*?\]", t)) >= num_placeholders


def keyword_existence(t, keywords, **_):
    return all(re.search(re.escape(k), t, re.IGNORECASE) for k in keywords)


def keyword_frequency(t, keyword, frequency, relation, **_):
    return _rel(len(re.findall(re.escape(keyword), t, re.IGNORECASE)), relation, frequency)


def forbidden_words(t, forbidden_words, **_):
    return not any(re.search(r"\b" + re.escape(w) + r"\b", t, re.IGNORECASE) for w in forbidden_words)


def letter_frequency(t, letter, let_frequency, let_relation, **_):
    return _rel(Counter(t.lower())[letter.lower()], let_relation, let_frequency)


def end_checker(t, end_phrase, **_):
    return t.strip().strip('"').lower().endswith(end_phrase.strip().lower())


def quotation(t, **_):
    s = t.strip()
    return len(s) > 1 and s[0] == '"' and s[-1] == '"'


def repeat_prompt(t, prompt_to_repeat, **_):
    return t.strip().lower().startswith(prompt_to_repeat.strip().lower())


def two_responses(t, **_):
    parts = t.split("******")
    valid = []
    for i, p in enumerate(parts):
        if not p.strip():
            if i not in (0, len(parts) - 1):
                return False
        else:
            valid.append(p)
    return len(valid) == 2 and valid[0].strip() != valid[1].strip()


VERIFIERS: dict[str, Callable[..., bool]] = {
    "punctuation:no_comma": no_comma,
    "change_case:english_lowercase": lowercase,
    "change_case:english_capital": uppercase,
    "change_case:capital_word_frequency": capital_word_frequency,
    "length_constraints:number_words": number_words,
    "length_constraints:number_sentences": number_sentences,
    "length_constraints:number_paragraphs": number_paragraphs,
    "length_constraints:nth_paragraph_first_word": nth_paragraph_first_word,
    "detectable_format:number_bullet_lists": number_bullet_lists,
    "detectable_format:constrained_response": constrained_response,
    "detectable_format:number_highlighted_sections": number_highlighted_sections,
    "detectable_format:multiple_sections": multiple_sections,
    "detectable_format:json_format": json_format,
    "detectable_format:title": title,
    "detectable_content:postscript": postscript,
    "detectable_content:number_placeholders": number_placeholders,
    "keywords:existence": keyword_existence,
    "keywords:frequency": keyword_frequency,
    "keywords:forbidden_words": forbidden_words,
    "keywords:letter_frequency": letter_frequency,
    "startend:end_checker": end_checker,
    "startend:quotation": quotation,
    "combination:repeat_prompt": repeat_prompt,
    "combination:two_responses": two_responses,
}


def supported(instruction_ids: list[str]) -> bool:
    return all(i in VERIFIERS for i in instruction_ids)


def score_instructions(response: str, instruction_ids: list[str], kwargs: list[dict[str, Any]]) -> dict[str, Any]:
    results = {}
    for iid, kw in zip(instruction_ids, kwargs):
        kw = {k: v for k, v in (kw or {}).items() if v is not None}
        # No exception swallowing: a kwargs mismatch is an evaluator bug and must not look like a
        # model failure (the pilot's v1 metrics failed silently). Item kwargs are checked at build time.
        results[iid] = bool(VERIFIERS[iid](response, **kw)) if response.strip() else False
    passed = sum(results.values())
    return {"score": float(passed == len(results)), "instruction_pass_rate": passed / len(results),
            "per_instruction": results}
