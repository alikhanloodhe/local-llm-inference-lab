"""M2 evaluation engine: every evaluator on hand-made cases, dataset integrity, offline pipeline."""

from __future__ import annotations

import json
import shutil

import pytest

from lab.evaluation import abstention, extraction, instructions, numeric, rouge, synthetic_extraction
from lab.evaluation.exact_match import contains_answer, exact_match
from lab.evaluation.f1 import max_f1, token_f1
from lab.evaluation.json_schema import validity
from lab.evaluation.text import normalize_answer, parse_json_lenient

# --- QA ---------------------------------------------------------------------------------------------

def test_normalize_answer_squad_rules():
    assert normalize_answer("The  Eiffel-Tower!") == "eiffeltower"
    assert normalize_answer("An apple, a day") == "apple day"


def test_exact_match_and_containment():
    golds = ["David Seville", "Ross Bagdasarian"]
    assert exact_match("david seville.", golds) == 1.0
    assert exact_match("It was David Seville.", golds) == 0.0
    assert contains_answer("It was David Seville.", golds) == 1.0
    assert contains_answer("Davidson Sevilles", golds) == 0.0          # whole tokens only
    assert contains_answer("anything", [""]) == 0.0                    # empty alias never matches


def test_token_f1():
    assert token_f1("weak labor movements", "weak labor movements") == 1.0
    assert token_f1("labor movements", "weak labor movements") == pytest.approx(0.8)
    assert token_f1("cats", "dogs") == 0.0
    assert max_f1("Buddhism", ["Hinduism", "Buddhism"]) == 1.0


# --- math -------------------------------------------------------------------------------------------

@pytest.mark.parametrize("response,gold,ok", [
    ("9 * 2 = 18\nFinal answer: 18", 18, True),
    ("Final answer: $1,250.00", 1250, True),
    ("Final answer: 3.25 GiB", 3.25, True),                 # the pilot's too-strict-regex case
    ("Final Answer is: 42.", 42, True),
    ("first 10, then 12\nFinal answer: 12", 10, False),     # the final line wins, not the first number
    ("no line, but the result is 7", 7, True),              # fallback: last number
    ("Final answer: −3", -3, True),                         # unicode minus
    # E1 dev audit (2026-12-03): real 1.5B responses with the number on the lines after the marker
    ("Total cost} = 72.00 + 60.00 + 48.00 = 180.00\n   \\]\n\n**Final answer:**\n\\[\n\\boxed{180.00}\n\\]", 180, True),
    ("Rainfall = \\( 5 \\) inches\n\n**Final Answer:**\n- There will be **5 inches** of rain on Tuesday.", 5, True),
    ("**Final answer:**\n\\[\n\\boxed{15}\n\\]\n\nFinal answer: 15", 15, True),   # repeated marker
    ("Final answer: the result is \\boxed{12} after 3 days", 12, True),   # boxed wins over the first number
    ("x = 9\nFinal answer: see above", 9, True),            # marker without a number: last number
])
def test_numeric_match(response, gold, ok):
    assert numeric.numeric_match(response, gold)["score"] == float(ok)


def test_gsm8k_gold_parsing():
    assert numeric.gsm8k_gold("She makes 9 * 2 = $<<9*2=18>>18.\n#### 18") == 18
    assert numeric.gsm8k_gold("...\n#### 1,200") == 1200


# --- extraction -------------------------------------------------------------------------------------

SPEC = {"vendor": "string", "date": "date", "total_amount": "number", "attendees": "list"}
GOLD = {"vendor": "Northwind Traders", "date": "2026-04-28", "total_amount": 1552.63, "attendees": ["A B", "C D"]}


def test_validity_strict_vs_lenient():
    obj = json.dumps(GOLD)
    assert validity(obj, SPEC)["strict_valid"] is True
    fenced = f"```json\n{obj}\n```"
    v = validity(fenced, SPEC)
    assert v["strict_valid"] is False and v["lenient_valid"] is True
    assert validity(json.dumps({**GOLD, "date": "April 28"}), SPEC)["strict_valid"] is False   # wrong format
    assert validity(json.dumps({**GOLD, "extra": 1}), SPEC)["strict_valid"] is False          # extra key


def test_extraction_prf():
    perfect = extraction.score_extraction(json.dumps(GOLD), GOLD, SPEC)
    assert perfect["score"] == 1.0
    pred = {"vendor": "northwind traders", "date": "2026-04-29", "total_amount": "1,552.63", "attendees": ["C D", "A B"]}
    s = extraction.score_extraction("Here you go: " + json.dumps(pred), GOLD, SPEC)
    assert s["precision"] == pytest.approx(0.75) and s["recall"] == pytest.approx(0.75)
    assert s["fields_wrong"] == ["date"] and s["strict_valid"] is False
    missing = extraction.score_extraction(json.dumps({**GOLD, "attendees": None}), GOLD, SPEC)
    assert missing["precision"] == 1.0 and missing["recall"] == pytest.approx(0.75)
    assert extraction.score_extraction("I cannot do that.", GOLD, SPEC)["score"] == 0.0


def test_synthetic_generator_is_deterministic_and_grounded():
    a, b = synthetic_extraction.generate(seed=3), synthetic_extraction.generate(seed=3)
    assert a == b and len(a) == 40
    for it in a:
        text = it["prompt"].split("Text: ")[1]
        for k, v in it["gold"]["fields"].items():
            t = it["gold"]["spec"][k]
            if t == "string" and k != "currency":
                assert str(v) in text, (k, v, text)                # every string gold is literally in the text
            if t == "list":
                assert all(x in text for x in v)


def test_lenient_json_handles_prose_and_fences():
    assert parse_json_lenient('Sure! {"a": 1} Hope that helps.') == {"a": 1}
    with pytest.raises(ValueError):
        parse_json_lenient("no json here")


# --- summarization, grounded ------------------------------------------------------------------------

def test_rouge_l():
    assert rouge.rouge_l("the cat sat on the mat", "the cat sat on the mat")["score"] == pytest.approx(1.0)
    assert rouge.rouge_l("completely different words", "the cat sat")["score"] == 0.0


def test_grounded_abstention():
    assert abstention.score_grounded("unanswerable", [])["score"] == 1.0
    assert abstention.score_grounded("The context does not mention it.", [])["score"] == 1.0
    halluc = abstention.score_grounded("In 1990.", [])
    assert halluc["score"] == 0.0 and halluc["hallucinated"] is True
    ok = abstention.score_grounded("Buddhism", ["Buddhism"])
    assert ok["score"] == 1.0 and ok["em"] == 1.0
    assert abstention.score_grounded("unanswerable", ["Buddhism"])["score"] == 0.0   # wrongful abstention


# --- instructions -----------------------------------------------------------------------------------

@pytest.mark.parametrize("iid,kw,good,bad", [
    ("punctuation:no_comma", {}, "no commas here", "one, two"),
    ("change_case:english_lowercase", {}, "all lower", "Not lower"),
    ("length_constraints:number_words", {"relation": "at least", "num_words": 3}, "one two three", "one two"),
    ("length_constraints:number_words", {"relation": "less than", "num_words": 3}, "one two", "one two three"),
    ("detectable_format:number_bullet_lists", {"num_bullets": 2}, "* a\n* b", "* a\n* b\n- c"),
    ("detectable_format:title", {}, "<<My Title>>\nbody", "My Title\nbody"),
    ("detectable_format:json_format", {}, '```json\n{"a": 1}\n```', "{a: 1}"),
    ("detectable_format:number_highlighted_sections", {"num_highlights": 2}, "*one* and **two**", "*one* only"),
    ("detectable_content:postscript", {"postscript_marker": "P.S."}, "Body.\nP.S. hi", "Body only"),
    ("detectable_content:number_placeholders", {"num_placeholders": 2}, "[name] at [address]", "[name]"),
    ("keywords:existence", {"keywords": ["cat", "dog"]}, "a Cat and a dog", "a cat"),
    ("keywords:frequency", {"keyword": "ai", "frequency": 2, "relation": "at least"}, "AI ai", "AI"),
    ("keywords:forbidden_words", {"forbidden_words": ["bad"]}, "badge is fine", "this is bad"),
    ("keywords:letter_frequency", {"letter": "z", "let_frequency": 2, "let_relation": "at least"}, "zz", "z"),
    ("startend:end_checker", {"end_phrase": "Any questions?"}, "Text. Any questions?", "Any questions? Text."),
    ("startend:quotation", {}, '"quoted"', "not quoted"),
    ("combination:repeat_prompt", {"prompt_to_repeat": "Say hi."}, "Say hi. Hi!", "Hi! Say hi."),
    ("combination:two_responses", {}, "one\n******\ntwo", "one\n******\none"),
    ("length_constraints:number_paragraphs", {"num_paragraphs": 2}, "a\n***\nb", "a\n***\nb\n***\nc"),
    ("detectable_format:constrained_response", {}, "My answer is yes.", "Yes."),
    ("change_case:capital_word_frequency", {"capital_frequency": 2, "capital_relation": "at least"}, "BIG WORDS", "BIG words"),
])
def test_instruction_verifiers(iid, kw, good, bad):
    assert instructions.VERIFIERS[iid](good, **kw) is True
    assert instructions.VERIFIERS[iid](bad, **kw) is False


def test_instruction_kwarg_mismatch_raises_not_fails():
    with pytest.raises(TypeError):
        instructions.score_instructions("text", ["length_constraints:number_words"], [{"wrong_key": 1}])


def test_prompt_level_requires_all_instructions():
    s = instructions.score_instructions("hello, world", ["punctuation:no_comma", "change_case:english_lowercase"], [{}, {}])
    assert s["score"] == 0.0 and s["instruction_pass_rate"] == 0.5


# --- dataset integrity and pipeline -----------------------------------------------------------------

def test_committed_manifest_verifies_and_split_counts():
    from collections import Counter

    from lab.evaluation.datasets import DEV_COUNTS, MANIFESTS, load_items

    items = load_items(MANIFESTS / "core_v1.json")
    assert len(items) == 200
    dev = Counter(i["category"] for i in items if i["split"] == "dev")
    assert dict(dev) == DEV_COUNTS
    grounded_dev = Counter(i["stratum"] for i in items if i["category"] == "grounded" and i["split"] == "dev")
    assert grounded_dev == {"answerable": 4, "unanswerable": 4}


def test_edited_item_is_detected(tmp_path, monkeypatch):
    from lab.evaluation import datasets

    proc, man = tmp_path / "processed", tmp_path / "manifests"
    proc.mkdir()
    man.mkdir()
    shutil.copy(datasets.PROCESSED / "core_v1.jsonl", proc / "core_v1.jsonl")
    shutil.copy(datasets.MANIFESTS / "core_v1.json", man / "core_v1.json")
    monkeypatch.setattr(datasets, "PROCESSED", proc)
    lines = (proc / "core_v1.jsonl").read_text().splitlines()
    first = json.loads(lines[0])
    first["prompt"] += " (edited)"
    (proc / "core_v1.jsonl").write_text("\n".join([json.dumps(first)] + lines[1:]) + "\n")
    with pytest.raises(datasets.ManifestError):
        datasets.load_items(man / "core_v1.json")


def test_eval_pipeline_offline(tmp_path):
    from lab.core.config import ROOT, load_experiment
    from lab.evaluation.scoring import render_eval
    from lab.experiments.runner import run_experiment
    from lab.runtimes.fake import FakeRuntime

    resolved = load_experiment(ROOT / "configs/experiments/eval_dev_7b.yaml", runtime="fake")
    assert resolved.dataset_sha256 and len(resolved.config.all_prompts()) == 50
    store = run_experiment(resolved, runtime=FakeRuntime(), results_dir=tmp_path,
                           preflight_overrides={"ac_power": True, "cpu_percent": 0.0}, log=lambda _: None)
    report = render_eval(store.run_dir)
    scores = [json.loads(line) for line in (store.run_dir / "scores.jsonl").read_text().splitlines()]
    assert len(scores) == 50 and all(0.0 <= s["score"] <= 1.0 for s in scores)
    for cat in ("math", "qa", "extraction", "summarization", "grounded", "instruction"):
        assert f"| {cat} |" in report


def test_eval_cli_refuses_test_split(tmp_path):
    from lab import cli
    from lab.core.config import ROOT

    cfg = tmp_path / "eval_test.yaml"
    cfg.write_text((ROOT / "configs/experiments/eval_dev_7b.yaml").read_text().replace("split: dev", "split: test"))
    with pytest.raises(SystemExit, match="allow-test"):
        cli.main(["eval", str(cfg), "--runtime", "fake", "--results-dir", str(tmp_path)])


def test_score_refuses_changed_manifest(tmp_path, monkeypatch):
    import yaml

    from lab.core.config import ROOT, load_experiment
    from lab.evaluation.scoring import render_eval
    from lab.experiments.runner import run_experiment
    from lab.runtimes.fake import FakeRuntime

    resolved = load_experiment(ROOT / "configs/experiments/eval_dev_7b.yaml", runtime="fake")
    store = run_experiment(resolved, runtime=FakeRuntime(), results_dir=tmp_path,
                           preflight_overrides={"ac_power": True, "cpu_percent": 0.0}, log=lambda _: None)
    cfg = yaml.safe_load((store.run_dir / "config.yaml").read_text())
    cfg["dataset_sha256"] = "0" * 64                    # as if the manifest changed after the run
    (store.run_dir / "config.yaml").write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="different version"):
        render_eval(store.run_dir)
