"""M8: ledger parsing, number check, site build and README block, on synthetic files."""

from __future__ import annotations

import json

import pytest

from lab.publish import (NUM_RE, build_ledger, build_site, check_numbers, check_site_text, ledger_markdown,
                         normalize_verdict, numbers_in, parse_hypotheses, scoped_corpora, text_problems,
                         update_readme_block)

REPORT = """# E9 report

| Hypothesis | Rule | Verdict | Evidence |
|---|---|---|---|
| H9.1 | step within ±10% | **supported** | 18.1 vs 18.0 ms (+0.6%) |
| H9.2 | ratio > 1 | **partly supported** | 0.73 vs 0.53 s |
| H9.3 | crossover exists | **not supported** | none up to 16,384 |

## Sensitivity
| Hypothesis | primary | variant |
|---|---|---|
| H9.1 | supported | supported |

![chart](chart.png)

See the [audit](audit.md).
"""


def test_parse_hypotheses_reads_only_bold_verdict_rows():
    rows = parse_hypotheses(REPORT)
    assert [r["id"] for r in rows] == ["H9.1", "H9.2", "H9.3"]
    assert [r["verdict"] for r in rows] == ["supported", "partly", "not supported"]
    assert rows[0]["evidence"] == "18.1 vs 18.0 ms (+0.6%)"


@pytest.mark.parametrize("raw,norm", [("supported", "supported"), ("partly supported", "partly"), ("partly", "partly"),
                                      ("not supported", "not supported"), ("Not Supported", "not supported")])
def test_normalize_verdict(raw, norm):
    assert normalize_verdict(raw) == norm


def test_number_regex_units_signs_and_sentence_ends():
    assert NUM_RE.findall("0.900 vs 0.892. 8.6x, −0.117, 1,024 tokens, e7_serving, 2026-12-06") == \
        ["0.900", "0.892", "8.6", "−0.117", "1,024", "2026"]


def _site(tmp_path):
    root = tmp_path
    d = root / "results" / "analysis" / "e9"
    d.mkdir(parents=True)
    (d / "report.md").write_text(REPORT)
    (d / "audit.md").write_text("# audit\n\nAll 12.5% fine.\n")
    (d / "chart.png").write_bytes(b"\x89PNG fake")
    pr = root / "results" / "runs" / "p9"
    pr.mkdir(parents=True)
    (pr / "report.md").write_text("# predictions\n\npredicted 18.0 ms\n")
    (root / "results" / "hardware_constants.json").write_text(json.dumps({"constants": {"bandwidth_gbs": 236.4361}}))
    cfg = {"site_dir": "site", "title": "T", "subtitle": "S", "readme_block": "README.md",
           "experiments": [{"slug": "e9", "id": "E9", "title": "E9 test", "dir": "results/analysis/e9",
                            "predictions": "results/runs/p9"}]}
    return root, cfg


def _text():
    return {"central_question": "Q?", "central_answer": "Mostly.",
            "setup": [{"label": "Hardware", "value": ["M4 Pro", "236.4 GB/s"]}, {"label": "Data", "value": "one line"}], "method": ["Predict: compute 236.4 GB/s.", "Run: judge."],
            "key_findings": [{"title": "Predicted", "items": [{"link": "H9.1", "claim": "It holds.", "why": "18.1 vs 18.0 ms."}]},
                             {"title": "Surprised", "items": [{"link": "H9.2", "claim": "It broke.", "why": "why."}]}],
            "questions": [{"slug": "q9", "label": "Nine", "question": "Does it hold?", "teaser": "Mostly.",
                           "experiments": ["e9"], "answer": ["Speed: 18.1 vs 18.0 ms."],
                           "tiles": [{"value": "+0.6%", "label": "step time error"}],
                           "figures": [{"src": "e9/chart.png", "caption": "chart"}]}],
            "hypotheses": {h: {"claim": f"claim {h}", "why": f"why {h}", "area": "speed", "pred": "18.0 ms",
                               "meas": "18.1 ms"} for h in ("H9.1", "H9.2", "H9.3")}}


def test_site_build_question_pages_and_links(tmp_path):
    root, cfg = _site(tmp_path)
    ledger = build_ledger(cfg, root)
    assert len(ledger) == 3 and ledger[0]["page"] == "e9"
    res = build_site(cfg, ledger, root, text=_text())
    assert res.missing == []                                          # every local link and image resolves
    (root / "results" / "outside.png").write_bytes(b"x")
    t = _text()
    t["questions"][0]["figures"].append({"src": "../results/outside.png", "caption": "c"})
    assert any("outside the site folder" in m for m in build_site(cfg, ledger, root, text=t).missing)
    res = build_site(cfg, ledger, root, text=_text())
    page = (root / "site" / "e9" / "index.html").read_text()
    assert 'href="audit.html"' in page and "predictions.html" in page and 'class="badge supported"' in page
    assert 'href="../q/q9.html"' in page                              # full report links back to its question
    assert (root / "site" / "e9" / "chart.png").exists() and (root / "site" / "e9" / "predictions.html").exists()
    index = (root / "site" / "index.html").read_text()
    assert 'href="q/q9.html"' in index and "Does it hold?" in index and "H9.1" not in index.replace('title="H9', "")
    q = (root / "site" / "q" / "q9.html").read_text()
    assert "why H9.2" in q and "claim H9.3" in q and "18.1 vs 18.0 ms (+0.6%)" in q
    assert '<details class="hyp partly" id="H9.2">' in q and '<details class="ev">' in q   # three layers
    assert q.index('id="held"') < q.index('id="H9.1"') < q.index('id="failed"') < q.index('id="H9.2"')
    assert "<b>Speed.</b>" in q and "<b>+0.6%</b>" in q and "<em>Predicted</em>18.0 ms" in q
    assert "../e9/chart.png" in q and 'class="badge not"' in q and 'id="theme"' in q
    assert "<dd><ul><li>M4 Pro</li><li>236.4 GB/s</li></ul></dd>" in index and "<dd>one line</dd>" in index
    assert 'href="findings.html"' in index and "<b>Short answer.</b> Mostly." in index
    f = (root / "site" / "findings.html").read_text()
    assert 'href="q/q9.html#H9.1"' in f and "18.1 vs 18.0 ms." in f and f.index("Predicted") < f.index("Surprised")
    assert 'class="badge partly"' in f                                # H9.2's verdict shown next to its finding
    hyp = (root / "site" / "hypotheses.html").read_text()
    assert hyp.count('<tr data-v=') == 3 and 'data-v="partly"' in hyp
    assert json.loads((root / "site" / "ledger.json").read_text())[1]["verdict"] == "partly"


def test_text_problems_flags_missing_and_unknown(tmp_path):
    root, cfg = _site(tmp_path)
    ledger = build_ledger(cfg, root)
    t = _text()
    assert text_problems(t, ledger, cfg) == []
    del t["hypotheses"]["H9.2"]
    t["hypotheses"]["H9.9"] = {"claim": "c", "why": "w"}
    t["questions"][0]["experiments"].append("e8")
    t["hypotheses"]["H9.3"]["area"] = "vibes"
    t["key_findings"][0]["items"][0]["link"] = "H9.7"
    assert text_problems(t, ledger, cfg) == ["site_text: H9.2 has no claim/why/pred/meas",
                                             "site_text: H9.3 area must be one of speed, memory, quality",
                                             "site_text: H9.9 is not in the ledger",
                                             "site_text: question q9 names unknown experiment e8",
                                             "site_text: key finding links to unknown hypothesis H9.7"]


def test_site_text_numbers_checked_in_scope(tmp_path):
    root, cfg = _site(tmp_path)
    scoped = scoped_corpora(cfg, root)
    corpus = numbers_in([root / "results" / "hardware_constants.json"], roundings=True)
    t = _text()
    assert check_site_text(t, cfg, corpus, scoped) == []             # 236.4 from the constants, 18.1 from E9
    t["hypotheses"]["H9.1"]["why"] = "measured 18.1, invented 0.917"
    t["questions"][0]["answer"].append("ratio 4.37")
    t["questions"][0]["tiles"].append({"value": "7.77", "label": "x"})
    t["hypotheses"]["H9.3"]["meas"] = "19.9 ms"
    t["central_answer"] = "within 3.9%"
    t["setup"][0]["value"].append("99.1 GB")
    t["key_findings"][1]["items"][0]["why"] = "cost 0.333"
    assert check_site_text(t, cfg, corpus, scoped) == ["99.1 (home)", "3.9 (home)", "0.333 (finding H9.2)", "4.37 (q9)", "7.77 (q9)",
                                                       "0.917 (H9.1)", "19.9 (H9.3)"]


def test_readme_block_replaced_between_markers(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text("intro\n<!-- ledger:start -->\nold\n<!-- ledger:end -->\nouttro\n")
    ledger = [{"experiment": "E9", "id": "H9.1", "verdict": "supported", "source": "x/report.md"}]
    assert update_readme_block(readme, ledger_markdown(ledger)) is True
    text = readme.read_text()
    assert "old" not in text and "| E9 | H9.1 | supported |" in text and text.endswith("outtro\n")
    assert update_readme_block(readme, ledger_markdown(ledger)) is False          # idempotent
    (tmp_path / "bad.md").write_text("no markers")
    with pytest.raises(ValueError):
        update_readme_block(tmp_path / "bad.md", "x")


def test_number_check_catches_invented_numbers_and_scopes_sections(tmp_path):
    root, cfg = _site(tmp_path)
    corpus = numbers_in([root / "results" / "analysis" / "e9" / "report.md"])
    scoped = scoped_corpora(cfg, root)
    text = tmp_path / "paper.md"
    text.write_text("# 3. Setup\n\nBandwidth 236.4 GB/s in 2026, `run 20261206-132919`, models 0.5B and 14B.\n\n"
                    "## 5.1 Something (E9)\n\nStep 18.1 vs 18.0 ms; ratio 0.73; audit 12.5; invented 0.917.\n\n"
                    "## 6. Discussion\n\nNone up to 16,384.\n")
    bad = check_numbers([text], corpus, scoped)
    assert bad == {str(text): ["236.4", "0.917 (E9)"]}                # 236.4 is only in the constants (not in corpus)
    corpus |= numbers_in([root / "results" / "hardware_constants.json"], roundings=True)
    assert check_numbers([text], corpus, scoped) == {str(text): ["0.917 (E9)"]}
    other = tmp_path / "other.md"
    other.write_text("## 5.2 Other (E9)\n\n16,384 tokens.\n")         # in E9's report: passes in scope
    assert check_numbers([other], set(), scoped) == {}
