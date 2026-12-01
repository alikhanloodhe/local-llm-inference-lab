"""M0 foundation: config schema, metric arithmetic, preflight, storage, and the offline pipeline."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest
from pydantic import ValidationError

from lab import cli
from lab.benchmarking.calibration import per_token_overhead_ms
from lab.core.config import ROOT, ExperimentConfig, GenerationConfig, ModelSpec, PreflightConfig, load_experiment, load_registry
from lab.core.preflight import PreflightError, run_preflight
from lab.core.storage import rebuild
from lab.experiments.runner import run_experiment
from lab.runtimes.base import GenerationResult
from lab.runtimes.fake import FakeRuntime

SMOKE = ROOT / "configs/experiments/smoke.yaml"
NO_PREFLIGHT = {"ac_power": True, "cpu_percent": 0.0}


# --- config ---------------------------------------------------------------------------------------

def test_registry_pins_full_revisions():
    reg = load_registry()
    assert {m.id for m in reg.models} >= {"qwen0.5b-q4", "qwen7b-q4", "qwen7b-bf16"}
    assert all(len(m.revision) == 40 for m in reg.models if m.repo)
    assert reg.get("qwen7b-q4").quant_label == "q4g64"
    with pytest.raises(KeyError):
        reg.get("llama")


def test_model_spec_rejects_short_revision():
    with pytest.raises(ValidationError):
        ModelSpec(id="x", repo="a/b", revision="abc123")


def test_smoke_config_resolves_and_hash_is_stable():
    a, b = load_experiment(SMOKE), load_experiment(SMOKE)
    assert a.models[0].repo == "mlx-community/Qwen2.5-0.5B-Instruct-4bit"
    assert a.config_hash == b.config_hash
    assert load_experiment(SMOKE, runtime="fake").config_hash != a.config_hash


def test_config_typos_are_errors():
    with pytest.raises(ValidationError):
        GenerationConfig(temprature=0.7)
    with pytest.raises(ValidationError):
        ExperimentConfig(experiment="x", models=["m"], prompts=[{"id": "p", "text": "a"}, {"id": "p", "text": "b"}])


# --- metrics --------------------------------------------------------------------------------------

def test_decode_tps_excludes_first_token():
    # 11 tokens: the first arrives at 0.1 s, the remaining 10 take 0.5 s -> 20 tok/s, not 22.
    r = GenerationResult(text="", rendered_prompt="", prompt_tokens=50, output_tokens=11, finish_reason="stop",
                         t_first_token=0.1, t_last_token=0.6, peak_memory_bytes=None)
    assert r.decode_tps == pytest.approx(20.0)
    assert r.prefill_tps == pytest.approx(500.0)
    one = GenerationResult(text="", rendered_prompt="", prompt_tokens=5, output_tokens=1, finish_reason="stop",
                           t_first_token=0.1, t_last_token=0.1, peak_memory_bytes=None)
    assert one.decode_tps is None


def test_overhead_split():
    # 300 MB at 250 GB/s streams in 1.2 ms; measured 3.0 ms -> 1.8 ms fixed overhead.
    o = per_token_overhead_ms(3.0, 300_000_000, 250.0)
    assert o["weight_stream_ms"] == pytest.approx(1.2)
    assert o["overhead_ms"] == pytest.approx(1.8)
    assert o["implied_bandwidth_gbs"] == pytest.approx(100.0)


# --- preflight ------------------------------------------------------------------------------------

def test_preflight_refuses_battery():
    with pytest.raises(PreflightError):
        run_preflight(PreflightConfig(), ac_power=False, cpu_percent=0)
    rep = run_preflight(PreflightConfig(), ac_power=False, cpu_percent=0, allow_battery=True)
    assert any("battery" in w for w in rep.warnings)


def test_preflight_warns_on_busy_machine():
    rep = run_preflight(PreflightConfig(max_background_cpu=20), ac_power=True, cpu_percent=55)
    assert any("CPU" in w for w in rep.warnings)


# --- pipeline -------------------------------------------------------------------------------------

def _run_fake(tmp_path: Path):
    resolved = load_experiment(SMOKE, runtime="fake")
    rt = FakeRuntime()
    store = run_experiment(resolved, runtime=rt, results_dir=tmp_path, preflight_overrides=NO_PREFLIGHT,
                           log=lambda _: None)
    return resolved, rt, store


def test_pipeline_writes_records_and_index(tmp_path):
    resolved, rt, store = _run_fake(tmp_path)
    cfg = resolved.config
    expected = cfg.benchmark.warmup_runs + len(cfg.prompts) * cfg.benchmark.repetitions
    records = list(store.records())
    assert len(records) == expected == len(rt.calls)

    for name in ("config.yaml", "environment.json", "summary.json"):
        assert (store.run_dir / name).is_file()
    r = records[-1]
    # Self-describing: identity, settings, raw prompt and output, timings.
    for key in ("run_id", "config_hash", "model_repo", "model_revision", "quant", "seed", "user_text",
                "rendered_prompt", "text", "ttft_s", "decode_tps", "peak_memory_bytes", "is_warmup"):
        assert key in r, key
    assert r["decode_tps"] == pytest.approx(100.0)        # FakeRuntime's decode rate

    con = sqlite3.connect(tmp_path / "lab.db")
    assert con.execute("SELECT COUNT(*) FROM records").fetchone()[0] == expected
    assert con.execute("SELECT COUNT(*) FROM records WHERE is_warmup = 0").fetchone()[0] == \
        len(cfg.prompts) * cfg.benchmark.repetitions
    summary = json.loads((store.run_dir / "summary.json").read_text())
    assert summary["models"]["qwen0.5b-q4"]["n_timed"] == len(cfg.prompts) * cfg.benchmark.repetitions


def test_db_is_rebuildable_from_jsonl(tmp_path):
    _run_fake(tmp_path)
    _run_fake(tmp_path)
    (tmp_path / "lab.db").unlink()
    counts = rebuild(tmp_path)
    assert len(counts) == 2
    con = sqlite3.connect(tmp_path / "lab.db")
    assert con.execute("SELECT COUNT(*) FROM records").fetchone()[0] == sum(counts.values())
    assert con.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 2


def test_greedy_repetitions_are_identical(tmp_path):
    _, _, store = _run_fake(tmp_path)
    by_prompt: dict[str, set[str]] = {}
    for r in store.records():
        by_prompt.setdefault(r["prompt_id"], set()).add(r["text"])
    assert all(len(texts) == 1 for texts in by_prompt.values())


def test_cli_run_with_fake_runtime(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("lab.experiments.runner.run_preflight", lambda *a, **k: run_preflight(PreflightConfig(), **NO_PREFLIGHT))
    assert cli.main(["run", str(SMOKE), "--runtime", "fake", "--results-dir", str(tmp_path)]) == 0
    assert "median decode 100.0 tok/s" in capsys.readouterr().out


def test_stale_db_schema_is_rebuilt(tmp_path):
    _run_fake(tmp_path)
    con = sqlite3.connect(tmp_path / "lab.db")
    con.execute("ALTER TABLE records DROP COLUMN rss_bytes")     # simulate an index built by older code
    con.commit()
    con.close()
    _run_fake(tmp_path)                                          # must not fail; rebuilds then indexes
    con = sqlite3.connect(tmp_path / "lab.db")
    assert con.execute("SELECT COUNT(DISTINCT run_id) FROM records").fetchone()[0] == 2
