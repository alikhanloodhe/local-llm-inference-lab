"""E7 (M6 Task 1): prediction arithmetic, block schedule, and the streaming client against a fake SSE server."""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from lab.analysis.predictions import ModelFacts
from lab.experiments.serving import predict_cells, request_metrics, run_block, schedule, server_command

ARCH = {"hidden_size": 64, "num_hidden_layers": 2, "intermediate_size": 128, "vocab_size": 100,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16, "tie_word_embeddings": False}
FACTS = ModelFacts("toy", ARCH, {"model.embed_tokens.weight": 1_000, "model.layers.0.w": 9_000})
CONST = {"bandwidth_gbs": 1e-6, "per_token_overhead_ms": 1.0}        # 1,000 bytes per second: easy numbers


def test_predictions_bandwidth_staircase_and_ttft():
    kvt = 2 * 2 * 2 * 16 * 2                                           # 256 bytes per token
    rows = predict_cells(FACTS, CONST, lengths=[100], batch_sizes=[1, 4], out_tokens=20, R=1e6, t0=0.5,
                         probe_ms={1: 20_000.0, 4: 30_000.0}, probe_base=50)
    r1, r4 = rows
    ctx = 100 + 10
    # bandwidth model: overhead + (weights without the untied embedding + B · KV(ctx)) / bandwidth
    assert r1["step_ms_bw"] == pytest.approx(1.0 + (9_000 + kvt * ctx) / 1_000 * 1e3)
    assert r4["step_ms_bw"] == pytest.approx(1.0 + (9_000 + 4 * kvt * ctx) / 1_000 * 1e3)
    assert r4["tps_bw"] == pytest.approx(4 / (r4["step_ms_bw"] / 1e3))
    # staircase: probe(B) minus the probe's own KV read, plus B separate caches
    assert r4["step_ms_stair"] == pytest.approx(30_000.0 - kvt * 50 + 4 * kvt * ctx)
    # TTFT: B prompts prefilled together cost B times one prompt's FLOPs
    assert r4["ttft_s"] - 0.5 == pytest.approx(4 * (r1["ttft_s"] - 0.5))
    assert r4["latency_s_bw"] == pytest.approx(r4["ttft_s"] + 19 * r4["step_ms_bw"] / 1e3)


def test_predictions_without_probe_size():
    rows = predict_cells(FACTS, CONST, lengths=[10], batch_sizes=[3], out_tokens=2, R=1e6, t0=0.0,
                         probe_ms={1: 1.0}, probe_base=0)
    assert rows[0]["step_ms_stair"] is None and rows[0]["tps_stair"] is None


def test_schedule_shuffles_each_repetition_and_covers_all_cells():
    s = schedule([128, 4096], [1, 2, 4, 8], reps=3, seed=0)
    assert len(s) == 24
    for rep in range(3):
        cells = [(L, B) for r, L, B in s if r == rep]
        assert sorted(cells) == sorted((L, B) for L in (128, 4096) for B in (1, 2, 4, 8))
    assert schedule([128, 4096], [1, 2, 4, 8], 3, 0) == s                # seeded


def test_server_command_disables_prompt_cache_by_default():
    cmd = server_command("/m", 1234, {})
    assert cmd[cmd.index("--prompt-cache-size") + 1] == "0"
    assert cmd[cmd.index("--port") + 1] == "1234"


def test_request_metrics_uses_usage_token_count():
    # 5 tokens, but only 4 produced visible text: steps between first and last chunk = tokens − 1 = 4
    r = {"t_send": 1.0, "chunk_times": [1.5, 1.6, 1.8, 1.9], "usage": {"completion_tokens": 5}}
    m = request_metrics(r)
    assert m["ttft_s"] == pytest.approx(0.5)
    assert m["step_ms"] == pytest.approx(0.4 / 4 * 1e3)
    assert m["latency_s"] == pytest.approx(0.9)
    assert m["output_tokens"] == 5


class _FakeSSE(BaseHTTPRequestHandler):
    """Streams one chunk per token, 10 ms apart, then a usage chunk and [DONE] (the mlx_lm.server format)."""

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.bodies.append(body)
        self.send_response(200)
        self.send_header("Content-type", "text/event-stream")
        self.end_headers()
        n = body["max_tokens"]
        for i in range(n):
            time.sleep(0.01)
            ch = {"delta": {"content": f"t{i} "}, "finish_reason": "length" if i == n - 1 else None}
            self.wfile.write(f"data: {json.dumps({'choices': [ch]})}\n\n".encode())
            self.wfile.flush()
        usage = {"choices": [], "usage": {"prompt_tokens": 7, "completion_tokens": n, "total_tokens": 7 + n,
                                          "prompt_tokens_details": {"cached_tokens": 0}}}
        self.wfile.write(f"data: {json.dumps(usage)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


@pytest.fixture()
def fake_server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _FakeSSE)
    srv.bodies = []
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield srv
    srv.shutdown()


def test_run_block_streams_all_requests_together(fake_server):
    port = fake_server.server_address[1]
    bodies = [{"messages": [], "max_tokens": 6, "stream": True, "logit_bias": {"151645": -1e9}} for _ in range(3)]
    out = run_block(port, bodies)
    assert len(fake_server.bodies) == 3 and fake_server.bodies[0]["logit_bias"] == {"151645": -1e9}
    for r in out:
        assert "error" not in r
        assert r["text"] == "t0 t1 t2 t3 t4 t5 "
        assert r["finish_reason"] == "length"
        assert r["usage"]["completion_tokens"] == 6 and len(r["chunk_times"]) == 6
        m = request_metrics(r)
        assert 5 <= m["step_ms"] <= 50                                  # ~10 ms per token
    assert max(r["t_send"] for r in out) - min(r["t_send"] for r in out) < 0.05   # released together


def test_run_block_records_errors():
    out = run_block(1, [{"messages": [], "max_tokens": 1}])              # nothing listens on port 1
    assert "error" in out[0]


def test_report_end_to_end_on_synthetic_run(tmp_path, monkeypatch):
    """Synthetic serving run: step time follows the bandwidth model exactly at B = 1 and 2, +50% at B = 4 and 8."""
    import yaml

    from lab.analysis import serving_report

    runs = tmp_path / "runs"
    pred_rows = predict_cells(FACTS, CONST, lengths=[128, 4096], batch_sizes=[1, 2, 4, 8], out_tokens=8, R=1e6, t0=0.1,
                              probe_ms={1: 9_000.0, 2: 9_500.0, 4: 13_000.0, 8: 13_500.0}, probe_base=10)
    (runs / "pred").mkdir(parents=True)
    (runs / "pred" / "predictions.json").write_text(json.dumps({"model_id": "toy", "output_tokens": 8, "rows": pred_rows}))
    (runs / "serve").mkdir()
    recs, block = [], 0
    for rep in range(2):
        for r in pred_rows:
            step = r["step_ms_bw"] * (1.5 if r["B"] >= 4 else 1.0) / 1e3
            for slot in range(r["B"]):
                pid = f"p{slot % 2}"
                times = [r["ttft_s"] + i * step for i in range(8)]
                text = "same" if not (r["B"] == 8 and slot == 2) else "flipped"
                recs.append({"block": block, "repetition": rep, "is_warmup": False, "L": r["L"], "B": r["B"], "slot": slot,
                             "prompt_id": pid, "prompt_tokens": r["L"], "cached_tokens": 0, "output_tokens": 8,
                             "t_send": 0.0, "chunk_times": times, "ttft_s": r["ttft_s"], "step_ms": step * 1e3,
                             "latency_s": times[-1], "block_wall_s": times[-1], "text": text, "error": None})
            block += 1
    (runs / "serve" / "records.jsonl").write_text("\n".join(json.dumps(x) for x in recs) + "\n")
    monkeypatch.setattr(serving_report, "RUNS", runs)
    cfg = tmp_path / "e7.yaml"
    cfg.write_text(yaml.safe_dump({"analysis": "e7_test", "serving_run": "serve", "predict_run": "pred"}))
    out = serving_report.run_serving(cfg, out_root=tmp_path / "analysis")
    s = json.loads((out / "summary.json").read_text())
    assert s["verdicts"]["H7.1"][0] == "partly" and s["verdicts"]["H7.1"][1].startswith("4/8")
    assert s["verdicts"]["H7.2"][0] == "supported"
    assert s["validity"]["errors"] == 0 and s["validity"]["max_first_chunk_spread_steps"] == 0
    c8 = next(x for x in s["identical_to_single"] if x["L"] == 128 and x["B"] == 8)
    assert c8["share"] == pytest.approx(3 / 4) and c8["n"] == 8      # prompt p0 only: slots 0, 2, 4, 6 × 2 reps
    c = next(x for x in s["cells"] if x["L"] == 128 and x["B"] == 2)
    assert c["tps"] == pytest.approx(2 / (c["step_ms_bw"] / 1e3))
    assert (out / "serving.png").exists() and "**pass**" in (out / "report.md").read_text()
