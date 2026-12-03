# Open LLM Systems Lab

A reproducible study of how **model size, quantization, decoding strategy and context length**
affect the **quality, speed and memory** of open-weight LLMs running locally on Apple Silicon,
and whether first-principles models of transformer inference predict those effects.

> **Status:** building (M0 foundation, M1 benchmark engine, M2 evaluation engine done; next M3). Preliminary speed/memory results only. The design, hypotheses and build plan are in
> **[docs/DESIGN.md](docs/DESIGN.md)**. Earlier pilot results are in [reports/pilot/](reports/pilot/).

## Approach

Every experiment states a mechanism and a numeric prediction *before* it runs, then measures
it under controlled conditions. For example, decode is memory-bandwidth bound, so
decode tok/s ≈ bandwidth ÷ bytes read per token.

| ID | Experiment | Independent variable |
|---|---|---|
| E0 | Hardware calibration | — |
| E1 | Model scaling | Qwen2.5 0.5B → 14B |
| E2 | Quantization | bf16 / 8 / 6 / 4 / 3-bit |
| E3 | Temperature | T ∈ {0, 0.3, 0.7, 1.0, 1.3} |
| E4 | Top-p / top-k | sampling grid |
| E5 | Context length and prompt caching | 128 → 16k tokens |
| E6 | KV-cache settings | KV precision, rotating window |
| E7 | Concurrency | 1 / 2 / 4 / 8 requests |
| E10 | Structured output | constrained vs prompt-only JSON |

## Layout

```
configs/      model registry and experiment configs
datasets/     raw (ignored), processed items, manifests, generators
src/lab/      core · runtimes · benchmarking · evaluation · experiments · analysis · api · cli
dashboard/    Streamlit app (M8)
models/       locally converted weights (ignored)
results/      run outputs (ignored) and SQLite index
reports/      paper/ and pilot/
docs/         DESIGN.md
tests/
```

## Setup

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,eval]"
pytest                                   # offline (FakeRuntime)
lab models                               # registry + download status
lab run configs/experiments/smoke.yaml   # end-to-end on Qwen2.5-0.5B 4-bit
lab calibrate                            # E0 -> results/hardware_constants.json
lab bench configs/experiments/bench_stage_a.yaml   # predicted vs measured speed and memory
lab db rebuild                           # SQLite index from the JSONL runs
```

Hardware used: MacBook Pro, Apple M4 Pro (14-core CPU, 20-core GPU), 24 GB unified memory.
