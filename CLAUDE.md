# CLAUDE.md: working agreement for this repo

## What this project is
**Open LLM Systems Lab**: controlled, hypothesis-driven experiments on how model size, quantization, decoding and context length affect the quality, speed and memory of local LLMs (MLX-LM on an M4 Pro, 24 GB). It is portfolio and PhD-application evidence of LLM understanding, **not** a model leaderboard.

**`docs/DESIGN.md` is the single source of truth** for scope, hypotheses, methodology and build order. Read the relevant section before working on a module. If a decision changes, update DESIGN.md first.

## How we work
- **One module at a time**, in the order in DESIGN.md §11 (M0 → M8; M7 is dropped). Stop after each module for the user's review:
  - a demo command;
  - tests passing;
  - a short "what you should understand from this module" note explaining the LLM concepts involved.
- **The user learns alongside implementation.** Explain the *mechanism* behind every number and the *prediction* it is checked against. Point out clearly where theory and measurement disagree. Correct misconceptions directly.
- **Prediction first.** Every experiment states its hypotheses with numeric predictions, computed by code from `config.json` and the hardware constants measured in E0, before results are shown.
- **Never edit generated reports by hand.** Every number comes from stored runs (JSONL is the source of truth; SQLite is a rebuildable index).
- **Validate, don't just run.** Sanity-check measurements against physics, spot-check evaluators on real outputs, and audit the dataset's gold answers. The predecessor project's v1 failed because its metrics were wrong.

## Ask the user first
- Large model downloads (list repo + size; the user directs them).
- Anything needing `sudo` (e.g. raising `iogpu.wired_limit_mb`).
- Long benchmark runs: the user must be on AC power with an idle machine.
- Git commits and pushes: the user commits; suggest a short commit message.

## Decisions already made (2026-12-01)
- Model family: **Qwen2.5-Instruct** (0.5B, 1.5B, 3B, 7B, 14B). Not Qwen3, because its thinking mode confounds timing and evaluation.
- Primary runtime **MLX-LM**. Ollama is optional, used only for E9; the user deleted the pilot's Ollama models.
- **Fine-tuning/LoRA is out of scope** (the user does it in another project). E8 and M7 are unused IDs.
- **E10 (constrained vs prompt-only JSON decoding)** is included, in module M4.
- Quantized variants are converted locally with `mlx_lm.convert` from the same bf16 weights (group size 64).
- Predecessor repo: github.com/alikhanloodhe/Local-LLM-Analysis (archived pilot). Its useful code (bootstrap stats, instruction checks, extraction scoring, environment capture, Ollama client, test fakes) is ported from GitHub at commit `51fbae0`: stats, environment capture and fakes in M0; instruction checks and extraction scoring in M2; the Ollama client in M6, only if E9 is run. The local copy was deleted.

## Current status
- **M0 (Foundation) and M1 (Benchmark engine) done and committed.**
- **M2 (Evaluation engine) done, awaiting review (2026-12-01).**
  - core_v1 has 200 items (50 dev / 150 test). It is built from pinned sources in `datasets/raw/` (git-ignored, ~39 MB); items and manifest are committed.
  - There are 8 evaluators and a scorer, and 76 offline tests pass.
  - Deliverable: run `20261201-212010-eval_dev_7b` with `eval_report.md`.
  - All 50 dev responses were checked by hand; two flaws were fixed (currency prompt, truncation). See DESIGN.md §11.2.
  - **The test split has never been run.**
- **Next: M3 (Scaling + quantization).** It needs the stage-B downloads (ask first): `mlx-community/Qwen2.5-14B-Instruct-4bit` (8.31 GB), `Qwen/Qwen2.5-7B-Instruct` bf16 (15.23 GB), `Qwen/Qwen2.5-3B-Instruct` bf16 (6.17 GB).

## Commands
```bash
source .venv/bin/activate
pytest                                   # offline tests (FakeRuntime; no models needed)
lab models [--download ID ...]           # registry + download status (ask before downloading)
lab run configs/experiments/smoke.yaml   # [--runtime fake] [--allow-battery]
lab calibrate                            # E0 -> results/hardware_constants.json
lab bench configs/experiments/bench_stage_a.yaml   # predictions -> timed run -> report
lab report <run_id>                      # regenerate report.md + chart from stored files
lab data download|build|verify         # pinned dataset sources -> core_v1 items + manifest (hash-checked)
lab eval configs/experiments/eval_dev_7b.yaml   # generate on dev, then score (test split needs --allow-test)
lab score <run_id>                       # re-score an eval run from stored records
lab db rebuild                           # SQLite index from results/runs/*/records.jsonl
```
