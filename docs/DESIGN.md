# Open LLM Systems Lab: Design Document

**Status:** v1.4 (M0–M3 done; E3–E10 scope review 2026-12-05: E9 removed, E4 grid cut, low-value hypotheses dropped) · **Date:** 2026-12-05
**Hardware:** MacBook Pro, Apple M4 Pro (14-core CPU, 20-core GPU), 24 GB unified memory, macOS
**How to use this document:** it is the single source of truth for scope, methodology and build order.
Each build module (§11) is implemented and reviewed one at a time. When a decision changes, update this file first.

---

## 1. Objective

### 1.1 What the project demonstrates

| # | Competency | Demonstrated by |
|---|---|---|
| 1 | **Theoretical understanding.** How LLMs generate text: decoding, softmax/temperature, quantization, prefill vs decode, KV cache | Every experiment starts from a *first-principles prediction* derived from the model's architecture and the hardware's limits |
| 2 | **Practical understanding.** Running, benchmarking, evaluating and optimizing open-weight LLMs locally | A runtime-agnostic benchmark and evaluation framework on MLX-LM, quantizing models yourself |
| 3 | **Research understanding.** Forming hypotheses, running controlled experiments, analyzing, stating limitations, defending conclusions | Pre-registered hypotheses, one variable changed at a time, repeated measurements, CIs, held-out test set, a paper-style report |

### 1.2 Central research question

> **How do model size, quantization, decoding strategy and context length influence the quality, speed and memory consumption of locally deployed LLMs, and can first-principles models of transformer inference predict those effects?**

Final applied question that ties the study together:

> *Which model configuration gives the best accuracy under a defined latency and memory budget?* (answered with a quality-vs-cost Pareto frontier)

### 1.3 What this project is not

- Not a chatbot, and not a "which model is fastest" leaderboard.
- The goal is to explain **why** a configuration behaves as it does, and to show where the explanation holds and where it breaks.

---

## 2. Research method: prediction first

Every experiment follows the same loop. This loop is what makes the results defensible.

```
1. Question       e.g. "Why does a smaller model decode faster?"
2. Mechanism      decode is matrix-vector work; every weight is read once per token → memory-bandwidth bound
3. Prediction     decode tok/s ≈ k · bandwidth / bytes_read_per_token   (computed from config.json + calibrated hardware constants)
4. Controlled run change ONE variable, fix everything else, repeat, warm up
5. Compare        predicted vs measured, with 95% CI; state supported / not supported
6. Explain gaps   e.g. tiny models fall below the line → fixed per-token overhead dominates
```

- **Predictions are computed by code**, not hardcoded. Inputs are each model's `config.json` (layers, KV heads, head dim, vocab, tied embeddings) and its weight file sizes, plus hardware constants measured in E0.
- **Hypotheses are written down before the run** (in the experiment config and in §8 below). A hypothesis that fails is reported as failed, together with the reason.

---

## 3. Hardware and first-principles constants

| Constant | Spec value | How it is used | Measured in |
|---|---|---|---|
| Memory bandwidth | 273 GB/s (M4 Pro spec) | Decode ceiling = BW / bytes read per token | E0 (MLX copy/reduce microbenchmark) |
| GPU matmul throughput | to be measured | Prefill ceiling ≈ FLOPs / (2N + attention) | E0 (MLX bf16 matmul microbenchmark) |
| Per-token fixed overhead | to be measured | Explains why tiny models miss the bandwidth line | E0 (0.5B model, very short outputs) |
| GPU wired-memory limit | ~75% of 24 GB by default | Decides whether 7B bf16 (15.2 GB) can run | E0 (inspect `iogpu.wired_limit_mb`) |

E0 is implemented as `lab calibrate`, which writes the measured values to `results/hardware_constants.json`. Predictions read that file, never this table.
- **Bandwidth constant:** the 4-bit quantized matrix-vector kernel (65536×8192, group 64), because that is the operation decode actually runs. A plain reduce and a copy are measured alongside it for comparison.
- **Overhead method:** t_token(0.5B) − weight_bytes / BW_qmatvec. This assumes t_token = overhead + bytes/BW, which M1 tests across four sizes.

**Pilot evidence (Ollama, Nov 2026):** the bandwidth model already explains decode speed. Measured speeds were 80–99% of 273 GB/s ÷ model size for llama3.2:3b (109 tok/s), mistral:7b (54) and qwen2.5:7b (57.5). See §14.

---

## 4. Models

### 4.1 Choice: the Qwen2.5-Instruct family

**Why one family:** scaling claims are only clean when the tokenizer, training recipe and chat template are held constant. The pilot showed that comparing models across families confounds size with training quality (Mistral 7B scored below Llama 3B).

**Why Qwen2.5 specifically:**
- It ships five sizes (0.5B to 14B) that fit in 24 GB at 4-bit.
- Every size has an official bf16 checkpoint, so quantization can be done locally under full control.
- It has a 32k context window and uses grouped-query attention (GQA) with **different KV-head counts across sizes**, which gives the KV-cache experiments real contrast.
- It is well supported in MLX.
- Qwen3 was considered and rejected as the primary family: its thinking mode adds a confound to timing and evaluation. See §13.

### 4.2 Architecture facts (verified from `config.json`, 2026-12-01)

| Model | Layers | Q heads | KV heads | Hidden | Head dim | Tied embed. | KV cache / token (bf16) | KV at 8k ctx |
|---|---|---|---|---|---|---|---|---|
| Qwen2.5-0.5B-Instruct | 24 | 14 | 2 | 896 | 64 | yes | 12 KB | 96 MiB |
| Qwen2.5-1.5B-Instruct | 28 | 12 | 2 | 1536 | 128 | yes | 28 KB | 224 MiB |
| Qwen2.5-3B-Instruct | 36 | 16 | 2 | 2048 | 128 | yes | 36 KB | 288 MiB |
| Qwen2.5-7B-Instruct | 28 | 28 | 4 | 3584 | 128 | no | 56 KB | 448 MiB |
| Qwen2.5-14B-Instruct | 48 | 40 | 8 | 5120 | 128 | no | 192 KB | 1.5 GiB |

KV bytes per token = 2 (K and V) × layers × KV heads × head dim × 2 bytes (bf16).
Note that 14B stores **3.4× more KV per token than 7B**, because it has 8 KV heads where 7B has 4. That is a sharp, testable prediction (E5/E6).

### 4.3 Model inventory and download stages

Sizes were verified on Hugging Face on 2026-12-01. Models are downloaded **in stages, only when the module that needs them starts**.

| Stage | Needed by | Repo | Size | Purpose |
|---|---|---|---|---|
| **A** | M0–M2 | `mlx-community/Qwen2.5-0.5B-Instruct-4bit` | 0.28 GB | Smoke tests, overhead floor, scaling ladder |
| **A** | M0–M2 | `mlx-community/Qwen2.5-1.5B-Instruct-4bit` | 0.87 GB | Scaling ladder, sampling (low-confidence contrast) |
| **A** | M0–M2 | `mlx-community/Qwen2.5-3B-Instruct-4bit` | 1.74 GB | Scaling ladder, context experiments |
| **A** | M0–M2 | `mlx-community/Qwen2.5-7B-Instruct-4bit` | 4.28 GB | Scaling ladder, main workhorse |
| **B** | M3 | `mlx-community/Qwen2.5-14B-Instruct-4bit` | 8.31 GB | Top of scaling ladder |
| **B** | M3 | `Qwen/Qwen2.5-7B-Instruct` (bf16) | 15.23 GB | Quantization baseline; converted locally to 8/6/4/3-bit |
| **B** | M3 | `Qwen/Qwen2.5-3B-Instruct` (bf16) | 6.17 GB | Full quantization ladder that fits comfortably in memory |
| ~~(optional)~~ | ~~E9~~ | ~~Ollama `qwen2.5:7b`~~ | — | Not needed: E9 was removed on 2026-12-05 |

Locally converted models are written by `mlx_lm.convert`, with group size 64 for every bit width:

| Derived model | Approx. size | Bits/weight incl. scales |
|---|---|---|
| Qwen2.5-7B 8-bit | ~8.1 GB | 8.5 |
| Qwen2.5-7B 6-bit | ~6.2 GB | 6.5 |
| Qwen2.5-7B 4-bit | ~4.3 GB | 4.5 |
| Qwen2.5-7B 3-bit | ~3.3 GB | 3.5 |
| Qwen2.5-3B 8/4-bit | ~3.3 / 1.7 GB | 8.5 / 4.5 |

**Disk budget:** about 60 GB in total (131 GB free).
**Licences:** Apache-2.0 for every size except 3B, which uses the Qwen Research licence (non-commercial; fine for this study).

**Why convert locally instead of downloading pre-quantized variants:** every precision then comes from the *same* bf16 weights with the *same* tool and group size. Only the bit width varies. This is the control the v1 pilot lacked.

---

## 5. System architecture

```
┌──────────────────────────────────────────────────────────────┐
│ Interfaces:  CLI (`lab …`)  ·  Streamlit dashboard  ·  FastAPI│
└───────────────────────────────┬──────────────────────────────┘
┌───────────────────────────────▼──────────────────────────────┐
│ Experiment Manager: YAML config → validated (pydantic) →     │
│ expanded grid → schedule (randomized blocks) → preflight     │
└──────────┬──────────────────────────────┬────────────────────┘
┌──────────▼───────────┐       ┌──────────▼────────────────────┐
│ Benchmark Engine     │       │ Evaluation Engine             │
│ TTFT, prefill/decode │       │ per-task evaluators, dataset  │
│ throughput, memory,  │       │ manifests, dev/test split,    │
│ load, concurrency    │       │ human-rating subset           │
└──────────┬───────────┘       └──────────┬────────────────────┘
┌──────────▼──────────────────────────────▼────────────────────┐
│ Runtime adapters (one interface, capability flags)           │
│   MLXRuntime (primary)          OllamaRuntime (not built)     │
└───────────────────────────────┬──────────────────────────────┘
┌───────────────────────────────▼──────────────────────────────┐
│ Storage: results/runs/<run_id>/{config.yaml, environment.json,│
│   records.jsonl, summary.json}  →  indexed into results/lab.db│
└──────────────────────────────────────────────────────────────┘
                  Analysis & reporting (predicted vs measured, CIs, Pareto)
```

### 5.1 Key design decisions

1. **Experiment config is independent of runtime.** The same YAML runs on MLX or Ollama. Experiments ask the runtime for capabilities (`logprobs`, `prompt_cache`, `kv_quant`, `concurrent`) and skip or fail clearly when one is missing.
2. **JSONL is the source of truth, SQLite is a rebuildable index.** Raw records are append-only and never edited. `lab db rebuild` regenerates `lab.db`, and every report and chart is generated from stored data (`lab report <run>`).
3. **Every record is self-describing:** run id, config hash, model repo plus revision (commit sha), quantization, runtime version, seed, raw prompt and raw output.
4. **Predictions live next to measurements.** `src/analysis/predictions.py` computes the expected value from config plus hardware constants, and reports show both side by side.

### 5.2 Runtime interface

```python
class Runtime(Protocol):
    name: str
    capabilities: set[str]            # {"logprobs", "prompt_cache", "kv_quant", "concurrent"}
    def load(self, model: ModelSpec) -> LoadInfo: ...          # load time, resident memory
    def generate(self, req: GenerationRequest) -> GenerationResult: ...
    #   streams internally; records t_request, t_first_token, t_last_token,
    #   prompt_tokens, output_tokens, prefill_tps, decode_tps, peak_memory,
    #   finish_reason, text, optional per-step top-k logprobs
    def unload(self) -> None: ...
    def environment(self) -> dict: ...                          # versions, model digests/revisions
```

MLX implementation notes (verified against the pinned `mlx-lm` 0.32.2 / `mlx` 0.32.5 in M0):
- generation uses `mlx_lm.stream_generate`;
- sampling uses `make_sampler(temp, top_p, top_k, min_p)`;
- peak memory comes from `mx.get_peak_memory()`, reset before each request;
- KV-cache options are `kv_bits`, `kv_group_size` and `max_kv_size`;
- prompt caching uses `make_prompt_cache`;
- logprobs are the full next-token distribution, which enables the entropy and nucleus-size measurements (E3/E4).
- **Timing:** the lab timestamps each streamed token itself. mlx-lm's own `generation_tps` divides N tokens by the time of N−1 decode steps, which inflates short outputs (2× for a 2-token answer). It is stored in `runtime_reported` only, for cross-checking.
- **Sampler order:** `make_sampler` applies top-p/top-k to the *untempered* log-probs and divides by T afterwards, inside `categorical_sampling`. So in mlx-lm, T does **not** change which tokens survive top-p. This bears on H4.3 and is re-checked in M4.
- **Loading never downloads.** Models resolve from the HF cache at the pinned full SHA (`local_files_only`). `lab models --download <id>` fetches them explicitly.

### 5.3 Configuration schema (example)

```yaml
experiment: e2_quantization
hypotheses: [H2.1, H2.2, H2.3, H2.4, H2.5]
runtime: mlx
models:
  - {id: qwen7b-bf16, repo: Qwen/Qwen2.5-7B-Instruct, revision: a09a35458c, quant: bf16}
  - {id: qwen7b-q8,   path: models/qwen2.5-7b-q8,  quant: {bits: 8, group_size: 64}}
  - {id: qwen7b-q4,   path: models/qwen2.5-7b-q4,  quant: {bits: 4, group_size: 64}}
generation:
  temperature: 0.0          # greedy for quality runs
  top_p: 1.0
  top_k: 0
  max_tokens: 512
  seed: 1234
  system_prompt: "You are a helpful assistant."   # explicit, identical for all models
dataset: {manifest: datasets/manifests/core_v1.json, split: test}
benchmark:
  warmup_runs: 2
  repetitions: 3            # timing repeats; greedy quality is deterministic
  order: randomized_blocks
  stream: true
preflight: {require_ac_power: true, max_background_cpu: 20}
```

### 5.4 Metric definitions

| Metric | Definition | Reported as |
|---|---|---|
| Load time | Wall clock to load weights onto the GPU (cold) | median |
| TTFT | Client wall clock from request to first generated token, **warm** model | median, p95 |
| Prefill throughput | prompt_tokens / prefill time | median |
| Decode throughput | (output_tokens − 1) / (t_last − t_first) | median, 95% CI |
| End-to-end latency | request → last token; always shown with output length | median, p95 |
| Resident memory | `mx.get_active_memory()` at the last token: weights + KV + small buffers (tests H1.4) | median |
| Peak memory | `mx.get_peak_memory()` per request + process RSS; adds the prefill transient (§11.1) | max |
| Request throughput | completed requests / wall time (concurrency runs) | mean |
| Chars/sec | decode tok/s × chars per token (only for cross-tokenizer comparisons) | median |

Cold and warm requests are stored separately (`cold_load` flag), and a load is never counted in TTFT.

---

## 6. Evaluation dataset and metrics

### 6.1 Core dataset (`core_v1`, 200 items)

| Category | n | Source (licence) | Metric |
|---|---|---|---|
| Mathematical reasoning | 30 | GSM8K test (MIT) | Final-answer accuracy (numeric match) |
| Question answering (closed-book) | 40 | TriviaQA rc.nocontext validation (Apache-2.0) | Exact match / token F1 against alias list |
| Structured extraction | 40 | **Synthetic generator** (own; known ground truth) | Schema validity, field-level P / R / F1 |
| Summarization | 30 | CNN/DailyMail 3.0.0 test (Apache-2.0) | ROUGE-L + blind human rating on a subset |
| Grounded answering / abstention | 30 | SQuAD v2 dev, 15 answerable + 15 unanswerable (CC BY-SA 4.0) | EM/F1 when answerable; abstention precision/recall; **hallucination rate** = answered an unanswerable question |
| Instruction following | 30 | IFEval subset (Apache-2.0) | Verifiable constraint pass rate (reuses existing `checks.py`) |

- **Split:** stratified, seeded. 50 items go to `dev` (prompt tuning allowed) and 150 to `test` (held out; touched only by final runs). The manifest stores item hashes, so silently editing an item is detectable.
- **Scaling up:** the sources are large, so any experiment that needs tighter CIs can draw more items (e.g. 200 GSM8K items for quantization sensitivity) through a separate manifest.
- **Synthetic extraction generator:** it builds records (invoice, meeting, task, shipping notice) from *templates* with random field values. The labels are therefore exact, and templates can be held out.
- **Human evaluation:** 10 summaries per configuration are rated 1–5 for faithfulness, coverage and fluency in a blind, shuffled Streamlit rating page. The report includes the correlation between ROUGE-L and the human ratings.
- **LLM judge (optional, never alone):** a judge is used only if its agreement with the human ratings is measured and reported. If one is used, it must not be from the Qwen family (self-preference bias).

### 6.2 Evaluators (one module each)

`exact_match.py`, `f1.py`, `numeric.py`, `json_schema.py`, `extraction.py` (field P/R/F1), `rouge.py`, `abstention.py`, `instructions.py` (constraint checks), `perplexity.py`. The last one is used **only within one model family and tokenizer**, e.g. comparing quantization levels of the same model.

### 6.3 Statistics

- **Unit of analysis:** the prompt. Repeated runs are averaged within a prompt, and 95% bootstrap CIs resample prompts.
- **Model-vs-model differences:** paired over the same prompts. A difference is reported as real only if its CI excludes 0.
- **Timing:** median and p95, never the mean alone. Sample sizes are printed next to every number.

---

## 7. Methodology rules (non-negotiable)

1. **Same inputs.** Same prompts, same explicit system prompt, the family's own chat template, and the same `max_tokens`. Input token counts are logged so template differences are visible.
2. **Cold vs warm.** Every block runs an untimed warm-up and records load time separately.
3. **Randomized blocks.** Model and configuration order is shuffled per repetition, and each block runs in isolation (other models unloaded).
4. **Change one variable at a time.** Each experiment declares its independent variable and lists what is held fixed.
5. **Repeat.** At least 3 timing repetitions. Stochastic decoding uses at least 5 seeds per item, with seeds recorded.
6. **Environment capture.** Hardware, macOS, Python, MLX / mlx-lm / Ollama versions, model revisions, power state and thermal state.
7. **Preflight.** A run refuses to start on battery (the pilot run was on battery, which invalidates its timings), and it warns on high background CPU.
8. **Raw outputs are saved forever.** Every metric can be recomputed (`lab rescore`).
9. **Quality runs are greedy (T=0)** unless the experiment is about sampling.
10. **Limitations section in every report.**

---

## 8. Experiments

Each experiment lists: question → hypotheses with predictions → design → outputs → the interview question it lets you answer *with your own data*.

### E0: Hardware calibration (prerequisite)
- **Measure:**
  - achievable memory bandwidth (large-array reduce/copy);
  - bf16 matmul TFLOPS;
  - per-token fixed overhead (decode time of the 0.5B model);
  - GPU wired-memory limit.
- **Output:** `results/hardware_constants.json`, used by all predictions. **Supports:** every quantitative prediction below.

### E1: Model scaling
- **IV:** size {0.5B, 1.5B, 3B, 7B, 14B}, all MLX 4-bit (group 64). **Fixed:** family, prompts, greedy, `max_tokens`.
- **H1.1 Decode speed ∝ 1/bytes.** Decode tok/s ≈ k · BW / bytes_read_per_token. bytes_read_per_token is the weights minus the input-embedding table for untied models, since only one row of it is read per token.

  | Size | Predicted ceiling (BW = 273 GB/s) |
  |---|---|
  | 0.5B | ~975 tok/s |
  | 1.5B | ~314 tok/s |
  | 3B | ~157 tok/s |
  | 7B | ~69 tok/s |
  | 14B | ~35 tok/s |

  Expected k ≈ 0.8–0.9. **Prediction of failure:** 0.5B (and possibly 1.5B) falls well below its line, because fixed per-token overhead dominates once the weights are tiny.
- **H1.2 Prefill is compute-bound.** Prefill tok/s scales ≈ 1/N, and prefill throughput is ≥10× decode throughput at every size.
- **H1.2b Prefill ÷ decode ratio from the constants** *(added 2026-12-03, after M1; H1.2 is kept unchanged and still reported).* The ≥10× threshold of H1.2 was a rule of thumb, not derived. Derivation: prefill ≈ compute / (2N) and decode ≈ BW / (N · bytes per weight), so N cancels and prefill ÷ decode ≈ compute · bytes per weight / (2 · BW): about 9× for 4-bit (0.5625 B/weight) and about 31× for bf16 on this machine. Per model, the predicted ratio is the prefill ceiling ÷ the E0 decode ceiling (both at full efficiency). **Rule:** the measured ratio is within ±15% of the predicted ratio for every model with ≥ 2B non-embedding parameters (3B and up). 0.5B and 1.5B are reported but not tested: the per-token overhead slows their decode, so their ratio is expected to be above the prediction. (M1's measurements were known when this rule was written; E1 is its first test.)
- **H1.3 Accuracy rises with size, with diminishing returns.** Closed-book QA (knowledge) is the most size-sensitive category. Extraction and instruction following saturate early. Diminishing returns are quantified as accuracy gained per extra GB and per extra ms/token.
  **Rules (fixed 2026-12-03, before the test split was run; agreed with the user).** All on the 150-item test split, greedy. Every comparison between models is **paired**: all models answer the same items, so the CI is a bootstrap over items of the per-item score difference (10,000 resamples, stratified by category; the same resamples for every quantity). "Overall" = the mean of the six category scores (macro average, so QA and extraction with 30 items do not outweigh the others).
  - **H1.3a (rises with size).** Overall accuracy rises at every step 0.5B → 1.5B → 3B → 7B → 14B. *Supported:* every step's paired 95% CI is above 0. *Partly:* every point estimate rises, but some CI includes 0. *Not supported:* some step's point estimate falls.
  - **H1.3b (diminishing returns).** Gain per doubling of parameters (gain / log2 of the size ratio) is smaller for 7B → 14B than for 0.5B → 1.5B. *Supported:* the paired 95% CI of (early − late) is above 0. *Partly:* the point estimate is smaller but the CI includes 0. *Not supported:* otherwise.
  - **H1.3c (knowledge needs size).** QA has the largest 0.5B → 14B gain of the six categories. *Supported:* QA's point gain is the largest and its paired CI is above 0. *Partly:* QA is second, or largest with a CI including 0. *Not supported:* otherwise. (Gains of different categories are compared on point estimates; with 22–30 items each, this ranking is noisy and is reported as such.)
  - **H1.3d (extraction saturates).** Extraction gains less than 0.05 from 7B → 14B. *Supported:* the upper end of the paired 95% CI is below 0.05. *Partly:* the point estimate is below 0.05 but the CI's upper end is not. *Not supported:* the point estimate is ≥ 0.05. Caveat: 7B already scores 0.99 on dev, so a ceiling effect makes this a weak test; it is reported as such.
  - **Limitation.** All sizes are the Instruct models (pre-training + the same post-training recipe), so "size" includes how well post-training worked at each size; it is the main variable, not a perfectly isolated one.
  - **Order (Task 2).** First all five sizes on `dev`; the small models' answers are read by hand to check the evaluators. Fixes are made only then, and prompts and evaluators are frozen before the test split is run.
  - **Dev audit result (2026-12-03, run `20261203-231525-e1_eval_dev`).** All wrong answers of 0.5B–3B were read next to their scores. Extraction, QA, grounded and IFEval scoring agreed with human judgement; the 7 truncations were all repetition loops (0.5B and 1.5B), a real model failure. **One evaluator bug, fixed:** when the "Final answer" marker was followed by the number on the next lines (markdown or LaTeX `\boxed{}`), the math parser returned no number and skipped its fallback. It now takes the first `\boxed{}` number, else the first number, after the last marker; else the last number in the response. Re-scoring changed 4 dev answers, 2 of them to correct (1.5B math 0.57 → 0.86); M2's 7B run was unchanged. **Prompts and evaluators were frozen after this fix, before the first test run.**
  - **Test audit (2026-12-04, run `20261203-233830-e1_eval_test`); nothing was changed, since the test split is frozen.** Item-level flaws: instruction-3425 asks for ≥1200 words, which is impossible within `max_tokens` 1024 (~750–800 words); instruction-1216 (≥800 words) is borderline (7B was truncated); in QA, the "Big Mac" item gives credit for echoing the question (its alias list contains "Big Mac"). To interpret carefully: every grounded "hallucination" of 3B–14B comes from the same 2 SQuAD 2.0 false-premise items ("Philo of Pneumatica", "most of the forces"), so the models accepted a wrong premise rather than inventing facts; grounded token F1 penalizes full-sentence answers (7B), mixing correctness with brevity.
  - **Sensitivity analysis (decided 2026-12-04 with the user, before any H1.3 analysis code was written).** The **primary** H1.3a–d verdicts use all 150 test items exactly as pre-registered. A **sensitivity** analysis, labelled as added after the test audit, repeats every verdict (1) without instruction-3425, instruction-1216 and the QA Big Mac item, and (2) with grounded answerable items scored by gold containment (whole tokens, as in QA) instead of token F1. The report states whether any verdict changes. Re-running with a larger token limit was rejected: changing the protocol after seeing test results; it is noted for a future `core_v2`.
  - **Exploratory ceiling analysis (added 2026-12-04 after the H1.3 analysis, at the user's suggestion; not pre-registered).** The report adds, for 7B vs 14B, per-category counts of items only one model wins and of items all models get right or wrong, plus the 7B→14B step restricted to categories where 7B scores < 0.9. Math (7B = 1.00) and extraction (0.98) cannot separate the two; restricted to the other four categories, the step is +0.041 (CI −0.025 to +0.109) vs +0.020 overall. Conclusion to state: *no evidence of a gain on this item mix*, not *evidence of no gain*. A harder 7B-vs-14B item set is a possible follow-up after E2.
- **H1.4 Memory ≈ weights + KV(num_ctx) + buffers.** Measured resident memory is within 10% of the prediction.
- **Answers:** *"How would you decide whether a larger model is worth its inference cost?"*

### E2: Quantization
- **IV:** precision {bf16, 8, 6, 4, 3-bit} of Qwen2.5-7B (all converted locally from the same bf16 weights), plus {bf16, 8, 4} of 3B. **Fixed:** everything else.
- **Outputs:** disk size, peak memory, decode tok/s, prefill tok/s, accuracy per category, WikiText-2 perplexity (valid here: same tokenizer), and **greedy agreement with the bf16 reference** (share of items whose output is identical, plus the token position of first divergence).
- **H2.1 Memory.** Memory saved ≈ N × (16 − bits_eff)/8. 7B: bf16 ~15.2 GB → 4-bit ~4.3 GB (−72%).
- **H2.2 Decode speed.** Decode speeds up ≈ in proportion to bytes: predicted ~19 / 36 / 47 / 69 / 89 tok/s for bf16 / 8 / 6 / 4 / 3-bit.
- **H2.3 Quantization does not speed up prefill.** Prefill is compute-bound, and dequantization adds work, so 4-bit prefill is ≤ bf16 prefill throughput. *This is the measured answer to "does 4-bit necessarily make inference faster?"*
- **H2.4 Quality loss.** 8-bit ≈ lossless, 4-bit small loss, 3-bit clear loss. Math (long reasoning chains where errors compound) is the most sensitive category; classification and extraction are the least.
- **H2.5 A bigger model at low precision beats a smaller one at high precision.** 7B-4bit (4.3 GB) outperforms 3B-bf16 (6.2 GB) while using less memory.
- **Headline chart:** quality vs memory, all configurations from E1 and E2, with the Pareto frontier.
- **Answers:** *"What is quantization and why does it save memory?"*, *"Why might 4-bit not be faster?"*, *"Which tasks are most sensitive?"*
- **Conversion (M3 Task 4, 2026-12-04).** `lab convert` runs `mlx_lm.convert` (mlx-lm 0.32.2, affine, group 64, default rule: every 2-D Linear/Embedding weight is quantized, norms and attention biases stay 16-bit) on the pinned bf16 snapshots. `conversion.json` beside each model records source revision, versions, settings and file hashes.
  - **Scale/bias dtype: bf16, chosen by the user** (the mlx-lm default, taken from the source config). The model then computes in bf16 like the bf16 reference, so bit width is the only variable. Forcing float16 was rejected because it would add the compute format as a second variable.
  - **Not byte-identical to mlx-community's 4-bit** (used in E1). That model stores scales/biases in float16 (so it computes in float16) and was made with mlx-lm 0.18.1. Even when converted with float16, ~3% of codes differ (one step each). Weight error is the same: whole-model RMS error 9.401% (ours) vs 9.395% (float16 conversion). Task 5 measures `qwen7b-q4-local` vs `qwen7b-q4` as a side comparison: same weights in effect, different compute dtype.
  - **Disk size vs prediction** (from the source safetensors headers): within +0.006% for all 6 models. 7B: 8.09 / 6.19 / 4.28 / 3.33 GB (8/6/4/3-bit) vs bf16 15.23 GB; 3B: 3.28 / 1.74 GB. Each conversion takes 4–8 s.
- **Speed + memory rules (M3 Task 5, approved by the user 2026-12-04, written before the run `configs/experiments/e2_speed.yaml`).** Workload identical to `e1_speed`. Models: 7B bf16/8/6/4/3, 3B bf16/8/4 (local conversions) and the mlx-community 7B 4-bit as a side comparison (float16 compute, not part of the H2.3 test).
  - **H2.1:** resident memory at the last token within ±10% of weights + KV cache for every model; memory saved vs the same-size bf16 model reported (predicted vs measured).
  - **H2.2:** decode within ±10% of the overhead-adjusted prediction 1 / (1.14 ms + bytes/236 GB/s) for every model. Predicted (tok/s): 7B 16 / 30 / 39 / 55 / 69 (bf16/8/6/4/3); 3B 37 / 66 / 116 (bf16/8/4). The spec-bandwidth ceilings (7B 19 / 36 / 47 / 68 / 87) are reported, not tested; the earlier 69/89 above were rough.
  - **H2.3:** no quantized model converted from 7B bf16 has prefill throughput more than 5% above 7B bf16's (median over prompts; 5% = noise margin). 3B variants and the side model are reported, not tested. Verdict: supported if all pass, partly if some, not supported if none.
  - Predicted wall time 35 min (the same estimator gives 12.2 min for E1, which took 12).
- **Speed + memory result (run `20261204-150513-e2_speed`, 2026-12-04 15:05–15:42, 36.5 min).** H2.1 supported (all within +0.6%; 7B 4-bit saves 71.6% predicted and measured). H2.2 supported (all within −3.8% to +2.6%; 7B bf16 16.2 tok/s vs 16 predicted; 4-bit 3.32× faster than bf16 vs 3.37× predicted). H2.3 supported (7B quantized prefill 0.98–1.04× bf16).
  - **Post-hoc explanation of the prefill ratios (not pre-registered).** Quantized prefill is slightly *faster* (q4 1.03×, q3 1.04×; the CIs do not overlap bf16's), not slower as DESIGN's "dequantization adds work" suggested. Model: TTFT = compute + one read of all weights (bf16 7B: 14.2 GB / 236 GB/s = 60 ms of its 1263 ms). Subtracting the bytes each format saves predicts every quantized TTFT within ±14 ms (7B q8/q4/q3, 3B q8/q4), except 6-bit: +47 ms slower than predicted. Guess, not tested: 6-bit codes do not divide a 32-bit word evenly, so unpacking costs more. Dequantization cost is not measurable at 583 prompt tokens.
  - **Compute format (side comparison):** mlx-community 7B 4-bit (float16) vs local 4-bit (bf16): decode 54.2 vs 53.9 tok/s, prefill 479 vs 477. No practical difference on the M4 Pro.
  - **Session-to-session drift:** the same `qwen7b-q4` decoded at 56.7 tok/s in E1 (2026-12-03) and 54.2 here (−4.4%), larger than either run's CI. Compare speeds within one run (randomized blocks); across runs, differences under ~5% are not meaningful.
- **Quality rules (M3 Task 6a, approved by the user 2026-12-04, written before the run `configs/experiments/e2_eval_test.yaml`).** The 8 local models (7B bf16/8/6/4/3, 3B bf16/8/4) on the core_v1 test split (150 items), settings identical to `e1_eval_test` (greedy, 1024 tokens, frozen prompts and evaluators). Same statistics as H1.3: macro overall, paired stratified bootstrap (10,000 draws, seed 0, every model on the same draws), 95% percentile CI. Δ = quantized − bf16 of the same size. Primary verdicts on all items; the E1 sensitivity variants (without the 3 flawed items; grounded by containment) are reported. The mlx-community 4-bit answers from `e1_eval_test` (7B, 3B) are a side comparison, not part of any verdict. *Partly* follows the H1.3 convention: the direction holds but the CI condition does not.
  - **H2.4a (8-bit ≈ lossless).** *Supported:* the CI of Δ(7B 8-bit) lies inside ±0.05. *Partly:* the point estimate is inside ±0.05, the CI is not. *Not supported:* the point estimate is outside ±0.05.
  - **H2.4b (4-bit: small loss).** *Supported:* Δ(7B 4-bit) ≥ −0.05 and its CI lower end > −0.10. *Partly:* one of the two holds. *Not supported:* neither.
  - **H2.4c (3-bit: clear loss).** *Supported:* the CI of Δ(7B 3-bit) is entirely below 0. *Partly:* the point estimate is below 0, the CI includes 0. *Not supported:* the point estimate is ≥ 0.
  - **H2.4d (sensitivity by category).** Drop per category = 7B bf16 − 7B 3-bit (point estimates). *Supported:* math has the largest drop of the six (ties count as largest; a math drop of 0 does not count, found in the dry run on fake outputs before the real run) and extraction is among the two smallest. *Partly:* one of the two. *Not supported:* neither. Limitation known in advance: 7B math is near the ceiling (1.00 in E1) and has 23 test items, so one item moves it by 0.043.
  - **H2.4e (agreement with bf16).** Agreement = share of the 150 items whose output text is identical to 7B bf16's; the token position of the first difference is reported. *Supported:* strictly decreasing 8 > 6 > 4 > 3-bit. *Partly:* 8-bit > 3-bit but not strictly monotone. *Not supported:* otherwise.
  - **H2.5 (bigger + quantized beats smaller + full precision).** Δ = 7B 4-bit (4.3 GB) − 3B bf16 (6.2 GB). *Supported:* its CI is entirely above 0. *Partly:* the point estimate > 0, the CI includes 0. *Not supported:* the point estimate ≤ 0.
  - Predicted wall time ~75 min (from E1's output lengths and the E2 speeds).
- **Quality results (M3 Task 6a, run `20261204-160336-e2_eval_test`, 2026-12-04, ~75 min; analysis `lab analyze configs/analysis/e2.yaml` → `results/analysis/e2_quantization/`).** Macro overall, 7B: bf16 0.670, 8-bit 0.660, 6-bit 0.692, 4-bit 0.662, 3-bit 0.578; 3B: bf16 0.630, 8-bit 0.633, 4-bit 0.616.
  - H2.4a supported (Δ −0.009, CI −0.036 to +0.016). H2.4b supported (Δ −0.008, CI −0.043 to +0.025). H2.4c supported (Δ −0.092, CI −0.149 to −0.037).
  - **H2.4d partly supported:** extraction has the smallest drop (−0.001), but math (+0.13, 3 of 23 items) ranks 3rd, behind instruction following (+0.22, 5 items) and QA (+0.17, 5 items). Category CIs overlap widely.
  - H2.4e supported: identical to bf16 64% / 55% / 24% / 15% (8/6/4/3-bit).
  - **H2.5 partly supported:** 7B 4-bit − 3B bf16 = +0.031 (CI −0.024 to +0.087).
  - The sensitivity variants change no verdict.
  - **Audit (by hand):**
    - All 14 items where 3-bit failed and bf16 passed (math, QA, instruction) are real model errors, not grader artifacts. Examples: "Opie" as Lucy's brother; dividing by 109 days instead of 200; a lowercase word in an all-caps answer; 2 highlights where 3 were asked. The one exception is Big Mac, the known flawed item.
    - Truncations are 1–5 per model, mostly the known long-word instruction items.
  - **First divergence at token 0 is real:** on extraction, the first token is a near-tie between `{` and ```` ```json ````. Quantization flips it on 28–29 of 30 items. The lenient JSON parse accepts both, so the score is unchanged.
  - **Side comparison:** mlx-community 4-bit (float16 scales) scores 0.697 vs 0.662 for the local 4-bit, and only 54% of their outputs are identical. Two 4-bit conversions with equal weight error differ by about as much as 8-bit differs from 4-bit. On 150 items, the choice of 4-bit conversion is noise-level.
  - 6-bit is above bf16 (+0.022, CI includes 0): noise, not a gain.
- **Perplexity rules (M3 Task 6b, 2026-12-04, written before the run `lab ppl configs/experiments/e2_perplexity.yaml`; data, size and windowing chosen by the user).**
  - **Data:** WikiText-2 raw test (`Salesforce/wikitext` @ `b08601e0`, file sha256 pinned in the config). Rows are joined as stored and tokenized once with the Qwen2.5 tokenizer; the run checks that every model gives identical tokens.
  - **Windows:** the first 98 non-overlapping windows of 1024 tokens (100,352 tokens; 1023 scored per window).
  - **Models:** the 8 local models, plus mlx-community 7B and 3B 4-bit as a side comparison.
  - **Measures:**
    - NLL = mean −ln p(true next token); perplexity = e^NLL.
    - CIs: paired bootstrap over windows (10,000 draws, seed 0).
  - **Mechanism behind H2.6b:**
    - Rounding noise is unrelated to the direction in which the loss changes. So its first-order effect averages to about 0, and the NLL increase is second-order: proportional to the mean squared weight error.
    - The run measures that error first, before loading any model, with `mx.quantize` on all linear weights of 7B layers 0, 7, 14, 21, 27. The smoke test gave relative MSE 5.7e-5 / 5.3e-4 / 8.9e-3 / 3.9e-2 for 8/6/4/3-bit, so the predicted ratio ΔNLL(3)/ΔNLL(4) is **4.37**.
    - Expected deviation: at 3-bit the noise may be too large for the second-order approximation, so the ratio is more likely to come out above 4.37 than below.
  - **H2.6a (ordering):**
    - *Supported:* point-estimate perplexity strictly increases bf16 < 8 < 6 < 4 < 3-bit (7B) and bf16 < 8 < 4-bit (3B).
    - *Partly:* in each family, 3-bit (lowest precision) is the worst and 8-bit is the best quantized model, but the strict order fails somewhere.
    - *Not supported:* otherwise.
  - **H2.6b (second-order scaling):**
    - *Supported:* ΔNLL(7B 3-bit)/ΔNLL(7B 4-bit) is within a factor 2 of the measured MSE ratio (≈ 2.2–8.7).
    - *Partly:* the ratio is > 1 but outside the band.
    - *Not supported:* the ratio is ≤ 1.
    - The 8-bit and 6-bit ratios (predicted 0.006 and 0.06) are reported, not tested.
  - **H2.6c (bigger + quantized has lower perplexity):**
    - *Supported:* the paired CI of NLL(7B 4-bit) − NLL(3B bf16) is entirely below 0.
    - *Partly:* the point estimate is below 0.
    - *Not supported:* otherwise.
  - **Predicted wall time:** ~2.2 s per 7B window, about 30 min in total.
- **Perplexity results (run `20261204-175306-e2_perplexity`, 2026-12-04, 29 min; report in the run folder):**
  - Perplexity:
    - 7B: bf16 8.094, 8-bit 8.106, 6-bit 8.122, 4-bit 8.803, 3-bit 12.590;
    - 3B: bf16 9.447, 8-bit 9.467, 4-bit 10.552.
  - **H2.6a supported:** strictly ordered in both families. Every paired ΔNLL CI excludes 0, including 8-bit vs bf16 (+0.0015, CI +0.0009 to +0.0021). Accuracy on 150 items could not separate those two.
  - **H2.6b supported:** ΔNLL 3-bit / 4-bit = 5.26 (CI 5.02 to 5.52) vs 4.37 predicted from noise power. It came out 20% above the prediction, in the expected direction: at 3-bit the noise is too large for the second-order approximation.
  - **Small-noise end, reported:**
    - 8-bit ratio 0.018 vs 0.006 predicted (3× higher); 6-bit 0.042 vs 0.060.
    - Both are tiny in absolute terms (≤ 0.004 nats). Not explained: the error is not spread evenly across tensors, and only 5 layers were sampled.
  - **H2.6c supported:** 7B 4-bit − 3B bf16 = −0.071 nats (CI −0.082 to −0.059). Perplexity settles what the 150-item accuracy test (H2.5) could not.
  - **Side comparison:** mlx-community 4-bit vs local 4-bit differ by 0.001 nats (7B 8.812 vs 8.803; 3B equal). So the 0.035 accuracy gap in Task 6a came from near-tie argmax flips on a small item set, not from a quality difference: the two conversions are equally good.
- **Memory–quality trade-off (M3 Task 7, 2026-12-04; `lab analyze configs/analysis/e2.yaml`, section in `results/analysis/e2_quantization/report.md` + `pareto_accuracy_memory.png`).**
  - **Scope:** all 13 configurations from E1 and E2. Accuracy is bootstrapped together (same items, same draws). Memory and decode speed come from the speed runs (the E2 run for models measured in both). Perplexity is shown where measured.
  - **Frontier rule (chosen by the user):** point estimates, with CIs drawn. A configuration is on the frontier if no other uses no more memory with a higher accuracy.
  - **Frontier:** 0.5B 4-bit (0.30 GB, 0.216) → 1.5B 4-bit (0.91, 0.464) → 3B 4-bit (1.78, 0.616) → 3B 8-bit (3.32, 0.633) → 7B 4-bit (4.35, 0.697) → 14B 4-bit (8.51, 0.717).
  - **What it shows:**
    - At any memory budget, the better buy is more parameters at 4-bit, not fewer at higher precision. 7B 6-bit, 7B 8-bit, 7B bf16 and 3B bf16 are all dominated.
    - 7B 3-bit (3.40 GB) is dominated by 3B 8-bit (3.32 GB). Below 4 bits, shrinking precision stops paying.
    - 3B 8-bit is on the frontier only by +0.017 over 3B 4-bit, with overlapping CIs.
  - **Which 4-bit twin is on the frontier is noise:** equal perplexity (Task 6b).

### Scope review of E3–E10 (2026-12-05, before any of them was built)

The user asked to keep only experiments that reveal something, not to maximize their number. Each remaining hypothesis was kept only if it passes all four tests:

1. It makes a prediction that could fail.
2. It is not true by construction.
3. No earlier experiment already shows it.
4. Its result is about how LLM inference works, not about one library's implementation.

What was removed, and why, is listed at the end of each experiment. Hypothesis IDs are kept, so a removed ID stays unused, as with E8.

### E3: Temperature
- **IV:** T ∈ {0, 0.3, 0.7, 1.0, 1.3}, with top-p = 1.0 and top-k off, to isolate temperature.
- **Models:** 1.5B and 7B (4-bit), a low- vs high-confidence contrast.
- **Seeds:** 5 per item at T > 0. T = 0 is run once: greedy decoding does no sampling, so every seed gives the same output.
- **Items:** math 30, QA 40, extraction 40.
- **Outputs:**
  - accuracy, plus a majority vote over the 5 samples (1.5B math);
  - diversity (share identical to the greedy output, distinct outputs, first divergence position);
  - **next-token entropy measured from logprobs**;
  - share of item pairs whose texts differ but are both correct.
- **What E3 shows (user's framing, 2026-12-05):** raising T (1) makes answers random, (2) moves them away from the right answer, and (3) at high T makes them unreadable. The report is organised in that order.
- **Sampler check (formerly H3.2; reclassified as a validity check on 2026-12-05, user's decision):** sampling at temperature T reproduces the greedy output with probability Π_t p_T(y_t | y_<t), where p_T = softmax(z/T) and y is the greedy output.
  - This is the chain rule of probability, true by definition, so it is not a hypothesis about LLMs. What can fail is whether the real system meets its assumptions:
    - the sampler draws softmax(z/T) and nothing else;
    - the logits during generation equal our recomputed ones;
    - the same text means the same tokens;
    - draws are independent.
  - The product is computed from the T = 0 run's logits before any sampling run. It also explains why long answers never repeat greedy even at low T: the product shrinks with every token.
  - Mean entropy rises with T for every item, which follows from the softmax formula. It is reported, not tested.
- **H3.3** Accuracy is flat for small T, then declines. The decline is steeper for 1.5B than for 7B: larger models have more peaked distributions, so flattening changes the arg-max less.
  - The mechanism is checked before the sampling runs: the mean probability of the greedy token, measured from the T = 0 logprobs, must be higher for 7B than for 1.5B.
  - *Pilot hint: at T=0.7, Qwen-7B stayed 90% consistent and Llama-3B 0%.*
- **H3.4** At T=0.7, wording varies while correctness is preserved on most items. This answers "can a model give different answers with comparable correctness?"
- **H3.5** A majority vote over 5 samples at T=0.7 is ≥ greedy accuracy on math (self-consistency). Tested on 1.5B only: 7B math is at the ceiling (0.96–1.00 in E1/E2), so it cannot improve.
- **Mechanism figure:** for a fixed prefix, plot the actual next-token distribution at each T. This shows the flattening directly from the model's logits. It needs no generation.
- **M4 Task 1 protocol (written 2026-12-05, before the greedy run):**
  - Greedy run `configs/experiments/e3_greedy.yaml` (T = 0, max 1024 tokens, E1's settings) on the E3 items, dev + test (user's choice D2). Its texts must equal E1's for the same items (determinism check).
  - `lab e3-predict` recomputes each step's distribution with one forward pass over prompt + answer (user's choice D1), in float32. A step where the generated token is not the forward pass's arg-max is counted and reported (a near-tie computed slightly differently with and without the KV cache).
  - **H3.2 prediction:** for each model, T and category, the expected share identical to greedy = mean over items of Π_t p_T(y_t), including the final EOS. Its 95% interval is what 5 seeds per item would show if the prediction is exact (Binomial(5, P_i) per item, simulated). Task 2's verdict rule compares the measured share with this interval.
  - **H3.3 mechanism check:** the mean probability of the greedy token (over each answer's steps, then over items) is higher for 7B than for 1.5B. Supported if the paired, stratified bootstrap 95% CI of 7B − 1.5B is above 0; partly if the difference is positive but the CI includes 0; not supported if it is ≤ 0. Caveat: each model is measured on its own greedy answer, so the two answers differ.
  - **Mechanism-figure prefix**, chosen by a fixed rule. First rule: the 7B step whose second-highest probability is largest. It picked an exact two-way tie ("February 1" vs "2", equal logits), which stays 50/50 at every T and so shows nothing. Replaced the same day (the figure is an illustration, not a test): among steps where the top two tokens hold < 85% of the probability, the one whose top token is closest to p = 0.5.
- **M4 Task 2 verdict rules (written 2026-12-05, before the sampling run):**
  - **Run:** `configs/experiments/e3_sampling.yaml`: 1.5B and 7B, T ∈ {0.3, 0.7, 1.0, 1.3}, seeds 1234–1238 (the same 5 seeds at every T), top-p 1.0, top-k off, max 1024 tokens, E3 items. T = 0 is the Task 1 greedy run.
  - **Scoring:** each sample is scored with the frozen M2 evaluators. An item's score at a temperature is the mean over its 5 samples. Accuracy is the macro mean over math, QA and extraction. CIs come from a paired, stratified bootstrap over items (10,000 draws, seed 0), with every (model, T) on the same draws. "Correct" means a score of 1 (math, QA) or field F1 = 1 (extraction).
  - **Sampler check (written as H3.2):** for each (model, T), the measured share of samples identical to the greedy text is compared with the Task 1 predicted 95% interval (all items). Supported (now "passes") if ≥ 7 of the 8 cells fall inside; partly if 5–6; not supported ("fails") if ≤ 4. Per category it is reported, not tested.
  - **H3.3:** let Δ(T) = accuracy(T) − accuracy(greedy).
    - (i) Flat at small T: the CI of Δ(0.3) lies inside ±0.05 for both models.
    - (ii) Decline: the CI of Δ(1.3) is entirely below 0 for 1.5B.
    - (iii) Steeper for 1.5B: the drop at T = 1.3 for 1.5B minus the drop for 7B has its CI above 0.
    - Supported if (i), (ii) and (iii) all hold. Partly if (iii)'s difference is > 0 but (i), (ii) or (iii)'s CI fails. Not supported if the difference is ≤ 0.
  - **H3.4:** at T = 0.7, take the samples whose text differs from greedy, on items where greedy was correct. The share of them that are still correct is computed per model, with a bootstrap CI over items. Supported if ≥ 0.80 with CI lower end ≥ 0.70 for both models; partly if ≥ 0.50 for both; not supported otherwise. Also reported: the share of samples that differ from greedy, and the share of sample pairs of an item whose texts differ but are both correct.
  - **H3.5 (1.5B math only):** the majority vote of the 5 extracted final numbers at T = 0.7 (ties go to the lowest seed; samples with no number are ignored) vs greedy accuracy, on the same 30 items. Supported if the paired difference has its CI above 0; partly if the difference is ≥ 0 but the CI includes 0; not supported if it is < 0.
  - **Hand audit after the run:** read a sample of T = 1.3 outputs scored wrong, to check they are really wrong and not wrongly scored.
- **M4 Task 2 results (2026-12-05):** run `20261205-114959-e3_sampling` (4,400 samples, 1 h 51 min); report `lab analyze configs/analysis/e3.yaml` → `results/analysis/e3_temperature/`.
  - **H3.3 supported.** Δ(0.3) is +0.002 (1.5B) and −0.010 (7B), both CIs inside ±0.05. Δ(1.3) is −0.227 for 1.5B and −0.072 for 7B; the drop difference is +0.155 (CI +0.075 to +0.229). 1.5B math falls from 0.63 (greedy) to 0.37 (T = 1.0) to 0.05 (T = 1.3).
  - **H3.4 partly supported.** 7B: 0.93 of differently worded samples stay correct; 1.5B: 0.66 (CI 0.57 to 0.74).
  - **H3.5 partly supported.** Vote 0.767 vs greedy 0.633, +0.133 (CI +0.000 to +0.300, n = 30); the vote fixes 5 items and breaks 1.
  - **Sampler check fails by the written rule (2 of 8 cells inside).** Every miss is in the same direction: more samples repeat greedy than predicted (1.5B at T = 0.3: 0.625 vs 0.551).
  - **Diagnosis of the sampler-check miss** (done after the run, by checks that remove one explanation at a time):
    - The prediction's inputs are right. Generation-time log-probs (KV cache) match the teacher-forced ones within 0.02 nats per token, and the sampler draws softmax(z/T) frequencies on real 151,936-entry float16 vectors.
    - Text identity equals token identity: no alternative tokenization of the same text.
    - The cause is the design. mlx-lm draws each step's random numbers from the seed and the step index only, and the runner gave every item the same seeds (1234 + rep). Seed s therefore applies the same noise to all 110 items. Items share token pairs, so a seed tends to keep (or lose) the greedy path on many items at once.
    - Measured spread of the identical share between seeds is 3× the spread expected under independence on 1.5B (p < 0.001) and 2× on 7B (p ≈ 0.01). Seed 1234 is the lowest in all 8 cells. The 550 samples per cell behave like a few independent draws, so the predicted interval (which assumed independence) is far too narrow.
    - The report's "Validity checks" section computes this from the stored samples.
    - **Fix (2026-12-05):** `benchmark.seed_scheme`, default `per_prompt`. Each generation's seed is a hash of (config seed, repetition, prompt id), so no two items share a random stream. The same seeds are reused at every T, so settings are still compared on matched draws. This E3 run is recorded as `seed_scheme: shared`. Not re-run (agreed 2026-12-05): the other three assumptions were confirmed directly, and the seed fix is covered by a test.
    - Accuracy is barely affected: its seed-to-seed spread is at the independent level except 7B at T = 1.3 (2×, p = 0.007), so the H3.3–H3.5 CIs stand, with that caveat on 7B Δ(1.3).
  - **Unreadable output (exploratory, found by the hand audit, reported not tested):** 1.5B math at T = 1.3 hits the 1,024-token limit in 88% of samples and 89% are > 5% non-ASCII characters; both are ~0–1% at T = 1.0. On QA at T = 1.3, 16% (1.5B) and 10% (7B) of answers are script-mixing fragments, all wrong. 7B math stays readable (1–2%).
  - **Hand audit (16 T = 1.3 samples scored wrong):** all are real errors. 1.5B math degenerates: one unlikely token derails the reasoning, and the text becomes multilingual fragments until the 1,024-token limit (88% of samples at T = 1.3 vs 1% at T = 1.0). That is a cliff, not a gradual decline.
- **Removed (2026-12-05):**
  - H3.1 (identical outputs at T = 0): true by construction, already confirmed in the pilot, and every E1/E2 run is greedy and deterministic.
  - The 20 creative prompts: they measured diversity only, which the scored items already measure, and they cost a third of the run time.
- **Run time:** about 1.8 h. Each pass over the items takes 237 s on 7B and 68 s on 1.5B (E1 timings); there are 1 + 4 × 5 = 21 passes per model.
- **Answers:** *"Why does temperature change the distribution but not the weights?"*

### E4: Top-p and top-k
- **Question (reframed 2026-12-05, user's guideline: show behaviour, not definitions):** E3 found that at T = 1.3 the 1.5B model derails. One unlikely token from the far end of the distribution is picked, the text goes off course, and it collapses into script-mixing fragments: 88% of math samples. Top-p and top-k exist to cut off those unlikely tokens. **Does cutting them off stop high temperature from derailing the model?**
- **Model: 1.5B only (user's choice, 2026-12-05).** That is where T = 1.3 breaks. 7B loses only 0.07 at T = 1.3, so it has little to rescue.
- **Sampler:** mlx-lm 0.32.2 stock (user's choice D3 a). Top-p or top-k filters the *untempered* distribution first; temperature then flattens only the surviving tokens.
- **Part A (no generation, before the run):** recompute 1.5B's next-token distribution at every step of its greedy answers (E3 greedy run, all 110 items). Apply each setting exactly as the sampler does, using mlx-lm's own `apply_top_p` and `apply_top_k`, then softmax(·/T).
  - **Unlikely token:** one the model itself gives less than 1% probability at T = 1, before any filter.
  - **Risk of a setting:** expected number of unlikely tokens per answer, Σ_t (probability mass the sampler puts on unlikely tokens at step t), averaged over items. Also reported: P(at least one) = 1 − Π_t (1 − mass_t).
  - **Caveat:** this is computed along the greedy path. Sampled paths diverge, and after a derailment the distributions are flatter, so it is a lower bound on the real exposure.
- **Part B (generation):** 1.5B at T = 1.3 with top-p 0.5, top-p 0.9, top-k 10 and top-k 40. Each runs 5 seeds per item with independent seeds (`seed_scheme: per_prompt`), max 1,024 tokens, on the E3 items (110, dev + test).
  - References: E3's greedy run and E3's untruncated T = 1.3 run of 1.5B. That run used shared seeds, which barely affects accuracy (E3 check 2).
- **Measures:**
  - accuracy, the macro mean over math, QA and extraction of each item's mean over 5 samples (frozen M2 graders);
  - **unreadable share:** samples that hit the 1,024-token limit or are more than 5% non-ASCII characters. This is E3's heuristic, checked by hand on E3's T = 1.3 samples.
  - CIs: paired, stratified bootstrap over items (10,000 draws, seed 0).
- **Verdict rules (written 2026-12-05, before Part A and the run):**
  - **H4.1 (top-p rescues high temperature):** top-p 0.9 at T = 1.3.
    - (i) Recovery: the CI of acc(top-p 0.9) − acc(untruncated T = 1.3) is above 0.
    - (ii) Close to greedy: acc(top-p 0.9) − acc(greedy) ≥ −0.05, with CI lower end ≥ −0.10.
    - (iii) Readable: unreadable share on math ≤ 5%.
    - Supported if all three hold; partly if (i) holds but (ii) or (iii) fails; not supported if (i) fails.
  - **H4.2 (top-k is a weaker guard than top-p):** a fixed k keeps 40 tokens even when the model is sure. At T = 1.3 those 39 runners-up get real weight. For example, a top token at 0.99 with 39 others at 0.00025 each leaves about 6% of the tempered mass on the others.
    - (i) The CI of acc(top-p 0.9) − acc(top-k 40) is above 0.
    - (ii) The unreadable share on math is at least 10 percentage points higher for top-k 40 than for top-p 0.9.
    - Supported if both hold; partly if the accuracy difference is > 0 but a condition fails; not supported if it is ≤ 0. Top-k 10 is reported and expected between the two.
  - **H4.3 (unlikely tokens cause the derailment):** across the 5 settings (the 4 above plus untruncated T = 1.3), the measured unreadable share (all items) is ordered as Part A's predicted risk.
    - For each of the 10 pairs of settings, a violation is when one setting has the higher predicted risk but an unreadable share more than 3 points lower. Shares within 3 points count as tied.
    - Supported with 0 violations, partly with 1, not supported with ≥ 2.
    - This is not true by definition: if mid-ranked tokens, or the length of the answer, drove the derailment, the order would break.
  - **Hand audit after the run:** read top-k 40 samples flagged unreadable, and top-p 0.9 samples scored wrong.
- **M4 Task 3 results (2026-12-05):**
  - **Runs:** Part A `20261205-141943-e4_predict`, run before sampling. Part B `20261205-143118-e4_sampling` (2,200 samples, 51 min). Report `lab analyze configs/analysis/e4.yaml` → `results/analysis/e4_truncation/`.
  - **Part A predicted risk** (unlikely tokens per answer): no truncation 3.11 > top-k 40 2.31 > top-k 10 1.43 > top-p 0.9 0.13 > top-p 0.5 0.00. Top-p 0.9 keeps a single token at 80% of steps.
  - **H4.1 supported.** Top-p 0.9 at T = 1.3 reaches 0.573: +0.196 over no truncation (CI +0.151 to +0.240) and −0.031 vs greedy (CI −0.091 to +0.031). Unreadable math answers: 1%, against 91% with no truncation.
  - **H4.2 partly supported.** Top-p 0.9 beats top-k 40 by +0.181 (CI +0.144 to +0.219). The readability part failed: top-k 40 math is 1% unreadable, not ≥ 10 points above top-p 0.9.
  - **H4.3 supported, but weakly.** No violations, but 6 of the 10 pairs are ties: all four truncated settings sit at 1–2% unreadable. The test rests on no truncation vs everything else.
  - **Main finding: there are two different failures at T = 1.3.**
    - **Lexical collapse:** script-mixing garbage. It comes from far-tail tokens outside the top 40. Any truncation removes it: top-k 40 takes math from 91% to 1%.
    - **Reasoning drift:** fluent English with nonsense reasoning. It comes from the mid-ranked tokens (ranks 2–40) that T = 1.3 lifts. Only a filter that adapts to the model's certainty removes those at confident steps, which is what top-p does.
    - So top-k 40 keeps the text readable, but its accuracy (0.392) stays at the no-truncation level (0.377). Math by setting: 0.05 / 0.09 / 0.21 / 0.51 / 0.68, against 0.63 for greedy.
  - **Exploratory:** Part A's risk orders accuracy perfectly across the 5 settings (Spearman ρ = −1.00).
  - **Limitation:** the unreadable heuristic sees only lexical collapse, so reasoning drift shows up only as wrong answers.
  - **Hand audit:** top-p 0.9's errors are ordinary slips of greedy's kind. All samples are scored correctly.
- **Descriptive, not tested (formerly H4.1 and H4.3; true by definition, so reported as measurements):**
  - nucleus size against step entropy, where top-p adapts and top-k is fixed;
  - the nucleus at T = 1.3 under the stock order vs temperature-first order. Under the stock order the nucleus does not depend on T; this shows what "top-p at T = 1.3" means in mlx-lm.
- **Removed (2026-12-05):**
  - The 27-setting grid (3 T × 3 top-p × 3 top-k): nucleus sizes need no generation, and combining top-p *and* top-k tests no hypothesis.
  - The 7B run (user's choice (a)).
- **Run time:** about 30–45 min (20 passes over 110 items; top-k samples that derail run to 1,024 tokens), plus a few minutes for Part A.
- **Answers:** *"What's the difference between top-k and top-p?"*, *"How does top-p interact with temperature?"*, *"Why do sampling defaults always include a truncation?"*

### E5: Context length, prefill vs decode, prompt caching
- **Question:** what does context cost? Where does prefill time go as the prompt grows, how much does a long cache slow every later token, and how much does reusing a cache save?
- **IV:** input length L ∈ {128, 512, 1k, 2k, 4k, 8k, 16k} tokens. **Models:** 7B and 14B (4-bit): 4 vs 8 KV heads, 28 vs 48 layers.
- **Prompts (M5 Task 1, built 2026-12-05):** `context_v1` (`lab data build --name context_v1`, `src/lab/evaluation/context.py`).
  - Filler is WikiText-2 raw test (the pinned E2 file), cut at token boundaries from seeded offsets.
  - Every chat-rendered prompt has **exactly** L tokens, checked with the 7B and 14B tokenizers.
  - context: 2 prompts per L ("Summarize the text above in detail."). cache: one 8,192-token document + 5 questions; the prompts share their first 8,172 tokens.
- **Runs:** greedy, EOS masked, 128 output tokens; 1 warm-up, 3 repetitions, randomized blocks. Cache test: the 5 questions, max 64 tokens, with and without `prompt_cache`. The runtime keeps the longest shared token prefix, trims the rest and prefills only the new tokens. The first question of each repetition is cold.
- **Predictions:** `lab e5-predict configs/experiments/e5_predict.yaml`, run `20261205-182333-e5_predict`, computed before any E5 run from config.json, tensor sizes, E0 constants and mlx-lm 0.32.2's prefill schedule (chunks of 2,048 tokens).
- **H5.1 Attention makes prefill superlinear, as its FLOPs predict.** Prefill FLOPs = 2 · non-embedding params · L + 4 · layers · q_dim · L(L−1)/2. With constant efficiency, TTFT(L) / TTFT(2k) = FLOPs(L) / FLOPs(2k).
  - Predicted 7B: 4.37 at 8k, 9.71 at 16k. 14B: 4.44, 10.05. Purely linear growth: 4 and 8. Attention share of prefill FLOPs at 16k: 20% (7B), 23% (14B).
  - Rule: measured ratio within ±10% of predicted at 8k and 16k, both models (4 comparisons). Supported 4/4, partly 2–3, not ≤ 1.
  - It fails if attention runs less efficiently than the matmuls, or if fixed costs dominate.
- **H5.3 A long cache slows every decode step by its bytes.** t = overhead + (weights + KV(L)) / bandwidth.
  - Predicted tok/s(L) ÷ tok/s(128): 7B 0.902 at 8k, 0.820 at 16k; 14B 0.838, 0.719.
  - Rule: within ±0.05 of predicted at 8k and 16k, both models. Supported 4/4, partly 2–3, not ≤ 1.
- **Check C5.1 (was H5.4, reclassified 2026-12-05: arithmetic, true by construction).** Resident memory at the last token grows by the KV bytes per token (57,344 for 7B, 196,608 for 14B, ratio 3.429), allocated in steps of 256 tokens. Pass: fitted slope over L ≥ 1k within ±5% for both models.
- **H5.6 A reused cache costs only the new tokens.** Predicted follow-up TTFT = (q · 2 · non-embedding params + q · 4 · layers · q_dim · L) / R + t₀.
  - q = the uncached tokens. R = the effective prefill FLOP rate measured at 2k in the E5 length run. t₀ = TTFT(128) − 128 · FLOPs per token / R from the same run.
  - Rule: the median follow-up TTFT (questions 2–5, all repetitions) is within a factor of 2 of predicted, for both models. Speedup vs no cache is reported.
  - **Check C5.2:** with and without the cache, greedy outputs are identical (reported as the share identical; the chunk boundaries differ, so a near-tie may flip).
- **Removed (2026-12-05):**
  - H5.2 (prefill ≫ decode): E1 already showed it, with a computed ratio (H1.2b).
  - The 3B model: 7B and 14B are enough to test the KV formula.
  - H5.5 (needle-in-a-haystack grid, "lost in the middle"): it tests the model's retrieval quality, not an inference mechanism. A needle probe is kept only as E6's quality measure.
  - H5.4 as a hypothesis (now check C5.1).
- **Results (M5 Task 2, 2026-12-06):** runs `20261205-231357-e5_context` (length sweep), `20261205-234301-e5_cache` (prompt cache). Report: `lab analyze configs/analysis/e5.yaml` → `results/analysis/e5_context/` (`src/lab/analysis/context_cost.py`).
  - **H5.1 supported (4/4):** TTFT ÷ TTFT(2k) at 8k/16k: 7B 4.35/9.63 vs 4.37/9.71; 14B 4.42/10.04 vs 4.44/10.05 (all within 1%). Prefill is superlinear exactly as its attention FLOPs predict; the effective rate is 6.9 TFLOP/s (7B) and 6.7 (14B), and prefill tok/s falls from ~500 to 419 (7B) at 16k.
  - **H5.3 supported (4/4):** decode ratio at 8k/16k: 7B 0.875/0.798 vs 0.902/0.820; 14B 0.826/0.718 vs 0.838/0.719. 7B falls slightly faster than its bytes between 512 and 2k.
  - **C5.1 passed:** memory slope 57,610 (+0.5%) and 196,782 (+0.1%) bytes per token. **C5.2 passed:** cached and uncached answers identical in 30/30 pairs.
  - **H5.6 supported:** follow-up TTFT 122 ms (7B) and 259 ms (14B) vs 79 and 162 predicted (× 1.54, × 1.60); 145× faster than re-prefilling 8k tokens. The analysis uses the exact pair count q(L − q) + q(q − 1)/2 (DESIGN's q · L differs by < 0.2% for follow-ups); with it, R and t0 fitted at 128 and 2k predict the cold 8k question within 1%.
  - **Exploratory (defined after the cache run):** probe run `20261206-000707-e5_small_batch` (`lab e5-predict configs/experiments/e5_small_batch.yaml`). A forward pass of M new tokens over an 8k cache costs the same for all M in 2–8, 9–16, 17–32, 33–64 (7B ~30/71/105/194 ms; 14B ≈ 2.07× in every band, the weight ratio). Follow-ups with 17–19 new tokens therefore cost a band more than those with 12–13, which explains the 1.5× miss. The band edges are inferred from timings (MLX's kernel selection is compiled code, not read).
- **Answers:** *"What happens during prefill and decode?"*, *"Why does a longer prompt increase latency?"*, *"How does the KV cache grow?"*, *"Can prompt caching reduce repeated computation?"*

### E6: KV-cache precision
- **Question:** what does compressing the model's working memory cost? Does it change what the model recalls and how it reasons, and is it actually faster or smaller?
- **IV:** KV precision ∈ {bf16, 8-bit, 4-bit} (`kv_bits`, group 64). **Model:** 7B 4-bit.
- **Implementation facts (mlx-lm 0.32.2, read 2026-12-05):**
  - The default `quantized_kv_start` is 5,000: below that length, "quantized" runs would really be bf16. We set it to 0.
  - The first 2,048-token prefill chunk still runs on a bf16 cache, which is quantized after it.
  - Attention over a quantized cache is two `quantized_matmul` calls that write the full score table. The bf16 cache uses the fused `mx.fast.scaled_dot_product_attention`.
- **Runs:**
  - speed and memory: `context_v1` context prompts at all 7 lengths, greedy, 128 tokens, EOS masked, 3 repetitions;
  - needle: 30 codes at each of 1k, 4k and 16k tokens (7 characters, inserted at a sentence end at 0.42–0.56 depth), greedy, max 16 tokens; correct if the code appears in the answer;
  - math: the 120 `e10_math_v1` items with E1's prompt, greedy, max 1,024, at 8-bit and 4-bit. The bf16 answers are E10's 7B text-reasoning answers (user's choice a), after checking that 10 of them reproduce byte for byte.
- **Mechanism measurement (descriptive, run `20261205-182333-e5_predict`):** relative error of real keys and values (needle-4096-00) after quantization. Keys: 0.8% at 8-bit, 12.7% at 4-bit. Values: 0.6% and 10.2%. Key channels have outliers (largest ÷ median channel 7.9 on average, 77 in the last layer); values don't (2.0).
- **H6.1 8-bit KV is lossless; 4-bit KV forgets, more so at long context.** A 4-bit cache perturbs every key by ~13%, and retrieving one code among L tokens needs its attention score to stay above all the others. The more competitors, the more often noise wins.
  - Rule: (a) 8-bit equals bf16: needle accuracy within ±0.10 at all 3 lengths, and math accuracy within ±0.05 with CI inside ±0.10. (b) 4-bit: the CI of needle accuracy (4-bit − bf16) at 16k is below 0, and the drop at 16k is larger than at 1k.
  - Supported if (a) and (b); partly if one; not if neither. Reported: math accuracy at 4-bit, and agreement with bf16 (the token at which the answer first differs).
  - **Needle outcomes (added 2026-12-06 before the E6 results, user's choice; reported, no rule changes):** correct = the gold code appears in the answer (exact, case-sensitive); **forgot** = no gold code, but the answer contains a code-shaped string (a standalone run of 5–9 characters, all uppercase letters or digits); **broke** = empty after stripping, or not readable (fewer than half of its characters are ASCII letters, digits, spaces or punctuation); **no code** = readable text without a code-shaped string (e.g. "the text does not mention a code"). Math answers are also counted as broke when empty or unreadable by the same test.
  - **Reproduction check (2026-12-06, run `20261206-001459-e6_repro`, `configs/experiments/e6_repro.yaml`):** 10 E10 7B text-reasoning items (seed-0 sample), bf16 cache: 10/10 identical byte for byte (text and token ids), so E10's answers are the bf16 math baseline.
- **H6.2 A quantized cache is slower at short context and faster past a crossover length.**
  - Prediction: crossover L* = (fixed extra ms per step, measured at 128 and 512 tokens) ÷ (bytes saved per cached token / bandwidth). Calibration run `20261205-182045-e6_kv_calibration` gives a fixed extra cost of +0.35 ms (8-bit) and +0.31 ms (4-bit). Predicted **L* = 3,059 (8-bit), 1,757 (4-bit)**.
  - Rule: the measured crossover (the first L ≥ 1k at which the median b-bit step time ≤ bf16, interpolated between grid points) lies within a factor of 2 of L*. Supported for both widths; partly for one; not supported if neither (including no crossover by 16k). The calibration lengths are never test points.
  - **Pre-run note:** between 128 and 512 tokens, the 4-bit step time grew by 0.17 ms and the 8-bit one by 0.18 ms, vs 0.05 ms for bf16. If quantized attention cost grows with L faster than the bytes it saves, there is no crossover at all. The prediction model assumes a fixed cost, as written above.
- **H6.3 A quantized cache raises peak memory during long prefills.** After the first chunk, each chunk writes a score table of query heads × chunk tokens × cached tokens × 2 bytes (1.88 GB at 16k for 7B), which the fused bf16 kernel never writes.
  - Predicted extra peak (quantized − bf16) = 1 to 3 tables minus the KV bytes saved: at 16k, +1.44 to +5.19 GB (8-bit) and +1.20 to +4.96 GB (4-bit). At 4k: +0.36 to +1.30 and +0.30 to +1.24 GB.
  - Rule: at 4k, 8k and 16k × 8/4-bit (6 comparisons), the measured median extra peak lies within these bounds. Supported ≥ 5/6, partly 3–4, not ≤ 2.
  - It fails if MLX fuses or frees the table, or if the bf16 path also materializes scores.
- **Results (M5 Task 3, 2026-12-06):** runs `20261206-001620-e6_speed`, `20261206-004546-e6_needle`, `20261206-021027-e6_math` (bf16 math = E10 c1, reproduction 10/10). Report: `lab analyze configs/analysis/e6.yaml` → `results/analysis/e6_kv_precision/` (`src/lab/analysis/kv_precision.py`).
  - **H6.1 partly.** (a) holds: 8-bit needle 90/90 like bf16; math 0.900 vs 0.892 (+0.008, CI 0.000 to +0.025). (b) fails as written: **4-bit breaks the model at every length**: 0/90 needles, 0/120 math, all degenerate text (hand count 90/90 broken; the classifier files 87 as "no code"), even on 100-token math prompts. The 16k drop cannot exceed a total 1k drop, and the hypothesized mechanism (more competitors at long L) is refuted.
  - **H6.2 not supported:** no crossover by 16k. Quantized decode is slower at every length and the gap grows with L (16k: 8-bit +2.88 ms, 4-bit +1.42 ms per step), as flagged before the runs. Quantized prefill is also slower (16k TTFT 45.6 s vs 39.2 s).
  - **H6.3 supported (6/6):** extra peak at 16k +3.12 GB (8-bit) and +2.87 GB (4-bit), inside the predicted 1–3 score-table ranges. At 16k, the "compressed" cache needs 9.0 GB peak vs 5.9 GB for bf16. Check: resident KV slope 0.542× and 0.293× bf16 (pass).
  - **Exploratory (defined after the runs):** ablation run `20261206-114310-e6_kv_ablation` (`configs/experiments/e6_kv_ablation.yaml`). Rounding keys and/or values to b bits inside the bf16 cache (fused bf16 attention): 4-bit keys alone break every prompt (0/8 identical to bf16), 4-bit values alone do not (7/8 identical, the eighth coherent). So the failure is the rounding of keys, not MLX's kernel. Keys and values had similar relative error (12.7% vs 10.2%), so where the error enters matters: a key error shifts q·k inside the softmax exponent, a value error is averaged linearly. Key outlier channels are a likely contributor, not separately tested.
  - **Lesson:** in mlx-lm 0.32.2 on Qwen2.5-7B, a quantized KV cache saves resident memory but costs speed and peak memory, and 4-bit keys destroy the model.
- **Check:** resident KV memory at 8-bit ≈ 0.531× and 4-bit ≈ 0.281× bf16 (codes + bf16 scale and bias per 64 values). Arithmetic.
- **Removed (2026-12-05):** H6.3 (rotating window `max_kv_size`). It is true by construction (a fact outside the window cannot be retrieved), and E5's prompt-cache result (H5.6) already shows what the cache holds. The ID H6.3 is reused above for the memory hypothesis.
- **Answers:** *"What's the trade-off between KV memory and quantization?"*, *"Why might 4-bit not be faster in every case?"*, *"Can compressing the cache change what the model remembers?"*

### E7: Batching in serving
- **IV:** simultaneous requests ∈ {1, 2, 4, 8}.
- **Server:** `mlx_lm.server` (7B 4-bit) under a load generator.
  - Code inspection of mlx-lm 0.32.2 shows that the server batches requests (`BatchGenerator`). So the question is no longer *whether* it batches, but whether the bandwidth model predicts the gain.
- **Outputs:** aggregate tok/s, requests/s, per-request TTFT and latency (median, p95).
- **H7.1 (numeric prediction)** Decode is bandwidth-bound, so one pass over the weights serves B tokens.
  - Predicted step time ≈ (weight bytes + B × KV bytes read) / bandwidth + overhead, all from E0 constants and §4.2.
  - So aggregate tok/s should rise almost linearly with B at short contexts, and per-request latency only modestly.
  - The experiment reports where the measurement leaves the prediction, for example once compute starts to matter.
- **Design (M6 Task 1, agreed 2026-12-06; written before any E7 run):**
  - **Server:** `mlx_lm.server` 0.32.2 in its own process, 7B 4-bit, `--prompt-cache-size 0`, so every request prefills its full prompt (E5 already measured caching). Defaults kept: decode concurrency 32, prompt concurrency 8, prefill chunk 2,048.
    - Code facts: greedy requests without a seed are batched (`BatchGenerator`, continuous batching). Requests that arrive together are prefilled as one batch, then decoded as one batch.
  - **Client:** `lab e7-serve` (`src/lab/experiments/serving.py`), standard library only. Each block sends B streaming requests at the same instant. EOS is masked with a logit bias, so each request decodes exactly 128 tokens.
  - **Grid:** L ∈ {128, 4,096} (`context_v1`; request i uses prompt i mod 2; the second length is the user's choice b) × B ∈ {1, 2, 4, 8}. 5 repetitions, cell order shuffled per repetition (seed 0), warm-up blocks at B = 1 and 8 for each L, 3 s cooldown.
  - **Per request:**
    - TTFT = from sending to the first text chunk.
    - Step time = (last chunk − first chunk) / (completion tokens − 1). Token counts come from the server's usage report, because it sends a chunk only when a token adds visible text.
    - Latency = from sending to the last chunk.
  - **Per cell:** median over all requests of all repetitions. Total tok/s = B / median step time. Latency median and p95, or the maximum when the cell has fewer than 20 requests.
  - **Predictions:** `lab e7-predict configs/experiments/e7_predict.yaml`, run `20261206-122849-e7_predict`.
- **H7.1 rule (bandwidth model, as written above):** in each of the 8 cells, the measured median step time is within ±15% of the predicted value. Supported ≥ 7/8, partly 4–6, not ≤ 3.
  - Predicted 128 tokens: 18.0, 18.1, 18.1, 18.3 ms (B = 1, 2, 4, 8). 4k: 19.0, 20.0, 22.0, 26.0 ms.
  - **Expectation stated before the run:** the E5 small-batch probe suggests this misses at B ≥ 2, because MLX's quantized matmul costs more per pass above 1 token.
- **H7.1b (user's choice a, the E5 staircase):** step(B, L) = probe(M = B) − KV(8,172) / bandwidth + B · KV(L) / bandwidth. The probe is one forward pass of M tokens over an 8,172-token cache (run `20261206-000707-e5_small_batch`). The weight and compute part is taken from the probe; each user adds its own KV read.
  - Predicted 128 tokens: 18.4, 21.6, 29.8, 28.7 ms. 4k: 19.4, 23.5, 33.7, 36.4 ms.
  - Same rule as H7.1. It tests whether a kernel effect measured on one sequence carries over to different users batched together.
- **H7.2 (proposed in Task 1, approved by the user 2026-12-06): batching does not make prefill cheaper.** Prefill is already compute-bound (E5 H5.1), so B prompts prefilled as one batch cost B times one prompt, and each of them waits for all. TTFT(B, L) = B · prefill FLOPs(L) / R + t0, with R = 6.86 TFLOP/s and t0 = 41 ms from the E5 length sweep.
  - Predicted 128 tokens: 0.53, 1.02, 1.99 s (B = 2, 4, 8). 4k: 16.6, 33.2, 66.3 s.
  - Rule: the median TTFT is within ±25% of the prediction at B ∈ {2, 4, 8} × both lengths (6 comparisons). Supported ≥ 5/6, partly 3–4, not ≤ 2.
  - It fails if batching makes prefill more efficient (for example, short prompts that do not fill the GPU), or if the server serializes prompts so that early arrivals start sooner.
- **Validity checks:**
  - Every request has prompt tokens = L, 0 cached tokens, 128 completion tokens and no error.
  - In each block, all first chunks arrive within 2 step times of each other (they come out of the same prefill batch).
- **Check C7.1 (reported, no rule):** the share of batched answers identical to the B = 1 answer for the same prompt. Batched kernels round differently, so a near-tie may flip.
- **Results (M6 Task 2, 2026-12-06):** run `20261206-132919-e7_serving` (the first run, `20261206-125205-e7_serving`, failed its validity check and was repeated; see below). Report: `lab analyze configs/analysis/e7.yaml` → `results/analysis/e7_serving/` (`src/lab/analysis/serving_report.py`). Validity passed: 0 errors, exact token counts, 0 cached tokens, first tokens of a block within 0.06 step times.
  - **H7.1 partly (4/8):** the bandwidth model holds at B = 1–2 (128 tokens: 18.1, 19.4 ms vs 18.0, 18.1) but misses at B = 4–8 by +33% to +43% (128 tokens: 24.1, 25.9 ms vs 18.1, 18.3; 4k: 29.8, 37.3 vs 22.0, 26.0).
  - **H7.1b supported (7/8):** the E5 staircase predicts the step time within −12% to +3%, except 128 tokens B = 4 (24.1 vs 29.8 ms, −19%). Throughput 55 → 103 → 166 → 308 tok/s at 128 tokens (5.6× for 8 users), 50 → 215 at 4k (4.3×). Each user slows from 55 to 39 tok/s (128) and from 50 to 27 tok/s (4k).
  - **H7.2 supported (5/6):** TTFT = B × one prefill: 4k 17.2, 34.2, 68.2 s vs 16.6, 33.2, 66.3 s predicted (all within 4%). The miss is 128 tokens B = 2 (+37%), explained by a fixed server cost of ~0.15–0.35 s per request.
  - **C7.1:** every batched answer is byte-identical to E5's direct-runtime answer. The server's B = 1 answer flips one near-tie per prompt, so the pre-registered shares read 0%. All answers are coherent.
  - **First run:** `mlx_lm.server` (Python `ThreadingHTTPServer`, listen backlog 5) reset 1–2 of 8 simultaneous connections, so the B = 8 blocks served 6–7 users. Fixed in the client (connections opened 5 ms apart, then a barrier sends together).
  - **Lesson:** batching shares the weight reads, so decode throughput grows 4–6× with 8 users. But it is not free: MLX's quantized matmul costs more per pass above one token, and each user's KV read adds cost at long context. Prefill gets no benefit. At 4k tokens, end-to-end throughput stays at 11–14 tok/s whatever B is, because prefill takes 77–94% of the time.
- **Removed (2026-12-05):** the old H7.2 (queue-only server): the code shows it does not apply to this server. The ID H7.2 is reused above for the prefill hypothesis.
- **Answers:** *"Does a model that generates faster also respond faster?"*, *"How does concurrency affect throughput and latency?"*

### E8: LoRA fine-tuning (out of scope)
Removed 2026-12-01. Fine-tuning is demonstrated in a separate project. The ID E8 is kept unused so the other experiment numbers stay stable.

### E9: Runtime comparison (removed 2026-12-05)
It compared MLX 4-bit with Ollama Q4_K_M. The two use different quantization formats, so a difference cannot be attributed to the runtime. The comparison is also the kind of leaderboard this project avoids (§1.3), and it needed a 4.7 GB download. The ID is kept unused.

### E10: Structured output (what a format costs, and why)
- **Question (reframed 2026-12-05, approved by the user):** what does a structured output format cost a model, and why? The test separates three possible causes: the JSON format itself, the loss of reasoning tokens, and the decoding mask.
- **Why the original H10.2 was dropped:** our E1 runs already answer it. Prompt-only Qwen writes valid JSON at every size: valid after stripping code fences 1.00 / 0.95 / 0.97 / 1.00 / 1.00 (0.5B → 14B). The only "format failure" is a ```json fence. 0.5B's low field F1 (0.42) is wrong values inside valid JSON, so a constraint has almost nothing to fix.
- **Mechanism:** constrained decoding sets the logit of every token that would break the schema to −∞ before sampling, so only tokens that keep the output valid can be chosen.
  - This guarantees **syntax** and adds no **knowledge**.
  - Library: **llguidance** (user's choice). It compiles a JSON schema into a per-step token mask that handles multi-character tokens such as `{"`. Our own mlx-lm logits processor applies the mask.
  - **Implementation (2026-12-05, after the rules, changes no rule):** llguidance 1.9.1, the optional `constrained` dependency, wrapped by `src/lab/runtimes/constrained.py`.
    - llguidance's default JSON options: flexible whitespace, so the model may pretty-print as it does unconstrained.
    - Bitmask width = the model's logits width (7B pads its vocabulary to 152,064, 0.5B–3B to 151,936).
    - Tests check the mask token by token against the real Qwen tokenizer. They also check that the extraction schema accepts exactly what the grader's `conforms` accepts.
  - **Smoke test (0.5B, one problem):** prompt-only JSON wrote `"answer": 48 + (48 / 2) = 72`, doing its arithmetic inside the answer field. The constraint (answer must be a number) stops it at `48`. This is the kind of mask effect H10.3 can detect.
- **Models:** 0.5B, 1.5B, 3B, 7B (4-bit). Greedy, max 1,024 tokens, E1's system prompt.
- **Math items:** `e10_math_v1`, 120 GSM8K test items from the pinned core_v1 source, excluding core_v1's math items (user's choice b, built 2026-12-05).
  - Gold audit: the parsed gold equals GSM8K's `####` line on all 120 items, and all 44 annotated arithmetic steps in 10 random solutions recompute exactly.
- **Math conditions** (one greedy answer per item):
  1. **text, reasoning:** E1's prompt ("Reason step by step, then write … 'Final answer: <number>'").
  2. **text, answer only:** "Reply with only the final answer as a number, nothing else."
  3. **JSON, reasoning → answer, constrained:** schema `{"reasoning": string, "answer": number}`, keys in that order.
  4. **JSON, reasoning → answer, prompt-only:** the same prompt as 3, no mask.
  5. **JSON, answer → reasoning, constrained:** schema `{"answer": number, "reasoning": string}`. The answer is committed before any reasoning token exists.
  6. **JSON, answer only, constrained:** schema `{"answer": number}`.
  - The JSON prompts name the keys in schema order. JSON answers are read with the M2 lenient parser. The answer is the `answer` field, correct if it equals the gold within 1e-6 relative. A missing or unparseable answer counts as wrong.
- **Extraction:** the 40 core_v1 extraction items. Prompt-only = the stored E1 runs (same prompt, greedy, max 1,024). Constrained = a new run with a per-item schema that mirrors the grader exactly:
  - each field is its type or null (the prompt itself says "use null …");
  - date and time use the grader's regex patterns, and a list is an array of strings;
  - all keys are required, no extra keys are allowed, and keys follow the spec's order.
- **CIs:** paired bootstrap over items (10,000 draws, seed 0).
- **Control check (not a hypothesis):** constrained outputs are 100% strictly valid (the whole text parses, with no lenient stripping) at every size and in every constrained condition. This confirms the mask works; a failure means a bug, not a finding.
- **Verdict rules (written 2026-12-05, before any E10 run):**
  - **H10.1, the answer must come after the reasoning.** Autoregressive generation can't revise a committed answer, so reasoning written after it can't help. Per size:
    - (i) the CI of acc(5) − acc(3) is below 0;
    - (ii) acc(5) − acc(6) is within ±0.05, with CI inside ±0.10.
    - Supported if (i) and (ii) hold at ≥ 3 of the 4 sizes; partly if (i) holds at ≥ 3 sizes but (ii) fails at more than one; not supported otherwise.
  - **H10.2, JSON itself is not a tax when reasoning comes first.** Per size, "equivalent" means acc(3) − acc(1) is within ±0.05, with CI inside ±0.10.
    - Supported if equivalent at ≥ 3 of 4 sizes. Not supported if the CI of acc(3) − acc(1) is entirely below 0 at ≥ 2 sizes. Partly otherwise.
  - **H10.3, the mask does not change content.** 8 comparisons (4 sizes × 2 tasks):
    - math: acc(3) − acc(4), CI inside ±0.10;
    - extraction: mean field F1, constrained − prompt-only, CI inside ±0.05.
    - Supported if ≥ 7 of 8 are inside; partly if 5–6; not supported if ≤ 4.
  - **Reported, not tested:**
    - the reasoning gain per size, acc(1) − acc(2) and acc(3) − acc(6);
    - prompt-only JSON validity (strict and lenient);
    - truncation at 1,024 tokens;
    - decode tok/s with and without the mask (the library's overhead).
  - **Hand audit after the run:**
    - answer-first outputs (5): does the later reasoning rationalize a wrong answer?
    - prompt-only JSON (4) outputs that fail to parse;
    - items where 3 and 4 disagree.
- **Removed (2026-12-05):**
  - The original H10.1 as a hypothesis: true by construction, so kept as the control check.
  - The original H10.2: already answered by E1 data (above).
  - H10.5, constraint overhead: it measures the library, so it is reported only.
  - The T = 0.7 secondary check.
- **Run time:** about 1.5–2 h. Four long conditions (1, 3, 4, 5) × 120 items × 4 sizes, at about 10 s per item summed over sizes, plus the short conditions and constrained extraction.
- **Results (2026-12-05).** Runs `20261205-161129-e10_math` (2,884 records) and `20261205-160922-e10_extraction` (164 records), about 1 h 5 min in total. Report: `lab analyze configs/analysis/e10.yaml` → `results/analysis/e10_structured/`.
  - **Control check failed as written:** 40 of 1,440 constrained math outputs are invalid, and all 40 hit the 1,024-token limit. Every constrained output that finished is strictly valid.
    - 19 are a **mask-induced loop**. The model wants a raw newline inside the reasoning string, which is illegal, so the string closes. Only whitespace, `,` or `}` may follow, and greedy decoding picks whitespace about 1,000 times.
    - The other 21 are repetition inside the string.
    - Not a bug in the mask, but a real side effect of llguidance's flexible-whitespace default. Compact JSON is the likely fix; untested. 2 of the 40 had a correct answer field, so no verdict changes.
  - **H10.1 not supported** (by the rule):
    - (ii) holds at every size: reasoning written after the answer adds nothing (acc(5) − acc(6) = 0.000 / 0.000 / 0.000 / +0.008).
    - (i) holds only at 3B and 7B (5 − 3 = −0.375, −0.608). At 0.5B and 1.5B, condition 3 itself is near the floor (0.09, 0.14), so answer-first has nothing left to lose.
    - The mechanism holds; the rule's "≥ 3 sizes" fails because of H10.2's finding.
    - Exploratory: 44–46% of wrong answer-first answers (1.5B–7B) have reasoning that later reaches the correct number and then explains it away.
  - **H10.2 not supported: JSON is a large tax.** acc(3) − acc(1) = −0.292 / −0.600 / −0.342 / −0.117 (0.5B → 7B), CI below 0 at all four sizes. 1.5B falls from 0.742 to 0.142.
    - Mechanism (audit + exploratory measure): inside the `reasoning` string, small models write a plan ("we need to calculate X, then sum") with no arithmetic. 1.5B writes out a calculation in 5% of JSON answers vs 61% in text.
    - JSON answers are also about half as long (101–153 vs 291–380 tokens).
    - The mask is not the cause: the prompt-only version (4) is the same. The tax shrinks with size (7B −0.117).
  - **H10.3 partly supported (6/8):** math 3 − 4 within ±0.10 at 3 of 4 sizes (3B's CI reaches +0.125).
    - Extraction is identical at 3B and 7B. At 0.5B it gains +0.118 F1: forbidding the code fence changes the first token and, with it, the whole greedy continuation.
    - The mask changes little on average, but it is not content-neutral for the smallest model.
  - **Reported:** text reasoning gain +0.33 to +0.78. The mask costs 2–15% of decode speed, more on the faster small models (e.g. 0.5B 371 vs 434 tok/s, 7B 56 vs 57). Prompt-only math JSON parses leniently in 52% / 85% / 82% / 98% of cases; the failures are LaTeX escapes, raw newlines, or prose.
- **Answers:** *"How does structured/constrained generation work, and what does it not fix?"*, *"Can output format affect reasoning quality?"*, *"Why does chain-of-thought help?"*

---

## 9. Technology stack

| Component | Choice | Notes |
|---|---|---|
| Primary runtime | MLX + MLX-LM (pinned version) | inference, `convert` (quantization), KV cache options, prompt cache, server |
| Secondary runtime | none | Ollama was only for E9, removed 2026-12-05; the `Runtime` interface stays runtime-agnostic |
| Orchestration | Python 3.11, pydantic, PyYAML, argparse (CLI) | |
| Storage | JSONL (truth) + SQLite (index) | stdlib `sqlite3` |
| Datasets | Hugging Face `datasets` | manifests pin item ids and hashes |
| Metrics | own evaluators; `rouge-score` | no hidden scoring |
| Analysis | pandas, numpy, matplotlib/plotly | bootstrap code reused from the pilot |
| Dashboard | Streamlit | read-only over `lab.db` + human-rating page |
| API | FastAPI | thin wrapper: run experiment, query results |
| Tests | pytest with a `FakeRuntime` | the whole pipeline runs offline in CI |

---

## 10. Repository structure

```
open-llm-systems-lab/            (~/Documents/Projects/open-llm-systems-lab; fresh repo)
├── configs/
│   ├── models.yaml              # model registry: repo, revision, quant, local path
│   └── experiments/             # e0_calibration.yaml … e9_runtime.yaml, smoke.yaml
├── datasets/
│   ├── raw/                     # downloaded sources (git-ignored)
│   ├── processed/               # normalized items (JSONL)
│   ├── manifests/               # core_v1.json (ids, hashes, split)
│   └── generators/              # synthetic extraction generator
├── src/lab/
│   ├── core/                    # config schema, environment capture, preflight, storage
│   ├── runtimes/                # base.py, mlx_runtime.py, ollama_runtime.py, fake.py
│   ├── benchmarking/            # latency.py, throughput.py, memory.py, concurrency.py, calibration.py
│   ├── evaluation/              # evaluators (one file each) + runner
│   ├── experiments/             # e1_scaling.py … e9_runtime.py
│   ├── analysis/                # stats.py, predictions.py, pareto.py, report.py
│   ├── api/                     # FastAPI app
│   └── cli.py                   # `lab run|bench|eval|report|rescore|db`
├── dashboard/                   # Streamlit pages
├── models/                      # locally converted weights (git-ignored)
├── results/                     # runs/ + lab.db (raw runs git-ignored; curated runs committed)
├── reports/
│   ├── paper/                   # technical report (paper structure)
│   └── pilot/                   # Nov 2026 Ollama pilot run + summary; v1 archive stays in the old repo
├── docs/DESIGN.md               # this file
├── scripts/                     # one-off helpers (model download, conversion)
├── tests/
├── pyproject.toml
└── README.md
```

### 10.1 Migration from the current code

| Current | Becomes | Action |
|---|---|---|
| `app/stats.py` | `src/lab/analysis/stats.py` | **ported in M0** (bootstrap CIs, paired diffs) |
| `app/checks.py` | `src/lab/evaluation/instructions.py` | port in M2 and extend for IFEval |
| `app/extraction_eval.py` | `src/lab/evaluation/extraction.py` | port in M2; add P/R/F1 and the synthetic generator |
| `app/runtime.py` | `src/lab/core/environment.py`, `preflight.py` | **ported in M0**; MLX versions added, AC power enforced |
| `tests/fakes.py` | `src/lab/runtimes/fake.py` | **rewritten in M0** as `FakeRuntime` |
| `app/ollama_client.py` | `src/lab/runtimes/ollama_runtime.py` | port behind the Runtime interface |
| `app/main.py` | `src/lab/api/` | rewrite as a thin API over the lab |
| `app/benchmark.py`, `studies.py`, `pipeline.py`, `reporting.py` | `benchmarking/`, `experiments/`, `analysis/report.py` | reuse ideas; rewrite on the new interfaces |
| `reports/runs/20261124-121457` | `reports/pilot/run_20261124-121457/` | copied (done); summarized in `reports/pilot/README.md` |
| `app/`, `run_*.py` | — | removed once ported (git history keeps them) |

The ports are taken from the pilot repo at commit `51fbae0`. The evaluator ports moved from M0 to M2, which is where they are extended and spot-checked on real outputs.

---

## 11. Build plan (modules)

Each module ends with a review: demo command, tests passing, and a short note of what was learned. Work on a module starts only when the previous one is accepted. M7 (LoRA) was dropped.

**Time estimate (revised 2026-12-01).** The spec's figure of about 5 weeks at ~4 h/day assumed hand-written code. With Claude Code doing the implementation, writing code is not the bottleneck. These three things are:

| Cost | Estimate | Notes |
|---|---|---|
| Implementation (M0–M8) | ~1–2 days of sessions in total | Modules are built one at a time; the user learns each module as it is implemented and reviewed |
| Machine time for runs | ~12–18 h in total (after the 2026-12-05 scope review) | E1/E2 ~1–2 h each (done); E3 ~1.8 h (done); E4 ~0.75 h; E10 ~1–2 h; E5/E6 a few hours; E7 ~1 h. Runs need AC power and an idle machine |
| Validation | part of every module | Sanity-check measurements against physics, spot-check evaluators on real outputs, audit the dataset's gold answers |

**Calendar time: about 1–2 weeks**, set mainly by overnight runs. Rhythm: build and review a module during the day, run it overnight, analyze the next morning.

| Module | Scope | Deliverable / acceptance criteria | Models needed |
|---|---|---|---|
| **M0 Foundation** | Repo restructure, config schema, `Runtime` + `MLXRuntime` + `FakeRuntime`, storage (JSONL + SQLite), environment capture, preflight, E0 calibration | `lab run configs/experiments/smoke.yaml` on 0.5B writes `records.jsonl` + DB rows; `hardware_constants.json` produced; all tests pass offline | Stage A |
| **M1 Benchmark engine** | TTFT, prefill/decode split, load time, peak memory, warm/cold, randomized blocks, median/p95, `predictions.py` | `lab bench` on the 4 Stage-A models; report shows predicted vs measured decode ceiling | Stage A |
| **M2 Evaluation engine** | Dataset builders + synthetic generator, `core_v1` manifest with dev/test split, all evaluators (unit-tested), eval runner, CIs | `lab eval` of 7B-4bit on `dev`; per-category scores with CIs | Stage A |
| **M3 Scaling + quantization** | E1, E2, local conversion script, perplexity, bf16-agreement metric, Pareto chart | E1 + E2 reports with hypotheses marked supported / not supported | Stage B |
| **M4 Decoding** | Logprob capture, entropy, greedy-path reproduction probability, nucleus size (analysis only), diversity metrics, JSON-schema logits processor, E3, E4, E10 | E3 + E4 + E10 reports with distribution-flattening figure | — |
| **M5 Context + KV cache** | Long-context prompt builder, prompt-cache runs, KV quantization, needle probe (E6 quality measure), E5, E6 | E5 + E6 reports; memory-vs-L slopes vs predicted KV bytes; KV-quant speed crossover vs prediction | — |
| **M6 Serving** | Concurrency load generator, `mlx_lm.server` driver, E7 (E9 removed 2026-12-05) | E7 report: throughput / p95 vs concurrency, against the bandwidth-model prediction | — |
| ~~M7 LoRA~~ | Out of scope; fine-tuning is covered in a separate project | — | — |
| **M8 Publish** | Streamlit dashboard (5 pages + rating page), FastAPI, technical report, README, CV entry with real numbers | Dashboard runs locally from `lab.db`; paper in `reports/paper/` | — |

### 11.1 M1 design: benchmark engine (agreed 2026-12-01)

**Workload.** The bench config (`configs/experiments/bench_stage_a.yaml`) uses 8 synthetic prompts of about 512 words each, all with the same instruction, and decodes with `ignore_eos` for a fixed 256 output tokens.
- In a dense transformer, timing depends only on sequence lengths, not on content. Fixing both lengths removes output length as a confound. This was the pilot's problem: some models stopped after 2 tokens.
- `ignore_eos` masks the EOS logit to −∞. The rest of the distribution is unchanged, and the output text is not used for quality.
- Prompt length is reported in tokens, as measured by the model's tokenizer.

**Schedule (randomized blocks, rule 3).** For each repetition r = 1..R, the model order is shuffled with a seeded RNG. Each (model, r) block runs in isolation:
1. Load the model and record the load time.
2. Run `warmup_runs` untimed requests. The first is flagged `cold_request`: it pays for Metal kernel compilation.
3. Run every prompt once, timed.
4. Unload the model and log the thermal state.
5. Wait `cooldown_s` seconds.

Load time therefore has R samples per model. Caveat: after the first load the weights sit in the OS page cache, so loads are "warm-disk" loads. A truly cold load needs `sudo purge` and is not measured.

**Statistics.** The unit is the prompt; repetitions are averaged within each prompt. The report gives:
- the median with a 95% bootstrap CI over prompts, for decode and prefill tok/s;
- the median and p95 over all timed requests, for TTFT and end-to-end latency;
- the maximum, for peak memory;
- n next to every number.

**Predictions (`analysis/predictions.py`), computed before the run and saved to `predictions.json` in the run directory.** The inputs are each model's `config.json`, the safetensors headers (exact tensor byte sizes) and `results/hardware_constants.json`.
- **Bytes per decode token** = all weight bytes, minus `embed_tokens` when embeddings are untied (only one row is read), plus KV-cache bytes read at the current context. KV is fp16, the activation dtype of these checkpoints. With tied embeddings the table is read in full every token, because it is also the LM head.
- **Decode prediction** at two levels:
  - ceiling = BW / bytes, which is H1.1's line;
  - overhead-adjusted: t = overhead + bytes / BW.

  BW is E0's 4-bit matvec bandwidth.
- **Prefill FLOPs per token** = 2 · N_nonembed + attention (4 · layers · q_heads · head_dim · L/2 on average under the causal mask). The LM head runs once per prompt, not per token, as verified in mlx-lm 0.32.2. Ceiling = matmul TFLOPS / FLOPs per token.
- **Memory** = resident weights + KV(L) + buffers. Buffers are not modelled; the report shows the residual.

**Outputs.**
- `lab bench <config>` prints the predictions, runs, and writes the run.
- `lab report <run_id>` regenerates `report.md` and charts inside the run directory from `records.jsonl`, `predictions.json` and the stored constants.

H1.1, H1.2 and H1.4 are marked *preliminary* in M1. They are tested formally in M3 (E1), with 14B added.

**Findings while building M1:**
- **The prefill transient.** Peak memory on 0.5B was 2.5× weights + KV for a 583-token prompt and grew by ~0.8 MB per prompt token. This is not logits: running the layers without the LM head gives the same peak. mlx-lm evaluates the whole prefill graph in one call, so every layer's activations coexist. Evaluating layer by layer cut the peak for 1000 tokens from 823 MB to 51 MB. It grows with L up to the 2048-token prefill chunk, which is relevant to E5/E6.
- **H1.4 is tested on resident memory**, as worded in §8 ("measured resident memory"). M1's first report draft wrongly tested peak. Peak is reported alongside as resident + transient.
- **A rule applied to an empty set is "not testable", never "supported".** Example: H1.1's band check when only the smallest model was run.
- **A stale `lab.db` schema triggers an automatic rebuild from the JSONL files.**

**M1 result** (run `20261201-193453-bench_stage_a`; numbers in its `report.md`):
- **The overhead model predicts decode to within 2%** on the three models it was not calibrated on.
- **Resident memory is within 1.5% of weights + KV** for 1.5B–7B.
- **H1.1 as worded is partly supported.** Only 7B reaches k = 0.8–0.9 of the spec ceiling; 1.5B and 3B fall below the band. The cause is the fixed per-token overhead, which is exactly what the overhead model captures.
- **H1.2 (prefill ≥ 10× decode) fails for 3B and 7B**, and the predictions show why the 10× threshold was too high for 4-bit models:
  - prefill ÷ decode ≈ (FLOPS / 2N) ÷ (BW / bytes) = FLOPS · (bytes per param) / (2 · BW);
  - at ~0.56 bytes/param (4-bit + scales) that is ≈ 9, while at 2 bytes/param (bf16) it would be ≈ 31;
  - quantization shrinks the bytes decode must read but not the FLOPs prefill must do, so it compresses the ratio. This is the mechanism behind H2.3.

  For E1 (M3), H1.2 is restated as the derived ratio. *This revision was made after seeing M1 data and is reported as such.*

### 11.2 M2 design: evaluation engine (agreed 2026-12-01)

**Sources.** Each source is pinned to a dataset commit and downloaded as a single file to `datasets/raw/` (~39 MB in total). `lab data build` samples the items with a fixed seed and writes:
- `datasets/processed/core_v1.jsonl`: the items, committed;
- `datasets/manifests/core_v1.json`: source revisions, the seed, and each item's id, category, split and sha256.

`lab data verify` recomputes the hashes, so a silently edited item is detected.

**Split.** 50 dev / 150 test, stratified by category; for grounded answering, also by answerable vs unanswerable. Dev counts: math 7, QA 10, extraction 10, summarization 8, grounded 8 (4 + 4), instruction 7. `lab eval` refuses `split: test` without `--allow-test`.

**Per-category prompt and primary score.** Every item score is in [0, 1]. The category score is the mean over items with a 95% bootstrap CI.

| Category | Prompt asks for | Primary score | Also reported |
|---|---|---|---|
| Math (GSM8K) | step-by-step reasoning, then `Final answer: <number>` | numeric match of the final-answer line; if there is no such line, the last number in the text | answer-line present |
| QA (TriviaQA) | a short answer only | gold alias appears as a whole-token span in the normalized response | EM, token F1 (max over aliases) |
| Extraction (synthetic) | JSON with the given keys only | field-level F1 on the lenient parse | strict validity (the whole response is JSON with exactly the keys), lenient validity (after stripping fences or prose), precision and recall |
| Summarization (CNN/DM) | a 3–4 sentence summary | ROUGE-L F1 against the highlights (with stemming) | — (human ratings come in M8) |
| Grounded (SQuAD v2) | an answer from the context only, else exactly `unanswerable` | answerable: token F1; unanswerable: 1 if abstained | EM, abstention precision and recall, **hallucination rate** |
| Instruction (IFEval) | the original prompt | prompt-level strict pass (all instructions obeyed) | instruction-level pass rate |

- **IFEval subset:** only items whose instructions all have a verifier implemented here, a re-implementation of IFEval's rules. `language:response_language` is excluded because it needs a language detector.
- **The QA containment metric is lenient by design.** The pilot's lesson was that strict matching hides correct answers. EM is reported alongside, so hedged multi-answer responses show up as a gap between the two.
- **Synthetic extraction:** 4 record types (invoice, meeting, task, shipping notice) × 2 phrasing templates each. Field values are random but realistic, so the labels are exact. Dates use ISO format and amounts are numbers.

**Runner.** Eval configs reference a dataset (`dataset: {manifest, split}`), so the manifest's hash is part of the config hash.
- Generations are stored in `records.jsonl`, as for benchmarks.
- Scores are derived: `lab score <run>` recomputes `scores.jsonl` and `eval_report.md` from the records and the verified items, so an evaluator fix never requires re-running a model.

**Validation (part of the deliverable).** Each evaluator is unit-tested on hand-made cases. After the 7B dev run, every dev item's response and score is read by hand, and any disagreement is fixed or reported. Gold answers are audited when the dataset is built.

**Findings from the gold audit and the dev spot-check (2026-12-01).** All 50 responses from the first 7B dev run were read next to their scores.
- **Evaluator agreement.** The evaluators matched human judgement on every item except one prompt-design flaw (below). The false negatives the pilot suffered did not recur:
  - math caught a `\boxed{14}` answer without an answer line through the last-number fallback;
  - QA scored "Dublin, Ireland" and "Liechtenstein" (alias spelling "Lichtenstein") correctly.
- **Fixed: the currency prompt.** It said only "a string", so the model's `"$"` was a defensible answer and the gold `"USD"` was unfair. The prompt now asks for a 3-letter ISO code. core_v1 was rebuilt; only the 10 invoice items changed, and the ids and splits are identical. The test split had not been touched.
- **Fixed: truncation.** `max_tokens` 512 truncated one long IFEval answer, so the closing quotation mark never appeared. Eval runs use 1024, and the report counts truncations.
- **Safeguard.** `lab score` refuses to re-score a run whose dataset hash no longer matches the manifest.
- **Real model behaviour, not evaluator error:**
  - extraction strict validity was 0% because every answer was wrapped in a ```json fence, while lenient validity was 100% (the pilot's Llama finding, now for Qwen-7B; motivates E10);
  - all 4 QA misses were confident wrong answers;
  - IFEval failures included "my answer is no." where the exact phrase "My answer is no." was required (correct under strict rules).
- **Alias audit.** TriviaQA alias lists include short forms (`jfk`, `ny`, `7`). One test item (the Big Mac ingredients) is effectively unanswerable under containment and is listed as a known limitation.

---

## 12. Dashboard and report

**Dashboard pages:**
1. Model comparison / scaling
2. Quantization (quality vs memory, Pareto)
3. Generation behaviour (distribution at each T and top-p, sample outputs)
4. Context and memory (TTFT vs L, memory vs L, KV precision)
5. Evaluation results (by category, with CIs)

There is also a blind human-rating page.

**Technical report:**
1. Abstract
2. Introduction and research questions
3. Background (decoding, quantization, prefill/decode, KV cache)
4. Experimental setup
5. Methodology
6. Results (predicted vs measured)
7. Discussion: which hypotheses held and which failed, and why
8. Limitations
9. Conclusion

Every number in the report is generated from stored runs.

---

## 13. Risks and open decisions

| Item | Risk / decision | Default |
|---|---|---|
| Model family | Qwen2.5 vs Qwen3 (thinking mode confounds timing and eval) | **Decided: Qwen2.5** (2026-12-01) |
| 7B bf16 (15.2 GB) | May exceed the default GPU wired-memory limit | E0: the default working set is 19.1 GB (`iogpu.wired_limit_mb`=0), leaving ~3.9 GB for KV cache and activations. Short contexts should fit without `sudo`; long contexts may still need the limit raised |
| Thermal throttling | Long runs on a laptop slow down over time | Randomized blocks, log thermal state, cool-down between blocks |
| Benchmark contamination | GSM8K and TriviaQA may be in the training data | Stated in limitations; synthetic extraction set is contamination-free |
| Small n | 30–40 items per category means wide CIs | Report CIs; expand manifests where a hypothesis needs it |
| API drift | mlx-lm APIs change between versions | Pin versions; record them in every run |
| Repo | New repo `open-llm-systems-lab` at `~/Documents/Projects/open-llm-systems-lab`; old repo kept as the pilot | **Decided** (2026-12-01) |

---

## 14. Pilot study (prior work, Nov 2026)

**v1 (withdrawn):** the metrics were invalid. The scorer could never award 5/5, memory counted RAM used by the whole system, JSON validity was guaranteed by constrained decoding, and the "quantization" study only ever ran Q4. Kept in `reports/archive_v1_invalid/` with an explanation.

**v2 pilot (Ollama; llama3.2:3b, mistral:7b, qwen2.5:7b; run `20261124-121457`):**

Findings carried forward as motivation:
- **Bandwidth.** Decode speed was 80–99% of the bandwidth ceiling for all three models.
- **Greedy decoding.** It was perfectly reproducible at T=0.
- **Confidence vs temperature.** At T=0.7, Qwen-7B stayed 90% consistent and Llama-3B 0%.
- **Constrained decoding.** It fixed syntax but not accuracy (Qwen 90% / 90%, Mistral 70% / 70%).
- **Tokenizers.** They make tok/s incomparable across families: Mistral produced 3.75 chars/token against ~4.3 for the others.

Lessons learned (now methodology rules):
- **TTFT on ~50-token prompts measures overhead, not prefill** (hence the length sweep in E5).
- **Chat templates change input length**, e.g. Qwen's default system prompt (hence the explicit, identical system prompt).
- **The run was on battery** (hence preflight).
- **Two scoring bugs:**
  - a too-strict regex rejected Qwen's correct "3.25" GiB answer;
  - strict JSON parsing hid that Llama emitted correct JSON wrapped in a code block.

  Hence lenient vs strict validity are reported separately.

---

## 15. Interview checklist → evidence

| Question | Answered by your own result in |
|---|---|
| Why does temperature change the distribution but not the weights? | E3 (distribution figure, entropy vs T) |
| Top-k vs top-p? | E4 (nucleus size vs entropy, descriptive; H4.1–H4.3: does truncation stop high T from derailing the model) |
| What is quantization and why does it reduce memory? | E2 (H2.1) |
| Why might 4-bit not be faster in every case? | E2 (H2.3 prefill), E6 (H6.2 short-context KV quant) |
| What happens in prefill vs decode? | E5 (H5.1, H5.3), E1 (H1.1, H1.2, H1.2b) |
| Why does the KV cache exist? | E5 (H5.6 prompt cache, H5.3 decode slowdown) |
| How does the KV cache grow with context? | E5 (H5.4, slopes vs §4.2) |
| TTFT vs tokens/sec? | E5, E7 (H7.1) |
| How do you compare two models fairly? | §7 rules, pilot lessons (§14) |
| Why is perplexity insufficient for instruction models? | E2 (perplexity vs task accuracy disagreement), §6.2 |
| Is a larger model worth its cost? | E1 + E2 Pareto frontier |
| How does constrained (JSON) decoding work, and what doesn't it fix? | E10 (control check, H10.1–H10.3) |
