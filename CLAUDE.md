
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
- Primary runtime **MLX-LM**, the only runtime. E9 (MLX vs Ollama) was removed on 2026-12-05, so Ollama is not needed.
- **Fine-tuning/LoRA is out of scope** (the user does it in another project). E8 and M7 are unused IDs.
- **E10 (constrained vs prompt-only JSON decoding)** is included, in module M4.
- Quantized variants are converted locally with `mlx_lm.convert` from the same bf16 weights (group size 64).
- Predecessor repo: github.com/alikhanloodhe/Local-LLM-Analysis (archived pilot). Its useful code (bootstrap stats, instruction checks, extraction scoring, environment capture, Ollama client, test fakes) is ported from GitHub at commit `51fbae0`: stats, environment capture and fakes in M0; instruction checks and extraction scoring in M2. The Ollama client is no longer needed (E9 removed). The local copy was deleted.

## Current status

- **M0 (Foundation), M1 (Benchmark engine) and M2 (Evaluation engine) done and committed** (M2: `068108d`).
- **M2 details (2026-12-01):**
  - core_v1 has 200 items (50 dev / 150 test). It is built from pinned sources in `datasets/raw/` (git-ignored, ~39 MB); items and manifest are committed.
  - There are 8 evaluators and a scorer, and 76 offline tests pass.
  - Deliverable: run `20261201-212010-eval_dev_7b` with `eval_report.md`.
  - All 50 dev responses were checked by hand; two flaws were fixed (currency prompt, truncation). See DESIGN.md §11.2.
  - The test split was first run in M3 Task 2 (below).
- **M3 (Scaling + quantization) in progress, split into tasks; each task is proposed, approved by the user, then built.** Stage-B models are downloaded. The user commits once, when all of M3 is done.
  - **Task 1 done (2026-12-03):** E1 speed + memory on 0.5B–14B 4-bit, run `20261203-191608-e1_speed` (`configs/experiments/e1_speed.yaml`). H1.2b (prefill ÷ decode ratio computed from the constants, ±15%, 3B and up) added to DESIGN.md §8 after M1; supported (3B −2%, 7B −11%, 14B −11%). 14B decode 27.9 tok/s vs 29 predicted.
  - **Task 2 done (2026-12-04):** E1 accuracy on the test split. H1.3a–d rules (paired CIs) written in DESIGN.md §8 before any test run. Step 1 done: all 5 sizes on dev, run `20261203-231525-e1_eval_dev` (`configs/experiments/e1_eval_dev.yaml`), audited by hand. Extraction, QA, grounded and IFEval graders are fair. **Math parser bug found and fixed** (number on the lines after the "Final answer" marker; 1.5B dev math 0.57 → 0.86; 82 tests pass). Prompts and evaluators frozen. **Step 2 done: first test-split run `20261203-233830-e1_eval_test`** (`configs/experiments/e1_eval_test.yaml`, 2026-12-03 23:38–00:05). Macro overall 0.22 / 0.46 / 0.61 / 0.70 / 0.72 (0.5B→14B). The test spot-check found 3 item-level flaws, not fixed because the test split is frozen: instruction-3425 asks for ≥1200 words, impossible within 1024 tokens; instruction-1216 (≥800 words) is borderline; QA "Big Mac" gives credit for echoing the question. Grounded "hallucinations" of 3B–14B are all 2 SQuAD false-premise items. The user chose (b): primary verdicts on all items, plus a sensitivity analysis (DESIGN.md §8 E1).
  - **Task 3 done (2026-12-04), awaiting review:** `lab analyze configs/analysis/e1.yaml` → `results/analysis/e1_scaling/` (report.md, 3 charts, summary.json), via `src/lab/analysis/scaling.py` (paired, stratified bootstrap, 10k draws). Primary verdicts: H1.3a partly (7B→14B +0.020, CI −0.027 to +0.068), H1.3b supported, **H1.3c not supported** (QA gain ranks 5th of 6), H1.3d supported. The sensitivity analysis changes no verdict. An exploratory ceiling analysis was added at the user's request (7B→14B without math/extraction: +0.041, CI includes 0). Bootstrap cross-checked by an independent naive loop; 103 tests pass.
  - Note for the M3 commit: `results/runs/*` is git-ignored; the E1 runs must be force-added (`git add -f`) for the report to be reproducible from the repo.
  - 4-bit storage lesson given (real 7B tensors; scale/bias per group of 64, 4.5 bits/weight, zero-point stretching).
  - **Task 4 done (2026-12-04):** `lab convert` (`src/lab/core/convert.py`; `derived_from` in the registry). All 6 derived models converted into `models/` (bf16 scales, chosen by the user; see DESIGN.md §8 E2). Sizes match the prediction within 0.006%; all load and answer. Local 4-bit ≠ mlx-community 4-bit byte for byte (float16 scales, mlx-lm 0.18.1), same weight error. 110 tests pass.
  - **Task 5 done (2026-12-04):** run `20261204-150513-e2_speed` (36.5 min). H2.1, H2.2, H2.3 supported. Post-hoc: quantized prefill is 1–4% faster, explained by one weight read per prefill (±14 ms), except 6-bit (+47 ms). bf16 vs float16 compute: no difference. E1→E2 drift for the same model −4.4%. Chart labels de-overlapped; calibration note only when the calibration model ran. 113 tests pass.
  - **Task 6 split by the user:** 6a quality + agreement with bf16, 6b perplexity (ask before the WikiText-2 download).
  - **Task 6a done (2026-12-04):**
    - Run `20261204-160336-e2_eval_test` (`configs/experiments/e2_eval_test.yaml`). Analysis by `src/lab/analysis/quantization.py` + `configs/analysis/e2.yaml` → `results/analysis/e2_quantization/`. `lab analyze` dispatches on the `analysis:` name.
    - Verdicts: H2.4a, b, c, e supported. H2.4d partly (math ranks 3rd behind instruction and QA; extraction smallest). H2.5 partly (+0.031, CI includes 0).
    - The 3-bit failures were audited by hand: real errors.
    - mlx-community 4-bit vs local 4-bit: 0.697 vs 0.662, a noise-level difference. Results are in DESIGN.md §8 E2. 119 tests pass.
  - **Task 6b done (2026-12-04):**
    - `lab ppl configs/experiments/e2_perplexity.yaml` (`src/lab/experiments/perplexity.py`). Data: WikiText-2 raw test, pinned, in `datasets/raw/wikitext`. The first 98 non-overlapping 1024-token windows.
    - Run `20261204-175306-e2_perplexity`: 7B perplexity 8.09 / 8.11 / 8.12 / 8.80 / 12.59 (bf16/8/6/4/3).
    - H2.6a, H2.6b, H2.6c supported. The 3-bit/4-bit ΔNLL ratio is 5.26 vs 4.37 predicted from noise power.
    - The two 4-bit conversions differ by 0.001 nats.
    - `lab ppl --report <run>` re-renders the report. 125 tests pass.
  - **Task 7 done (2026-12-04):**
    - `src/lab/analysis/pareto.py`, run through the `pareto:` section of `configs/analysis/e2.yaml`. It adds a trade-off section and `pareto_accuracy_memory.png` to `results/analysis/e2_quantization/`.
    - Frontier: 0.5B, 1.5B, 3B 4-bit → 3B 8-bit → 7B 4-bit → 14B 4-bit. Higher precision and 7B 3-bit are dominated.
    - 128 tests pass.
  - **M3 done and committed** (`4dc894f`, M3 runs force-added).
- **Scope review of E3–E10 (2026-12-05, user's request): quality over quantity.** Keep only hypotheses that can fail, are not true by construction, are not already shown, and reveal how inference works. See DESIGN.md §8 "Scope review".
  - Removed: E9; H3.1; E3 creative prompts; E4's 27-setting grid (now nucleus analysis from stored distributions + 4 generation settings for H4.2); H5.2; H5.5 needle grid; E5's 3B; H6.3 rotating window; H7.2; H10.1 (now a control check); H10.5; E10's T=0.7.
  - Added predictions: H3.2 share identical to greedy = Π p_T(greedy tokens); H7.1 numeric batching prediction (mlx_lm.server 0.32.2 batches).
  - Remaining machine time ~12–18 h.
- **M4 (Decoding) in progress, split into 4 tasks (approved 2026-12-05):** 1 decoding measurements + E3 predictions; 2 E3 sampling run + report; 3 E4 (nucleus analysis + 4-setting run); 4 E10 constrained JSON (library install needs approval). User's choices: D1 (a) probabilities recomputed by a forward pass over stored answers; D2 (a) E3/E10 items = dev + test; D3 (a) E4 uses mlx-lm's stock sampler (top-p before temperature).
  - **Task 1 done (2026-12-05), awaiting review:** records now store `output_token_ids`. `src/lab/analysis/decoding.py` (step stats, H3.2 prediction, bootstrap, diversity, majority vote) and `src/lab/experiments/e3_predict.py` (`lab e3-predict`).
    - Greedy run `20261205-112447-e3_greedy`: 110/110 texts identical to E1 for both models.
    - Prediction run `20261205-113218-e3_predict`: H3.2 predicted share identical to greedy (7B: 0.67 at T = 0.3 down to 0.49 at T = 1.3; math ≈ 0 at every T > 0 because answers are ~300 tokens). H3.3 check supported (mean greedy-token probability 0.937 vs 0.889, +0.048, CI +0.031 to +0.068).
    - The first mechanism-figure rule picked an exact 50/50 tie, so it was replaced (documented in DESIGN.md). 135 tests pass.
  - **Task 2 done (2026-12-05), awaiting review:**
    - The runner supports `generation_variants`. Recorded-seed bug fixed. JSONL readers split on "\n" only: a sample contained U+2029, which `str.splitlines()` treats as a line break.
    - Sampling run `20261205-114959-e3_sampling`. Analysis `lab analyze configs/analysis/e3.yaml` → `results/analysis/e3_temperature/` (`src/lab/analysis/temperature.py`).
    - Verdicts: H3.3 supported, H3.4 partly, H3.5 partly.
    - **H3.2 reclassified as a validity check ("sampler check") at the user's request.** The chain rule is true by definition. The check failed because every item reused seeds 1234–1238, and mlx-lm's noise depends only on seed and step, so samples were correlated across items. The report's "Validity checks" section computes this.
    - Fix: `benchmark.seed_scheme` (default `per_prompt`: seed = hash of config seed, repetition and prompt id), with a test. The E3 run is marked `shared`; not re-run.
    - **User's framing of E3:** temperature (1) randomizes answers, (2) moves them away from the right answer, (3) makes them unreadable at high T. The report is organised that way and adds an exploratory "Unreadable output" section: 1.5B math at T = 1.3 is 88% truncated and 89% garbage, vs ~1% at T = 1.0.
    - Hand audit done. 139 tests pass.
  - **Task 3 (E4) done (2026-12-05), awaiting review:**
    - Reframed per the user's guideline: does cutting off unlikely tokens (top-p/top-k) stop T = 1.3 from derailing 1.5B? 1.5B only (user's choice a).
    - H4.1 top-p 0.9 rescues; H4.2 top-k 40 is weaker; H4.3 the predicted unlikely-token risk orders the unreadable share. Rules are in DESIGN.md §8 E4, written before the run. The old H4.1/H4.3 (true by definition) are now descriptive.
    - Part A done: `lab e4-predict` (`src/lab/experiments/e4_predict.py`), run `20261205-141943-e4_predict`. Predicted unlikely tokens per answer: untruncated 3.11 > top-k 40 2.31 > top-k 10 1.43 > top-p 0.9 0.13 > top-p 0.5 0.00. Top-p 0.9 keeps 1 token at 80% of steps.
    - Part B done: run `20261205-143118-e4_sampling` (51 min). Analysis `lab analyze configs/analysis/e4.yaml` → `results/analysis/e4_truncation/` (`src/lab/analysis/truncation.py`).
    - Verdicts: H4.1 supported (top-p 0.9: 0.573 vs greedy 0.604; unreadable math 1% vs 91%); H4.2 partly (accuracy +0.181 over top-k 40, but top-k 40 is also readable); H4.3 supported but weak (6 of 10 pairs tied).
    - Main finding: two failure modes. Lexical collapse comes from far-tail tokens, and any truncation removes it. Reasoning drift comes from mid-ranked tokens; only top-p removes it. Hand audit done. 144 tests pass. **Awaiting the user's review; Task 4 (E10) next.**
  - **Task 4 (E10) done (2026-12-05), awaiting review.** User's choices: reframed design (old H10.2 dropped; answer-first condition added), (b) 120 new GSM8K items (`e10_math_v1`), llguidance 1.9.1 (optional dependency `constrained`; `src/lab/runtimes/constrained.py`, mask width = the model's logits width, 7B 152,064).
    - Runs `20261205-161129-e10_math`, `20261205-160922-e10_extraction`. Analysis `lab analyze configs/analysis/e10.yaml` → `results/analysis/e10_structured/` (`src/lab/analysis/structured.py`).
    - Verdicts: control check failed as written (40 truncated outputs, 19 of them a mask-induced whitespace loop; every finished output valid); H10.1 not supported (answer-after-reasoning adds nothing at every size, but condition 3 is at the floor at 0.5B/1.5B); **H10.2 not supported: JSON costs −0.29/−0.60/−0.34/−0.12**, because small models write a plan with no arithmetic in the reasoning string; H10.3 partly (6/8; the mask raises 0.5B extraction F1 by +0.118).
    - Exploratory sections were defined after the run and labelled as such. Hand audit done. 154 tests pass.
  - **M4 done and committed** (`005db69`, runs force-added).
- **M5 (Context + KV cache) in progress, 3 tasks (approved 2026-12-05):** 1 plumbing + predictions; 2 E5 run + report; 3 E6 run + report. User's choices: reframing approved (H5.4 → check C5.1; new H6.3 quantized-attention memory spike; math reasoning measure in E6), (a) E6 bf16 math answers reused from E10's 7B c1 after a 10-item reproduction check, (a) E6 lengths up to 16k.
  - **Task 1 done (2026-12-05), awaiting review:**
    - `GenerationConfig` has `kv_bits`, `kv_group_size`, `quantized_kv_start` (default 0; mlx-lm's 5,000 would leave short prompts unquantized) and `prompt_cache` (longest shared token prefix kept, rest trimmed; records `cached_prompt_tokens`). `DatasetRef.strata` filters by length.
    - `context_v1` (`lab data build --name context_v1`, `src/lab/evaluation/context.py`): exact-length WikiText prompts (14 context, 90 needle, 5 cache), verified with the 7B and 14B tokenizers.
    - Calibration run `20261205-182045-e6_kv_calibration`; predictions `lab e5-predict configs/experiments/e5_predict.yaml` → run `20261205-182333-e5_predict` (`src/lab/experiments/e5_predict.py`). Rules written in DESIGN.md §8 E5/E6 before any E5/E6 run. Pre-run note: quantized decode cost grows faster with L than bf16 at 128–512, so H6.2 may fail.
    - Configs for Tasks 2–3: `e5_context`, `e5_cache` (~40 min), `e6_speed`, `e6_needle`, `e6_math` (~1.5 h). 161 tests pass.
  - **Task 2 (E5) done (2026-12-06), awaiting review:**
    - Runs `20261205-231357-e5_context`, `20261205-234301-e5_cache`. Report `lab analyze configs/analysis/e5.yaml` → `results/analysis/e5_context/` (`src/lab/analysis/context_cost.py`).
    - Verdicts: H5.1 supported (all within 1%), H5.3 supported, H5.6 supported (follow-ups × 1.5 the FLOP prediction, 145× faster than no cache); checks C5.1 and C5.2 pass.
    - Exploratory probe `20261206-000707-e5_small_batch` (`configs/experiments/e5_small_batch.yaml`, through `lab e5-predict`): short prefills cost the same within token bands 2–8, 9–16, 17–32, 33–64, which explains the H5.6 miss. Hand audit done. 162 tests pass.
  - **Task 3 (E6) done (2026-12-06), awaiting review. M5 complete.**
    - Reproduction `20261206-001459-e6_repro` (10/10 identical). Runs `20261206-001620-e6_speed`, `20261206-004546-e6_needle`, `20261206-021027-e6_math` (the Mac idle-slept during the math run; answers unaffected, timings unused). Report `lab analyze configs/analysis/e6.yaml` → `results/analysis/e6_kv_precision/` (`src/lab/analysis/kv_precision.py`).
    - Verdicts: H6.1 partly (8-bit lossless; 4-bit breaks the model at every length, 0/90 needles, 0/120 math), H6.2 not supported (quantized always slower), H6.3 supported (6/6; +3.1 GB peak at 16k). Needle outcomes forgot/broke reported (user's choice); hand count 90/90 broken.
    - Exploratory ablation `20261206-114310-e6_kv_ablation` (`configs/experiments/e6_kv_ablation.yaml`): 4-bit keys alone break the model, 4-bit values alone do not; it is the rounding, not MLX's kernel. Hand audit done. 165 tests pass.
    - Long runs: wrap in `caffeinate -i`.
  - **M5 committed** (`25ffb42`, runs force-added).
- **M6 (Serving, E7) in progress, 2 tasks (approved 2026-12-06):** 1 plumbing + predictions; 2 run + report. User's choices: (a) keep H7.1 as written (bandwidth model) and add H7.1b, the E5 small-batch staircase; (b) add a 4k context next to 128 tokens.
  - **Task 1 done (2026-12-06), awaiting review:** `src/lab/experiments/serving.py`. `lab e7-predict` → run `20261206-122849-e7_predict`. `lab e7-serve` starts `mlx_lm.server` (prompt cache off) and sends B simultaneous streaming requests per block (standard-library client, EOS masked by logit bias).
    - Smoke run `20261206-122907-e7_smoke` (0.5B): exact token counts, 0 cached, batched answers coherent, first tokens simultaneous.
    - Rules in DESIGN.md §8 E7, written before the run. H7.2 (batched prefill costs B×) proposed in Task 1, approved by the user.
  - **Task 2 done (2026-12-06), awaiting review. M6 complete.** Run `20261206-132919-e7_serving` (the first run `20261206-125205-e7_serving` failed validity: the server's listen backlog of 5 reset connections at B = 8; client now pre-opens connections). Report `lab analyze configs/analysis/e7.yaml` → `results/analysis/e7_serving/` (`src/lab/analysis/serving_report.py`).
    - Verdicts: H7.1 partly (4/8; bandwidth model misses B ≥ 4 by +33–43%), H7.1b supported (7/8; E5 staircase), H7.2 supported (5/6; TTFT = B × one prefill). C7.1: batched answers = E5 direct answers; server B = 1 flips a near-tie. Hand audit done. 173 tests pass.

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
lab analyze configs/analysis/e1.yaml     # cross-run report (E1 scaling) from stored runs, no models needed
lab e3-predict configs/experiments/e3_predict.yaml   # M4: probabilities of a greedy run -> E3 predictions (--report RUN_ID)
lab e4-predict configs/experiments/e4_predict.yaml   # M4: E4 Part A, unlikely-token risk per sampler setting (--report RUN_ID)
lab e5-predict configs/experiments/e5_predict.yaml   # M5: E5/E6 predictions (config.json, E0 constants, KV calibration run)
lab e7-predict configs/experiments/e7_predict.yaml   # M6: E7 serving predictions (--report RUN_ID)
lab e7-serve configs/experiments/e7_serving.yaml     # M6: E7 load run against mlx_lm.server
lab convert [ID ...] [--check] [--compare A B]   # E2: quantize bf16 locally (mlx_lm.convert), check sizes / load
lab ppl configs/experiments/e2_perplexity.yaml   # E2 perplexity (--download first; --report RUN_ID re-renders)
lab db rebuild                           # SQLite index from results/runs/*/records.jsonl
```
