# Predicting Local LLM Inference from First Principles: Size, Quantization, Decoding, Context and Batching on Apple Silicon

*Technical report, Local LLM Inference Lab. Every number below appears in a generated report or summary under `results/` (checked by `lab publish --check`). Verdicts are parsed from those reports into the [hypothesis ledger](../site/hypotheses.html).*

## Abstract

We ran nine controlled experiments on the Qwen2.5-Instruct family (0.5B to 14B parameters) with MLX-LM on an Apple M4 Pro with 24 GB of unified memory. They test how model size, weight precision, decoding settings, context length, KV-cache precision and concurrent users change quality, speed and memory. Each of the 39 hypotheses states a mechanism and a numeric prediction, computed by code from the model's `config.json`, its tensor sizes and three hardware constants measured once. The verdict rule was fixed before the run.

**Where the system sits at a physical limit, first-principles models predict it closely:**
- **Decode time** is bytes read divided by memory bandwidth, plus a fixed cost per step. It is within 3% across sizes and within 4% across bit widths.
- **Prefill time** follows its FLOPs, including the quadratic attention term, within 1% up to 16k tokens.
- **Memory** is weights plus KV cache, within 5%.
- **A batched prefill of B prompts** costs B single prefills, within 4% at 4k tokens.

**Where software makes the decision, the same models miss:**
- **MLX's quantized matrix kernels** charge for short forward passes in steps, not in proportion to their FLOPs: passes of 5 to 8 new tokens all cost the same. So prompt-cache follow-ups take 1.5× their FLOP prediction. Batched decode for 4 to 8 users is 33–43% slower than the bandwidth model predicts. Feeding the measured kernel cost into the model predicts batched decode within 15% in 7 of 8 cells.
- **A quantized KV cache** is slower at every length, not faster past a crossover. With 4-bit keys, Qwen2.5-7B produces only degenerate text.

**On quality:**
- Accuracy rises with size with diminishing returns, from 0.216 (0.5B) to 0.717 (14B).
- 4-bit weights cost nothing measurable in accuracy (−0.008), while 3-bit costs −0.092.
- At any memory budget, more parameters at 4-bit beat fewer at higher precision.
- Temperature derails a small model through two separate mechanisms, and top-p removes both. Asking for JSON output costs small models up to 0.600 accuracy, because they stop doing arithmetic inside the JSON string.

## 1. Introduction and research questions

Local LLM deployment is usually discussed in benchmark tables: tokens per second, accuracy and gigabytes for some configuration. Tables answer *what*, not *why*, and they do not transfer to the next model or machine. This project asks a different question:

> How do model size, quantization, decoding strategy and context length influence the quality, speed and memory of locally deployed LLMs, and can first-principles models of transformer inference predict those effects?

The method is prediction first:
- For every experiment we wrote down the mechanism we believed in, computed a numeric prediction from the architecture and the hardware, and fixed a verdict rule (tolerance, statistic, what counts as "partly") in `docs/DESIGN.md` before the run.
- A miss is a result: it shows where the mechanism is incomplete.
- Hypotheses that are true by definition (for example, that greedy decoding is deterministic, or that the chain rule gives the probability of reproducing a sequence) were reclassified as validity checks. They test the measurement, not the model.

The experiments, each with its own report:

| ID | Question | Report |
|---|---|---|
| E1 | Model size: speed, memory and accuracy | [speed](../site/e1-speed/index.html), [accuracy](../site/e1-scaling/index.html) |
| E2 | Weight precision (bf16 to 3-bit) | [speed](../site/e2-speed/index.html), [accuracy](../site/e2-quantization/index.html), [perplexity](../site/e2-perplexity/index.html) |
| E3 | Temperature | [report](../site/e3-temperature/index.html) |
| E4 | Top-p and top-k at high temperature | [report](../site/e4-truncation/index.html) |
| E10 | Structured (JSON) output and constrained decoding | [report](../site/e10-structured/index.html) |
| E5 | Context length and prompt caching | [report](../site/e5-context/index.html) |
| E6 | KV-cache precision | [report](../site/e6-kv-precision/index.html) |
| E7 | Batching several users in a server | [report](../site/e7-serving/index.html) |

## 2. Background

**Prefill and decode.**
- **Prefill** reads the whole prompt in one forward pass. Every weight is read once and used for every prompt token, so the work is matrix × matrix and the arithmetic units set the speed: about 2 FLOPs per parameter per token, plus attention, which compares each token with every earlier one (quadratic in prompt length).
- **Decode** produces one token per forward pass. Every weight is read for a single token, so the work is matrix × vector and the memory system sets the speed: time per token ≈ bytes read ÷ bandwidth.

**KV cache.** Each layer stores the keys and values of every previous token, so a decode step need not recompute them. Its size per token is 2 × layers × KV heads × head dimension × 2 bytes: 57,344 bytes for Qwen2.5-7B, which uses grouped-query attention with 4 KV heads. Every decode step reads the whole cache.

**Quantization.** MLX stores each group of 64 weights as b-bit integers plus a scale and an offset (affine quantization). Fewer bits mean fewer bytes per decode step, and rounding noise in every weight.

**Decoding.** The model outputs logits z. Sampling at temperature T draws from softmax(z/T): T < 1 sharpens the distribution, T > 1 flattens it. Top-p keeps the smallest set of tokens holding probability p, and top-k keeps the k most likely tokens. Constrained decoding sets the logit of every token that would break a grammar to −∞.

**Batching.** A server can stack one token from each of B users into a single forward pass. The weights are read once for all of them, while each user's KV cache is read separately.

## 3. Experimental setup

- **Hardware:** MacBook Pro, Apple M4 Pro, 20-core GPU, 24 GB unified memory.
- **Constants (E0), measured once and used by every prediction:**
  - achievable memory bandwidth: 236.4 GB/s, from a quantized matrix-vector kernel (the spec is 273 GB/s);
  - bf16 matrix-multiply throughput: 7.43 TFLOP/s;
  - fixed cost per decode step: 1.14 ms, measured on the 0.5B model.
- **Models:** Qwen2.5-Instruct 0.5B, 1.5B, 3B, 7B and 14B at 4-bit (mlx-community conversions). For E2, 7B and 3B were converted locally from the same bf16 weights at 8, 6, 4 and 3 bits (group 64).
- **Runtime:** MLX-LM 0.32.2 (pinned). E7 uses its bundled HTTP server.
- **Data:**
  - `core_v1`: 200 items in six categories (math, closed-book QA, extraction, summarization, grounded QA, instruction following), split into 50 dev and 150 test items, built from pinned public sources plus a synthetic extraction set;
  - `e10_math_v1`: 120 further GSM8K items;
  - `context_v1`: prompts of exact token length (128 to 16,384), cut from WikiText-2, with needle-retrieval variants;
  - WikiText-2 test for perplexity.

## 4. Methodology

1. **One variable at a time.** Prompts, system prompt, maximum tokens and decoding are held fixed across the conditions of an experiment.
2. **Predictions by code, before the run.** `lab e3-predict`, `lab e5-predict`, `lab e7-predict` and the benchmark command compute predictions from `config.json`, safetensors headers and the E0 constants, and store them in the run folder.
3. **Rules before runs.** Every verdict rule (tolerance, statistic, thresholds for supported, partly, not supported) is in `docs/DESIGN.md` §8 with its date, before the run it judges. Analyses added afterwards are labelled exploratory.
4. **Timing.**
   - Warm-up requests, repetitions, and randomized block order, with the model order shuffled per repetition.
   - EOS masked so every timed request decodes the same number of tokens.
   - AC power, and medians over repetitions.
5. **Quality.**
   - Greedy decoding unless the experiment is about sampling.
   - Evaluators frozen after a hand audit of the dev split.
   - The test split run once.
6. **Statistics.** Paired bootstrap over items (10,000 draws, seed 0), stratified by category, with every model evaluated on the same draws.
7. **Validation.** Measurements are checked against physics, evaluators are spot-checked on real outputs, gold answers are audited, and every experiment ends with a hand audit recorded in its report.
8. **Storage.** One JSONL record per request (text, token ids, timings, memory) is the source of truth. Reports are generated from it and never edited by hand.

## 5. Results: predicted versus measured

### 5.1 Model size (E1)

![E1 accuracy vs memory](../../results/analysis/e1_scaling/accuracy_vs_memory.png)

**Speed and memory.**
- **H1.1, raw bandwidth ceiling (partly supported).** Decode reaches a fraction k of the spec-bandwidth ceiling: k = 0.83 (7B) and 0.82 (14B), but only 0.43 for 0.5B. That is the predicted failure: a fixed per-step cost dominates once the weights are tiny.
- **H1.1-overhead, adding the fixed cost (supported).** With the 1.14 ms fixed cost added, predictions are within 3% for every size that was not used to calibrate the cost (+0.2%, −2.1%, +2.8%, −2.3%).
- **H1.4, memory = weights + KV cache (supported).** Resident memory at the last token matches within 5% (0.5B) and within 1% for the rest.
- **H1.2, prefill ≥ 10× decode (partly supported).** The prefill-to-decode ratio falls from 17.4× (0.5B) to 8.4× (14B). The fixed ≥ 10× threshold was a rule of thumb.
- **H1.2b, derived ratio (supported).** The ratio derived from the constants (prefill ≈ compute ÷ 2N, decode ≈ bandwidth ÷ bytes, so N cancels) predicts 9.8×, 9.6× and 9.4× for 3B, 7B and 14B, against 9.6×, 8.6× and 8.4× measured.

**Accuracy** (150 test items, macro mean over six categories):
- **H1.3a, rises at every step (partly supported).** It rises at every step: +0.248, +0.141, +0.092, then +0.020 from 7B to 14B, whose CI includes 0 (−0.027 to +0.068).
- **H1.3b, diminishing returns (supported).** The gain per doubling of parameters falls from 0.151 to 0.021 (difference +0.130, CI +0.066 to +0.194).
- **H1.3d, extraction saturates (supported).** Extraction gains nothing from 7B to 14B.
- **H1.3c, QA needs size most (not supported).** It predicted that closed-book QA, the most knowledge-bound category, would gain most. It ranks 5th of 6. Grounded QA and math gain most (+0.70 each), because small models fail them on reasoning and on format, not only on knowledge.

### 5.2 Weight precision (E2)

![E2 Pareto frontier](../../results/analysis/e2_quantization/pareto_accuracy_memory.png)

**Speed and memory (all supported).**
- **H2.1, memory.** Memory follows the bytes within +0.6% for all nine models.
- **H2.2, decode speed.** Decode follows the overhead-adjusted bytes model within −3.8% to +2.6%.
- **H2.3, prefill.** Quantization does not speed up prefill beyond 5%: 7B quantized prefill is 0.98× to 1.04× the bf16 rate. Prefill is compute-bound; the small gain matches the one weight read per prefill that fewer bytes make cheaper.

**Accuracy (7B, against bf16).**
- **H2.4a, 8-bit lossless (supported).** Δ = −0.009 (CI −0.036 to +0.016).
- **H2.4b, 4-bit small loss (supported).** Δ = −0.008 (CI −0.043 to +0.025).
- **H2.4c, 3-bit clear loss (supported).** Δ = −0.092 (CI −0.149 to −0.037).
- **H2.4e, agreement falls with bits (supported).** The share of outputs identical to bf16 falls monotonically: 64%, 55%, 24%, 15% at 8, 6, 4 and 3 bits.
- **H2.4d, math most sensitive (partly supported).** Math ranks only 3rd in loss at 3-bit, behind instruction following and QA. Extraction is least sensitive, as predicted.

**Perplexity** is more sensitive than 150-item accuracy.
- **H2.6a, ordering (supported).** It is strictly ordered: 7B 8.094, 8.106, 8.122, 8.803, 12.590 for bf16, 8, 6, 4 and 3 bits.
- **H2.6b, size of the 3-bit loss (supported).** Rounding noise is uncorrelated with the loss gradient, so its first-order effect averages out, and the loss increase is second-order, proportional to the mean squared weight error. That error, measured before the run, predicts ΔNLL(3-bit) ÷ ΔNLL(4-bit) = 4.37. The measured ratio is 5.26 (CI 5.02 to 5.52). It sits inside the pre-registered factor-of-2 band and above the prediction, the expected direction once the noise is too large for a second-order expansion.

**Bigger and quantized versus smaller at full precision.**
- **H2.5, by accuracy (partly supported).** 7B 4-bit vs 3B bf16 gives +0.031, CI including 0.
- **H2.6c, by perplexity (supported).** Perplexity settles it: −0.0707 nats (CI −0.0824 to −0.0592).

The memory–accuracy frontier across all 13 configurations is 0.5B, 1.5B and 3B at 4-bit, 3B 8-bit, 7B 4-bit and 14B 4-bit. Every higher-precision 7B is dominated, and so is 7B 3-bit.

### 5.3 Temperature (E3)

![E3 accuracy vs temperature](../../results/analysis/e3_temperature/accuracy_vs_temperature.png)

**Prediction-first check of the mechanism.** A larger model has a more peaked next-token distribution, so flattening it changes the arg-max less. Before sampling, the mean probability of the greedy token was confirmed higher for 7B than for 1.5B (0.937 vs 0.889).

- **H3.3, flat then declining, steeper for 1.5B (supported).**
  - Accuracy is flat at T = 0.3 (+0.002 and −0.010).
  - At T = 1.3 it falls −0.227 for 1.5B and −0.072 for 7B; the difference is +0.155 (CI +0.075 to +0.229).
- **H3.4, wording varies, correctness kept (partly supported).** When a sample's wording differs from greedy, it is still correct in 0.93 of cases for 7B, but only 0.66 for 1.5B.
- **H3.5, majority vote beats greedy (partly supported).** A majority vote over 5 samples raises 1.5B math from 0.633 to 0.767, but with 30 items the CI touches 0.
- **Validity check that failed.** The probability of reproducing the greedy text is the product of the token probabilities, a validity check of the sampler. It failed because every item reused the same 5 seeds, and MLX's noise depends only on the seed and the step. Samples were therefore correlated across items. The runner now derives a seed per prompt.

**Exploratory.** At T = 1.3, 1.5B math collapses rather than declining gradually: most samples hit the 1,024-token limit as multilingual fragments.

### 5.4 Truncation at high temperature (E4)

![E4 truncation](../../results/analysis/e4_truncation/truncation.png)

E4 asked whether cutting off unlikely tokens prevents that collapse. Before generating, the expected number of "unlikely" tokens per answer (probability below 1% at T = 1) was computed along the greedy path for each setting: 3.11 with no truncation, 2.31 with top-k 40, 1.43 with top-k 10, 0.13 with top-p 0.9 and 0.00 with top-p 0.5.

- **H4.1, top-p rescues high temperature (supported).** Top-p 0.9 at T = 1.3 recovers +0.196 over no truncation and lands within −0.031 of greedy, with 1% unreadable math answers.
- **H4.2, top-k is a weaker guard (partly supported).** Top-p 0.9 beats top-k 40 by +0.181. But top-k 40 also removes the unreadable text.
- **H4.3, risk orders unreadability (supported, weakly).** The predicted risk orders the unreadable share with no violations, but most pairs are ties.

The miss in H4.2 revealed two failure modes:
- **Lexical collapse** comes from far-tail tokens outside the top 40, so any truncation removes it.
- **Reasoning drift** (fluent, wrong reasoning) comes from mid-ranked tokens that T = 1.3 lifts. Only a filter that adapts to the model's certainty removes those at confident steps.

### 5.5 Structured output (E10)

![E10 format cost](../../results/analysis/e10_structured/format_cost.png)

- **H10.2, JSON is not a tax when reasoning comes first (not supported).** Asking for `{"reasoning": …, "answer": …}` instead of free text costs −0.292, −0.600, −0.342 and −0.117 accuracy from 0.5B to 7B. Inside a JSON string, small models write a plan with no arithmetic, and their answers are about half as long.
- **H10.3, the mask does not change content (partly supported).** The constrained version and the prompt-only version score the same within the tolerance in 6 of 8 comparisons, so the cost is the format, not the decoding mask. The exception: at 0.5B, forbidding a code fence changes the first token and, with it, the whole greedy continuation (+0.118 extraction F1).
- **H10.1, the answer must come after the reasoning (not supported as written).** Its mechanism held: reasoning written after a committed answer adds nothing at any size. But the rule also required a loss versus reasoning-first JSON at 3 of 4 sizes. At 0.5B and 1.5B, reasoning-first JSON was already near the floor, so there was nothing to lose.

The constrained-validity control check also failed as written. A mask-induced whitespace loop (a raw newline is illegal inside a JSON string, so the string closes, and greedy decoding then picks whitespace until the token limit) left some outputs unfinished.

### 5.6 Context length and prompt caching (E5)

![E5 context cost](../../results/analysis/e5_context/context_cost.png)

- **H5.1, prefill follows its FLOPs (supported).** Including the quadratic attention term, prefill time follows its FLOPs: TTFT(L) ÷ TTFT(2k) at 8k and 16k is 4.35 and 9.63 measured vs 4.37 and 9.71 predicted for 7B, and 10.04 vs 10.05 at 16k for 14B. Purely linear growth would give 8 at 16k, so attention adds a fifth of the prefill work there.
- **H5.3, a long cache slows decode by its bytes (supported).** Decode at 16k runs at 0.798 (7B) and 0.718 (14B) of its short-context speed, vs 0.820 and 0.719 predicted from the bytes of weights plus cache.
- **C5.1, cache memory check (passed).** Resident memory grows by 57,610 bytes per token for 7B, against 57,344 computed.
- **H5.6, prompt caching (supported).** Reusing the cache of an 8,192-token document makes a follow-up question 144.9× faster than re-prefilling it. But follow-ups take 1.54× (7B) and 1.60× (14B) their FLOP prediction.

**Exploratory probe of the H5.6 miss.** Passes of M new tokens over the same cache cost the same within bands of M: about 30 ms for every M from 5 to 8, then 71 ms from 9 to 16, on 7B. 14B is about 2.07× in every band, its weight ratio. So the bands come from how MLX's quantized matrix kernels process small token counts, which a FLOP count cannot see.

### 5.7 KV-cache precision (E6)

![E6 speed and memory](../../results/analysis/e6_kv_precision/speed_memory.png)

- **H6.1, 8-bit lossless, 4-bit forgets at long context (partly supported).**
  - The 8-bit cache is lossless: 90 of 90 needles and math 0.900 vs 0.892.
  - A 4-bit cache does not forget gradually; it breaks the model at every length: 0 of 90 needles, 0 of 120 math answers, all degenerate text, even on short prompts.
  - An exploratory ablation rounded keys and values separately inside the normal bf16 cache. 4-bit keys alone break every prompt; 4-bit values alone do not. A key error enters the softmax exponent, while a value error is averaged linearly.
- **H6.2, a crossover length past which quantized is faster (not supported).** The predicted crossovers were 3,059 (8-bit) and 1,757 (4-bit) tokens. There is none up to 16,384: the quantized attention path costs more per step than the bytes it saves, and the gap grows with length. This was flagged as a risk before the run.
- **H6.3, quantized attention spikes peak memory (supported, 6/6).** The quantized path writes the full attention-score table that the fused bf16 kernel never materializes. At 16k it adds +3.12 GB (8-bit) and +2.87 GB (4-bit) of peak memory.

In MLX-LM 0.32.2 on this model, a "compressed" cache saves resident memory but costs speed and peak memory, and 4-bit keys destroy the model.

### 5.8 Batching in serving (E7)

![E7 serving](../../results/analysis/e7_serving/serving.png)

Eight cells: 1, 2, 4 or 8 users at once × prompts of 128 or 4,096 tokens.

- **H7.1, the bandwidth model, batching nearly free (partly supported, 4/8).** It holds at 1–2 users and misses by +33% to +43% at 4–8 users.
- **H7.1b, the E5 small-batch kernel cost plus one KV read per user (supported, 7/8).** It predicts every cell within 15% but one.
- **Throughput.** It still grows strongly: 55, 103, 166 and 308 tok/s for 1, 2, 4 and 8 users at 128 tokens, while each user slows from 55.3 to 38.5 tok/s.
- **H7.2, batching does not make prefill cheaper (supported, 5/6).** Prefill is compute-bound: 8 prompts of 4k tokens take 68.18 s vs 66.34 s predicted, and every user waits for all of them. At 4k tokens, end-to-end throughput stays at 11–14 tok/s for every number of users, because prefill takes most of the time.
- **First run discarded.** Its validity check failed: the server's HTTP layer (a listen backlog of 5) reset 1–2 of 8 connections that arrived in the same instant. The client was fixed and the whole grid repeated.

## 6. Discussion

**Where the predictions held.** They held wherever the hardware is at a physical limit and the software does nothing clever:
- decode against bandwidth (H1.1-overhead, H2.2, H5.3);
- prefill against FLOPs (H5.1, H7.2);
- memory against bytes (H1.4, H2.1, C5.1, H6.3).

Three constants measured in minutes predict these behaviours across a 28× range of model size, five bit widths and a 128× range of context length. The derived prefill-to-decode ratio (H1.2b) is the clearest case: the parameter count cancels, so the ratio depends only on bytes per weight and the machine.

**Where they failed.** The misses share a cause: decisions made in software that a bytes-and-FLOPs model does not see.
- **Kernel selection.** The token-count bands of MLX's quantized matmul explain H5.6's 1.5× miss and H7.1's miss. Measured once on a single sequence, the same bands predict multi-user batching (H7.1b).
- **Attention implementation.** A quantized cache uses an unfused path that writes the full score table, which explains H6.2 and H6.3.
- **Fixed costs.** These include the per-step overhead that dominates 0.5B (H1.1) and the server's per-request cost (the one miss in H7.2).

The prediction-first discipline made these visible. Each miss was a specific number off by a specific factor, which pointed to the mechanism to investigate.

**Quality is cheaper than it looks in bits and more fragile than it looks in format.**
- 4-bit weights cost nothing measurable in accuracy and little perplexity. The frontier says to spend memory on parameters, not precision.
- Formats and samplers change behaviour a lot:
  - a JSON wrapper removes small models' arithmetic;
  - high temperature fails in two distinct ways;
  - a cache that rounds keys to 4 bits produces nothing usable.

These effects are larger than any difference between adjacent model sizes above 3B.

**Rules can fail for reasons unrelated to the mechanism.** H10.1's mechanism held, but its "3 of 4 sizes" condition failed because of another finding. H4.3 passed with mostly tied pairs. H6.1 assumed a gradual effect and met a cliff. Writing rules that test only the mechanism, and pre-registering what a floor or ceiling effect does to them, is the main methodological lesson.

## 7. Limitations

- **One machine, one model family, one runtime version.** The kernel bands and the quantized-attention path are properties of MLX-LM 0.32.2 and MLX on an M4 Pro. Another runtime could move every software-dependent result. The physics-limited results should transfer; the software-dependent ones need re-measurement.
- **Small item sets.** The test split has 150 items (22–30 per category), and E3, E4 and E10 use 30–120 items per category. Several "partly" verdicts are CI-limited rather than wrong in direction: H1.3a at 7B to 14B, H2.5, H3.5.
- **Instruct models.** Size is confounded with how well post-training worked at each size.
- **Contamination.** GSM8K and TriviaQA may be in the training data; the synthetic extraction set is not.
- **Heuristic graders.** The unreadable-output heuristic in E3 and E4 sees only lexical collapse, and E6's needle classifier undercounts broken answers (corrected by a hand count, reported alongside).
- **Imperfect run conditions.**
  - The E5 and E6 timing runs were made on a machine in use for other work; measured repetition scatter was 2–5%, with every verdict margin larger.
  - The machine slept during the E6 math run, which affected no answer.
  - E3 used shared seeds, so its sampler check is invalid; the accuracy results are barely affected, as measured.
- **Inferred mechanisms.** The kernel bands are inferred from timings; MLX's kernel selection is compiled code that we did not read.

## 8. Conclusion

A handful of first principles predict most of what local LLM inference costs:
- a decode step reads every weight once;
- prefill does 2 FLOPs per parameter per token plus a quadratic attention term;
- memory is weights plus KV cache.

Where they fail, the failure points at a specific software decision: a kernel's batch bands, an unfused attention path, a fixed per-request cost. Once measured, that decision can be carried into the model. For quality, the evidence favours more parameters at 4-bit over fewer at higher precision, top-p over top-k at high temperature, and free-text reasoning over JSON for small models.

*Reproduce: `lab analyze configs/analysis/<experiment>.yaml` regenerates each report from the stored runs; `lab publish` rebuilds the site and this report's ledger.*
