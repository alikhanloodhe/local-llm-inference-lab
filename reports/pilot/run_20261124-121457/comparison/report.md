# Model Comparison

Models: `llama3.2:3b`, `mistral:7b`, `qwen2.5:7b`. 30 benchmark prompts × 3 repetitions at temperature 0.2 (randomized block order, models isolated, warm-up before each block), plus 10 gold-labelled task-extraction inputs × 3 runs at temperature 0 in both decoding modes.

_Generated automatically from the CSV files in this folder. Do not edit by hand; re-run `python run_all.py --rescore <this folder>` to regenerate._

## Results

Values are estimates with **95% bootstrap confidence intervals** in brackets (resampling prompts; repeated runs are averaged within each prompt first).

| Metric | `llama3.2:3b` | `mistral:7b` | `qwen2.5:7b` |
|---|---|---|---|
| **Speed** |  |  |  |
| Decode speed (tok/s) | 108.7 [100.4–119.0] | 54.0 [51.4–57.1] | 57.5 [52.4–63.6] |
| Time to first token, median (s) | 0.232 [0.218–0.239] | 0.203 [0.153–0.206] | 0.287 [0.248–0.290] |
| Prefill speed, median (tok/s) | 985 | 304 | 511 |
| End-to-end latency, mean (s) | 1.70 [1.08–2.50] | 3.21 [2.08–4.58] | 3.35 [1.97–5.03] |
| End-to-end latency, median (s) | 0.87 | 1.70 | 1.18 |
| Output tokens, mean | 141 | 150 | 153 |
| Latency per output token (ms) | 29.4 [18.1–43.4] | 32.4 [24.8–41.2] | 46.8 [30.9–65.6] |
| Model load time, median (s) | 1.69 | 2.55 | 2.93 |
| **Memory** |  |  |  |
| Model resident memory (MB, /api/ps) | 2,430 | 4,714 | 4,521 |
| …of which GPU/Metal (MB) | 2,430 | 4,714 | 4,521 |
| Ollama process RSS, peak (MB) | 121 | 121 | 116 |
| **Quality (check pass rates)** |  |  |  |
| Correctness checks passed | 88.2% [70.6%–100.0%] | 74.5% [54.9%–92.2%] | 94.1% [82.3%–100.0%] |
| Fully correct responses | 88.2% [70.6%–100.0%] | 70.6% [49.0%–88.2%] | 94.1% [82.3%–100.0%] |
| Instruction/format checks passed | 98.6% [95.8%–100.0%] | 87.5% [75.0%–98.6%] | 81.9% [66.7%–95.8%] |
| Coverage checks passed | 92.3% [79.5%–100.0%] | 100.0% [100.0%–100.0%] | 92.3% [76.9%–100.0%] |
| All checks passed | 94.6% [88.0%–99.6%] | 84.7% [75.0%–93.1%] | 93.6% [88.6%–97.8%] |
| **Structured extraction (temperature 0)** |  |  |  |
| Constrained: field accuracy (all 4 fields) | 40.0% [10.0%–70.0%] | 70.0% [40.0%–100.0%] | 90.0% [70.0%–100.0%] |
| Constrained: invented due dates | 0.0% | 0.0% | 0.0% |
| Prompt-only: valid JSON on 1st attempt | 0.0% | 96.7% | 100.0% |
| Prompt-only: valid after 1 retry | 0.0% | 100.0% | 100.0% |
| Prompt-only: retries needed / recovered | 30 / 0.0% | 1 / 100.0% | 0 / n/a |
| Prompt-only: field accuracy | 0.0% [0.0%–0.0%] | 70.0% [40.0%–100.0%] | 90.0% [70.0%–100.0%] |
| **Run hygiene** |  |  |  |
| Responses (prompts × repeats) | 90 (30 × 3) | 90 (30 × 3) | 90 (30 × 3) |
| Hit num_predict cap (truncated) | 1 | 0 | 0 |
| Cold loads during measurement | 0 | 0 | 0 |

## What the data supports

Paired comparisons on the same prompts. A difference is reported only when its 95% CI excludes zero.

- Decode speed (tok/s): `llama3.2:3b` is better; `llama3.2:3b` − `mistral:7b` = 54.706 (95% CI 48.331 to 62.047, n=30 prompts).
- Decode speed (tok/s): `llama3.2:3b` is better; `llama3.2:3b` − `qwen2.5:7b` = 51.230 (95% CI 46.876 to 56.318, n=30 prompts).
- Time to first token (s): `mistral:7b` is better; `mistral:7b` − `llama3.2:3b` = -0.038 (95% CI -0.047 to -0.028, n=30 prompts).
- Time to first token (s): `mistral:7b` is better; `mistral:7b` − `qwen2.5:7b` = -0.088 (95% CI -0.093 to -0.082, n=30 prompts).
- Correctness check pass rate: `qwen2.5:7b` vs `llama3.2:3b` differ by 5.9% (95% CI -0.0% to 17.6%, n=17 prompts) — **not distinguishable** on this benchmark.
- Correctness check pass rate: `qwen2.5:7b` is better; `qwen2.5:7b` − `mistral:7b` = 19.6% (95% CI 5.9% to 37.2%, n=17 prompts).
- All-checks pass rate: `llama3.2:3b` is better; `llama3.2:3b` − `mistral:7b` = 9.9% (95% CI 1.3% to 19.7%, n=30 prompts).
- All-checks pass rate: `llama3.2:3b` vs `qwen2.5:7b` differ by 1.0% (95% CI -4.6% to 6.2%, n=30 prompts) — **not distinguishable** on this benchmark.

### All paired comparisons

| Metric | Difference | Mean | 95% CI | A better / tie / B better | Distinguishable |
|---|---|---|---|---|---|
| tokens_per_second | `llama3.2:3b` − `mistral:7b` | 54.706 | 48.331 to 62.047 | 30/0/0 | yes |
| tokens_per_second | `llama3.2:3b` − `qwen2.5:7b` | 51.230 | 46.876 to 56.318 | 30/0/0 | yes |
| tokens_per_second | `mistral:7b` − `qwen2.5:7b` | -3.477 | -6.520 to -0.967 | 11/0/19 | yes |
| time_to_first_token_s | `llama3.2:3b` − `mistral:7b` | 0.038 | 0.028 to 0.047 | 27/0/3 | yes |
| time_to_first_token_s | `llama3.2:3b` − `qwen2.5:7b` | -0.050 | -0.057 to -0.044 | 0/0/30 | yes |
| time_to_first_token_s | `mistral:7b` − `qwen2.5:7b` | -0.088 | -0.093 to -0.082 | 0/0/30 | yes |
| overall_score | `llama3.2:3b` − `mistral:7b` | 0.099 | 0.013 to 0.197 | 8/19/3 | yes |
| overall_score | `llama3.2:3b` − `qwen2.5:7b` | 0.010 | -0.046 to 0.062 | 6/21/3 | no |
| overall_score | `mistral:7b` − `qwen2.5:7b` | -0.089 | -0.194 to 0.006 | 5/17/8 | no |
| correctness_rate | `llama3.2:3b` − `mistral:7b` | 0.137 | -0.039 to 0.333 | 4/12/1 | no |
| correctness_rate | `llama3.2:3b` − `qwen2.5:7b` | -0.059 | -0.176 to 0.000 | 0/16/1 | no |
| correctness_rate | `mistral:7b` − `qwen2.5:7b` | -0.196 | -0.372 to -0.059 | 0/12/5 | yes |

## Charts

![decode_tokens_per_second](charts/decode_tokens_per_second.png)
![model_resident_memory](charts/model_resident_memory.png)
![time_to_first_token](charts/time_to_first_token.png)
![total_latency](charts/total_latency.png)

## Quality by category (all-checks pass rate)

| prompt_category | llama3.2:3b | mistral:7b | qwen2.5:7b |
|---|---|---|---|
| classification | 1.000 | 0.875 | 1.000 |
| coding | 1.000 | 0.833 | 1.000 |
| instruction_following | 1.000 | 0.708 | 1.000 |
| json_extraction | 1.000 | 0.938 | 0.771 |
| multi_step_planning | 1.000 | 1.000 | 0.944 |
| reasoning | 0.708 | 0.708 | 0.875 |
| rewriting | 0.963 | 1.000 | 0.889 |
| summarization | 0.917 | 0.792 | 1.000 |

## Which checks failed

Counts are failures out of 3 repetition(s) per model.

| check | llama3.2:3b | mistral:7b | qwen2.5:7b |
|---|---|---|---|
| prompt_26:answer_3_5gb | 3 | 3 | 3 |
| prompt_06:answer_A_3_6 | 3 | 1 | 0 |
| prompt_17:meaning_kept | 1 | 0 | 3 |
| prompt_28:json_only | 0 | 0 | 3 |
| prompt_10:json_only | 0 | 0 | 3 |
| prompt_11:json_only | 0 | 0 | 3 |
| prompt_12:json_only | 0 | 0 | 3 |
| prompt_20:comma_list | 0 | 3 | 0 |
| prompt_04:answer_12pm | 0 | 3 | 0 |
| prompt_25:two_paragraphs | 0 | 3 | 0 |
| prompt_28:metric | 0 | 3 | 0 |
| prompt_27:gold_label | 0 | 3 | 0 |
| prompt_02:two_sentences | 0 | 2 | 0 |
| prompt_29:result_correct | 0 | 2 | 0 |
| prompt_25:key_facts | 2 | 0 | 0 |
| prompt_26:final_answer_line | 1 | 0 | 0 |
| prompt_22:five_numbered | 0 | 0 | 1 |
| prompt_30:max_70_words | 0 | 1 | 0 |

## Structured extraction errors (constrained mode)

Schema-valid outputs can still be wrong. These are incorrect or ungrounded extractions:

| model_name | mode | temperature | prompt | output | gold | problems |
|---|---|---|---|---|---|---|
| llama3.2:3b | constrained | 0.000 | Need to prepare slides for the machine learning seminar by Wednesday evening. | {"category": "academic", "due_date": "Wednesday evening", "priority": "high", "task": "prepare slides"} | priority=medium, category=academic | priority |
| llama3.2:3b | constrained | 0.000 | I need to book a dentist appointment sometime next week, not urgent. | {"category": "other", "due_date": "sometime next week", "priority": "low", "task": "book a dentist appointment"} | priority=low, category=personal | category |
| llama3.2:3b | constrained | 0.000 | Create a reminder for Monday 10 AM to review my colleague's pull request for the benchmark code. | {"category": "work", "due_date": "Monday 10 AM", "priority": "high", "task": "review my colleague"} | priority=medium, category=work | priority, task |
| llama3.2:3b | constrained | 0.000 | Set a task for this weekend: clean out the garage and donate old clothes. | {"category": "other", "due_date": "this weekend", "priority": "high", "task": "clean out the garage"} | priority=medium, category=personal | priority, category |
| llama3.2:3b | constrained | 0.000 | Remind me on June 20 at 3 PM to renew the software license for the office. | {"category": "work", "due_date": "June 20 at 3 PM", "priority": "high", "task": "renew the software license"} | priority=medium, category=work | priority |
| llama3.2:3b | constrained | 0.000 | Remind me to submit my AI assignment tomorrow at 8 PM and mark it high priority. | {"category": "work", "due_date": "tomorrow at 8 PM", "priority": "high", "task": "submit my AI assignment"} | priority=high, category=academic | category |
| mistral:7b | constrained | 0.000 | Need to prepare slides for the machine learning seminar by Wednesday evening. | {"category": "academic", "due_date": "Wednesday evening", "priority": "high", "task": "Prepare slides for the machine learning seminar"} | priority=medium, category=academic | priority |
| mistral:7b | constrained | 0.000 | I need to book a dentist appointment sometime next week, not urgent. | {"category": "personal", "due_date": "next week", "priority": "medium", "task": "Book a dentist appointment"} | priority=low, category=personal | priority |
| mistral:7b | constrained | 0.000 | Remind me on June 20 at 3 PM to renew the software license for the office. | {"category": "work", "due_date": "June 20 at 3 PM", "priority": "high", "task": "Renew the software license for the office"} | priority=medium, category=work | priority |
| qwen2.5:7b | constrained | 0.000 | Need to prepare slides for the machine learning seminar by Wednesday evening. | {"category": "academic", "due_date": "Wednesday evening", "priority": "high", "task": "prepare slides"} | priority=medium, category=academic | priority |

## Environment

| Item | Value |
|---|---|
| Captured | 2026-11-24T12:14:57 |
| Hardware | Mac16,7 Apple M4 Pro |
| CPU cores (physical/logical) | 14/14 |
| Memory | 24.0 GiB |
| On AC power | False |
| OS | macOS-27.2.1-arm64-arm-64bit |
| Python | 3.11.15 |
| Ollama | 0.30.11 |
| num_ctx / num_predict / seed | 4096 / 1024 / 1234 |
| Command | `run_all.py --skip-quantization` |

| Model | Family | GGUF arch | Params | Quant | Disk | Digest |
|---|---|---|---|---|---|---|
| `llama3.2:3b` | llama | llama | 3.2B | Q4_K_M | 2.02 GB | a80c4f17acd5 |
| `mistral:7b` | llama | llama | 7.2B | Q4_K_M | 4.37 GB | 6577803aa9a0 |
| `qwen2.5:7b` | qwen2 | qwen2 | 7.6B | Q4_K_M | 4.68 GB | 845dbda0ea48 |

_`GGUF arch` is the tensor layout Ollama reports, not the model family (Mistral 7B reports `llama`)._

## Limitations (read before quoting any number)

- **Small benchmark.** 30 prompts (and 10 extraction inputs). The CIs show how much
  uncertainty that implies; differences whose CI includes zero are not findings.
- **Checks are narrow.** Correctness checks verify specific answers (arithmetic,
  labels, field values, unit tests). Coverage checks only confirm key content is
  mentioned; they do not judge fluency or helpfulness. Open-ended quality is not
  scored by a human or a judge model here.
- **Constrained decoding.** In `constrained` mode Ollama forces schema-valid JSON,
  so 100% validity there is a property of the decoder, not the model.
- **Latency depends on output length.** Models that write more take longer. Compare
  speed with decode tokens/sec; total latency is reported for user-experience context.
- **Memory.** `model_resident_mb` is Ollama's own accounting (`/api/ps`) at a fixed
  `num_ctx`; it includes the KV cache, so it changes with context length.
- **One machine, one Ollama version.** Results are specific to the environment above.
- **Prompt formatting differs by model** (each model's chat template), so input token
  counts are not identical across models even for the same prompt.

## Appendix: every evaluation check

| Prompt | Category | Check | Kind | Passes when |
|---|---|---|---|---|
| prompt_01 | summarization | three_bullets | constraint | Exactly three bullet points |
| prompt_01 | summarization | key_facts | coverage | Mentions privacy, internet dependence, and hardware |
| prompt_02 | summarization | two_sentences | constraint | Exactly two sentences |
| prompt_02 | summarization | key_facts | coverage | Mentions both models and the measured metrics |
| prompt_03 | summarization | max_50_words | constraint | At most 50 words |
| prompt_03 | summarization | key_facts | coverage | Mentions privacy/locality and the capabilities |
| prompt_25 | summarization | two_paragraphs | constraint | Exactly two paragraphs |
| prompt_25 | summarization | key_facts | coverage | Mentions the size/speed benefit and the quality cost |
| prompt_04 | reasoning | answer_12pm | correctness | Final answer is 12:00 PM (noon) |
| prompt_04 | reasoning | final_answer_line | constraint | Ends with a "Final answer:" line |
| prompt_05 | reasoning | answer_87 | correctness | Final answer is 87 seconds |
| prompt_05 | reasoning | final_answer_line | constraint | Ends with a "Final answer:" line |
| prompt_06 | reasoning | answer_A_3_6 | correctness | Final answer is Model A, by 3.6 GB |
| prompt_06 | reasoning | final_answer_line | constraint | Ends with a "Final answer:" line |
| prompt_26 | reasoning | answer_3_5gb | correctness | Final answer is ~3.5 GB (3.26 GiB also accepted) |
| prompt_26 | reasoning | final_answer_line | constraint | Ends with a "Final answer:" line |
| prompt_07 | classification | gold_label | correctness | Answer is 'billing' (and no other label) |
| prompt_07 | classification | label_only | constraint | Response is only the label |
| prompt_08 | classification | gold_label | correctness | Answer is 'urgent' (and no other label) |
| prompt_08 | classification | label_only | constraint | Response is only the label |
| prompt_09 | classification | gold_label | correctness | Answer is 'negative' (and no other label) |
| prompt_09 | classification | label_only | constraint | Response is only the label |
| prompt_27 | classification | gold_label | correctness | Answer is 'poor' (and no other label) |
| prompt_27 | classification | label_only | constraint | Response is only the label |
| prompt_10 | json_extraction | json_only | constraint | Raw response is only a JSON object |
| prompt_10 | json_extraction | keys | correctness | Exactly the requested keys |
| prompt_10 | json_extraction | name | correctness | name = Ali Khan |
| prompt_10 | json_extraction | date | correctness | date = 2026-06-10 |
| prompt_10 | json_extraction | amount | correctness | amount = 1250 |
| prompt_10 | json_extraction | organization | correctness | organization = Northwind Labs |
| prompt_11 | json_extraction | json_only | constraint | Raw response is only a JSON object |
| prompt_11 | json_extraction | keys | correctness | Exactly the requested keys |
| prompt_11 | json_extraction | summary_content | coverage | Summary mentions the password-reset link |
| prompt_12 | json_extraction | json_only | constraint | Raw response is only a JSON object |
| prompt_12 | json_extraction | keys | correctness | Exactly the requested keys |
| prompt_12 | json_extraction | model | correctness | model mentions MacBook Pro / M4 Pro |
| prompt_12 | json_extraction | ram_gb | correctness | ram_gb = 24 |
| prompt_12 | json_extraction | cpu_cores | correctness | cpu_cores = 14 |
| prompt_12 | json_extraction | gpu_cores | correctness | gpu_cores = 20 |
| prompt_28 | json_extraction | json_only | constraint | Raw response is only a JSON object |
| prompt_28 | json_extraction | keys | correctness | Exactly the requested keys |
| prompt_28 | json_extraction | metric | correctness | metric mentions latency |
| prompt_28 | json_extraction | target | correctness | target contains 5 (seconds) |
| prompt_13 | coding | unit_tests | correctness | Function passes 4 unit tests (incl. empty string and mixed whitespace) |
| prompt_14 | coding | endpoint_works | correctness | GET /ping returns 200 and {"status": "ok"} via TestClient |
| prompt_15 | coding | key_concepts | coverage | Mentions a timer, iterating the stream, and the first chunk |
| prompt_29 | coding | result_correct | correctness | Executed `result` equals the true group means |
| prompt_16 | rewriting | no_slang | constraint | Removes slang ('cool', 'stuff') |
| prompt_16 | rewriting | max_60_words | constraint | Single rewrite, at most 60 words |
| prompt_16 | rewriting | meaning_kept | coverage | Keeps both ideas: data stays local, and speed |
| prompt_17 | rewriting | no_informal | constraint | Removes informal wording ('pretty', 'felt') |
| prompt_17 | rewriting | max_80_words | constraint | At most 80 words |
| prompt_17 | rewriting | meaning_kept | coverage | Keeps both ideas: speed impression and need for measurements |
| prompt_18 | rewriting | max_40_words | constraint | At most 40 words |
| prompt_18 | rewriting | ordered_steps | correctness | Steps in order: install, pull, run |
| prompt_19 | instruction_following | three_words | constraint | Exactly three words |
| prompt_19 | instruction_following | correct | correctness | Says 'Central Processing Unit' |
| prompt_20 | instruction_following | comma_list | constraint | One line, exactly three comma-separated short items |
| prompt_21 | instruction_following | three_numbered | constraint | Top-level numbered items are exactly 1..3 |
| prompt_21 | instruction_following | mentions_ollama | coverage | Mentions Ollama |
| prompt_30 | instruction_following | max_70_words | constraint | At most 70 words |
| prompt_30 | instruction_following | key_idea | coverage | Mentions self-reference / base case |
| prompt_22 | multi_step_planning | five_numbered | constraint | Top-level numbered items are exactly 1..5 |
| prompt_22 | multi_step_planning | key_content | coverage | Mentions both models being compared |
| prompt_23 | multi_step_planning | all_metrics | coverage | Covers all four requested metrics |
| prompt_24 | multi_step_planning | all_parts | coverage | Covers validation, retry, and final failure handling |
