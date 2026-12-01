# Temperature Study: Structured Extraction

Each of 10 gold-labelled task inputs was extracted 5 times per model, temperature, and decoding mode. Runs use different fixed seeds, so variation at temperature > 0 is genuine sampling variation and the study can be replayed exactly.

_Generated automatically from `extraction_results.csv`._

## Metric definitions

- **1st-attempt valid / final valid**: raw output parses as JSON matching the schema, before / after one retry. In `constrained` mode this is guaranteed by Ollama's grammar-constrained decoding; it is only informative in `prompt_only` mode.
- **Field accuracy**: all four fields correct versus the gold answer (failed generations count as wrong). 95% CI over prompts.
- **Invented due date**: the extracted due date contains a word or number that is not in the input text.
- **Fully consistent prompts**: share of prompts for which *every* run returned the identical JSON.
- **Label-consistent prompts**: share of prompts for which every run agreed on priority and category (wording ignored).

## Results

| Model | Mode | Temp | 1st-attempt valid | Final valid | Field accuracy [95% CI] | Priority acc. | Category acc. | Invented due date | Fully consistent | Label-consistent | Unique outputs / prompt |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `llama3.2:3b` | constrained | 0.0 | 100.0% | 100.0% | 40.0% [10.0%–70.0%] | 60.0% | 70.0% | 0.0% | 100.0% | 100.0% | 1.00 |
| `llama3.2:3b` | constrained | 0.7 | 100.0% | 100.0% | 28.0% [8.0%–50.0%] | 60.0% | 66.0% | 0.0% | 0.0% | 60.0% | 2.60 |
| `llama3.2:3b` | prompt_only | 0.0 | 0.0% | 0.0% | 0.0% [0.0%–0.0%] | 0.0% | 0.0% | n/a | 0.0% | 0.0% | 0.00 |
| `llama3.2:3b` | prompt_only | 0.7 | 0.0% | 0.0% | 0.0% [0.0%–0.0%] | 0.0% | 0.0% | n/a | 0.0% | 0.0% | 0.00 |
| `mistral:7b` | constrained | 0.0 | 100.0% | 100.0% | 70.0% [40.0%–100.0%] | 70.0% | 100.0% | 0.0% | 100.0% | 100.0% | 1.00 |
| `mistral:7b` | constrained | 0.7 | 100.0% | 100.0% | 66.0% [36.0%–90.0%] | 66.0% | 100.0% | 0.0% | 40.0% | 90.0% | 2.00 |
| `mistral:7b` | prompt_only | 0.0 | 100.0% | 100.0% | 70.0% [40.0%–100.0%] | 70.0% | 100.0% | 0.0% | 100.0% | 100.0% | 1.00 |
| `mistral:7b` | prompt_only | 0.7 | 96.0% | 100.0% | 64.0% [34.0%–90.0%] | 64.0% | 100.0% | 0.0% | 20.0% | 90.0% | 2.10 |
| `qwen2.5:7b` | constrained | 0.0 | 100.0% | 100.0% | 90.0% [70.0%–100.0%] | 90.0% | 100.0% | 0.0% | 100.0% | 100.0% | 1.00 |
| `qwen2.5:7b` | constrained | 0.7 | 100.0% | 100.0% | 90.0% [70.0%–100.0%] | 90.0% | 100.0% | 0.0% | 90.0% | 100.0% | 1.10 |
| `qwen2.5:7b` | prompt_only | 0.0 | 100.0% | 100.0% | 90.0% [70.0%–100.0%] | 90.0% | 100.0% | 0.0% | 100.0% | 100.0% | 1.00 |
| `qwen2.5:7b` | prompt_only | 0.7 | 100.0% | 100.0% | 90.0% [70.0%–100.0%] | 90.0% | 100.0% | 0.0% | 90.0% | 100.0% | 1.10 |

## Examples of run-to-run variation

### `llama3.2:3b` — task_03 (temperature 0.7, constrained)

Input: I need to book a dentist appointment sometime next week, not urgent.  
Gold: priority=low, category=personal  
Label changed between runs: **yes**

- `{"category": "other", "due_date": "next week", "priority": "low", "task": "book a dentist appointment"}`
- `{"category": "other", "due_date": "unspecified", "priority": "low", "task": "book a dentist appointment"}`
- `{"category": "other", "due_date": "sometime next week", "priority": "low", "task": "book a dentist appointment"}`
- `{"category": "personal", "due_date": "sometime next week", "priority": "low", "task": "book a dentist appointment"}`

### `llama3.2:3b` — task_04 (temperature 0.7, constrained)

Input: Please remind me tonight at 9 to pay the electricity bill. This is important.  
Gold: priority=high, category=personal  
Label changed between runs: **yes**

- `{"category": "personal", "due_date": "tonight at 9", "priority": "high", "task": "pay the electricity bill"}`
- `{"category": "personal", "due_date": "tonight", "priority": "high", "task": "pay the electricity bill"}`
- `{"category": "work", "due_date": "tonight at 9", "priority": "high", "task": "pay the electricity bill"}`
- `{"category": "other", "due_date": "tonight", "priority": "high", "task": "pay the electricity bill"}`

### `llama3.2:3b` — task_09 (temperature 0.7, constrained)

Input: Need to prepare slides for the machine learning seminar by Wednesday evening.  
Gold: priority=medium, category=academic  
Label changed between runs: **yes**

- `{"category": "academic", "due_date": "Wednesday evening", "priority": "high", "task": "prepare slides"}`
- `{"category": "work", "due_date": "Wednesday evening", "priority": "high", "task": "prepare slides"}`

### `llama3.2:3b` — task_10 (temperature 0.7, constrained)

Input: Set a task for this weekend: clean out the garage and donate old clothes.  
Gold: priority=medium, category=personal  
Label changed between runs: **yes**

- `{"category": "personal", "due_date": "this weekend", "priority": "high", "task": "clean out the garage"}`
- `{"category": "other", "due_date": "this weekend", "priority": "high", "task": "clean out the garage"}`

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
