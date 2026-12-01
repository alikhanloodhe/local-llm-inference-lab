# Results Index

Run captured 2026-11-24T12:14:57 on Mac16,7 Apple M4 Pro, Ollama 0.30.11. Raw data for every number is in the CSV files next to each report, and `environment.json` records model digests and generation settings.

- [Model comparison](comparison/report.md): speed, memory, check-based quality and structured extraction with 95% CIs and paired comparisons.
- [Temperature study](temperature/report.md): validity, accuracy, invented due dates and run-to-run consistency at temperature 0 vs 0.7.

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
