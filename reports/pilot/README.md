# Pilot study (November 2026)

Prior work that motivated this lab. It was produced by the earlier Ollama-based benchmark
([Local-LLM-Analysis](https://github.com/alikhanloodhe/Local-LLM-Analysis), archived),
run `20261124-121457` on the same M4 Pro.

Models: `llama3.2:3b`, `mistral:7b`, `qwen2.5:7b` (Ollama, Q4_K_M).

**Carried forward** (see docs/DESIGN.md §13):
- Decode speed was 80–99% of the memory-bandwidth ceiling (273 GB/s ÷ weight bytes).
- Greedy decoding (T=0) was perfectly reproducible; at T=0.7 Qwen-7B stayed 90% consistent and Llama-3B 0%.
- Constrained JSON decoding fixed syntax but not accuracy.

**Known caveats:** run on battery power; TTFT on ~50-token prompts measures overhead, not
prefill; one over-strict regex check (prompt_26) and strict-only JSON parsing understate
some scores. These are treated as lessons, not results.
