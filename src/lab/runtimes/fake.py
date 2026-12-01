"""A deterministic runtime for offline tests: no model, no GPU, no sleeping.

Its timings follow the same physics the real runtime is expected to show, with round numbers so
tests can check the metric arithmetic exactly:
- TTFT = overhead + prompt_tokens / prefill_rate
- each further token takes 1 / decode_rate seconds
"""

from __future__ import annotations

import hashlib
from typing import Any

from lab.core.config import ModelSpec
from lab.runtimes.base import GenerationRequest, GenerationResult, LoadInfo


class FakeRuntime:
    name = "fake"
    capabilities = frozenset()

    def __init__(self, decode_rate: float = 100.0, prefill_rate: float = 1000.0, overhead_s: float = 0.02) -> None:
        self.decode_rate = decode_rate
        self.prefill_rate = prefill_rate
        self.overhead_s = overhead_s
        self.model: ModelSpec | None = None
        self.calls: list[GenerationRequest] = []

    def load(self, model: ModelSpec) -> LoadInfo:
        self.model = model
        return LoadInfo(model_id=model.id, load_time_s=0.5, weight_bytes=1_000_000, resident_bytes=1_000_000,
                        resolved_revision=model.revision, architecture={"num_hidden_layers": 2})

    def generate(self, req: GenerationRequest) -> GenerationResult:
        if self.model is None:
            raise RuntimeError("generate() called before load()")
        self.calls.append(req)
        rendered = f"<system>{req.generation.system_prompt}</system><user>{req.user_text}</user><assistant>"
        prompt_tokens = len(rendered.split())
        # Output depends on (model, prompt) only, so greedy runs are reproducible, like the real thing.
        digest = hashlib.sha256(f"{self.model.id}|{req.user_text}".encode()).hexdigest()
        output_tokens = min(req.generation.max_tokens, 10 + int(digest[:2], 16) % 20)
        text = " ".join(digest[i : i + 4] for i in range(0, 4 * output_tokens, 4))[: 5 * output_tokens]
        t_first = self.overhead_s + prompt_tokens / self.prefill_rate
        t_last = t_first + (output_tokens - 1) / self.decode_rate
        return GenerationResult(
            text=text, rendered_prompt=rendered, prompt_tokens=prompt_tokens, output_tokens=output_tokens,
            finish_reason="length" if output_tokens == req.generation.max_tokens else "stop",
            t_first_token=t_first, t_last_token=t_last, peak_memory_bytes=2_000_000,
        )

    def unload(self) -> None:
        self.model = None

    def environment(self) -> dict[str, Any]:
        return {"runtime": "fake", "runtime_version": "0"}
