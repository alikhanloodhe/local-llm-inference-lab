"""The runtime interface (docs/DESIGN.md §5.2) and the records it produces.

A runtime measures its own timings, because only the runtime sees token boundaries. All times
are seconds from `t_request` (the moment `generate` was called), on `time.perf_counter`.

Metric definitions (DESIGN.md §5.4):
- TTFT = t_first_token. It includes chat templating, tokenization, the whole prefill and the
  first sampling step. On short prompts it measures overhead rather than prefill (pilot lesson).
- prefill_tps = prompt_tokens / TTFT. A lower bound on true prefill speed, for the same reason.
- decode_tps = (output_tokens - 1) / (t_last_token - t_first_token). The first token is excluded
  because its cost is part of TTFT; the remaining N-1 tokens are pure decode steps.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

from lab.core.config import GenerationConfig, ModelSpec

if TYPE_CHECKING:
    from lab.analysis.predictions import ModelFacts


@dataclass(frozen=True)
class GenerationRequest:
    prompt_id: str
    user_text: str
    generation: GenerationConfig
    seed: int
    json_schema: dict | None = None      # E10: constrain decoding to this schema (resolved per item)


@dataclass
class LoadInfo:
    model_id: str
    load_time_s: float
    weight_bytes: int                 # on-disk size of the weight files
    resident_bytes: int | None        # runtime-reported active memory after load
    resolved_revision: str | None
    architecture: dict[str, Any] = field(default_factory=dict)   # subset of config.json


@dataclass
class GenerationResult:
    text: str
    rendered_prompt: str              # after the chat template: what the model actually saw
    prompt_tokens: int
    output_tokens: int                # generated tokens, including a final EOS if one was produced
    finish_reason: str                # "stop" (EOS) or "length" (hit max_tokens)
    t_first_token: float
    t_last_token: float
    peak_memory_bytes: int | None
    # Peak includes the prefill transient: mlx-lm evaluates the whole prefill graph at once, so all
    # layers' activations coexist (~0.8 MB per prompt token for 0.5B, found in M1).
    active_memory_bytes: int | None = None   # resident at the last token: weights + KV + small buffers
    rss_bytes: int | None = None      # process RSS; Metal buffers are not fully counted in it on macOS
    runtime_reported: dict[str, Any] = field(default_factory=dict)   # the runtime's own numbers, for cross-checking
    # Generated token ids, including a final EOS (M4): needed to recompute the model's probabilities
    # for exactly these tokens. Re-tokenizing `text` does not always give the same ids.
    output_token_ids: list[int] | None = None
    # M5 (E5, H5.6): prompt tokens taken from a reused KV cache (not prefilled again); 0 without a prompt cache.
    cached_prompt_tokens: int = 0

    @property
    def ttft_s(self) -> float:
        return self.t_first_token

    @property
    def prefill_tps(self) -> float:
        return self.prompt_tokens / self.t_first_token if self.t_first_token > 0 else float("nan")

    @property
    def decode_tps(self) -> float | None:
        span = self.t_last_token - self.t_first_token
        if self.output_tokens < 2 or span <= 0:
            return None
        return (self.output_tokens - 1) / span

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out.update(ttft_s=self.ttft_s, prefill_tps=self.prefill_tps, decode_tps=self.decode_tps)
        return out


class Runtime(Protocol):
    name: str
    capabilities: frozenset[str]      # subset of {"logprobs", "prompt_cache", "kv_quant", "concurrent"}

    def facts(self, model: ModelSpec) -> "ModelFacts": ...   # arch + tensor sizes, for predictions
    def load(self, model: ModelSpec) -> LoadInfo: ...
    def generate(self, req: GenerationRequest) -> GenerationResult: ...
    def unload(self) -> None: ...
    def environment(self) -> dict[str, Any]: ...


def get_runtime(name: str) -> Runtime:
    if name == "mlx":
        from lab.runtimes.mlx_runtime import MLXRuntime

        return MLXRuntime()
    if name == "fake":
        from lab.runtimes.fake import FakeRuntime

        return FakeRuntime()
    raise ValueError(f"runtime {name!r} is not implemented (E9, the only use of Ollama, was removed)")
