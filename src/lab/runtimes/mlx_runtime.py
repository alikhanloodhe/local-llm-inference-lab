"""MLX-LM runtime (checked against mlx-lm 0.32.2).

Notes on the pinned version, verified by reading its source in M0:
- `stream_generate` yields one response per token. We timestamp each yield ourselves, because
  mlx-lm's own `generation_tps` divides N tokens by the time of N-1 decode steps (it restarts
  its clock after the first token but still counts it). Its numbers are kept in
  `runtime_reported` for cross-checking only.
- `make_sampler(temp=0)` returns arg-max (greedy). `top_p` is applied only when 0 < p < 1.
  The sampler filters top-p on the *untempered* log-probs and divides by temperature afterwards;
  this matters for H4.3 and is re-checked in M4. Order in 0.32.2 (`make_sampler`): top-p, min-p, top-k on the
  log-probs, then `categorical(logprobs / T)`. top-p keeps every token whose higher-ranked tokens hold < p of the mass.
- `stream_generate` does not yield the EOS token as text, but its final response carries it in `.token`, and
  `generation_tokens` counts it.
- Loading never downloads: weights must already be in the Hugging Face cache at the pinned revision.
- KV cache (M5, read in mlx-lm 0.32.2): the prompt is prefilled in chunks of 2,048 tokens (`prefill_step_size`).
  With `kv_bits`, the cache is converted to a QuantizedKVCache after any chunk that leaves it at least
  `quantized_kv_start` tokens long. Attention over a quantized cache runs as two `quantized_matmul` calls that write
  the full (queries x keys) score table, instead of the fused `mx.fast.scaled_dot_product_attention` kernel.
  Caches grow in steps of 256 tokens.
"""

from __future__ import annotations

import gc
import json
import time
from importlib.metadata import version
from pathlib import Path
from typing import Any

import psutil

from lab.core.config import ModelSpec
from lab.runtimes.base import GenerationRequest, GenerationResult, LoadInfo

ARCH_KEYS = ("model_type", "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "hidden_size",
             "intermediate_size", "vocab_size", "tie_word_embeddings", "max_position_embeddings", "quantization")


class ModelNotDownloaded(RuntimeError):
    pass


def resolve_model_path(model: ModelSpec) -> Path:
    """Local directory of the model's weights, without touching the network."""

    if model.path is not None:
        from lab.core.config import ROOT

        path = Path(model.path)
        path = path if path.is_absolute() else ROOT / path
        if not path.is_dir():
            hint = f"; create it with `lab convert {model.id}`" if model.derived_from else ""
            raise ModelNotDownloaded(f"{model.id}: local path {path} does not exist{hint}")
        return path
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        return Path(snapshot_download(model.repo, revision=model.revision, local_files_only=True))
    except LocalEntryNotFoundError as exc:
        raise ModelNotDownloaded(
            f"{model.id} ({model.repo}@{model.revision[:10]}) is not downloaded. "
            f"Download it with `lab models download {model.id}`."
        ) from exc


def read_architecture(model_dir: Path) -> dict[str, Any]:
    cfg = json.loads((model_dir / "config.json").read_text())
    arch = {k: cfg[k] for k in ARCH_KEYS if k in cfg}
    arch["head_dim"] = cfg.get("head_dim") or cfg["hidden_size"] // cfg["num_attention_heads"]
    return arch


def weight_bytes(model_dir: Path) -> int:
    return sum(p.stat().st_size for p in model_dir.glob("*.safetensors"))


class MLXRuntime:
    name = "mlx"
    capabilities = frozenset({"logprobs", "prompt_cache", "kv_quant"})

    def __init__(self) -> None:
        import mlx.core as mx  # imported here so the rest of the lab works without MLX

        self.mx = mx
        self.model = None
        self.tokenizer = None
        self.spec: ModelSpec | None = None
        self._prefix: tuple[list, list[int]] | None = None    # (KV cache, the token ids it holds): prompt_cache reuse

    def facts(self, model: ModelSpec):
        """Architecture and exact tensor sizes, read from files only (no weights loaded)."""
        from lab.analysis.predictions import ModelFacts, read_tensor_bytes

        model_dir = resolve_model_path(model)
        return ModelFacts(model.id, read_architecture(model_dir), read_tensor_bytes(model_dir))

    def _ignore_eos_processor(self):
        eos = sorted(self.tokenizer.eos_token_ids)
        mask = None

        def processor(tokens, logits):
            nonlocal mask
            if mask is None or mask.shape[-1] != logits.shape[-1]:
                mask = self.mx.zeros((logits.shape[-1],), dtype=logits.dtype)
                mask[self.mx.array(eos)] = -float("inf")
            return logits + mask

        return processor

    def load(self, model: ModelSpec) -> LoadInfo:
        from mlx_lm import load

        self.unload()
        model_dir = resolve_model_path(model)
        t0 = time.perf_counter()
        self.model, self.tokenizer = load(str(model_dir))   # lazy=False: weights are evaluated here
        self.mx.synchronize()
        load_time = time.perf_counter() - t0
        self.spec = model
        return LoadInfo(
            model_id=model.id,
            load_time_s=load_time,
            weight_bytes=weight_bytes(model_dir),
            resident_bytes=self.mx.get_active_memory(),
            resolved_revision=model.revision if model.repo else None,
            architecture=read_architecture(model_dir),
        )

    def render(self, user_text: str, system_prompt: str) -> str:
        messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_text}]
        return self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)

    def generate(self, req: GenerationRequest) -> GenerationResult:
        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_sampler

        if self.model is None:
            raise RuntimeError("generate() called before load()")
        g = req.generation
        sampler = make_sampler(temp=g.temperature, top_p=g.top_p, top_k=g.top_k, min_p=g.min_p)
        self.mx.random.seed(req.seed)
        self.mx.reset_peak_memory()

        t0 = time.perf_counter()
        rendered = self.render(req.user_text, g.system_prompt)
        # The template already contains the special tokens, so none are added here.
        prompt_ids = self.tokenizer.encode(rendered, add_special_tokens=False)
        pieces: list[str] = []
        token_ids: list[int] = []
        t_first = t_last = None
        last = None
        active_end = None
        processors = [self._ignore_eos_processor()] if g.ignore_eos else []
        if req.json_schema is not None:                    # E10: constrained decoding (runtimes/constrained.py)
            from lab.runtimes.constrained import JsonConstraint, ll_tokenizer_for

            processors.append(JsonConstraint(ll_tokenizer_for(self.tokenizer, self.model.args.vocab_size),
                                             req.json_schema))
        processors = processors or None
        kv = {}
        if g.kv_bits is not None:
            kv = {"kv_bits": g.kv_bits, "kv_group_size": g.kv_group_size, "quantized_kv_start": g.quantized_kv_start}
        feed, cached = prompt_ids, 0
        if g.prompt_cache:
            cache, feed, cached = self._reuse_prefix(prompt_ids)
            kv["prompt_cache"] = cache
        for resp in stream_generate(self.model, self.tokenizer, feed, max_tokens=g.max_tokens, sampler=sampler,
                                    logits_processors=processors, **kv):
            now = time.perf_counter() - t0
            if t_first is None:
                t_first = now
            t_last = now
            pieces.append(resp.text)
            token_ids.append(int(resp.token))   # the last response carries the EOS token on a stop
            last = resp
            if resp.finish_reason is not None:
                # Resident memory while the KV cache is still alive and the prefill transient is gone.
                active_end = self.mx.get_active_memory()
        assert last is not None and t_first is not None and t_last is not None
        if g.prompt_cache:
            held = kv["prompt_cache"][0].offset             # tokens fed through the model (the last sample is not)
            self._prefix = (kv["prompt_cache"], (prompt_ids + token_ids)[:held])
        return GenerationResult(
            text="".join(pieces),
            rendered_prompt=rendered,
            prompt_tokens=len(prompt_ids),
            output_tokens=last.generation_tokens,
            finish_reason=last.finish_reason,
            t_first_token=t_first,
            t_last_token=t_last,
            peak_memory_bytes=self.mx.get_peak_memory(),
            active_memory_bytes=active_end,
            rss_bytes=psutil.Process().memory_info().rss,
            runtime_reported={"prompt_tps": last.prompt_tps, "generation_tps": last.generation_tps,
                              "peak_memory_gb": last.peak_memory},
            output_token_ids=token_ids,
            cached_prompt_tokens=cached,
        )

    def _reuse_prefix(self, prompt_ids: list[int]):
        """(cache, tokens to prefill, tokens reused). Keeps the longest common token prefix of the held cache and
        this prompt, trims the rest, and leaves at least one prompt token to feed (the model must produce logits)."""
        from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache

        if self._prefix is None:
            return make_prompt_cache(self.model), prompt_ids, 0
        cache, held = self._prefix
        n = 0
        for a, b in zip(held, prompt_ids):
            if a != b:
                break
            n += 1
        n = min(n, len(prompt_ids) - 1)
        trim_prompt_cache(cache, len(held) - n)
        self._prefix = None
        return cache, prompt_ids[n:], n

    def reset_prompt_cache(self) -> None:
        self._prefix = None

    def unload(self) -> None:
        self.model = self.tokenizer = self.spec = None
        self._prefix = None
        gc.collect()
        self.mx.clear_cache()

    def environment(self) -> dict[str, Any]:
        return {"runtime": "mlx", "runtime_version": version("mlx-lm"), "mlx_version": version("mlx"),
                "device": self.mx.device_info()}
