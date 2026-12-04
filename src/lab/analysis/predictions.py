"""First-principles predictions (docs/DESIGN.md §2, §11.1). Computed by code, before a run.

Inputs: a model's config.json (`arch`), the byte size of every tensor in its safetensors files,
and the hardware constants measured in E0. Nothing here is fitted to the run being predicted.

Decode (one token at a time) is matrix x vector work: every weight is read once per token and used
for ~2 FLOPs, so the memory system, not the ALUs, sets the speed:
    t_token = overhead + bytes_read_per_token / bandwidth
Prefill (all prompt tokens at once) is matrix x matrix work: each weight read is reused across
the L prompt tokens, so the ALUs set the speed:
    prefill tok/s <= matmul_FLOPS / FLOPs_per_token
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from lab.core.config import ROOT

KV_DTYPE_BYTES = 2      # the activation dtype: float16 (mlx-community scales) or bf16 (bf16 and local conversions)


@dataclass(frozen=True)
class ModelFacts:
    model_id: str
    arch: dict[str, Any]              # config.json subset incl. head_dim
    tensor_bytes: dict[str, int]      # tensor name -> bytes on disk


def read_tensor_bytes(model_dir: Path) -> dict[str, int]:
    """Exact per-tensor byte sizes from safetensors headers (8-byte length + JSON), no weights read."""

    out: dict[str, int] = {}
    for path in sorted(model_dir.glob("*.safetensors")):
        with path.open("rb") as f:
            (n,) = struct.unpack("<Q", f.read(8))
            header = json.loads(f.read(n))
        header.pop("__metadata__", None)
        out.update({k: v["data_offsets"][1] - v["data_offsets"][0] for k, v in header.items()})
    return out


def load_constants(path: Path | None = None) -> dict[str, Any]:
    path = path or ROOT / "results" / "hardware_constants.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run `lab calibrate` (E0) first")
    return json.loads(path.read_text())["constants"]


# --- architecture arithmetic ---------------------------------------------------------------------

def param_counts(arch: dict[str, Any]) -> dict[str, int]:
    """Qwen2 parameter count from config.json. Checked against the published sizes in tests."""

    h, n_layers, inter, vocab = arch["hidden_size"], arch["num_hidden_layers"], arch["intermediate_size"], arch["vocab_size"]
    q_dim = arch["num_attention_heads"] * arch["head_dim"]
    kv_dim = arch["num_key_value_heads"] * arch["head_dim"]
    attn = (h * q_dim + q_dim) + 2 * (h * kv_dim + kv_dim) + q_dim * h     # q,k,v have biases; o does not
    mlp = 3 * h * inter                                                     # gate, up, down
    per_layer = attn + mlp + 2 * h                                          # + two RMSNorms
    non_embedding = n_layers * per_layer + h                                # + final norm
    embedding = vocab * h
    lm_head = 0 if arch.get("tie_word_embeddings") else vocab * h
    return {"non_embedding": non_embedding, "embedding": embedding, "lm_head": lm_head,
            "total": non_embedding + embedding + lm_head}


def kv_bytes_per_token(arch: dict[str, Any], dtype_bytes: int = KV_DTYPE_BYTES) -> int:
    # K and V, for every layer, for every KV head (GQA: fewer KV heads than query heads).
    return 2 * arch["num_hidden_layers"] * arch["num_key_value_heads"] * arch["head_dim"] * dtype_bytes


def weight_bytes(facts: ModelFacts) -> int:
    return sum(facts.tensor_bytes.values())


def embedding_bytes(facts: ModelFacts) -> int:
    return sum(v for k, v in facts.tensor_bytes.items() if "embed_tokens" in k)


def decode_bytes_per_token(facts: ModelFacts, context_tokens: float) -> dict[str, float]:
    """Bytes one decode step must read from memory.

    Untied embeddings: the input table is only indexed (one row), so it is excluded.
    Tied embeddings: the same table is the LM head, a full vocab x hidden matvec, so it is included.
    """

    weights = weight_bytes(facts)
    if not facts.arch.get("tie_word_embeddings"):
        weights -= embedding_bytes(facts)
    kv = kv_bytes_per_token(facts.arch) * context_tokens
    return {"weights": weights, "kv": kv, "total": weights + kv}


def prefill_flops_per_token(arch: dict[str, Any], prompt_tokens: int) -> float:
    """2 FLOPs per weight per token, plus attention scores and weighted sum over the causal prefix
    (average prefix L/2). The LM head runs once per prompt in mlx-lm, so it is not per-token."""

    linear = 2 * param_counts(arch)["non_embedding"]
    attention = 4 * arch["num_hidden_layers"] * arch["num_attention_heads"] * arch["head_dim"] * prompt_tokens / 2
    return linear + attention


# --- predictions ---------------------------------------------------------------------------------

def predict(facts: ModelFacts, constants: dict[str, Any], prompt_tokens: int, output_tokens: int) -> dict[str, Any]:
    bw = constants["bandwidth_gbs"] * 1e9
    overhead_s = constants["per_token_overhead_ms"] / 1e3
    mean_context = prompt_tokens + output_tokens / 2
    dbytes = decode_bytes_per_token(facts, mean_context)
    ceiling = bw / dbytes["total"]
    adjusted = 1 / (overhead_s + dbytes["total"] / bw)
    flops = prefill_flops_per_token(facts.arch, prompt_tokens)
    prefill_ceiling = constants["matmul_tflops_bf16"] * 1e12 / flops
    kv_peak = kv_bytes_per_token(facts.arch) * (prompt_tokens + output_tokens)
    params = param_counts(facts.arch)
    return {
        "model_id": facts.model_id,
        "quant_bits": (facts.arch.get("quantization") or {}).get("bits", 16),
        "inputs": {"prompt_tokens": prompt_tokens, "output_tokens": output_tokens, "mean_decode_context": mean_context,
                   "bandwidth_gbs": constants["bandwidth_gbs"], "per_token_overhead_ms": constants["per_token_overhead_ms"],
                   "matmul_tflops_bf16": constants["matmul_tflops_bf16"]},
        "params": params,
        "weight_bytes": weight_bytes(facts),
        "kv_bytes_per_token": kv_bytes_per_token(facts.arch),
        "decode": {"bytes_per_token": dbytes, "ceiling_tps": ceiling, "overhead_adjusted_tps": adjusted,
                   "overhead_share": overhead_s / (overhead_s + dbytes["total"] / bw)},
        "prefill": {"flops_per_token": flops, "ceiling_tps": prefill_ceiling,
                    "ceiling_ratio_to_decode": prefill_ceiling / adjusted},
        "memory": {"weights": weight_bytes(facts), "kv_at_end": kv_peak,
                   "weights_plus_kv": weight_bytes(facts) + kv_peak},
    }
