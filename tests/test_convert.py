"""M3 Task 4: local conversion. Size prediction, safetensors header parsing and registry rules (offline)."""

from __future__ import annotations

import json
import struct

import pytest
from pydantic import ValidationError

from lab.core.config import ROOT, ModelSpec, Registry
from lab.core.convert import (bits_per_weight, convert_model, derived_models, is_quantized, output_dir,
                              predict_bytes, safetensors_header)
from lab.runtimes.mlx_runtime import ModelNotDownloaded, resolve_model_path

SHA = "a" * 40


def test_bits_per_weight_includes_scale_and_bias():
    assert bits_per_weight(4, 64) == 4.5          # 64*4 code bits + 16 + 16 = 288 bits / 64 weights
    assert bits_per_weight(8, 64) == 8.5
    assert bits_per_weight(3, 64) == 3.5
    assert bits_per_weight(4, 32) == 5.0          # smaller groups cost more


def _write_safetensors(path, tensors):
    header = json.dumps({"__metadata__": {"format": "pt"}, **tensors}).encode()
    path.write_bytes(struct.pack("<Q", len(header)) + header)


def test_safetensors_header_reads_shapes_without_weights(tmp_path):
    f = tmp_path / "model.safetensors"
    _write_safetensors(f, {"a.weight": {"dtype": "BF16", "shape": [4, 128], "data_offsets": [0, 1024]}})
    assert safetensors_header(f) == {"a.weight": {"dtype": "BF16", "shape": [4, 128], "data_offsets": [0, 1024]}}


def test_quantized_tensors_follow_mlx_lm_default_rule():
    assert is_quantized("model.layers.0.mlp.up_proj.weight", [18944, 3584], 64)
    assert is_quantized("model.embed_tokens.weight", [152064, 3584], 64)
    assert not is_quantized("model.layers.0.input_layernorm.weight", [3584], 64)      # 1-D: kept
    assert not is_quantized("model.layers.0.self_attn.q_proj.bias", [3584], 64)
    assert not is_quantized("odd.weight", [10, 100], 64)                              # 100 % 64 != 0


def test_predict_bytes_counts_quantized_and_16bit_tensors_separately():
    tensors = {"lin.weight": {"shape": [128, 640]},     # 81,920 params, quantized
               "norm.weight": {"shape": [640]}}         # 640 params, stays 16-bit
    p = predict_bytes(tensors, bits=4, group_size=64)
    assert p["quantized_params"] == 81920 and p["other_params"] == 640
    assert p["exact"] == 81920 * 4.5 / 8 + 640 * 2      # 46,080 + 1,280
    assert p["simple"] == (81920 + 640) * 4.5 / 8


def test_derived_model_needs_a_local_path():
    with pytest.raises(ValidationError, match="local `path`"):
        ModelSpec(id="x", repo="r/x", revision=SHA, derived_from="src", quant={"bits": 4})


def _registry(tmp_path):
    return Registry(family="t", models=[
        ModelSpec(id="src-bf16", repo="r/src", revision=SHA),
        ModelSpec(id="src-q4", repo="r/q4", revision=SHA, quant={"bits": 4}),
        ModelSpec(id="d-q4", path=str(tmp_path / "d4"), derived_from="src-bf16", quant={"bits": 4}),
        ModelSpec(id="bad-q4", path=str(tmp_path / "bad"), derived_from="src-q4", quant={"bits": 4}),
    ])


def test_derived_models_and_relative_paths(tmp_path):
    reg = _registry(tmp_path)
    assert [m.id for m in derived_models(reg)] == ["d-q4", "bad-q4"]
    rel = ModelSpec(id="r", path="models/qwen2.5-7b-q4", derived_from="src-bf16", quant={"bits": 4})
    assert output_dir(rel) == ROOT / "models" / "qwen2.5-7b-q4"            # repo root, not the cwd
    with pytest.raises(ModelNotDownloaded, match="lab convert r"):
        resolve_model_path(rel.model_copy(update={"path": "models/does-not-exist"}))


def test_convert_refuses_quantized_sources_and_existing_outputs(tmp_path):
    reg = _registry(tmp_path)
    with pytest.raises(ValueError, match="must be the bf16"):
        convert_model(reg.get("bad-q4"), reg)
    with pytest.raises(ValueError, match="not a derived"):
        convert_model(reg.get("src-bf16"), reg)
