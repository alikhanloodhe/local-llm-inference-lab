"""M3 Task 4: local quantized variants of the bf16 checkpoints (E2), and the checks run on them.

Every derived model in `configs/models.yaml` names its source (`derived_from`) and its precision.
`convert_model` runs `mlx_lm.convert` (affine quantization, group size from the registry) on the
pinned bf16 snapshot and writes `conversion.json` next to the weights: source repo and revision,
library versions, settings, duration and a SHA-256 of every output file.

Size prediction (H2.1). In a group-quantized layer, every `group_size` weights store
`group_size * bits` bits of codes plus one scale and one bias of 16 bits each, so
    bits per weight = bits + 32 / group_size          (4-bit, g64: 4 + 0.5 = 4.5)
mlx-lm quantizes every Linear and Embedding weight (2-D, input size divisible by the group size).
Everything else (norm weights, attention biases) stays in 16-bit. `predict_bytes` applies this rule
tensor by tensor to the source checkpoint's safetensors headers, so the prediction is exact up to
file headers. H2.1's simpler estimate, N * (bits + 32/g) / 8 for all N parameters, is also reported.
"""

from __future__ import annotations

import hashlib
import json
import struct
import time
from importlib.metadata import version
from pathlib import Path
from typing import Any

from lab.core.config import ROOT, ModelSpec, Registry
from lab.runtimes.mlx_runtime import resolve_model_path, weight_bytes

SCALE_BIAS_BITS = 32          # one 16-bit scale + one 16-bit bias per group
DTYPE_BYTES = {"BF16": 2, "F16": 2, "F32": 4, "U32": 4, "I64": 8}


def bits_per_weight(bits: int, group_size: int) -> float:
    return bits + SCALE_BIAS_BITS / group_size


def safetensors_header(path: Path) -> dict[str, dict[str, Any]]:
    """Tensor name -> {dtype, shape} read from the file header only (no weights loaded)."""
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
    header.pop("__metadata__", None)
    return header


def source_tensors(model_dir: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for f in sorted(model_dir.glob("*.safetensors")):
        out.update(safetensors_header(f))
    return out


def is_quantized(name: str, shape: list[int], group_size: int) -> bool:
    """mlx-lm's default rule: Linear and Embedding weights (2-D, last dim divisible by the group size)."""
    return name.endswith(".weight") and len(shape) == 2 and shape[-1] % group_size == 0


def predict_bytes(tensors: dict[str, dict[str, Any]], bits: int, group_size: int) -> dict[str, float]:
    quant_params = other_params = 0
    other_bytes = 0
    for name, t in tensors.items():
        n = 1
        for d in t["shape"]:
            n *= d
        if is_quantized(name, t["shape"], group_size):
            quant_params += n
        else:
            other_params += n
            other_bytes += n * 2          # kept in 16-bit
    exact = quant_params * bits_per_weight(bits, group_size) / 8 + other_bytes
    simple = (quant_params + other_params) * bits_per_weight(bits, group_size) / 8
    return {"exact": exact, "simple": simple, "quantized_params": quant_params, "other_params": other_params}


def output_dir(model: ModelSpec) -> Path:
    path = Path(model.path)
    return path if path.is_absolute() else ROOT / path


def sha256(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def derived_models(registry: Registry) -> list[ModelSpec]:
    return [m for m in registry.models if m.derived_from is not None]


def convert_model(model: ModelSpec, registry: Registry) -> dict[str, Any]:
    """Quantize `model.derived_from` into `model.path`. Refuses to overwrite an existing directory."""
    if model.derived_from is None or model.quant == "bf16":
        raise ValueError(f"{model.id} is not a derived quantized model")
    source = registry.get(model.derived_from)
    if source.quant != "bf16":
        raise ValueError(f"{model.id}: source {source.id} must be the bf16 checkpoint")
    src_dir = resolve_model_path(source)
    out = output_dir(model)
    if out.exists():
        raise FileExistsError(f"{out} already exists; delete it to convert again")
    out.parent.mkdir(parents=True, exist_ok=True)

    from mlx_lm import convert

    t0 = time.perf_counter()
    convert(hf_path=str(src_dir), mlx_path=str(out), quantize=True,
            q_group_size=model.quant.group_size, q_bits=model.quant.bits, q_mode="affine")
    seconds = time.perf_counter() - t0

    prediction = predict_bytes(source_tensors(src_dir), model.quant.bits, model.quant.group_size)
    record = {
        "model_id": model.id,
        "source": {"id": source.id, "repo": source.repo, "revision": source.revision},
        "settings": {"bits": model.quant.bits, "group_size": model.quant.group_size, "mode": "affine",
                     "quant_predicate": None, "dtype": "from source config"},
        "versions": {"mlx": version("mlx"), "mlx_lm": version("mlx-lm")},
        "converted_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "seconds": round(seconds, 1),
        "weight_bytes": weight_bytes(out),
        "predicted_bytes": round(prediction["exact"]),
        "files": {p.name: sha256(p) for p in sorted(out.iterdir()) if p.is_file()},
    }
    (out / "conversion.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def compare_weights(dir_a: Path, dir_b: Path) -> dict[str, Any]:
    """Tensor-by-tensor comparison of two MLX checkpoints: same names, dtypes, shapes, bytes?"""
    import mlx.core as mx
    import numpy as np

    def load(d: Path) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for f in sorted(d.glob("*.safetensors")):
            out.update(mx.load(str(f)))
        return out

    a, b = load(dir_a), load(dir_b)
    only_a, only_b = sorted(set(a) - set(b)), sorted(set(b) - set(a))
    identical, differ, dtype_diff = 0, [], []
    for k in sorted(set(a) & set(b)):
        x, y = a[k], b[k]
        if x.dtype != y.dtype or x.shape != y.shape:
            dtype_diff.append((k, f"{x.dtype}{tuple(x.shape)}", f"{y.dtype}{tuple(y.shape)}"))
            continue
        xv = np.array(x.view(mx.uint16) if x.dtype == mx.bfloat16 else x)
        yv = np.array(y.view(mx.uint16) if y.dtype == mx.bfloat16 else y)
        if np.array_equal(xv, yv):
            identical += 1
        else:
            differ.append((k, float(np.mean(xv != yv))))
    return {"identical": identical, "differ": differ, "dtype_or_shape_differ": dtype_diff,
            "only_a": only_a, "only_b": only_b}
