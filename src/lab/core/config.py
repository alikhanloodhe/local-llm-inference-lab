"""Configuration schema: the model registry and experiment configs (docs/DESIGN.md §5.3).

An experiment config is runtime-independent YAML. It names models by registry id, so the
repo and revision come from one place (`configs/models.yaml`). The config hash covers the
fully resolved config: two runs with the same hash ran the same models, settings and prompts.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

ROOT = Path(__file__).resolve().parents[3]
MODELS_YAML = ROOT / "configs" / "models.yaml"


class _Strict(BaseModel):
    # Unknown keys are errors: a typo such as `temprature:` must not silently fall back to a default.
    model_config = ConfigDict(extra="forbid", frozen=True)


class QuantSpec(_Strict):
    bits: int
    group_size: int = 64


class ModelSpec(_Strict):
    """One model: a Hugging Face repo pinned to a commit, or a local directory (converted in M3)."""

    id: str
    repo: str | None = None
    revision: str | None = None
    path: str | None = None           # relative paths are relative to the repo root
    derived_from: str | None = None   # registry id of the bf16 checkpoint this was converted from (M3)
    params_b: float | None = None
    quant: QuantSpec | Literal["bf16"] = "bf16"
    stage: str | None = None

    @model_validator(mode="after")
    def _one_source(self) -> "ModelSpec":
        if (self.repo is None) == (self.path is None):
            raise ValueError(f"model {self.id!r}: give exactly one of `repo` or `path`")
        if self.repo is not None and (self.revision is None or len(self.revision) != 40):
            raise ValueError(f"model {self.id!r}: `revision` must be a full 40-character commit SHA")
        if self.derived_from is not None and self.path is None:
            raise ValueError(f"model {self.id!r}: a derived model needs a local `path`")
        return self

    @property
    def quant_label(self) -> str:
        return "bf16" if self.quant == "bf16" else f"q{self.quant.bits}g{self.quant.group_size}"


class Registry(_Strict):
    family: str
    models: list[ModelSpec]

    def get(self, model_id: str) -> ModelSpec:
        for model in self.models:
            if model.id == model_id:
                return model
        known = ", ".join(m.id for m in self.models)
        raise KeyError(f"unknown model id {model_id!r}; known: {known}")


def load_registry(path: Path = MODELS_YAML) -> Registry:
    return Registry.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


class GenerationConfig(_Strict):
    """Held fixed across every model in an experiment (methodology rule 1)."""

    temperature: float = 0.0
    top_p: float = 1.0          # 1.0 = off
    top_k: int = 0              # 0 = off
    min_p: float = 0.0
    max_tokens: int = 256
    seed: int = 1234
    system_prompt: str = "You are a helpful assistant."
    # Timing benchmarks mask EOS so every request decodes exactly max_tokens (fixed output length).
    ignore_eos: bool = False
    # E10 (M4 Task 4). condition: a label recorded with each generation. prompt_template: rebuilds the user text
    # from the item's question ("{question}"; math items only). json_schema: constrain decoding to this JSON schema
    # (a dict), or "item" for the schema derived from the item's extraction spec; None = no constraint.
    condition: str | None = None
    prompt_template: str | None = None
    json_schema: dict[str, Any] | Literal["item"] | None = None
    # M5 (E5, E6). kv_bits: quantize the KV cache to 8 or 4 bits (None = the model's dtype, bf16). quantized_kv_start:
    # cache length at which quantization begins. mlx-lm's default is 5,000, which would leave every prompt shorter
    # than that unquantized, so we use 0. mlx-lm still runs the first prefill chunk (2,048 tokens) with a bf16 cache
    # and quantizes after it. prompt_cache: reuse the KV cache of the previous request for the longest shared token
    # prefix (E5, H5.6); the runtime trims the rest and prefills only the new tokens.
    kv_bits: Literal[4, 8] | None = None
    kv_group_size: int = 64
    quantized_kv_start: int = Field(0, ge=0)
    prompt_cache: bool = False

    @model_validator(mode="after")
    def _cache_options(self) -> "GenerationConfig":
        if self.prompt_cache and self.kv_bits is not None:
            raise ValueError("prompt_cache with kv_bits is not supported (the quantized cache is not reused)")
        return self


class BenchmarkConfig(_Strict):
    warmup_runs: int = Field(1, ge=0)
    repetitions: int = Field(3, ge=1)
    # sequential: one block per model holding every repetition (smoke tests).
    # randomized_blocks: one block per (model, repetition), model order shuffled per repetition (rule 3).
    order: Literal["sequential", "randomized_blocks"] = "sequential"
    order_seed: int = 0
    cooldown_s: float = Field(0.0, ge=0)
    # Sampling seed of each generation. per_prompt: derived from (config seed, repetition, prompt id), so items get
    # independent random streams. shared: config seed + repetition for every prompt (E3 sampling run, 2026-12-05).
    # mlx-lm's noise depends only on the seed and the step index, so shared seeds correlate samples across items.
    # Greedy runs are unaffected either way.
    seed_scheme: Literal["per_prompt", "shared"] = "per_prompt"


class PreflightConfig(_Strict):
    require_ac_power: bool = True
    max_background_cpu: float = 20.0   # percent; above this, warn


class Prompt(_Strict):
    id: str
    text: str
    question: str | None = None                  # math items: the problem text (for prompt_template)
    spec: dict[str, str] | None = None           # extraction items: the field spec (for json_schema: item)


class SyntheticPrompts(_Strict):
    """Prompts of controlled length for timing. Content is irrelevant to a dense transformer's
    speed; only the number of tokens matters, so seeded random common words are enough."""

    n: int = Field(8, ge=1)
    words: int = Field(512, ge=1)
    instruction: str = "Summarize the text above in detail."
    seed: int = 0


WORDS = ("time year people way day man thing woman life child world school state family student group "
         "country problem hand part place case week company system program question work government number "
         "night point home water room mother area money story fact month lot right study book eye job word "
         "business issue side kind head house service friend father power hour game line end member law car "
         "city community name president team minute idea kid body information back parent face others level "
         "office door health person art war history party result change morning reason research girl guy "
         "moment air teacher force education river light green small large old new good high long little "
         "great early young important few public bad same able open simple clear full late hard").split()


def synthetic_prompts(spec: SyntheticPrompts) -> list["Prompt"]:
    import random

    rng = random.Random(spec.seed)
    out = []
    for i in range(spec.n):
        words = [rng.choice(WORDS) for _ in range(spec.words)]
        sentences = [" ".join(words[j : j + 12]).capitalize() + "." for j in range(0, len(words), 12)]
        out.append(Prompt(id=f"syn{i:02d}", text=" ".join(sentences) + "\n\n" + spec.instruction))
    return out


class DatasetRef(_Strict):
    manifest: str                                   # path relative to the repo root
    split: Literal["dev", "test", "all"] = "dev"
    categories: list[str] | None = None
    strata: list[str] | None = None                 # keep only items whose stratum is listed (M5: lengths)
    ids: list[str] | None = None                    # keep only these item ids (M5: E6 reproduction check)


class ExperimentConfig(_Strict):
    experiment: str
    description: str = ""
    hypotheses: list[str] = []
    runtime: Literal["mlx", "fake", "ollama"] = "mlx"
    models: list[str]
    generation: GenerationConfig = GenerationConfig()
    benchmark: BenchmarkConfig = BenchmarkConfig()
    preflight: PreflightConfig = PreflightConfig()
    prompts: list[Prompt] = []      # inline prompts (smoke tests); datasets arrive in M2
    synthetic_prompts: SyntheticPrompts | None = None
    dataset: DatasetRef | None = None               # evaluation items (M2); verified against the manifest
    # Decoding sweeps (M4): each entry overrides `generation` fields (e.g. {temperature: 0.7}); every variant runs
    # every prompt x repetition inside the same model load. Empty = just `generation`.
    generation_variants: list[dict[str, Any]] = []

    def generations(self) -> list[GenerationConfig]:
        if not self.generation_variants:
            return [self.generation]
        return [GenerationConfig(**{**self.generation.model_dump(), **v}) for v in self.generation_variants]

    def request_for(self, g: GenerationConfig, prompt: Prompt) -> tuple[str, dict[str, Any] | None]:
        """User text and resolved JSON schema of one generation (E10 conditions)."""
        text = prompt.text
        if g.prompt_template is not None:
            if prompt.question is None:
                raise ValueError(f"{prompt.id}: prompt_template needs a math item (no question)")
            text = g.prompt_template.format(question=prompt.question)
        schema = g.json_schema
        if schema == "item":
            if prompt.spec is None:
                raise ValueError(f"{prompt.id}: json_schema: item needs an extraction item (no spec)")
            from lab.evaluation.json_schema import spec_to_schema

            schema = spec_to_schema(prompt.spec)
        return text, schema

    def all_prompts(self) -> list[Prompt]:
        out = list(self.prompts) + (synthetic_prompts(self.synthetic_prompts) if self.synthetic_prompts else [])
        if self.dataset:
            from lab.evaluation.datasets import load_items

            from lab.evaluation.datasets import e10_question

            out += [Prompt(id=it["id"], text=it["prompt"],
                           question=e10_question(it) if it["category"] == "math" else None,
                           spec=it["gold"].get("spec") if it["category"] == "extraction" else None)
                    for it in load_items(ROOT / self.dataset.manifest, self.dataset.split, self.dataset.categories)
                    if (not self.dataset.strata or it["stratum"] in self.dataset.strata)
                    and (not self.dataset.ids or it["id"] in self.dataset.ids)]
        return out

    @model_validator(mode="after")
    def _valid_variants(self) -> "ExperimentConfig":
        allowed = {"temperature", "top_p", "top_k", "min_p", "condition", "prompt_template", "json_schema", "kv_bits",
                   "prompt_cache"}
        for v in self.generation_variants:
            if not v or set(v) - allowed:
                raise ValueError(f"generation_variants entries may only set {sorted(allowed)}: got {v}")
        self.generations()                           # validates the merged values
        return self

    @model_validator(mode="after")
    def _unique_prompt_ids(self) -> "ExperimentConfig":
        ids = [p.id for p in self.all_prompts()]
        if not ids:
            raise ValueError("no prompts: give `prompts` or `synthetic_prompts`")
        if len(ids) != len(set(ids)):
            raise ValueError("prompt ids must be unique")
        return self


class ResolvedExperiment(BaseModel):
    """The config plus the full specs of its models (and the manifest's hash): what actually ran."""

    model_config = ConfigDict(frozen=True)

    config: ExperimentConfig
    models: list[ModelSpec]
    dataset_sha256: str | None = None

    def to_dict(self) -> dict:
        out = {"config": self.config.model_dump(mode="json"), "models": [m.model_dump(mode="json") for m in self.models]}
        if self.dataset_sha256:
            out["dataset_sha256"] = self.dataset_sha256
        return out

    @property
    def config_hash(self) -> str:
        canonical = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode()).hexdigest()[:12]


def load_experiment(path: Path, registry: Registry | None = None, runtime: str | None = None) -> ResolvedExperiment:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if runtime is not None:
        raw["runtime"] = runtime
    config = ExperimentConfig.model_validate(raw)
    registry = registry or load_registry()
    ds_hash = None
    if config.dataset:
        ds_hash = hashlib.sha256((ROOT / config.dataset.manifest).read_bytes()).hexdigest()
    return ResolvedExperiment(config=config, models=[registry.get(m) for m in config.models], dataset_sha256=ds_hash)
