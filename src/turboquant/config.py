from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List

import yaml


@dataclass(frozen=True)
class ModelConfig:
    hf_id: str
    gguf_path: Path
    dtype: str
    low_cpu_mem_usage: bool


@dataclass(frozen=True)
class RuntimeConfig:
    preferred: str
    allow_llamacpp_fallback: bool


@dataclass(frozen=True)
class NeedleConfig:
    positions: List[str]
    answer_style: str


@dataclass(frozen=True)
class PromptingConfig:
    use_chat_template: bool
    token_tolerance: int


@dataclass(frozen=True)
class ExecutionConfig:
    show_progress: bool
    write_partial_results: bool
    fail_fast: bool


@dataclass(frozen=True)
class OfflineConfig:
    methods: List[str]
    bits: List[float]
    sample_layers: str


@dataclass(frozen=True)
class LiveTransformersConfig:
    cache_variants: List[str]
    max_new_tokens: int
    repetitions: int


@dataclass(frozen=True)
class LiveLlamaCppConfig:
    cache_type_k: List[str]
    cache_type_v: List[str]


@dataclass(frozen=True)
class LiveConfig:
    transformers: LiveTransformersConfig
    llamacpp: LiveLlamaCppConfig


@dataclass(frozen=True)
class OutputConfig:
    dir: Path
    plots_dir: Path


@dataclass(frozen=True)
class ExperimentConfig:
    model: ModelConfig
    runtime: RuntimeConfig
    contexts: List[int]
    needle: NeedleConfig
    prompting: PromptingConfig
    execution: ExecutionConfig
    offline: OfflineConfig
    live: LiveConfig
    output: OutputConfig
    seed: int


def load_config(path: Path | str) -> ExperimentConfig:
    config_path = Path(path)
    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    output_dir = Path(data["output"]["dir"]).expanduser().resolve()
    plots_dir = output_dir / "plots"

    return ExperimentConfig(
        model=ModelConfig(
            hf_id=data["model"]["hf_id"],
            gguf_path=Path(data["model"]["gguf_path"]).expanduser(),
            dtype=str(data["model"].get("dtype", "float16")),
            low_cpu_mem_usage=bool(data["model"].get("low_cpu_mem_usage", True)),
        ),
        runtime=RuntimeConfig(
            preferred=data["runtime"]["preferred"],
            allow_llamacpp_fallback=bool(data["runtime"]["allow_llamacpp_fallback"]),
        ),
        contexts=list(data["contexts"]),
        needle=NeedleConfig(
            positions=list(data["needle"]["positions"]),
            answer_style=data["needle"]["answer_style"],
        ),
        prompting=PromptingConfig(
            use_chat_template=bool(data.get("prompting", {}).get("use_chat_template", True)),
            token_tolerance=int(data.get("prompting", {}).get("token_tolerance", 32)),
        ),
        execution=ExecutionConfig(
            show_progress=bool(data.get("execution", {}).get("show_progress", True)),
            write_partial_results=bool(data.get("execution", {}).get("write_partial_results", True)),
            fail_fast=bool(data.get("execution", {}).get("fail_fast", False)),
        ),
        offline=OfflineConfig(
            methods=list(data["offline"]["methods"]),
            bits=[float(bit) for bit in data["offline"]["bits"]],
            sample_layers=str(data["offline"]["sample_layers"]),
        ),
        live=LiveConfig(
            transformers=LiveTransformersConfig(
                cache_variants=list(data["live"]["transformers"]["cache_variants"]),
                max_new_tokens=int(data["live"]["transformers"].get("max_new_tokens", 24)),
                repetitions=int(data["live"]["transformers"].get("repetitions", 1)),
            ),
            llamacpp=LiveLlamaCppConfig(
                cache_type_k=list(data["live"]["llamacpp"]["cache_type_k"]),
                cache_type_v=list(data["live"]["llamacpp"]["cache_type_v"]),
            ),
        ),
        output=OutputConfig(dir=output_dir, plots_dir=plots_dir),
        seed=int(data["seed"]),
    )
