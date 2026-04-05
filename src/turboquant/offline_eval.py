from __future__ import annotations

import argparse
import json
from typing import Iterable, List

import pandas as pd
from tqdm.auto import tqdm

from .config import ExperimentConfig, load_config
from .kv_extract import KVCacheSample, extract_kv_samples, flatten_kv_tensor
from .modeling import load_transformers_model, resolve_device
from .paper_notes import get_paper_note
from .prompts import build_prompt_pack
from .turboquant import compress_vectors


DTYPE_BYTES = {
    "float16": 2,
    "bfloat16": 2,
    "float32": 4,
    "float64": 8,
}


def _write_offline_outputs(rows: List[dict], config: ExperimentConfig) -> None:
    output_json = config.output.dir / "offline_eval.json"
    output_csv = config.output.dir / "offline_layerwise.csv"
    output_json.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    pd.DataFrame(rows).to_csv(output_csv, index=False)


def _select_layer_indices(layer_indices: List[int], spec: str) -> set[int]:
    unique_layers = sorted(set(layer_indices))
    if spec == "all":
        return set(unique_layers)
    if spec.startswith("first:"):
        count = int(spec.split(":", 1)[1])
        return set(unique_layers[:count])
    if spec.startswith("last:"):
        count = int(spec.split(":", 1)[1])
        return set(unique_layers[-count:])
    if spec.startswith("stride:"):
        stride = int(spec.split(":", 1)[1])
        if stride <= 0:
            raise ValueError("stride must be positive")
        return set(unique_layers[::stride])
    if spec.startswith("explicit:"):
        raw_values = spec.split(":", 1)[1]
        return {int(value.strip()) for value in raw_values.split(",") if value.strip()}
    raise ValueError(f"Unsupported offline.sample_layers spec: {spec}")


def select_kv_samples(samples: Iterable[KVCacheSample], spec: str) -> List[KVCacheSample]:
    sample_list = list(samples)
    selected_layers = _select_layer_indices([sample.layer_index for sample in sample_list], spec)
    return [sample for sample in sample_list if sample.layer_index in selected_layers]


def evaluate_kv_sample(sample: KVCacheSample, bit_budget: float, method: str, seed: int) -> dict:
    vectors = flatten_kv_tensor(sample.tensor)
    result = compress_vectors(
        vectors,
        bit_budget=bit_budget,
        method=method,
        seed=seed,
        source_bytes_per_value=DTYPE_BYTES.get(sample.dtype, 2),
    )
    row = {
        "layer_index": sample.layer_index,
        "kv_kind": sample.kv_kind,
        "bit_budget": bit_budget,
        "method": method,
        "raw_bytes": result.raw_bytes,
        "compressed_bytes": result.compressed_bytes,
        "compression_ratio": result.raw_bytes / max(result.compressed_bytes, 1e-12),
    }
    row.update(result.metrics)
    return row


def run_offline_eval(config: ExperimentConfig) -> List[dict]:
    config.output.dir.mkdir(parents=True, exist_ok=True)
    config.output.plots_dir.mkdir(parents=True, exist_ok=True)
    (config.output.dir / "paper_note.txt").write_text(get_paper_note(), encoding="utf-8")

    bundle = load_transformers_model(
        config.model.hf_id,
        device=resolve_device(prefer_gpu=False),
        torch_dtype=config.model.dtype,
        low_cpu_mem_usage=config.model.low_cpu_mem_usage,
    )
    prompt_cases = build_prompt_pack(
        contexts=config.contexts,
        positions=config.needle.positions,
        answer_style=config.needle.answer_style,
        seed=config.seed,
        tokenizer=bundle.tokenizer,
        use_chat_template=config.prompting.use_chat_template,
        token_tolerance=config.prompting.token_tolerance,
    )

    rows: List[dict] = []
    outer_iter = tqdm(
        list(enumerate(prompt_cases)),
        desc="Offline prompts",
        disable=not config.execution.show_progress,
    )
    for prompt_index, case in outer_iter:
        samples = extract_kv_samples(bundle.model, bundle.tokenizer, case.prompt, bundle.device)
        selected_samples = select_kv_samples(samples, config.offline.sample_layers)
        work_items = [
            (sample, method, bit_budget)
            for sample in selected_samples
            for method in config.offline.methods
            for bit_budget in config.offline.bits
        ]
        inner_iter = tqdm(
            work_items,
            desc=f"Prompt {prompt_index} layers",
            leave=False,
            disable=not config.execution.show_progress,
        )
        for sample, method, bit_budget in inner_iter:
            try:
                row = evaluate_kv_sample(sample, bit_budget=bit_budget, method=method, seed=config.seed)
                row.update(
                    {
                        "prompt_index": prompt_index,
                        "context_length": case.context_length,
                        "target_context_length": case.target_context_length,
                        "actual_prompt_tokens": case.actual_prompt_tokens,
                        "position": case.position,
                        "expected_answer": case.expected_answer,
                        "status": "ok",
                    }
                )
                rows.append(row)
            except Exception as exc:
                if config.execution.fail_fast:
                    raise
                rows.append(
                    {
                        "layer_index": sample.layer_index,
                        "kv_kind": sample.kv_kind,
                        "bit_budget": bit_budget,
                        "method": method,
                        "prompt_index": prompt_index,
                        "context_length": case.context_length,
                        "target_context_length": case.target_context_length,
                        "actual_prompt_tokens": case.actual_prompt_tokens,
                        "position": case.position,
                        "expected_answer": case.expected_answer,
                        "status": "error",
                        "error": str(exc),
                    }
                )
        inner_iter.close()
        if config.execution.write_partial_results:
            _write_offline_outputs(rows, config)

    _write_offline_outputs(rows, config)
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run offline TurboQuant evaluation on extracted KV tensors.")
    parser.add_argument("--config", required=True, help="Path to the experiment YAML config.")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    run_offline_eval(config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
