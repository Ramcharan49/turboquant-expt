from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import re
from typing import Any, Dict, Iterable, List

from tqdm.auto import tqdm

from .config import ExperimentConfig, load_config
from .memory import measure_call
from .modeling import load_transformers_model, resolve_device
from .prompts import PromptCase, build_prompt_pack


def _write_live_outputs(rows: List[dict], config: ExperimentConfig) -> None:
    output_json = config.output.dir / "live_eval_transformers.json"
    output_json.write_text(json.dumps(rows, indent=2), encoding="utf-8")


def _quantized_cache_backend() -> str | None:
    if importlib.util.find_spec("quanto"):
        return "quanto"
    if importlib.util.find_spec("hqq"):
        return "hqq"
    return None


def _quantized_cache_kwargs() -> Dict:
    backend = _quantized_cache_backend()
    if backend is None:
        raise RuntimeError("Neither quanto nor hqq is installed for quantized cache evaluation.")
    return {"cache_implementation": "quantized", "cache_config": {"backend": backend, "nbits": 4}}


def _flatten_token_ids(ids: Any) -> List[int]:
    if hasattr(ids, "detach"):
        ids = ids.detach().cpu().tolist()
    elif hasattr(ids, "tolist"):
        ids = ids.tolist()
    if ids and isinstance(ids[0], list):
        return [int(token) for token in ids[0]]
    return [int(token) for token in ids]


def decode_generation_outputs(tokenizer: Any, input_ids: Any, output_ids: Any) -> dict:
    prompt_tokens = _flatten_token_ids(input_ids)
    output_tokens = _flatten_token_ids(output_ids)
    generated_tokens = output_tokens[len(prompt_tokens) :]
    return {
        "prompt_tokens": len(prompt_tokens),
        "generated_tokens": len(generated_tokens),
        "full_decoded_text": tokenizer.decode(output_tokens, skip_special_tokens=True),
        "generated_text": tokenizer.decode(generated_tokens, skip_special_tokens=True).strip(),
    }


def normalize_answer_text(text: str) -> str:
    normalized = " ".join(text.strip().split())
    normalized = normalized.strip("\"'")
    normalized = re.sub(r"[.?!]+$", ".", normalized)
    return normalized


def extract_predicted_answer(text: str) -> str:
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        match = re.search(r"(.+?[.!?])(?:\s|$)", stripped)
        return match.group(1).strip() if match else stripped
    return ""


def score_generated_answer(generated_text: str, expected_answer: str) -> dict:
    predicted_answer = extract_predicted_answer(generated_text)
    normalized_expected = normalize_answer_text(expected_answer)
    normalized_predicted = normalize_answer_text(predicted_answer)
    expected_needle = expected_answer.split()[-1].rstrip(".")
    return {
        "predicted_answer": predicted_answer,
        "retrieval_success_exact": bool(normalized_predicted) and normalized_predicted == normalized_expected,
        "retrieval_success_contains": expected_needle in generated_text,
    }


def _build_generation_kwargs(bundle, cache_mode: str, max_new_tokens: int) -> dict:
    generation_config = copy.deepcopy(bundle.model.generation_config)
    generation_config.do_sample = False
    for field in ("temperature", "top_p", "top_k", "min_p", "typical_p"):
        if hasattr(generation_config, field):
            setattr(generation_config, field, None)
    generation_kwargs = {
        "do_sample": False,
        "max_new_tokens": max_new_tokens,
        "generation_config": generation_config,
        "use_cache": True,
    }
    if cache_mode == "quantized_int4":
        generation_kwargs.update(_quantized_cache_kwargs())
    return generation_kwargs


def _run_generate(bundle, prompt: str, cache_mode: str, max_new_tokens: int) -> dict:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("torch is required for live Transformers evaluation") from exc

    encoded = bundle.tokenizer(prompt, return_tensors="pt")
    encoded = {key: value.to(bundle.device) for key, value in encoded.items()}
    generation_kwargs = _build_generation_kwargs(bundle, cache_mode=cache_mode, max_new_tokens=max_new_tokens)

    def invoke():
        with torch.no_grad():
            return bundle.model.generate(**encoded, **generation_kwargs)

    measurement = measure_call(invoke)
    decoded = decode_generation_outputs(
        bundle.tokenizer,
        input_ids=encoded["input_ids"],
        output_ids=measurement.result[0],
    )
    decoded.update(
        {
            "wall_time_s": measurement.wall_time_s,
            "peak_rss_mb": measurement.peak_rss_mb,
        }
    )
    return decoded


def evaluate_prompt(bundle, case: PromptCase, cache_mode: str, max_new_tokens: int) -> dict:
    measurement = _run_generate(bundle, case.prompt, cache_mode=cache_mode, max_new_tokens=max_new_tokens)
    scored = score_generated_answer(measurement["generated_text"], case.expected_answer)
    return {
        "context_length": case.context_length,
        "target_context_length": case.target_context_length,
        "actual_prompt_tokens": case.actual_prompt_tokens,
        "position": case.position,
        "cache_mode": cache_mode,
        "peak_rss_mb": measurement["peak_rss_mb"],
        "wall_time_s": measurement["wall_time_s"],
        "prompt_tokens": measurement["prompt_tokens"],
        "generated_tokens": measurement["generated_tokens"],
        "tokens_generated": measurement["generated_tokens"],
        "retrieval_success_exact": scored["retrieval_success_exact"],
        "retrieval_success_contains": scored["retrieval_success_contains"],
        "runtime_mode": "transformers",
        "status": "ok",
        "full_decoded_text": measurement["full_decoded_text"],
        "generated_text": measurement["generated_text"],
        "decoded_text": measurement["full_decoded_text"],
        "predicted_answer": scored["predicted_answer"],
        "expected_answer": case.expected_answer,
    }


def _skipped_quantized_row(case: PromptCase, repetition: int) -> dict:
    return {
        "context_length": case.context_length,
        "target_context_length": case.target_context_length,
        "actual_prompt_tokens": case.actual_prompt_tokens,
        "position": case.position,
        "cache_mode": "quantized_int4",
        "runtime_mode": "transformers",
        "status": "skipped",
        "repetition": repetition,
        "error": "Neither quanto nor hqq is installed for quantized cache evaluation.",
    }


def run_live_eval(config: ExperimentConfig) -> List[dict]:
    config.output.dir.mkdir(parents=True, exist_ok=True)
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
    backend = _quantized_cache_backend()
    tasks = [
        (prompt_index, case, cache_mode, repetition)
        for prompt_index, case in enumerate(prompt_cases)
        for repetition in range(config.live.transformers.repetitions)
        for cache_mode in config.live.transformers.cache_variants
    ]
    rows: List[dict] = []
    task_iter: Iterable = tqdm(
        tasks,
        desc="Live eval",
        disable=not config.execution.show_progress,
    )
    for prompt_index, case, cache_mode, repetition in task_iter:
        if cache_mode == "quantized_int4" and backend is None:
            rows.append(
                {
                    **_skipped_quantized_row(case, repetition),
                    "prompt_index": prompt_index,
                }
            )
            if config.execution.write_partial_results:
                _write_live_outputs(rows, config)
            continue
        try:
            row = evaluate_prompt(
                bundle,
                case,
                cache_mode=cache_mode,
                max_new_tokens=config.live.transformers.max_new_tokens,
            )
            row.update({"prompt_index": prompt_index, "repetition": repetition})
            rows.append(row)
        except Exception as exc:  # pragma: no cover - external runtime path
            if config.execution.fail_fast:
                raise
            rows.append(
                {
                    "context_length": case.context_length,
                    "target_context_length": case.target_context_length,
                    "actual_prompt_tokens": case.actual_prompt_tokens,
                    "position": case.position,
                    "cache_mode": cache_mode,
                    "runtime_mode": "transformers",
                    "status": "error",
                    "prompt_index": prompt_index,
                    "repetition": repetition,
                    "error": str(exc),
                }
            )
        if config.execution.write_partial_results:
            _write_live_outputs(rows, config)
    _write_live_outputs(rows, config)
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run live Tiny-LLM evaluation with Transformers cache variants.")
    parser.add_argument("--config", required=True, help="Path to the experiment YAML config.")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    run_live_eval(config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
