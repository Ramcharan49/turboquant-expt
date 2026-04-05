from __future__ import annotations

import argparse
import json
import subprocess
from typing import List

from tqdm.auto import tqdm

from .config import ExperimentConfig, load_config
from .memory import measure_call
from .modeling import load_tokenizer
from .prompts import build_prompt_pack


def build_llamacpp_command(
    llama_cli: str,
    gguf_path: str,
    prompt: str,
    max_new_tokens: int,
    cache_type_k: str,
    cache_type_v: str,
) -> List[str]:
    return [
        llama_cli,
        "-m",
        gguf_path,
        "-p",
        prompt,
        "-n",
        str(max_new_tokens),
        "-ngl",
        "0",
        "-ctk",
        cache_type_k,
        "-ctv",
        cache_type_v,
    ]


def _run_subprocess(command: List[str]) -> str:
    completed = subprocess.run(command, capture_output=True, text=True, check=True)
    return completed.stdout


def _write_live_outputs(rows: List[dict], config: ExperimentConfig) -> None:
    output_json = config.output.dir / "live_eval_llamacpp.json"
    output_json.write_text(json.dumps(rows, indent=2), encoding="utf-8")


def run_live_eval(config: ExperimentConfig, llama_cli: str) -> List[dict]:
    config.output.dir.mkdir(parents=True, exist_ok=True)
    tokenizer = load_tokenizer(config.model.hf_id)
    prompt_cases = build_prompt_pack(
        contexts=config.contexts,
        positions=config.needle.positions,
        answer_style=config.needle.answer_style,
        seed=config.seed,
        tokenizer=tokenizer,
        use_chat_template=config.prompting.use_chat_template,
        token_tolerance=config.prompting.token_tolerance,
    )
    rows = []
    tasks = [
        (prompt_index, case, cache_type_k, cache_type_v)
        for prompt_index, case in enumerate(prompt_cases)
        for cache_type_k in config.live.llamacpp.cache_type_k
        for cache_type_v in config.live.llamacpp.cache_type_v
    ]
    task_iter = tqdm(tasks, desc="llama.cpp live eval", disable=not config.execution.show_progress)
    for prompt_index, case, cache_type_k, cache_type_v in task_iter:
        command = build_llamacpp_command(
            llama_cli=llama_cli,
            gguf_path=str(config.model.gguf_path),
            prompt=case.prompt,
            max_new_tokens=config.live.transformers.max_new_tokens,
            cache_type_k=cache_type_k,
            cache_type_v=cache_type_v,
        )
        try:
            measurement = measure_call(_run_subprocess, command)
            stdout = measurement.result
            rows.append(
                {
                    "prompt_index": prompt_index,
                    "context_length": case.context_length,
                    "target_context_length": case.target_context_length,
                    "actual_prompt_tokens": case.actual_prompt_tokens,
                    "position": case.position,
                    "cache_mode": f"k={cache_type_k},v={cache_type_v}",
                    "peak_rss_mb": measurement.peak_rss_mb,
                    "wall_time_s": measurement.wall_time_s,
                    "tokens_generated": None,
                    "prompt_tokens": case.actual_prompt_tokens,
                    "generated_tokens": None,
                    "retrieval_success_exact": case.expected_answer in stdout,
                    "retrieval_success_contains": case.expected_answer.split()[-1].rstrip(".") in stdout,
                    "runtime_mode": "llamacpp",
                    "status": "ok",
                    "generated_text": stdout,
                    "full_decoded_text": stdout,
                    "predicted_answer": "",
                    "expected_answer": case.expected_answer,
                    "stdout": stdout,
                }
            )
        except Exception as exc:  # pragma: no cover - external runtime path
            if config.execution.fail_fast:
                raise
            rows.append(
                {
                    "prompt_index": prompt_index,
                    "context_length": case.context_length,
                    "target_context_length": case.target_context_length,
                    "actual_prompt_tokens": case.actual_prompt_tokens,
                    "position": case.position,
                    "cache_mode": f"k={cache_type_k},v={cache_type_v}",
                    "runtime_mode": "llamacpp",
                    "status": "error",
                    "error": str(exc),
                }
            )
        if config.execution.write_partial_results:
            _write_live_outputs(rows, config)

    _write_live_outputs(rows, config)
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run live Tiny-LLM evaluation with llama.cpp cache types.")
    parser.add_argument("--config", required=True, help="Path to the experiment YAML config.")
    parser.add_argument("--llama-cli", required=True, help="Path to the llama.cpp CLI binary.")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    run_live_eval(config, llama_cli=args.llama_cli)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
