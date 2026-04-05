from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable, List

import matplotlib.pyplot as plt
import pandas as pd

from .config import load_config


def _context_value(row: dict) -> int | None:
    return row.get("target_context_length", row.get("context_length"))


def _offline_group_key(row: dict) -> tuple:
    return (
        row.get("prompt_index"),
        row.get("position"),
        _context_value(row),
        row.get("actual_prompt_tokens"),
        row.get("method"),
        row.get("bit_budget"),
    )


def _live_group_key(row: dict) -> tuple:
    return (
        row.get("prompt_index"),
        row.get("position"),
        _context_value(row),
        row.get("actual_prompt_tokens"),
    )


def aggregate_offline_rows_for_comparison(offline_rows: Iterable[dict]) -> List[dict]:
    grouped: dict[tuple, List[dict]] = {}
    for row in offline_rows:
        if row.get("status") == "error":
            continue
        grouped.setdefault(_offline_group_key(row), []).append(row)

    aggregated_rows: List[dict] = []
    for key, rows in grouped.items():
        raw_bytes = sum(float(row.get("raw_bytes", 0.0) or 0.0) for row in rows)
        compressed_bytes = sum(float(row.get("compressed_bytes", 0.0) or 0.0) for row in rows)
        aggregated_rows.append(
            {
                "prompt_index": key[0],
                "position": key[1],
                "target_context_length": key[2],
                "actual_prompt_tokens": key[3],
                "method": key[4],
                "bit_budget": key[5],
                "raw_bytes": raw_bytes,
                "compressed_bytes": compressed_bytes,
                "compression_ratio": raw_bytes / max(compressed_bytes, 1e-12),
                "mean_mse": float(pd.Series([row.get("mse", 0.0) for row in rows]).mean()),
                "mean_attention_dot_mae": float(
                    pd.Series([row.get("attention_dot_mae", 0.0) for row in rows]).mean()
                ),
                "mean_attention_dot_nmae": float(
                    pd.Series([row.get("attention_dot_nmae", 0.0) for row in rows]).mean()
                ),
                "mean_cosine_similarity": float(
                    pd.Series([row.get("cosine_similarity", 0.0) for row in rows]).mean()
                ),
                "mean_score_matrix_cosine_similarity": float(
                    pd.Series([row.get("score_matrix_cosine_similarity", 0.0) for row in rows]).mean()
                ),
                "selected_layer_rows": len(rows),
            }
        )
    return aggregated_rows


def build_comparison_rows(offline_rows: Iterable[dict], live_rows: Iterable[dict]) -> List[dict]:
    aggregated_offline = aggregate_offline_rows_for_comparison(offline_rows)
    live_by_key: dict[tuple, List[dict]] = {}
    for row in live_rows:
        live_by_key.setdefault(_live_group_key(row), []).append(row)

    comparison_rows: List[dict] = []
    for offline_row in aggregated_offline:
        join_key = (
            offline_row.get("prompt_index"),
            offline_row.get("position"),
            offline_row.get("target_context_length"),
            offline_row.get("actual_prompt_tokens"),
        )
        if live_by_key:
            live_candidates = live_by_key.get(join_key, [])
            if not live_candidates:
                continue
        else:
            live_candidates = [None]
        for live_row in live_candidates:
            comparison_rows.append(
                {
                    "prompt_index": offline_row.get("prompt_index"),
                    "position": offline_row.get("position"),
                    "target_context_length": offline_row.get("target_context_length"),
                    "actual_prompt_tokens": offline_row.get("actual_prompt_tokens"),
                    "offline_kind": "exact_offline_turboquant",
                    "live_kind": "live_runtime_proxy",
                    "method": offline_row.get("method"),
                    "bit_budget": offline_row.get("bit_budget"),
                    "raw_bytes": offline_row.get("raw_bytes"),
                    "compressed_bytes": offline_row.get("compressed_bytes"),
                    "compression_ratio": offline_row.get("compression_ratio"),
                    "mse": offline_row.get("mean_mse"),
                    "attention_dot_mae": offline_row.get("mean_attention_dot_mae"),
                    "attention_dot_nmae": offline_row.get("mean_attention_dot_nmae"),
                    "score_matrix_cosine_similarity": offline_row.get("mean_score_matrix_cosine_similarity"),
                    "selected_layer_rows": offline_row.get("selected_layer_rows"),
                    "cache_mode": None if live_row is None else live_row.get("cache_mode"),
                    "peak_rss_mb": None if live_row is None else live_row.get("peak_rss_mb"),
                    "wall_time_s": None if live_row is None else live_row.get("wall_time_s"),
                    "retrieval_success_exact": None
                    if live_row is None
                    else live_row.get("retrieval_success_exact"),
                    "retrieval_success_contains": None
                    if live_row is None
                    else live_row.get("retrieval_success_contains"),
                    "runtime_mode": None if live_row is None else live_row.get("runtime_mode"),
                    "status": None if live_row is None else live_row.get("status"),
                }
            )
    return comparison_rows


def build_summary_markdown(comparison_rows: List[dict], runtime_mode: str) -> str:
    frame = pd.DataFrame(comparison_rows)
    best_ratio = 0.0 if frame.empty else float(frame["compression_ratio"].max())
    live_ok = frame[frame.get("status", pd.Series(dtype=str)).fillna("") == "ok"] if not frame.empty else frame
    memory_delta = None
    if not live_ok.empty and {"cache_mode", "peak_rss_mb"}.issubset(live_ok.columns):
        live_means = live_ok.groupby("cache_mode", dropna=True)["peak_rss_mb"].mean().to_dict()
        if "dynamic_fp16" in live_means and "quantized_int4" in live_means:
            memory_delta = live_means["quantized_int4"] - live_means["dynamic_fp16"]

    lines = [
        "# TurboQuant Laptop Summary",
        "",
        "- The exact offline TurboQuant section is derived from real KV tensors captured from the HF model.",
        "- The live runtime proxy section measures the user-facing runtime on a small local LLM path.",
        f"- Runtime mode used for the live runtime proxy: `{runtime_mode}`.",
        f"- Best observed offline compression ratio in merged rows: `{best_ratio:.3f}`.",
    ]
    if memory_delta is not None:
        lines.append(f"- Mean live memory delta (`quantized_int4 - dynamic_fp16`): `{memory_delta:.3f} MB`.")
    return "\n".join(lines)


def _plot_if_possible(frame: pd.DataFrame, output_dir: Path) -> None:
    if frame.empty:
        return
    output_dir.mkdir(parents=True, exist_ok=True)

    by_context = frame.dropna(subset=["actual_prompt_tokens", "compression_ratio"])
    if not by_context.empty:
        grouped = by_context.groupby("actual_prompt_tokens", as_index=False)["compression_ratio"].mean()
        fig, ax = plt.subplots()
        ax.plot(grouped["actual_prompt_tokens"], grouped["compression_ratio"], marker="o")
        ax.set_xlabel("Actual prompt tokens")
        ax.set_ylabel("Compression ratio")
        ax.set_title("Memory vs actual prompt tokens")
        fig.tight_layout()
        fig.savefig(output_dir / "memory_vs_context.png")
        plt.close(fig)

    by_bits = frame.dropna(subset=["bit_budget", "attention_dot_nmae"])
    if not by_bits.empty:
        grouped = by_bits.groupby("bit_budget", as_index=False)["attention_dot_nmae"].mean()
        fig, ax = plt.subplots()
        ax.plot(grouped["bit_budget"], grouped["attention_dot_nmae"], marker="o")
        ax.set_xlabel("Bit budget")
        ax.set_ylabel("Attention dot NMAE")
        ax.set_title("Distortion vs bits")
        fig.tight_layout()
        fig.savefig(output_dir / "distortion_vs_bits.png")
        plt.close(fig)

    by_cache = frame.dropna(subset=["cache_mode", "wall_time_s"])
    if not by_cache.empty:
        grouped = by_cache.groupby("cache_mode", as_index=False)["wall_time_s"].mean()
        fig, ax = plt.subplots()
        ax.bar(grouped["cache_mode"], grouped["wall_time_s"])
        ax.set_xlabel("Cache mode")
        ax.set_ylabel("Wall time (s)")
        ax.set_title("Live latency vs cache mode")
        fig.tight_layout()
        fig.savefig(output_dir / "live_latency_vs_cache_mode.png")
        plt.close(fig)


def run_compare(config_path: str | Path) -> List[dict]:
    config = load_config(config_path)
    output_dir = config.output.dir
    output_dir.mkdir(parents=True, exist_ok=True)
    config.output.plots_dir.mkdir(parents=True, exist_ok=True)
    offline_path = output_dir / "offline_eval.json"
    live_transformers_path = output_dir / "live_eval_transformers.json"
    live_llamacpp_path = output_dir / "live_eval_llamacpp.json"

    offline_rows = json.loads(offline_path.read_text(encoding="utf-8")) if offline_path.exists() else []
    if live_transformers_path.exists():
        live_rows = json.loads(live_transformers_path.read_text(encoding="utf-8"))
        runtime_mode = "transformers"
    elif live_llamacpp_path.exists():
        live_rows = json.loads(live_llamacpp_path.read_text(encoding="utf-8"))
        runtime_mode = "llamacpp"
    else:
        live_rows = []
        runtime_mode = "none"

    comparison_rows = build_comparison_rows(offline_rows, live_rows)
    frame = pd.DataFrame(comparison_rows)
    frame.to_csv(output_dir / "comparison_table.csv", index=False)
    _plot_if_possible(frame, config.output.plots_dir)
    summary = build_summary_markdown(comparison_rows, runtime_mode=runtime_mode)
    (output_dir / "summary.md").write_text(summary, encoding="utf-8")
    return comparison_rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Merge offline and live evaluation outputs.")
    parser.add_argument("--config", required=True, help="Path to the experiment YAML config.")
    args = parser.parse_args(argv)
    run_compare(args.config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
