from turboquant.compare_results import build_comparison_rows, build_summary_markdown


def test_comparison_rows_and_summary_keep_exact_vs_proxy_split() -> None:
    offline_rows = [
        {
            "prompt_index": 0,
            "position": "middle",
            "target_context_length": 2048,
            "actual_prompt_tokens": 2056,
            "method": "tq_prod",
            "bit_budget": 2.5,
            "raw_bytes": 100.0,
            "compressed_bytes": 20.0,
            "compression_ratio": 3.2,
            "mse": 0.12,
            "attention_dot_mae": 0.08,
            "attention_dot_nmae": 0.04,
        }
    ]
    live_rows = [
        {
            "prompt_index": 0,
            "position": "middle",
            "target_context_length": 2048,
            "actual_prompt_tokens": 2056,
            "cache_mode": "quantized_int4",
            "peak_rss_mb": 650.0,
            "wall_time_s": 3.4,
            "retrieval_success_exact": True,
            "runtime_mode": "transformers",
            "status": "ok",
        }
    ]

    rows = build_comparison_rows(offline_rows, live_rows)
    summary = build_summary_markdown(rows, runtime_mode="transformers")

    assert len(rows) == 1
    assert rows[0]["offline_kind"] == "exact_offline_turboquant"
    assert rows[0]["live_kind"] == "live_runtime_proxy"
    assert "exact offline TurboQuant" in summary
    assert "live runtime proxy" in summary


def test_comparison_rows_join_by_prompt_identity_not_context_only() -> None:
    offline_rows = [
        {
            "prompt_index": 0,
            "position": "middle",
            "target_context_length": 2048,
            "actual_prompt_tokens": 2056,
            "layer_index": 0,
            "kv_kind": "k",
            "method": "tq_prod",
            "bit_budget": 2.5,
            "raw_bytes": 100.0,
            "compressed_bytes": 20.0,
            "compression_ratio": 5.0,
            "mse": 0.12,
            "attention_dot_mae": 0.08,
            "attention_dot_nmae": 0.04,
        },
        {
            "prompt_index": 1,
            "position": "middle",
            "target_context_length": 2048,
            "actual_prompt_tokens": 2052,
            "layer_index": 0,
            "kv_kind": "k",
            "method": "tq_prod",
            "bit_budget": 2.5,
            "raw_bytes": 100.0,
            "compressed_bytes": 25.0,
            "compression_ratio": 4.0,
            "mse": 0.20,
            "attention_dot_mae": 0.10,
            "attention_dot_nmae": 0.06,
        },
    ]
    live_rows = [
        {
            "prompt_index": 1,
            "position": "middle",
            "target_context_length": 2048,
            "actual_prompt_tokens": 2052,
            "cache_mode": "dynamic_fp16",
            "peak_rss_mb": 700.0,
            "wall_time_s": 4.2,
            "retrieval_success_exact": False,
            "runtime_mode": "transformers",
            "status": "ok",
        }
    ]

    rows = build_comparison_rows(offline_rows, live_rows)

    assert len(rows) == 1
    assert rows[0]["prompt_index"] == 1
    assert rows[0]["actual_prompt_tokens"] == 2052
