import numpy as np

from turboquant.metrics import aggregate_offline_rows, compression_metrics


def test_aggregate_offline_rows_computes_summary_means() -> None:
    rows = [
        {"kv_kind": "k", "compression_ratio": 2.0, "mse": 0.2, "attention_dot_mae": 0.4},
        {"kv_kind": "v", "compression_ratio": 4.0, "mse": 0.4, "attention_dot_mae": 0.6},
    ]

    summary = aggregate_offline_rows(rows)

    assert summary["mean_compression_ratio"] == 3.0
    assert summary["mean_mse"] == 0.3
    assert summary["worst_attention_dot_mae"] == 0.6


def test_compression_metrics_emits_stable_attention_metrics() -> None:
    original = np.array([[1.0, 0.0], [0.0, 1.0]])
    reconstructed = np.array([[0.8, 0.2], [0.1, 0.9]])

    metrics = compression_metrics(original, reconstructed)

    assert "attention_dot_rmse" in metrics
    assert "attention_dot_nmae" in metrics
    assert "score_matrix_cosine_similarity" in metrics
    assert metrics["attention_dot_rmse"] >= 0.0
    assert metrics["attention_dot_nmae"] >= 0.0
