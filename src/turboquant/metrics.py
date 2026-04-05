from __future__ import annotations

from typing import Iterable, Mapping

import numpy as np


def cosine_similarity_mean(original: np.ndarray, reconstructed: np.ndarray) -> float:
    original_norm = np.linalg.norm(original, axis=1)
    reconstructed_norm = np.linalg.norm(reconstructed, axis=1)
    denom = np.maximum(original_norm * reconstructed_norm, 1e-12)
    cosine = np.sum(original * reconstructed, axis=1) / denom
    return float(np.mean(cosine))


def score_matrix_cosine_similarity(original_scores: np.ndarray, reconstructed_scores: np.ndarray) -> float:
    original_flat = np.ravel(original_scores)
    reconstructed_flat = np.ravel(reconstructed_scores)
    denom = max(np.linalg.norm(original_flat) * np.linalg.norm(reconstructed_flat), 1e-12)
    return float(np.dot(original_flat, reconstructed_flat) / denom)


def attention_dot_metrics(
    original: np.ndarray,
    reconstructed: np.ndarray,
    queries: np.ndarray | None = None,
) -> dict:
    query_bank = np.asarray(queries if queries is not None else original, dtype=np.float64)
    orig_scores = query_bank @ original.T
    rec_scores = query_bank @ reconstructed.T
    delta = orig_scores - rec_scores
    denom = np.maximum(np.abs(orig_scores), 1e-12)
    return {
        "attention_dot_mae": float(np.mean(np.abs(delta))),
        "attention_dot_rmse": float(np.sqrt(np.mean(delta ** 2))),
        "attention_dot_nmae": float(np.mean(np.abs(delta)) / max(np.mean(np.abs(orig_scores)), 1e-12)),
        "attention_dot_relative_error": float(np.mean(np.abs(delta) / denom)),
        "score_matrix_cosine_similarity": score_matrix_cosine_similarity(orig_scores, rec_scores),
    }


def compression_metrics(
    original: np.ndarray,
    reconstructed: np.ndarray,
    queries: np.ndarray | None = None,
) -> dict:
    delta = original - reconstructed
    metrics = {
        "mse": float(np.mean(delta ** 2)),
        "mean_abs_error": float(np.mean(np.abs(delta))),
        "max_abs_error": float(np.max(np.abs(delta))),
        "cosine_similarity": cosine_similarity_mean(original, reconstructed),
    }
    metrics.update(attention_dot_metrics(original, reconstructed, queries=queries))
    return metrics


def aggregate_offline_rows(rows: Iterable[Mapping[str, float]]) -> dict:
    rows = list(rows)
    if not rows:
        return {
            "mean_compression_ratio": 0.0,
            "mean_mse": 0.0,
            "worst_attention_dot_mae": 0.0,
        }
    return {
        "mean_compression_ratio": round(float(np.mean([row["compression_ratio"] for row in rows])), 10),
        "mean_mse": round(float(np.mean([row["mse"] for row in rows])), 10),
        "worst_attention_dot_mae": float(max(row["attention_dot_mae"] for row in rows)),
        "mean_attention_dot_nmae": round(
            float(np.mean([row.get("attention_dot_nmae", 0.0) for row in rows])),
            10,
        ),
    }
