from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ScalarCodebook:
    centroids: np.ndarray

    @property
    def boundaries(self) -> np.ndarray:
        return (self.centroids[:-1] + self.centroids[1:]) / 2.0

    def quantize(self, values: np.ndarray) -> np.ndarray:
        return np.digitize(values, self.boundaries)

    def dequantize(self, indices: np.ndarray) -> np.ndarray:
        return self.centroids[np.asarray(indices, dtype=np.int64)]


def train_scalar_codebook(
    values: np.ndarray,
    levels: int,
    objective: str = "mse",
    importance: np.ndarray | None = None,
    max_iter: int = 32,
) -> ScalarCodebook:
    flat = np.asarray(values, dtype=np.float64).reshape(-1)
    if flat.size == 0:
        raise ValueError("Cannot train a codebook on empty values")
    if levels < 2:
        raise ValueError("levels must be at least 2")

    if objective not in {"mse", "prod"}:
        raise ValueError(f"Unsupported objective: {objective}")

    if importance is None:
        if objective == "prod":
            weights = np.abs(flat) + 1e-6
        else:
            weights = np.ones_like(flat)
    else:
        weights = np.asarray(importance, dtype=np.float64).reshape(-1)
        if weights.shape != flat.shape:
            raise ValueError("importance must match flattened values shape")
        weights = np.abs(weights) + 1e-6

    centroids = np.quantile(flat, np.linspace(0.0, 1.0, levels))
    centroids = np.unique(centroids)
    while centroids.size < levels:
        centroids = np.linspace(flat.min(), flat.max(), levels)
        break

    for _ in range(max_iter):
        boundaries = (centroids[:-1] + centroids[1:]) / 2.0
        assignments = np.digitize(flat, boundaries)
        updated = []
        for idx in range(levels):
            mask = assignments == idx
            if not np.any(mask):
                updated.append(centroids[idx])
                continue
            updated.append(np.average(flat[mask], weights=weights[mask]))
        updated_centroids = np.array(sorted(updated), dtype=np.float64)
        if np.allclose(updated_centroids, centroids, rtol=1e-6, atol=1e-6):
            centroids = updated_centroids
            break
        centroids = updated_centroids

    return ScalarCodebook(centroids=centroids)


def quantize_rows(rows: np.ndarray, codebook: ScalarCodebook) -> np.ndarray:
    return codebook.quantize(np.asarray(rows, dtype=np.float64))
