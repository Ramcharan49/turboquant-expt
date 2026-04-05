from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class QJLResidualSketch:
    signs: np.ndarray
    projection: np.ndarray
    original_dim: int
    projected_dim: int

    @property
    def bytes_used(self) -> float:
        return float(self.signs.size) / 8.0


def encode_residual(residual: np.ndarray, projected_dim: int, seed: int) -> QJLResidualSketch:
    arr = np.asarray(residual, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("Residual must be a 2D array")
    rng = np.random.default_rng(seed)
    projection = rng.choice([-1.0, 1.0], size=(arr.shape[1], projected_dim)) / np.sqrt(projected_dim)
    projected = arr @ projection
    signs = projected >= 0
    return QJLResidualSketch(
        signs=signs,
        projection=projection,
        original_dim=arr.shape[1],
        projected_dim=projected_dim,
    )


def decode_residual(sketch: QJLResidualSketch) -> np.ndarray:
    signed = np.where(sketch.signs, 1.0, -1.0)
    return (signed @ sketch.projection.T) / sketch.projected_dim
