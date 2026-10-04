from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .metrics import compression_metrics
from .qjl_residual import decode_residual, encode_residual
from .rotation import random_orthogonal_matrix, rotate_vectors
from .scalar_quant import ScalarCodebook, quantize_rows, train_scalar_codebook


@dataclass(frozen=True)
class CompressionResult:
    method: str
    bit_budget: float
    raw_bytes: float
    compressed_bytes: float
    reconstructed: np.ndarray
    metrics: dict
    codebook: ScalarCodebook
    residual_projected_dim: int


def compress_vectors(
    vectors: np.ndarray,
    bit_budget: float,
    method: str,
    seed: int = 42,
    queries: np.ndarray | None = None,
    source_bytes_per_value: int | None = None,
) -> CompressionResult:
    source = np.asarray(vectors)
    arr = np.asarray(source, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("compress_vectors expects a 2D array of shape [n_vectors, dim]")
    if method not in {"tq_mse", "tq_prod"}:
        raise ValueError(f"Unsupported method: {method}")
    if bit_budget <= 0:
        raise ValueError("bit_budget must be positive")

    n_vectors, dim = arr.shape
    rotation = random_orthogonal_matrix(dim=dim, seed=seed)
    rotated = rotate_vectors(arr, rotation)

    main_bits = max(1, int(np.floor(bit_budget)))
    residual_fraction = max(0.0, bit_budget - main_bits)
    levels = 2 ** main_bits
    importance = None
    if method == "tq_prod":
        importance = np.abs(rotated)

    codebook = train_scalar_codebook(
        rotated.reshape(-1),
        levels=levels,
        objective="prod" if method == "tq_prod" else "mse",
        importance=None if importance is None else importance.reshape(-1),
    )
    quantized = quantize_rows(rotated, codebook)
    coarse = codebook.dequantize(quantized)

    residual = rotated - coarse
    projected_dim = int(round(dim * residual_fraction))
    if projected_dim > 0:
        sketch = encode_residual(residual, projected_dim=projected_dim, seed=seed + 1)
        residual_hat = decode_residual(sketch)
    else:
        residual_hat = np.zeros_like(residual)

    reconstructed = rotate_vectors(coarse + residual_hat, rotation.T)

    # Count source storage, not the float64 working array used for computation.
    bytes_per_value = source_bytes_per_value or source.dtype.itemsize
    raw_bytes = float(n_vectors * dim * bytes_per_value)
    compressed_bits = (n_vectors * dim * main_bits) + (n_vectors * projected_dim)
    compressed_bytes = compressed_bits / 8.0
    metrics = compression_metrics(arr, reconstructed, queries=queries)

    return CompressionResult(
        method=method,
        bit_budget=bit_budget,
        raw_bytes=raw_bytes,
        compressed_bytes=compressed_bytes,
        reconstructed=reconstructed,
        metrics=metrics,
        codebook=codebook,
        residual_projected_dim=projected_dim,
    )
