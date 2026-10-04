import numpy as np
import pytest

from turboquant.turboquant import compress_vectors


def test_compress_vectors_reduces_byte_count_and_returns_metrics() -> None:
    vectors = np.array(
        [
            [2.0, 0.1, -0.2, 0.3],
            [1.8, 0.0, -0.1, 0.2],
            [2.2, 0.2, -0.3, 0.1],
        ],
        dtype=np.float64,
    )

    result = compress_vectors(vectors, bit_budget=2.5, method="tq_prod", seed=13)

    assert result.reconstructed.shape == vectors.shape
    assert result.compressed_bytes < result.raw_bytes
    assert result.metrics["mse"] >= 0.0
    assert "attention_dot_mae" in result.metrics


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
@pytest.mark.parametrize("method", ["tq_mse", "tq_prod"])
def test_compress_vectors_counts_original_dtype_bytes(dtype, method: str) -> None:
    vectors = np.arange(12, dtype=dtype).reshape(3, 4)

    result = compress_vectors(vectors, bit_budget=2.5, method=method, seed=13)

    assert result.raw_bytes == vectors.nbytes
    assert result.reconstructed.dtype == np.float64


def test_compress_vectors_honors_source_byte_override() -> None:
    # KV extraction converts tensors to float64 while retaining their source size.
    vectors = np.arange(12, dtype=np.float64).reshape(3, 4)

    result = compress_vectors(
        vectors,
        bit_budget=2.5,
        method="tq_prod",
        seed=13,
        source_bytes_per_value=2,
    )

    assert result.raw_bytes == vectors.size * 2
