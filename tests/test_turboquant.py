import numpy as np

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

