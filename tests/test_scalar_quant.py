import numpy as np

from turboquant.scalar_quant import ScalarCodebook, quantize_rows, train_scalar_codebook


def test_scalar_codebook_is_monotonic_and_round_trips_shape() -> None:
    rows = np.array(
        [
            [-1.0, -0.5, 0.25, 1.5],
            [-0.9, -0.4, 0.2, 1.4],
        ],
        dtype=np.float64,
    )

    codebook = train_scalar_codebook(rows.ravel(), levels=4, objective="mse")
    quantized = quantize_rows(rows, codebook)
    restored = codebook.dequantize(quantized)

    assert isinstance(codebook, ScalarCodebook)
    assert np.all(np.diff(codebook.centroids) >= 0)
    assert quantized.shape == rows.shape
    assert restored.shape == rows.shape

