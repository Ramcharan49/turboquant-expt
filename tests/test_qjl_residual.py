import numpy as np

from turboquant.qjl_residual import QJLResidualSketch, decode_residual, encode_residual


def test_qjl_sketch_round_trip_preserves_shape_and_reports_bytes() -> None:
    residual = np.linspace(-1.0, 1.0, 24, dtype=np.float64).reshape(3, 8)
    sketch = encode_residual(residual, projected_dim=4, seed=5)
    restored = decode_residual(sketch)

    assert isinstance(sketch, QJLResidualSketch)
    assert sketch.projected_dim == 4
    assert sketch.bytes_used == (3 * 4) / 8
    assert restored.shape == residual.shape

