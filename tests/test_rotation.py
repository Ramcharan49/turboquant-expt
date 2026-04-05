import numpy as np

from turboquant.rotation import random_orthogonal_matrix, rotate_vectors


def test_random_rotation_preserves_l2_norm() -> None:
    matrix = random_orthogonal_matrix(dim=8, seed=3)
    vectors = np.arange(16, dtype=np.float64).reshape(2, 8)

    rotated = rotate_vectors(vectors, matrix)

    np.testing.assert_allclose(
        np.linalg.norm(rotated, axis=-1),
        np.linalg.norm(vectors, axis=-1),
        rtol=1e-7,
        atol=1e-7,
    )

