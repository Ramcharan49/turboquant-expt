from __future__ import annotations

import numpy as np


def random_orthogonal_matrix(dim: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    basis = rng.standard_normal((dim, dim))
    q, r = np.linalg.qr(basis)
    sign = np.sign(np.diag(r))
    sign[sign == 0] = 1.0
    return q * sign


def rotate_vectors(vectors: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    arr = np.asarray(vectors, dtype=np.float64)
    return arr @ matrix
