import numpy as np
from numpy.typing import NDArray

Vec = NDArray[np.float64]
EPS = 1e-4


def dot(a: Vec, b: Vec) -> Vec:
    return np.asarray(np.einsum("...i,...i->...", a, b))


def normalize(a: Vec) -> Vec:
    length = np.sqrt(dot(a, a))[..., None]
    return np.asarray(a / np.maximum(length, 1e-15))
