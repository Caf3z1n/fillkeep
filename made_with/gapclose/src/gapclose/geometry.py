"""Small vector helpers shared by every step. Coordinates are ZYX voxels."""
import numpy as np


def length(a):
    return np.linalg.norm(a, axis=-1)


def unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-8)


def dot(a, b):
    return np.sum(a * b, axis=-1)


def normals(grid):
    """Unit normal at every vertex of a (rows, columns, 3) grid."""
    return unit(np.cross(*np.gradient(grid, axis=(0, 1))))
