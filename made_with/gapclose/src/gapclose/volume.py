"""Exact, cached reads of a surface-prediction Zarr (v2, uint8, ZYX).

A missing chunk is an error. It is never read as empty papyrus.
"""
from functools import lru_cache
import math

import numpy as np


class MissingChunk(ValueError):
    """The surface prediction has no stored data where the method needs it."""


class SurfacePrediction:
    """One resolution level of a local OME-Zarr v2 surface prediction."""

    def __init__(self, level, cache_blocks=48):
        import zarr
        from numcodecs import blosc
        blosc.set_nthreads(1)
        self.array = zarr.open_array(str(level), mode="r")
        if self.array.ndim != 3 or self.array.dtype != np.uint8:
            raise ValueError("Expected a 3-D uint8 ZYX surface prediction")
        self.shape = self.array.shape
        self.chunks = self.array.chunks
        slots = min(cache_blocks, max(1, 432 * 1024**2 // math.prod(self.chunks)))
        self.block = lru_cache(slots)(self._load)

    def _load(self, index):
        key = self.array._chunk_key(index)
        try:
            data = self.array.chunk_store[key]
        except KeyError as exc:
            raise MissingChunk(f"Surface prediction chunk {key} is not available") from exc
        return self.array._decode_chunk(data)


class ArrayPrediction:
    """The same interface over an in-memory array. Used by the tests."""

    def __init__(self, data, chunks=(64, 64, 64)):
        self.data, self.shape, self.chunks = data, data.shape, chunks

    def block(self, index):
        start = [i * n for i, n in zip(index, self.chunks)]
        part = self.data[tuple(slice(a, a + n) for a, n in zip(start, self.chunks))]
        out = np.zeros(self.chunks, self.data.dtype)
        out[tuple(slice(n) for n in part.shape)] = part
        return out


def occupancy(volume, points):
    """Nearest-voxel surface occupancy (0 or 1) at an array of ZYX points."""
    shape, step = np.asarray(volume.shape), np.asarray(volume.chunks)
    p = np.rint(points.reshape(-1, 3)).astype(np.int64)
    if (p < 0).any() or (p >= shape).any():
        raise ValueError("The search leaves the scanned volume")
    chunk = p // step
    label = np.ravel_multi_index(chunk.T, (shape + step - 1) // step)
    order = np.argsort(label, kind="stable")
    cuts = np.flatnonzero(np.diff(label[order])) + 1
    out = np.empty(len(p), np.float32)
    for part in np.split(order, cuts):
        index = chunk[part[0]]
        block = volume.block(tuple(int(i) for i in index))
        out[part] = block[tuple((p[part] - index * step).T)] > 127
    return out.reshape(points.shape[:-1])


def profiles(volume, points, direction, radius):
    """Occupancy along a segment of 2 * radius + 1 voxels through each point."""
    axis = np.arange(-radius, radius + 1, dtype="f4")
    return occupancy(volume, points[..., None, :] + axis[:, None] * direction[..., None, :])
