"""Close one gap between two complete three-row supports."""
import numpy as np

from .finish import align, settle
from .geometry import dot, length, normals, unit
from .join import join
from .track import grow

MAX_ROWS = 24


def check_supports(first, last, rows):
    """Raise when the two sides cannot belong to one gap of `rows` rows."""
    for s in (first, last):
        if (s.ndim != 3 or s.shape[0] != 3 or s.shape[1] < 5 or s.shape[2] != 3
                or s.dtype != np.float32 or not np.isfinite(s).all() or (s <= 0).any()):
            raise ValueError("Each side needs three complete rows of at least five vertices")
        for axis in (0, 1):
            if not 15 <= np.median(length(np.diff(s, axis=axis))) <= 25:
                raise ValueError("The vertices next to the gap are not 20 voxels apart")
    if first.shape != last.shape:
        raise ValueError("The two sides have different widths")
    if not 1 <= rows <= MAX_ROWS:
        raise ValueError(f"The gap must have 1 to {MAX_ROWS} rows")
    chord = last[0].astype(float) - first[-1]
    ahead = unit(chord)
    if (np.median(dot(unit(first[-1] - first[-2]), ahead)) < 0
            or np.median(dot(unit(last[1] - last[0]), ahead)) < 0):
        raise ValueError("The two sides do not face each other")
    if np.median(dot(unit(np.gradient(first[-1], axis=0)), unit(np.gradient(last[0], axis=0)))) < 0:
        raise ValueError("The columns of the two sides run in opposite directions")
    if np.quantile(length(chord) / ((rows + 1) * 20.), .9) > 1.15:
        raise ValueError("The two sides are too far apart for the missing rows")


def close(first, last, volume, rows):
    """Return the patch (supports included) and how far apart the two fronts were.

    `first` and `last` are given in mesh order: the last row of `first` and the
    first row of `last` touch the gap. The supports come back unchanged.
    """
    check_supports(first, last, rows)
    front = grow(first, volume, rows + 1)
    back = grow(last[::-1].copy(), volume, rows + 1)
    patch = settle(align(join(front, back, rows), volume), volume)
    if patch[:3].tobytes() != first.tobytes() or patch[-3:].tobytes() != last.tobytes():
        raise RuntimeError("A known vertex moved")
    if (patch <= 0).any() or (patch >= volume.shape).any():
        raise ValueError("The patch leaves the scanned volume")
    direction = normals(patch.astype(float))[3:-3]
    apart = front[3:rows + 3].astype(float) - back[3:rows + 3][::-1]
    return patch, np.abs(dot(apart, direction)).astype("f4")
