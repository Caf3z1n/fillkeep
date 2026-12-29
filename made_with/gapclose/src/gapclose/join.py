"""Step 2. Join the two fronts by blending their directions, not positions.

Averaging two positions that sit on slightly different heights bends the sheet
in the middle. Averaging the steps and integrating them spreads the remaining
mismatch evenly across the gap.
"""
import numpy as np

from .geometry import unit


def join(front, back, rows, power=2.):
    """`front` and `back` both grow into the gap, each from three known rows."""
    x0, x1 = front[2].astype(float), back[2].astype(float)
    t = np.arange(1, rows + 1)[:, None, None] / (rows + 1)
    s = (np.arange(rows + 1) + .5)[:, None, None] / (rows + 1)
    forward = np.diff(front[2:rows + 4], axis=0)
    backward = -np.diff(back[2:rows + 4], axis=0)[::-1]
    a = s**power / ((1 - s)**power + s**power)
    step = unit(forward * (1 - a) + backward * a) * 20.
    miss = (x1 - x0) - step.sum(0)
    middle = x0 + np.cumsum(step, axis=0)[:-1] + t * miss
    return np.vstack([front[:3], middle.astype("f4"), back[:3][::-1]])
