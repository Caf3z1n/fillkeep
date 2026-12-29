"""Step 1. Grow a complete row of vertices into the gap.

Every column looks ahead along 13 directions. A direction scores well when the
pattern of sheets around it still looks like the pattern the row came from.
Neighbouring columns are solved together, so the row moves as one sheet.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d as gaussian

from .geometry import dot, unit
from .volume import profiles

RADIUS = 16                              # voxels compared on each side of the sheet
SLOPES = np.arange(-6, 7)                # tenths of a unit slope
AHEAD = np.arange(1, 7) * .25            # look-ahead, in units of 10 voxels
MARGIN = int(np.ceil(abs(SLOPES * AHEAD[:, None]).max())) + 6
CENTRE, RECENT, SEED = .2, .6, .2        # reward weights
LINK, PULL = 1.5, .48                    # agreement between neighbouring columns


def _similarity(template, signal):
    """Weighted soft Dice of one profile against every offset of another."""
    weight = np.exp(-.5 * (np.arange(-RADIUS, RADIUS + 1) / 9.) ** 2)
    windows = np.lib.stride_tricks.sliding_window_view(signal, 2 * RADIUS + 1, axis=-1)
    a = template[:, None, None, :]
    return (2 * ((a * windows) @ weight)) / (1 + (a * a + windows * windows) @ weight)


def _interpolate(a, position):
    index = np.floor(position).astype(int)
    t = position - index
    return (np.take_along_axis(a, index, -1) * (1 - t)
            + np.take_along_axis(a, index + 1, -1) * t)


def _solve_row(unary, tangent, normal):
    """Best score of the whole row for each direction of each column (exact)."""
    direction = tangent[:, None] + normal[:, None] * (SLOPES / 10.)[:, None]
    diff = direction[1:, None] - direction[:-1, :, None]
    cost = LINK * dot(diff, diff)
    result = unary.copy()
    for order in (1, -1):
        local, total = unary[::order], result[::order]
        edge = cost if order == 1 else cost[::-1].transpose(0, 2, 1)
        incoming = 0
        for j, pair in enumerate(edge):
            incoming = ((local[j] + incoming)[:, None] - pair).max(axis=0)
            total[j + 1] += incoming
    return result


def _peak(values):
    i = values.argmax(axis=1)
    row = np.arange(len(i))
    left, top, right = [values[row, (i + j).clip(0, len(SLOPES) - 1)] for j in (-1, 0, 1)]
    offset = (right - left) / np.maximum(2 * top - left - right, 1e-6)
    return SLOPES[i] + .5 * np.clip(offset, -1, 1)


def _grow_block(seed, volume, rows):
    """Add up to eight rows after three known ones, five voxels at a time."""
    x = seed[-1].astype(np.float64)
    heading = unit(.8 * (x - seed[1]) + .2 * (seed[1] - seed[0]))
    basis = np.cross(np.gradient(seed, axis=0), np.gradient(seed, axis=1))
    if (np.linalg.norm(basis, axis=-1) < 1).any():
        raise ValueError("The three starting rows are degenerate")
    known = gaussian(profiles(volume, seed, unit(basis), RADIUS), 1.45, axis=-1)
    recent = known[-1]
    start = gaussian(.5 * known[-1] + .3 * known[1] + .2 * known[0], 1.4, axis=-2, mode="nearest")
    depth = np.arange(-RADIUS, RADIUS + 1)
    near = start * np.exp(-.5 * (depth / 4.5) ** 2)
    shift = .8 * np.clip((near @ depth) / (.1 + near.sum(axis=-1)), -5, 5)
    rays = SLOPES * AHEAD[:, None]
    out = []
    for j in range(rows * 4):
        lateral = unit(np.gradient(x, axis=0))
        normal = unit(np.cross(heading, lateral))
        points = x[:, None] + 10 * AHEAD[:, None] * heading[:, None]
        field = gaussian(profiles(volume, points, normal[:, None], RADIUS + MARGIN), 1.45, axis=-1)
        reward = CENTRE * _interpolate(field, RADIUS + MARGIN + rays + shift[:, None, None])
        reward += RECENT * _interpolate(_similarity(recent, field), MARGIN + rays[None])
        reward += SEED * _interpolate(_similarity(start, field), MARGIN + rays[None])

        ahead = x + 10 * heading
        bend = np.zeros(len(x))
        bend[1:-1] = dot(.5 * (ahead[2:] + ahead[:-2]) - ahead[1:-1], normal[1:-1])
        target = PULL * bend.clip(-8, 8)
        unary = reward.mean(1) - .01 * (SLOPES - target[:, None]) ** 2
        slope = _peak(_solve_row(unary, heading, normal))

        step = unit(heading + slope[:, None] * normal * .1)
        x = x + 5 * step
        heading = unit(.45 * heading + .55 * step)
        heading = unit(.85 * heading + .15 * gaussian(heading, 1, axis=-2, mode="nearest"))
        heading = unit(heading - .18 * dot(heading, lateral)[:, None] * lateral)
        seen = gaussian(profiles(volume, x, normal, RADIUS), 1.45, axis=-1)
        recent = .25 * recent + .75 * seen
        if j % 4 == 3:
            out.append(x)
    grown = np.array(out, dtype=np.float32)
    if not np.isfinite(grown).all() or (grown < 0).any() or (grown >= volume.shape).any():
        raise ValueError("The search left the scanned volume")
    return grown


def grow(seed, volume, rows):
    """Continue three complete rows for `rows` more, restarting every eight."""
    grid = np.array(seed, copy=True)
    for done in range(0, rows, 8):
        grid = np.concatenate([grid, _grow_block(grid[-3:], volume, min(8, rows - done))])
    return grid
