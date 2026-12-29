"""Step 3. Pull the joined patch onto the sheet without moving the known rows.

First, each vertex is compared with its neighbours: the shift that best aligns
their two sheet profiles is measured, and all shifts are solved together. Then
an elastic pass balances sheet evidence against even spacing and low bending.
"""
from functools import lru_cache

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d as gaussian
from scipy.optimize import minimize
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve

from .geometry import dot, length, normals, unit
from .volume import profiles

SUBDIVIDE = 4            # 20-voxel grid solved at 5 voxels
REACH = 65               # profile half length, voxels
LIMIT = 21.              # largest normal move, voxels


# --- neighbour alignment ----------------------------------------------------

def _subdivide(grid):
    k, (m, w) = SUBDIVIDE, grid.shape[:2]
    at = lambda n: np.arange((n - 1) * k + 1, dtype=float) / k
    fine = CubicSpline(np.arange(m), grid.astype(float), axis=0)(at(m))
    fine = CubicSpline(np.arange(w), fine, axis=1)(at(w)).astype("f4")
    fine[::k, ::k] = grid
    fixed = np.zeros(fine.shape[:2], bool)
    fixed[:2 * k + 1] = fixed[-(2 * k + 1):] = True
    return fine, fixed


def _edges(n, m):
    ids = np.arange(n * m).reshape(n, m)
    i = np.concatenate([ids[:-1].ravel(), ids[:, :-1].ravel()])
    j = np.concatenate([ids[1:].ravel(), ids[:, 1:].ravel()])
    return i, j


def _difference(i, j, size):
    row = np.repeat(np.arange(len(i)), 2)
    col = np.column_stack([i, j]).ravel()
    return coo_matrix((np.tile([-1., 1.], len(i)), (row, col)), shape=(len(i), size)).tocsr()


@lru_cache(12)
def _system(n, m, fixed):
    fixed = np.frombuffer(fixed, dtype=bool)
    moving = np.flatnonzero(~fixed)
    i, j = _edges(n, m)
    every = _difference(i, j, n * m)[:, moving]
    laplacian = every.T @ every
    use = ~(fixed[i] & fixed[j])
    i, j = i[use], j[use]
    difference = _difference(i, j, n * m)
    return moving, i, j, difference, difference[:, moving].tocsr(), (laplacian.T @ laplacian).tocsr()


def _recentre(scan, height, span):
    p = scan.shape[-1] // 2 + height[:, None] + np.arange(-span, span + 1, dtype=np.float32)
    y = p.astype(np.int32)
    row = np.arange(len(height))[:, None]
    return (scan[row, y] + (scan[row, y + 1] - scan[row, y]) * (p - y)).astype("f4")


def _shift(z, i, j, radius):
    """Sub-voxel shift that aligns the profiles of vertices i and j."""
    weight = np.exp(-.5 * (np.arange(-radius, radius + 1) / (radius * .75)) ** 2).astype("f4")
    offsets = np.arange(-3, 4)
    cost = []
    for step in offsets:
        first = z.shape[1] // 2 - radius - step // 2
        a = z[i, first:first + 2 * radius + 1]
        b = z[j, first + step:first + 2 * radius + 1 + step]
        apart = np.sum(((a - b) ** 2) * weight, 1)
        power = np.sum((a * a + b * b) * weight, 1)
        cost.append(apart / (.4 + power) ** .45 + .008 * step**2)
    cost = np.stack(cost, 1)
    best = cost.argmin(1)
    row = np.arange(len(i))
    low = cost[row, best]
    left = cost[row, np.maximum(best - 1, 0)]
    right = cost[row, np.minimum(best + 1, len(offsets) - 1)]
    curve = np.maximum(left + right - 2 * low, 1e-6)
    shift = offsets[best] + .5 * np.clip((left - right) / curve, -1., 1.)
    sharp = np.maximum(curve - .016, .0001)
    sharp = sharp / (np.median(sharp) + .002)
    return shift, np.clip(sharp, .03, 3.) ** .48 / (1 + 1.25 * low)


def align(grid, volume):
    """Move interior vertices along the normal so neighbouring profiles agree."""
    fine, fixed = _subdivide(grid)
    direction = normals(fine.astype(float))
    n, m = fine.shape[:2]
    scan = profiles(volume, fine, direction, REACH)
    scan = gaussian(scan, 1.4, axis=-1).reshape(n * m, -1)
    moving, i, j, D, A, bend = _system(n, m, fixed.tobytes())
    height = np.zeros(n * m)
    for radius in (25, 14):
        measured, trust = _shift(_recentre(scan, height, radius + 3), i, j, radius)
        rhs = D @ height + measured
        W = A.T @ diags(trust)
        hold = diags(np.full(len(moving), .0002))
        solved = spsolve((W @ A + .75 * bend + hold).tocsc(), W @ rhs)
        height[moving] += .65 * (solved - height[moving])
        height = np.clip(height, -LIMIT, LIMIT)
    moved = (fine + height.reshape(n, m, 1) * direction).astype(grid.dtype)
    if not np.isfinite(moved).all():
        raise ValueError("The alignment step diverged")
    return moved[::SUBDIVIDE, ::SUBDIVIDE].copy()


# --- elastic pass -----------------------------------------------------------

def _spacing(p):
    a, b = p[:3], p[-3:]
    dy = np.median(length(np.concatenate([np.diff(a, axis=0), np.diff(b, axis=0)])))
    dx = np.median(length(np.diff(np.vstack([a, b]), axis=1)))
    return [20 + .45 * (np.clip(d, 19.4, 20.7) - 20) for d in (dy, dx)]


def _observe(grid, volume, move=8, radius=12):
    """Where the sheet sits relative to each vertex, and how clearly."""
    direction = normals(grid)
    p = gaussian(profiles(volume, grid, direction, radius + move), 1.5, axis=-1)
    width = 2 * radius + 1
    windows = np.lib.stride_tricks.sliding_window_view(p, width, axis=-1)
    here = p[..., move:move + width]
    along = .5 * (np.roll(here, 1, axis=0) + np.roll(here, -1, axis=0))
    along[0], along[-1] = here[1], here[-2]
    across = .5 * (np.roll(here, 1, axis=1) + np.roll(here, -1, axis=1))
    across[:, 0], across[:, -1] = here[:, 1], here[:, -2]
    beside = .75 * along + .25 * across
    first, last = [gaussian(h.mean(0), 1.25, axis=0) for h in (here[:3], here[-3:])]
    t = np.linspace(0., 1., len(grid))[:, None, None]
    ends = first * (1 - t) + last * t

    def like(a):
        u = a[..., None, :]
        return 2 * np.sum(windows * u, -1) / (1. + np.sum(windows**2, -1) + np.sum(u * u, -1))

    s = np.arange(-move, move + 1)
    score = windows[..., radius] * (1. - .4 - .1) + .4 * like(beside) + .1 * like(ends) - .006 * (s * s)
    w = np.exp(12. * (score - score.max(-1, keepdims=True)))
    offset = w @ s / w.sum(-1)
    clear = np.clip(windows[..., radius].max(-1) * 1.75, .10, 1.)
    return grid + offset[..., None] * direction, direction, clear


def _elastic(current, start, observed):
    dy, dx = _spacing(current)
    diagonal = np.hypot(dy, dx)
    springs = ((np.s_[1:], np.s_[:-1], dy, 1.), (np.s_[:, 1:], np.s_[:, :-1], dx, 1.),
               (np.s_[1:, 1:], np.s_[:-1, :-1], diagonal, .5),
               (np.s_[1:, :-1], np.s_[:-1, 1:], diagonal, .5))
    target = np.array(start, dtype=float)
    g = current.astype("f8").copy()
    free = np.s_[3:-3]
    surface, direction, clear = observed

    def energy(variables):
        g[free] = variables.reshape(g[free].shape)
        away = g - target
        value = .0025 * (away * away).sum()
        grad = .0025 * away
        for a, b, rest, k in springs:
            u = g[a] - g[b]
            r = np.sqrt(dot(u, u) + 1e-12)
            value += k * ((r - rest) * (r - rest)).sum()
            pull = u * (k * (r - rest) / r)[..., None]
            grad[a] += pull
            grad[b] -= pull
        for u, d in ((g, grad), (g.transpose(1, 0, 2), grad.transpose(1, 0, 2))):
            z = u[2:] + u[:-2] - 2 * u[1:-1]
            value += .018 * (z * z).sum()
            d[2:] += .018 * z
            d[:-2] += .018 * z
            d[1:-1] -= 2 * .018 * z
        miss = dot(g - surface, direction)
        cost = .21 * clear * miss
        value += (miss * cost).sum()
        grad += cost[..., None] * direction
        return value * .5, np.array(grad[free].ravel())

    fit = minimize(energy, g[free].ravel().copy(), method="L-BFGS-B", jac=True,
                   options=dict(maxiter=20, maxcor=9, ftol=1e-8, gtol=1e-6))
    g[free] = fit.x.reshape(g[free].shape)
    if not np.isfinite(g).all():
        raise ValueError("The elastic pass diverged")
    return g.astype("f4")


def settle(grid, volume, amount=.5, passes=2):
    """Half of the move proposed by two elastic passes."""
    smooth = grid
    for _ in range(passes):
        smooth = _elastic(smooth, grid, _observe(smooth, volume))
    out = (np.asarray(grid, dtype=np.float32) * (1. - amount) + smooth * amount).astype("f4")
    out[:3], out[-3:] = grid[:3], grid[-3:]
    return out
