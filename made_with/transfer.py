"""Fill a hole of one published mesh with sheet that another published mesh already traced.

Nothing is predicted. The vertices of the hole start on a smooth surface through the known
rim, slide along its normals onto the other mesh, and are re-spaced. The small offset between
the two meshes at the rim is carried into the hole so that the seam is continuous.
"""
import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt
from scipy.spatial import cKDTree

REACH, RIM, SHARE = 40., 3., .8


def present(grid):
    return (grid > 0).all(-1)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def normals(p):
    return unit(np.cross(np.gradient(p, axis=0), np.gradient(p, axis=1)))


class Sheet:
    """A mesh as points every quarter cell, with normals, for repeated projections."""

    def __init__(self, grid, k=4):
        ok = present(grid)
        i, j = np.nonzero(ok[:-1, :-1] & ok[1:, :-1] & ok[:-1, 1:] & ok[1:, 1:])
        a, b, c, d = (grid[i + x, j + y].astype(float) for x, y in ((0, 0), (1, 0), (0, 1), (1, 1)))
        points, sides = [], []
        for u in (np.arange(k) + .5) / k:
            for v in (np.arange(k) + .5) / k:
                points.append(a * (1 - u) * (1 - v) + b * u * (1 - v) + c * (1 - u) * v + d * u * v)
                sides.append(np.cross((b - a) * (1 - v) + (d - c) * v, (c - a) * (1 - u) + (d - b) * u))
        self.points = np.concatenate(points) if len(i) else np.zeros((0, 3))
        self.sides = unit(np.concatenate(sides)) if len(i) else np.zeros((0, 3))
        self.tree = cKDTree(self.points) if len(i) else None

    def offset(self, p, n, steps=6, reach=9.):
        """Signed distance along n from p to the sheet. NaN when it is not met nearby."""
        s, good = np.zeros(len(p)), np.ones(len(p), bool)
        for _ in range(steps):
            q = p + s[:, None] * n
            d, k = self.tree.query(q)
            side, slope = self.sides[k], (self.sides[k] * n).sum(-1)
            good &= np.abs(slope) > .5
            s = s + np.where(good, ((self.points[k] - q) * side).sum(-1) / np.where(good, slope, 1.), 0.)
        q = p + s[:, None] * n
        d, _ = self.tree.query(q)
        return np.where(good & (d <= 4.) & (np.abs(s) <= reach), s, np.nan)


def transfer(grid, hidden, sheet, plate):
    """Return the filled grid and a report, or None and the reason.

    `plate(grid, hidden)` is the smooth start surface through every known vertex.
    """
    ok = present(grid) & ~hidden
    base = plate(np.where(ok[..., None], grid, 0.), ~ok).astype(float)
    n = normals(base)
    at_rim = np.full(hidden.shape, np.nan)
    ring = binary_dilation(hidden, np.ones((3, 3)), 2) & ok
    at_rim[ring] = sheet.offset(base[ring], n[ring])
    met = np.isfinite(at_rim[ring])
    close = met & (np.abs(np.nan_to_num(at_rim[ring], nan=99)) <= RIM)
    report = dict(rim=float(close.mean()), rim_median=float(np.median(np.abs(at_rim[ring][met]))) if met.any() else np.nan)
    if report["rim"] < SHARE:
        return None, dict(report, reason="the other mesh leaves this sheet at the rim")
    # March inwards: each vertex starts from the offsets already found next to it.
    s = np.where(ring & np.isfinite(at_rim), at_rim, np.nan)
    depth = distance_transform_edt(hidden)
    todo = np.argwhere(hidden)
    for r, c in todo[np.argsort(depth[hidden], kind="stable")]:
        w = np.s_[max(r - 2, 0):r + 3, max(c - 2, 0):c + 3]
        start = np.nanmean(s[w]) if np.isfinite(s[w]).any() else np.nan
        if not np.isfinite(start):
            return None, dict(report, reason="no path from the rim")
        more = sheet.offset((base[r, c] + start * n[r, c])[None], n[r, c][None])[0]
        if not np.isfinite(more) or abs(start + more) > REACH:
            return None, dict(report, reason="the other mesh is open here too")
        s[r, c] = start + more
    p = base.copy()
    p[hidden] += s[hidden][:, None] * n[hidden]
    for _ in range(12):                               # even out the spacing, staying on the sheet
        mean = .25 * (np.roll(p, 1, 0) + np.roll(p, -1, 0) + np.roll(p, 1, 1) + np.roll(p, -1, 1))
        side = normals(p)
        move = (mean - p)[hidden]
        move -= (move * side[hidden]).sum(-1)[:, None] * side[hidden]
        q = p[hidden] + .7 * move
        back = sheet.offset(q, side[hidden])
        if not np.isfinite(back).all():
            return None, dict(report, reason="lost the sheet while spacing")
        p[hidden] = q + back[:, None] * side[hidden]
    # Carry the rim offset inwards, fading smoothly.
    gap = np.where(ring & np.isfinite(at_rim), -at_rim, 0.)
    known = ring & np.isfinite(at_rim)
    field = plate(np.repeat(gap[..., None], 3, -1), ~known)[..., 0]
    field = np.clip(field, -RIM, RIM)
    p[hidden] += field[hidden][:, None] * normals(p)[hidden]
    out = grid.copy()
    out[hidden] = p[hidden]
    done = present(out)
    for axis in (0, 1):
        step = np.linalg.norm(np.diff(out, axis=axis), axis=-1)
        both = done[1:] & done[:-1] if axis == 0 else done[:, 1:] & done[:, :-1]
        new = hidden[1:] | hidden[:-1] if axis == 0 else hidden[:, 1:] | hidden[:, :-1]
        if ((step < 8) | (step > 32))[both & new].any():
            return None, dict(report, reason="uneven spacing")
    return out, dict(report, reason="", depth=float(np.abs(s[hidden]).max()))
