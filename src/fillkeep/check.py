"""One number per filled hole, from two things that are already there.

VC3D marks every inpainted vertex as supported, weak or unsupported by the surface prediction. Where the
prediction is thin, it marks right fills as unsupported too. A thin plate through the known vertices knows
nothing of the prediction. A fill that both the plate and the flags doubt is refused. One that either of
them backs fully enough is kept.
"""
import numpy as np
from scipy.ndimage import find_objects, label

from .plate import plate

NEAR, KEEP, MARGIN = 3., .86, 9     # voxels, limit of the score, known vertices used around a hole
SUPPORTED, WEAK = 1, 2              # values of VC3D's inpaint_support.tif
TESTED = 64                         # longer side of the largest hole in the tests, in vertices


def present(grid):
    return np.isfinite(grid).all(-1) & (grid > 0).all(-1)


def score(filled, smooth, support):
    """Share of the vertices near the plate, and the share backed by VC3D (weak counts half)."""
    apart = np.linalg.norm(filled.astype(float) - smooth, axis=-1)
    return float((apart <= NEAR).mean()), float(((support == SUPPORTED).sum() + .5 * (support == WEAK).sum()) / len(support))


def check(grid, filled, support):
    """Return the mesh with the fills worth keeping, and one report per enclosed hole."""
    ok, given = present(grid), present(filled)
    if filled.shape != grid.shape or support.shape != ok.shape:
        raise ValueError("The mesh, the filled mesh and inpaint_support.tif need the same grid")
    if not given[ok].all() or np.abs(filled[ok] - grid[ok]).max(initial=0) > .05:
        raise ValueError("The filled mesh moved known vertices, so it does not come from this mesh")
    names, _ = label(~ok)
    out, reports = grid.copy(), []
    for i, (r, c) in enumerate(find_objects(names), 1):
        if not (r.start and c.start and r.stop < ok.shape[0] and c.stop < ok.shape[1]):
            continue                                   # open to the outside
        wide = np.s_[max(r.start - MARGIN, 0):r.stop + MARGIN, max(c.start - MARGIN, 0):c.stop + MARGIN]
        hole = names[wide] == i
        report = dict(id=i, vertices=int(hole.sum()), row=r.start, column=c.start, plate=0., support=0.,
                      tested=max(r.stop - r.start, c.stop - c.start) <= TESTED, reason="")
        if given[wide][hole].all():
            smooth = plate(np.where(ok[wide][..., None], grid[wide], 0.), ~ok[wide])
            report["plate"], report["support"] = score(filled[wide][hole], smooth[hole], support[wide][hole])
        else:
            report["reason"] = "GrowPatch left part of the hole open"
        report["score"] = report["plate"] + report["support"]
        report["status"] = "kept" if report["score"] >= KEEP - 1e-9 and not report["reason"] else "refused"
        if report["status"] == "kept":
            out[wide][hole] = filled[wide][hole]
        reports.append(report)
    return out, reports
