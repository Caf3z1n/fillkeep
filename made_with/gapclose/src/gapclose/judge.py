"""A second opinion on holes that VC3D's GrowPatch already filled.

GrowPatch fills a hole in one way and `gapclose.close` in another. They share
the surface prediction and nothing else, so they rarely make the same mistake.
The score of a hole is the share of its vertices where the two land within
three voxels, plus the share that VC3D itself flags as supported (weak counts
half). The threshold was fixed on 240 sites and tested once on 338 others.
"""
import numpy as np
from scipy.ndimage import find_objects, label

from .close import MAX_ROWS
from .geometry import length
from .holes import NEAR, fill_one, find
from .tifxyz import present

KEEP = .777              # agreement + VC3D support, from 0 to 2
TESTED = (4, 24, 10, 40)  # shorter side from, to, longer side from, to
SUPPORTED, WEAK = 1, 2   # values of VC3D's inpaint_support.tif


def judge(grid, filled, support, volume, progress=None):
    """Return the mesh with the trusted fills only, and one report per hole."""
    ok = present(grid)
    if filled.shape != grid.shape or support.shape != ok.shape:
        raise ValueError("The mesh, the filled mesh and inpaint_support.tif need the same grid")
    given = present(filled)
    if not given[ok].all() or length(filled[ok] - grid[ok]).max() > .05:
        raise ValueError("The filled mesh moved known vertices, so it does not come from this mesh")
    names, _ = label(~ok)
    boxes = {b.id: b for b in find(grid, MAX_ROWS)[0]}
    out, reports = grid.copy(), []
    for i, where in enumerate(find_objects(names), 1):
        hole = names[where] == i
        if i not in boxes:                             # open to the outside
            continue
        r, c = where
        size = sorted(hole.shape)
        report = dict(id=i, vertices=int(hole.sum()), row=r.start, column=c.start, agree=0., reason="",
                      tested=TESTED[0] <= size[0] <= TESTED[1] and TESTED[2] <= size[1] <= TESTED[3])
        flags = support[where][hole]
        report["support"] = float(((flags == SUPPORTED).sum() + .5 * (flags == WEAK).sum()) / hole.sum())
        box = boxes[i]
        if not given[where][hole].all():
            report.update(score=0., status="rejected", reason="GrowPatch left part of the hole open")
        else:
            try:
                if box.reason:
                    raise ValueError(box.reason)
                patch, _, _ = fill_one(grid, box, volume)
                here = box.rows, box.columns
                mine = names[here] == i
                patch = patch[mine].astype(grid.dtype)
                close = present(patch) & (length(patch - filled[here][mine]) <= NEAR)
                report["agree"] = float(close.sum() / hole.sum())
            except ValueError as error:                # a missing chunk is one too
                report["reason"] = f"no second opinion: {error}"
            report["score"] = report["agree"] + report["support"]
            report["status"] = "filled" if report["score"] >= KEEP else "rejected"
        if report["status"] == "filled":
            out[where][hole] = filled[where][hole]
        reports.append(report)
        if progress:
            progress(report)
    if out[ok].tobytes() != grid[ok].tobytes():
        raise RuntimeError("A known vertex changed")
    return out, reports
