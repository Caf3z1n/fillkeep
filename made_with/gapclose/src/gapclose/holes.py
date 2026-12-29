"""Find holes in a mesh, fill them, and check each fill on vertices it never saw.

A natural hole is rarely a rectangle. The method works on the smallest
rectangle around it, widened by two columns on each side, and only needs three
complete rows before and after that rectangle. Vertices that already exist
inside the rectangle are hidden from the method. They are kept as they are, and
the distance to them is the check.
"""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import find_objects, label

from .close import MAX_ROWS, close
from .geometry import dot, length, normals
from .tifxyz import present
from .volume import MissingChunk

NEAR, FAR = 3., 10.      # voxels
MIN_ROWS = 10            # shorter gaps are better served by smooth interpolation
SIDE = 2                 # known columns added on each side as a check


@dataclass
class Box:
    """A hole and the rectangle the method works on, in (row, column) order."""
    id: int
    vertices: int
    rows: slice
    columns: slice
    along: str           # axis the two fronts travel along: "rows" or "columns"
    reason: str = ""     # why it cannot be attempted, empty when it can

    @property
    def span(self):
        s = self.rows if self.along == "rows" else self.columns
        return s.stop - s.start


def _fit(ok, rows, columns, along, limit):
    """The rectangle for one travel direction, or None when support is missing."""
    if along == "columns":
        found = _fit(ok.T, columns, rows, "rows", limit)
        return found and found[::-1]
    n, m = ok.shape
    if rows.stop - rows.start > limit or rows.start < 3 or rows.stop + 3 > n:
        return None

    def supported(a, b):
        return (0 <= a and b <= m and ok[rows.start - 3:rows.start, a:b].all()
                and ok[rows.stop:rows.stop + 3, a:b].all())

    for side in range(SIDE, -1, -1):
        a, b = columns.start - side, columns.stop + side
        while b - a < 5 and (supported(a - 1, b) or supported(a, b + 1)):
            a, b = (a - 1, b) if supported(a - 1, b) else (a, b + 1)
        if b - a >= 5 and supported(a, b):
            return rows, slice(a, b)
    return None


def find(grid, limit=MAX_ROWS, shortest=1):
    """List every enclosed hole. Holes open to the outside are not included."""
    ok = present(grid)
    names, _ = label(~ok)
    out = []
    for i, where in enumerate(find_objects(names), 1):
        r, c = where
        if r.start == 0 or c.start == 0 or r.stop == ok.shape[0] or c.stop == ok.shape[1]:
            continue
        size = int((names[where] == i).sum())
        options = []
        for along in ("rows", "columns"):
            fit = _fit(ok, r, c, along, limit)
            if fit:
                options.append(Box(i, size, *fit, along))
        if options:
            best = min(options, key=lambda b: b.span)
            if best.span < shortest:
                best.reason = "short gap, use smooth interpolation"
            out.append(best)
        else:
            long = min(r.stop - r.start, c.stop - c.start) > limit
            out.append(Box(i, size, r, c, "rows", "wider than the limit" if long else
                           "no complete three-row support on two opposite sides"))
    return out, names


def fill_one(grid, box, volume):
    """Close the rectangle of `box`. Only its two supports are ever read."""
    turn = box.along == "columns"
    r, c = (box.columns, box.rows) if turn else (box.rows, box.columns)
    work = grid.swapaxes(0, 1) if turn else grid
    first = work[r.start - 3:r.start, c].copy()
    last = work[r.stop:r.stop + 3, c].copy()
    patch, apart = close(first, last, volume, r.stop - r.start)
    direction = normals(patch.astype(float))[3:-3]
    patch = patch[3:-3]
    if turn:
        patch, apart, direction = [a.swapaxes(0, 1) for a in (patch, apart, direction)]
    return patch, apart, direction


def check(patch, direction, known, ok):
    """Distance, along the patch normal, to vertices the method never saw."""
    if not ok.any():
        return dict(checked=0)
    d = np.abs(dot(known[ok].astype(float) - patch[ok], direction[ok]))
    return dict(checked=int(ok.sum()), check_median=float(np.median(d)),
                check_near=float((d <= NEAR).mean()), check_far=float((d > FAR).mean()))


def verdict(report):
    """Fixed rule. `filled` still means "please look at it", not "correct"."""
    if report["checked"] < 5:
        return "unchecked"
    return "filled" if report["check_near"] >= .8 and report["check_far"] == 0 else "rejected"


def spacing_is_sane(patch):
    return all(((d := length(np.diff(patch, axis=a))) > 8).all() and (d < 32).all()
               for a in (0, 1) if patch.shape[a] > 1)


def fill(grid, volume, limit=MAX_ROWS, shortest=MIN_ROWS, progress=None):
    """Return a filled copy and one report per hole. Known vertices never change."""
    boxes, names = find(grid, limit, shortest)
    ok = present(grid)
    out, reports = grid.copy(), []
    for box in boxes:
        report = dict(id=box.id, vertices=box.vertices, along=box.along, gap=box.span,
                      row=box.rows.start, column=box.columns.start)
        if box.reason:
            report.update(status="skipped", reason=box.reason)
        else:
            try:
                patch, apart, direction = fill_one(grid, box, volume)
            except (MissingChunk, ValueError) as error:
                report.update(status="skipped", reason=str(error))
            else:
                here = (box.rows, box.columns)
                report.update(check(patch, direction, grid[here], ok[here]),
                              fronts_apart=float(np.median(apart)))
                report["status"] = verdict(report)
                if report["status"] == "filled" and not spacing_is_sane(patch):
                    report["status"] = "rejected"
                if report["status"] == "filled":
                    hole = names[here] == box.id
                    out[here][hole] = patch[hole]
        reports.append(report)
        if progress:
            progress(report)
    if out[ok].tobytes() != grid[ok].tobytes():
        raise RuntimeError("A known vertex changed")
    return out, reports


def apply(grid, filled, rows):
    """Keep the holes a person accepted. The rest stay open, and known vertices never change."""
    ok = present(grid)
    if filled.shape != grid.shape or filled[ok].tobytes() != grid[ok].tobytes():
        raise ValueError("The filled mesh does not come from this mesh")
    names, _ = label(~ok)
    out, count = grid.copy(), dict(accepted=0, rejected=0, undecided=0)
    for row in rows:
        if row["status"] != "filled":
            if row["decision"].strip():
                raise ValueError(f"Hole {row['id']} was not filled, so it cannot be decided")
            continue
        decision = row["decision"].strip().lower()
        if decision not in ("accept", "reject", ""):
            raise ValueError(f"Hole {row['id']}: write accept or reject, not {decision!r}")
        if decision == "accept":
            hole = names == int(row["id"])
            if not hole.any() or not present(filled)[hole].all():
                raise ValueError(f"Hole {row['id']} is not in this mesh")
            out[hole] = filled[hole]
        count[{"accept": "accepted", "reject": "rejected", "": "undecided"}[decision]] += 1
    return out, count
