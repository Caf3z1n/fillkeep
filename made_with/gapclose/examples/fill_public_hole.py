"""Fill one natural hole of a published mesh and draw it before and after.

    python examples/fill_public_hole.py --work data
    python examples/fill_public_hole.py --work data --scroll PHerc1447 --number 1

Downloads about 200 MB the first time. The figure shows, for the same place: the mesh with
its hole, a smooth interpolation, the gapclose patch, all with the scan flattened on them,
then an untouched XY slice and a cut across the hole with the traces drawn on top.
Data: Vesuvius Challenge open data, see https://scrollprize.org/data
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import zarr
from scipy.interpolate import RectBivariateSpline
from scipy.ndimage import map_coordinates

from gapclose import holes, tifxyz
from public_benchmark import SCANS, meshes, plate
from public_data import PublicPrediction, fetch

VOLUMES = {"PHerc0814": "PHerc0814/volumes/20250804134230-9.362um-1.2m-113keV-masked.zarr/0/",
           "PHerc1447": "PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr/0/"}
ORANGE, BLUE = "#e8a33d", "#4aa3df"
MICRONS = {"PHerc0814": 9.362, "PHerc1447": 8.64}


def scan(prefix, cache, points):
    """Trilinear scan values at ZYX points, downloading the chunks they touch."""
    root = Path(cache) / prefix.strip("/").replace("/", "_")
    fetch(prefix + ".zarray", root / ".zarray")
    a = zarr.open_array(str(root), mode="r")
    low = np.maximum(np.floor(points.reshape(-1, 3).min(0)).astype(int) - 1, 0)
    high = np.minimum(np.ceil(points.reshape(-1, 3).max(0)).astype(int) + 2, a.shape)
    keys = np.unique(np.floor(points.reshape(-1, 3)).astype(int) // a.chunks, axis=0)
    keys = np.unique(np.concatenate([keys + d for d in np.ndindex(2, 2, 2)]), axis=0)
    keys = [k for k in keys if ((k * a.chunks < high) & ((k + 1) * a.chunks > low)).all()]
    from concurrent.futures import ThreadPoolExecutor

    def get(k):
        name = a._chunk_key(tuple(int(i) for i in k)).lstrip("/")
        try:
            fetch(prefix + name, root / name)
        except FileNotFoundError:
            pass    # outside the masked scroll
    with ThreadPoolExecutor(12) as pool:
        list(pool.map(get, keys))
    block = a[tuple(slice(int(p), int(q)) for p, q in zip(low, high))]
    return map_coordinates(block, np.moveaxis(points - low, -1, 0), order=1, output="f4")


def refine(grid, k=20):
    n, m = grid.shape[:2]
    r, c = np.arange((n - 1) * k + 1) / k, np.arange((m - 1) * k + 1) / k
    return np.stack([RectBivariateSpline(range(n), range(m), grid[..., i].astype(float), s=0)(r, c)
                     for i in range(3)], -1)


def crossings(grid, z):
    """Grid positions and YX coordinates where a surface crosses one scan slice."""
    d = grid[..., 0] - z
    at, yx = [], []
    for step in ((1, 0), (0, 1)):
        a, b = (d[:-1], d[1:]) if step[0] else (d[:, :-1], d[:, 1:])
        g, h = (grid[:-1], grid[1:]) if step[0] else (grid[:, :-1], grid[:, 1:])
        k = np.argwhere((a <= 0) != (b <= 0))
        i, j = k.T
        t = (a[i, j] / (a[i, j] - b[i, j]))[:, None]
        at.append(k + t * np.array(step))
        yx.append((g[i, j] * (1 - t) + h[i, j] * t)[:, 1:])
    return np.concatenate(at), np.concatenate(yx)


def first_filled(work, scroll, number):
    """Candidates in a fixed order: longest gap first, then mesh name."""
    found = []
    for name, grid in meshes(work)[scroll]:
        for b in holes.find(grid, shortest=holes.MIN_ROWS)[0]:
            if not b.reason:
                found.append((-b.span, name, b.id, grid, b))
    found.sort(key=lambda f: f[:3])
    volume = PublicPrediction(scroll, SCANS[scroll], work / "surface")
    log = []
    for _, name, _, grid, b in found:
        try:
            patch, _, direction = holes.fill_one(grid, b, volume)
            here = (b.rows, b.columns)
            report = holes.check(patch, direction, grid[here], tifxyz.present(grid)[here])
            status = holes.verdict(report)
        except ValueError as error:
            report, status = {}, f"skipped: {error}"
        log.append(dict(segment=name, hole=b.id, vertices=b.vertices, gap=b.span, status=status, **report))
        if status == "filled":
            number -= 1
            if number < 0:
                return name, grid, b, patch, report, log
    raise SystemExit("No other hole passed the check")


def draw(work, scroll, number, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    name, grid, b, patch, report, log = first_filled(work, scroll, number)
    with (out.with_suffix(".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, ["segment", "hole", "vertices", "gap", "status", "checked", "check_median",
                               "check_near", "check_far"])
        w.writeheader()
        w.writerows(log)
    pad = 6
    r0, r1 = max(0, b.rows.start - pad), min(len(grid), b.rows.stop + pad)
    c0, c1 = max(0, b.columns.start - pad), min(grid.shape[1], b.columns.stop + pad)
    before = grid[r0:r1, c0:c1].copy()
    after = before.copy()
    names = holes.find(grid)[1]
    lost = names[r0:r1, c0:c1] == b.id
    spot = np.s_[b.rows.start - r0:b.rows.stop - r0, b.columns.start - c0:b.columns.stop - c0]
    after[spot][lost[spot]] = patch[lost[spot]]
    other = ~tifxyz.present(after)                     # neighbouring holes stay open
    smooth = plate(before, lost | other)
    ours = refine(plate(after, other) if other.any() else after)
    theirs = refine(smooth)
    shape = ours.shape[:2]
    big = lambda m: np.repeat(np.repeat(m, 20, 0), 20, 1)[10:10 + shape[0], 10:10 + shape[1]]
    hole, away = big(lost), big(other)
    um, prefix = MICRONS[scroll], VOLUMES[scroll]
    flat = [scan(prefix, work, g) for g in (ours, theirs)]
    size = [0, shape[1] * um / 1e4, shape[0] * um / 1e4, 0]
    shade = dict(cmap="gray", vmin=np.percentile(flat[0], 1), vmax=np.percentile(flat[0], 99.5), extent=size)
    fig = plt.figure(figsize=(15, 9.5), constrained_layout=True)
    top, bottom = fig.subfigures(2, 1, height_ratios=(1, 1.05))
    panels = (("Published mesh", np.where(hole | away, np.nan, flat[0])),
              ("Smooth interpolation (thin plate)", np.where(away, np.nan, flat[1])),
              ("gapclose", np.where(away, np.nan, flat[0])))
    for ax, (title, image) in zip(top.subplots(1, 3), panels):
        ax.imshow(image, **shade)
        ax.contour(np.linspace(0, size[1], shape[1]), np.linspace(0, size[2], shape[0]), hole, [.5],
                   colors=ORANGE, linewidths=1)
        ax.set_title(title)
        ax.set_xlabel("cm, scan flattened on the mesh")

    # An unmodified XY slice of the scan, through the middle of the hole.
    middle = np.argwhere(hole).mean(0).round().astype(int)
    z = ours[tuple(middle)][0]
    ax, cut_ax = bottom.subplots(1, 2, width_ratios=(1, 1.35))
    crossing = {k: crossings(g, z) for k, g in (("ours", ours), ("theirs", theirs))}
    points = crossing["ours"][1]
    centre = points[np.abs(crossing["ours"][0] - middle).sum(1).argmin()]
    half = 150
    y, x = np.mgrid[centre[0] - half:centre[0] + half:601j, centre[1] - half:centre[1] + half:601j]
    slice_ = scan(prefix, work, np.stack([np.full_like(y, z), y, x], -1))
    mm = um / 1e3
    ax.imshow(slice_, cmap="gray", extent=[-half * mm, half * mm, half * mm, -half * mm],
              vmin=np.percentile(slice_, 1), vmax=np.percentile(slice_, 99.5))
    for key, colour, inside, name_ in (("ours", BLUE, False, "published"), ("theirs", "#d2618c", True, "thin plate"),
                                       ("ours", ORANGE, True, "gapclose")):
        at, p = crossing[key]
        i, j = np.clip(at.round().astype(int), 0, np.array(shape) - 1).T
        use = (hole[i, j] if inside else ~hole[i, j]) & ~away[i, j]
        ax.plot((p[use, 1] - centre[1]) * mm, (p[use, 0] - centre[0]) * mm, ".", ms=2, color=colour, label=name_)
    ax.set(xlim=(-half * mm, half * mm), ylim=(half * mm, -half * mm), xlabel="mm", title=f"XY slice of the scan, z = {z:.0f}")
    ax.legend(loc="lower right", fontsize=8, markerscale=5)

    side = np.cross(*np.gradient(ours, axis=(0, 1)))[middle[0]]
    side /= np.linalg.norm(side, axis=-1, keepdims=True)
    line = ours[middle[0]]
    cut = scan(prefix, work, line[None] + np.arange(-60, 61)[:, None, None] * side[None])
    t = np.arange(shape[1]) * mm
    cut_ax.imshow(cut, cmap="gray", aspect="auto", extent=[0, t[-1], 60 * mm, -60 * mm],
                  vmin=np.percentile(cut, 1), vmax=np.percentile(cut, 99.5))
    drift = ((theirs[middle[0]] - line) * side).sum(-1) * mm
    row, off = hole[middle[0]], away[middle[0]]
    cut_ax.plot(t, np.where(row | off, np.nan, 0.), color=BLUE, lw=1.5, label="published")
    cut_ax.plot(t, np.where(row, drift, np.nan), color="#d2618c", lw=1.5, label="thin plate")
    cut_ax.plot(t, np.where(row, 0., np.nan), color=ORANGE, lw=1.5, label="gapclose")
    cut_ax.set(xlabel="mm along the mesh row", ylabel="mm from the sheet", title="Cut through the hole, straightened on the gapclose sheet")
    cut_ax.legend(loc="lower right", fontsize=8)
    fig.suptitle(f"{scroll}, {name}. Hole of {b.vertices} vertices, gap of {b.span * 20 * mm:.1f} mm. "
                 f"Check: {report['check_near']:.0%} of {report['checked']} known vertices the method never saw are within 3 voxels")
    fig.savefig(out, dpi=140)
    print(out, len(log), "holes tried in the fixed order, see", out.with_suffix(".csv"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--work", type=Path, default=Path("data"))
    p.add_argument("--scroll", choices=sorted(VOLUMES), default="PHerc0814")
    p.add_argument("--number", type=int, default=0, help="0 is the first hole that passes the check")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    draw(a.work, a.scroll, a.number, a.out or a.work / f"{a.scroll}-{a.number}.png")
