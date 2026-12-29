"""A smaller claim, tested where the truth has a second witness.

    python third_wave.py --package <gapclose folder> --work W --known <E8 folder> <E11 folder> prepare
    python third_wave.py --package <gapclose folder> --work W run --vc <folder with the vc tools>
    python third_wave.py --package <gapclose folder> --work W score

History. gapclose lost to GrowPatch as a filler (E7). As a second opinion it passed on 338 holes (E8),
but the gain against wrong fills was not confirmed on 398 others (E11). What did repeat is that VC3D's
support flags refuse many good fills, and that agreement with a plain thin plate tells good from bad at
least as well as gapclose. The second part was seen after the fact. This is its test.

Protocol E12, fixed before any filling tool was run on these sites
  rule      Keep a GrowPatch fill when  P + (supported + weak / 2) >= 0.86,  where P is the share of its
            vertices within 3 voxels of the thin plate through the known vertices around the hole, and the
            other term is VC3D's own flags. Chosen on the 976 holes of E7, E8 and E11, where it lets 2 of 85
            bad holes pass and refuses 16 of 644 good ones.
  rival     VC3D's flags alone, (supported + weak / 2) >= 0.448, as in E8 and E11.
  truth     Every hidden reference has a witness: a second published mesh passes within 3 voxels of at
            least 90% of it, with a median offset of 0.3 or more, so that it is not the same surface saved
            twice. Many witnesses in PHercParis4 are later fits of the same region, so a stricter count uses
            only the holes whose two meshes do not share a winding range in their names.
  sites     PHercParis4 (all meshes), PHerc0009B, 0139, 0500P2, 0814 and 1447. No hidden vertex lies within
            20 voxels of a hidden vertex of an earlier wave or of another site. Half where the prediction is weak or the sheet
            folds (E11's definition), half elsewhere. Outlines of natural holes, every second one enlarged
            1.6 times, because a plate should fail first on wide holes.
  hole      BAD and GOOD as in E11: 10% or more of the vertices beyond 10 voxels, or none and 80% within 3.
  H26       Gain. The rule refuses fewer good holes: the upper end of the 95% interval of the difference is
            below -5 points.
  H27       Safety. It lets no more bad holes pass, and the upper end of the interval is at most +10 points.
  interval  Bootstrap over groups of meshes. Meshes that witness each other belong to one group.
  size      The run stops at 40 bad holes, at the end of the list, or on 30 December at 15:00 UTC. Only the
            number of bad holes is looked at before that. Under 20 bad holes, H27 is NOT SHOWN.
  drawn     1,225 sites, 602 of them weak, 472 with a witness from another winding range, before any filling
            tool ran. sha256 of sites.json: e96229d9989a20165cf95c4f95ea84c31fb0ed92a03b2ad1e71799c98beebcdf
  verdict   PASSED needs both. If H26 fails, this line of work stops. If only the number of bad holes is
            short, the claim is limited to the good ones and says so.

After the run (29 December), written by hand, nothing above was changed
  H26 passed. H27 passed by its letter but shows nothing: no bad hole was passed by the rule alone, so the
  bootstrap could not widen upwards. "strict" is wrong too: a name without a winding range counted as
  strict. And papyrus_there.py shows that 16 of the 27 bad holes lie where the published mesh runs through
  air. The result to quote is the one on good fills. fourth_wave.py asks about errors again.
"""
import argparse
import csv
import hashlib
import json
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import growpatch_sites as g
import numpy as np
import second_wave as sw
import transfer as tr
import trust_sites as t
from scipy.spatial import cKDTree

RULE, FLAGS = .86, .448
WANT = {"PHercParis4": 900, "PHerc0009B": 120, "PHerc0139": 80, "PHerc0500P2": 120, "PHerc0814": 80, "PHerc1447": 80}
SEED, MARGIN, AWAY, COPY, ENLARGE, TILE = 20270103, 9, 20, .3, 1.6, 32
ENOUGH, LEAST, UNTIL = 40, 20, 1798642800          # bad holes, bad holes, 30 December 15:00 UTC


def enlarge(shape):
    mask = np.zeros(shape.max(0) + 1, bool)
    mask[tuple(shape.T)] = True
    size = (np.array(mask.shape) * ENLARGE).round().astype(int)
    r, c = (np.minimum((np.arange(k) / ENLARGE).astype(int), n - 1) for k, n in zip(size, mask.shape))
    return np.argwhere(mask[r][:, c])


class Donor:
    """A mesh with the bounding box of every 32 by 32 block, to find quickly what passes through a place."""

    def __init__(self, grid):
        ok, self.grid = g.tifxyz.present(grid)[..., None], grid
        rows, cols = np.arange(0, grid.shape[0], TILE), np.arange(0, grid.shape[1], TILE)
        fold = lambda f, x: f.reduceat(f.reduceat(x, rows, axis=0), cols, axis=1)
        self.low = fold(np.minimum, np.where(ok, grid, np.inf))
        self.high = fold(np.maximum, np.where(ok, grid, -np.inf))

    def near(self, points):
        """The mesh around the points, cropped, or None when it does not run along nine in ten of them."""
        low, high = points.min(0) - 60, points.max(0) + 60
        tiles = np.argwhere(((self.high >= low) & (self.low <= high)).all(-1))
        if not len(tiles):
            return None
        blocks = [self.grid[i * TILE:(i + 1) * TILE, j * TILE:(j + 1) * TILE].reshape(-1, 3) for i, j in tiles]
        vertices = np.concatenate(blocks)
        vertices = vertices[((vertices > low) & (vertices < high)).all(-1)]
        if not len(vertices) or (cKDTree(vertices).query(points, distance_upper_bound=20)[0] < 20).mean() < .9:
            return None
        (r0, c0), (r1, c1) = tiles.min(0) * TILE, (tiles.max(0) + 1) * TILE
        part = self.grid[r0:r1 + 1, c0:c1 + 1]
        return np.where(((part > low) & (part < high)).all(-1)[..., None], part, -1)


def witness(donors, name, ref, hidden):
    """The other mesh that agrees best with the hidden reference, and its median offset."""
    from gapclose.geometry import normals
    n, p, best = normals(ref.astype(float))[hidden], ref[hidden].astype(float), ("", np.inf)
    for other, donor in donors.items():
        part = donor.near(p) if other != name else None
        sheet = tr.Sheet(part) if part is not None else None
        if sheet is None or sheet.tree is None:
            continue
        s = np.abs(sheet.offset(p, n))
        middle = float(np.nanmedian(s)) if np.isfinite(s).any() else np.inf
        if (s <= 3).mean() >= .9 and COPY <= middle < best[1]:
            best = other, middle
    return best


def windings(name):
    """The winding numbers in names such as 20260623153216-w081-084, as a set."""
    found = re.search(r"w(\d{3})(?:-(\d{3}))?", name)
    return set(range(int(found[1]), int(found[2] or found[1]) + 1)) if found else set()


def scroll_sites(job):
    a, scroll, shapes, want = job
    t.setup(a.package)
    sw.MESHES = 1000
    volume, rng = t.prediction(a, scroll), np.random.default_rng([SEED, sum(map(ord, scroll))])
    meshes = sw.fetch_scroll(a, scroll) if scroll in sw.FRESH else \
        {p.name: g.tifxyz.read(p) for p in sorted((a.work / "mesh" / scroll).iterdir())}
    earlier = [s for f in a.known for k in ("seen.json", "sites.json") if (f / k).exists()
               for s in json.loads((f / k).read_text()) if s["scroll"] == scroll]
    taken = [meshes[s["segment"]][tuple((np.array(s["outline"]) + s["at"]).T)] for s in earlier]
    donors = {k: Donor(v) for k, v in sorted(meshes.items())}
    names = sorted(meshes)
    size = np.array([g.tifxyz.present(meshes[k]).sum() for k in names], float) ** .5
    left, sites, tries, start = {True: want // 2, False: want - want // 2}, [], 0, time.time()
    while any(left.values()) and tries < 400 * want and time.time() - start < a.limit:
        tries += 1
        name = names[rng.choice(len(names), p=size / size.sum())]
        shape = shapes[rng.integers(len(shapes))]
        wide = bool(rng.integers(2))
        shape = enlarge(shape) if wide else shape
        n, m = (int(v) for v in shape.max(0) + 1 + 2 * MARGIN)
        grid = meshes[name]
        if grid.shape[0] <= n or grid.shape[1] <= m:
            continue
        r, c = int(rng.integers(grid.shape[0] - n)), int(rng.integers(grid.shape[1] - m))
        ref = grid[r:r + n, c:c + m]
        if not g.tifxyz.present(ref).all():
            continue
        hidden = np.zeros((n, m), bool)
        hidden[tuple((shape + MARGIN).T)] = True
        here = ref[hidden]
        low, high, tree = here.min(0) - AWAY, here.max(0) + AWAY, cKDTree(here)
        if any((x.max(0) > low).all() and (x.min(0) < high).all() and tree.query(x)[0].min() < AWAY for x in taken):
            continue
        other, apart = witness(donors, name, ref, hidden)
        if not other:
            continue
        try:
            on, folds = sw.quality(volume, ref, hidden)
        except ValueError:
            continue
        weak = on < .9 or folds > .02
        if not left[weak]:
            continue
        left[weak] -= 1
        taken.append(here)
        sites.append(dict(kind="hole", scroll=scroll, segment=name, at=[r, c], size=[n, m], outline=(shape + MARGIN).tolist(),
                          weak=weak, enlarged=wide, supported=round(on, 4), folds=round(folds, 4), witness=other,
                          offset=round(apart, 3), strict=not windings(name) & windings(other)))
    volume.block.cache_clear()
    count = lambda k: sum(bool(s[k]) for s in sites)
    return f"{scroll}: {len(meshes)} meshes, {len(sites)} sites from {len({s['segment'] for s in sites})}, {count('weak')} weak, " \
        f"{count('enlarged')} enlarged, {count('strict')} strict, {tries} tries, {time.time() - start:.0f} s", sites


def prepare(a):
    shapes, sites = t.natural_shapes(g.pb.meshes(a.work)), []
    with ProcessPoolExecutor(a.workers) as pool:
        for note, found in pool.map(scroll_sites, [(a, s, shapes, n) for s, n in WANT.items()]):
            print(note, flush=True)
            sites += found
    sites = [sites[i] for i in np.random.default_rng(SEED).permutation(len(sites))]
    text = json.dumps(sites)
    (a.work / "sites.json").write_text(text)
    print(len(sites), "sites, sha256", hashlib.sha256(text.encode()).hexdigest())


def run(a):
    """In the shuffled list order. Reports nothing about the rule."""
    sites, bad, start = json.loads((a.work / "sites.json").read_text()), 0, time.time()
    with ProcessPoolExecutor(a.workers) as pool:
        for k in range(0, len(sites), 40):
            if bad >= ENOUGH or time.time() > UNTIL:
                break
            for row in pool.map(sw.one, [(a, i, sites[i]) for i in range(k, min(k + 40, len(sites)))]):
                bad += row["growpatch_far"] >= sw.BAD * row["vertices"]
            print(f"{min(k + 40, len(sites))} of {len(sites)} sites, {bad} bad holes, {time.time() - start:.0f} s", flush=True)


def groups_of(sites):
    """Meshes that witness each other share a label."""
    parent = {}

    def root(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            x = parent[x]
        return x
    for s in sites:
        parent[root((s["scroll"], s["segment"]))] = root((s["scroll"], s["witness"]))
    return np.array(["/".join(root((s["scroll"], s["segment"]))) for s in sites])


def score(a):
    sites = json.loads((a.work / "sites.json").read_text())
    done = 0
    while done < len(sites) and (a.work / "sites" / f"{done:03d}.json").exists():
        done += 1
    done -= done % 40 if done < len(sites) else 0       # only whole batches count
    sites, rows, plate = sites[:done], [], []
    for i, s in enumerate(sites):
        r = json.loads((a.work / "sites" / f"{i:03d}.json").read_text())
        if (r["scroll"], r["segment"], r["vertices"]) != (s["scroll"], s["segment"], len(s["outline"])):
            raise SystemExit("A stored result belongs to another site")
        z = np.load(a.work / "sites" / f"{i:03d}.npz")
        ran = r["growpatch_status"] == "ran" and r["growpatch_given"] == r["vertices"] and "flag_supported" in r
        plate.append(float((np.linalg.norm(z["growpatch"] - z["plate"], axis=-1)[z["hidden"]] <= 3).mean()) if ran else np.nan)
        rows.append(r)
    use = np.isfinite(plate)
    print(f"{done} sites, {(~use).sum()} left out because GrowPatch failed or did not finish")
    sites, rows, plate = [s for s, u in zip(sites, use) if u], [r for r, u in zip(rows, use) if u], np.array(plate)[use]
    n = np.array([r["vertices"] for r in rows], float)
    far, near, plate_near, plate_far = (np.array([r[k] for r in rows]) / n for k in
                                        ("growpatch_far", "growpatch_near", "plate_near", "plate_far"))
    flags = np.array([r["flag_supported"] + .5 * r["flag_weak"] for r in rows]) / n
    A, B = plate + flags >= RULE - 1e-9, flags >= FLAGS
    bad, good = far >= sw.BAD, (far == 0) & (near >= sw.GOOD)
    group, scroll = groups_of(sites), np.array([s["scroll"] for s in sites])
    pick = {k: np.array([bool(s[k]) for s in sites]) for k in ("weak", "enlarged", "strict")}

    def line(title, u):
        print(f"{title:22s} {u.sum():4d} holes | bad {(bad & u).sum():3d}, passed by the rule {(bad & u & A).sum():3d}, by the flags "
              f"{(bad & u & B).sum():3d} | good {(good & u).sum():3d}, refused by the rule {(good & u & ~A).sum():3d}, by the flags "
              f"{(good & u & ~B).sum():3d}")
    line("all", n > 0)
    for k, u in pick.items():
        line(k, u)
        line("not " + k, ~u)
    for s in np.unique(scroll):
        line(s, scroll == s)
    one = np.full(len(rows), "all")
    gain = sw.difference((good & ~A).astype(int) - (good & ~B), good, one, group)
    safe = sw.difference((bad & A).astype(int) - (bad & B), bad, one, group)
    print(f"{len(np.unique(group))} groups of meshes")
    print(f"good holes refused, rule minus flags: {gain[0]:+.1f} points [{gain[1]:+.1f}, {gain[2]:+.1f}]")
    print(f"bad holes passed, rule minus flags:   {safe[0]:+.1f} points [{safe[1]:+.1f}, {safe[2]:+.1f}]")
    print(f"among what the rule keeps: GrowPatch near {near[A].mean():.1%}, plate near {plate_near[A].mean():.1%}. "
          f"The plate itself would be good in {((plate_far == 0) & (plate_near >= sw.GOOD))[A & good].mean():.0%} of its good holes")
    h26, h27 = gain[2] < -5, safe[0] <= 0 and safe[2] <= 10
    print("H26", "PASSED" if h26 else "FAILED", " H27", "NOT SHOWN" if bad.sum() < LEAST else "PASSED" if h27 else "FAILED")
    print("PASSED" if h26 and h27 and bad.sum() >= LEAST else "GOOD HOLES ONLY" if h26 and bad.sum() < LEAST else "FAILED")
    with (a.work / "holes.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(("site", "scroll", "mesh", "witness", "offset", "weak", "enlarged", "strict", "vertices", "far", "near", "plate_near",
                    "agrees_with_plate", "flags", "kept_by_rule", "kept_by_flags"))
        for r, s, *v, x, y in zip(rows, sites, far, near, plate_near, plate, flags, A, B):
            w.writerow((r["site"], r["scroll"], r["segment"], s["witness"], s["offset"], s["weak"], s["enlarged"], s["strict"],
                        r["vertices"], *(round(float(k), 4) for k in v), int(x), int(y)))


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    q.add_argument("action", choices=("prepare", "run", "score"))
    q.add_argument("--package", type=Path, required=True)
    q.add_argument("--work", type=Path, required=True)
    q.add_argument("--known", type=Path, nargs="*", default=[])
    q.add_argument("--vc", default="")
    q.add_argument("--wsl", action="store_true")
    q.add_argument("--workers", type=int, default=4)
    q.add_argument("--limit", type=int, default=5400)
    a = q.parse_args()
    a.package, a.work = a.package.resolve(), a.work.resolve()
    a.work.mkdir(parents=True, exist_ok=True)
    t.setup(a.package)
    {"prepare": prepare, "run": run, "score": score}[a.action](a)
