"""Does the E8 gain repeat on scrolls and meshes that no test has touched? Counted by hole.

    python second_wave.py --package <gapclose folder> --work W --known <E7 or E8 folder> prepare
    python second_wave.py --package <gapclose folder> --work W run --vc <folder with the vc tools>
    python second_wave.py --package <gapclose folder> --work W score

E8 passed, but at its fixed limits the whole gain came from six holes, and in the four that were
looked at the published mesh was doubtful. This wave decides whether the claim stays.

Protocol E11, fixed before any filling tool was run on these sites
  frozen    gapclose judge at commit 2a576ec: agreement + (supported + weak / 2) >= 0.777, against
            VC3D's own flags, (supported + weak / 2) >= 0.448. Nothing is refitted.
  scrolls   Two that no test of ours has used, PHercParis4 and PHerc0009B, both in the voxels of
            level 2 of the prediction, from 40 random meshes at most. Then every mesh of 0139, 0343P, 0500P2 and 0814 that E7 and
            E8 never drew from, at least 100 voxels away from any site used there. A mesh is used
            when 60% of 60 random vertices lie within 3 voxels of the prediction, as in E8.
  sites     Outlines of natural holes in intact mesh, 9 known vertices around, drawn with a fixed
            seed, no overlap. Three in four are irregular: under 90% of the hidden reference is
            within 3 voxels of the prediction, or over 2% of the normals in the window turn by more
            than 45 degrees from one vertex to the next. This is decided before any tool runs.
            Drawn: 398 sites, sha256 d0f3d80f. PHercParis4 240, PHerc0009B 100, PHerc0139 40 and
            PHerc0500P2 18. 299 irregular, 73 corroborated. 0343P and 0814 had no room left.
  truth     A site is corroborated when another published mesh passes within 3 voxels of at least
            90% of the hidden reference, without being a copy (median offset of 0.05 or more).
  hole      BAD   10% or more of the hidden vertices are beyond 10 voxels in the GrowPatch fill.
            GOOD  none is, and 80% or more are within 3. The rest are neither and are only listed.
  H23       Of the bad holes, ours lets fewer pass than VC3D's flags. Passes if the 95% interval of
            the difference is below zero, resampling meshes inside each scroll.
  H24       Of the good holes, ours refuses at most 3 points more. Same interval, upper end.
  H25       Among corroborated bad holes alone, ours lets fewer pass. Counts, no interval.
  valid     At least 40 bad holes from at least 10 meshes, and under 5% failed GrowPatch runs.
  verdict   REPEATED only if all three hold. Otherwise the gain is NOT CONFIRMED and the advice
            is not to submit this part.
"""
import argparse
import csv
import hashlib
import json
import os
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import growpatch_sites as g
import numpy as np
import transfer as tr
import trust_sites as t

FRESH = {"PHercParis4": ("20260411134726", "20260411134726-2.4um.tifxyz/", 240, 8),
         "PHerc0009B": ("20260319104112", "20250820154339-2.401um.tifxyz/", 100, 12)}
UNUSED = {"PHerc0139": 40, "PHerc0343P": 20, "PHerc0500P2": 60, "PHerc0814": 60}
t.NEW.update({s: v[0] for s, v in FRESH.items()})
SEED, MARGIN, IRREGULAR, AWAY, MESHES = 20270102, 9, .75, 100, 40
BAD, GOOD, LEAST = .10, .80, (40, 10)


def to_level2(folder):
    """A mesh in full-resolution voxels, brought to level 2 with one vertex every 20 of them."""
    import tifffile
    p = np.stack([tifffile.imread(folder / f"{c}.tif") for c in "zyx"], -1).astype("f4")
    ok = np.isfinite(p).all(-1) & (p > 0).all(-1)
    pitch = np.median(np.linalg.norm(np.diff(p, axis=0), axis=-1)[ok[1:] & ok[:-1]])
    k = max(1, round(80 / pitch))
    x = np.where(ok[::k, ::k, None], (p[::k, ::k] + .5) / 4 - .5, -1).astype("f4")
    x[(x <= 0).any(-1)] = -1
    return x


def fetch_scroll(a, scroll):
    from public_data import fetch
    suffix, out = FRESH[scroll][1], {}

    def get(segment):
        use = [m for m in t.folders(segment + "mesh/") if m.endswith(suffix)]
        if not use:
            return None
        name = segment.split("/")[-2]
        raw, done = a.work / "raw" / scroll / name, a.work / "mesh" / scroll / name
        if not done.exists():
            for c in "zyx":
                fetch(use[0] + f"{c}.tif", raw / f"{c}.tif")
            grid = to_level2(raw)
            for c in "zyx":
                (raw / f"{c}.tif").unlink()            # up to 160 MB each
            if not g.tifxyz.present(grid).any():
                return None
            g.tifxyz.write(done, grid)
        return name

    segments = t.folders(f"{scroll}/segments/")
    pick = np.random.default_rng(SEED).permutation(len(segments))[:MESHES]
    with ThreadPoolExecutor(3) as pool:
        for name in pool.map(get, [segments[i] for i in sorted(pick)]):
            if name:
                out[name] = g.tifxyz.read(a.work / "mesh" / scroll / name)
    return out


def quality(volume, ref, hidden):
    """Share of the hidden reference on the prediction, and share of sharp turns in the window."""
    from gapclose.geometry import normals
    from gapclose.volume import profiles
    n = normals(ref.astype(float))
    on = profiles(volume, ref[hidden], n[hidden].astype("f4"), 3).any(-1).mean()
    turn = np.concatenate([(n[1:] * n[:-1]).sum(-1).ravel(), (n[:, 1:] * n[:, :-1]).sum(-1).ravel()])
    return float(on), float((turn < 2**-.5).mean())


def corroborated(meshes, box, name, ref, hidden):
    """Name of another mesh that runs along the hidden reference, or an empty string."""
    from gapclose.geometry import normals
    n, p = normals(ref.astype(float))[hidden], ref[hidden].astype(float)
    low, high = p.min(0), p.max(0)
    for other, grid in sorted(meshes.items()):
        if other == name or (box[other][0] > high).any() or (box[other][1] < low).any():
            continue
        ok = ((grid > low - 60) & (grid < high + 60)).all(-1)
        if not ok.any():
            continue
        r, c = np.flatnonzero(ok.any(1)), np.flatnonzero(ok.any(0))
        cut = np.s_[r[0]:r[-1] + 1, c[0]:c[-1] + 1]
        sheet = tr.Sheet(np.where(ok[cut][..., None], grid[cut], -1))
        if sheet.tree is None:
            continue
        s = np.abs(sheet.offset(p, n))
        if (s <= 3).mean() >= .9 and np.nanmedian(s) >= .05:
            return other
    return ""


def scroll_sites(job):
    a, scroll, shapes, want, cap = job
    t.setup(a.package)
    volume, rng = t.prediction(a, scroll), np.random.default_rng([SEED, sum(map(ord, scroll))])
    used, centres = set(), np.zeros((0, 3))
    if scroll in FRESH:
        meshes = fetch_scroll(a, scroll)
    else:
        meshes = {p.name: g.tifxyz.read(p) for p in sorted((a.work / "mesh" / scroll).iterdir())}
        old = [s for f in ("seen.json", "sites.json") for s in json.loads((a.known / f).read_text()) if s["scroll"] == scroll]
        used = {s["segment"] for s in old}
        centres = np.array([meshes[s["segment"]][s["at"][0] + s["size"][0] // 2, s["at"][1] + s["size"][1] // 2] for s in old])
    names = [n for n in sorted(meshes) if n not in used and t.on_sheet(volume, meshes[n]) >= t.ON_SHEET]
    note = f"{scroll}: {len(meshes)} meshes, {len(names)} usable"
    left = {True: round(want * IRREGULAR), False: want - round(want * IRREGULAR)}
    taken, per, sites, tries, spots = defaultdict(list), Counter(), [], 0, {}
    box = {k: (v[g.tifxyz.present(v)].min(0), v[g.tifxyz.present(v)].max(0)) for k, v in meshes.items()}
    start = time.time()
    while names and any(left.values()) and tries < 60 * want and time.time() - start < a.limit:
        tries += 1
        name, k = names[rng.integers(len(names))], int(rng.integers(len(shapes)))
        shape = shapes[k]
        n, m = (int(v) for v in shape.max(0) + 1 + 2 * MARGIN)
        if per[name] >= cap:
            continue
        if (name, n, m) not in spots:
            spots[name, n, m] = g.pb.intact(g.tifxyz.present(meshes[name]), n, m)
        free = spots[name, n, m]
        if not len(free):
            continue
        r, c = (int(v) for v in free[rng.integers(len(free))])
        if any(r < y + h and y < r + n and c < x + w and x < c + m for y, x, h, w in taken[name]):
            continue
        ref, hidden = meshes[name][r:r + n, c:c + m], np.zeros((n, m), bool)
        hidden[tuple((shape + MARGIN).T)] = True
        if len(centres) and np.linalg.norm(centres - ref[n // 2, m // 2], axis=-1).min() < AWAY:
            continue
        try:
            on, folds = quality(volume, ref, hidden)
        except ValueError:                             # part of the prediction is not published
            continue
        irregular = on < .9 or folds > .02
        if not left[irregular]:
            continue
        left[irregular] -= 1
        per[name] += 1
        taken[name].append((r, c, n, m))
        centres = np.vstack([centres, ref[n // 2, m // 2]])
        sites.append(dict(kind="hole", scroll=scroll, segment=name, at=[r, c], size=[n, m], outline=(shape + MARGIN).tolist(),
                          irregular=irregular, supported=round(on, 4), folds=round(folds, 4),
                          witness=corroborated(meshes, box, name, ref, hidden)))
    volume.block.cache_clear()
    return note + f", {len(sites)} sites from {len(per)}, {sum(s['irregular'] for s in sites)} irregular, " \
        f"{sum(bool(s['witness']) for s in sites)} corroborated, {tries} tries", sites


def prepare(a):
    shapes = t.natural_shapes(g.pb.meshes(a.work))
    jobs = [(a, s, shapes, v[2], v[3]) for s, v in FRESH.items()] + [(a, s, shapes, n, 12) for s, n in UNUSED.items()]
    sites = []
    with ProcessPoolExecutor(a.workers) as pool:
        for note, found in pool.map(scroll_sites, jobs):
            print(note, flush=True)
            sites += found
    text = json.dumps(sites, indent=1)
    (a.work / "sites.json").write_text(text)
    print(len(sites), "sites, sha256", hashlib.sha256(text.encode()).hexdigest())


def one(job):
    a, i, site = job
    if not g.__dict__.get("pb"):
        t.setup(a.package)
    return g.one(a, i, site)


def run(a):
    sites = json.loads((a.work / "sites.json").read_text())
    order, start = [i for _, i in g.turns(sites)], time.time()
    with ProcessPoolExecutor(a.workers) as pool:
        for k, row in enumerate(pool.map(one, [(a, i, sites[i]) for i in order]), 1):
            print(f"{k}/{len(order)} {row['scroll']} {row['growpatch_status']} {time.time() - start:.0f} s", flush=True)


def difference(top, bottom, scroll, mesh):
    """Share of holes, ours minus VC3D, in points, with meshes resampled inside each scroll."""
    rng = np.random.default_rng(SEED)
    groups = {s: [np.flatnonzero(mesh == k) for k in np.unique(mesh[scroll == s])] for s in np.unique(scroll)}
    draws = np.zeros((10000, 2))
    for s, parts in groups.items():
        x = np.array([[top[u].sum(), bottom[u].sum()] for u in parts], float)
        draws += x[rng.integers(len(x), size=(10000, len(x)))].sum(1)
    d = 100 * draws[:, 0] / np.maximum(draws[:, 1], 1)
    return 100 * top.sum() / max(bottom.sum(), 1), *np.quantile(d, (.025, .975))


def score(a):
    sites = json.loads((a.work / "sites.json").read_text())
    rows = [json.loads((a.work / "sites" / f"{i:03d}.json").read_text()) for i in range(len(sites))]
    if any((r["scroll"], r["segment"], r["vertices"]) != (s["scroll"], s["segment"], len(s["outline"])) for r, s in zip(rows, sites)):
        raise SystemExit("A stored result belongs to another site")
    use = np.array([r["growpatch_status"] == "ran" and r["growpatch_given"] == r["vertices"] and "flag_supported" in r for r in rows])
    failed = sum(r["growpatch_status"] != "ran" for r in rows)
    print(f"{len(rows)} sites, {failed} failed GrowPatch runs, {(~use).sum()} left out in all")
    sites, rows = ([x for x, u in zip(v, use) if u] for v in (sites, rows))
    n = np.array([r["vertices"] for r in rows], float)
    far, near = (np.array([r[f"growpatch_{k}"] for r in rows]) / n for k in ("far", "near"))
    vc3d = np.array([(r["flag_supported"] + .5 * r["flag_weak"]) / r["vertices"] for r in rows])
    ours = vc3d + np.array([r.get("agree", 0.) for r in rows])
    scroll = np.array([r["scroll"] for r in rows])
    mesh = np.array([r["scroll"] + "/" + r["segment"] for r in rows])
    irregular, seen = np.array([s["irregular"] for s in sites]), np.array([bool(s["witness"]) for s in sites])
    A, B = ours >= t.CUT["ours"], vc3d >= t.CUT["vc3d"]
    bad, good = far >= BAD, (far == 0) & (near >= GOOD)

    def line(title, u):
        print(f"{title:32s} {u.sum():4d} holes | bad {(bad & u).sum():3d}, passed by ours {(bad & u & A).sum():3d}, by VC3D "
              f"{(bad & u & B).sum():3d} | good {(good & u).sum():3d}, refused by ours {(good & u & ~A).sum():3d}, by VC3D "
              f"{(good & u & ~B).sum():3d}")
    line("all", bad | True)
    line("irregular reference", irregular)
    line("regular reference", ~irregular)
    line("corroborated by another mesh", seen)
    line("corroborated and irregular", seen & irregular)
    for s in np.unique(scroll):
        line(s, scroll == s)
    print(f"bad holes where only one of them is right: ours {(bad & ~A & B).sum()}, VC3D {(bad & A & ~B).sum()}. "
          f"Good holes: ours {(good & A & ~B).sum()}, VC3D {(good & ~A & B).sum()}")
    h23 = difference((bad & A).astype(int) - (bad & B), bad, scroll, mesh)
    h24 = difference((good & ~A).astype(int) - (good & ~B), good, scroll, mesh)
    wrong = (bad & seen & A).sum(), (bad & seen & B).sum()
    print(f"bad holes passed, ours minus VC3D: {h23[0]:+.1f} points [{h23[1]:+.1f}, {h23[2]:+.1f}]")
    print(f"good holes refused, ours minus VC3D: {h24[0]:+.1f} points [{h24[1]:+.1f}, {h24[2]:+.1f}]")
    print(f"corroborated bad holes passed: ours {wrong[0]}, VC3D {wrong[1]}")
    for name, k in (("ours", A), ("VC3D", B)):
        print(f"by vertex, for comparison with E8: {name} keeps {n[k].sum() / n.sum():.1%}, far {(far * n)[k].sum():.0f} "
              f"({(far * n)[k].sum() / n[k].sum():.2%})")
    owners = len(np.unique(mesh[bad]))
    valid = bad.sum() >= LEAST[0] and owners >= LEAST[1] and failed < .05 * len(use)
    test = dict(H23=h23[2] < 0, H24=h24[2] <= 3, H25=wrong[0] < wrong[1])
    print(" ".join(f"{k} {'PASSED' if v else 'FAILED'}" for k, v in test.items()))
    print(f"valid: {valid}, {bad.sum()} bad holes from {owners} meshes")
    print("REPEATED" if valid and all(test.values()) else "NOT CONFIRMED")
    with (a.work / "holes.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(("site", "scroll", "mesh", "vertices", "irregular", "witness", "far", "near", "ours", "vc3d"))
        for r, s, *v in zip(rows, sites, far, near, ours, vc3d):
            w.writerow((r["site"], r["scroll"], r["segment"], r["vertices"], s["irregular"], s["witness"], *(round(float(k), 4) for k in v)))


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    q.add_argument("action", choices=("prepare", "run", "score"))
    q.add_argument("--package", type=Path, required=True)
    q.add_argument("--work", type=Path, required=True)
    q.add_argument("--known", type=Path, help="the E8 folder, to stay away from its sites")
    q.add_argument("--vc", default="")
    q.add_argument("--wsl", action="store_true")
    q.add_argument("--workers", type=int, default=3)
    q.add_argument("--limit", type=int, default=1800)
    a = q.parse_args()
    a.package, a.work = a.package.resolve(), a.work.resolve()
    a.work.mkdir(parents=True, exist_ok=True)
    t.setup(a.package)
    {"prepare": prepare, "run": run, "score": score}[a.action](a)
