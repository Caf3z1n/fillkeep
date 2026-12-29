"""Does our second opinion add anything to the doubt flags GrowPatch already has?

    python trust_sites.py --package <gapclose folder> --work W prepare
    python trust_sites.py --package <gapclose folder> --work W run --vc <folder with the vc tools>
    python trust_sites.py --package <gapclose folder> --work W score

VC3D's GrowPatch makes every fill. Each site then gets one trust number per method, and the
sites are ranked by it. A better number leaves the wrong sheets for last.

Protocol E8, fixed before any output existed for these sites
  seen      The 240 sites of E7 were used to choose the numbers below. They are not reused.
  sites     Outlines of natural holes, longer side 10 to 40 vertices and shorter side 4 to 24,
            copied onto intact regions. Up to 40 on each of the ten known scrolls and up to 60
            on each new one, PHerc. 343P and PHerc. MANBp. Windows never touch each other or an
            E7 window, so small scrolls run out of room early. 338 sites, sha256 88baa701...
  meshes    New-scroll meshes come from the public 2.2 to 2.4 micron scans, in the coordinates of
            their level 2. A mesh is used when at least 60% of 60 random vertices lie within 3
            voxels of the prediction. That left out two of 343P and the only one of MAN5.
  numbers   raw       GrowPatch alone, no ranking
            vc3d      (supported + weak / 2) / hidden vertices, from VC3D's own flags
            paper     10th percentile of scan brightness on the fill over the median of the
                      known sheet around it, scan level 1 (level 3 on the new scrolls)
            agree     share of hidden vertices where gapclose lands within 3 voxels of GrowPatch,
                      0 without an answer
            ours      agree + vc3d
  H18       The far share, averaged over the best 50% to 90% of the vertices, is lower for ours
            than for vc3d. Passes if the 95% interval of the difference is below zero, with
            segments resampled inside each scroll, and the difference is also below zero on the
            two new scrolls taken alone.
  H19       At thresholds fixed on the seen sites (ours 0.777, vc3d 0.448), ours keeps at least 3
            points more of the vertices, and its far share is not higher.
  stop      Only if both pass is the rule applied to natural holes.
"""
import argparse
import csv
import json
import os
import re
import sys
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import growpatch_sites as g
import numpy as np

NEW = {"PHerc0343P": "20260304131111", "PHercMANBp": "20251216152116", "PHercMAN5": "20260311104824"}
SURFACE2 = "{0}/representations/predictions/surfaces/{1}-surface-20260413222639-surface-m7-L2-th0.2.zarr/0/"
SCAN = {"PHerc0139": "20250728140407-9.362um-1.2m-113keV", "PHerc0211": "20250821151803-9.362um-1.2m-113keV",
        "PHerc0306B": "20250521133212-8.640um-1.2m-116keV", "PHerc0343": "20250521140437-8.640um-1.2m-116keV",
        "PHerc0500P2": "20250820143440-9.362um-1.2m-113keV", "PHerc0800": "20250521135224-8.640um-1.2m-116keV",
        "PHerc0814": "20250804134230-9.362um-1.2m-113keV", "PHerc0841": "20250821151531-9.366um-1.2m-113keV",
        "PHerc1203": "20250820131727-9.362um-1.2m-113keV", "PHerc1447": "20250521151220-8.640um-1.2m-116keV",
        "PHerc0343P": "20260304131111-2.215um-0.4m-111keV", "PHercMANBp": "20251216152116-2.399um-0.2m-78keV"}
SEED, KNOWN, FRESH, ON_SHEET = 20261231, 40, 60, .6
CUT = dict(ours=.777, vc3d=.448)


def setup(package):
    sys.path[:0] = [str(package / "src"), str(package / "examples")]
    import public_benchmark as pb
    from gapclose import holes, tifxyz
    g.pb, g.holes, g.tifxyz, g.prediction = pb, holes, tifxyz, prediction


def prediction(a, scroll):
    if scroll not in NEW:
        return g.pb.PublicPrediction(scroll, g.pb.SCANS[scroll], a.work / "surface")
    import public_data

    class Level2(g.pb.PublicPrediction):
        def __init__(self):
            keep, public_data.SURFACE = public_data.SURFACE, SURFACE2
            try:
                super().__init__(scroll, NEW[scroll], a.work / "surface")
            finally:
                public_data.SURFACE = keep
    return Level2()


# ------------------------------------------------------------- new meshes and sites

def folders(prefix):
    from public_data import BUCKET
    out, token = [], ""
    while True:
        url = f"{BUCKET}?list-type=2&delimiter=/&prefix={urllib.request.quote(prefix)}{token}"
        text = urllib.request.urlopen(url, timeout=60).read().decode()
        out += re.findall("<CommonPrefixes><Prefix>([^<]+)", text)
        more = re.search("<NextContinuationToken>([^<]+)", text)
        if not more:
            return out
        token = "&continuation-token=" + urllib.request.quote(more[1], safe="")


def on_sheet(volume, grid):
    """Share of 60 random interior vertices within 3 voxels of the prediction."""
    from gapclose.geometry import normals
    from gapclose.volume import profiles
    ok = g.tifxyz.present(grid)
    full = np.logical_and.reduce([ok[1 + i:ok.shape[0] - 1 + i, 1 + j:ok.shape[1] - 1 + j] for i in (-1, 0, 1) for j in (-1, 0, 1)])
    at = np.argwhere(full) + 1
    if not len(at):
        return 0.
    at = at[np.random.default_rng(0).choice(len(at), min(60, len(at)), replace=False)]
    n = normals(np.where(ok[..., None], grid, np.nan).astype(float))
    hits = 0
    for i, j in at:
        try:
            hits += bool(profiles(volume, grid[i, j][None], n[i, j][None].astype("f4"), 3).any())
        except ValueError:
            pass
    return hits / len(at)


def fetch_new(a):
    """New-scroll meshes, brought to level-2 voxels and one vertex every 20 of them."""
    import tifffile
    from public_data import fetch
    kept = defaultdict(list)
    for scroll, scan in NEW.items():
        volume = prediction(a, scroll)
        for segment in folders(f"{scroll}/segments/"):
            name = segment.split("/")[-2]
            use = [m for m in folders(segment + "mesh/") if scan in m and "-t2" in m] or \
                  [m for m in folders(segment + "mesh/intermediate/") if m.endswith(("tifxyz_original/", "tifxyz_flattened/"))]
            if not use:
                continue
            out = a.work / "mesh" / scroll / name
            if not out.exists():
                raw = a.work / "raw" / scroll / name
                p = np.stack([tifffile.imread(fetch(use[0] + f"{c}.tif", raw / f"{c}.tif")) for c in "zyx"], -1).astype("f4")
                ok = np.isfinite(p).all(-1) & (p > 0).all(-1)
                pitch = np.median(np.linalg.norm(np.diff(p, axis=0), axis=-1)[ok[1:] & ok[:-1]])
                k = max(1, round(80 / pitch))
                x = np.where(ok[::k, ::k, None], (p[::k, ::k] + .5) / 4 - .5, -1).astype("f4")
                x[(x <= 0).any(-1)] = -1
                g.tifxyz.write(out, x)
            grid = g.tifxyz.read(out)
            share = on_sheet(volume, grid)
            print(f"{scroll} {name[:44]:44s} {share:.0%} on the prediction", flush=True)
            if share >= ON_SHEET:
                kept[scroll].append((name, grid))
        volume.block.cache_clear()
    return kept


def natural_shapes(data):
    from scipy.ndimage import find_objects, label
    out = []
    for scroll in sorted(data):
        for _, grid in data[scroll]:
            names, _ = label(~g.tifxyz.present(grid))
            for i, (r, c) in enumerate(find_objects(names), 1):
                size = sorted((r.stop - r.start, c.stop - c.start))
                inside = r.start > 0 and c.start > 0 and r.stop < names.shape[0] and c.stop < names.shape[1]
                if inside and 4 <= size[0] <= 24 and 10 <= size[1] <= 40:
                    out.append(np.argwhere(names[r, c] == i))
    return out


def prepare(a):
    known = {s: v for s, v in g.pb.meshes(a.work).items()}
    shapes = natural_shapes(known)
    g.pb.plan_confirmation(a.work)                     # E7 windows, only to stay away from them
    seen = defaultdict(list)
    for s in json.loads((a.work / "sites.json").read_text()):
        seen[s["scroll"], s["segment"]].append((*s["at"], *s["size"]))
    (a.work / "sites.json").rename(a.work / "seen.json")
    fresh = fetch_new(a)
    print(len(shapes), "natural outlines")
    rng, sites = np.random.default_rng(SEED), []
    for scroll, pool, want in [(s, known[s], KNOWN) for s in sorted(known)] + [(s, fresh[s], FRESH) for s in sorted(fresh)]:
        made = tries = 0
        while made < want and tries < 40 * want:
            tries += 1
            shape = shapes[rng.integers(len(shapes))]
            n, m = (int(k) for k in shape.max(0) + 1 + 2 * 9)
            name, grid = pool[rng.integers(len(pool))]
            spots = g.pb.intact(g.tifxyz.present(grid), n, m)
            if not len(spots):
                continue
            r, c = (int(k) for k in spots[rng.integers(len(spots))])
            if any(r < y + h and y < r + n and c < x + w and x < c + m for y, x, h, w in seen[scroll, name]):
                continue
            seen[scroll, name].append((r, c, n, m))
            sites.append(dict(kind="hole", scroll=scroll, segment=name, at=[r, c], size=[n, m], outline=(shape + 9).tolist()))
            made += 1
        print(scroll, made, "sites", flush=True)
    g.pb.save_plan(a.work, sites)


# ------------------------------------------------------------- numbers

def paper(a, i, site):
    """Brightness of the fill against the known sheet around it."""
    import fill_public_hole as fig
    z = np.load(a.work / "sites" / f"{i:03d}.npz")
    grid, hidden, scroll = z["growpatch"].astype(float), z["hidden"], site["scroll"]
    level, factor = (3, 2) if scroll in NEW else (1, 2)
    normal = np.cross(np.gradient(grid, axis=0), np.gradient(grid, axis=1))
    normal /= np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-9)
    points = grid[None] + np.arange(-2, 3)[:, None, None, None] * normal[None]
    value = fig.scan(f"{scroll}/volumes/{SCAN[scroll]}-masked.zarr/{level}/", a.work / "scan", (points + .5) / factor - .5).max(0)
    return float(np.quantile(value[hidden], .1) / max(np.median(value[~hidden]), 1.))


def one(job):
    a, i, site = job
    if a.package not in sys.path:
        setup(a.package)
    row = g.one(a, i, site)
    if "paper" not in row:
        try:
            row["paper"] = paper(a, i, site)
        except Exception as error:                     # the filter gets the worst rank there
            row["paper"], row["paper_note"] = -1., repr(error)[:100]
        part = a.work / "sites" / f"{i:03d}.part"
        part.write_text(json.dumps(row))
        part.replace(a.work / "sites" / f"{i:03d}.json")
    return row


def run(a):
    sites = json.loads((a.work / "sites.json").read_text())
    order = [i for _, i in g.turns(sites)]
    start = time.time()
    with ProcessPoolExecutor(a.workers) as pool:
        for n, row in enumerate(pool.map(one, [(a, i, sites[i]) for i in order]), 1):
            print(f"{n}/{len(order)} {row['scroll']} {row['growpatch_status']} {time.time() - start:.0f} s", flush=True)


def numbers(rows):
    n = np.array([r["vertices"] for r in rows], float)
    far = np.array([r["growpatch_far"] for r in rows], float)
    vc3d = np.array([(r.get("flag_supported", 0) + .5 * r.get("flag_weak", 0)) for r in rows]) / n
    agree = np.array([r.get("agree", 0.) for r in rows], float)
    return n, far, dict(vc3d=vc3d, paper=np.array([r["paper"] for r in rows], float), agree=agree, ours=agree + vc3d)


def curve(score, n, far, use, low=.5, high=.9):
    """Far share in percent, averaged over coverages from low to high."""
    o = use[np.argsort(-score[use], kind="stable")]
    cover, share = np.cumsum(n[o]) / n[use].sum(), np.cumsum(far[o]) / np.cumsum(n[o])
    return 100 * np.interp(np.linspace(low, high, 41), cover, share).mean()


def score(a):
    sites = json.loads((a.work / "sites.json").read_text())
    rows = [json.loads((a.work / "sites" / f"{i:03d}.json").read_text()) for i in range(len(sites))]
    failed = [r for r in rows if r["growpatch_status"] != "ran"]
    print(len(rows), "sites, GrowPatch failures:", len(failed))
    if len(failed) > .05 * len(rows):
        raise SystemExit("INVALID, too many GrowPatch failures")
    rows = [r for r in rows if r["growpatch_status"] == "ran" and r["growpatch_given"] == r["vertices"]]
    print(len(rows), "sites that GrowPatch completed")
    n, far, value = numbers(rows)
    near = np.array([r["growpatch_near"] for r in rows], float)
    scroll = np.array([r["scroll"] for r in rows])
    segment = np.array([r["scroll"] + "/" + r["segment"] for r in rows])
    every, fresh = np.arange(len(rows)), np.flatnonzero(np.isin(scroll, list(NEW)))
    print(f"raw GrowPatch: near {near.sum() / n.sum():.1%}, far {far.sum() / n.sum():.2%} of {n.sum():.0f} vertices")
    print("\nkept, far % / near %   " + "".join(f"{c:>13.0%}" for c in (.4, .5, .6, .7, .8, .9)))
    for k, v in value.items():
        o = np.argsort(-v, kind="stable")
        c = np.cumsum(n[o]) / n.sum()
        at = [int(np.searchsorted(c, t)) + 1 for t in (.4, .5, .6, .7, .8, .9)]
        print(f"  {k:20s}" + "".join(f"{100 * far[o[:i]].sum() / n[o[:i]].sum():7.2f}/{100 * near[o[:i]].sum() / n[o[:i]].sum():5.1f}" for i in at))
    rng = np.random.default_rng(SEED)
    groups = {s: [np.flatnonzero(segment == k) for k in np.unique(segment[scroll == s])] for s in np.unique(scroll)}

    def resample(names):
        return np.concatenate([groups[s][j] for s in names for j in rng.integers(len(groups[s]), size=len(groups[s]))])

    diff = lambda use, k: curve(value["ours"], n, far, use) - curve(value[k], n, far, use)
    out = {}
    for k in ("vc3d", "agree", "paper"):
        draws = [diff(resample(groups), k) for _ in range(4000)]
        whole = [diff(resample(rng.choice(list(groups), len(groups))), k) for _ in range(4000)]
        out[k] = dict(point=diff(every, k), segments=np.quantile(draws, [.025, .975]).tolist(),
                      scrolls=np.quantile(whole, [.025, .975]).tolist(), new=diff(fresh, k))
        print(f"\nours minus {k}, mean far share from 50% to 90%: {out[k]['point']:+.2f} points. Segments "
              f"[{out[k]['segments'][0]:+.2f}, {out[k]['segments'][1]:+.2f}], whole scrolls "
              f"[{out[k]['scrolls'][0]:+.2f}, {out[k]['scrolls'][1]:+.2f}], new scrolls alone {out[k]['new']:+.2f}")
    print("\nscroll        sites  raw far %   mean far % 50-90: vc3d  paper  agree   ours")
    for s in np.unique(scroll):
        use = np.flatnonzero(scroll == s)
        print(f"{s:12s} {len(use):6d} {100 * far[use].sum() / n[use].sum():10.2f}   " + " " * 18 +
              "".join(f"{curve(value[k], n, far, use):7.2f}" for k in ("vc3d", "paper", "agree", "ours")))
    kept = {}
    for k, t in CUT.items():
        use = value[k] >= t
        kept[k] = dict(cover=n[use].sum() / n.sum(), far=far[use].sum() / n[use].sum(), near=near[use].sum() / n[use].sum())
        print(f"{k} at {t}: {use.sum()} sites, {kept[k]['cover']:.1%} of the vertices, far {kept[k]['far']:.2%}, near {kept[k]['near']:.1%}")
    h18 = out["vc3d"]["segments"][1] < 0 and out["vc3d"]["new"] < 0
    h19 = kept["ours"]["cover"] - kept["vc3d"]["cover"] >= .03 and kept["ours"]["far"] <= kept["vc3d"]["far"]
    print(f"\nH18 {'PASSED' if h18 else 'FAILED'}\nH19 {'PASSED' if h19 else 'FAILED'}\n" +
          ("CLEAR GAIN" if h18 and h19 else "NO CLEAR GAIN: stop, no natural holes"))
    (a.work / "trust.json").write_text(json.dumps(dict(h18=bool(h18), h19=bool(h19), against=out, kept=kept), indent=1))
    with (a.work / "trust.csv").open("w", newline="") as f:
        keys = sorted({k for r in rows for k in r})
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    q.add_argument("action", choices=("prepare", "run", "score"))
    q.add_argument("--package", type=Path, required=True)
    q.add_argument("--work", type=Path, required=True)
    q.add_argument("--vc", default="")
    q.add_argument("--wsl", action="store_true")
    q.add_argument("--workers", type=int, default=3)
    q.add_argument("--limit", type=int, default=1800)
    a = q.parse_args()
    a.package, a.work = a.package.resolve(), a.work.resolve()
    a.work.mkdir(parents=True, exist_ok=True)
    setup(a.package)
    {"prepare": prepare, "run": run, "score": score}[a.action](a)
