"""Hide known vertices of public meshes, close the gap, and measure the error.

    python examples/public_benchmark.py plan  --work data    # meshes + frozen list of sites
    python examples/public_benchmark.py run   --work data --workers 4
    python examples/public_benchmark.py score --work data

Protocol, fixed before the first run
  strips  10 scrolls, up to 24 sites each. 12 hidden rows, 13 columns, both sides known.
          Baselines see the same six rows: straight line and cubic Hermite curve.
  holes   4 scrolls with at least 20 natural holes. The outlines of real holes are
          copied onto intact regions of the same scroll, up to 20 per size class
          (1-9, 10-49, 50 or more vertices). Baseline: a thin plate through every
          known vertex around the hole.
  error   distance from each hidden vertex's replacement to the published surface.
          "near" is 3 voxels or less, "far" is more than 10.
  confirm (python ... plan --confirm, in a second --work folder) was added after the first
          round showed that a thin plate wins on short gaps. Rule fixed before this
          second draw: use gapclose only for gaps of 10 to 24 rows whose check passes.
          Real outlines of that length are copied onto all 10 scrolls, 24 sites each,
          with a new seed. --scrollphase adds Scrollphase Repair as a second baseline.
  A site is drawn once. A failure to answer is reported, never replaced.
The published mesh is a tracing, not ground truth, and may have been made with the
help of the same family of surface predictions.
"""
import argparse
import csv
import hashlib
import importlib.util
import json
import os
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(name, "1")
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

from gapclose import holes, tifxyz
from gapclose.close import close
from gapclose.geometry import unit
from public_data import PublicPrediction, fetch_mesh

HERE = Path(__file__).resolve().parent
SEED = 20261229
SCANS = {"PHerc0139": "20250728140407", "PHerc0211": "20250821151803", "PHerc0306B": "20250521133212",
         "PHerc0343": "20250521140437", "PHerc0500P2": "20250820143440", "PHerc0800": "20250521135224",
         "PHerc0814": "20250804134230", "PHerc0841": "20250821151531", "PHerc1203": "20250820131727",
         "PHerc1447": "20250521151220"}
ROWS, WIDTH, EDGE = 12, 13, 2
CLASSES = ((1, 9), (10, 49), (50, 10**9))


# --- error ------------------------------------------------------------------

def surface_distance(reference, points, at):
    """Distance from points to the bilinear reference surface near grid positions `at`."""
    ref = reference.astype(float)
    at = at.astype(float)
    rc, top = at.copy(), np.array(ref.shape[:2]) - 2

    def surface(rc):
        cell = np.clip(np.floor(rc).astype(int), 0, top)
        i, j = cell.T
        r, c = (rc - cell).T[..., None]
        a, b, d, e = ref[i, j], ref[i + 1, j], ref[i, j + 1], ref[i + 1, j + 1]
        u = (b - a) * (1 - c) + (e - d) * c
        v = (d - a) * (1 - r) + (e - b) * r
        return a * (1 - r) * (1 - c) + b * r * (1 - c) + d * (1 - r) * c + e * r * c, u, v

    for _ in range(5):
        p, u, v = surface(rc)
        miss = points - p
        uu, vv, uv = (u * u).sum(-1), (v * v).sum(-1), (u * v).sum(-1)
        a, b = (u * miss).sum(-1), (v * miss).sum(-1)
        det = np.maximum(uu * vv - uv * uv, 1e-9)
        step = np.column_stack([(vv * a - uv * b) / det, (uu * b - uv * a) / det])
        rc = np.clip(rc + step, np.maximum(at - EDGE, 0), np.minimum(at + EDGE, top + 1))
    return np.linalg.norm(points - surface(rc)[0], axis=-1)


# --- baselines --------------------------------------------------------------

def line(first, last, n):
    t = (np.arange(1, n + 1) / (n + 1))[:, None, None]
    return first[-1] * (1 - t) + last[0] * t


def hermite(first, last, n):
    t = (np.arange(1, n + 1) / (n + 1))[:, None, None]
    u = 1 - t
    a, b = first[-1].astype(float), last[0].astype(float)
    va, vb = unit(a - first[-2]) * 20, unit(last[1] - b) * 20
    return a * u * u * (1 + 2 * t) + b * t * t * (1 + 2 * u) + (n + 1) * t * u * (u * va - t * vb)


def plate(grid, hidden):
    """Smoothest surface (least squared second differences) through all known vertices."""
    n, m = hidden.shape
    ids = np.arange(n * m).reshape(n, m)
    rows, cols, vals, k = [], [], [], 0
    for terms in (((ids[:-2], 1), (ids[1:-1], -2), (ids[2:], 1)),
                  ((ids[:, :-2], 1), (ids[:, 1:-1], -2), (ids[:, 2:], 1)),
                  ((ids[:-1, :-1], 2**.5), (ids[1:, 1:], 2**.5), (ids[1:, :-1], -2**.5), (ids[:-1, 1:], -2**.5))):
        size = terms[0][0].size
        for where, w in terms:
            rows.append(np.arange(k, k + size))
            cols.append(where.ravel())
            vals.append(np.full(size, float(w)))
        k += size
    A = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), (k, n * m)).tocsc()
    x = grid.reshape(-1, 3).astype(float)
    free = hidden.ravel()
    F = A[:, free]
    x[free] = spsolve((F.T @ F).tocsc(), -(F.T @ (A[:, ~free] @ x[~free]))).reshape(-1, 3)
    return x.reshape(n, m, 3)


def scrollphase(module, grid, hidden, volume, k=5):
    """Scrollphase Repair's published fit (villa PR 3135), unmodified.

    It expects one vertex every 4 voxels, so the mesh is refined with a cubic spline.
    It declines holes wider than 64 of its vertices, about 12 of ours.
    """
    n, m = hidden.shape
    at = lambda size: np.arange((size - 1) * k + 1) / k
    fine = CubicSpline(np.arange(n), plate(grid, hidden), axis=0)(at(n))
    fine = CubicSpline(np.arange(m), fine, axis=1)(at(m))
    lost = np.zeros(fine.shape[:2], bool)
    for r, c in np.argwhere(hidden):
        lost[max(0, (r - 1) * k + 1):(r + 1) * k, max(0, (c - 1) * k + 1):(c + 1) * k] = True
    r, c = np.nonzero(lost)
    cut = np.s_[r.min() - 4:r.max() + 5, c.min() - 4:c.max() + 5]
    chart, mask = fine[cut][..., ::-1].copy(), lost[cut]
    chart[mask] = -1

    class Volume:
        def sample(self, points, direction, radius):
            q = points[..., None, ::-1] + np.arange(-radius, radius + 1)[:, None] * direction[..., None, ::-1]
            low = np.floor(q).astype(np.int64)
            t, value = q - low, 0.
            for corner in np.ndindex(2, 2, 2):
                w = np.prod(np.where(corner, t, 1 - t), axis=-1)
                value = value + w * raw(volume, low + corner)
            return np.clip(value / 255, 0, 1)

    fine[cut] = module.offsets(chart, mask, Volume())[0][..., ::-1]
    return fine[::k, ::k]


def raw(volume, p):
    """Stored values at integer ZYX positions."""
    step = np.array(volume.chunks)
    flat = p.reshape(-1, 3)
    if (flat < 0).any() or (flat >= volume.shape).any():
        raise ValueError("outside the volume")
    index, where = np.unique(flat // step, axis=0, return_inverse=True)
    out = np.empty(len(flat))
    for i, key in enumerate(index):
        use = where.ravel() == i
        out[use] = volume.block(tuple(map(int, key)))[tuple((flat[use] - key * step).T)]
    return out.reshape(p.shape[:-1])


def load_module(path):
    spec = importlib.util.spec_from_file_location("scrollphase_fit", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


# --- sites ------------------------------------------------------------------

def meshes(work):
    entries = [dict(zip(("scroll", "segment", "key"), line.split("\t")))
               for line in (HERE / "meshes.txt").read_text().splitlines()]
    with ThreadPoolExecutor(12) as pool:
        paths = list(pool.map(lambda e: fetch_mesh(e["key"], work / "mesh" / e["scroll"] / e["segment"]), entries))
    out = defaultdict(list)
    for e, p in zip(entries, paths):
        out[e["scroll"]].append((e["segment"], tifxyz.read(p)))
    return out


def intact(ok, n, m):
    """Top-left corners of every fully traced n by m window."""
    s = np.pad(ok.astype(np.int32).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    if ok.shape[0] < n or ok.shape[1] < m:
        return np.empty((0, 2), int)
    return np.argwhere(s[n:, m:] - s[:-n, m:] - s[n:, :-m] + s[:-n, :-m] == n * m)


def draw(rng, pool, n, m):
    for i in rng.permutation(len(pool)):
        spots = intact(tifxyz.present(pool[i][1]), n, m)
        if len(spots):
            return pool[i][0], [int(k) for k in spots[rng.integers(len(spots))]]
    return None


def outlines(pool, shortest=1):
    out = []
    for _, grid in pool:
        found, names = holes.find(grid, shortest=shortest)
        for b in found:
            if not b.reason:
                r, c = np.nonzero(names == b.id)
                out.append(np.column_stack([r - r.min(), c - c.min()]))
    return out


def save_plan(work, sites):
    text = json.dumps(sites)
    (work / "sites.json").write_text(text)
    print(len(sites), "sites, sha256", hashlib.sha256(text.encode()).hexdigest())


def plan_confirmation(work):
    data, sites = meshes(work), []
    shapes = [s for scroll in SCANS for s in outlines(data[scroll], holes.MIN_ROWS)]
    print(len(shapes), "real outlines with a gap of 10 to 24 rows")
    rng = np.random.default_rng(SEED + 1)
    for scroll in SCANS:
        for i in rng.integers(len(shapes), size=24):
            n, m = shapes[i].max(0) + 1 + 2 * 9
            spot = draw(rng, data[scroll], n, m)
            if spot:
                sites.append(dict(kind="hole", scroll=scroll, segment=spot[0], at=spot[1],
                                  size=[int(n), int(m)], outline=(shapes[i] + 9).tolist()))
    save_plan(work, sites)


def plan(work):
    data, sites = meshes(work), []
    for scroll in SCANS:
        rng = np.random.default_rng([SEED, int(hashlib.sha256(scroll.encode()).hexdigest()[:8], 16)])
        pool = data[scroll]
        for _ in range(24):
            spot = draw(rng, pool, ROWS + 6, WIDTH)
            if spot:
                sites.append(dict(kind="strip", scroll=scroll, segment=spot[0], at=spot[1]))
        shapes = outlines(pool)
        if len(shapes) < 20:
            continue
        for low, high in CLASSES:
            group = [s for s in shapes if low <= len(s) <= high]
            for i in rng.permutation(len(group))[:20]:
                n, m = group[i].max(0) + 1 + 2 * 9
                spot = draw(rng, pool, n, m)
                if spot:
                    sites.append(dict(kind="hole", scroll=scroll, segment=spot[0], at=spot[1],
                                      size=[int(n), int(m)], outline=(group[i] + 9).tolist()))
    save_plan(work, sites)


# --- run and score ----------------------------------------------------------

def one(job):
    i, site, work, external = job
    volume = _volume(site["scroll"], work)
    grid = tifxyz.read(work / "mesh" / site["scroll"] / site["segment"])
    r, c = site["at"]
    row = dict(site=i, kind=site["kind"], scroll=site["scroll"], segment=site["segment"], status="answered")
    if site["kind"] == "strip":
        n, m = ROWS + 6, WIDTH
        ref = grid[r:r + n, c:c + m]
        first, last = ref[:3].copy(), ref[-3:].copy()
        at = np.argwhere(np.pad(np.ones((ROWS, m - 4), bool), ((3, 3), (2, 2))))
        answers = dict(line=line(first, last, ROWS), hermite=hermite(first, last, ROWS))
        answers = {k: np.concatenate([first, v, last]) for k, v in answers.items()}
        try:
            answers["gapclose"], apart = close(first, last, volume, ROWS)
            row["fronts_apart"] = float(np.median(apart))
        except ValueError as error:
            row["status"] = f"no answer: {error}"
    else:
        n, m = site["size"]
        ref = grid[r:r + n, c:c + m]
        hidden = np.zeros((n, m), bool)
        hidden[tuple(np.array(site["outline"]).T)] = True
        masked = ref.copy()
        masked[hidden] = tifxyz.MISSING
        at = np.argwhere(hidden)
        answers = dict(plate=plate(masked, hidden))
        # The outline may contain an island of known vertices, never a second hole.
        box = max((b for b in holes.find(masked)[0]), key=lambda b: b.vertices)
        try:
            if box.reason:
                raise ValueError(box.reason)
            patch, apart, direction = holes.fill_one(masked, box, volume)
            here = (box.rows, box.columns)
            row.update(holes.check(patch, direction, masked[here], tifxyz.present(masked)[here]),
                       fronts_apart=float(np.median(apart)), gap=box.span)
            row["status"] = holes.verdict(row)
            full = ref.copy()
            full[here] = patch
            answers["gapclose"] = full
        except ValueError as error:
            row["status"] = f"no answer: {error}"
        if external:
            try:
                answers["scrollphase"] = scrollphase(load_module(external), masked, hidden, volume)
            except (ValueError, IndexError) as error:
                row["scrollphase_status"] = str(error)
    row["vertices"] = len(at)
    for name, answer in answers.items():
        d = surface_distance(ref, answer[tuple(at.T)].astype(float), at)
        row.update({f"{name}_near": int((d <= 3).sum()), f"{name}_far": int((d > 10).sum()),
                    f"{name}_median": round(float(np.median(d)), 3)})
    return row


_open = {}


def _volume(scroll, work):
    if scroll not in _open:
        _open.clear()
        _open[scroll] = PublicPrediction(scroll, SCANS[scroll], work / "surface")
    return _open[scroll]


def run(work, workers, scrolls, external):
    sites = json.loads((work / "sites.json").read_text())
    jobs = [(i, s, work, external) for i, s in enumerate(sites) if not scrolls or s["scroll"] in scrolls]
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(one, jobs, chunksize=6))
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("site", "kind", "scroll"), k))
    name = "results" + ("-" + "-".join(scrolls) if scrolls else "") + ".csv"
    with (work / name).open("w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    print(len(rows), "sites written to", work / name)


def interval(groups, value, draws=2000):
    """Percentile interval, resampling whole segments."""
    keys = sorted(groups)
    rng = np.random.default_rng(SEED)
    got = [value([r for k in rng.integers(len(keys), size=len(keys)) for r in groups[keys[k]]]) for _ in range(draws)]
    return np.percentile(got, [2.5, 97.5])


def table(rows, methods, title):
    n = sum(int(r["vertices"]) for r in rows)
    if not n:
        return
    print(f"\n{title}: {len(rows)} sites, {n} vertices")
    for m in methods:
        near, far = (sum(int(r[f"{m}_{k}"]) for r in rows) for k in ("near", "far"))
        print(f"  {m:9s} near {near:6d} ({near / n:6.1%})   far {far:5d} ({far / n:5.1%})")
    a, b = methods[-1], methods[0]
    groups = defaultdict(list)
    for r in rows:
        groups[r["scroll"], r["segment"]].append(r)
    gain = lambda rs: 100 * sum(int(r[f"{a}_near"]) - int(r[f"{b}_near"]) for r in rs) / sum(int(r["vertices"]) for r in rs)
    low, high = interval(groups, gain)
    d = [int(r[f"{a}_near"]) - int(r[f"{b}_near"]) for r in rows]
    print(f"  {a} minus {b}: {gain(rows):+.1f} points of near, 95% interval [{low:+.1f}, {high:+.1f}] over "
          f"{len(groups)} segments. Better on {sum(x > 0 for x in d)} sites, equal {d.count(0)}, worse {sum(x < 0 for x in d)}")


def score(work):
    rows = [r for p in sorted(work.glob("results*.csv")) for r in csv.DictReader(p.open())]
    if len({r["site"] for r in rows}) != len(rows) or len(rows) != len(json.loads((work / "sites.json").read_text())):
        raise SystemExit("Results do not cover the planned sites exactly once")
    failed = [r for r in rows if r["status"].startswith("no answer")]
    print("No answer:", len(failed), *sorted({r["status"] for r in failed}), sep="\n  ")
    good = [r for r in rows if r not in failed]
    strips = [r for r in good if r["kind"] == "strip"]
    natural = [r for r in good if r["kind"] == "hole"]
    table(strips, ("hermite", "line", "gapclose"), "Strips, all scrolls")
    for s in SCANS:
        table([r for r in strips if r["scroll"] == s], ("hermite", "line", "gapclose"), "Strips, " + s)
    table(natural, ("plate", "gapclose"), "Holes, all")
    other = [r for r in natural if r.get("scrollphase_near")]
    for status in ("filled", "rejected"):
        table([r for r in other if r["status"] == status], ("plate", "scrollphase", "gapclose"),
              f"Holes Scrollphase accepts, our check says {status!r}")
    table([r for r in rows if r.get("scrollphase_near")], ("plate", "scrollphase"), "Every hole Scrollphase accepts")
    for low, high in CLASSES:
        table([r for r in natural if low <= int(r["vertices"]) <= high], ("plate", "gapclose"),
              f"Holes, {low} to {high if high < 10**9 else 'more'} vertices")
    for status in ("filled", "rejected", "unchecked"):
        table([r for r in natural if r["status"] == status], ("plate", "gapclose"), f"Holes the check called {status!r}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("plan", "run", "score"))
    p.add_argument("--work", type=Path, default=Path("data"))
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--scrolls", nargs="*", default=[])
    p.add_argument("--confirm", action="store_true", help="plan the second draw")
    p.add_argument("--scrollphase", type=Path, help="scrollphase_repair/fit.py from villa PR 3135, commit 4e83e01")
    a = p.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    dict(plan=lambda: plan_confirmation(a.work) if a.confirm else plan(a.work),
         run=lambda: run(a.work, a.workers, a.scrolls, a.scrollphase), score=lambda: score(a.work))[a.command]()
