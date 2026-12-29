"""Score any keep-or-refuse check on 2,201 GrowPatch fills of artificial holes.

    python bench.py                    the built-in checks
    python bench.py my_verdicts.csv    yours: a csv with the columns id and keep (1 or 0)
    python bench.py --verify           measure every fill again from the stored points

From Python: `for hole in holes("E12"): ...` gives the grid with the hole, VC3D's fill and the flag counts.
Do not hand `reference`, `label`, `far` or `near` to your check: those are the answer.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WAVES = "E7", "E8", "E11", "E12"


def table():
    with (HERE / "holes.csv").open(newline="", encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("height", "width", "vertices", "supported", "weak", "unsupported"):
            r[k] = int(r[k])
        for k in ("far", "near", "plate", "support", "papyrus", "witness_offset"):
            r[k] = float(r[k]) if r[k] else np.nan
    return rows


def holes(*waves):
    """Yield dictionaries with `grid` (hole = -1), `hidden`, `fill`, `reference` and the csv row."""
    rows = table()
    for wave in waves or WAVES:
        with np.load(HERE / "data" / f"{wave}.npz") as z:
            reference, fill, hidden = z["reference"], z["fill"], z["hidden"]
        a = b = 0
        for r in (r for r in rows if r["wave"] == wave):
            shape = r["height"], r["width"]
            n, m = shape[0] * shape[1], r["vertices"]
            mask, ref = hidden[a:a + n].reshape(shape), reference[a:a + n].reshape(*shape, 3)
            grid, full = np.where(mask[..., None], np.float32(-1), ref), ref.copy()
            full[mask] = fill[b:b + m]
            a, b = a + n, b + m
            yield dict(r, grid=grid, hidden=mask, fill=full, reference=ref)


def surface_distance(reference, points, at):
    """Distance from points to the bilinear reference surface near grid positions `at`."""
    ref, rc = reference.astype(float), at.astype(float)
    top = np.array(ref.shape[:2]) - 2

    def surface(rc):
        cell = np.clip(np.floor(rc).astype(int), 0, top)
        (i, j), (r, c) = cell.T, (rc - cell).T[..., None]
        a, b, d, e = ref[i, j], ref[i + 1, j], ref[i, j + 1], ref[i + 1, j + 1]
        return (a * (1 - r) * (1 - c) + b * r * (1 - c) + d * (1 - r) * c + e * r * c,
                (b - a) * (1 - c) + (e - d) * c, (d - a) * (1 - r) + (e - b) * r)
    for _ in range(5):
        p, u, v = surface(rc)
        miss = points - p
        uu, vv, uv, x, y = ((s * t).sum(-1) for s, t in ((u, u), (v, v), (u, v), (u, miss), (v, miss)))
        det = np.maximum(uu * vv - uv * uv, 1e-9)
        step = np.column_stack([(vv * x - uv * y) / det, (uu * y - uv * x) / det])
        rc = np.clip(rc + step, np.maximum(at - EDGE, 0), np.minimum(at + EDGE, top + 1))
    return np.linalg.norm(points - surface(rc)[0], axis=-1)


EDGE = 2      # how far, in vertices, a fill may slide along the sheet before it counts as off


def interval(top, bottom, group, seed=0):
    """95% interval of a share, in points, with whole groups of meshes resampled."""
    parts = np.array([[top[group == g].sum(), bottom[group == g].sum()] for g in np.unique(group)], float)
    draw = parts[np.random.default_rng(seed).integers(len(parts), size=(10000, len(parts)))].sum(1)
    return np.quantile(100 * draw[:, 0] / np.maximum(draw[:, 1], 1), (.025, .975))


def report(rows, checks):
    get = lambda k: np.array([r[k] for r in rows])
    wave, label, group, papyrus = get("wave"), get("label"), get("group"), get("papyrus")
    parts = [(f"{w}, used to choose the rule", wave == w) for w in WAVES[:3]]
    parts += [("E12, the test", wave == "E12"), ("E12, papyrus in the scan", (wave == "E12") & (papyrus >= .8))]
    for title, u in parts:
        good, bad, mid = (u & (label == k) for k in ("good", "bad", "between"))
        print(f"\n{title}: {u.sum()} holes, {good.sum()} good, {bad.sum()} bad, {mid.sum()} between")
        for name, keep in checks.items():
            low, high = interval(good & ~keep, good, group)
            print(f"  {name:28s} good refused {(good & ~keep).sum():4d} = {(good & ~keep).sum() / good.sum():6.1%} [{low:4.1f}, {high:4.1f}]"
                  f"   bad kept {(bad & keep).sum():3d}   between kept {(mid & keep).sum():3d}")


def verify(rows):
    sys.path.insert(0, str(HERE.parent / "src"))
    from fillkeep import plate, score
    worst = np.zeros(4)
    for h in holes():
        m, at = h["hidden"], np.argwhere(h["hidden"])
        d = surface_distance(h["reference"], h["fill"][m].astype(float), at)
        flags = np.repeat([1, 2, 3], [h["supported"], h["weak"], h["unsupported"]])
        near, support = score(h["fill"][m], plate(np.where(m[..., None], 0, h["grid"]), m)[m], flags)
        worst = np.maximum(worst, np.abs([(d > 10).mean() - h["far"], (d <= 3).mean() - h["near"], near - h["plate"], support - h["support"]]))
    print("largest difference from holes.csv: far {:.4f}, near {:.4f}, plate {:.4f}, support {:.4f}".format(*worst))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("verdicts", nargs="?", type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    rows = table()
    if a.verify:
        verify(rows)
        raise SystemExit
    plates, support = np.array([r["plate"] for r in rows]), np.array([r["support"] for r in rows])
    checks = {"VC3D flags >= 0.448": support >= .448, "plate alone >= 0.5": plates >= .5,
              "fillkeep: plate + flags >= 0.86": plates + support >= .86 - 1e-9, "keep everything": np.ones(len(rows), bool)}
    if a.verdicts:
        with a.verdicts.open(newline="", encoding="utf-8-sig") as f:
            mine = {r["id"]: float(r["keep"]) > 0 for r in csv.DictReader(f)}
        missing = [r["id"] for r in rows if r["id"] not in mine]
        if missing:
            raise SystemExit(f"{len(missing)} holes have no verdict, the first is {missing[0]}. A check that cannot answer refuses: use 0")
        checks[a.verdicts.stem] = np.array([mine[r["id"]] for r in rows])
    report(rows, checks)
