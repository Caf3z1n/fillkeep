"""The frozen E12 rule on natural holes. There is no reference, so this counts disagreements, not mistakes.

    python natural_rule.py --package <gapclose folder> --work <E8 folder>

Fixed before it was run, on the 279 GrowPatch fills that natural_fill.py had made for E8
  rule     plate + (supported + weak / 2) >= 0.86, as in E12, against the flags alone at 0.448.
  counts   kept by both, only by the rule, only by the flags, by neither. Holes and vertices.
  papyrus  the share of the vertices of each fill with papyrus within 3 voxels in the CT, by the same
           reading as papyrus_there.py (Otsu limit per scroll). A fill counts as on papyrus from 80%.
  reading  If most of the fills that only the rule keeps are on papyrus, the rule keeps fills worth a look.
           It does not show that they are on the right sheet. No pass or fail.
"""
import argparse
import json
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import growpatch_sites as g
import numpy as np
import trust_sites as t


def otsu(x):
    count = np.histogram(x, 256, (0, 256))[0]
    w, m = np.cumsum(count), np.cumsum(count * np.arange(256))
    return int(((m[-1] * w / w[-1] - m) ** 2 / (w * (w[-1] - w) + 1e-9)).argmax())


def one(job):
    a, p = job
    t.setup(a.package)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    import fill_public_hole as fig
    from fillkeep.plate import plate
    from gapclose.geometry import normals
    row = json.loads(p.read_text())
    if not p.with_suffix(".npz").exists():
        return dict(row, plate=None)
    z = np.load(p.with_suffix(".npz"))
    masked, hidden, fill = z["masked"], z["hidden"], z["fill"]
    smooth = plate(masked, ~g.tifxyz.present(masked))
    row["plate"] = float((np.linalg.norm(fill - smooth, axis=-1)[hidden] <= 3).mean())
    n = normals(np.where(g.tifxyz.present(fill)[..., None], fill, smooth).astype(float))[hidden]
    points = fill[hidden].astype(float) + np.arange(-3, 4)[:, None, None] * n
    level, factor = (3, 2) if row["scroll"] in t.NEW else (0, 1)
    folder = a.work / "tmp" / f"ct-{row['scroll']}-{row['mesh'][:14]}-{row['hole']}"
    value = fig.scan(f"{row['scroll']}/volumes/{t.SCAN[row['scroll']]}-masked.zarr/{level}/", folder,
                     points if factor == 1 else (points + .5) / factor - .5)
    shutil.rmtree(folder)
    return dict(row, brightest=value.max(0).tolist(), values=value.ravel().tolist())


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    q.add_argument("--package", type=Path, required=True)
    q.add_argument("--work", type=Path, required=True)
    q.add_argument("--workers", type=int, default=6)
    a = q.parse_args()
    a.package, a.work = a.package.resolve(), a.work.resolve()
    with ProcessPoolExecutor(a.workers) as pool:
        rows = list(pool.map(one, [(a, p) for p in sorted((a.work / "natural").glob("*/*/*.json"))]))
    print(len(rows), "holes,", sum(r["plate"] is None for r in rows), "without a complete fill")
    rows = [r for r in rows if r["plate"] is not None]
    limit = {s: otsu(np.concatenate([[v for v in r["values"] if v > 0] for r in rows if r["scroll"] == s]))
             for s in {r["scroll"] for r in rows}}
    for r in rows:
        r["papyrus"] = float((np.array(r.pop("brightest")) > limit[r["scroll"]]).mean())
        r.pop("values")
        r["rule"], r["flags"] = r["plate"] + r["vc3d"] >= .86 - 1e-9, r["vc3d"] >= .448
    for title, k in (("both", (True, True)), ("only the rule", (True, False)), ("only the flags", (False, True)), ("neither", (False, False))):
        u = [r for r in rows if (r["rule"], r["flags"]) == k]
        on = sum(r["papyrus"] >= .8 for r in u)
        print(f"kept by {title:15s} {len(u):4d} holes, {sum(r['vertices'] for r in u):6d} vertices, {on:4d} on papyrus, "
              f"{sum(r['papyrus'] < .5 for r in u):3d} mostly in air")
    (a.work / "natural_rule.json").write_text(json.dumps(rows))
