"""Is there papyrus at the E12 sites? Written after E12, when a figure showed traces that run through air.

    python papyrus_there.py --package <gapclose folder> --work W [--workers 6]

Reads the CT under every hidden vertex of the reference and of the GrowPatch fill, 7 values along the
normal (3 voxels each way), and keeps the brightest. Nothing here changes the rule or the labels.
Scan pieces are downloaded for one site at a time and removed again.
"""
import argparse
import json
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import growpatch_sites as g
import numpy as np
import trust_sites as t

CT = {"PHercParis4": ("20260411134726-2.400um-0.2m-78keV", 2), "PHerc0009B": ("20250820154339-2.401um-0.3m-77keV", 2),
      "PHerc0139": (t.SCAN["PHerc0139"], 0), "PHerc0500P2": (t.SCAN["PHerc0500P2"], 0),
      "PHerc0814": (t.SCAN["PHerc0814"], 0), "PHerc1447": (t.SCAN["PHerc1447"], 0)}


def one(job):
    a, i, scroll = job
    done = a.work / "ct" / f"{i:04d}.npz"
    if done.exists():
        return i
    t.setup(a.package)
    import fill_public_hole as fig
    from gapclose.geometry import normals
    z = np.load(a.work / "sites" / f"{i:03d}.npz")
    hidden, n = z["hidden"], normals(z["ref"].astype(float))
    along = np.arange(-3, 4)[:, None, None]
    folder = a.work / "ct" / f"tmp{i}"
    points = np.concatenate([z[k][hidden].astype(float) + along * n[hidden] for k in ("ref", "growpatch")], 1)
    points = np.where(np.isfinite(points), points, z["ref"][hidden].mean(0))
    value = fig.scan(f"{scroll}/volumes/{CT[scroll][0]}-masked.zarr/{CT[scroll][1]}/", folder, points)
    shutil.rmtree(folder)
    k = hidden.sum()
    np.savez_compressed(done, ref=value[:, :k], growpatch=value[:, k:])
    return i


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    q.add_argument("--package", type=Path, required=True)
    q.add_argument("--work", type=Path, required=True)
    q.add_argument("--workers", type=int, default=6)
    a = q.parse_args()
    a.package, a.work = a.package.resolve(), a.work.resolve()
    (a.work / "ct").mkdir(exist_ok=True)
    sites = json.loads((a.work / "sites.json").read_text())
    with ProcessPoolExecutor(a.workers) as pool:
        for k, _ in enumerate(pool.map(one, [(a, i, s["scroll"]) for i, s in enumerate(sites)]), 1):
            if k % 100 == 0:
                print(k, flush=True)
