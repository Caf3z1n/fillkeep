"""fillkeep MESH FILLED --out FOLDER"""
import argparse
import csv
import json
import shutil
from pathlib import Path

import numpy as np
import tifffile

from .check import check, present

FIELDS = "id", "status", "score", "plate", "support", "tested", "vertices", "row", "column", "reason"


def read(folder):
    grid = np.stack([tifffile.imread(Path(folder) / f"{c}.tif") for c in "xyz"], -1)
    meta = json.loads((Path(folder) / "meta.json").read_text())
    if not np.allclose(meta.get("scale", [0, 0]), .05, atol=1e-6):
        raise ValueError(f"{folder}: fillkeep was tested with one vertex every 20 voxels (scale 0.05) only")
    grid[~present(grid)] = -1
    return grid


def main(argv=None):
    p = argparse.ArgumentParser(prog="fillkeep", description="Which GrowPatch inpaint fills can be kept?")
    p.add_argument("mesh", type=Path, help="the tifxyz mesh before inpainting")
    p.add_argument("filled", type=Path, help="the tifxyz folder that vc_grow_seg_from_seed --inpaint wrote")
    p.add_argument("--out", type=Path, required=True, help="new folder")
    a = p.parse_args(argv)
    try:
        if a.out.exists():
            raise FileExistsError(f"{a.out} already exists")
        grid, reports = check(read(a.mesh), read(a.filled), tifffile.imread(a.filled / "inpaint_support.tif"))
        mesh = a.out / "checked.tifxyz"
        mesh.mkdir(parents=True)
        for k, c in enumerate("xyz"):
            tifffile.imwrite(mesh / f"{c}.tif", np.ascontiguousarray(grid[..., k]))
        shutil.copyfile(a.mesh / "meta.json", mesh / "meta.json")
        with (a.out / "holes.csv").open("w", newline="", encoding="utf8") as f:
            w = csv.DictWriter(f, FIELDS)
            w.writeheader()
            w.writerows(sorted(reports, key=lambda r: (r["status"], r["score"])))
    except (OSError, ValueError, KeyError) as error:
        p.exit(2, f"fillkeep: {error}\n")
    kept = sum(r["status"] == "kept" for r in reports)
    print(f"{kept} of {len(reports)} holes kept, {len(reports) - kept} left open. See {a.out / 'holes.csv'}")
    return 0
