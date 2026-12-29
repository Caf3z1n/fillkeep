"""gapclose list MESH | gapclose fill MESH --surface ZARR --out FOLDER | gapclose apply MESH FOLDER --out NEW
gapclose judge MESH GROWPATCH --surface ZARR --out FOLDER"""
import argparse
from collections import Counter
import csv
from pathlib import Path

import tifffile

from . import holes, tifxyz
from .judge import judge
from .volume import SurfacePrediction

FIELDS = ("id", "status", "vertices", "gap", "along", "row", "column", "checked", "check_median",
          "check_near", "check_far", "fronts_apart", "reason", "decision")
JUDGED = ("id", "status", "score", "agree", "support", "tested", "vertices", "row", "column", "reason", "decision")


def save(folder, grid, name, fields, rows):
    folder.mkdir(parents=True)
    tifxyz.write(folder / "filled.tifxyz", grid, name)
    with (folder / "holes.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(rows)
    print(dict(Counter(r["status"] for r in rows)))
    print("Look at every filled hole in", folder)
    print("Then write accept or reject in the decision column of holes.csv and run gapclose apply")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="gapclose", description="Close gaps in a traced papyrus "
                                     "sheet from both sides, following the surface prediction.")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, text in (("list", "Show which holes can be attempted"),
                       ("fill", "Write a filled copy of the mesh and a report")):
        p = sub.add_parser(name, help=text)
        p.add_argument("mesh", type=Path, help="tifxyz folder, scale 0.05")
        p.add_argument("--limit", type=int, default=holes.MAX_ROWS, help="Longest gap, in vertices")
        p.add_argument("--shortest", type=int, default=holes.MIN_ROWS,
                       help="Shortest gap to attempt. Below 10, smooth interpolation did as well or better")
        if name == "fill":
            p.add_argument("--surface", type=Path, required=True,
                           help="Level 0 of the surface prediction of the same scan (Zarr v2)")
            p.add_argument("--out", type=Path, required=True, help="New folder")
    p = sub.add_parser("apply", help="Keep only the holes a person accepted")
    p.add_argument("mesh", type=Path, help="The original mesh")
    p.add_argument("filled", type=Path, help="Folder written by fill, with accept or reject in the decision column of holes.csv")
    p.add_argument("--out", type=Path, required=True, help="New tifxyz folder")
    p = sub.add_parser("judge", help="Second opinion on a mesh that VC3D's GrowPatch inpainted")
    p.add_argument("mesh", type=Path, help="The mesh before inpainting")
    p.add_argument("growpatch", type=Path, help="The tifxyz folder GrowPatch wrote, with inpaint_support.tif")
    p.add_argument("--surface", type=Path, required=True, help="Level 0 of the surface prediction of the same scan (Zarr v2)")
    p.add_argument("--out", type=Path, required=True, help="New folder")
    args = parser.parse_args(argv)
    if args.command == "apply":
        try:
            if args.out.exists():
                raise FileExistsError(f"{args.out} already exists")
            with (args.filled / "holes.csv").open(newline="", encoding="utf8") as f:
                rows = list(csv.DictReader(f))
            grid, count = holes.apply(tifxyz.read(args.mesh), tifxyz.read(args.filled / "filled.tifxyz"), rows)
            tifxyz.write(args.out, grid, args.mesh.name + "-reviewed")
        except (OSError, ValueError, KeyError) as error:
            parser.exit(2, f"gapclose: {error}\n")
        print(count)
        return 0
    if args.command == "judge":
        try:
            if args.out.exists():
                raise FileExistsError(f"{args.out} already exists")
            grid, reports = judge(tifxyz.read(args.mesh), tifxyz.read(args.growpatch),
                                  tifffile.imread(args.growpatch / "inpaint_support.tif"), SurfacePrediction(args.surface),
                                  lambda r: print(f"hole {r['id']}: {r['status']}, score {r['score']:.2f}", flush=True))
            save(args.out, grid, args.mesh.name + "-judged", JUDGED,
                 sorted(reports, key=lambda r: (r["status"] != "filled", r["score"], r["id"])))
        except (OSError, ValueError, KeyError) as error:
            parser.exit(2, f"gapclose: {error}\n")
        return 0
    if not 1 <= args.shortest <= args.limit <= holes.MAX_ROWS:
        parser.error(f"Use 1 <= --shortest <= --limit <= {holes.MAX_ROWS}")
    try:
        grid = tifxyz.read(args.mesh)
        if args.command == "list":
            found, _ = holes.find(grid, args.limit, args.shortest)
            for b in found:
                print(f"{b.id:5d}  {b.vertices:6d} vertices  row {b.rows.start}, column "
                      f"{b.columns.start}  {b.reason or f'gap of {b.span} along {b.along}'}")
            able = [b for b in found if not b.reason]
            print(f"{len(able)} of {len(found)} holes can be attempted "
                  f"({sum(b.vertices for b in able)} of {sum(b.vertices for b in found)} vertices)")
            return 0
        if args.out.exists():
            raise FileExistsError(f"{args.out} already exists")
        out, reports = holes.fill(grid, SurfacePrediction(args.surface), args.limit, args.shortest,
                                  lambda r: print(f"hole {r['id']}: {r['status']}", flush=True))
        # Holes to look at first, the weakest check on top.
        save(args.out, out, args.mesh.name + "-gapclose", FIELDS,
             sorted(reports, key=lambda r: (r["status"] != "filled", r.get("check_near", 2), r["id"])))
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"gapclose: {error}\n")
    return 0
