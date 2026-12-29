"""Fill natural holes with GrowPatch, keep the fills our rule trusts, and draw a review PDF.

    python natural_fill.py --package <gapclose folder> --work W fill --vc <folder with the vc tools>
    python natural_fill.py --package <gapclose folder> --work W apply
    python natural_fill.py --package <gapclose folder> --work W review --skip decided.csv

Holes      every enclosed hole of the public meshes, longer side 10 to 40 vertices and shorter
           side 4 to 24, the sizes that E8 tested.
Rule       agree + vc3d >= 0.777, exactly as fixed before E8. A trusted fill is a proposal.
           There is no reference inside a natural hole, so only a person can accept it.
Review     20 proposals drawn at random with a fixed seed, leaving out holes already decided,
           so that the share accepted says something about the rest.
"""
import argparse
import csv
import json
import shutil
import subprocess
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import growpatch_sites as g
import numpy as np
import trust_sites as t

CUT, MARGIN, SEED, CASES = t.CUT["ours"], 9, 20261232, 20
BLUE, PINK, ORANGE = "#4aa3df", "#d2618c", "#e8a33d"
MICRONS = {s: float(v.split("-")[1][:-2]) * (4 if s in t.NEW else 1) for s, v in t.SCAN.items()}


def holes_of(grid):
    from scipy.ndimage import find_objects, label
    names, _ = label(~g.tifxyz.present(grid))
    for i, (r, c) in enumerate(find_objects(names), 1):
        size = sorted((r.stop - r.start, c.stop - c.start))
        if r.start and c.start and r.stop < names.shape[0] and c.stop < names.shape[1] and 4 <= size[0] <= 24 and 10 <= size[1] <= 40:
            yield i, r, c, names


def one(job):
    a, scroll, name = job
    if not g.__dict__.get("pb"):
        t.setup(a.package)
    out = a.work / "natural" / scroll / name
    out.mkdir(parents=True, exist_ok=True)
    grid, rows = g.tifxyz.read(a.work / "mesh" / scroll / name), []
    volume = t.prediction(a, scroll)
    for i, r, c, names in holes_of(grid):
        done = out / f"{i}.json"
        if done.exists():
            rows.append(json.loads(done.read_text()))
            continue
        r0, c0 = max(r.start - MARGIN, 0), max(c.start - MARGIN, 0)
        cut = np.s_[r0:r.stop + MARGIN, c0:c.stop + MARGIN]
        masked, hidden = grid[cut].copy(), names[cut] == i
        row = dict(scroll=scroll, mesh=name, hole=i, row=r.start, column=c.start, vertices=int(hidden.sum()),
                   high=r.stop - r.start, wide=c.stop - c.start, r0=r0, c0=c0, note="")
        folder = a.work / "tmp" / f"n{i}-{time.time_ns()}"
        folder.mkdir(parents=True)
        fill, second = None, None
        try:
            fill, flags, extra = g.growpatch(a, volume, masked, folder)
            row.update(extra)
            shutil.rmtree(folder)
            if not g.tifxyz.present(fill)[hidden].all():
                fill, row["note"] = None, "GrowPatch left vertices open"
        except (RuntimeError, ValueError, subprocess.TimeoutExpired) as error:
            row["note"] = str(error)[:100]
        if fill is not None:
            f = flags[hidden] if flags is not None else np.zeros(hidden.sum())
            row["vc3d"] = float(((f == 1) + .5 * (f == 2)).mean())
            row["agree"] = 0.
            box = next((b for b in g.holes.find(masked)[0] if hidden[b.rows, b.columns].any()
                        and b.vertices == row["vertices"]), None)
            try:
                if box is None or box.reason:
                    raise ValueError(box.reason if box else "not enclosed in the crop")
                patch, _, _ = g.holes.fill_one(masked, box, volume)
                second = masked.copy()
                here = (box.rows, box.columns)
                second[here][hidden[here]] = patch[hidden[here]]
                row["agree"] = float((np.linalg.norm(second[hidden] - fill[hidden], axis=-1) <= 3).mean())
            except ValueError as error:
                row["note"] = "no second opinion: " + str(error)[:70]
            row["trust"] = row["agree"] + row["vc3d"]
            clean = masked.copy()
            clean[hidden] = fill[hidden]
            np.savez_compressed(out / f"{i}.npz", masked=masked, hidden=hidden, fill=clean,
                                second=second if second is not None else np.full_like(masked, -1))
        done.write_text(json.dumps(row))
        rows.append(row)
    volume.block.cache_clear()
    return rows


def everything(a):
    return [json.loads(p.read_text()) for p in sorted((a.work / "natural").glob("*/*/*.json"))]


def fill(a):
    jobs = [(a, s.parent.name, s.name) for s in sorted((a.work / "mesh").glob("*/*")) if s.parent.name in t.SCAN]
    if a.reserved_only_after != "yes":
        raise SystemExit("E8 must pass first. Then add --reserved-only-after yes")
    n, start = 0, time.time()
    with ProcessPoolExecutor(a.workers) as pool:
        for k, rows in enumerate(pool.map(one, jobs), 1):
            n += len(rows)
            if rows:
                print(f"mesh {k}/{len(jobs)}, {n} holes, {time.time() - start:.0f} s", flush=True)
    print("done")


def area(grid, new, micron):
    """cm2 of the cells that exist only because of the new vertices."""
    ok = g.tifxyz.present(grid)
    full = lambda m: m[1:, 1:] & m[:-1, :-1] & m[1:, :-1] & m[:-1, 1:]
    cell = .5 * np.linalg.norm(np.cross(grid[1:, 1:] - grid[:-1, :-1], grid[1:, :-1] - grid[:-1, 1:]), axis=-1)
    return float(cell[full(ok) & ~full(ok & ~new)].sum() * (micron / 1e4) ** 2)


def apply(a):
    """One filled copy per mesh with every trusted fill, and proposals.csv."""
    rows, made = everything(a), []
    out = a.work / "proposed"
    out.mkdir()
    for scroll, name in sorted({(r["scroll"], r["mesh"]) for r in rows}):
        source = g.tifxyz.read(a.work / "mesh" / scroll / name)
        grid = source.copy()
        for r in (r for r in rows if (r["scroll"], r["mesh"]) == (scroll, name) and r.get("trust", -1) >= CUT):
            z = np.load(a.work / "natural" / scroll / name / f"{r['hole']}.npz")
            here = np.s_[r["r0"]:r["r0"] + z["hidden"].shape[0], r["c0"]:r["c0"] + z["hidden"].shape[1]]
            alone = source.copy()
            alone[here][z["hidden"]] = z["fill"][z["hidden"]]
            grid[here][z["hidden"]] = z["fill"][z["hidden"]]
            new = np.zeros(source.shape[:2], bool)
            new[here] = z["hidden"]
            r["area_cm2"] = round(area(alone, new, MICRONS[scroll]), 4)
            made.append(r)
        ok = g.tifxyz.present(source)
        if not np.array_equal(grid[ok], source[ok]):
            raise RuntimeError("A known vertex changed")
        if (g.tifxyz.present(grid) & ~ok).any():
            g.tifxyz.write(out / scroll / f"{name}-proposed.tifxyz", grid)
    keys = ("scroll", "mesh", "hole", "row", "column", "high", "wide", "vertices", "agree", "vc3d", "trust", "area_cm2")
    with (a.work / "proposals.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(made)
    total, kept = Counter(), Counter()
    for r in rows:
        total[r["scroll"]] += 1
    for r in made:
        kept[r["scroll"]] += 1
    print(len(rows), "holes,", len(made), "proposed,", round(sum(r["area_cm2"] for r in made), 2), "cm2")
    for s in total:
        print(f"  {s}: {kept[s]} of {total[s]}, {sum(r['area_cm2'] for r in made if r['scroll'] == s):.2f} cm2")


# ------------------------------------------------------------- review

def page(a, plt, r, number, count):
    import fill_public_hole as fig
    from matplotlib.patches import Rectangle  # noqa: F401  (keeps matplotlib's registry loaded)
    z = np.load(a.work / "natural" / r["scroll"] / r["mesh"] / f"{r['hole']}.npz")
    hidden, scroll = z["hidden"], r["scroll"]
    level, factor = (2, 1) if scroll in t.NEW else (0, 1)
    prefix, mm = f"{scroll}/volumes/{t.SCAN[scroll]}-masked.zarr/{level}/", MICRONS[scroll] / 1e3
    look = lambda points: fig.scan(prefix, a.work / "scan0", points)
    other = ~g.tifxyz.present(z["masked"]) & ~hidden
    fine = fig.refine(g.pb.plate(z["fill"], other) if other.any() else z["fill"])
    smooth = fig.refine(g.pb.plate(z["masked"], hidden | other))
    shape = fine.shape[:2]
    big = lambda m: np.repeat(np.repeat(m, 20, 0), 20, 1)[10:10 + shape[0], 10:10 + shape[1]]
    hole, away = big(hidden), big(other)
    flat, plain = look(fine), look(smooth)
    low, high = np.percentile(flat[~away], (1, 99.5))
    f = plt.figure(figsize=(15.4, 10.4), constrained_layout=True)
    top, bottom = f.subfigures(2, 1, height_ratios=(1, 1.05))
    size = [0, shape[1] * mm, shape[0] * mm, 0]
    for ax, (title, image) in zip(top.subplots(1, 3), (
            ("Malha publicada", np.where(hole | away, np.nan, flat)), ("Interpolação simples", np.where(away, np.nan, plain)),
            ("Preenchimento proposto", np.where(away, np.nan, flat)))):
        ax.imshow(image, cmap="gray", vmin=low, vmax=high, extent=size)
        ax.contour(np.arange(shape[1]) * mm, np.arange(shape[0]) * mm, hole, [.5], colors=ORANGE, linewidths=1)
        ax.set(title=title, xlabel="mm, papiro aplainado")
    middle = np.argwhere(hole)
    middle = middle[np.abs(middle - middle.mean(0)).sum(1).argmin()]
    centre = fine[tuple(middle)]
    ax, cut_ax = bottom.subplots(1, 2, width_ratios=(1, 1.35))
    half = 150
    y, x = np.mgrid[centre[1] - half:centre[1] + half:601j, centre[2] - half:centre[2] + half:601j]
    image = look(np.stack([np.full_like(y, centre[0]), y, x], -1))
    ax.imshow(image, cmap="gray", extent=[-half * mm, half * mm, half * mm, -half * mm],
              vmin=np.percentile(image, 1), vmax=np.percentile(image, 99.5))
    at, p = fig.crossings(fine, centre[0])
    i, j = np.clip(at.round().astype(int), 0, np.array(shape) - 1).T
    for use, colour, word in ((~hole[i, j] & ~away[i, j], BLUE, "malha publicada"), (hole[i, j], ORANGE, "proposto")):
        ax.plot((p[use, 1] - centre[2]) * mm, (p[use, 0] - centre[1]) * mm, ".", ms=2.5, color=colour, label=word)
    ax.set(xlim=(-half * mm, half * mm), ylim=(half * mm, -half * mm), xlabel="mm", title=f"Corte XY da tomografia, z = {centre[0]:.0f}")
    ax.legend(loc="lower right", fontsize=9, markerscale=4)
    side = np.cross(*np.gradient(fine, axis=(0, 1)))[middle[0]]
    side /= np.linalg.norm(side, axis=-1, keepdims=True)
    line = fine[middle[0]]
    cut = look(line[None] + np.arange(-60, 61)[:, None, None] * side[None])
    along = np.arange(shape[1]) * mm
    cut_ax.imshow(cut, cmap="gray", aspect="auto", extent=[0, along[-1], 60 * mm, -60 * mm],
                  vmin=np.percentile(cut, 1), vmax=np.percentile(cut, 99.5))
    row, off = hole[middle[0]], away[middle[0]]
    cut_ax.plot(along, np.where(row | off, np.nan, 0.), color=BLUE, lw=1.2, label="malha publicada")
    cut_ax.plot(along, np.where(row, 0., np.nan), color=ORANGE, lw=1.2, label="proposto")
    cut_ax.set(xlabel="mm ao longo da malha", ylabel="mm a partir da folha", title="Corte pelo buraco, endireitado sobre a folha proposta")
    f.suptitle(f"Caso {number} de {count}", fontsize=22, color="#c55a11", x=.02, ha="left")
    f.text(.98, .975, f"{scroll}, {r['mesh'][:40]}, buraco {r['hole']}, {r['vertices']} vértices", ha="right", fontsize=10)
    return f


def review(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    rows = list(csv.DictReader((a.work / "proposals.csv").open()))
    seen = set()
    if a.skip:
        for d in csv.DictReader(a.skip.open(encoding="utf-8-sig")):
            seen.add((d["papiro"], d["malha"], int(d["linha"]), int(d["coluna"])))
    # Old lists give the corner of a widened box, so compare with some slack.
    near = lambda r: any(s == r["scroll"] and m == r["mesh"] and abs(y - int(r["row"])) <= 6 and abs(x - int(r["column"])) <= 6
                         for s, m, y, x in seen)
    left = [r for r in rows if not near(r)]
    pick = np.random.default_rng(SEED).permutation(len(left))[:CASES]
    print(len(rows), "proposals,", len(rows) - len(left), "already decided,", len(pick), "drawn")
    with PdfPages(a.work / "review.pdf") as pdf, (a.work / "review.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(("caso", "papiro", "malha", "buraco", "linha", "coluna", "vertices", "area_cm2", "revisao"))
        for n, k in enumerate(pick, 1):
            r = left[k]
            shown = page(a, plt, r, n, len(pick))
            pdf.savefig(shown, dpi=110)
            plt.close(shown)
            w.writerow((n, r["scroll"], r["mesh"], r["hole"], r["row"], r["column"], r["vertices"], r["area_cm2"], ""))
            print("page", n, flush=True)


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    q.add_argument("action", choices=("fill", "apply", "review"))
    q.add_argument("--package", type=Path, required=True)
    q.add_argument("--work", type=Path, required=True)
    q.add_argument("--vc", default="")
    q.add_argument("--wsl", action="store_true")
    q.add_argument("--workers", type=int, default=3)
    q.add_argument("--limit", type=int, default=1800)
    q.add_argument("--skip", type=Path)
    q.add_argument("--reserved-only-after", default="no")
    a = q.parse_args()
    a.package, a.work = a.package.resolve(), a.work.resolve()
    t.setup(a.package)
    {"fill": fill, "apply": apply, "review": review}[a.action](a)
