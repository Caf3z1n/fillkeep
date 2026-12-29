"""gapclose against VC3D's GrowPatch inpaint on the 240 sites of an earlier gapclose test.

    python growpatch_sites.py --package <gapclose folder> --work W check  --vc <folder with the vc tools>
    python growpatch_sites.py --package <gapclose folder> --work W run    --vc <same> --workers 2
    python growpatch_sites.py --package <gapclose folder> --work W score
    python growpatch_sites.py --package <gapclose folder> --work W draw

`check` runs one site and says OK or what is missing. `run` resumes after a stop. `score`
prints the verdict and writes summary.json. `draw` makes three figures per scroll by a fixed
rule. Add --wsl when the vc tools are Linux programs called from Windows.

Protocol, fixed before any GrowPatch output was seen for these sites
  sites     the frozen list of that test, sha256 0ec519c7..., taken in turns across the
            10 scrolls. At least 12 turns (120 sites) must be complete before scoring.
  inputs    both methods get the same masked crop, with 9 known vertices on every side.
            GrowPatch gets normals (spiral step 20, threshold 128, every slice) made on a box
            100 voxels larger than the crop. generations 0, resume-opt skip, seed 20261229.
  primary   H15: "gapclose where its check passes, GrowPatch elsewhere" places more hidden
            vertices within 3 voxels than GrowPatch alone, and no more beyond 10 voxels.
            Passes if the 95% interval of the near gain, over segments, is above zero, the
            far count does not rise, and both also hold on sites where both tools answered.
  second    H16: agreement between the two tools (80% of the hidden vertices within 3 voxels
            of each other) accepts more vertices than the check, with 0.5% or less beyond 10.
            H17: among vertices VC3D flags as supported, how many are beyond 10 voxels.
            These two are descriptive. Nothing is tuned on them.
  Omissions are counted apart from errors and are never near.
"""
import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import numpy as np

SITES = "0ec519c7"
TURNS, PAD, SEED = 12, 100, 20261229


def tools(a):
    """Command prefix and path style for the two vc programs."""
    def find(name):
        if a.wsl:
            return ["wsl", "--", f"{a.vc.rstrip('/')}/{name}" if a.vc else name]
        for p in (Path(a.vc) / name, Path(a.vc) / f"{name}.exe") if a.vc else ():
            if p.exists():
                return [str(p)]
        found = shutil.which(name)
        if found:
            return [found]
        raise SystemExit(f"{name} not found. Pass its folder with --vc")

    def path(p):
        p = str(Path(p).resolve())
        return f"/mnt/{p[0].lower()}{p[2:]}".replace("\\", "/") if a.wsl and p[1:2] == ":" else p
    return find("vc_gen_normalgrids"), find("vc_grow_seg_from_seed"), path


def turns(sites):
    """Site numbers in turns: first site of every scroll, then the second of every scroll."""
    seen, order = defaultdict(int), []
    for i, s in enumerate(sites):
        order.append((seen[s["scroll"]], i))
        seen[s["scroll"]] += 1
    return sorted(order)


def box_volume(volume, low, high):
    """Copy a box of the surface prediction. Unpublished chunks become zero and are counted."""
    out, lost = np.zeros(high - low, np.uint8), 0
    step = np.array(volume.chunks)
    for k in np.ndindex(*((high - 1) // step - low // step + 1)):
        k = low // step + k
        a, b = np.maximum(k * step, low), np.minimum((k + 1) * step, high)
        try:
            block = volume.block(tuple(int(i) for i in k))
        except ValueError:
            lost += 1
            continue
        out[tuple(slice(p, q) for p, q in zip(a - low, b - low))] = \
            block[tuple(slice(p, q) for p, q in zip(a - k * step, b - k * step))]
    return out, lost


def save_volume(folder, data):
    import zarr
    folder.mkdir(parents=True)
    z = zarr.open_array(str(folder / "0"), mode="w", shape=data.shape, chunks=(128,) * 3, dtype="u1",
                        fill_value=0, dimension_separator="/")
    z[:] = data
    (folder / ".zgroup").write_text('{"zarr_format": 2}')
    (folder / ".zattrs").write_text(json.dumps(dict(multiscales=[dict(
        version="0.4", axes=[dict(name=n, type="space") for n in "zyx"], datasets=[dict(
            path="0", coordinateTransformations=[dict(type="scale", scale=[1., 1., 1.])])])])))
    s, h, w = data.shape
    (folder / "meta.json").write_text(json.dumps(dict(type="vol", uuid=folder.name, name=folder.name, format="zarr",
                                                      width=w, height=h, slices=s, voxelsize=1.)))


def call(command, log, limit):
    with log.open("a", encoding="utf8") as f:
        f.write("\n$ " + " ".join(command) + "\n")
        f.flush()
        return subprocess.run(command, stdout=f, stderr=subprocess.STDOUT, timeout=limit).returncode


def growpatch(a, volume, masked, folder):
    """Return the inpainted crop, VC3D's support flags or None, and a note."""
    gen, grow, path = tools(a)
    ok = tifxyz.present(masked)
    low = np.maximum(np.floor(masked[ok].min(0)).astype(int) - PAD, 0)
    high = np.minimum(np.ceil(masked[ok].max(0)).astype(int) + PAD, volume.shape)
    data, lost = box_volume(volume, low, high)
    save_volume(folder / "box", data)
    local = masked.copy()
    local[ok] -= low.astype(np.float32)
    tifxyz.write(folder / "masked", local)
    (folder / "params.json").write_text(json.dumps(dict(
        generations=0, step_size=20, min_area_cm=0, voxelsize=1., normal_grid_path=path(folder / "grids"),
        cache_root=path(folder / "cache"))))
    log = folder / "log.txt"
    start = time.time()
    if call(gen + ["generate", "-i", path(folder / "box"), "-o", path(folder / "grids"), "--spiral-step", "20",
                   "--threshold", "128", "--sparse-volume", "1", "--preview-every", "0"], log, a.limit):
        raise RuntimeError("vc_gen_normalgrids failed")
    middle = time.time()
    (folder / "out").mkdir()
    if call(grow + ["-v", path(folder / "box"), "-t", path(folder / "out"), "-p", path(folder / "params.json"),
                    "--resume", path(folder / "masked"), "--inpaint", "--resume-opt", "skip",
                    "--rng-seed", str(SEED)], log, a.limit):
        raise RuntimeError("vc_grow_seg_from_seed failed")
    made = [p.parent for p in (folder / "out").rglob("x.tif")]
    if len(made) != 1:
        raise RuntimeError(f"expected one output mesh, found {len(made)}")
    import tifffile
    x = np.stack([tifffile.imread(made[0] / f"{k}.tif") for k in "zyx"], -1).astype(np.float32)
    if x.shape != masked.shape:
        raise RuntimeError(f"output grid {x.shape[:2]}, expected {masked.shape[:2]}")
    have = np.isfinite(x).all(-1) & (x > 0).all(-1)
    x[have] += low.astype(np.float32)
    x[~have] = -1
    if (have & ok).sum() != ok.sum() or np.abs(x[ok] - masked[ok]).max() > .01:
        raise RuntimeError("known vertices moved")
    flags = made[0] / "inpaint_support.tif"
    flags = tifffile.imread(flags) if flags.exists() else None
    if flags is not None and flags.shape != have.shape:
        flags = None
    return x, flags, dict(missing_chunks=lost, seconds_normals=round(middle - start, 1),
                          seconds_inpaint=round(time.time() - middle, 1))


def prediction(a, scroll):
    return pb.PublicPrediction(scroll, pb.SCANS[scroll], a.work / "surface")


def one(a, i, site):
    done = a.work / "sites" / f"{i:03d}.json"
    if done.exists():
        return json.loads(done.read_text())
    folder = a.work / "tmp" / f"{i:03d}-{os.getpid()}-{time.time_ns()}"
    folder.mkdir(parents=True)
    volume = prediction(a, site["scroll"])
    grid = tifxyz.read(a.work / "mesh" / site["scroll"] / site["segment"])
    (r, c), (n, m) = site["at"], site["size"]
    ref = grid[r:r + n, c:c + m]
    hidden = np.zeros((n, m), bool)
    hidden[tuple(np.array(site["outline"]).T)] = True
    masked = ref.copy()
    masked[hidden] = -1
    at = np.argwhere(hidden)
    row = dict(site=i, scroll=site["scroll"], segment=site["segment"], vertices=len(at), status="", note="")
    answer = dict(ref=ref, hidden=hidden, plate=pb.plate(masked, hidden).astype(np.float32))
    box = max(holes.find(masked)[0], key=lambda b: b.vertices)
    try:
        if box.reason:
            raise ValueError(box.reason)
        patch, _, direction = holes.fill_one(masked, box, volume)
        here = (box.rows, box.columns)
        row["status"] = holes.verdict(holes.check(patch, direction, masked[here], tifxyz.present(masked)[here]))
        full = masked.copy()
        full[here][hidden[here]] = patch[hidden[here]]
        answer["gapclose"] = full
    except ValueError as error:
        row["status"], row["note"] = "no answer", str(error)
    try:
        answer["growpatch"], flags, extra = growpatch(a, volume, masked, folder)
        row.update(extra, growpatch_status="ran")
    except (RuntimeError, subprocess.TimeoutExpired) as error:
        flags = None
        row.update(growpatch_status="failed: " + str(error)[:120])
    known = {}
    for name in ("plate", "gapclose", "growpatch"):
        x = answer.get(name)
        have = tifxyz.present(x)[hidden] if x is not None else np.zeros(len(at), bool)
        d = np.full(len(at), np.nan)
        if have.any():
            d[have] = pb.surface_distance(ref, x[hidden][have].astype(float), at[have])
        known[name] = have
        row.update({f"{name}_given": int(have.sum()), f"{name}_near": int((d <= 3).sum()),
                    f"{name}_far": int((d > 10).sum())})
        if name == "growpatch" and flags is not None:
            f = flags[hidden]
            for value, word in ((1, "supported"), (2, "weak"), (3, "unsupported")):
                row[f"flag_{word}"], row[f"flag_{word}_far"] = int((f == value).sum()), int((d[f == value] > 10).sum())
    both = known["gapclose"] & known["growpatch"]
    if both.any():
        apart = np.linalg.norm(answer["gapclose"][hidden][both] - answer["growpatch"][hidden][both], axis=-1)
        row["agree"] = float((apart <= 3).sum() / len(at))
    volume.block.cache_clear()                        # the cached reader keeps itself alive otherwise
    (a.work / "sites").mkdir(exist_ok=True)
    np.savez_compressed(a.work / "sites" / f"{i:03d}.npz", **answer)
    if row["growpatch_status"] == "ran":
        shutil.rmtree(folder)
    part = done.with_suffix(".part")
    part.write_text(json.dumps(row))
    part.replace(done)
    return row


def load_sites(a):
    if not (a.work / "sites.json").exists():
        pb.plan_confirmation(a.work)
    text = (a.work / "sites.json").read_text()
    if not hashlib.sha256(text.encode()).hexdigest().startswith(SITES):
        raise SystemExit("This is not the frozen site list")
    return json.loads(text)


def check(a):
    sites = load_sites(a)
    tools(a)
    row = one(a, *(lambda i: (i, sites[i]))(turns(sites)[0][1]))
    print(json.dumps(row, indent=1))
    if row["growpatch_status"] != "ran" or not row["growpatch_given"]:
        raise SystemExit(f"FAILED. Read the newest log.txt under {a.work / 'tmp'}, then delete sites/{row['site']:03d}.json")
    print("OK")


def run(a):
    sites = load_sites(a)
    order = [i for _, i in turns(sites)]
    start, todo = time.time(), [i for i in order if not (a.work / "sites" / f"{i:03d}.json").exists()]
    print(f"{len(order) - len(todo)} done, {len(todo)} to go", flush=True)
    with ThreadPoolExecutor(a.workers) as pool:
        for n, row in enumerate(pool.map(lambda i: one(a, i, sites[i]), todo), 1):
            left = (time.time() - start) / n * (len(todo) - n) / 60
            print(f"{n}/{len(todo)} site {row['site']} {row['scroll']} {row['status']}, GrowPatch "
                  f"{row['growpatch_status']}, about {left:.0f} min left", flush=True)


def finished(a):
    """Rows of every complete turn, in the fixed order."""
    sites, rows = load_sites(a), []
    groups = defaultdict(list)
    for t, i in turns(sites):
        groups[t].append(i)
    for t in sorted(groups):
        files = [a.work / "sites" / f"{i:03d}.json" for i in groups[t]]
        if not all(f.exists() for f in files):
            break
        rows += [json.loads(f.read_text()) for f in files]
    else:
        t += 1
    return t, rows


def compare(rows, near_of, far_of):
    """Gain of the first over the second, in points of hidden vertices, resampling segments."""
    groups = defaultdict(list)
    for r in rows:
        groups[r["scroll"], r["segment"]].append(
            (near_of(r) - r["growpatch_near"], far_of(r) - r["growpatch_far"], r["vertices"]))
    g = np.array([np.sum(v, 0) for _, v in sorted(groups.items())], float)
    pick = np.random.default_rng(SEED).integers(len(g), size=(10000, len(g)))
    draws = 100 * g[pick, 0].sum(1) / g[pick, 2].sum(1)
    return dict(near=100 * g[:, 0].sum() / g[:, 2].sum(), low=float(np.quantile(draws, .025)),
                high=float(np.quantile(draws, .975)), far=int(g[:, 1].sum()), segments=len(g))


def score(a):
    t, rows = finished(a)
    if t < TURNS:
        raise SystemExit(f"Only {t} complete turns. The protocol needs {TURNS}")
    broken = [r for r in rows if r["growpatch_status"] != "ran"]
    print(f"{len(rows)} sites, {t} turns. GrowPatch runs that failed: {len(broken)}")
    for title, use in (("All sites", rows), ("Our check passed", [r for r in rows if r["status"] == "filled"]),
                       ("Our check rejected", [r for r in rows if r["status"] == "rejected"])):
        n = sum(r["vertices"] for r in use)
        print(f"\n{title}: {len(use)} sites, {n} vertices")
        for m in ("plate", "growpatch", "gapclose"):
            near, far, given = (sum(r[f"{m}_{k}"] for r in use) for k in ("near", "far", "given"))
            print(f"  {m:9s} near {near:6d} ({near / max(n, 1):6.1%})  far {far:5d} ({far / max(n, 1):5.1%})  omitted {n - given}")
    passed = lambda r: r["status"] == "filled"
    mix = lambda k: lambda r: r[f"gapclose_{k}"] if passed(r) else r[f"growpatch_{k}"]
    whole = compare(rows, mix("near"), mix("far"))
    both = compare([r for r in rows if r["growpatch_given"] == r["vertices"]], mix("near"), mix("far"))
    alone = compare(rows, lambda r: r["gapclose_near"], lambda r: r["gapclose_far"])
    for name, v in (("Combined minus GrowPatch, all sites", whole),
                    ("Combined minus GrowPatch, GrowPatch complete", both), ("gapclose alone minus GrowPatch", alone)):
        print(f"\n{name}: near {v['near']:+.2f} points [{v['low']:+.2f}, {v['high']:+.2f}], far {v['far']:+d}, {v['segments']} segments")
    good = len(broken) <= .05 * len(rows) and all(v["low"] > 0 and v["far"] <= 0 for v in (whole, both))
    agree = [r for r in rows if r.get("agree", 0) >= .8]
    size = lambda rs, k="vertices": sum(r[k] for r in rs)
    accepted = [r for r in rows if passed(r)]
    share = size(agree, "gapclose_far") / max(size(agree), 1)
    h16 = size(agree) > size(accepted) and share <= .005
    print(f"\nH16 agreement accepts {len(agree)} sites, {size(agree)} vertices, {share:.2%} far. "
          f"The check accepts {len(accepted)} sites, {size(accepted)} vertices")
    flagged = [r for r in rows if "flag_supported" in r]
    for w in ("supported", "weak", "unsupported"):
        n, far = size(flagged, f"flag_{w}"), size(flagged, f"flag_{w}_far")
        print(f"H17 VC3D flag {w}: {n} vertices, {far} far ({far / max(n, 1):.1%})")
    seconds = [r["seconds_normals"] + r["seconds_inpaint"] for r in rows if "seconds_inpaint" in r]
    verdict = "INVALID, too many GrowPatch failures" if len(broken) > .05 * len(rows) else \
        "H15 PASSED" if good else "H15 FAILED, no claim over GrowPatch"
    (a.work / "summary.json").write_text(json.dumps(dict(
        verdict=verdict, sites=len(rows), turns=t, failed_runs=len(broken), combined=whole, combined_complete=both,
        gapclose_alone=alone, h16=h16, median_seconds=float(np.median(seconds)) if seconds else None), indent=1))
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("site", "scroll", "status"), k))
    with (a.work / "sites.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    print(f"\n{verdict}\nH16 {'PASSED' if h16 else 'FAILED'}")


# ---------------------------------------------------------------- figures

def draw(a):
    """Per scroll with a public scan here: the median, worst and best accepted site against GrowPatch."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import fill_public_hole as fig
    from large_area import SCANS
    sites = load_sites(a)
    _, rows = finished(a)
    (a.work / "figures").mkdir(exist_ok=True)
    for scroll, (prefix, um) in SCANS.items():
        use = [r for r in rows if r["scroll"] == scroll and r["status"] == "filled" and r["growpatch_given"] == r["vertices"]]
        use.sort(key=lambda r: ((r["gapclose_near"] - r["growpatch_near"]) / r["vertices"], r["site"]))
        if not use:
            print(scroll, "has no accepted site that GrowPatch completed")
            continue
        for tag, r in {r["site"]: (tag, r) for tag, r in
                       (("best", use[-1]), ("worst", use[0]), ("median", use[(len(use) - 1) // 2]))}.values():
            z = np.load(a.work / "sites" / f"{r['site']:03d}.npz")
            hidden, mm = z["hidden"], um / 1e3
            names = (("ref", "Published mesh", "#4aa3df"), ("growpatch", "VC3D GrowPatch inpaint", "#d2618c"),
                     ("gapclose", "gapclose", "#e8a33d"))
            fine = {k: fig.refine(z[k]) for k, *_ in names}
            flat = {k: fig.scan(prefix, a.work, g) for k, g in fine.items()}
            shape = flat["ref"].shape
            mask = np.repeat(np.repeat(hidden, 20, 0), 20, 1)[10:10 + shape[0], 10:10 + shape[1]]
            low, high = np.percentile(flat["ref"], (1, 99.5))
            f = plt.figure(figsize=(15, 10), constrained_layout=True)
            top, bottom = f.subfigures(2, 1, height_ratios=(1, 1.05))
            for ax, (k, title, _) in zip(top.subplots(1, 3), names):
                ax.imshow(flat[k], cmap="gray", vmin=low, vmax=high, extent=[0, shape[1] * mm, shape[0] * mm, 0])
                ax.contour(np.arange(shape[1]) * mm, np.arange(shape[0]) * mm, mask, [.5], colors="#e8a33d", linewidths=1)
                near = "" if k == "ref" else f", {r[k + '_near'] / r['vertices']:.0%} within 3 voxels, {r[k + '_far']} far"
                ax.set(title=title + near, xlabel="mm, scan flattened on the mesh")
            middle = np.argwhere(mask).mean(0).round().astype(int)
            centre = fine["ref"][tuple(middle)]
            for ax, half in zip(bottom.subplots(1, 2), (400, 120)):
                y, x = np.mgrid[centre[1] - half:centre[1] + half:801j, centre[2] - half:centre[2] + half:801j]
                cut = fig.scan(prefix, a.work, np.stack([np.full_like(y, centre[0]), y, x], -1))
                ax.imshow(cut, cmap="gray", extent=[-half * mm, half * mm, half * mm, -half * mm],
                          vmin=np.percentile(cut, 1), vmax=np.percentile(cut, 99.5))
                for (k, title, colour), size in zip(names, (5, 3, 1.5)):
                    grid_at, p = fig.crossings(fine[k], centre[0])
                    i, j = np.clip(grid_at.round().astype(int), 0, np.array(shape) - 1).T
                    inside = mask[i, j]
                    p = p[inside] if k != "ref" else p
                    ax.plot((p[:, 1] - centre[2]) * mm, (p[:, 0] - centre[1]) * mm, ".", ms=size, color=colour, label=title)
                ax.set(xlim=(-half * mm, half * mm), ylim=(half * mm, -half * mm), xlabel="mm",
                       title=f"XY slice of the scan, z = {centre[0]:.0f}")
            ax.legend(loc="lower right", fontsize=9, markerscale=3)
            f.suptitle(f"{scroll}, {r['segment']}, known vertices hidden inside the outline. {tag.capitalize()} of "
                       f"{len(use)} accepted sites, by near vertices against GrowPatch")
            out = a.work / "figures" / f"{scroll}-{tag}-{r['site']:03d}.png"
            f.savefig(out, dpi=140)
            plt.close(f)
            print(out)


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    q.add_argument("action", choices=("check", "run", "score", "draw"))
    q.add_argument("--package", type=Path, required=True, help="the gapclose folder beside this file")
    q.add_argument("--work", type=Path, required=True, help="Folder outside the repository")
    q.add_argument("--vc", default="", help="Folder with vc_gen_normalgrids and vc_grow_seg_from_seed")
    q.add_argument("--wsl", action="store_true")
    q.add_argument("--workers", type=int, default=2)
    q.add_argument("--limit", type=int, default=1800, help="Seconds allowed for one program")
    a = q.parse_args()
    sys.path[:0] = [str(a.package / "src"), str(a.package / "examples")]
    import public_benchmark as pb
    from gapclose import holes, tifxyz
    a.work = a.work.resolve()
    a.work.mkdir(parents=True, exist_ok=True)
    {"check": check, "run": run, "score": score, "draw": draw}[a.action](a)
