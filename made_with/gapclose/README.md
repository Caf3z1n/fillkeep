# gapclose

**Close a long gap in a traced papyrus sheet from both sides, and find out whether to trust the result before you look at it.**

A traced segment often has holes where the tracer stopped. Text that crosses a hole is lost, and a hole filled at the wrong depth shows the neighbouring sheet instead. `gapclose` reads a tifxyz mesh and the public surface prediction of the same scan. It grows the sheet into the gap from both edges, joins the two halves, and settles the patch onto the predicted sheet. Then it compares the patch with known vertices around the hole that the method never saw. A patch that misses them is thrown away and the hole stays open.

It runs on a CPU, needs no model weights, and never changes a vertex that was already in your mesh.

<!-- Figure made by: python examples/fill_public_hole.py -->
![A natural hole in PHerc. 814: published mesh, smooth interpolation and gapclose](docs/images/PHerc0814-0.png)

*A natural hole in a published PHerc. 814 mesh, the longest one that passed the check. Inside the outline, smooth interpolation leaves the sheet, up to 0.09 mm away, and shows patches whose fibers run in another direction. The gapclose patch continues the fibers on both sides. Images derive from the Vesuvius Challenge scans, CC BY-NC 4.0.*

![A fill in PHerc. 814 that passed the check and was rejected by the reviewer](docs/images/PHerc0814-rejected.png)

*A fill that passed the check and was rejected on review (hole 4 in [docs/RESULTS.md](docs/RESULTS.md)). In a tight fold, the patch crosses a dark area where there is no papyrus. This is why every fill needs a look.*

## What we measured

Known vertices of published meshes were hidden, the gap was closed, and the distance to the published surface was measured. "Near" means 3 voxels or less. "Far" means more than 10, enough to be on another sheet.

| Test on 10 scrolls | Hidden vertices | Method | Near | Far |
|---|---:|---|---:|---:|
| Straight gaps, 12 rows long, both sides known | 23,868 in 221 gaps | cubic curve | 42.4% | 21.5% |
| | | **gapclose** | **79.3%** | **4.3%** |
| Outlines of real holes, 10 to 24 rows, patch passed the check | 19,028 in 128 holes | thin plate | 80.4% | 1.3% |
| | | **gapclose** | **91.5%** | **0.1%** |

The second test was drawn with a new seed after the rule was fixed. The gain in near vertices is 11.2 points, with a 95% interval of 6.8 to 14.9 over 52 segments. VC3D's GrowPatch did better overall on these sites, see below. The check accepted 128 of 240 holes. On the 93 it rejected, gapclose was *worse* than the plate, which is why those holes stay open.

On the public 366-gap benchmark of [Ribbon Bridge](https://github.com/OfirShahar/vesuvius-ribbon), on two scrolls, this method placed 34,187 of 39,528 vertices near and 46 far. The published Ribbon Bridge result is 32,339 and 502.

## Where it does not help

- **Small holes.** Below 10 rows, about 2 mm, smooth interpolation did as well or better in our tests. `gapclose` skips them by default.
- **Holes up to 256 voxels wide.** Use [Scrollphase Repair](https://github.com/ScrollPrize/villa/pull/3135). On the 10 accepted holes that both tools could attempt, it reached 97.0% near and gapclose 86.5%. It also did better in the lab's test on 24 square holes of PHerc. 1447.
- **When you can run GrowPatch in VC3D, use it first.** On the same 240 sites, its `--inpaint` placed 79.8% of the vertices near and gapclose 71.4%. Where our check passed, the two were close: 92.8% near and 0.5% far, against 91.5% and 0.1%. What `gapclose` adds is a check against known vertices of the same sheet, a small Python package that needs no VC3D build, and, through the Python function `gapclose.close`, an answer when only two sides are known.
- **Damaged regions.** On 155 published meshes, 144 natural holes were long enough and had support on two sides. Only 23 passed the check. A person then looked at each one and **accepted 16, 0.77 cm² in total, and rejected 7**. Real holes sit where the scan is hard to follow, so they are harder than the hidden vertices above.
- **Tight folds.** Most of the rejected fills cross one. The check compares vertices beside the hole and can miss what happens in the middle.
- **Open edges.** A hole that reaches the border of the mesh is not attempted.

A passed check is a reason to look, not proof. The published meshes are tracings, not ground truth, and some may have been made with the same family of surface predictions. We did not test whether ink becomes easier to read.

## Install

Python 3.11 to 3.13. Tested on Linux only.

```sh
python -m venv .venv
. .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install ".[examples,test]"
pytest
```

## Try it on a real hole

```sh
python examples/fill_public_hole.py --work data
```

This downloads the public meshes and the pieces of the scan it needs, tries the long holes of PHerc. 814 in a fixed order, fills the first one that passes, and draws the figure above. It took about a minute on four cores with the data already downloaded. Add `--scroll PHerc1447` for a second scroll.

## Use it on your segment

You need a tifxyz mesh with one vertex every 20 voxels (scale 0.05, the VC3D default) and level 0 of the surface prediction of **the same scan**, as a local Zarr v2 array.

```sh
gapclose list my_segment.tifxyz
gapclose fill my_segment.tifxyz --surface surface-m7.zarr/0 --out review
# look at the holes, write accept or reject in review/holes.csv, then:
gapclose apply my_segment.tifxyz review --out reviewed.tifxyz
```

`review/filled.tifxyz` is a full copy of your mesh with the accepted patches. `review/holes.csv` has one row per hole: `filled`, `rejected`, or `skipped` with the reason, and how far the hidden known vertices were. Open the copy in VC3D next to the original and look at every filled hole. The report puts the filled holes with the weakest check on top.

`apply` keeps only the holes you accepted. Anything you rejected or left blank stays open, and your original mesh is never changed, so a decision can be redone.

A mesh and a prediction from different scans can look plausible and be wrong. A missing chunk of the prediction is reported and never read as empty papyrus.

## Reproduce the numbers

```sh
python examples/public_benchmark.py plan  --work bench
python examples/public_benchmark.py run   --work bench --workers 4
python examples/public_benchmark.py score --work bench
```

About 2 GB and 15 minutes. [docs/RESULTS.md](docs/RESULTS.md) has every table, including the ones where gapclose loses, and the commands for the second draw. [docs/METHOD.md](docs/METHOD.md) explains the method. [CREDITS.md](CREDITS.md) says what it builds on.

## License

[MIT](LICENSE). Figures made from the scans follow the data terms, CC BY-NC 4.0.
