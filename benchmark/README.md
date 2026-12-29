# 2,201 holes filled by GrowPatch

Holes with the outlines of natural ones, cut into published tifxyz meshes and filled by VC3D (villa 583a11a,
`vc_grow_seg_from_seed --inpaint --resume-opt skip --rng-seed 20261229`, on the public surface prediction of the same scan).

| wave | holes | scrolls | good | bad | between | role |
|---|---|---|---|---|---|---|
| E7 | 240 | 10 | 152 | 31 | 57 | used to choose the rule |
| E8 | 338 | 11 | 224 | 27 | 87 | used to choose the rule |
| E11 | 398 | 4 | 268 | 27 | 103 | used to choose the rule |
| E12 | 1,225 | 6 | 1,046 | 27 | 152 | the test: every reference has a second mesh within 3 voxels |

```
python bench.py                    the built-in checks
python bench.py my_verdicts.csv    yours: columns id and keep (1 or 0), one line per hole
python bench.py --verify           measure every fill again from the stored points
```

`holes.csv` has one line per hole:

| column | meaning |
|---|---|
| `scroll`, `mesh`, `row`, `column`, `height`, `width` | the crop: 9 known vertices around the hole on every side |
| `supported`, `weak`, `unsupported` | VC3D's marks, counted over the filled vertices |
| `plate`, `support` | the two parts of the fillkeep score |
| `far`, `near`, `label` | share of the fill more than 10 and at most 3 voxels from the removed trace, and good / bad / between |
| `witness`, `witness_offset` | E12: the second mesh and its median distance from the first |
| `papyrus` | E12: share of the removed trace with papyrus within 3 voxels in the CT |
| `on_prediction`, `folds`, `enlarged` | E11 and E12: how the site was chosen |
| `group` | meshes that witness each other. Resample these, not holes |

`data/<wave>.npz` holds the points in ZYX voxels, one hole after another: `reference` and `hidden` for the whole crop, `fill`
for the hidden vertices only. `bench.holes()` puts them back together. Paris 4 and 9B are in voxels of level 2 of a 2.4 µm scan.

**Use E12 as a test only once.** A check tuned on it needs new holes.

**Weak points.** The reference is a published trace, not the truth. In 56 holes of E12, 16 of the 27 bad ones among them, less
than half of it has papyrus under it. E7, E8 and E11 have no second mesh and no papyrus column. Half of E12 was drawn where the
prediction is weak or the sheet folds. The holes are in intact places, and natural holes are not.

`../made_with/` has the scripts that drew the sites, ran VC3D and scored the fills, with the plans written in them before the
runs, and the version of `gapclose` they import.

**Licence of the data.** Vesuvius Challenge open data, CC BY-NC 4.0: "Vesuvius Challenge - CT Scans of Herculaneum Papyri was
accessed on 29 December 2026 from https://registry.opendata.aws/vesuvius-challenge-herculaneum-scrolls". Changes: crops of
meshes, vertices removed, fills made by VC3D added. How to cite: https://github.com/ScrollPrize/open-data#citation
