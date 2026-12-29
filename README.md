# fillkeep

Which holes filled by VC3D's GrowPatch inpaint can stay in the mesh?

`vc_grow_seg_from_seed --inpaint` fills the holes of a traced sheet and marks every new vertex as supported, weak or
unsupported by the surface prediction. Those marks are careful. Where the prediction is thin, they call right fills
unsupported too, and somebody has to look at them again or leave the hole open.

`fillkeep` adds one question that needs no scan: **does the fill agree with the smoothest sheet through the rim of the hole?**
A fill that the plate and the marks both doubt is refused. One that they back enough, together, stays.

![Four fills from the test, cut across the sheet](docs/four-fills.png)

*Four of the 1,225 test holes, in PHerc. Paris 4, picked by hand. A to C: right fills that the marks alone would refuse.
D: a fill that jumps to the next sheet. Both refuse it.*

## What we measured

1,225 holes were cut into published meshes of six scrolls and filled by VC3D. The rule, its limit and the sites were fixed
before VC3D ran. A fill is *good* when no vertex is more than 10 voxels from the removed trace and 80% are within 3.
It is *bad* when 10% or more are beyond 10.

| | good fills refused | | bad fills kept |
|---|---|---|---|
| | all sites (1,046) | papyrus in the scan (965) | (27) |
| VC3D's marks alone, at our limit of 0.448 | 140 = 13.4% | 105 = 10.9% | 2 |
| **fillkeep** | **17 = 1.6%** | **12 = 1.2%** | 1 |

The difference in good fills refused is 11.8 points (95% interval 7.9 to 16.3, resampling groups of meshes), and 9.6 points
(6.4 to 13.8) where the scan shows papyrus. On meshes that we had never used before it is 9 against 78 of 443.
No other limit on the marks comes close: any that keeps at most one bad fill refuses at least 146 good ones.

**Read this before using it**

- **It does not show fewer wrong fills.** 27 bad holes are too few, and in 16 of them the published mesh itself runs through
  air. A larger test of this was started and is not finished.
- **The gain is local.** It is all in places where the prediction is weak and the sheet is fairly flat. Where the prediction
  is good, or the sheet bends a lot, the two do the same.
- **It does not know what papyrus is.** In 56 sites where the mesh runs through air, it kept 22 fills and the marks kept 1.
  Check that there is papyrus before you trust a fill at the edge of a sheet.
- **Natural holes are harder, and the gain there is small.** On 279 natural holes it keeps 125 fills and the marks 111.
  They disagree on 58, 36 one way and 22 the other. There is no reference inside a natural hole, so we cannot say who is right.
  In 28 of the 279 the mesh around the hole already runs through air. It keeps 6 of those and the marks 3.
- **The reference is a published mesh**, confirmed by a second published mesh, usually from the same automatic family.
  It is not ground truth. 783 of the 1,046 good holes are in PHerc. Paris 4, and all six scrolls were in our earlier data.
- VC3D gives marks per vertex and no verdict per hole. The limit of 0.448 is ours, chosen on earlier holes.
- Tested on holes up to 64 vertices long, on meshes with one vertex every 20 voxels. The report says when a hole is larger.

## Use it

```
pip install .
fillkeep before.tifxyz filled.tifxyz --out checked
```

`before.tifxyz` is the mesh with its holes. `filled.tifxyz` is the folder that VC3D wrote, with `inpaint_support.tif` in it.
The output is a new folder. Your files are never changed.

| file | content |
|---|---|
| `checked/checked.tifxyz` | the mesh with the fills that stay. Refused holes are open again |
| `checked/holes.csv` | one line per hole: verdict, score, the two parts of the score, size and place |

Try it on the piece of PHerc. 500P2 in this repository, with VC3D's real output:

```
fillkeep example/mesh example/filled --out checked
10 of 14 holes kept, 4 left open. See checked/holes.csv
```

It takes a second and needs numpy, scipy and tifffile. No scan, no GPU, no VC3D build.

**The rule.** `score = share of the filled vertices within 3 voxels of the thin plate + (supported + weak / 2) / all`, and a
fill stays from 0.86. The plate is the surface with the least squared second differences through the known vertices up to 9
around the hole. The distance is from vertex to vertex.

## Test your own check on the same holes

[`benchmark/`](benchmark) has all 2,201 holes that we used, in 14 scrolls: the grid with the hole, VC3D's fill, the marks,
the removed trace and the result. A csv with `id` and `keep` is enough to compare any other check:

```
python benchmark/bench.py my_verdicts.csv
```

## How we got here

This is the fourth attempt, and the first that held.

1. `gapclose`, our own filler, lost to GrowPatch: 71.4% against 79.8% of the vertices within 3 voxels on 240 holes.
2. As a second opinion on GrowPatch it passed on 338 other holes.
3. On 398 more, its gain against wrong fills was not confirmed. Afterwards we saw that a thin plate, which never looks at the
   scan, tells good from bad at least as well, and that the marks refuse many good fills.
4. That became one rule, chosen on those 976 holes and tested once on 1,225 new ones. A separate review by an AI agent that
   had not seen our conclusions then cut the claims down to what is written here.

Eighteen other forms of the rule were tried on the holes already seen. None did better.

## Others

[vc-inpaint-trust](https://github.com/daskaersan/vc-inpaint-trust) (11 December 2026, GPL-3.0) gave GrowPatch fills a second
opinion first, also starting from a thin plate, and does more: it judges every cell, reads the prediction again and uses the
CT to catch a fill that climbs to the next wrap. Its question is which supported cells are wrong. Ours is which refused fills
are right. Its authors published a test on 242 holes in four scrolls. **We have not run the two side by side and do not say
that ours is better.** If you can build VC3D, use theirs for errors.

VC3D and GrowPatch inpaint are by the [villa](https://github.com/ScrollPrize/villa) contributors. The code here is new.

## Licence

Code: MIT. The data in `benchmark/` and `example/` comes from the
[Vesuvius Challenge open data](https://registry.opendata.aws/vesuvius-challenge-herculaneum-scrolls/) and stays under
CC BY-NC 4.0, see [`benchmark/README.md`](benchmark/README.md).

The code, the tests and most of the text were written with AI agents (Anthropic Claude and OpenAI Codex).
