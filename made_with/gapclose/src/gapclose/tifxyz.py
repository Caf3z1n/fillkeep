"""Read and write tifxyz meshes without touching the source folder."""
from pathlib import Path
import json
import uuid

import numpy as np
import tifffile

MISSING = -1.


def read(folder):
    """Return (rows, columns, 3) float32 ZYX vertices. Missing ones are -1."""
    folder = Path(folder)
    meta = json.loads((folder / "meta.json").read_bytes())
    if meta.get("format") != "tifxyz" or np.shape(meta.get("scale")) != (2,):
        raise ValueError(f"{folder} is not a tifxyz folder with a scale")
    if not np.allclose(meta["scale"], .05, atol=1e-6, rtol=0.):
        raise ValueError("gapclose needs one vertex every 20 voxels (scale 0.05)")
    grid = np.stack([tifffile.imread(folder / f"{a}.tif") for a in "zyx"], axis=-1)
    if grid.ndim != 3 or grid.dtype != np.float32:
        raise ValueError("Expected three single-page float32 TIFF files")
    # VC3D marks a missing vertex with -1, some tools with 0 or another sentinel.
    lost = ~np.isfinite(grid).all(-1) | (grid <= 0).any(-1)
    grid[lost] = MISSING
    if lost.all():
        raise ValueError("The mesh has no vertices")
    return grid


def present(grid):
    return (grid > 0).all(-1)


def write(folder, grid, name=None):
    """Write a new folder. An existing one is never replaced."""
    folder = Path(folder)
    ok = present(grid)
    folder.mkdir(parents=True, exist_ok=False)
    for i, axis in enumerate("zyx"):
        tifffile.imwrite(folder / f"{axis}.tif", np.ascontiguousarray(grid[..., i]),
                         photometric="minisblack", metadata=None)
    xyz = grid[ok][:, ::-1]
    name = name or folder.name
    meta = dict(format="tifxyz", type="seg", scale=[.05, .05], name=name, uuid=str(uuid.uuid4()),
                bbox=[xyz.min(0).tolist(), xyz.max(0).tolist()])
    (folder / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
