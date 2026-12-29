"""Generated sheets only. They test the contract and say nothing about accuracy."""
import json

import numpy as np
import pytest
import tifffile

from fillkeep import check, plate
from fillkeep.cli import main


@pytest.fixture
def sheet():
    r, c = np.mgrid[:40, :44] * 20.
    return np.stack([500 + c, 500 + r, 500 + 25 * np.sin(r / 260) * np.cos(c / 300)], -1).astype("f4")


def punch(sheet, *holes):
    grid, support = sheet.copy(), np.zeros(sheet.shape[:2], "u1")
    for h in holes:
        grid[h] = -1
        support[h] = 3
    return grid, support


A, B = np.s_[10:18, 8:16], np.s_[22:30, 26:35]


def test_plate_keeps_known_vertices_and_is_exact_on_a_plane():
    r, c = np.mgrid[:12, :12] * 20.
    flat = np.stack([100 + c, 100 + r, 100 + .3 * r + .1 * c], -1)
    hidden = np.zeros((12, 12), bool)
    hidden[3:9, 4:8] = True
    out = plate(np.where(hidden[..., None], 0, flat), hidden)
    np.testing.assert_allclose(out, flat, atol=1e-6)


def test_a_smooth_fill_is_kept_even_when_vc3d_has_no_support(sheet):
    grid, support = punch(sheet, A)
    out, (report,) = check(grid, sheet, support)
    assert report["status"] == "kept" and report["support"] == 0 and report["plate"] > .9
    assert out.tobytes() == sheet.tobytes()


def test_a_jump_is_refused_and_the_other_hole_is_not_affected(sheet):
    grid, support = punch(sheet, A, B)
    fill = sheet.copy()
    fill[A][..., 2] += 22
    support[A] = 2                                      # weak is not enough on its own
    out, reports = check(grid, fill, support)
    assert [r["status"] for r in reports] == ["refused", "kept"]
    assert (out[A] == -1).all() and out[B].tobytes() == sheet[B].tobytes()


def test_full_support_is_enough(sheet):
    grid, support = punch(sheet, A)
    fill = sheet.copy()
    fill[A][..., 2] += 6
    support[A] = 1
    assert check(grid, fill, support)[1][0]["status"] == "kept"


def test_open_fills_and_moved_meshes(sheet):
    grid, support = punch(sheet, A)
    fill = sheet.copy()
    fill[12, 10] = -1
    out, (report,) = check(grid, fill, support)
    assert report["status"] == "refused" and "open" in report["reason"] and out.tobytes() == grid.tobytes()
    moved = sheet.copy()
    moved[0, 0] += 1
    with pytest.raises(ValueError, match="moved"):
        check(grid, moved, support)
    with pytest.raises(ValueError, match="same grid"):
        check(grid, sheet, support[:-1])


def test_command_line(tmp_path, sheet):
    grid, support = punch(sheet, A)
    for name, x in (("mesh", grid), ("vc", sheet)):
        (tmp_path / name).mkdir()
        for k, c in enumerate("xyz"):
            tifffile.imwrite(tmp_path / name / f"{c}.tif", x[..., k])
        (tmp_path / name / "meta.json").write_text(json.dumps(dict(format="tifxyz", scale=[.05, .05])))
    call = [str(tmp_path / "mesh"), str(tmp_path / "vc"), "--out", str(tmp_path / "out")]
    with pytest.raises(SystemExit):
        main(call)                                      # no inpaint_support.tif
    assert not (tmp_path / "out").exists()
    tifffile.imwrite(tmp_path / "vc" / "inpaint_support.tif", support)
    assert main(call) == 0
    assert "kept" in (tmp_path / "out" / "holes.csv").read_text()
    assert (tifffile.imread(tmp_path / "out" / "checked.tifxyz" / "z.tif") == sheet[..., 2]).all()
    with pytest.raises(SystemExit):
        main(call)                                      # never writes over a folder
