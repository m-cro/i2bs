"""Mixed wood: every shelf block picks its own wood."""

import nbtlib
import numpy as np
import pytest
from PIL import Image

from i2bs import cli, web
from i2bs.colors import WOOD_COLORS, parse_wood_names
from i2bs.image_map import BLOCK_PX, image_to_slot_grid, render_preview, shelf_faces
from i2bs.litematic_writer import write_litematic
from i2bs.nbt_common import block_woods
from i2bs.palette import build_all_palette
from i2bs.schem_writer import write_schem
from i2bs.structure_writer import write_structure


def _two_tone(path=None):
    """Left half warped-teal, right half dark-oak brown: 2 blocks tall, 4 wide at height 2."""
    img = Image.new("RGB", (120, 60), WOOD_COLORS["warped"])
    img.paste(WOOD_COLORS["dark_oak"], (60, 0, 120, 60))
    if path:
        img.save(path)
    return img


def _grid(woods=("warped", "dark_oak", "oak")):
    return image_to_slot_grid(_two_tone(), 2, build_all_palette(), wood_faces=shelf_faces(None, woods))


def test_picks_wood_per_block():
    grid = _grid()
    assert (grid.block_cols, grid.block_rows) == (4, 2)
    for row in grid.woods:
        assert row == ["warped", "warped", "dark_oak", "dark_oak"]


def test_only_candidates_are_used():
    grid = _grid(("oak", "birch"))
    assert {w for row in grid.woods for w in row} <= {"oak", "birch"}


def test_single_wood_grids_have_no_woods():
    assert image_to_slot_grid(_two_tone(), 2, build_all_palette()).woods is None


def test_preview_draws_each_blocks_wood():
    arr = np.asarray(render_preview(_grid()))
    assert tuple(arr[0, 0]) == WOOD_COLORS["warped"]
    assert tuple(arr[0, 3 * BLOCK_PX]) == WOOD_COLORS["dark_oak"]


def test_block_woods():
    used, idx = block_woods(_grid(), "mixed")
    assert used == ["dark_oak", "warped"]  # canonical WOOD_VARIANTS order
    assert idx[0] == [1, 1, 0, 0]
    with pytest.raises(ValueError):
        block_woods(image_to_slot_grid(_two_tone(), 2, build_all_palette()), "mixed")


def test_writers(tmp_path):
    grid = _grid()
    write_schem(grid, "mixed", tmp_path / "t.schem")
    s = nbtlib.load(tmp_path / "t.schem")["Schematic"]
    palette = {int(v): k for k, v in s["Blocks"]["Palette"].items()}
    assert sorted(k.split("[")[0] for k in palette.values()) == ["minecraft:dark_oak_shelf", "minecraft:warped_shelf"]
    first_row = [palette[int(b)].split("[")[0] for b in s["Blocks"]["Data"][:4]]  # y=0 is the bottom image row
    assert first_row == ["minecraft:warped_shelf"] * 2 + ["minecraft:dark_oak_shelf"] * 2

    write_structure(grid, "mixed", tmp_path / "t.nbt")
    root = nbtlib.load(tmp_path / "t.nbt")
    names = [str(p["Name"]) for p in root["palette"]]
    by_x = {int(b["pos"][0]): names[int(b["state"])] for b in root["blocks"] if int(b["pos"][1]) == 0}
    assert by_x == {0: "minecraft:warped_shelf", 1: "minecraft:warped_shelf",
                    2: "minecraft:dark_oak_shelf", 3: "minecraft:dark_oak_shelf"}

    write_litematic(grid, "mixed", tmp_path / "t.litematic")
    region = nbtlib.load(tmp_path / "t.litematic")["Regions"]["i2bs"]
    assert [str(p["Name"]) for p in region["BlockStatePalette"]] == \
        ["minecraft:air", "minecraft:dark_oak_shelf", "minecraft:warped_shelf"]


def test_cli(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "find_client_jar", lambda *_: (_ for _ in ()).throw(FileNotFoundError("no jar")))
    src = tmp_path / "in.png"
    _two_tone(src)
    out = tmp_path / "art"
    assert cli.main([str(src), str(out), "--height", "2", "--mode", "all", "--wood", "mixed",
                     "--woods", "warped,dark_oak", "--format", "nbt", "--preview"]) == 0
    names = {str(p["Name"]) for p in nbtlib.load(out.with_suffix(".nbt"))["palette"]}
    assert names == {"minecraft:warped_shelf", "minecraft:dark_oak_shelf"}
    with pytest.raises(SystemExit):
        cli.main([str(src), str(out), "--height", "2", "--wood", "mixed", "--woods", "plywood"])


def test_web(tmp_path, monkeypatch):
    monkeypatch.setattr(web, "WORK_DIR", tmp_path)
    client = web.app.test_client()
    src = tmp_path / "in.png"
    _two_tone(src)
    with open(src, "rb") as f:
        token = client.post("/api/upload", data={"image": (f, "in.png")}).get_json()["token"]
    res = client.get(f"/api/preview?token={token}&mode=all&height=2&wood=mixed&woods=warped,dark_oak,oak")
    assert res.status_code == 200
    assert res.get_json()["woods_used"] == ["dark_oak", "warped"]
    res = client.get(f"/api/preview?token={token}&mode=all&height=2&wood=mixed&woods=")
    assert res.status_code == 400 and "wood" in res.get_json()["error"]
    gen = client.post("/api/generate", json={"token": token, "mode": "all", "height": 2, "wood": "mixed",
                                             "woods": "warped,dark_oak", "formats": ["schem"]})
    assert gen.status_code == 200


def test_parse_wood_names():
    assert parse_wood_names("warped, OAK") == ("oak", "warped")
    with pytest.raises(ValueError):
        parse_wood_names("oak,plywood")
