"""Round-trip the three schematic writers through nbtlib and check the layout."""

import nbtlib
import pytest

from i2bs.bitpack import bits_for_palette, pack_long_array
from i2bs.image_map import SlotGrid
from i2bs.litematic_writer import write_litematic
from i2bs.palette import PaletteEntry
from i2bs.schem_writer import write_schem
from i2bs.structure_writer import write_structure
from i2bs.varint import encode_varint

RED = PaletteEntry(rgb=(179, 49, 44), base_color="red")
WHITE = PaletteEntry(rgb=(240, 240, 240), base_color="white")
STRIPED = PaletteEntry(rgb=(0, 0, 0), base_color="blue", pattern="stripe_center", pattern_color="yellow")


def _grid():
    """2 blocks wide x 2 tall; top row is all red except one patterned banner."""
    top = [RED, RED, STRIPED, RED, RED, RED]
    bottom = [WHITE] * 6
    return SlotGrid(block_rows=2, block_cols=2, entries=[top, bottom], mean_error=0.0)


def _unpack(longs, bits, count):
    """Reference reader for Litematica's bit array (entries may span two longs)."""
    raw = [v & 0xFFFFFFFFFFFFFFFF for v in longs]
    mask = (1 << bits) - 1
    out = []
    for i in range(count):
        start = i * bits
        word, off = start >> 6, start & 63
        value = raw[word] >> off
        if off + bits > 64:
            value |= raw[word + 1] << (64 - off)
        out.append(value & mask)
    return out


@pytest.mark.parametrize("bits", [2, 3, 5, 7])
def test_bitpack_round_trip(bits):
    values = [(i * 7 + 3) % (1 << bits) for i in range(200)]
    packed = pack_long_array(values, bits)
    assert all(-(1 << 63) <= v < (1 << 63) for v in packed)  # fits a signed NBT Long
    assert _unpack(packed, bits, len(values)) == values


def test_bits_for_palette():
    assert bits_for_palette(1) == 2 and bits_for_palette(2) == 2
    assert bits_for_palette(5) == 3 and bits_for_palette(16) == 4 and bits_for_palette(17) == 5


def test_varint():
    assert encode_varint(0) == [0]
    assert encode_varint(127) == [127]
    assert encode_varint(128) == [-128, 1]  # 0x80 0x01 as signed bytes
    assert encode_varint(300) == [-84, 2]   # 0xAC 0x02


def _slots(items):
    return {int(i["Slot"]): str(i["id"]) for i in items}


def _patterned(items):
    return [i for i in items if "components" in i]


def test_schem(tmp_path):
    path = tmp_path / "t.schem"
    write_schem(_grid(), "cherry", path)
    s = nbtlib.load(path)["Schematic"]
    assert (int(s["Width"]), int(s["Height"]), int(s["Length"])) == (2, 2, 1)
    assert int(s["Version"]) == 3
    assert list(s["Blocks"]["Palette"].keys())[0].startswith("minecraft:cherry_shelf[")
    entities = s["Blocks"]["BlockEntities"]
    assert len(entities) == 4 and len(s["Blocks"]["Data"]) == 4
    # Image row 0 (top) is stored at the highest y.
    top_left = next(e for e in entities if list(e["Pos"]) == [0, 1, 0])
    assert _slots(top_left["Data"]["Items"]) == {0: "minecraft:red_banner", 1: "minecraft:red_banner", 2: "minecraft:blue_banner"}
    patterned = _patterned(top_left["Data"]["Items"])[0]
    layer = patterned["components"]["minecraft:banner_patterns"][0]
    assert (str(layer["pattern"]), str(layer["color"])) == ("stripe_center", "yellow")
    bottom = next(e for e in entities if list(e["Pos"]) == [1, 0, 0])
    assert set(_slots(bottom["Data"]["Items"]).values()) == {"minecraft:white_banner"}


def test_litematic(tmp_path):
    path = tmp_path / "t.litematic"
    write_litematic(_grid(), "oak", path, name="demo")
    root = nbtlib.load(path)
    assert str(root["Metadata"]["Name"]) == "demo"
    region = root["Regions"]["i2bs"]
    size = region["Size"]
    assert (int(size["x"]), int(size["y"]), int(size["z"])) == (2, 2, 1)
    palette = region["BlockStatePalette"]
    assert str(palette[0]["Name"]) == "minecraft:air" and str(palette[1]["Name"]) == "minecraft:oak_shelf"
    states = _unpack(list(region["BlockStates"]), bits_for_palette(len(palette)), 4)
    assert states == [1, 1, 1, 1]
    tiles = region["TileEntities"]
    assert len(tiles) == 4 and all(str(t["id"]) == "minecraft:shelf" for t in tiles)
    top_left = next(t for t in tiles if (int(t["x"]), int(t["y"]), int(t["z"])) == (0, 1, 0))
    assert len(_patterned(top_left["Items"])) == 1


def test_structure(tmp_path, capsys):
    path = tmp_path / "t.nbt"
    write_structure(_grid(), "spruce", path)
    root = nbtlib.load(path)
    assert [int(v) for v in root["size"]] == [2, 2, 1]
    assert str(root["palette"][0]["Name"]) == "minecraft:spruce_shelf"
    blocks = root["blocks"]
    assert len(blocks) == 4
    top_right = next(b for b in blocks if [int(v) for v in b["pos"]] == [1, 1, 0])
    assert set(_slots(top_right["nbt"]["Items"]).values()) == {"minecraft:red_banner"}
    assert capsys.readouterr().err == ""  # no size warning for a small build


def test_every_pattern_layer_is_written_in_order():
    from i2bs.nbt_common import banner_item_compound

    entry = PaletteEntry(rgb=(0, 0, 0), base_color="white", pattern="half_vertical", pattern_color="blue",
                         more_layers=(("stripe_center", "red"), ("border", "black")))
    layers = banner_item_compound(entry)["components"]["minecraft:banner_patterns"]
    assert [(str(x["pattern"]), str(x["color"])) for x in layers] == [
        ("half_vertical", "blue"), ("stripe_center", "red"), ("border", "black")]
    assert "components" not in banner_item_compound(PaletteEntry(rgb=(0, 0, 0), base_color="red"))
