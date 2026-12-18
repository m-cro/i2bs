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


def _read_region(data, lx, lz):
    import io, struct, zlib
    loc = struct.unpack(">I", data[4 * (lx + 32 * lz):4 * (lx + 32 * lz) + 4])[0]
    offset, count = loc >> 8, loc & 255
    assert offset >= 2 and count >= 1
    length, kind = struct.unpack(">IB", data[offset * 4096:offset * 4096 + 5])
    assert kind == 2
    raw = zlib.decompress(data[offset * 4096 + 5:offset * 4096 + 4 + length])
    return nbtlib.File.parse(io.BytesIO(raw))


def _section_blocks(section):
    palette = [str(s["Name"]) for s in section["block_states"]["palette"]]
    if "data" not in section["block_states"]:
        return [palette[0]] * 4096
    bits = max(4, (len(palette) - 1).bit_length())
    per, mask = 64 // bits, (1 << bits) - 1
    longs = [int(v) & 0xFFFFFFFFFFFFFFFF for v in section["block_states"]["data"]]
    return [palette[(longs[i // per] >> ((i % per) * bits)) & mask] for i in range(4096)]


def test_world(tmp_path):
    import gzip, io, zipfile
    from i2bs.world_writer import GROUND_Y, write_world
    from PIL import Image
    path = tmp_path / "w.zip"
    write_world(_grid(), "oak", path, name="My: wall", icon=Image.new("RGB", (90, 30), (10, 20, 30)))
    z = zipfile.ZipFile(path)
    names = set(z.namelist())
    assert names == {"My_ wall/level.dat", "My_ wall/region/r.-1.0.mca", "My_ wall/region/r.0.0.mca", "My_ wall/icon.png"}
    level = nbtlib.File.parse(io.BytesIO(gzip.decompress(z.read("My_ wall/level.dat"))))["Data"]
    assert str(level["LevelName"]) == "My: wall" and int(level["DataVersion"]) == 4554
    gen = level["WorldGenSettings"]["dimensions"]["minecraft:overworld"]["generator"]
    assert str(gen["type"]) == "minecraft:flat"
    assert [(str(l["block"]), int(l["height"])) for l in gen["settings"]["layers"]][-1] == ("minecraft:grass_block", 1)
    assert list(level["spawn"]["pos"]) == [0, GROUND_Y, 8] and float(level["spawn"]["yaw"]) == 180.0

    # 2 wide, centred on x = 0: x -1 (chunk -1, region -1) and x 0 (chunk 0, region 0)
    region = z.read("My_ wall/region/r.-1.0.mca")
    chunk = _read_region(region, 31, 0)
    assert int(chunk["xPos"]) == -1 and str(chunk["Status"]) == "minecraft:full"
    bottom = next(s for s in chunk["sections"] if int(s["Y"]) == -4)
    blocks = _section_blocks(bottom)
    at = lambda x, y, z: blocks[(y + 64) * 256 + z * 16 + x]
    assert at(15, -64, 5) == "minecraft:bedrock" and at(15, -61, 5) == "minecraft:grass_block"
    assert at(15, -60, 0) == at(15, -59, 0) == "minecraft:oak_shelf" and at(15, -58, 0) == "minecraft:air"
    assert at(14, -60, 0) == "minecraft:air"
    entities = {(int(e["x"]), int(e["y"])): e for e in chunk["block_entities"]}
    assert set(entities) == {(-1, -60), (-1, -59)}
    top = entities[(-1, -59)]  # image row 0, the left block: RED RED STRIPED
    assert [str(i["id"]) for i in top["Items"]] == ["minecraft:red_banner"] * 2 + ["minecraft:blue_banner"]
    assert str(entities[(-1, -60)]["Items"][0]["id"]) == "minecraft:white_banner"
    right = _read_region(z.read("My_ wall/region/r.0.0.mca"), 0, 0)
    assert {(int(e["x"]), int(e["y"])) for e in right["block_entities"]} == {(0, -60), (0, -59)}
    assert str(right["block_entities"][0]["id"]) == "minecraft:shelf"


def test_world_section_packing_round_trips():
    import numpy as np
    from i2bs.world_writer import _pack_section
    rng = np.random.default_rng(0)
    for bits in (4, 5, 7):
        idx = rng.integers(0, 1 << bits, 4096).astype(np.uint64)
        data = _pack_section(idx, bits)
        per = 64 // bits
        longs = np.frombuffer(data, dtype=">u8").astype(np.uint64)
        out = [(int(longs[i // per]) >> ((i % per) * bits)) & ((1 << bits) - 1) for i in range(4096)]
        assert out == idx.tolist() and len(longs) == -(-4096 // per)
