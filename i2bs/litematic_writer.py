"""Litematica .litematic writer.

Verified against the actual Litematica (pre-rewrite/fabric/1.21.1-masa)
and malilib sources:
  - Root: MinecraftDataVersion, Version(=7), SubVersion(=1), Metadata, Regions.
  - Region: Position/Size as {x,y,z} Int compounds (NBTUtils.createBlockPosTag),
    BlockStatePalette (NbtHelper blockstate compounds), BlockStates (a
    LitematicaBitArray packed into a LongArray -- entries CAN span two
    longs, unlike the vanilla chunk palette format), TileEntities (full
    chunk-format block entities, i.e. including "id"/"x"/"y"/"z").
  - Block index = y*sizeX*sizeZ + z*sizeX + x (x fastest, then z, then y).
"""

from __future__ import annotations

import time
from pathlib import Path

from nbtlib import Compound, File, Int, List, Long, LongArray, String

from .bitpack import bits_for_palette, pack_long_array
from .colors import DATA_VERSION
from .image_map import SLOTS_PER_BLOCK_WIDTH, SlotGrid
from .nbt_common import SHELF_BLOCKSTATE_PROPERTIES, block_woods, shelf_block_name, shelf_chunk_format_entity


def _pos_tag(x: int, y: int, z: int) -> Compound:
    return Compound({"x": Int(x), "y": Int(y), "z": Int(z)})


def write_litematic(grid: SlotGrid, wood: str, path: Path, *, name: str = "i2bs") -> None:
    width, height, length = grid.block_cols, grid.block_rows, 1
    woods, wood_idx = block_woods(grid, wood)
    properties = Compound({k: String(v) for k, v in SHELF_BLOCKSTATE_PROPERTIES.items()})

    palette = List[Compound]([Compound({"Name": String("minecraft:air")})] + [
        Compound({"Name": String(shelf_block_name(w)), "Properties": properties}) for w in woods
    ])
    bits = bits_for_palette(len(palette))

    total_blocks = width * height * length
    values = []  # index = y*sizeX*sizeZ + z*sizeX + x; palette 0 is air, so shelves start at 1
    tile_entities = []
    for y in range(height):
        row = height - 1 - y  # image row 0 at top -> highest y
        for z in range(length):
            for x in range(width):
                values.append(1 + wood_idx[row][x])
                slot_entries = grid.entries[row][
                    x * SLOTS_PER_BLOCK_WIDTH: x * SLOTS_PER_BLOCK_WIDTH + SLOTS_PER_BLOCK_WIDTH
                ]
                tile_entities.append(shelf_chunk_format_entity(slot_entries, x, y, z))

    packed = pack_long_array(values, bits)

    region = Compound({
        "Position": _pos_tag(0, 0, 0),
        "Size": _pos_tag(width, height, length),
        "BlockStatePalette": palette,
        "BlockStates": LongArray(packed),
        "TileEntities": List[Compound](tile_entities),
        "Entities": List[Compound]([]),
        "PendingBlockTicks": List[Compound]([]),
        "PendingFluidTicks": List[Compound]([]),
    })

    now_ms = int(time.time() * 1000)
    metadata = Compound({
        "Name": String(name),
        "Author": String("i2bs"),
        "Description": String(""),
        "RegionCount": Int(1),
        "TotalVolume": Int(total_blocks),
        "TotalBlocks": Int(total_blocks),
        "TimeCreated": Long(now_ms),
        "TimeModified": Long(now_ms),
        "EnclosingSize": _pos_tag(width, height, length),
    })

    root = Compound({
        "MinecraftDataVersion": Int(DATA_VERSION),
        "Version": Int(7),
        "SubVersion": Int(1),
        "Metadata": metadata,
        "Regions": Compound({"i2bs": region}),
    })

    File(root, root_name="", gzipped=True).save(str(path))
