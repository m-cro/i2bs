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

import struct
import time
from pathlib import Path

import numpy as np

from .bitpack import bits_for_palette, pack_long_array
from .colors import BLOCK_ENTITY_ID, DATA_VERSION
from .image_map import SLOTS_PER_BLOCK_WIDTH, SlotGrid
from .nbt_common import (
    SHELF_BLOCKSTATE_PROPERTIES,
    TAG_COMPOUND,
    block_woods,
    make_shelf_payload_builder,
    nbt_compound,
    nbt_int,
    nbt_list,
    nbt_long,
    nbt_long_array_raw,
    nbt_string,
    shelf_block_name,
    write_gzipped_nbt,
)

try:
    from . import _native
except ImportError:  # pragma: no cover
    _native = None


def _pos_payload(x: int, y: int, z: int) -> bytes:
    return nbt_int("x", x) + nbt_int("y", y) + nbt_int("z", z)


def write_litematic(grid: SlotGrid, wood: str, path: Path, *, name: str = "i2bs") -> None:
    width, height, length = grid.block_cols, grid.block_rows, 1
    woods, wood_idx = block_woods(grid, wood)
    props_bytes = b"".join(nbt_string(k, v) for k, v in SHELF_BLOCKSTATE_PROPERTIES.items())
    props_tag = nbt_compound("Properties", props_bytes)

    palette_payloads = [nbt_string("Name", "minecraft:air") + b"\x00"] + [
        nbt_string("Name", shelf_block_name(w)) + props_tag + b"\x00" for w in woods
    ]
    bits = bits_for_palette(len(palette_payloads))

    total_blocks = width * height * length
    values = np.empty(total_blocks, dtype=np.int64)
    build_shelf_body = make_shelf_payload_builder(grid.entries)
    id_tag = nbt_string("id", BLOCK_ENTITY_ID)

    tile_entities: list[bytes] = []
    idx = 0
    for y in range(height):
        row = height - 1 - y  # image row 0 at top -> highest y
        row_woods = wood_idx[row]
        row_entries = grid.entries[row]
        y_tag = nbt_int("y", y)
        for z in range(length):
            z_tag = nbt_int("z", z)
            for x in range(width):
                values[idx] = 1 + row_woods[x]
                idx += 1
                base = x * SLOTS_PER_BLOCK_WIDTH
                body = build_shelf_body(row_entries[base], row_entries[base + 1], row_entries[base + 2])
                tile_entities.append(body + id_tag + nbt_int("x", x) + y_tag + z_tag + b"\x00")

    if _native is not None:
        packed_bytes = _native.pack_long_array_be(values, bits)
        num_longs = len(packed_bytes) // 8
    else:
        packed = pack_long_array(values.tolist(), bits)
        num_longs = len(packed)
        packed_bytes = struct.pack(f">{num_longs}q", *packed)

    region_body = (
        nbt_compound("Position", _pos_payload(0, 0, 0))
        + nbt_compound("Size", _pos_payload(width, height, length))
        + nbt_list("BlockStatePalette", TAG_COMPOUND, palette_payloads)
        + nbt_long_array_raw("BlockStates", num_longs, packed_bytes)
        + nbt_list("TileEntities", TAG_COMPOUND, tile_entities)
        + nbt_list("Entities", TAG_COMPOUND, [])
        + nbt_list("PendingBlockTicks", TAG_COMPOUND, [])
        + nbt_list("PendingFluidTicks", TAG_COMPOUND, [])
    )

    now_ms = int(time.time() * 1000)
    metadata_body = (
        nbt_string("Name", name)
        + nbt_string("Author", "i2bs")
        + nbt_string("Description", "")
        + nbt_int("RegionCount", 1)
        + nbt_int("TotalVolume", total_blocks)
        + nbt_int("TotalBlocks", total_blocks)
        + nbt_long("TimeCreated", now_ms)
        + nbt_long("TimeModified", now_ms)
        + nbt_compound("EnclosingSize", _pos_payload(width, height, length))
    )

    root_body = (
        nbt_int("MinecraftDataVersion", DATA_VERSION)
        + nbt_int("Version", 7)
        + nbt_int("SubVersion", 1)
        + nbt_compound("Metadata", metadata_body)
        + nbt_compound("Regions", nbt_compound("i2bs", region_body))
    )
    write_gzipped_nbt(path, root_body)
