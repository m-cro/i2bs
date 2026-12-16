"""Sponge Schematic v3 (.schem) writer -- works with WorldEdit/FAWE.

Verified against the official SpongePowered/Schematic-Specification v3 doc:
root is an unnamed compound containing one child compound named
"Schematic"; block data is a varint-per-block ByteArray with x fastest,
then z, then y; BlockEntities are {Pos, Id, Data}.
"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

from .colors import DATA_VERSION
from .image_map import SLOTS_PER_BLOCK_WIDTH, SlotGrid
from .nbt_common import (
    SHELF_BLOCKSTATE_PROPERTIES,
    TAG_COMPOUND,
    block_woods,
    make_shelf_payload_builder,
    nbt_byte_array,
    nbt_compound,
    nbt_int,
    nbt_int_array,
    nbt_list,
    nbt_short,
    nbt_string,
    shelf_block_name,
    write_gzipped_nbt,
)
from .varint import encode_varint

try:
    from . import _native
except ImportError:  # pragma: no cover
    _native = None


def _blockstate_string(block_name: str) -> str:
    props = ",".join(f"{k}={v}" for k, v in SHELF_BLOCKSTATE_PROPERTIES.items())
    return f"{block_name}[{props}]"


def write_schem(grid: SlotGrid, wood: str, path: Path) -> None:
    width, height, length = grid.block_cols, grid.block_rows, 1
    woods, wood_idx = block_woods(grid, wood)
    palette_children = [nbt_int(_blockstate_string(shelf_block_name(w)), i) for i, w in enumerate(woods)]

    total_blocks = width * height * length
    values = np.empty(total_blocks, dtype=np.int64)
    build_shelf_body = make_shelf_payload_builder(grid.entries)
    id_tag = nbt_string("Id", "minecraft:shelf")
    pos_hdr = b"\x0b\x00\x03Pos\x00\x00\x00\x03"  # TAG_Int_Array "Pos" len=3
    pack_3i = struct.Struct(">3i").pack

    block_entities: list[bytes] = []
    idx = 0
    # index = x + z*Width + y*Width*Length, x fastest then z then y.
    for y in range(height):
        row = height - 1 - y  # image row 0 at top -> highest y
        row_woods = wood_idx[row]
        row_entries = grid.entries[row]
        for z in range(length):
            for x in range(width):
                values[idx] = row_woods[x]
                idx += 1
                base = x * SLOTS_PER_BLOCK_WIDTH
                data_body = build_shelf_body(row_entries[base], row_entries[base + 1], row_entries[base + 2])
                block_entities.append(
                    pos_hdr + pack_3i(x, y, z)
                    + id_tag
                    + nbt_compound("Data", data_body)
                    + b"\x00"
                )

    if _native is not None:
        data_bytes = _native.encode_varints(values)
    else:
        raw: list[int] = []
        for v in values.tolist():
            raw.extend(encode_varint(v))
        data_bytes = bytes(b & 0xFF for b in raw)

    blocks_body = (
        nbt_compound("Palette", palette_children)
        + nbt_byte_array("Data", data_bytes)
        + nbt_list("BlockEntities", TAG_COMPOUND, block_entities)
    )

    schematic_body = (
        nbt_int("Version", 3)
        + nbt_int("DataVersion", DATA_VERSION)
        + nbt_short("Width", width)
        + nbt_short("Height", height)
        + nbt_short("Length", length)
        + nbt_int_array("Offset", [0, 0, 0])
        + nbt_compound("Blocks", blocks_body)
        + nbt_list("Entities", TAG_COMPOUND, [])
    )

    write_gzipped_nbt(path, nbt_compound("Schematic", schematic_body))
