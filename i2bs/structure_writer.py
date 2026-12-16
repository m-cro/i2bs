"""Vanilla structure-block .nbt writer.

Format: gzip-compressed big-endian NBT, root compound with
DataVersion / size / palette / blocks / entities. No mods needed to
load this with a structure block in-game.
"""

from __future__ import annotations

import struct
from pathlib import Path

from .colors import DATA_VERSION
from .image_map import SLOTS_PER_BLOCK_WIDTH, SlotGrid
from .nbt_common import (
    SHELF_BLOCKSTATE_PROPERTIES,
    TAG_COMPOUND,
    TAG_INT,
    block_woods,
    make_shelf_payload_builder,
    nbt_compound,
    nbt_int,
    nbt_list,
    nbt_string,
    shelf_block_name,
    write_gzipped_nbt,
)


STRUCTURE_BLOCK_MAX_AXIS = 48


def write_structure(grid: SlotGrid, wood: str, path: Path) -> None:
    if grid.block_cols > STRUCTURE_BLOCK_MAX_AXIS or grid.block_rows > STRUCTURE_BLOCK_MAX_AXIS:
        import sys
        print(
            f"Warning: {grid.block_cols}x{grid.block_rows} exceeds the vanilla "
            f"structure block's {STRUCTURE_BLOCK_MAX_AXIS}-block-per-axis save/load "
            "limit. The .nbt file itself has no such limit and can still be used "
            "with mods/FAWE, but a plain structure block won't load it -- use "
            "--format schem or litematic instead, or lower --height.",
            file=sys.stderr,
        )
    woods, wood_idx = block_woods(grid, wood)
    props_bytes = b"".join(nbt_string(k, v) for k, v in SHELF_BLOCKSTATE_PROPERTIES.items())
    props_tag = nbt_compound("Properties", props_bytes)
    palette_payloads = [
        nbt_string("Name", shelf_block_name(w)) + props_tag + b"\x00" for w in woods
    ]

    build_shelf_body = make_shelf_payload_builder(grid.entries)
    state_tags = [nbt_int("state", i) for i in range(len(woods))]
    pos_hdr = b"\x09\x00\x03pos\x03\x00\x00\x00\x03"  # TAG_List "pos" of TAG_Int, len=3
    pack_3i = struct.Struct(">3i").pack

    blocks: list[bytes] = []
    for row in range(grid.block_rows):
        y = grid.block_rows - 1 - row
        row_woods = wood_idx[row]
        row_entries = grid.entries[row]
        for block_col in range(grid.block_cols):
            x = block_col
            base = block_col * SLOTS_PER_BLOCK_WIDTH
            nbt_body = build_shelf_body(row_entries[base], row_entries[base + 1], row_entries[base + 2])
            blocks.append(
                state_tags[row_woods[block_col]]
                + pos_hdr + pack_3i(x, y, 0)
                + nbt_compound("nbt", nbt_body)
                + b"\x00"
            )

    pack_i = struct.Struct(">i").pack
    root_body = (
        nbt_int("DataVersion", DATA_VERSION)
        + nbt_list("size", TAG_INT, [pack_i(grid.block_cols), pack_i(grid.block_rows), pack_i(1)])
        + nbt_list("palette", TAG_COMPOUND, palette_payloads)
        + nbt_list("blocks", TAG_COMPOUND, blocks)
        + nbt_list("entities", TAG_COMPOUND, [])
    )

    write_gzipped_nbt(path, root_body)
