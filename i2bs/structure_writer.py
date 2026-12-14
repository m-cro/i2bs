"""Vanilla structure-block .nbt writer.

Format: gzip-compressed big-endian NBT, root compound with
DataVersion / size / palette / blocks / entities. No mods needed to
load this with a structure block in-game.
"""

from __future__ import annotations

from pathlib import Path

from nbtlib import Compound, File, Int, List, String

from .colors import DATA_VERSION
from .image_map import SLOTS_PER_BLOCK_WIDTH, SlotGrid
from .nbt_common import SHELF_BLOCKSTATE_PROPERTIES, block_woods, shelf_block_entity_data, shelf_block_name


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
    properties = Compound({k: String(v) for k, v in SHELF_BLOCKSTATE_PROPERTIES.items()})
    palette = List[Compound]([
        Compound({"Name": String(shelf_block_name(w)), "Properties": properties}) for w in woods
    ])

    blocks = []
    for row in range(grid.block_rows):
        y = grid.block_rows - 1 - row
        for block_col in range(grid.block_cols):
            x = block_col
            slot_entries = grid.entries[row][
                block_col * SLOTS_PER_BLOCK_WIDTH: block_col * SLOTS_PER_BLOCK_WIDTH + SLOTS_PER_BLOCK_WIDTH
            ]
            blocks.append(Compound({
                "state": Int(wood_idx[row][block_col]),
                "pos": List[Int]([Int(x), Int(y), Int(0)]),
                "nbt": shelf_block_entity_data(slot_entries),
            }))

    root = Compound({
        "DataVersion": Int(DATA_VERSION),
        "size": List[Int]([Int(grid.block_cols), Int(grid.block_rows), Int(1)]),
        "palette": palette,
        "blocks": List[Compound](blocks),
        "entities": List[Compound]([]),
    })

    File(root, root_name="", gzipped=True).save(str(path))
