"""Sponge Schematic v3 (.schem) writer -- works with WorldEdit/FAWE.

Verified against the official SpongePowered/Schematic-Specification v3 doc:
root is an unnamed compound containing one child compound named
"Schematic"; block data is a varint-per-block ByteArray with x fastest,
then z, then y; BlockEntities are {Pos, Id, Data}.
"""

from __future__ import annotations

from pathlib import Path

from nbtlib import ByteArray, Compound, File, Int, IntArray, List, Short, String

from .colors import DATA_VERSION
from .image_map import SLOTS_PER_BLOCK_WIDTH, SlotGrid
from .nbt_common import SHELF_BLOCKSTATE_PROPERTIES, block_woods, shelf_block_entity_data, shelf_block_name
from .varint import encode_varint


def _blockstate_string(block_name: str) -> str:
    props = ",".join(f"{k}={v}" for k, v in SHELF_BLOCKSTATE_PROPERTIES.items())
    return f"{block_name}[{props}]"


def write_schem(grid: SlotGrid, wood: str, path: Path) -> None:
    width, height, length = grid.block_cols, grid.block_rows, 1
    woods, wood_idx = block_woods(grid, wood)
    palette = Compound({_blockstate_string(shelf_block_name(w)): Int(i) for i, w in enumerate(woods)})

    data_bytes: list[int] = []
    block_entities = []
    # index = x + z*Width + y*Width*Length, x fastest then z then y.
    for y in range(height):
        for z in range(length):
            for x in range(width):
                row = height - 1 - y  # image row 0 at top -> highest y
                data_bytes.extend(encode_varint(wood_idx[row][x]))
                slot_entries = grid.entries[row][
                    x * SLOTS_PER_BLOCK_WIDTH: x * SLOTS_PER_BLOCK_WIDTH + SLOTS_PER_BLOCK_WIDTH
                ]
                block_entities.append(Compound({
                    "Pos": IntArray([x, y, z]),
                    "Id": String("minecraft:shelf"),
                    "Data": shelf_block_entity_data(slot_entries),
                }))

    blocks = Compound({
        "Palette": palette,
        "Data": ByteArray(data_bytes),
        "BlockEntities": List[Compound](block_entities),
    })

    schematic = Compound({
        "Version": Int(3),
        "DataVersion": Int(DATA_VERSION),
        "Width": Short(width),
        "Height": Short(height),
        "Length": Short(length),
        "Offset": IntArray([0, 0, 0]),
        "Blocks": blocks,
        "Entities": List[Compound]([]),
    })

    root = Compound({"Schematic": schematic})
    File(root, root_name="", gzipped=True).save(str(path))
