"""Shared NBT fragments for a shelf block + its 3 banner slots.

Verified against decompiled 26.2 client classes:
  - ShelfBlockEntity.saveAdditional -> ContainerHelper.saveAllItems ->
    writes a List named "Items" of ItemStackWithSlot.CODEC entries.
  - ItemStackWithSlot.CODEC: Slot (ExtraCodecs.UNSIGNED_BYTE, i.e. a Byte
    tag, default 0) + ItemStack.MAP_CODEC fields (id, count, components)
    flattened into the same compound -- no nested "item"/"slot" wrapper.
"""

from __future__ import annotations

from nbtlib import Byte, Compound, Int, List, String

from .colors import BLOCK_ENTITY_ID, MAX_ITEMS_PER_SHELF, MIXED_WOOD, WOOD_VARIANTS
from .palette import PaletteEntry

SHELF_BLOCKSTATE_PROPERTIES = {
    "facing": "south",
    "powered": "false",
    "side_chain": "unconnected",
    "waterlogged": "false",
}


def shelf_block_name(wood: str) -> str:
    return f"minecraft:{wood}_shelf"


def block_woods(grid, wood: str) -> tuple[list[str], list[list[int]]]:
    """(woods used, in canonical order; [image_row][block_col] index into them).

    Mixed-wood grids carry their own per-block woods; otherwise every block is
    `wood`."""
    if grid.woods is None:
        if wood == MIXED_WOOD or wood not in WOOD_VARIANTS:
            raise ValueError(f"not a single wood variant: {wood!r} (mixed builds need grid.woods)")
        return [wood], [[0] * grid.block_cols for _ in range(grid.block_rows)]
    used = [w for w in WOOD_VARIANTS if any(w in row for row in grid.woods)]
    index = {w: i for i, w in enumerate(used)}
    return used, [[index[w] for w in row] for row in grid.woods]


def banner_item_compound(entry: PaletteEntry) -> Compound:
    data: dict = {
        "id": String(f"minecraft:{entry.base_color}_banner"),
        "count": Int(1),
    }
    if entry.pattern is not None:
        data["components"] = Compound({
            "minecraft:banner_patterns": List[Compound]([
                Compound({
                    "pattern": String(entry.pattern),
                    "color": String(entry.pattern_color),
                })
            ])
        })
    return Compound(data)


def shelf_items_list(slot_entries: list[PaletteEntry]) -> List:
    """`slot_entries` must have exactly MAX_ITEMS_PER_SHELF entries, left-to-right."""
    assert len(slot_entries) == MAX_ITEMS_PER_SHELF
    items = []
    for slot, entry in enumerate(slot_entries):
        item = banner_item_compound(entry)
        item["Slot"] = Byte(slot)
        items.append(item)
    return List[Compound](items)


def shelf_block_entity_data(slot_entries: list[PaletteEntry]) -> Compound:
    """The block-entity payload, WITHOUT position/id framing (callers add that
    per-format: structure files, .schem, and .litematic each wrap it differently).
    """
    return Compound({
        "Items": shelf_items_list(slot_entries),
        "align_items_to_bottom": Byte(0),
    })


def shelf_chunk_format_entity(slot_entries: list[PaletteEntry], x: int, y: int, z: int) -> Compound:
    """Full vanilla chunk-format block entity (id + x/y/z + payload), as used
    by Litematica's TileEntities list.
    """
    data = shelf_block_entity_data(slot_entries)
    data["id"] = String(BLOCK_ENTITY_ID)
    data["x"] = Int(x)
    data["y"] = Int(y)
    data["z"] = Int(z)
    return data
