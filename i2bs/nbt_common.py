"""Shared NBT fragments for a shelf block + its 3 banner slots.

Verified against decompiled 26.2 client classes:
  - ShelfBlockEntity.saveAdditional -> ContainerHelper.saveAllItems ->
    writes a List named "Items" of ItemStackWithSlot.CODEC entries.
  - ItemStackWithSlot.CODEC: Slot (ExtraCodecs.UNSIGNED_BYTE, i.e. a Byte
    tag, default 0) + ItemStack.MAP_CODEC fields (id, count, components)
    flattened into the same compound -- no nested "item"/"slot" wrapper.
"""

from __future__ import annotations

import gzip
import struct
from pathlib import Path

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
    if entry.layers:
        data["components"] = Compound({
            "minecraft:banner_patterns": List[Compound]([
                Compound({"pattern": String(pattern), "color": String(color)})
                for pattern, color in entry.layers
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


# ---- Fast binary NBT encoding (avoids per-block nbtlib object graphs) ----

TAG_END = 0
TAG_BYTE = 1
TAG_SHORT = 2
TAG_INT = 3
TAG_LONG = 4
TAG_FLOAT = 5
TAG_BYTE_ARRAY = 7
TAG_STRING = 8
TAG_LIST = 9
TAG_COMPOUND = 10
TAG_INT_ARRAY = 11
TAG_LONG_ARRAY = 12

_PACK_HDR = struct.Struct(">BH")
_PACK_INT = struct.Struct(">i")
_PACK_LIST_HDR = struct.Struct(">Bi")


def nbt_str_payload(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack(">H", len(b)) + b


def nbt_tag(tag_type: int, name: str, payload: bytes) -> bytes:
    nb = name.encode("utf-8")
    return _PACK_HDR.pack(tag_type, len(nb)) + nb + payload


def nbt_byte(name: str, val: int) -> bytes:
    return nbt_tag(TAG_BYTE, name, struct.pack(">b", val))


def nbt_short(name: str, val: int) -> bytes:
    return nbt_tag(TAG_SHORT, name, struct.pack(">h", val))


def nbt_int(name: str, val: int) -> bytes:
    return nbt_tag(TAG_INT, name, _PACK_INT.pack(val))


def nbt_float(name: str, val: float) -> bytes:
    return nbt_tag(TAG_FLOAT, name, struct.pack(">f", val))


def nbt_long(name: str, val: int) -> bytes:
    return nbt_tag(TAG_LONG, name, struct.pack(">q", val))


def nbt_string(name: str, val: str) -> bytes:
    return nbt_tag(TAG_STRING, name, nbt_str_payload(val))


def nbt_compound(name: str, children: list[bytes] | bytes) -> bytes:
    body = b"".join(children) if isinstance(children, list) else children
    return nbt_tag(TAG_COMPOUND, name, body + b"\x00")


def nbt_list(name: str, elem_type: int, payloads: list[bytes]) -> bytes:
    return nbt_tag(TAG_LIST, name, _PACK_LIST_HDR.pack(elem_type, len(payloads)) + b"".join(payloads))


def nbt_int_array(name: str, vals: list[int]) -> bytes:
    return nbt_tag(TAG_INT_ARRAY, name, _PACK_INT.pack(len(vals)) + struct.pack(f">{len(vals)}i", *vals))


def nbt_byte_array(name: str, data: bytes) -> bytes:
    return nbt_tag(TAG_BYTE_ARRAY, name, _PACK_INT.pack(len(data)) + data)


def nbt_long_array_raw(name: str, count: int, big_endian_bytes: bytes) -> bytes:
    return nbt_tag(TAG_LONG_ARRAY, name, _PACK_INT.pack(count) + big_endian_bytes)


_SLOT_PREFIXES = tuple(nbt_byte("Slot", s) for s in range(MAX_ITEMS_PER_SHELF))
_ITEMS_HEADER = b"\x09\x00\x05Items\x0a\x00\x00\x00\x03"  # TAG_List "Items" of TAG_Compound, len=3
_ALIGN_FALSE = nbt_byte("align_items_to_bottom", 0)
_BANNER_PATTERNS_HDR = b"\x0a\x00\x0acomponents\x09\x00\x19minecraft:banner_patterns\x0a"
_COUNT_ONE = nbt_int("count", 1)


def _entry_nbt_body(entry: PaletteEntry) -> bytes:
    """Serialized NBT tags for a banner item WITHOUT Slot or trailing TAG_End."""
    parts = [nbt_string("id", f"minecraft:{entry.base_color}_banner"), _COUNT_ONE]
    layers = entry.layers
    if layers:
        layer_bytes = [
            nbt_string("pattern", p) + nbt_string("color", c) + b"\x00"
            for p, c in layers
        ]
        parts.append(
            _BANNER_PATTERNS_HDR
            + _PACK_INT.pack(len(layer_bytes))
            + b"".join(layer_bytes)
            + b"\x00"
        )
    return b"".join(parts)


def make_shelf_payload_builder(entries_grid: list[list[PaletteEntry]]):
    """Return a fast function (row_entries_slice -> shelf_block_entity_payload_bytes)."""
    cache: dict[PaletteEntry, bytes] = {}
    for row in entries_grid:
        for e in row:
            if e not in cache:
                cache[e] = _entry_nbt_body(e)

    s0, s1, s2 = _SLOT_PREFIXES

    def build_shelf_body(e0: PaletteEntry, e1: PaletteEntry, e2: PaletteEntry) -> bytes:
        return (
            _ITEMS_HEADER
            + s0 + cache[e0] + b"\x00"
            + s1 + cache[e1] + b"\x00"
            + s2 + cache[e2] + b"\x00"
            + _ALIGN_FALSE
        )

    return build_shelf_body


def write_gzipped_nbt(path: Path, root_body: bytes) -> None:
    raw = b"\x0a\x00\x00" + root_body + b"\x00"
    Path(path).write_bytes(gzip.compress(raw, compresslevel=6))
