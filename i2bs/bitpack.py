"""Port of Litematica's LitematicaBitArray packing (values may span two longs)."""

from __future__ import annotations

import math


def pack_long_array(values: list[int], bits_per_entry: int) -> list[int]:
    array_size = len(values)
    num_longs = -(-(array_size * bits_per_entry) // 64)  # ceil div
    longs = [0] * num_longs
    max_entry_value = (1 << bits_per_entry) - 1

    for index, value in enumerate(values):
        value &= max_entry_value
        start_offset = index * bits_per_entry
        start_arr_index = start_offset >> 6
        end_arr_index = ((index + 1) * bits_per_entry - 1) >> 6
        start_bit_offset = start_offset & 0x3F

        longs[start_arr_index] = (
            longs[start_arr_index] & ~(max_entry_value << start_bit_offset)
            | (value << start_bit_offset)
        ) & 0xFFFFFFFFFFFFFFFF

        if start_arr_index != end_arr_index:
            end_offset = 64 - start_bit_offset
            j1 = bits_per_entry - end_offset
            longs[end_arr_index] = (
                (longs[end_arr_index] >> j1 << j1) | (value >> end_offset)
            ) & 0xFFFFFFFFFFFFFFFF

    # Reinterpret each unsigned 64-bit word as signed, for NBT's signed Long tag.
    return [v - (1 << 64) if v >= (1 << 63) else v for v in longs]


def bits_for_palette(palette_size: int) -> int:
    return max(2, math.ceil(math.log2(palette_size)))
