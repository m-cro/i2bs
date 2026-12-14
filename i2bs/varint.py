"""wiki.vg-style unsigned VarInt encoding, used by Sponge .schem block data."""

from __future__ import annotations


def encode_varint(value: int) -> list[int]:
    """Encode a non-negative int as a sequence of NBT signed bytes (-128..127)."""
    out: list[int] = []
    v = value & 0xFFFFFFFF
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            out.append((b | 0x80) - 256)  # b|0x80 is always >= 128 here
        else:
            out.append(b)
            break
    return out
