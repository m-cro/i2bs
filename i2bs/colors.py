"""Dye/banner color data.

RGB values below are the `textureDiffuseColor` of each `DyeColor` in the 26.2
client jar (the first of the three colors each dye declares; the other two are
its firework and sign-text colors). This is the tint the game multiplies into
the banner cloth and pattern textures, so it's what a banner really looks like.
"""

from __future__ import annotations

# Order matches the DyeColor enum (also banner recipe/creative order).
DYE_COLORS: dict[str, tuple[int, int, int]] = {
    "white": (249, 255, 254),
    "orange": (249, 128, 29),
    "magenta": (199, 78, 189),
    "light_blue": (58, 179, 218),
    "yellow": (254, 216, 61),
    "lime": (128, 199, 31),
    "pink": (243, 139, 170),
    "gray": (71, 79, 82),
    "light_gray": (157, 157, 151),
    "cyan": (22, 156, 156),
    "purple": (137, 50, 184),
    "blue": (60, 68, 170),
    "brown": (131, 84, 50),
    "green": (94, 124, 22),
    "red": (176, 46, 38),
    "black": (29, 29, 33),
}

# Starting selection for "custom" mode (red, green and blue dyes).
DEFAULT_CUSTOM_COLORS = ("red", "green", "blue")


def _parse_names(value, valid, kind: str, strict: bool) -> tuple[str, ...]:
    if value is None:
        return ()
    names = value.split(",") if isinstance(value, str) else list(value)
    wanted = {str(n).strip().lower() for n in names if str(n).strip()}
    unknown = sorted(wanted - set(valid))
    if unknown and strict:
        raise ValueError(f"unknown {kind}(s): {', '.join(unknown)}. Valid {kind}s: {', '.join(valid)}")
    return tuple(n for n in valid if n in wanted)


def parse_dye_names(value, *, strict: bool = True) -> tuple[str, ...]:
    """Normalize a color selection ("red,green" or a list of names) to unique dye
    names in canonical DyeColor order. With strict=True an unknown name raises
    ValueError; otherwise it is silently dropped."""
    return _parse_names(value, tuple(DYE_COLORS), "color", strict)


def parse_wood_names(value, *, strict: bool = True) -> tuple[str, ...]:
    """Same as parse_dye_names, for shelf wood variants."""
    return _parse_names(value, WOOD_VARIANTS, "wood", strict)

WOOD_VARIANTS = (
    "oak", "spruce", "birch", "jungle", "acacia", "dark_oak", "mangrove",
    "cherry", "pale_oak", "bamboo", "crimson", "warped",
)
# Pseudo-variant: every shelf block picks its own wood from a candidate set,
# whichever best matches the part of the image its frame covers.
MIXED_WOOD = "mixed"

# Average opaque-pixel RGB of each wood's shelf block texture (textures/block/
# <wood>_shelf.png in the 26.2 client jar). Wood doesn't affect which banner
# colors get picked, but it does set the visible frame color around every
# banner, so this is used to suggest the wood whose frame will look best
# against a given image.
WOOD_COLORS: dict[str, tuple[int, int, int]] = {
    "oak": (145, 115, 67),
    "spruce": (104, 83, 48),
    "birch": (175, 156, 106),
    "jungle": (156, 122, 74),
    "acacia": (156, 86, 54),
    "dark_oak": (66, 51, 33),
    "mangrove": (109, 45, 42),
    "cherry": (203, 130, 129),
    "pale_oak": (228, 217, 216),
    "bamboo": (182, 164, 76),
    "crimson": (129, 52, 83),
    "warped": (51, 141, 134),
}

BLOCK_ENTITY_ID = "minecraft:shelf"
MAX_ITEMS_PER_SHELF = 3

DATA_VERSION = 4903  # Minecraft 26.2 (world_version from the jar's version.json)
