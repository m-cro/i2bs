"""Build the selectable color palettes.

"custom"   -> plain banners in only the dye colors the user picked.
"all"      -> the 16 plain dye-color banners.
"detailed" -> 16 base colors x pattern x 16 pattern colors, with the
              average rendered color of each combo computed from the
              real banner cloth + pattern-mask textures (one pattern
              layer; banners support up to 6 but that combinatorial
              space is not worth the NBT bloat for pixel art).

Each palette entry carries enough information to build the actual item
NBT for that banner (base color, and optionally one pattern + its color).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image

from .assets import BannerTextures
from .colors import DYE_COLORS


@dataclass(frozen=True)
class PaletteEntry:
    rgb: tuple[int, int, int]
    base_color: str
    pattern: str | None = None
    pattern_color: str | None = None


# The 64x64 banner texture sheet also contains the (unrelated, un-dyed)
# wooden pole and crossbar. Confirmed empirically: banner_base.png is pure
# grayscale (R==G==B) only within x in [0,42), y in [0,41); the pole/crossbar
# pixels start right outside that box and are brown, not gray. Every pattern
# mask's opaque pixels stay inside the same box (checked against border,
# gradient, small_stripes). Restrict to this box so pole color never leaks
# into the averaged flag color.
_FLAG_BBOX = (slice(0, 41), slice(0, 42))  # (y, x)


def _channel_arrays(img: Image.Image) -> tuple[np.ndarray, np.ndarray]:
    """Return (grayscale shading 0..255 float, alpha 0..1 float) arrays, cropped to the flag."""
    arr = np.asarray(img, dtype=np.float64)[_FLAG_BBOX[0], _FLAG_BBOX[1]]
    shading = arr[..., 0]  # R==G==B for these textures (grayscale cloth shading)
    alpha = arr[..., 3] / 255.0
    return shading, alpha


def build_flat_palette(color_names: tuple[str, ...]) -> list[PaletteEntry]:
    return [PaletteEntry(rgb=DYE_COLORS[name], base_color=name) for name in color_names]


def build_custom_palette(color_names: tuple[str, ...]) -> list[PaletteEntry]:
    if not color_names:
        raise ValueError("custom mode needs at least one color")
    return build_flat_palette(tuple(color_names))


def build_all_palette() -> list[PaletteEntry]:
    return build_flat_palette(tuple(DYE_COLORS.keys()))


def build_detailed_palette(textures: BannerTextures) -> list[PaletteEntry]:
    """Closed-form average color of every (base, pattern, pattern-color) combo.

    For a base layer tinted by `base_color` with a single pattern overlay
    tinted by `pattern_color`, alpha-blended per pixel, the mean color over
    the cloth-shaped mask works out to a simple linear combination of the
    two colors (derivation: mean of (overlay*a + base*(1-a)) splits into
    mean(base) - mean(base*a) + mean(overlay*a), and tint(shading, color)
    is linear in color), so we only need a few precomputed per-pattern
    scalars rather than compositing every combo pixel-by-pixel.

    The coefficients are normalized against `sb_total` (not against the
    theoretical max of 255) so that a combo with no visual pattern (e.g.
    the "base" pattern, which has the same shape/shading as the base cloth
    itself) reduces to exactly the plain dye color -- the cloth shading
    texture isn't pure white (mean ~0.92x), so dividing by 255 instead
    would make every patterned entry ~8% darker than the plain entries for
    no visual reason, splitting the palette into two inconsistent
    brightness scales.
    """
    base_shading, base_alpha = _channel_arrays(textures.base)
    mask = base_alpha > 0
    sb_total = float(base_shading[mask].sum())

    entries: list[PaletteEntry] = [
        PaletteEntry(rgb=rgb, base_color=name) for name, rgb in DYE_COLORS.items()
    ]

    for pattern_id, pattern_img in textures.patterns.items():
        p_shading, p_alpha = _channel_arrays(pattern_img)
        sa_p = float((p_shading[mask] * p_alpha[mask]).sum())
        sb_p = float((base_shading[mask] * p_alpha[mask]).sum())
        base_term_coeff = (sb_total - sb_p) / sb_total
        pattern_term_coeff = sa_p / sb_total

        for base_name, base_rgb in DYE_COLORS.items():
            for pattern_name, pattern_rgb in DYE_COLORS.items():
                if pattern_name == base_name:
                    continue  # identical to the plain base banner, skip
                rgb = tuple(
                    int(round(min(255.0, max(0.0,
                        base_rgb[c] * base_term_coeff + pattern_rgb[c] * pattern_term_coeff
                    ))))
                    for c in range(3)
                )
                entries.append(PaletteEntry(
                    rgb=rgb, base_color=base_name,
                    pattern=pattern_id, pattern_color=pattern_name,
                ))

    return entries


def dedupe_by_color(entries: list[PaletteEntry]) -> list[PaletteEntry]:
    """Keep the first (simplest) entry seen for each distinct rounded RGB."""
    seen: dict[tuple[int, int, int], PaletteEntry] = {}
    for entry in entries:
        seen.setdefault(entry.rgb, entry)
    return list(seen.values())


def palette_rgb_matrix(entries: list[PaletteEntry]) -> np.ndarray:
    return np.array([e.rgb for e in entries], dtype=np.float64)


# ---------------------------------------------------------------------------
# Shape-aware matching
#
# build_detailed_palette() above collapses every banner to one average color,
# so *which* pattern gets used is effectively arbitrary. The shape bank keeps
# what each candidate banner actually looks like (flat-shaded front face,
# no cloth-fold shading, so shapes compare cleanly) at two resolutions:
# a small patch for matching against the source image, and a larger tile for
# drawing the preview.
# ---------------------------------------------------------------------------

# Front face of the banner inside the 64x64 texture sheet: x in [1,21),
# y in [1,41) (the 1px column/row around it are the cloth's side edges).
FACE_Y, FACE_X = slice(1, 41), slice(1, 21)
FACE_H, FACE_W = 40, 20
# 2x area-downsample of the face. Used both for matching and for the preview.
# Matching must happen at a resolution where fine pattern detail (brick
# mortar lines, small stripes) is still visible: at a coarser patch size those
# details average away and a busy pattern looks identical to a flat color,
# which is exactly how "wrong-looking but right-averaged" banners get picked.
TILE_H, TILE_W = 20, 10
PATCH_H, PATCH_W = TILE_H, TILE_W


@dataclass
class ShapeBank:
    entries: list[PaletteEntry]
    patches: np.ndarray   # (N, TILE_H*TILE_W*3) float32, the tiles flattened for matching
    tiles: np.ndarray     # (N, TILE_H, TILE_W, 3) uint8


def build_shape_bank(textures: BannerTextures) -> ShapeBank:
    names = list(DYE_COLORS)
    dye = np.array([DYE_COLORS[n] for n in names], dtype=np.float64)  # (16,3)

    entries: list[PaletteEntry] = []
    tile_chunks: list[np.ndarray] = []

    def reduce(comp: np.ndarray) -> None:
        m = comp.shape[0]
        tile_chunks.append(np.clip(comp.reshape(m, TILE_H, FACE_H // TILE_H, TILE_W, FACE_W // TILE_W, 3)
                                   .mean(axis=(2, 4)), 0, 255).round().astype(np.uint8))

    # plain banners
    flat = np.broadcast_to(dye[:, None, None, :], (16, FACE_H, FACE_W, 3)).copy()
    reduce(flat)
    entries.extend(PaletteEntry(rgb=DYE_COLORS[n], base_color=n) for n in names)

    off_diagonal = ~np.eye(16, dtype=bool)
    pairs = [(b, c) for b in range(16) for c in range(16) if b != c]
    for pattern_id, img in textures.patterns.items():
        if pattern_id == "base":
            continue  # a full-cover pattern is just a plain banner of another color
        alpha = np.asarray(img, dtype=np.float64)[FACE_Y, FACE_X, 3] / 255.0  # (40,20)
        if alpha.max() == 0:
            continue
        a = alpha[None, None, :, :, None]
        comp = dye[:, None, None, None, :] * (1 - a) + dye[None, :, None, None, :] * a  # (16,16,40,20,3)
        reduce(comp[off_diagonal])
        entries.extend(
            PaletteEntry(
                rgb=tuple(int(round(v)) for v in (dye[b] * (1 - alpha.mean()) + dye[c] * alpha.mean())),
                base_color=names[b], pattern=pattern_id, pattern_color=names[c],
            )
            for b, c in pairs
        )

    tiles = np.concatenate(tile_chunks)
    return ShapeBank(entries=entries, patches=tiles.reshape(len(tiles), -1).astype(np.float32), tiles=tiles)


def render_entry_tile(textures: BannerTextures, entry: PaletteEntry) -> np.ndarray:
    """What one banner really looks like: the cloth's own shading texture tinted
    by the base dye, then the pattern mask (also shaded) tinted by its dye and
    alpha-composited on top. Returns (TILE_H, TILE_W, 3) uint8 of the front face."""
    def layer(img: Image.Image) -> tuple[np.ndarray, np.ndarray]:
        arr = np.asarray(img, dtype=np.float64)[FACE_Y, FACE_X]
        return arr[..., 0:1] / 255.0, arr[..., 3:4] / 255.0

    shade, _ = layer(textures.base)
    color = np.asarray(DYE_COLORS[entry.base_color], dtype=np.float64) * shade
    if entry.pattern:
        p_shade, p_alpha = layer(textures.patterns[entry.pattern])
        pattern_rgb = np.asarray(DYE_COLORS[entry.pattern_color], dtype=np.float64) * p_shade
        color = color * (1 - p_alpha) + pattern_rgb * p_alpha
    tile = color.reshape(TILE_H, FACE_H // TILE_H, TILE_W, FACE_W // TILE_W, 3).mean(axis=(1, 3))
    return np.clip(tile, 0, 255).round().astype(np.uint8)
