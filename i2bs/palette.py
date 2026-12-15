"""Build the selectable color palettes.

"custom"   -> plain banners in only the dye colors the user picked.
"all"      -> the 16 plain dye-color banners.
"color"    -> (Closest Average; "detailed" in older versions) 16 base colors x
              pattern x 16 pattern colors, each as its average color over the
              banner's front; image_map stacks more layers onto these where
              they bring a banner's average color closer.

Each palette entry carries enough information to build the actual item
NBT for that banner (base color, and optionally its pattern layers + their colors).
Shape-matched builds can stack up to MAX_LAYERS pattern layers per banner (see
image_map._shape_grid); the other modes use one.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from .assets import BannerTextures
from .colors import DYE_COLORS


# A loom can put up to 6 pattern layers on one banner.
MAX_LAYERS = 6


@dataclass(frozen=True)
class PaletteEntry:
    rgb: tuple[int, int, int]
    base_color: str
    pattern: str | None = None
    pattern_color: str | None = None
    more_layers: tuple[tuple[str, str], ...] = ()  # (pattern, color) layers above the first, bottom up

    @property
    def layers(self) -> list[tuple[str, str]]:
        """Every pattern layer, bottom up, as (pattern, color)."""
        first = [(self.pattern, self.pattern_color)] if self.pattern is not None else []
        return first + list(self.more_layers)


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
    """Average color of every (base, pattern, pattern-color) banner (closest-average mode).

    The average is taken over the banner's front with the pattern's coverage a
    blending the two dyes, base * (1 - mean a) + pattern * mean a: the same flat
    rendering the shape bank, closest-average layering and the error measure use,
    so every part of the matcher agrees on what color a banner is (and a plain
    banner is exactly its dye color).
    """
    entries: list[PaletteEntry] = [
        PaletteEntry(rgb=rgb, base_color=name) for name, rgb in DYE_COLORS.items()
    ]
    for pattern_id, alpha in pattern_alphas(textures).items():
        cover = float(alpha.mean())
        for base_name, base_rgb in DYE_COLORS.items():
            for pattern_name, pattern_rgb in DYE_COLORS.items():
                if pattern_name == base_name:
                    continue  # identical to the plain base banner, skip
                rgb = tuple(int(round(base_rgb[c] * (1 - cover) + pattern_rgb[c] * cover)) for c in range(3))
                entries.append(PaletteEntry(
                    rgb=rgb, base_color=base_name, pattern=pattern_id, pattern_color=pattern_name,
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
    # For stacking extra layers: each pattern's coverage at full face resolution, (FACE_H, FACE_W) 0..1.
    pattern_alpha: dict[str, np.ndarray] = field(default_factory=dict)


def _reduce_face(face: np.ndarray) -> np.ndarray:
    """(..., FACE_H, FACE_W, 3) -> (..., TILE_H, TILE_W, 3) area average, uint8."""
    lead = face.shape[:-3]
    out = face.reshape(*lead, TILE_H, FACE_H // TILE_H, TILE_W, FACE_W // TILE_W, 3).mean(axis=(-4, -2))
    return np.clip(out, 0, 255).round().astype(np.uint8)


def flat_face(entry: PaletteEntry, pattern_alpha: dict[str, np.ndarray]) -> np.ndarray:
    """(FACE_H, FACE_W, 3) float: the banner's front without cloth shading (as the shape bank draws it),
    every layer composited in order."""
    face = np.empty((FACE_H, FACE_W, 3))
    face[:] = DYE_COLORS[entry.base_color]
    for pattern, color in entry.layers:
        a = pattern_alpha[pattern][..., None]
        face = face * (1 - a) + np.asarray(DYE_COLORS[color], dtype=np.float64) * a
    return face


def flat_tile(entry: PaletteEntry, pattern_alpha: dict[str, np.ndarray]) -> np.ndarray:
    """(TILE_H, TILE_W, 3) uint8 shape-bank style tile for any entry, including stacked layers."""
    return _reduce_face(flat_face(entry, pattern_alpha))


def pattern_alphas(textures: BannerTextures) -> dict[str, np.ndarray]:
    """Each pattern's coverage of the banner front, (FACE_H, FACE_W) 0..1 (the full-cover "base" left out)."""
    out = {}
    for pattern_id, img in textures.patterns.items():
        alpha = np.asarray(img, dtype=np.float64)[FACE_Y, FACE_X, 3] / 255.0
        if pattern_id != "base" and alpha.max() > 0:
            out[pattern_id] = alpha
    return out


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
    pattern_alpha: dict[str, np.ndarray] = {}
    for pattern_id, img in textures.patterns.items():
        if pattern_id == "base":
            continue  # a full-cover pattern is just a plain banner of another color
        alpha = np.asarray(img, dtype=np.float64)[FACE_Y, FACE_X, 3] / 255.0  # (40,20)
        if alpha.max() == 0:
            continue
        pattern_alpha[pattern_id] = alpha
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
    return ShapeBank(entries=entries, patches=tiles.reshape(len(tiles), -1).astype(np.float32), tiles=tiles,
                     pattern_alpha=pattern_alpha)


def render_entry_tile(textures: BannerTextures, entry: PaletteEntry) -> np.ndarray:
    """What one banner really looks like: the cloth's own shading texture tinted
    by the base dye, then the pattern mask (also shaded) tinted by its dye and
    alpha-composited on top. Returns (TILE_H, TILE_W, 3) uint8 of the front face."""
    def layer(img: Image.Image) -> tuple[np.ndarray, np.ndarray]:
        arr = np.asarray(img, dtype=np.float64)[FACE_Y, FACE_X]
        return arr[..., 0:1] / 255.0, arr[..., 3:4] / 255.0

    shade, _ = layer(textures.base)
    color = np.asarray(DYE_COLORS[entry.base_color], dtype=np.float64) * shade
    for pattern, pattern_color in entry.layers:
        p_shade, p_alpha = layer(textures.patterns[pattern])
        pattern_rgb = np.asarray(DYE_COLORS[pattern_color], dtype=np.float64) * p_shade
        color = color * (1 - p_alpha) + pattern_rgb * p_alpha
    tile = color.reshape(TILE_H, FACE_H // TILE_H, TILE_W, FACE_W // TILE_W, 3).mean(axis=(1, 3))
    return np.clip(tile, 0, 255).round().astype(np.uint8)
