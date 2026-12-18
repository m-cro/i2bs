"""Image -> slot-grid conversion.

A shelf block is one cube holding 3 banners side by side (3 wide, 1 tall).
So the "pixel grid" we need is 3x as wide (in slots) as it is tall (in
blocks) for every block of height -- i.e. slot columns = 3 * block
columns, slot rows = block rows, and resizing the source image directly
onto that slot grid (ignoring the narrow 1:3 physical shape of a single
slot) is what makes the final built structure look undistorted: the
build end up `block_columns` x `block_rows` physically, and we want that
to match the source image's aspect ratio.
"""

from __future__ import annotations

import hashlib
import math
import threading
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from PIL import Image

from .assets import BannerTextures
from .colors import WOOD_COLORS
from .colors import DYE_COLORS
from .palette import (
    MAX_LAYERS, PATCH_H, PATCH_W, TILE_H, TILE_W, PaletteEntry, ShapeBank, flat_face, flat_tile, palette_rgb_matrix,
    restrict_bank, restrict_palette,
    render_entry_tile,
)

try:
    from . import _native
except ImportError:  # pragma: no cover - pure-Python fallback if extension not built
    _native = None

SLOTS_PER_BLOCK_WIDTH = 3


MAX_STRAIGHTEN = 45.0  # degrees either way; quarter turns cover the rest


def straightened_box(width: int, height: int, degrees: float) -> tuple[int, int]:
    """Size of what `orient_image` keeps when it straightens a width x height picture by
    `degrees`: the largest centred rectangle of the picture's own shape that the rotated
    picture still fills, so no empty corners show. (The page works it out the same way.)"""
    a = math.radians(abs(degrees))
    c, s = math.cos(a), math.sin(a)
    scale = min(width / (width * c + height * s), height / (width * s + height * c))
    return max(1, round(width * scale)), max(1, round(height * scale))


def orient_image(image: Image.Image, turns: int = 0, degrees: float = 0.0) -> Image.Image:
    """`image` turned `turns` quarter turns clockwise, then rotated `degrees` clockwise
    about its centre (straightened) and cut to straightened_box: what the web page's crop
    window sits over, so crops, auto-crop and the grid all work in this frame."""
    turns %= 4
    if turns:
        image = image.transpose((None, Image.Transpose.ROTATE_270, Image.Transpose.ROTATE_180, Image.Transpose.ROTATE_90)[turns])
    if not degrees:
        return image
    w, h = image.size
    cw, ch = straightened_box(w, h, degrees)
    a = math.radians(degrees)
    c, s = math.cos(a), math.sin(a)
    # output (x, y) shows input  [[c, s], [-s, c]] (x - out_centre) + in_centre
    ox, oy, ix, iy = cw / 2, ch / 2, w / 2, h / 2
    data = (c, s, ix - c * ox - s * oy, -s, c, iy + s * ox - c * oy)
    return image.transform((cw, ch), Image.Transform.AFFINE, data, resample=Image.Resampling.BICUBIC)


class Cancelled(Exception):
    """The caller's `cancelled()` said the result is no longer wanted."""


def _check(cancelled: Callable[[], bool] | None) -> None:
    if cancelled is not None and cancelled():
        raise Cancelled


class GridTooWide(ValueError):
    """The grid came out wider than `max_block_cols` allowed (see image_to_slot_grid)."""
    def __init__(self, cols: int):
        super().__init__(f"the build would be {cols} blocks wide")
        self.cols = cols


@dataclass
class SlotGrid:
    block_rows: int
    block_cols: int
    # entries[row][slot_col] where slot_col in [0, 3*block_cols)
    entries: list[list[PaletteEntry]]
    # Root-mean-square per-channel RGB distance (0..441) between each resized
    # source pixel and its nearest palette color, using flat (non-dithered)
    # matching regardless of whether `dither` was requested -- this measures
    # how well the chosen palette covers the image's colors, independent of
    # dithering's perceptual-averaging trick. High values mean the palette
    # (mode) is a poor fit for this image, e.g. a muted/dark image matched
    # against the 16 plain dye colors -- try "color" mode or --color-fidelity.
    # (In shape mode: RMS per-pixel distance between each source patch and the
    # chosen banner's rendered patch, on the same 0..441 scale.)
    mean_error: float
    # Shape mode only: (rows, cols, TILE_H, TILE_W, 3) uint8 renders of the
    # chosen banners, so the preview can draw real patterns, not flat colors.
    shape_tiles: np.ndarray | None = None
    # Region of the source image actually used, as (left, top, right, bottom)
    # fractions of its size. None when no cropping happened.
    crop_box: tuple[float, float, float, float] | None = None
    # Fractions (0..1) of the slack the aligned window can slide over, per axis
    # (0 when there's no slack to move in).
    crop_slack: tuple[float, float] = (0.0, 0.0)
    # Mixed-wood builds only: woods[row][block_col], the shelf wood of every
    # block. None means every block uses the one wood passed to the writers.
    woods: list[list[str]] | None = None
    # The region of the source the slot grid covers, as (left, top, right, bottom)
    # fractions of its size. Unlike crop_box it isn't clipped to the image: a grid
    # shifted by auto-align can start a little outside it. Its shelf lines are at
    # left + k * (right - left) / block_cols, and likewise down.
    grid_box: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)
    # Width / height, in source pixels, of the region the grid's size was worked out
    # from (after the user's crop and auto-crop's trim): with blocks_wide=None,
    # block_cols = round(size_aspect * block_rows).
    size_aspect: float = 1.0


def compute_block_grid_size(
    image: Image.Image, blocks_tall: int, blocks_wide: int | None = None
) -> tuple[int, int]:
    """If `blocks_wide` is given, use it as-is (the image will be stretched/
    squashed to fit, independent of its own aspect ratio). Otherwise derive
    it from the image's aspect ratio.
    """
    if blocks_wide is not None:
        return max(1, blocks_wide), blocks_tall
    w, h = image.size
    aspect = w / h
    block_cols = max(1, round(aspect * blocks_tall))
    return block_cols, blocks_tall


_CROP_UNIFORM_STD = 6.0      # a border line is "uniform" below this per-channel std
_CROP_STEP_DIST = 24.0       # ...and it's a frame if the line just inside differs by more than this
_CROP_MAX_FRACTION = 0.12    # never trim more than this share of any side


def _trim_frame(arr: np.ndarray) -> tuple[int, int, int, int]:
    """(top, bottom, left, right) pixel counts of thin uniform frame to remove.

    A line is part of a frame if it is nearly one color and the line just
    inside it is a clearly different color -- a plain background that simply
    continues inward is left alone, so composition never changes."""
    h, w, _ = arr.shape

    def count(lines: np.ndarray, limit: int) -> int:  # lines: (n, length, 3) from outside in
        n = 0
        while n < min(limit, len(lines) - 1):
            line, nxt = lines[n], lines[n + 1]
            if line.std(axis=0).max() >= _CROP_UNIFORM_STD:
                break
            if np.linalg.norm(line.mean(axis=0) - nxt.mean(axis=0)) >= _CROP_STEP_DIST:
                return n + 1
            n += 1
        return 0

    lim_h, lim_w = int(h * _CROP_MAX_FRACTION), int(w * _CROP_MAX_FRACTION)
    return (
        count(arr, lim_h), count(arr[::-1], lim_h),
        count(arr.transpose(1, 0, 2), lim_w), count(arr.transpose(1, 0, 2)[::-1], lim_w),
    )


_ALIGN_MAX_LOSS = 0.04  # never crop away more than this share of an axis to align it


def _aligned(size: int, cells: int) -> int:
    """Largest multiple of `cells` <= size, unless that would cost more than
    _ALIGN_MAX_LOSS of the axis (small sources: a cell is only a pixel or two
    wide, so whole-pixel alignment would cut off a big chunk) -- then leave it."""
    if size < cells:
        return size
    new = (size // cells) * cells
    return new if (size - new) <= size * _ALIGN_MAX_LOSS else size


def _auto_crop(
    image: Image.Image, slot_cols: int, block_rows: int, *, trim: bool = True, align: bool = True,
    offset: tuple[float, float] = (0.5, 0.5),
) -> tuple[Image.Image, tuple[int, int, int, int], tuple[int, int]]:
    """`trim`: remove thin frames. `align`: crop so width and height are exact
    multiples of the slot grid, i.e. every banner cell covers a whole number of
    source pixels; `offset` (0..1 per axis, 0.5 = centered) picks where that
    window sits within the leftover slack. Sources smaller than the grid are
    left unaligned.

    Returns (image, box in original pixels, (slack_x, slack_y) in pixels)."""
    t = b = l = r = 0
    if trim:
        # uint8: _trim_frame only looks at lines near the edges (numpy's mean and std
        # still work in float64), and a big photo as float64 would be gigabytes.
        t, b, l, r = _trim_frame(np.asarray(image))
    w, h = image.size
    left, top, right, bottom = 0, 0, w, h
    if (t or b or l or r) and w - l - r >= slot_cols and h - t - b >= block_rows:
        left, top, right, bottom = l, t, w - r, h - b
    tw, th = right - left, bottom - top
    slack = (0, 0)
    if align:
        new_w = _aligned(tw, slot_cols)
        new_h = _aligned(th, block_rows)
        slack = (tw - new_w, th - new_h)
        ox, oy = (max(0.0, min(1.0, v)) for v in offset)
        left += round(slack[0] * ox)
        top += round(slack[1] * oy)
        right, bottom = left + new_w, top + new_h
    box = (left, top, right, bottom)
    if box != (0, 0, w, h):
        image = image.crop(box)
    return image, box, slack


# Auto-align also slides the banner grid by a fraction of a banner, to wherever the
# image's edges line up best with the banners (text especially: half a banner up or
# down decides whether a letter's stroke lands on a pattern edge or smears across a
# banner). Offsets tried per axis: -1/2, -1/4, 0 and +1/4 of a banner.
_PHASE_FRACTIONS = (-0.5, -0.25, 0.0, 0.25)
_PHASE_MIN_CELL = 2.0     # px: banners narrower than this in the source can't be shifted within
_PHASE_SAMPLE = 400       # shape mode scores each offset on this many banners with the sharpest edges, and their neighbors
_PHASE_SHORTLIST = 24     # ...matching each against a shortlist (see _shape_phase_score)
_PHASE_EDGE_MIN = 60.0    # a sharp edge: neighboring pixels at least this far apart (summed over R, G, B)
_PHASE_MIN_GAIN = 0.002   # move off the unshifted grid only for at least this share less error


def _shift_image(image: Image.Image, ox: int, oy: int) -> Image.Image:
    """`image` moved left by `ox` and up by `oy` pixels (either may be negative), same
    size; what slides in from beyond the edge repeats the edge pixels."""
    if not ox and not oy:
        return image
    arr = np.asarray(image)
    p = max(abs(ox), abs(oy))
    pad = np.pad(arr, ((p, p), (p, p), (0, 0)), mode="edge")
    h, w = arr.shape[:2]
    return Image.fromarray(np.ascontiguousarray(pad[p + oy:p + oy + h, p + ox:p + ox + w]))


def _phase_offsets(size: int, cells: int) -> list[int]:
    """Pixel offsets to try along an axis of `size` px split into `cells` banners."""
    cell = size / cells
    if cell < _PHASE_MIN_CELL:
        return [0]
    return sorted({round(f * cell) for f in _PHASE_FRACTIONS})


# Prioritize hue (perceptual matching): colors are compared in an orthonormal basis of lightness (the gray
# axis) and two color-difference axes, with the color axes stretched by CHROMA_WEIGHT. A wrong
# tint then costs more than the same RGB distance in brightness: Minecraft's dyes jump from
# light gray (157) to white (250), and in plain RGB distance a photo's off-white (a dim
# 175-205) was often nearer pink, or pink mixed with white, than anything neutral. A fixed
# linear map, so every sum of squared differences (matching, layer stacking, dithering)
# stays exact; it just runs on transformed colors.
CHROMA_WEIGHT = 2.0
_OPPONENT = np.array([
    [1.0, 1.0, 1.0] / np.sqrt(3),
    [1.0, -1.0, 0.0] / np.sqrt(2),
    [1.0, 1.0, -2.0] / np.sqrt(6),
])
_PERCEPTUAL = np.diag([1.0, CHROMA_WEIGHT, CHROMA_WEIGHT]) @ _OPPONENT
_perceptual_lock = threading.Lock()


def _perceptual_bank(bank: ShapeBank) -> ShapeBank:
    """The bank with its patches in the perceptual space (kept on the bank): the same
    banners, entries and tiles, matched by look."""
    made = bank.__dict__.get("_perceptual")
    if made is None:
        with _perceptual_lock:
            made = bank.__dict__.get("_perceptual")
            if made is None:
                p = bank.patches.reshape(len(bank.patches), -1, 3).astype(np.float64) @ _PERCEPTUAL.T
                made = ShapeBank(
                    entries=bank.entries, patches=np.ascontiguousarray(p.reshape(len(p), -1), dtype=np.float32),
                    tiles=bank.tiles, pattern_alpha=bank.pattern_alpha,
                )
                bank.__dict__["_perceptual"] = made
    return made


# Auto balance (auto_color): the brightest fairly neutral part of a photo is taken to be white or gray in
# life, and the color cast that keeps it off neutral is taken out (each channel's gain kept
# within these limits); then levels are stretched so the image runs from near black to white.
_AUTO_COLOR_GAIN = (0.85, 1.18)
_AUTO_COLOR_WHITE_PCT = 99.0   # percentile of brightness taken as white (ignores small highlights)
_AUTO_COLOR_BLACK_PCT = 0.5
_AUTO_COLOR_MAX_STRETCH = 2.0
_LUMA709 = np.array([0.2126, 0.7152, 0.0722])


def _auto_color(image: Image.Image) -> Image.Image:
    """White balance and levels, as a per-channel lookup table worked out from a small copy.
    An image that already runs to white with neutral whites (most graphics) comes back as it was."""
    small = image.copy()
    small.thumbnail((320, 320))
    a = np.asarray(small, dtype=np.float64).reshape(-1, 3)
    if not len(a):
        return image
    luma = a @ _LUMA709
    hi_c, lo_c = a.max(axis=1), a.min(axis=1)
    saturation = (hi_c - lo_c) / np.maximum(hi_c, 1.0)
    ref = a[(luma >= np.percentile(luma, 90)) & (saturation < 0.3) & (hi_c < 250)]
    gains = np.ones(3)
    if len(ref) >= max(20, 0.005 * len(a)):
        mean = ref.mean(axis=0)
        gains = np.clip(mean.mean() / np.maximum(mean, 1.0), *_AUTO_COLOR_GAIN)
    luma = (a * gains) @ _LUMA709
    black = min(float(np.percentile(luma, _AUTO_COLOR_BLACK_PCT)), 48.0)
    white = float(np.percentile(luma, _AUTO_COLOR_WHITE_PCT))
    scale = 1.0 if white - black < 40 else min(255.0 / (white - black), _AUTO_COLOR_MAX_STRETCH)
    if scale == 1.0:
        black = 0.0
    v = np.arange(256, dtype=np.float64)
    lut = np.concatenate([np.clip((v * g - black) * scale, 0, 255) for g in gains]).round().astype(np.uint8)
    if np.array_equal(lut, np.tile(np.arange(256, dtype=np.uint8), 3)):
        return image
    return image.point(lut.tolist())


class _Resampled:
    """The image resampled onto the slot grid, PATCH_W x PATCH_H pixels per slot, the way
    shape mode sees it: kept as 8-bit (one array per filter in use) and handed out as
    float32 patches a few at a time. Held as float, the whole thing ran to 700 MB at the
    largest builds."""

    def __init__(self, image: Image.Image, cols: int, rows: int, edge_amount: float,
                 transform: np.ndarray | None = None):
        self.cols, self.rows = cols, rows
        self.transform = transform  # (3, 3): patches come out in that color space (see _perceptual_space)
        self.edge_amount = e = max(0.0, min(1.0, edge_amount))
        size = (cols * PATCH_W, rows * PATCH_H)
        self.color = np.asarray(image.resize(size, _COLOR_FILTER)) if e < 1 else None
        self.edge = np.asarray(image.resize(size, _EDGE_FILTER)) if e > 0 else None

    def _blend(self, pick, transformed: bool = True) -> np.ndarray:
        e = self.edge_amount
        if self.edge is None:
            out = pick(self.color).astype(np.float32)
        elif self.color is None:
            out = pick(self.edge).astype(np.float32)
        else:
            out = pick(self.color).astype(np.float32) * (1 - e) + pick(self.edge).astype(np.float32) * e
        if transformed and self.transform is not None:
            out = (out.reshape(len(out), -1, 3) @ self.transform.T.astype(np.float32)).reshape(len(out), -1)
        return out

    def rows_patches(self, r0: int, r1: int, transformed: bool = True) -> np.ndarray:
        """((r1 - r0) * cols, PATCH_H*PATCH_W*3) float32: slot rows r0..r1-1, row by row."""
        def pick(a):
            band = a[r0 * PATCH_H:r1 * PATCH_H].reshape(r1 - r0, PATCH_H, self.cols, PATCH_W, 3)
            return band.transpose(0, 2, 1, 3, 4).reshape((r1 - r0) * self.cols, -1)
        return np.ascontiguousarray(self._blend(pick, transformed))

    def slot_patches(self, slots: np.ndarray) -> np.ndarray:
        """(len(slots), PATCH_H*PATCH_W*3) float32 for the given flat slot indices."""
        r, c = np.divmod(slots, self.cols)

        def pick(a):
            return a.reshape(self.rows, PATCH_H, self.cols, PATCH_W, 3)[r, :, c].reshape(len(slots), -1)
        return np.ascontiguousarray(self._blend(pick))


def _edge_slots(res: _Resampled) -> np.ndarray:
    """Flat indices of the banners with the sharpest edges (at most _PHASE_SAMPLE), plus
    their neighbors (an edge can slide into a neighbor when the grid moves).

    Sharpest, not just busiest: a misplaced grid shows on hard edges -- text, logos,
    outlines -- while a photo's soft texture looks much the same at any offset, and
    scoring on it only adds noise to the choice."""
    rows, cols = res.rows, res.cols
    strength = np.zeros(rows * cols, dtype=np.float32)
    band = max(1, 4096 // max(1, cols))  # rows at a time, so huge builds stay small in memory
    for r0 in range(0, rows, band):
        r1 = min(rows, r0 + band)
        p = res.rows_patches(r0, r1, transformed=False).reshape(-1, PATCH_H, PATCH_W, 3)
        dx = np.abs(np.diff(p, axis=2)).sum(axis=3).max(axis=(1, 2))
        dy = np.abs(np.diff(p, axis=1)).sum(axis=3).max(axis=(1, 2))
        strength[r0 * cols:r1 * cols] = np.maximum(dx, dy)
    sharp = np.flatnonzero(strength > _PHASE_EDGE_MIN)
    if len(sharp) > _PHASE_SAMPLE:  # strongest first; a stable sort keeps the choice deterministic
        sharp = sharp[np.argsort(-strength[sharp], kind="stable")[:_PHASE_SAMPLE]]
    grid = np.zeros((rows, cols), dtype=bool)
    grid.reshape(-1)[sharp] = True
    grown = grid.copy()
    grown[1:] |= grid[:-1]
    grown[:-1] |= grid[1:]
    grown[:, 1:] |= grown[:, :-1].copy()
    grown[:, :-1] |= grown[:, 1:].copy()
    return np.flatnonzero(grown)


def _best_phase(image: Image.Image, cols: int, rows: int, score) -> tuple[int, int]:
    """The (ox, oy) pixel shift, among _phase_offsets on each axis, with the lowest
    `score(shifted image)`: rows first, then columns at the best row offset."""
    xs, ys = _phase_offsets(image.width, cols), _phase_offsets(image.height, rows)
    if xs == [0] and ys == [0]:
        return 0, 0
    base = score(image)
    if base <= 0:
        return 0, 0
    best, best_score = (0, 0), base
    for oy in ys:
        if oy:
            s = score(_shift_image(image, 0, oy))
            if s < best_score:
                best, best_score = (0, oy), s
    oy = best[1]
    for ox in xs:
        if ox:
            s = score(_shift_image(image, ox, oy))
            if s < best_score:
                best, best_score = (ox, oy), s
    # Not worth moving for a gain this small (and an image without edges stays put).
    return best if best_score < base * (1 - _PHASE_MIN_GAIN) else (0, 0)


def _shape_phase_score(bank: ShapeBank, edge_amount: float, slots: np.ndarray, image: Image.Image, res: _Resampled):
    """Shape mode's offset score: the summed squared error of each sampled banner's best match.

    Matching against the whole bank for every offset would cost as much as the build
    itself, so the unshifted image picks a shortlist first: the _PHASE_SHORTLIST best
    banners for each sampled slot, pooled. A shift under one banner changes which of
    these fits best, but rarely brings in a banner from outside them."""
    cand = bank.patches
    cols, rows = res.cols, res.rows
    src0 = res.slot_patches(slots)
    k = min(_PHASE_SHORTLIST, len(cand))
    cand_sq_all = np.einsum("nd,nd->n", cand, cand)
    if _native is not None and hasattr(_native, "nearest_pruned_f32"):
        keep = np.unique(_nearest_banners(_bank_index(bank), src0, k)[0])
    else:
        pool = []
        for lo in range(0, len(src0), 512):
            d = cand_sq_all[None, :] - 2.0 * (src0[lo:lo + 512] @ cand.T)
            pool.append(np.argpartition(d, k - 1, axis=1)[:, :k].reshape(-1))
        keep = np.unique(np.concatenate(pool))
    cand = np.ascontiguousarray(cand[keep])
    cand_sq = cand_sq_all[keep]
    cand_T = np.ascontiguousarray(cand.T)

    def score(img: Image.Image) -> float:
        src = src0 if img is image else _Resampled(img, cols, rows, edge_amount, res.transform).slot_patches(slots)
        total = 0.0
        for lo in range(0, len(src), 512):
            s = src[lo:lo + 512]
            d = cand_sq[None, :] - 2.0 * (s @ cand_T)
            total += float(d.min(axis=1).sum() + np.einsum("nd,nd->n", s, s).sum())
        return total
    return score


def _flat_phase_score(cols: int, rows: int, edge_amount: float):
    """Flat modes' offset score: one color per banner can't show detail inside a banner,
    so the less of the image's variation falls within banners (rather than between
    them), the better. Summed squared distance of every pixel from its banner's mean,
    on a 4 x 8 sampling of each banner (plenty to tell the offsets apart)."""
    pw, ph = 4, 8
    edge_amount = max(0.0, min(1.0, edge_amount))

    def score(img: Image.Image) -> float:
        total = 0.0
        band = max(1, 16384 // max(1, cols))
        for r0 in range(0, rows, band):
            r1 = min(rows, r0 + band)
            sub = img.crop((0, round(r0 * img.height / rows), img.width, round(r1 * img.height / rows)))
            size = (cols * pw, (r1 - r0) * ph)
            p = np.asarray(sub.resize(size, _COLOR_FILTER), dtype=np.float32)
            if edge_amount:
                p = p * (1 - edge_amount) + np.asarray(sub.resize(size, _EDGE_FILTER), dtype=np.float32) * edge_amount
            p = p.reshape(r1 - r0, ph, cols, pw, 3)
            total += float(((p - p.mean(axis=(1, 3), keepdims=True)) ** 2).sum())
        return total
    return score


_phase_cache: OrderedDict[tuple, tuple[int, int]] = OrderedDict()
_phase_cache_lock = threading.Lock()


def _grid_phase(
    image: Image.Image, cols: int, rows: int, edge_amount: float, shape_bank: ShapeBank | None,
    cancelled: Callable[[], bool] | None = None, res: _Resampled | None = None,
) -> tuple[int, int]:
    """The (ox, oy) pixel shift that lines the slot grid up best with the image (see
    _best_phase), cached: the web UI asks again for every preview, and settings like
    the wood or pattern layers don't change it."""
    key = (
        hashlib.blake2b(np.ascontiguousarray(image).data, digest_size=16).digest(), image.size,
        cols, rows, round(edge_amount, 4), None if shape_bank is None else (id(shape_bank.patches), len(shape_bank.entries)),
    )
    with _phase_cache_lock:
        if key in _phase_cache:
            _phase_cache.move_to_end(key)
            return _phase_cache[key]
    if shape_bank is not None:
        res = res or _Resampled(image, cols, rows, edge_amount)
        slots = _edge_slots(res)
        score = _shape_phase_score(shape_bank, edge_amount, slots, image, res) if len(slots) else None
    else:
        score = _flat_phase_score(cols, rows, edge_amount)
    if score and cancelled is not None:
        inner = score

        def score(img):
            _check(cancelled)
            return inner(img)
    phase = _best_phase(image, cols, rows, score) if score else (0, 0)
    with _phase_cache_lock:
        _phase_cache[key] = phase
        while len(_phase_cache) > 64:
            _phase_cache.popitem(last=False)
    return phase


def _nearest_indices(
    pixels: np.ndarray, palette_matrix: np.ndarray, chunk: int = 4000, *, with_dist: bool = False
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Nearest-color palette index for each row in `pixels` (N,3)."""
    out = np.empty(pixels.shape[0], dtype=np.int64)
    best_dist = np.empty(pixels.shape[0], dtype=np.float64) if with_dist else None
    pal_sq = np.sum(palette_matrix ** 2, axis=1)  # (P,)
    for start in range(0, pixels.shape[0], chunk):
        block = pixels[start:start + chunk]
        # squared distance via |a|^2 + |b|^2 - 2 a.b
        px_sq = np.sum(block ** 2, axis=1)[:, None]
        cross = block @ palette_matrix.T
        dist_sq = px_sq + pal_sq[None, :] - 2.0 * cross
        idx = np.argmin(dist_sq, axis=1)
        out[start:start + chunk] = idx
        if with_dist:
            best_dist[start:start + chunk] = np.take_along_axis(dist_sq, idx[:, None], axis=1)[:, 0]
    return (out, best_dist) if with_dist else out


def _nearest_k(pixels: np.ndarray, palette_matrix: np.ndarray, k: int, chunk: int = 2000) -> np.ndarray:
    """(N, k) indices of the k nearest palette colors to each pixel (unordered)."""
    k = min(k, len(palette_matrix))
    out = np.empty((len(pixels), k), dtype=np.int64)
    pal_sq = np.sum(palette_matrix ** 2, axis=1)
    pal_T = palette_matrix.T
    for start in range(0, len(pixels), chunk):
        block = pixels[start:start + chunk]
        d = pal_sq[None, :] - 2.0 * (block @ pal_T)
        if _native is not None:
            _native.top_k_min_f64(np.ascontiguousarray(d, dtype=np.float64), len(block), len(palette_matrix), k, out[start:start + chunk])
        else:
            out[start:start + chunk] = np.argpartition(d, k - 1, axis=1)[:, :k]
    return out


def _dither_indices(
    pixels: np.ndarray, width: int, height: int, palette_matrix: np.ndarray, strength: float = 1.0,
    layering: "_AverageLayers | None" = None,
):
    """Floyd-Steinberg error diffusion against an arbitrary-size palette.

    `strength` (0..1) scales how much quantization error gets passed to
    neighboring pixels -- 1.0 is textbook Floyd-Steinberg (smoothest
    perceived color blending, noisiest), 0.0 propagates no error at all
    (identical to flat nearest-color matching). This is what "color
    fidelity" in the UI controls: more dithering trades a flatter, more
    banded look for colors that average out closer to the original over a
    region, at the cost of visible speckle texture.

    With `layering`, each pick also gets its extra pattern layers before its
    error is passed on, and the result is (indices, per-slot (start, layers)
    picks); without it, just the indices.
    """
    work = np.ascontiguousarray(pixels.reshape(height, width, 3), dtype=np.float64).copy()
    if layering is None and _native is not None:
        out = np.empty((height, width), dtype=np.int64)
        pal = np.ascontiguousarray(palette_matrix, dtype=np.float64)
        pal_sq = np.ascontiguousarray(np.sum(pal ** 2, axis=1), dtype=np.float64)
        _native.dither_flat(work, width, height, pal, pal_sq, len(pal), float(strength), out)
        return out
    if layering is not None and _native is not None and layering._pal_base_c is not None and layering._alphas_c.shape[1] == 800:
        S = width * height
        max_rounds = max(0, layering.max_layers - 1)
        out = np.empty((height, width), dtype=np.int64)
        out_k = np.empty((S, max(1, max_rounds)), dtype=np.int32)
        out_c = np.empty((S, max(1, max_rounds)), dtype=np.int32)
        out_len = np.empty(S, dtype=np.int32)
        out_tiles = np.empty((S, TILE_H, TILE_W, 3), dtype=np.uint8)
        out_rgb = np.empty((S, 3), dtype=np.uint8)
        pal = np.ascontiguousarray(palette_matrix, dtype=np.float64)
        _native.dither_layered(
            work, width, height, pal, len(pal),
            layering._pal_base_c, layering._pal_pat_k, layering._pal_pat_c,
            layering._alphas_c, layering._coverage_c, layering._dye_c, layering._allowed_u8,
            800, len(layering.names), layering.max_layers, float(strength), _AVG_LAYER_MIN_GAIN,
            out, out_k, out_c, out_len, out_tiles, out_rgb,
        )
        picks = []
        flat_out = out.reshape(-1)
        for s in range(S):
            start_idx = int(flat_out[s])
            n_add = int(out_len[s])
            layers_added = [(int(out_k[s, r]), int(out_c[s, r])) for r in range(n_add)]
            picks.append((start_idx, layers_added))
            if n_add > 0:
                base = layering.palette[start_idx]
                layers = base.layers + [(layering.names[k], layering.dyes[c]) for k, c in layers_added]
                key = (base.base_color, tuple(layers))
                if key not in layering._made:
                    e = PaletteEntry(
                        rgb=(int(out_rgb[s, 0]), int(out_rgb[s, 1]), int(out_rgb[s, 2])),
                        base_color=base.base_color,
                        pattern=layers[0][0],
                        pattern_color=layers[0][1],
                        more_layers=tuple(layers[1:]),
                    )
                    layering._made[key] = (e, out_tiles[s])
        return out, picks
    out = np.empty((height, width), dtype=np.int64)
    picks = [None] * (width * height)
    for y in range(height):
        row_dir = range(width) if y % 2 == 0 else range(width - 1, -1, -1)
        for x in row_dir:
            old = work[y, x]
            idx = _nearest_indices(old[None, :], palette_matrix)[0]
            out[y, x] = idx
            if layering is None:
                err = (old - palette_matrix[idx]) * strength
            else:
                pick = layering.refine(old[None, :], np.array([[idx]]))[0]
                picks[y * width + x] = pick
                err = (old - layering.average(*pick)) * strength
            step = 1 if y % 2 == 0 else -1
            nx = x + step
            if 0 <= nx < width:
                work[y, nx] += err * (7 / 16)
            if y + 1 < height:
                if 0 <= x - step < width:
                    work[y + 1, x - step] += err * (3 / 16)
                work[y + 1, x] += err * (5 / 16)
                if 0 <= nx < width:
                    work[y + 1, nx] += err * (1 / 16)
    return out if layering is None else (out, picks)


# Resampling filters blended to make the color/edge priority slider.
# Empirically, checked against real logo/text images:
#   - BOX is a true area average per target cell -- the most faithful
#     representation of each region's actual average color, at the cost of
#     softening edges/text slightly.
#   - NEAREST point-samples one source pixel per cell -- no blending at all,
#     so edges and thin strokes stay maximally crisp, at the cost of some
#     aliasing and not representing the true regional average color.
#   - LANCZOS (a reasonable-sounding single default) was tried and rejected:
#     its sharpening/ringing behavior, once hard-quantized to a tiny
#     palette, shows up as visible speckle noise around edges -- worse than
#     both options above for this use case, not a middle ground. So the
#     slider cross-fades BOX and NEAREST pixel arrays directly rather than
#     picking a third named filter for in-between values.
_COLOR_FILTER = Image.BOX
_EDGE_FILTER = Image.NEAREST


def _resize_blended(image: Image.Image, size: tuple[int, int], edge_amount: float) -> np.ndarray:
    edge_amount = max(0.0, min(1.0, edge_amount))
    color_arr = np.asarray(image.resize(size, _COLOR_FILTER), dtype=np.float64)
    if edge_amount == 0:
        return color_arr
    edge_arr = np.asarray(image.resize(size, _EDGE_FILTER), dtype=np.float64)
    if edge_amount == 1:
        return edge_arr
    return color_arr * (1 - edge_amount) + edge_arr * edge_amount


_LUMA = np.array([0.2126, 0.7152, 0.0722])


def _scale_to_palette(pixels: np.ndarray, palette_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Tone-map `pixels` (N,3) onto a palette instead of snapping to the nearest color.

    The palette is ordered dark -> light, the image's own brightness range
    (1st..99th percentile, so a few outliers don't squash it) is stretched over
    that ordering, and each pixel takes the palette color at its position.
    A dim photo therefore still uses every selected color. Returns
    (target_colors, flat_indices): the interpolated ramp color each pixel is
    aiming for (what dithering diffuses error against) and the palette index
    it lands on without dithering.
    """
    k = len(palette_matrix)
    order = np.argsort(palette_matrix @ _LUMA, kind="stable")
    ramp = palette_matrix[order]
    luma = pixels @ _LUMA
    lo, hi = np.percentile(luma, [1, 99])
    t = np.clip((luma - lo) / (hi - lo), 0.0, 1.0) if hi - lo > 1.0 else np.full(len(luma), 0.5)
    flat_idx = order[np.minimum((t * k).astype(int), k - 1)]
    if k == 1:
        return np.repeat(ramp[:1], len(pixels), axis=0), flat_idx
    pos = t * (k - 1)
    i0 = np.minimum(pos.astype(int), k - 2)
    frac = (pos - i0)[:, None]
    return ramp[i0] * (1 - frac) + ramp[i0 + 1] * frac, flat_idx


def image_to_slot_grid(
    image: Image.Image,
    blocks_tall: int,
    palette: list[PaletteEntry],
    *,
    dither_strength: float = 0.0,
    edge_amount: float = 0.0,
    blocks_wide: int | None = None,
    shape_bank: ShapeBank | None = None,
    auto_crop: bool = False,
    auto_align: bool = False,
    crop_offset: tuple[float, float] = (0.5, 0.5),
    crop_rect: tuple[float, float, float, float] | None = None,
    color_map: str = "nearest",
    wood_faces: dict[str, np.ndarray] | None = None,
    max_layers: int = 1,
    pattern_alpha: dict[str, np.ndarray] | None = None,
    dyes: tuple[str, ...] | None = None,
    max_block_cols: int | None = None,
    cancelled: Callable[[], bool] | None = None,
    perceptual: bool = False,
    auto_color: bool = False,
) -> SlotGrid:
    """`color_map` ("nearest" or "scale", flat palettes only): "nearest" snaps each
    pixel to the closest palette color; "scale" stretches the image's brightness
    range across the palette ordered dark to light (see _scale_to_palette).

    `mean_error` is the same measure in every mode (see wall_error): how far the
    finished banners, patterns and all, are from the image, pixel by pixel.
    Patterned banners from a flat palette ("color" mode) need `pattern_alpha`
    (palette.pattern_alphas) to be drawn for it; without it they count as their
    average color.

    `auto_crop` trims thin frames/padding around the image; `auto_align`
    center-crops it to a whole number of source pixels per banner cell (see
    _auto_crop), so edge slots aren't polluted by border slivers or
    fractional-pixel resampling. They're independent.

    If `shape_bank` is given, `palette` is ignored and each slot instead gets
    the banner whose rendered appearance best matches that slot's patch of
    the source image (see _shape_grid). Dithering doesn't apply there.
    `max_layers` (1..MAX_LAYERS) lets a banner stack that many pattern layers
    where the extra layers bring it closer to the image: in shape mode closer
    pixel by pixel (following edges), and with a patterned flat palette
    (closest-average mode, which also needs `pattern_alpha`) closer in average color.

    `dyes` limits every banner, stacked layers included, to those dye colors
    (None: all 16). The palette or shape bank is filtered to match.

    `max_block_cols` raises GridTooWide if the grid would be wider (auto-crop sizes the
    grid after trimming, so a caller's own estimate can come out a little low).

    `perceptual` compares colors the way the eye does more than plain RGB distance does:
    a wrong tint counts for more than a wrong brightness (see _perceptual_space), so light
    neutrals stay neutral instead of turning pink or tan. It applies to Shape-Matched mode
    (pattern layers included) and to picking each banner's color in the flat modes, but
    not to closest-average's extra layers or "scale" color mapping.

    `auto_color` white-balances the image and stretches its levels first (see
    _auto_color), so what was white in front of the camera can use white banners.

    `cancelled`, if given, is asked now and then during the slow parts; once it says
    True, the work stops by raising Cancelled.

    `wood_faces` (wood name -> shelf_face) turns on mixed wood: each block gets
    whichever of those woods best matches the image where its frame shows
    (see _pick_woods), recorded in `grid.woods`.
    """
    # A user-drawn crop (left, top, right, bottom as 0..1 fractions) is applied
    # first, so the grid's aspect ratio follows the cropped region.
    full_w, full_h = image.size
    origin = (0, 0)
    if crop_rect is not None:
        l, t, r, b = crop_rect
        x0, y0 = int(round(l * full_w)), int(round(t * full_h))
        x1, y1 = int(round(r * full_w)), int(round(b * full_h))
        x0, y0 = max(0, min(x0, full_w - 1)), max(0, min(y0, full_h - 1))
        x1, y1 = max(x0 + 1, min(x1, full_w)), max(y0 + 1, min(y1, full_h))
        image = image.crop((x0, y0, x1, y1))
        origin = (x0, y0)
    block_cols, block_rows = compute_block_grid_size(image, blocks_tall, blocks_wide)
    slot_cols = block_cols * SLOTS_PER_BLOCK_WIDTH
    rgb_image = image if image.mode == "RGB" else image.convert("RGB")
    box = (origin[0], origin[1], origin[0] + rgb_image.size[0], origin[1] + rgb_image.size[1])
    crop_slack = (0.0, 0.0)
    trim = auto_crop and crop_rect is None
    if trim and blocks_wide is None:
        # Trim first and size the grid to what's left, so the shelves stay square: sized
        # before trimming, a frame cut off the top and bottom stretched them sideways.
        rgb_image, inner, _ = _auto_crop(rgb_image, slot_cols, block_rows, trim=True, align=False)
        origin = (origin[0] + inner[0], origin[1] + inner[1])
        box = (origin[0], origin[1], origin[0] + rgb_image.size[0], origin[1] + rgb_image.size[1])
        block_cols, block_rows = compute_block_grid_size(rgb_image, blocks_tall, blocks_wide)
        slot_cols = block_cols * SLOTS_PER_BLOCK_WIDTH
        trim = False
    if max_block_cols is not None and block_cols > max_block_cols:
        raise GridTooWide(block_cols)
    size_aspect = rgb_image.size[0] / rgb_image.size[1]
    if trim or auto_align:
        rgb_image, inner, slack = _auto_crop(
            rgb_image, slot_cols, block_rows, trim=trim, align=auto_align, offset=crop_offset,
        )
        box = (origin[0] + inner[0], origin[1] + inner[1], origin[0] + inner[2], origin[1] + inner[3])
        crop_slack = (slack[0] / full_w, slack[1] / full_h)
    if auto_color:
        rgb_image = _auto_color(rgb_image)
    space = _PERCEPTUAL if perceptual else None
    if dyes is not None and shape_bank is not None:
        shape_bank = restrict_bank(shape_bank, dyes)
    if shape_bank is not None and perceptual:
        shape_bank = _perceptual_bank(shape_bank)
    # Shape mode's resampled image, shared by the grid alignment and the matching.
    res = _Resampled(rgb_image, slot_cols, block_rows, edge_amount, space) if shape_bank is not None else None
    if auto_align:
        # Slide the grid a fraction of a banner to where the image's edges fit it best.
        ox, oy = _grid_phase(rgb_image, slot_cols, block_rows, edge_amount, shape_bank, cancelled, res)
        if ox or oy:
            rgb_image = _shift_image(rgb_image, ox, oy)
            res = _Resampled(rgb_image, slot_cols, block_rows, edge_amount, space) if shape_bank is not None else None
            box = (box[0] + ox, box[1] + oy, box[2] + ox, box[3] + oy)
    grid_box = (box[0] / full_w, box[1] / full_h, box[2] / full_w, box[3] / full_h)
    box = (max(0, box[0]), max(0, box[1]), min(full_w, box[2]), min(full_h, box[3]))
    crop_box = None
    if box != (0, 0, full_w, full_h):
        crop_box = (box[0] / full_w, box[1] / full_h, box[2] / full_w, box[3] / full_h)

    allowed = np.array([dyes is None or n in dyes for n in DYE_COLORS])
    if shape_bank is not None:
        grid = _shape_grid(
            res, shape_bank, block_cols, block_rows, slot_cols, max_layers, allowed, cancelled,
        )
        grid.crop_box, grid.crop_slack, grid.grid_box, grid.size_aspect = crop_box, crop_slack, grid_box, size_aspect
        grid.mean_error = wall_error(grid.shape_tiles, rgb_image)
        if wood_faces:
            grid.woods = _pick_woods(rgb_image, block_cols, block_rows, wood_faces)
        return grid

    _check(cancelled)
    if dyes is not None:
        palette = restrict_palette(palette, dyes)
    if not palette:
        raise ValueError("no banners left to use: pick at least one dye color")
    pixels = _resize_blended(rgb_image, (slot_cols, block_rows), edge_amount).reshape(-1, 3)

    palette_matrix = palette_rgb_matrix(palette)
    dither_strength = max(0.0, min(1.0, dither_strength))
    layering = None
    if max_layers > 1 and pattern_alpha and any(e.layers for e in palette):
        layering = _AverageLayers(palette, pattern_alpha, max_layers, allowed)

    if space is not None and color_map != "scale" and layering is None:
        # Matching and dithering are sums of squared color differences: in the perceptual
        # space they're simply done on transformed colors (the indices mean the same).
        pixels, palette_matrix = pixels @ space.T, palette_matrix @ space.T
    if color_map == "scale":
        pixels, flat_idx = _scale_to_palette(pixels, palette_matrix)
        starts = None
    elif layering is not None and dither_strength == 0 and _native is not None:
        m = min(_LAYER_STARTS, len(palette_matrix))
        flat_idx = np.empty(len(pixels), dtype=np.int64)
        starts = np.empty((len(pixels), m), dtype=np.int64)
        _native.nearest_and_topk_rgb(
            np.ascontiguousarray(pixels, dtype=np.float64),
            np.ascontiguousarray(palette_matrix, dtype=np.float64),
            len(pixels), len(palette_matrix), m,
            flat_idx, starts,
        )
    elif _native is not None and color_map != "scale":
        flat_idx = np.empty(len(pixels), dtype=np.int64)
        _native.nearest_and_topk_rgb(
            np.ascontiguousarray(pixels, dtype=np.float64),
            np.ascontiguousarray(palette_matrix, dtype=np.float64),
            len(pixels), len(palette_matrix), 1,
            flat_idx, None,
        )
        starts = None
    else:
        flat_idx = _nearest_indices(pixels, palette_matrix)
        starts = None

    if dither_strength > 0:
        result = _dither_indices(pixels, slot_cols, block_rows, palette_matrix, strength=dither_strength,
                                 layering=layering)
        idx_grid, picks = result if layering is not None else (result, None)
    else:
        idx_grid = flat_idx.reshape(block_rows, slot_cols)
        picks = None
        if layering is not None:
            if starts is None:
                starts = _nearest_k(pixels, palette_matrix, _LAYER_STARTS)
            picks = layering.refine(pixels, starts)

    if picks is None:
        entries = [[palette[i] for i in row] for row in idx_grid]
        used = sorted(set(idx_grid.reshape(-1).tolist()))
        tile_of = {i: _flat_palette_tile(palette[i], pattern_alpha) for i in used}
        tiles = np.stack([np.stack([tile_of[i] for i in row]) for row in idx_grid.tolist()])
    else:
        made = [layering.entry(start, added) for start, added in picks]
        entries = [[made[r * slot_cols + c][0] for c in range(slot_cols)] for r in range(block_rows)]
        tiles = np.stack([np.stack([made[r * slot_cols + c][1] for c in range(slot_cols)]) for r in range(block_rows)])
    return SlotGrid(
        block_rows=block_rows, block_cols=block_cols, entries=entries, mean_error=wall_error(tiles, rgb_image),
        crop_box=crop_box, crop_slack=crop_slack, grid_box=grid_box, size_aspect=size_aspect,
        woods=_pick_woods(rgb_image, block_cols, block_rows, wood_faces) if wood_faces else None,
    )


def _flat_palette_tile(entry: PaletteEntry, pattern_alpha: dict[str, np.ndarray] | None) -> np.ndarray:
    if entry.layers and pattern_alpha and all(p in pattern_alpha for p, _ in entry.layers):
        return flat_tile(entry, pattern_alpha)
    return np.broadcast_to(np.array(entry.rgb, dtype=np.uint8), (TILE_H, TILE_W, 3))


def wall_error(tiles: np.ndarray, rgb_image: Image.Image) -> float:
    """How far the finished banners are from the image: RMS color distance (0..441) per pixel,
    comparing each banner's front (tiles: (rows, slot_cols, TILE_H, TILE_W, 3), drawn the way
    the shape bank draws them) with the area-averaged image at the same resolution. The same
    measure for every mode and setting, so their numbers can be compared."""
    rows, cols = tiles.shape[:2]
    target_img = rgb_image.resize((cols * TILE_W, rows * TILE_H), _COLOR_FILTER)
    if _native is not None:
        target_u8 = np.ascontiguousarray(target_img, dtype=np.uint8)
        tiles_u8 = np.ascontiguousarray(tiles, dtype=np.uint8)
        return _native.wall_error_u8(target_u8, tiles_u8, rows, cols, TILE_H, TILE_W)
    target = np.asarray(target_img, dtype=np.float64)
    wall = tiles.transpose(0, 2, 1, 3, 4).reshape(target.shape).astype(np.float64)
    return float(np.sqrt(((target - wall) ** 2).sum(axis=2).mean()))


# An extra pattern layer is kept only if it cuts that banner's squared error by at least this
# fraction and by at least _LAYER_MIN_GAIN per pixel (so near-invisible layers that only cost
# dye and loom steps are skipped).
_LAYER_MIN_RATIO = 0.03
_LAYER_MIN_GAIN = 16.0
# Layers are stacked onto each slot's few best single-layer banners, not just the best one:
# the best start for a stacked banner often isn't the best banner on its own.
_LAYER_STARTS = 6


def _stack_layers(
    target: np.ndarray, current: np.ndarray, alphas: np.ndarray, budget: np.ndarray, used: np.ndarray,
    allowed: np.ndarray | None = None, dye: np.ndarray | None = None,
) -> tuple[np.ndarray, list[list[tuple[int, int]]]]:
    """Greedily stack up to `extra` pattern layers on each banner.

    `target`, `current`: (S, px, 3) source patches and the banners chosen so far;
    `alphas`: (K, px) coverage of each pattern at tile resolution. Each round tries
    every pattern in every dye on top of each banner, in closed form: for a layer
    of coverage a and color p, the new banner is C + a (p - C), so its squared
    error against T expands into sums of a, a^2 against R = T - C and C, which are
    a few matrix products for all K x 16 options at once. `budget` (S,) caps the
    layers added to each banner. `used` (S, K) marks the patterns already on each
    banner: a pattern is never stacked twice, since a later copy covers exactly the
    same pixels and makes the earlier one pointless (and at this reduced resolution
    a repeat can look like a small gain that isn't real). `allowed` (16,) limits the
    dyes a layer may use (None: all). Returns (new banners,
    added (pattern index, dye index) layers per slot)."""
    dye = np.array(list(DYE_COLORS.values()), dtype=np.float64) if dye is None else np.asarray(dye, dtype=np.float64)
    if _native is not None:
        N, px, _ = target.shape
        K = alphas.shape[0]
        max_rounds = int(budget.max(initial=0)) if N else 0
        current_c = np.ascontiguousarray(current, dtype=np.float64).copy()
        if max_rounds <= 0 or N == 0:
            return current_c, [[] for _ in range(N)]
        target_c = np.ascontiguousarray(target, dtype=np.float64)
        alphas_c = np.ascontiguousarray(alphas, dtype=np.float64)
        dye_c = np.ascontiguousarray(dye, dtype=np.float64)
        dye_sq = np.ascontiguousarray((dye_c ** 2).sum(axis=1), dtype=np.float64)
        a_sum2 = np.ascontiguousarray((alphas_c ** 2).sum(axis=1), dtype=np.float64)
        budget_c = np.ascontiguousarray(budget, dtype=np.int64)
        used_c = np.ascontiguousarray(used, dtype=np.uint8)
        allowed_c = np.ones(16, dtype=np.uint8) if allowed is None else np.ascontiguousarray(allowed, dtype=np.uint8)
        out_k = np.empty((N, max_rounds), dtype=np.int32)
        out_c = np.empty((N, max_rounds), dtype=np.int32)
        out_len = np.empty(N, dtype=np.int32)
        _native.stack_layers(
            target_c, current_c, alphas_c, dye_c, dye_sq, a_sum2,
            budget_c, used_c, allowed_c,
            N, px, K, max_rounds, _LAYER_MIN_RATIO, _LAYER_MIN_GAIN,
            out_k, out_c, out_len,
        )
        added = [[(int(out_k[i, r]), int(out_c[i, r])) for r in range(out_len[i])] for i in range(N)]
        return current_c, added
    dye_sq = (dye ** 2).sum(axis=1)
    a_sum2 = (alphas ** 2).sum(axis=1)
    alphas2 = alphas ** 2
    C = current.astype(np.float64)
    added: list[list[tuple[int, int]]] = [[] for _ in range(len(C))]
    px = C.shape[1]
    # A layer can't remove more error than there is, so banners already this close are done.
    active = np.flatnonzero(((target - C) ** 2).sum(axis=(1, 2)) > _LAYER_MIN_GAIN * px)
    for round_ in range(int(budget.max(initial=0))):
        active = active[budget[active] > round_]
        if not len(active):
            break
        Ca, T = C[active], target[active]
        n = len(active)
        R = T - Ca
        err = (R ** 2).sum(axis=(1, 2))
        # per-channel sums over pixels as plain matrix products (much faster than einsum)
        aR = (R.transpose(0, 2, 1).reshape(n * 3, px) @ alphas.T).reshape(n, 3, -1)      # (n, 3, K)
        a2C = (Ca.transpose(0, 2, 1).reshape(n * 3, px) @ alphas2.T).reshape(n, 3, -1)   # (n, 3, K)
        aRC = (R * Ca).sum(axis=2) @ alphas.T                                          # (n, K)
        a2CC = (Ca ** 2).sum(axis=2) @ alphas2.T                                       # (n, K)
        new = (err[:, None, None]
               - 2 * (np.einsum("nzk,cz->nkc", aR, dye) - aRC[:, :, None])
               + dye_sq[None, None, :] * a_sum2[None, :, None]
               - 2 * np.einsum("nzk,cz->nkc", a2C, dye) + a2CC[:, :, None])        # (n, K, 16)
        new[used[active]] = np.inf
        if allowed is not None:
            new[:, :, ~allowed] = np.inf
        flat = new.reshape(n, -1)
        best = flat.argmin(axis=1)
        gain = err - flat[np.arange(len(active)), best]
        keep = (gain > _LAYER_MIN_RATIO * err) & (gain > _LAYER_MIN_GAIN * px)
        k, c = np.divmod(best[keep], 16)
        rows = active[keep]
        a = alphas[k][:, :, None]
        C[rows] = C[rows] * (1 - a) + dye[c][:, None, :] * a
        used[rows, k] = True
        for r, kk, cc in zip(rows, k, c):
            added[r].append((int(kk), int(cc)))
        active = rows
    return C, added


# Closest average: an extra layer must move the banner's average color at least this far
# (0..441) toward the image, so layers that change nothing visible aren't added.
_AVG_LAYER_MIN_GAIN = 1.5


class _AverageLayers:
    """Closest-average mode's extra pattern layers: stacked to bring each banner's
    *average* color closer to its target (where shape-matched mode follows edges).

    For a banner C (its front, per pixel) and a layer of coverage a in dye p, the new
    average is mean(C) - mean(a C) + p mean(a), so every pattern x dye option for
    every banner is a couple of matrix products per round. Only averages are needed,
    so this works on the full-resolution banner front and is exact. A pattern is
    never stacked twice on one banner (the later copy would just hide the earlier)."""

    def __init__(self, palette: list[PaletteEntry], pattern_alpha: dict[str, np.ndarray], max_layers: int,
                 allowed: np.ndarray | None = None):
        self.palette, self.pattern_alpha = palette, pattern_alpha
        self.allowed = np.ones(len(DYE_COLORS), dtype=bool) if allowed is None else allowed  # (16,) dyes a layer may use
        self.max_layers = min(max_layers, MAX_LAYERS)
        self.names = list(pattern_alpha)
        self.index = {n: i for i, n in enumerate(self.names)}
        self.alphas = np.stack([pattern_alpha[n].reshape(-1) for n in self.names])   # (K, px) full resolution
        self.coverage = self.alphas.mean(axis=1)              # (K,)
        self.dyes = list(DYE_COLORS)
        self.dye = np.array(list(DYE_COLORS.values()), dtype=np.float64)
        self._tiles: dict[int, np.ndarray] = {}
        self._made: dict[tuple, tuple[PaletteEntry, np.ndarray]] = {}
        self._palette_rgb = np.array([e.rgb for e in palette], dtype=np.float64)
        self._entry_budget = np.array([max(0, self.max_layers - len(e.layers)) for e in palette], dtype=np.int64)
        self._alphas_c = np.ascontiguousarray(self.alphas, dtype=np.float64)
        self._coverage_c = np.ascontiguousarray(self.coverage, dtype=np.float64)
        self._dye_c = np.ascontiguousarray(self.dye, dtype=np.float64)
        self._allowed_u8 = np.ascontiguousarray(self.allowed, dtype=np.uint8)
        dye_idx = {n: i for i, n in enumerate(self.dyes)}
        if all(len(e.layers) <= 1 for e in palette):
            self._pal_base_c = np.array([dye_idx[e.base_color] for e in palette], dtype=np.int32)
            self._pal_pat_k = np.array([self.index[e.pattern] if e.pattern is not None else -1 for e in palette], dtype=np.int32)
            self._pal_pat_c = np.array([dye_idx[e.pattern_color] if e.pattern_color is not None else 0 for e in palette], dtype=np.int32)
        else:
            self._pal_base_c = self._pal_pat_k = self._pal_pat_c = None

    def _tile(self, i: int) -> np.ndarray:
        if i not in self._tiles:
            entry = self.palette[i]
            if entry.layers:
                self._tiles[i] = flat_face(entry, self.pattern_alpha).reshape(-1, 3)
            else:
                self._tiles[i] = np.broadcast_to(np.array(entry.rgb, dtype=np.float64), (self.alphas.shape[1], 3))
        return self._tiles[i]  # (px, 3) full-resolution front

    def refine(self, targets: np.ndarray, starts: np.ndarray, chunk: int = 1500) -> list[tuple[int, list]]:
        """targets (S, 3); starts (S, M) palette indices to try stacking on. Returns per slot
        (chosen start, [(pattern index, dye index), ...] layers added)."""
        S, M = starts.shape
        # Banners already within the minimum gain of their target can't take a layer worth
        # adding: settle those right away (closest start, no layers) and only stack on the rest.
        start_rgb = self._palette_rgb[starts]  # (S, M, 3)
        start_d = np.sqrt(((start_rgb - targets[:, None, :]) ** 2).sum(axis=2))
        closest = start_d.argmin(axis=1)
        result = [(int(starts[s, closest[s]]), []) for s in range(S)]
        todo = np.flatnonzero(start_d[np.arange(S), closest] >= _AVG_LAYER_MIN_GAIN)
        if not len(todo):
            return result
        if _native is not None:
            targets_todo = np.ascontiguousarray(targets[todo], dtype=np.float64)
            starts_todo = starts[todo]
            uniq, inv = np.unique(starts_todo, return_inverse=True)
            base_tiles = np.ascontiguousarray(np.stack([self._tile(int(i)) for i in uniq]), dtype=np.float64)
            start_budget = np.ascontiguousarray(self._entry_budget[uniq], dtype=np.int64)
            max_rounds = int(start_budget.max(initial=0))
            if max_rounds > 0:
                start_used = np.zeros((len(uniq), len(self.names)), dtype=np.uint8)
                for u_idx, pal_idx in enumerate(uniq):
                    for pat, _ in self.palette[int(pal_idx)].layers:
                        start_used[u_idx, self.index[pat]] = 1
                starts_u = np.ascontiguousarray(inv.reshape(len(todo), M), dtype=np.int64)
                out_m = np.empty(len(todo), dtype=np.int64)
                out_k = np.empty((len(todo), max_rounds), dtype=np.int32)
                out_c = np.empty((len(todo), max_rounds), dtype=np.int32)
                out_len = np.empty(len(todo), dtype=np.int32)
                can_tile = (self._alphas_c.shape[1] == 800)
                out_tiles = np.empty((len(todo), TILE_H, TILE_W, 3), dtype=np.uint8) if can_tile else None
                out_rgb = np.empty((len(todo), 3), dtype=np.uint8) if can_tile else None
                _native.average_layers_refine(
                    targets_todo, starts_u, base_tiles, start_budget, start_used,
                    self._alphas_c, self._coverage_c, self._dye_c, self._allowed_u8,
                    len(todo), M, self._alphas_c.shape[1], len(self.names), max_rounds, _AVG_LAYER_MIN_GAIN,
                    out_m, out_k, out_c, out_len,
                    out_tiles, out_rgb,
                )
                for i, s in enumerate(todo):
                    m_pick = int(out_m[i])
                    n_add = int(out_len[i])
                    start_idx = int(starts_todo[i, m_pick])
                    layers_added = [(int(out_k[i, r]), int(out_c[i, r])) for r in range(n_add)]
                    result[s] = (start_idx, layers_added)
                    if can_tile and n_add > 0:
                        base = self.palette[start_idx]
                        layers = base.layers + [(self.names[k], self.dyes[c]) for k, c in layers_added]
                        key = (base.base_color, tuple(layers))
                        if key not in self._made:
                            e = PaletteEntry(
                                rgb=(int(out_rgb[i, 0]), int(out_rgb[i, 1]), int(out_rgb[i, 2])),
                                base_color=base.base_color,
                                pattern=layers[0][0],
                                pattern_color=layers[0][1],
                                more_layers=tuple(layers[1:]),
                            )
                            self._made[key] = (e, out_tiles[i])
            return result
        targets, starts = targets[todo], starts[todo]
        S = len(todo)
        flat_starts = starts.reshape(-1)
        target = np.repeat(targets.astype(np.float64), M, axis=0)
        budget = self.max_layers - np.array([len(self.palette[i].layers) for i in flat_starts])
        C = np.stack([self._tile(i) for i in flat_starts])    # (V, px, 3)
        avg = C.mean(axis=1)
        used = np.zeros((len(C), len(self.names)), dtype=bool)
        for v, i in enumerate(flat_starts):
            for pat, _ in self.palette[i].layers:
                used[v, self.index[pat]] = True
        added: list[list[tuple[int, int]]] = [[] for _ in range(len(C))]
        px = C.shape[1]
        active = np.arange(len(C))
        for round_ in range(int(budget.max(initial=0))):
            active = active[budget[active] > round_]
            kept = []
            for lo in range(0, len(active), chunk):
                idx = active[lo:lo + chunk]
                n = len(idx)
                aC = (C[idx].transpose(0, 2, 1).reshape(n * 3, px) @ self.alphas.T).reshape(n, 3, -1) / px
                new = (avg[idx][:, None, None, :] - aC.transpose(0, 2, 1)[:, :, None, :]
                       + self.coverage[None, :, None, None] * self.dye[None, None, :, :])   # (n, K, 16, 3)
                dist = np.sqrt(((new - target[idx][:, None, None, :]) ** 2).sum(axis=3))
                dist[used[idx]] = np.inf
                dist[:, :, ~self.allowed] = np.inf
                dist = dist.reshape(n, -1)
                best = dist.argmin(axis=1)
                cur = np.sqrt(((avg[idx] - target[idx]) ** 2).sum(axis=1))
                ok = cur - dist[np.arange(n), best] >= _AVG_LAYER_MIN_GAIN
                for v, b in zip(idx[ok], best[ok]):
                    k, c = divmod(int(b), 16)
                    a = self.alphas[k][:, None]
                    C[v] = C[v] * (1 - a) + self.dye[c] * a
                    avg[v] = C[v].mean(axis=0)
                    used[v, k] = True
                    added[v].append((k, c))
                kept.append(idx[ok])
            active = np.concatenate(kept) if kept else active[:0]
            if not len(active):
                break
        final = np.sqrt(((avg - target) ** 2).sum(axis=1)).reshape(S, M)
        pick = final.argmin(axis=1)
        for j, s in enumerate(todo):
            result[s] = (int(starts[j, pick[j]]), added[j * M + pick[j]])
        return result

    def entry(self, start: int, added: list) -> tuple[PaletteEntry, np.ndarray]:
        """The palette entry (with its extra layers) and its tile for a refine() pick."""
        base = self.palette[start]
        if not added:
            return base, _flat_palette_tile(base, self.pattern_alpha)
        layers = base.layers + [(self.names[k], self.dyes[c]) for k, c in added]
        key = (base.base_color, tuple(layers))
        if key not in self._made:
            e = PaletteEntry(rgb=(0, 0, 0), base_color=base.base_color, pattern=layers[0][0],
                             pattern_color=layers[0][1], more_layers=tuple(layers[1:]))
            tile = flat_tile(e, self.pattern_alpha)
            rgb = tuple(int(v) for v in tile.reshape(-1, 3).mean(axis=0).round())
            self._made[key] = (PaletteEntry(**{**e.__dict__, "rgb": rgb}), tile)
        return self._made[key]

    def average(self, start: int, added: list) -> np.ndarray:
        return np.asarray(self.entry(start, added)[0].rgb, dtype=np.float64)


# Stacked banners shape mode has made, with their tiles: previews of the same image ask for
# the same ones again and again, and compositing them is slow next to looking them up.
_stacked_cache: OrderedDict[tuple, tuple[PaletteEntry, np.ndarray]] = OrderedDict()
_stacked_cache_lock = threading.Lock()
_STACKED_CACHE_SIZE = 50000  # ~30 MB


def _stacked_banner(base_color: str, layers: tuple, pattern_alpha: dict) -> tuple[PaletteEntry, np.ndarray]:
    key = (id(pattern_alpha), base_color, layers)
    with _stacked_cache_lock:
        hit = _stacked_cache.get(key)
        if hit is not None:
            _stacked_cache.move_to_end(key)
            return hit
    entry = PaletteEntry(
        rgb=(0, 0, 0), base_color=base_color,
        pattern=layers[0][0], pattern_color=layers[0][1], more_layers=layers[1:],
    )
    tile = flat_tile(entry, pattern_alpha)
    rgb = tuple(int(v) for v in tile.reshape(-1, 3).mean(axis=0).round())
    made = (PaletteEntry(**{**entry.__dict__, "rgb": rgb}), tile)
    with _stacked_cache_lock:
        _stacked_cache[key] = made
        while len(_stacked_cache) > _STACKED_CACHE_SIZE:
            _stacked_cache.popitem(last=False)
    return made


_bank_sums_cache: OrderedDict[tuple, tuple[np.ndarray, np.ndarray]] = OrderedDict()
_bank_sums_lock = threading.Lock()


def _bank_layer_sums(cand: np.ndarray, alphas: np.ndarray) -> np.ndarray:
    """(N, K, 8) float32: for each bank banner C (cand: (N, px*3)) and pattern coverage a
    (alphas: (K, px)), sum a*C (per channel), sum a*|C|^2, sum a^2*C, sum a^2*|C|^2 -- the
    banner's own part of the first layer round's sums (see stack_best_start). Kept for the
    last few banks: about 14 MB for the full one."""
    key = (id(cand), cand.shape, hashlib.blake2b(np.ascontiguousarray(alphas).data, digest_size=8).digest())
    with _bank_sums_lock:
        hit = _bank_sums_cache.get(key)
        if hit is not None and hit[0] is cand:
            _bank_sums_cache.move_to_end(key)
            return hit[1]
    n, K = len(cand), len(alphas)
    C = cand.reshape(n, -1, 3).astype(np.float64)
    a = alphas.astype(np.float64)
    a2 = a ** 2
    CC = (C ** 2).sum(axis=2)                                         # (n, px)
    Ct = C.transpose(0, 2, 1)                                         # (n, 3, px)
    out = np.empty((n, K, 8), dtype=np.float32)
    out[:, :, 0:3] = (Ct @ a.T).transpose(0, 2, 1)
    out[:, :, 3] = CC @ a.T
    out[:, :, 4:7] = (Ct @ a2.T).transpose(0, 2, 1)
    out[:, :, 7] = CC @ a2.T
    with _bank_sums_lock:
        _bank_sums_cache[key] = (cand, out)  # holding cand keeps its id from being reused
        while len(_bank_sums_cache) > 4:
            _bank_sums_cache.popitem(last=False)
    return out


def _best_stacks(
    src: np.ndarray, cand: np.ndarray, starts: np.ndarray, start_layers: np.ndarray, start_used: np.ndarray,
    layer_alphas: np.ndarray, max_layers: int, allowed: np.ndarray | None, dye_colors: np.ndarray | None = None,
) -> tuple[np.ndarray, list[list[tuple[int, int]]]]:
    """Shape mode's layer stacking: for each slot (src: (n, D) patches), stack layers onto
    each of its banners `starts` ((n, m) bank indices) with _stack_layers and keep the one
    that ends closest. Returns (which start, (n,); the layers added to it, per slot)."""
    n, m = starts.shape
    px = PATCH_H * PATCH_W
    if dye_colors is None:
        dye_colors = np.array(list(DYE_COLORS.values()), dtype=np.float64)
    if _native is not None and hasattr(_native, "stack_best_start"):
        K = len(layer_alphas)
        pick = np.empty(n, dtype=np.int64)
        out_k = np.empty((n, max_layers), dtype=np.int32)
        out_c = np.empty((n, max_layers), dtype=np.int32)
        out_len = np.empty(n, dtype=np.int32)
        out_err = np.empty(n, dtype=np.float64)
        _native.stack_best_start(
            np.ascontiguousarray(src, dtype=np.float32), np.ascontiguousarray(cand, dtype=np.float32), starts,
            np.ascontiguousarray(start_layers, dtype=np.int64), np.ascontiguousarray(start_used, dtype=np.uint8),
            np.ascontiguousarray(layer_alphas, dtype=np.float64),
            np.ascontiguousarray(dye_colors, dtype=np.float64),
            np.ones(16, dtype=np.uint8) if allowed is None else np.ascontiguousarray(allowed, dtype=np.uint8),
            n, len(cand), px, K, m, max_layers, max_layers, _LAYER_MIN_RATIO, _LAYER_MIN_GAIN,
            pick, out_k, out_c, out_len, out_err, _bank_layer_sums(cand, layer_alphas),
        )
        return pick, [list(zip(out_k[i, :out_len[i]].tolist(), out_c[i, :out_len[i]].tolist())) for i in range(n)]
    target = np.repeat(src.reshape(n, -1, 3), m, axis=0)
    budget = max_layers - start_layers[starts.reshape(-1)]  # a plain start can take a full stack
    used = start_used[starts.reshape(-1)].copy()
    final, added = _stack_layers(target, cand[starts.reshape(-1)].reshape(len(target), -1, 3),
                                 layer_alphas, budget, used, allowed, dye_colors)
    pick = ((target - final) ** 2).sum(axis=(1, 2)).reshape(n, m).argmin(axis=1)
    return pick, [added[i * m + pick[i]] for i in range(n)]


# The exact pruned banner search (_native.nearest_pruned_f32) describes every banner by
# this many principal components of the bank; see the C kernel for how they bound distances.
_PRUNE_DIMS = 16
_bank_index_lock = threading.Lock()


@dataclass
class _BankIndex:
    patches: np.ndarray   # (N, D) float32, bank order
    mu: np.ndarray        # (D,) float64
    basis: np.ndarray     # (_PRUNE_DIMS, D) float64, orthonormal rows
    proj: np.ndarray      # (N, _PRUNE_DIMS) float32, sorted by component 0
    r4: np.ndarray        # (N,) float32: length beyond the first 4 components, sorted
    r16: np.ndarray       # (N,) float32: beyond all of them, sorted
    order: np.ndarray     # (N,) int64: sorted position -> bank index


def _bank_index(bank: ShapeBank) -> _BankIndex:
    """Built once per bank (and kept on it): a few hundred ms for the full bank."""
    index = bank.__dict__.get("_prune_index")
    if index is not None:
        return index
    with _bank_index_lock:
        index = bank.__dict__.get("_prune_index")
        if index is None:
            patches = np.ascontiguousarray(bank.patches, dtype=np.float32)
            x = patches.astype(np.float64)
            mu = x.mean(axis=0)
            x -= mu
            _, vecs = np.linalg.eigh(x.T @ x)
            basis = np.ascontiguousarray(vecs[:, ::-1][:, :_PRUNE_DIMS].T)
            proj = x @ basis.T
            n2 = np.einsum("nd,nd->n", x, x)
            r4 = np.sqrt(np.maximum(n2 - (proj[:, :4] ** 2).sum(axis=1), 0.0))
            r16 = np.sqrt(np.maximum(n2 - (proj ** 2).sum(axis=1), 0.0))
            order = np.argsort(proj[:, 0], kind="stable").astype(np.int64)
            index = _BankIndex(
                patches=patches, mu=mu, basis=basis,
                proj=np.ascontiguousarray(proj[order], dtype=np.float32),
                r4=np.ascontiguousarray(r4[order], dtype=np.float32),
                r16=np.ascontiguousarray(r16[order], dtype=np.float32), order=order,
            )
            bank.__dict__["_prune_index"] = index
    return index


def _nearest_banners(index: _BankIndex, src: np.ndarray, m: int) -> tuple[np.ndarray, np.ndarray]:
    """The m banners nearest each source patch (src: (S, D) float32), nearest first, and
    their squared distances: exactly what argmin / argpartition over the full distance
    matrix gives (ties to the lower index), without computing most of it."""
    src = np.ascontiguousarray(src, dtype=np.float32)
    S, D = src.shape
    N = len(index.patches)
    out_idx = np.empty((S, m), dtype=np.int64)
    out_val = np.empty((S, m), dtype=np.float64)
    _native.nearest_pruned_f32(
        src, S, index.patches, N, D, index.mu, index.basis, index.proj, index.r4, index.r16,
        index.order, m, out_idx, out_val,
    )
    return out_idx, out_val


def _shape_grid(
    res: _Resampled, bank: ShapeBank, block_cols: int, block_rows: int, slot_cols: int,
    max_layers: int = 1, allowed: np.ndarray | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> SlotGrid:
    """Match each slot's patch of the source image to the banner that looks most like it.

    The source is resampled to PATCH_W x PATCH_H pixels per slot and compared,
    pixel by pixel, to every candidate banner's rendered front face, so a
    banner whose pattern edge lines up with an edge in the image (a half-split
    on a letter boundary, a stripe along a line) beats one that merely
    averages to the right color.
    """
    cand, tiles = bank.patches, bank.tiles
    cand_sq = np.einsum("nd,nd->n", cand, cand)

    extra = max(0, min(max_layers, MAX_LAYERS) - 1) if bank.pattern_alpha else 0
    if extra:
        layer_names = list(bank.pattern_alpha)
        layer_alphas = np.stack([
            bank.pattern_alpha[n].reshape(TILE_H, 2, TILE_W, 2).mean(axis=(1, 3)).reshape(-1) for n in layer_names
        ])
        dye_names = list(DYE_COLORS)
        dye_colors = np.array(list(DYE_COLORS.values()), dtype=np.float64)
        if res.transform is not None:
            dye_colors = dye_colors @ res.transform.T
        start_layers = np.array([len(e.layers) for e in bank.entries], dtype=np.int64)
        layer_index = {n: i for i, n in enumerate(layer_names)}
        start_used = np.zeros((len(bank.entries), len(layer_names)), dtype=bool)
        for i, e in enumerate(bank.entries):
            for pat, _ in e.layers:
                start_used[i, layer_index[pat]] = True
        max_layers = min(max_layers, MAX_LAYERS)
    entries: list[list[PaletteEntry]] = []
    tile_rows: list[np.ndarray] = []

    idx_grid = np.empty((block_rows, slot_cols), dtype=np.int64)
    m_starts = min(_LAYER_STARTS, len(cand)) if extra else 1
    index = _bank_index(bank) if _native is not None and hasattr(_native, "nearest_pruned_f32") else None
    # Rows are matched a band at a time: the exact pruned search (_nearest_banners) a few
    # thousand slots per call, the matrix product one row at a time (that keeps its
    # slots x candidates distance matrix small even for big builds).
    band_rows = max(1, 4096 // slot_cols) if index is not None else 1
    cand_T = np.ascontiguousarray(cand.T) if index is None else None
    for r in range(block_rows):
        _check(cancelled)
        if r % band_rows == 0:
            r1 = min(block_rows, r + band_rows)
            band_src = res.rows_patches(r, r1)
            if index is not None:
                band_topk, band_vals = _nearest_banners(index, band_src, m_starts)
        off = (r % band_rows) * slot_cols
        src = band_src[off:off + slot_cols]
        if index is not None:
            row_topk = band_topk[off:off + slot_cols]           # nearest first
            best, best_val = row_topk[:, 0], band_vals[off:off + slot_cols, 0]
        else:
            d = np.einsum("nd,nd->n", src, src)[:, None] + cand_sq[None, :] - 2.0 * (src @ cand_T)
            best = d.argmin(axis=1)
            best_val = d[np.arange(slot_cols), best]
            row_topk = np.argpartition(d, m_starts - 1, axis=1)[:, :m_starts] if extra else None
        idx_grid[r] = best
        row_entries = [bank.entries[i] for i in best]
        row_tiles = tiles[best].copy()
        if extra:
            # banners already this close can't gain a layer worth its dye (see _stack_layers)
            todo = best_val > _LAYER_MIN_GAIN * PATCH_H * PATCH_W
            slots = np.flatnonzero(todo)
            if len(slots):
                starts = np.ascontiguousarray(row_topk[slots])  # (n, m) candidate indices
                pick, added = _best_stacks(
                    src[slots], cand, starts, start_layers, start_used, layer_alphas, max_layers, allowed, dye_colors,
                )
                made = [i for i in range(len(slots)) if added[i]]
                stacks = []
                for i in made:
                    base = bank.entries[starts[i, pick[i]]]
                    all_layers = base.layers + [(layer_names[k], dye_names[c]) for k, c in added[i]]
                    stacks.append(_stacked_banner(base.base_color, tuple(all_layers), bank.pattern_alpha))
                if made:
                    # The search works at tile resolution; keep a stack only if the real banner
                    # (composited at full resolution) beats the plain best match by a real margin.
                    ss = slots[made]
                    real_tiles = np.stack([t for _, t in stacks])
                    real_tiles = real_tiles.reshape(len(ss), -1, 3).astype(np.float32)
                    if res.transform is not None:
                        real_tiles = real_tiles @ res.transform.T.astype(np.float32)
                    real = ((src[ss] - real_tiles.reshape(len(ss), -1)) ** 2).sum(axis=1)
                    for j in np.flatnonzero(real < best_val[ss] - _LAYER_MIN_GAIN * PATCH_H * PATCH_W):
                        row_entries[ss[j]], row_tiles[ss[j]] = stacks[j]
        entries.append(row_entries)
        tile_rows.append(row_tiles)
    return SlotGrid(
        block_rows=block_rows, block_cols=block_cols, entries=entries,
        mean_error=0.0, shape_tiles=np.stack(tile_rows),  # measured by image_to_slot_grid
    )


def attach_banner_tiles(grid: SlotGrid, textures: BannerTextures) -> None:
    """Flat-palette modes: give the preview real banner renders (cloth shading +
    pattern) instead of one flat color per slot. Shape-mode grids already have them."""
    if grid.shape_tiles is not None:
        return
    cache: dict[PaletteEntry, np.ndarray] = {}
    out = np.empty((grid.block_rows, grid.block_cols * SLOTS_PER_BLOCK_WIDTH, TILE_H, TILE_W, 3), dtype=np.uint8)
    for r, row in enumerate(grid.entries):
        for c, e in enumerate(row):
            tile = cache.get(e)
            if tile is None:
                tile = cache[e] = render_entry_tile(textures, e)
            out[r, c] = tile
    grid.shape_tiles = out


# Preview geometry, in pixels at 3 px per model unit (a block face is 16 units,
# so 48 px). Taken from the shelf block model (template_shelf_body /
# template_shelf_unconnected: 4-unit top rail, 8-unit recessed back panel,
# 4-unit bottom rail) and from measuring banners on shelves in game: each banner
# shows about 3.5 x 6.5 units, hung just under the top of the panel, ~5 units apart.
# At this scale a banner is exactly one TILE_W x TILE_H tile.
UNIT_PX = 3
BLOCK_PX = 16 * UNIT_PX
_BANNER_TOP = 13
_BANNER_LEFTS = (4, 19, 34)


def shelf_faces(textures: BannerTextures | None, woods) -> dict[str, np.ndarray]:
    """shelf_face for each wood, from the client jar when there is one."""
    return {w: shelf_face(textures.shelf_texture(w) if textures else None, w) for w in woods}


def shelf_face(texture: Image.Image | None, wood: str) -> np.ndarray:
    """(16, 16, 3) uint8 front face of an unconnected shelf block.

    From the real `<wood>_shelf.png` texture when given (same UV regions the
    block model uses); otherwise a flat stand-in in the wood's average color
    with a darker recessed panel."""
    if texture is not None:
        tex = np.asarray(texture.convert("RGB"), dtype=np.uint8)
        return np.concatenate([tex[0:4, 0:16], tex[24:32, 16:32], tex[12:16, 0:16]])
    wood_rgb = np.array(WOOD_COLORS.get(wood, WOOD_COLORS["oak"]), dtype=np.float64)
    face = np.empty((16, 16, 3))
    face[:] = wood_rgb
    face[4:12] = wood_rgb * 0.55
    return face.round().astype(np.uint8)


def _wood_visibility() -> np.ndarray:
    """(16, 16): how much of each unit of a shelf's face stays visible (not
    covered by a banner), from the same layout render_preview draws."""
    covered = np.zeros((BLOCK_PX, BLOCK_PX))
    for left in _BANNER_LEFTS:
        covered[_BANNER_TOP:_BANNER_TOP + TILE_H, left:left + TILE_W] = 1
    return 1 - covered.reshape(16, UNIT_PX, 16, UNIT_PX).mean(axis=(1, 3))


def _pick_woods(
    rgb_image: Image.Image, block_cols: int, block_rows: int, faces: dict[str, np.ndarray],
) -> list[list[str]]:
    """Per block, the wood whose visible frame is closest in average color to
    the image under that frame. Banners are chosen independently and cover the
    same spots on every shelf, so only the frame area is compared."""
    vis = _wood_visibility()
    weight = vis / vis.sum()
    src = np.asarray(rgb_image.resize((block_cols * 16, block_rows * 16), Image.BOX), dtype=np.float64)
    src_mean = np.einsum("rycxz,yx->rcz", src.reshape(block_rows, 16, block_cols, 16, 3), weight)
    names = list(faces)
    wood_mean = np.array([np.einsum("yxz,yx->z", faces[n].astype(np.float64), weight) for n in names])
    dist = ((src_mean[:, :, None, :] - wood_mean[None, None, :, :]) ** 2).sum(axis=3)
    best = dist.argmin(axis=2)
    return [[names[i] for i in row] for row in best]


def render_preview(
    grid: SlotGrid, *, wood: str = "oak", faces: dict[str, np.ndarray] | None = None,
    max_side: int | None = None, max_pixels: int | None = None,
) -> Image.Image:
    """Preview of the finished wall: shelf blocks (BLOCK_PX square each) with
    their three banners hanging in them, laid out the way they look in game.

    Every block uses `wood`, or its own wood for mixed builds (grid.woods).
    `faces` maps wood name -> (16, 16, 3) front face (see shelf_face); woods
    missing from it get the flat stand-in. Banners are real renders when the
    grid has tiles (shape mode, or after attach_banner_tiles), otherwise flat
    colors. `max_side` and `max_pixels` shrink very large previews to fit."""
    rows, cols = grid.block_rows, grid.block_cols
    woods = grid.woods or [[wood] * cols for _ in range(rows)]
    names = sorted({w for row in woods for w in row})
    lookup = {n: i for i, n in enumerate(names)}
    faces = faces or {}
    stack = np.stack([
        np.repeat(np.repeat(faces[n] if n in faces else shelf_face(None, n), UNIT_PX, axis=0), UNIT_PX, axis=1)
        for n in names
    ])
    idx = np.array([[lookup[w] for w in row] for row in woods])
    blocks = np.ascontiguousarray(stack[idx].transpose(0, 2, 1, 3, 4))  # (rows, BLOCK_PX, cols, BLOCK_PX, 3)
    if grid.shape_tiles is not None:
        tiles = grid.shape_tiles
    else:
        rgb = np.array([[e.rgb for e in row] for row in grid.entries], dtype=np.uint8)
        tiles = np.broadcast_to(rgb[:, :, None, None, :], (*rgb.shape[:2], TILE_H, TILE_W, 3))
    for slot, left in enumerate(_BANNER_LEFTS):
        blocks[:, _BANNER_TOP:_BANNER_TOP + TILE_H, :, left:left + TILE_W] = \
            tiles[:, slot::SLOTS_PER_BLOCK_WIDTH].transpose(0, 2, 1, 3, 4)
    canvas = blocks.reshape(rows * BLOCK_PX, cols * BLOCK_PX, 3)
    img = Image.fromarray(canvas)
    ratio = 1.0
    if max_side and max(img.size) > max_side:
        ratio = max_side / max(img.size)
    if max_pixels and img.width * img.height * ratio * ratio > max_pixels:
        ratio = (max_pixels / (img.width * img.height)) ** 0.5
    if ratio < 1:
        img = img.resize((max(1, round(img.width * ratio)), max(1, round(img.height * ratio))), Image.BOX)
    return img
