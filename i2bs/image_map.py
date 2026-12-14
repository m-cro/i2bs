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

from dataclasses import dataclass

import numpy as np
from PIL import Image

from .assets import BannerTextures
from .colors import WOOD_COLORS
from .palette import PATCH_H, PATCH_W, TILE_H, TILE_W, PaletteEntry, ShapeBank, palette_rgb_matrix, render_entry_tile

SLOTS_PER_BLOCK_WIDTH = 3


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
    # against the 16 plain dye colors -- try "detailed" mode or --dither.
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
        t, b, l, r = _trim_frame(np.asarray(image, dtype=np.float64))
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


def _dither_indices(
    pixels: np.ndarray, width: int, height: int, palette_matrix: np.ndarray, strength: float = 1.0
) -> np.ndarray:
    """Floyd-Steinberg error diffusion against an arbitrary-size palette.

    `strength` (0..1) scales how much quantization error gets passed to
    neighboring pixels -- 1.0 is textbook Floyd-Steinberg (smoothest
    perceived color blending, noisiest), 0.0 propagates no error at all
    (identical to flat nearest-color matching). This is what "color
    fidelity" in the UI controls: more dithering trades a flatter, more
    banded look for colors that average out closer to the original over a
    region, at the cost of visible speckle texture.
    """
    work = pixels.reshape(height, width, 3).astype(np.float64).copy()
    out = np.empty((height, width), dtype=np.int64)
    for y in range(height):
        row_dir = range(width) if y % 2 == 0 else range(width - 1, -1, -1)
        for x in row_dir:
            old = work[y, x]
            idx = _nearest_indices(old[None, :], palette_matrix)[0]
            out[y, x] = idx
            err = (old - palette_matrix[idx]) * strength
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
    return out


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
    plain_fills: bool = False,
    color_map: str = "nearest",
    wood_faces: dict[str, np.ndarray] | None = None,
) -> SlotGrid:
    """`color_map` ("nearest" or "scale", flat palettes only): "nearest" snaps each
    pixel to the closest palette color; "scale" stretches the image's brightness
    range across the palette ordered dark to light (see _scale_to_palette), and
    `mean_error` then measures distance to that scaled target, not to the
    original pixels.

    `auto_crop` trims thin frames/padding around the image; `auto_align`
    center-crops it to a whole number of source pixels per banner cell (see
    _auto_crop), so edge slots aren't polluted by border slivers or
    fractional-pixel resampling. They're independent.

    If `shape_bank` is given, `palette` is ignored and each slot instead gets
    the banner whose rendered appearance best matches that slot's patch of
    the source image (see _shape_grid). Dithering doesn't apply there.
    `plain_fills` (shape mode only) gives regions without edges one steady
    color from quiet banners (plain dyes / thin borders) instead of stripes.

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
    rgb_image = image.convert("RGB")
    box = (origin[0], origin[1], origin[0] + rgb_image.size[0], origin[1] + rgb_image.size[1])
    crop_slack = (0.0, 0.0)
    if auto_crop or auto_align:
        rgb_image, inner, slack = _auto_crop(
            rgb_image, slot_cols, block_rows, trim=auto_crop and crop_rect is None, align=auto_align,
            offset=crop_offset,
        )
        box = (origin[0] + inner[0], origin[1] + inner[1], origin[0] + inner[2], origin[1] + inner[3])
        crop_slack = (slack[0] / full_w, slack[1] / full_h)
    crop_box = None
    if box != (0, 0, full_w, full_h):
        crop_box = (box[0] / full_w, box[1] / full_h, box[2] / full_w, box[3] / full_h)

    if shape_bank is not None:
        grid = _shape_grid(
            rgb_image, shape_bank, block_cols, block_rows, slot_cols, edge_amount, plain_fills,
        )
        grid.crop_box, grid.crop_slack = crop_box, crop_slack
        if wood_faces:
            grid.woods = _pick_woods(rgb_image, block_cols, block_rows, wood_faces)
        return grid

    pixels = _resize_blended(rgb_image, (slot_cols, block_rows), edge_amount).reshape(-1, 3)

    palette_matrix = palette_rgb_matrix(palette)
    if color_map == "scale":
        pixels, flat_idx = _scale_to_palette(pixels, palette_matrix)
        flat_dist_sq = np.sum((pixels - palette_matrix[flat_idx]) ** 2, axis=1)
    else:
        flat_idx, flat_dist_sq = _nearest_indices(pixels, palette_matrix, with_dist=True)
    mean_error = float(np.sqrt(np.mean(flat_dist_sq)))

    dither_strength = max(0.0, min(1.0, dither_strength))
    if dither_strength > 0:
        idx_grid = _dither_indices(pixels, slot_cols, block_rows, palette_matrix, strength=dither_strength)
    else:
        idx_grid = flat_idx.reshape(block_rows, slot_cols)

    entries = [[palette[i] for i in row] for row in idx_grid]
    return SlotGrid(
        block_rows=block_rows, block_cols=block_cols, entries=entries, mean_error=mean_error,
        crop_box=crop_box, crop_slack=crop_slack,
        woods=_pick_woods(rgb_image, block_cols, block_rows, wood_faces) if wood_faces else None,
    )


# A slot is "flat" (a fill, not an edge) when its source patch deviates from
# its own mean by less than this RMS (0..255 scale) at full smoothing; the
# threshold scales up with the smoothing amount. Text strokes, logo borders
# and anything else with real contrast sit far above it (tens of levels), while
# gradients and JPEG/resampling noise sit below.
_FLAT_STD_MAX = 14.0
# Flat neighbors are blended together only if their mean colors are within
# this distance (0..441), so a fill never bleeds across a color boundary.
_FLAT_MERGE_DIST = 28.0
_SMOOTH_RADIUS = 2  # slots; flat-region averaging window is (2r+1)^2


def _smooth_fills(big: np.ndarray, block_rows: int, slot_cols: int, amount: float):
    """Flatten edge-free slots while leaving edge slots untouched.

    Returns (new `big`, flat_mask[block_rows, slot_cols]). Each flat slot's
    patch is replaced with a constant: the mean color of nearby flat slots
    that are close in color (a bilateral filter at slot granularity), so a
    gradient or noisy fill collapses to one steady color rather than a
    different near-miss banner per slot. Edge slots keep full per-pixel
    detail so text and outlines are matched exactly.
    """
    ph, pw = PATCH_H, PATCH_W
    patches = big.reshape(block_rows, ph, slot_cols, pw, 3).transpose(0, 2, 1, 3, 4)  # (R,C,ph,pw,3)
    mean = patches.mean(axis=(2, 3))                                                  # (R,C,3)
    std = np.sqrt(((patches - mean[:, :, None, None, :]) ** 2).mean(axis=(2, 3, 4)))  # (R,C)
    flat = std < _FLAT_STD_MAX * amount

    # An edge in a neighboring slot can leak a sliver into this one's patch
    # edge without raising its std much; require the 4-neighbors' std to be
    # low too before smoothing, so the slot next to a stroke stays exact.
    calm_nb = np.pad(flat, 1, constant_values=True)
    flat &= calm_nb[:-2, 1:-1] & calm_nb[2:, 1:-1] & calm_nb[1:-1, :-2] & calm_nb[1:-1, 2:]

    r = _SMOOTH_RADIUS
    pad_mean = np.pad(mean, ((r, r), (r, r), (0, 0)), mode="edge")
    pad_flat = np.pad(flat, r, constant_values=False)
    acc = np.zeros_like(mean)
    cnt = np.zeros(mean.shape[:2])
    for dy in range(2 * r + 1):
        for dx in range(2 * r + 1):
            nm = pad_mean[dy:dy + block_rows, dx:dx + slot_cols]
            nf = pad_flat[dy:dy + block_rows, dx:dx + slot_cols]
            ok = nf & (np.sqrt(((nm - mean) ** 2).sum(axis=2)) < _FLAT_MERGE_DIST * (0.5 + amount))
            acc += nm * ok[..., None]
            cnt += ok
    smooth = np.where(flat[..., None], acc / np.maximum(cnt, 1)[..., None], mean)

    out = patches.copy()
    out[flat] = smooth[flat][:, None, None, :]
    out = out.transpose(0, 2, 1, 3, 4).reshape(block_rows * ph, slot_cols * pw, 3)
    return out.astype(big.dtype, copy=False), flat


# Edge-vs-fill strictness for clean fills: a slot is a fill when its patch
# deviates from its own mean by less than _FLAT_STD_MAX * this (see _smooth_fills).
_FILL_STRENGTH = 0.4


def _shape_grid(
    rgb_image: Image.Image, bank: ShapeBank, block_cols: int, block_rows: int, slot_cols: int,
    edge_amount: float, plain_fills: bool = False,
) -> SlotGrid:
    """Match each slot's patch of the source image to the banner that looks most like it.

    The source is resampled to PATCH_W x PATCH_H pixels per slot and compared,
    pixel by pixel, to every candidate banner's rendered front face, so a
    banner whose pattern edge lines up with an edge in the image (a half-split
    on a letter boundary, a stripe along a line) beats one that merely
    averages to the right color.
    """
    size = (slot_cols * PATCH_W, block_rows * PATCH_H)
    big = _resize_blended(rgb_image, size, edge_amount).astype(np.float32)
    cand, tiles = bank.patches, bank.tiles
    cand_sq = np.einsum("nd,nd->n", cand, cand)

    flat_mask = None
    if plain_fills:
        if edge_amount > 0:
            # Priority (edge sampling) is for text and outlines; fills should
            # keep their true area-averaged color. Classify and flatten fills
            # on the color-sampled image, then keep the edge-sampled pixels
            # only for the slots that turned out to be edges.
            color = _resize_blended(rgb_image, size, 0.0).astype(np.float32)
            smoothed, flat_mask = _smooth_fills(color, block_rows, slot_cols, _FILL_STRENGTH)
            flat_px = np.repeat(np.repeat(flat_mask, PATCH_H, axis=0), PATCH_W, axis=1)[..., None]
            big = np.where(flat_px, smoothed, big)
        else:
            big, flat_mask = _smooth_fills(big, block_rows, slot_cols, _FILL_STRENGTH)
        cand_mean = cand.reshape(len(cand), -1, 3).mean(axis=1)
        quiet = np.array([e.pattern in (None, "border") for e in bank.entries])

    # One band of slots (a single row) at a time keeps the (slots x candidates)
    # distance matrix small even for big builds.
    idx_grid = np.empty((block_rows, slot_cols), dtype=np.int64)
    total_sq = 0.0
    arange = np.arange(slot_cols)
    for r in range(block_rows):
        band = big[r * PATCH_H:(r + 1) * PATCH_H]
        src = band.reshape(PATCH_H, slot_cols, PATCH_W, 3).transpose(1, 0, 2, 3).reshape(slot_cols, -1)
        d = np.einsum("nd,nd->n", src, src)[:, None] + cand_sq[None, :] - 2.0 * (src @ cand.T)
        best = d.argmin(axis=1)
        if flat_mask is not None and flat_mask[r].any():
            f = np.flatnonzero(flat_mask[r])
            # Fill slot: only quiet banners (plain dyes and thin-border banners, whose
            # middle stays flat) -- stripes/gradients/etc. cross the whole banner and
            # read as lines. Pick the true closest average color among them.
            target = src[f].reshape(len(f), -1, 3).mean(axis=1)
            dm = np.sqrt(((target[:, None, :] - cand_mean[None, :, :]) ** 2).sum(axis=2))
            best[f] = np.where(quiet[None, :], dm, np.inf).argmin(axis=1)
            d[f, best[f]] = np.einsum("nd,nd->n", src[f], src[f]) + cand_sq[best[f]] \
                - 2.0 * np.einsum("nd,nd->n", src[f], cand[best[f]])
        idx_grid[r] = best
        total_sq += float(np.clip(d[arange, best], 0, None).sum())
    mean_error = float(np.sqrt(total_sq / (block_rows * slot_cols * PATCH_H * PATCH_W)))

    entries = [[bank.entries[i] for i in row] for row in idx_grid]
    return SlotGrid(
        block_rows=block_rows, block_cols=block_cols, entries=entries,
        mean_error=mean_error, shape_tiles=tiles[idx_grid],
    )


def attach_banner_tiles(grid: SlotGrid, textures: BannerTextures) -> None:
    """Flat-palette modes: give the preview real banner renders (cloth shading +
    pattern) instead of one flat color per slot. Shape-mode grids already have them."""
    if grid.shape_tiles is not None:
        return
    cache: dict[PaletteEntry, np.ndarray] = {}
    rows = []
    for row in grid.entries:
        for e in row:
            if e not in cache:
                cache[e] = render_entry_tile(textures, e)
        rows.append([cache[e] for e in row])
    grid.shape_tiles = np.array(rows, dtype=np.uint8)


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
    max_side: int | None = None,
) -> Image.Image:
    """Preview of the finished wall: shelf blocks (BLOCK_PX square each) with
    their three banners hanging in them, laid out the way they look in game.

    Every block uses `wood`, or its own wood for mixed builds (grid.woods).
    `faces` maps wood name -> (16, 16, 3) front face (see shelf_face); woods
    missing from it get the flat stand-in. Banners are real renders when the
    grid has tiles (shape mode, or after attach_banner_tiles), otherwise flat
    colors. `max_side` shrinks very large previews to fit."""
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
    if max_side and max(img.size) > max_side:
        ratio = max_side / max(img.size)
        img = img.resize((max(1, round(img.width * ratio)), max(1, round(img.height * ratio))), Image.BOX)
    return img
