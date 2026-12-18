"""Auto-align's grid offset: the banner grid slides a fraction of a banner to where the
image's edges line up with it."""

from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from i2bs import image_map
from i2bs.image_map import _grid_phase, _shift_image, image_to_slot_grid
from i2bs.palette import PATCH_H, PATCH_W, build_all_palette


def _edge_image(edge_y=50, w=60, h=80):
    """White above `edge_y`, black below: with 4 banner rows of 20 px the edge sits
    halfway down the third row."""
    arr = np.zeros((h, w, 3), np.uint8)
    arr[:edge_y] = 255
    return Image.fromarray(arr)


def test_shift_repeats_the_edge():
    arr = np.arange(4 * 5 * 3, dtype=np.uint8).reshape(4, 5, 3)
    out = np.asarray(_shift_image(Image.fromarray(arr), 2, -1))
    assert out.shape == arr.shape
    assert (out[1:, :3] == arr[:3, 2:]).all()   # moved left 2, down 1
    assert (out[0, :3] == arr[0, 2:]).all()     # the top row repeats
    assert (out[1:, 3:] == arr[:3, 4:5]).all()  # the right column repeats


def test_flat_grid_moves_an_edge_onto_a_row_boundary():
    img = _edge_image()
    palette = build_all_palette()
    plain = image_to_slot_grid(img, 4, palette, blocks_wide=2, auto_align=False)
    aligned = image_to_slot_grid(img, 4, palette, blocks_wide=2, auto_align=True)
    assert aligned.mean_error < plain.mean_error / 2
    rows = [{e.rgb for e in row} for row in aligned.entries]
    assert all(len(r) == 1 for r in rows)       # every row one color: no banner straddles the edge
    assert rows[0] == rows[1] == rows[2] != rows[3]
    assert aligned.crop_box is not None and aligned.crop_box[3] < 1  # the window moved up the image


def test_no_edges_no_shift():
    img = Image.new("RGB", (60, 40), (120, 80, 200))
    grid = image_to_slot_grid(img, 2, build_all_palette(), blocks_wide=2, auto_align=True)
    assert grid.crop_box is None


def test_shape_bank_offset_puts_the_edge_between_banners():
    flat = lambda v: np.full(PATCH_H * PATCH_W * 3, v, np.float32)
    bank = SimpleNamespace(patches=np.stack([flat(0), flat(255)]), entries=[None, None])
    ox, oy = _grid_phase(_edge_image(), 6, 4, 0.0, bank)
    assert (ox, oy) == (0, -10)  # half a banner down: the edge lands on a row boundary


def test_offset_is_cached(monkeypatch):
    img = _edge_image(edge_y=45)
    first = _grid_phase(img, 6, 4, 0.0, None)
    monkeypatch.setattr(image_map, "_best_phase", lambda *a: (_ for _ in ()).throw(AssertionError("not cached")))
    assert _grid_phase(img.copy(), 6, 4, 0.0, None) == first


def test_grid_box_follows_the_shift_past_the_image_edge():
    img = _edge_image()
    grid = image_to_slot_grid(img, 4, build_all_palette(), blocks_wide=2, auto_align=True)
    # moved half a banner down: the grid starts above the image, crop_box stays inside it
    assert grid.grid_box[1] < 0 and grid.grid_box[3] < 1
    assert grid.crop_box[1] == 0
    assert abs((grid.grid_box[3] - grid.grid_box[1]) - 1) < 1e-9  # same size as the image


def test_grid_box_is_the_whole_image_without_cropping():
    img = Image.new("RGB", (60, 40), (120, 80, 200))
    assert image_to_slot_grid(img, 2, build_all_palette(), blocks_wide=2).grid_box == (0.0, 0.0, 1.0, 1.0)


def _framed(w=200, h=100, frame=10):
    """A busy picture inside a plain frame `frame` px deep along the top and bottom."""
    rng = np.random.default_rng(1)
    arr = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    arr[:frame] = arr[-frame:] = 250
    return Image.fromarray(arr)


def test_auto_crop_sizes_the_grid_after_trimming():
    # 200 x 100 with 10 px off the top and bottom leaves 200 x 80: at 4 blocks tall,
    # 10 blocks wide (square shelves), not the 8 the untrimmed 2:1 image would give.
    grid = image_to_slot_grid(_framed(), 4, build_all_palette(), auto_crop=True)
    assert (grid.block_cols, grid.block_rows) == (10, 4)
    l, t, r, b = grid.grid_box
    assert abs(((r - l) * 200 / grid.block_cols) / ((b - t) * 100 / grid.block_rows) - 1) < 0.02


def test_too_wide_after_trimming_is_refused():
    with pytest.raises(image_map.GridTooWide) as exc:
        image_to_slot_grid(_framed(), 4, build_all_palette(), auto_crop=True, max_block_cols=9)
    assert exc.value.cols == 10


def test_match_by_eye_keeps_an_off_white_neutral():
    # (205, 190, 180) is a shade nearer pink than light gray in plain RGB distance
    from i2bs.palette import build_custom_palette
    img = Image.new("RGB", (30, 20), (205, 190, 180))
    pal = build_custom_palette(("white", "light_gray", "pink"))
    rgb = image_to_slot_grid(img, 1, pal, perceptual=False)
    eye = image_to_slot_grid(img, 1, pal, perceptual=True)
    assert {e.base_color for row in rgb.entries for e in row} == {"pink"}
    assert {e.base_color for row in eye.entries for e in row} == {"light_gray"}


def test_perceptual_space_is_a_weighted_rotation():
    from i2bs.image_map import CHROMA_WEIGHT, _PERCEPTUAL
    a, b = np.array([200.0, 190.0, 180.0]), np.array([160.0, 160.0, 160.0])  # differ in lightness and tint
    gray = np.ones(3) / np.sqrt(3)
    d = a - b
    light = d @ gray
    chroma2 = d @ d - light ** 2
    assert np.isclose(((_PERCEPTUAL @ d) ** 2).sum(), light ** 2 + CHROMA_WEIGHT ** 2 * chroma2)


def test_auto_color_leaves_a_full_range_neutral_graphic_alone():
    from i2bs.image_map import _auto_color
    arr = np.zeros((40, 60, 3), dtype=np.uint8)
    arr[:, 20:40] = 255
    arr[:, 40:] = (200, 30, 40)
    img = Image.fromarray(arr)
    assert _auto_color(img) is img


def test_auto_color_whitens_a_dim_warm_white():
    from i2bs.image_map import _auto_color
    arr = np.full((40, 60, 3), (175, 161, 148), dtype=np.uint8)  # a white wall, as photographed
    arr[:10] = (20, 18, 16)
    out = np.asarray(_auto_color(Image.fromarray(arr)), dtype=float)[30, 30]
    assert out.min() > 220 and out.max() - out.min() < 8


def test_orient_image_turns_clockwise_and_keeps_only_picture():
    from i2bs.image_map import orient_image, straightened_box
    img = Image.new("RGB", (40, 20), (255, 255, 255))
    img.paste((255, 0, 0), (0, 0, 4, 4))  # top-left
    turned = orient_image(img, 1)
    assert turned.size == (20, 40) and turned.getpixel((18, 1)) == (255, 0, 0)  # now top-right
    assert orient_image(img, 4).size == img.size
    out = orient_image(Image.new("RGB", (400, 200), (255, 255, 255)), 0, 12.5)
    assert out.size == straightened_box(400, 200, 12.5) and out.width < 400
    assert out.width / out.height == pytest.approx(2, rel=0.02)
    assert np.asarray(out).min() > 240  # no empty corners
