"""Texture-dependent paths (shape mode, real banner previews) against a tiny fake
client jar, so they're covered without a Minecraft install."""

import io
import zipfile

import numpy as np
import pytest
from PIL import Image

from i2bs import cli
from i2bs.assets import BANNER_TEXTURE_DIR, BLOCK_TEXTURE_DIR, BannerTextures
from i2bs.colors import WOOD_COLORS
from i2bs.image_map import BLOCK_PX, attach_banner_tiles, image_to_slot_grid, render_preview, shelf_face
from i2bs.palette import TILE_H, TILE_W, build_all_palette, build_shape_bank


def _png(img):
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture()
def fake_jar(tmp_path):
    base = Image.new("RGBA", (64, 64), (230, 230, 230, 255))
    stripe = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    for y in range(1, 41):  # a vertical stripe down the middle of the front face
        for x in range(8, 14):
            stripe.putpixel((x, y), (255, 255, 255, 255))
    path = tmp_path / "client.jar"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(f"{BANNER_TEXTURE_DIR}/banner_base.png", _png(base))
        z.writestr(f"{BANNER_TEXTURE_DIR}/stripe_center.png", _png(stripe))
    return path


def _image():
    img = Image.new("RGB", (60, 20), (240, 240, 240))
    for y in range(20):
        for x in range(25, 35):
            img.putpixel((x, y), (180, 50, 45))
    return img


def test_shape_bank_and_grid(fake_jar):
    bank = build_shape_bank(BannerTextures(fake_jar))
    assert len(bank.entries) == 16 + 16 * 15  # plain banners + one pattern x color pairs
    grid = image_to_slot_grid(_image(), 2, None, shape_bank=bank)
    assert grid.shape_tiles.shape == (2, grid.block_cols * 3, TILE_H, TILE_W, 3)
    used = {e.base_color for row in grid.entries for e in row}
    assert {"white", "red"} <= used | {e.pattern_color for row in grid.entries for e in row}


def test_attach_banner_tiles(fake_jar):
    grid = image_to_slot_grid(_image(), 2, build_all_palette())
    assert grid.shape_tiles is None
    attach_banner_tiles(grid, BannerTextures(fake_jar))
    assert grid.shape_tiles.shape[:2] == (2, grid.block_cols * 3)
    assert render_preview(grid).size == (grid.block_cols * BLOCK_PX, 2 * BLOCK_PX)


def test_preview_draws_shelf_wood(fake_jar):
    grid = image_to_slot_grid(_image(), 2, build_all_palette())
    arr = np.asarray(render_preview(grid, wood="warped"))
    assert tuple(arr[0, 0]) == WOOD_COLORS["warped"]  # top rail is wood, not banner
    assert render_preview(grid, max_side=50).size[0] == 50
    textures = BannerTextures(fake_jar)
    assert textures.shelf_texture("oak") is None  # the fake jar has no block textures
    jar_with_shelf = fake_jar.parent / "shelf.jar"
    with zipfile.ZipFile(fake_jar) as src, zipfile.ZipFile(jar_with_shelf, "w") as dst:
        for item in src.namelist():
            dst.writestr(item, src.read(item))
        dst.writestr(f"{BLOCK_TEXTURE_DIR}/oak_shelf.png", _png(Image.new("RGBA", (32, 32), (10, 20, 30, 255))))
    face = shelf_face(BannerTextures(jar_with_shelf).shelf_texture("oak"), "oak")
    assert face.shape == (16, 16, 3) and tuple(face[0, 0]) == (10, 20, 30)


def test_cli_shape_mode_with_jar(fake_jar, tmp_path):
    src = tmp_path / "in.png"
    _image().save(src)
    out = tmp_path / "art"
    assert cli.main([str(src), str(out), "--height", "2", "--assets", str(fake_jar), "--preview", "--format", "nbt"]) == 0
    assert out.with_suffix(".nbt").is_file() and out.with_suffix(".preview.png").is_file()


def test_not_a_jar(tmp_path):
    bad = tmp_path / "bad.jar"
    bad.write_bytes(b"nope")
    with pytest.raises(FileNotFoundError):
        BannerTextures(bad)
    empty = tmp_path / "empty.jar"
    zipfile.ZipFile(empty, "w").close()
    with pytest.raises(FileNotFoundError, match="banner textures"):
        BannerTextures(empty)


@pytest.fixture()
def two_pattern_jar(tmp_path):
    base = Image.new("RGBA", (64, 64), (230, 230, 230, 255))
    stripe = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    half = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    for y in range(1, 41):
        for x in range(13, 15):  # a thin stripe in the right half
            stripe.putpixel((x, y), (255, 255, 255, 255))
        for x in range(1, 11):
            half.putpixel((x, y), (255, 255, 255, 255))
    path = tmp_path / "client.jar"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(f"{BANNER_TEXTURE_DIR}/banner_base.png", _png(base))
        z.writestr(f"{BANNER_TEXTURE_DIR}/stripe_center.png", _png(stripe))
        z.writestr(f"{BANNER_TEXTURE_DIR}/half_vertical.png", _png(half))
    return path


def test_extra_layers_reproduce_a_stacked_banner(two_pattern_jar):
    from i2bs.palette import PaletteEntry, flat_tile

    bank = build_shape_bank(BannerTextures(two_pattern_jar))
    # A banner no single pattern can make: a blue left half and a thin red stripe.
    target = PaletteEntry(rgb=(0, 0, 0), base_color="white", pattern="half_vertical", pattern_color="blue",
                          more_layers=(("stripe_center", "red"),))
    tile = flat_tile(target, bank.pattern_alpha)
    img = Image.fromarray(np.tile(tile, (2, 3, 1)))  # 1 block wide (3 banners) x 2 tall

    one = image_to_slot_grid(img, 2, None, shape_bank=bank, blocks_wide=1)
    assert all(not e.more_layers for row in one.entries for e in row)
    two = image_to_slot_grid(img, 2, None, shape_bank=bank, blocks_wide=1, max_layers=2)
    assert two.mean_error < 1 < one.mean_error
    assert {(e.base_color, tuple(e.layers)) for row in two.entries for e in row} == {
        ("white", (("half_vertical", "blue"), ("stripe_center", "red")))}
    # the drawn tiles are the real composite of every layer
    assert np.array_equal(two.shape_tiles[0, 0], tile)


def test_layers_never_exceed_the_limit(fake_jar):
    bank = build_shape_bank(BannerTextures(fake_jar))
    for n in (1, 2, 3):
        grid = image_to_slot_grid(_image(), 2, None, shape_bank=bank, max_layers=n)
        assert max(len(e.layers) for row in grid.entries for e in row) <= n


def test_cli_layers_flag(fake_jar, tmp_path):
    src = tmp_path / "in.png"
    _image().save(src)
    out = tmp_path / "art"
    assert cli.main([str(src), str(out), "--height", "2", "--assets", str(fake_jar), "--layers", "3", "--format", "nbt"]) == 0
    with pytest.raises(SystemExit):
        cli.main([str(src), str(out), "--height", "2", "--layers", "7"])


def test_color_mode_layers_bring_the_average_color_closer(two_pattern_jar):
    from i2bs.palette import build_detailed_palette, dedupe_by_color, pattern_alphas

    tex = BannerTextures(two_pattern_jar)
    palette, alpha = dedupe_by_color(build_detailed_palette(tex)), pattern_alphas(tex)
    target = np.array([122, 130, 183])  # a lavender no single-pattern banner gets close to
    img = Image.new("RGB", (30, 20), tuple(int(v) for v in target))

    def miss(grid):
        return max(np.linalg.norm(np.array(e.rgb) - target) for row in grid.entries for e in row)

    one = image_to_slot_grid(img, 1, palette, blocks_wide=1, pattern_alpha=alpha)
    three = image_to_slot_grid(img, 1, palette, blocks_wide=1, pattern_alpha=alpha, max_layers=3)
    assert miss(three) < miss(one) - 5
    layers = [len(e.layers) for row in three.entries for e in row]
    assert max(layers) <= 3 and max(layers) > 1
    dithered = image_to_slot_grid(img, 1, palette, blocks_wide=1, pattern_alpha=alpha, max_layers=3, dither_strength=1)
    assert max(len(e.layers) for row in dithered.entries for e in row) <= 3


def test_cli_color_mode_and_old_detailed_name(fake_jar, tmp_path):
    src = tmp_path / "in.png"
    _image().save(src)
    for mode in ("color", "detailed"):
        out = tmp_path / mode
        assert cli.main([str(src), str(out), "--height", "2", "--mode", mode, "--assets", str(fake_jar), "--format", "nbt"]) == 0
        assert out.with_suffix(".nbt").is_file()


def _stacked_target_image(bank):
    """A wall of white banners with a blue left half and a thin red stripe (two layers)."""
    from i2bs.palette import PaletteEntry, flat_tile
    target = PaletteEntry(rgb=(0, 0, 0), base_color="white", pattern="half_vertical", pattern_color="blue",
                          more_layers=(("stripe_center", "red"),))
    return Image.fromarray(np.tile(flat_tile(target, bank.pattern_alpha), (2, 3, 1)))


def test_shape_mode_keeps_to_the_chosen_dyes_layers_included(two_pattern_jar):
    from i2bs.palette import entry_dyes

    bank = build_shape_bank(BannerTextures(two_pattern_jar))
    img = _stacked_target_image(bank)
    free = image_to_slot_grid(img, 2, None, shape_bank=bank, blocks_wide=1, max_layers=2)
    assert any("red" in entry_dyes(e) for row in free.entries for e in row)  # red is what the image wants
    # Red isn't allowed: the white/blue half banner is, and an extra layer must not bring red back in.
    dyes = ("white", "blue", "black")
    kept = image_to_slot_grid(img, 2, None, shape_bank=bank, blocks_wide=1, max_layers=2, dyes=dyes)
    assert all(entry_dyes(e) <= set(dyes) for row in kept.entries for e in row)


def test_color_mode_keeps_to_the_chosen_dyes_layers_included(two_pattern_jar):
    from i2bs.palette import build_detailed_palette, entry_dyes, pattern_alphas

    tex = BannerTextures(two_pattern_jar)
    palette, alpha = build_detailed_palette(tex), pattern_alphas(tex)
    img = Image.new("RGB", (30, 20), (122, 130, 183))
    dyes = ("white", "blue", "gray")
    for dither in (0, 1):
        grid = image_to_slot_grid(img, 1, palette, blocks_wide=1, pattern_alpha=alpha, max_layers=3,
                                  dither_strength=dither, dyes=dyes)
        assert all(entry_dyes(e) <= set(dyes) for row in grid.entries for e in row)


def test_one_dye_leaves_only_its_plain_banner(fake_jar):
    bank = build_shape_bank(BannerTextures(fake_jar))
    grid = image_to_slot_grid(_image(), 2, None, shape_bank=bank, max_layers=6, dyes=("red",))
    assert {(e.base_color, tuple(e.layers)) for row in grid.entries for e in row} == {("red", ())}


def test_cli_colors_apply_to_shape_mode(fake_jar, tmp_path):
    import nbtlib
    src = tmp_path / "in.png"
    _image().save(src)
    out = tmp_path / "art"
    assert cli.main([str(src), str(out), "--height", "2", "--assets", str(fake_jar), "--colors", "white,black",
                     "--format", "nbt"]) == 0
    items = [i for be in nbtlib.load(out.with_suffix(".nbt"))["blocks"] if "nbt" in be for i in be["nbt"]["Items"]]
    assert items and {str(i["id"]) for i in items} <= {"minecraft:white_banner", "minecraft:black_banner"}
