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
