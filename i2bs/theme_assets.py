"""The web UI's night-sky background, drawn at request time from the user's own
Minecraft client jar (nothing from the game is bundled). Each image also has a
flat stand-in drawn from scratch, for machines without Minecraft installed.

- ``clouds``: a band of the game's cloud map, tinted for night, with a darker
  underside on each cloud.
- ``moon``: the full moon with its black background keyed out (the game draws it
  additively).
- ``logo``: a shelf block in 3D holding three banners, rendered from the shelf
  block model and the real shelf and banner textures. ``icon`` is the same shelf
  centered on a square, for the browser tab. No stand-ins: without a jar the page
  keeps its drawn SVG logo and favicon.
"""

from __future__ import annotations

import io
import math
import random
import threading
import zipfile

import numpy as np
from PIL import Image, ImageDraw

from .assets import BannerTextures, find_client_jar
from .colors import DYE_COLORS

ENV_DIR = "assets/minecraft/textures/environment"
CLOUD_BODY, CLOUD_UNDER, CLOUD_ALPHA = (70, 82, 120), (44, 52, 84), 150
ALLOWED = frozenset({"clouds", "moon", "logo", "icon"})

_cache: dict[str, bytes | None] = {}
_cache_lock = threading.Lock()


def _env_texture(path: str) -> Image.Image | None:
    try:
        jar = find_client_jar(None)
        with zipfile.ZipFile(jar) as z, z.open(f"{ENV_DIR}/{path}") as f:
            img = Image.open(f)
            img.load()
            return img.convert("RGBA")
    except (FileNotFoundError, KeyError, OSError, zipfile.BadZipFile):
        return None


def _cloud_map() -> Image.Image:
    """The game's cloud map (white = cloud), or a seeded stand-in."""
    img = _env_texture("clouds.png")
    if img is not None:
        return img
    rnd = random.Random(3)
    img = Image.new("RGBA", (256, 256))
    for _ in range(140):
        w, h, x, y = rnd.randint(6, 26), rnd.randint(3, 9), rnd.randrange(256), rnd.randrange(256)
        for yy in range(h):
            for xx in range(w):
                img.putpixel(((x + xx) % 256, (y + yy) % 256), (255, 255, 255, 255))
    return img


def _clouds() -> Image.Image:
    """A 256x24 band of the cloud map (it wraps horizontally), tinted for night."""
    band = _cloud_map().crop((0, 96, 256, 120))
    out = Image.new("RGBA", band.size)
    src, dst = band.load(), out.load()

    def cloud(x, y):
        return y < band.height and src[x, y][3] > 0 and src[x, y][0] > 128

    for y in range(band.height):
        for x in range(band.width):
            if cloud(x, y):
                dst[x, y] = (CLOUD_BODY if cloud(x, y + 1) else CLOUD_UNDER) + (CLOUD_ALPHA,)
    return out


def _moon() -> Image.Image:
    img = _env_texture("celestial/moon/full_moon.png")
    if img is None:
        img = Image.new("RGBA", (32, 32))
        for y in range(8, 24):
            for x in range(8, 24):
                img.putpixel((x, y), (226, 232, 240, 255))
        return img
    px = img.load()
    for y in range(img.height):
        for x in range(img.width):
            r, g, b, a = px[x, y]
            m = max(r, g, b)
            px[x, y] = (0, 0, 0, 0) if m == 0 else (r * 255 // m, g * 255 // m, b * 255 // m, m * a // 255)
    return img


# ---- logo: an isometric shelf block ----
LOGO_WOOD = "birch"
# Each banner: base dye, then its pattern layers (pattern, dye) from the bottom up, as a loom stacks them.
# Together the three show one night sky over dark hills, with the moon and a star.
LOGO_BANNERS = (
    ("blue", (("gradient", "black"), ("triangles_bottom", "black"))),
    ("blue", (("gradient", "black"), ("circle", "white"), ("triangles_bottom", "black"))),
    ("blue", (("gradient", "black"), ("flower", "light_blue"), ("triangles_bottom", "black"))),
)
LOGO_PX = 96  # output height; shown at half size for crisp edges on high-DPI screens
_SUPER = 12   # render scale (px per model unit) before smoothing down

# Faces of the shelf model (template_shelf_body + template_shelf_unconnected) that face the viewer
# (north, east, up), back to front. Each: corners A, B, C in model units (texture top-left,
# top-right and bottom-left), the UV box in model units (0-16 over the texture), and the face's
# light level (the game shades side faces darker than tops).
_SHELF_FACES = (
    ((16, 12, 13), (0, 12, 13), (16, 4, 13), (8, 12, 16, 16), 0.8),      # recessed back panel
    ("banners",),
    ((0, 4, 11), (16, 4, 11), (0, 4, 13), (8, 3.5, 16, 4.5), 1.0),       # bottom rail, top side
    ((16, 4, 11), (0, 4, 11), (16, 0, 11), (0, 6, 8, 8), 0.8),           # bottom rail, front
    ((16, 16, 11), (0, 16, 11), (16, 12, 11), (0, 0, 8, 2), 0.8),        # top rail, front
    ((16, 16, 16), (16, 16, 13), (16, 0, 16), (8, 0, 9.5, 8), 0.6),      # body, east side
    ((16, 16, 13), (16, 16, 11), (16, 12, 13), (1.5, 0, 2.5, 2), 0.6),   # top rail, east side
    ((16, 4, 13), (16, 4, 11), (16, 0, 13), (1.5, 6, 2.5, 8), 0.6),      # bottom rail, east side
    ((0, 16, 13), (16, 16, 13), (0, 16, 16), (16, 5, 8, 3.5), 1.0),      # body, top
    ((0, 16, 11), (16, 16, 11), (0, 16, 13), (16, 6, 8, 5), 1.0),        # top rail, top
)
# Banners hang just under the top rail, as in the preview: 10/3 x 20/3 units, 5 units apart.
_BANNER_W, _BANNER_H, _BANNER_TOP = 10 / 3, 20 / 3, 16 - 13 / 3
_BANNER_LEFTS = (4 / 3, 19 / 3, 34 / 3)  # from the front face's left edge (the east side)


_YAW, _TILT = math.radians(28), 0.42  # turned mostly toward the front, seen from a little above


def _project(p):
    """Orthographic view from the north-east and above, so the front (north) face, which holds the
    banners, faces the viewer and the east side shows as a narrow strip."""
    x, y, z = p
    sx = 24 - (x * math.cos(_YAW) + z * math.sin(_YAW))
    sy = 30 - y + (x * math.sin(_YAW) - z * math.cos(_YAW)) * _TILT
    return (sx * _SUPER, sy * _SUPER)


def _draw_face(canvas: Image.Image, tex: Image.Image, a, b, c, box_px, light: float) -> None:
    """Paint texture region box_px (u1, v1, u2, v2 in texture pixels) onto the parallelogram a-b-c."""
    pa, pb, pc = (np.array(_project(p)) for p in (a, b, c))
    m = np.column_stack([pb - pa, pc - pa])
    inv = np.linalg.inv(m)  # screen offset -> (s, t) in 0..1 across the face
    u1, v1, u2, v2 = box_px
    scale = np.diag([u2 - u1, v2 - v1])
    aff = scale @ inv
    off = np.array([u1, v1]) - aff @ pa
    face = tex.transform(canvas.size, Image.AFFINE, (aff[0, 0], aff[0, 1], off[0], aff[1, 0], aff[1, 1], off[1]),
                         resample=Image.NEAREST)
    if light < 1:
        rgb = np.asarray(face, dtype=np.float32)
        rgb[..., :3] *= light
        face = Image.fromarray(rgb.round().astype(np.uint8), "RGBA")
    mask = Image.new("L", canvas.size)
    pd = pb + pc - pa
    ImageDraw.Draw(mask).polygon([tuple(pa), tuple(pb), tuple(pd), tuple(pc)], fill=255)
    face.putalpha(Image.fromarray(np.minimum(np.asarray(face)[..., 3], np.asarray(mask))))
    canvas.alpha_composite(face)


def _banner_face(textures: BannerTextures, base: str, layers) -> Image.Image:
    """Full-resolution front of a banner (20x40 texture pixels): shaded base dye with its dyed
    pattern layers composited on top, bottom layer first."""
    from .palette import FACE_X, FACE_Y

    def layer(img):
        arr = np.asarray(img, dtype=np.float64)[FACE_Y, FACE_X]
        return arr[..., 0:1] / 255.0, arr[..., 3:4] / 255.0

    shade, _ = layer(textures.base)
    color = np.asarray(DYE_COLORS[base], dtype=np.float64) * shade
    for pattern, pattern_color in layers:
        p_shade, p_alpha = layer(textures.patterns[pattern])
        color = color * (1 - p_alpha) + np.asarray(DYE_COLORS[pattern_color], dtype=np.float64) * p_shade * p_alpha
    rgb = np.clip(color, 0, 255).round().astype(np.uint8)
    return Image.fromarray(np.dstack([rgb, np.full(rgb.shape[:2], 255, np.uint8)]), "RGBA")


def _logo(wood: str = LOGO_WOOD, banners=LOGO_BANNERS, textures: BannerTextures | None = None) -> Image.Image | None:
    if textures is None:
        try:
            textures = BannerTextures(find_client_jar(None))
        except FileNotFoundError:
            return None
    shelf = textures.shelf_texture(wood)
    if shelf is None or any(p not in textures.patterns for _, layers in banners for p, _ in layers):
        return None
    canvas = Image.new("RGBA", (32 * _SUPER, 40 * _SUPER))
    for face in _SHELF_FACES:
        if face[0] == "banners":
            for left, spec in zip(_BANNER_LEFTS, banners):
                x0 = 16 - left
                a, b, c = (x0, _BANNER_TOP, 12.9), (x0 - _BANNER_W, _BANNER_TOP, 12.9), (x0, _BANNER_TOP - _BANNER_H, 12.9)
                _draw_face(canvas, _banner_face(textures, *spec), a, b, c, (0, 0, 20, 40), 0.9)
            continue
        a, b, c, uv, light = face
        _draw_face(canvas, shelf, a, b, c, tuple(v * 2 for v in uv), light)
    return canvas.crop(canvas.getbbox())


def _sized(img: Image.Image | None, height: int, square: bool = False) -> Image.Image | None:
    if img is None:
        return None
    img = img.resize((round(img.width * height / img.height), height), Image.LANCZOS)
    if square:
        sq = Image.new("RGBA", (height, height))
        sq.alpha_composite(img, ((height - img.width) // 2, 0))
        img = sq
    return img


def get(name: str) -> bytes | None:
    """Image bytes (PNG; the logo is WebP) for an allowed name, or None for an unknown name
    (or the logo without a jar)."""
    if name not in ALLOWED:
        return None
    with _cache_lock:
        if name not in _cache:
            if name == "clouds":
                img = _clouds()
            elif name == "moon":
                img = _moon()
            else:
                img = _sized(_logo(), LOGO_PX if name == "logo" else 64, square=name == "icon")
            if img is None:
                _cache[name] = None
            else:
                buf = io.BytesIO()
                if name == "logo":  # lossless WebP: the same pixels in about half the bytes
                    img.save(buf, format="WEBP", lossless=True, quality=100, method=6)
                else:
                    img.save(buf, format="PNG", optimize=True)
                _cache[name] = buf.getvalue()
        return _cache[name]


def has_logo() -> bool:
    """Whether the rendered shelf logo is available (a jar with shelf and banner textures)."""
    return get("logo") is not None


def logo_size() -> tuple[int, int] | None:
    """The logo's size on the page in CSS pixels (it's drawn at twice that), or None without one."""
    data = get("logo")
    if data is None:
        return None
    with Image.open(io.BytesIO(data)) as img:
        return round(img.width / 2), round(img.height / 2)
