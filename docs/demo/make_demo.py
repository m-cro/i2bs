"""Rebuild the README demo: original source art, i2bs conversions, and an
in-game datapack that places the builds and frames the screenshots.

    python docs/demo/make_demo.py            # needs i2bs installed and a client jar

Writes:
    docs/demo/src/*.png              source art (drawn here, so no third-party images)
    docs/demo/previews/*.png         i2bs previews of each build
    docs/demo/build/i2bs-demo.zip    datapack (git-ignored)

In game (Minecraft 26.2, superflat creative world with commands on, datapack
added): run /function i2bs:setup, press F1, then /function i2bs:view/1 ... 5
and press F2 at each.
"""

from __future__ import annotations

import math
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from i2bs import cli
from i2bs.colors import DYE_COLORS

HERE = Path(__file__).resolve().parent
FONT = HERE.parents[1] / "i2bs" / "static" / "fonts" / "Monocraft-Bold.woff2"
SS = 3  # supersampling factor for smooth edges

# Exact Minecraft dye colors, so flat areas convert without banding.
SKY, WHITE, LIME, GREEN = (DYE_COLORS[n] for n in ("light_blue", "white", "lime", "green"))
RED, YELLOW, BLACK, BROWN = (DYE_COLORS[n] for n in ("red", "yellow", "black", "brown"))
ORANGE, CYAN = DYE_COLORS["orange"], DYE_COLORS["cyan"]

# name -> (build height in blocks, shelf wood). All fit a vanilla structure block (<= 48).
# Shelves show banners at item size, so a lot of wood stays visible: "mixed" lets
# each block pick the wood that matches the image around it. The wordmark stays
# on one dark wood, which keeps the letter edges crisp.
BUILDS = {"wordmark": (14, "dark_oak"), "balloon": (32, "mixed"), "fox": (32, "mixed")}

# Spectator viewpoints (tp arguments). Builds stand on y=-60 (superflat ground)
# at x=0 / 60 / 110, banners facing south (+z); "180 0" looks north, level.
# Feet y is eye height minus 1.62. Coordinates are written with decimals on
# purpose: /tp shifts a whole-number x or z to the block center (+0.5).
# Distances fill ~85% of a 16:10 screen at FOV 80 (~88 deg while spectating,
# since flying widens the FOV by 10%).
VIEWS = [
    "21.0 -54.62 16.0 180 0",         # 1 wordmark (x 0..42, y -60..-46), straight on
    "76.0 -45.62 19.0 180 0",         # 2 balloon (x 60..92, y -60..-28), straight on
    "126.0 -45.62 19.0 180 0",        # 3 fox (x 110..142), straight on
    "121.0 -41.62 6.0 180 0",         # 4 fox close-up
    "17.0 -54.62 8.0 180 0",          # 5 wordmark close-up
]
PLACEMENTS = {"wordmark": 0, "balloon": 60, "fox": 110}


def draw_wordmark() -> Image.Image:
    w, h = 1440 * SS, 480 * SS
    img = Image.new("RGB", (w, h), BLACK)
    d = ImageDraw.Draw(img)
    font = ImageFont.truetype(str(FONT), 300 * SS)
    parts = [("i", WHITE), ("2", ORANGE), ("bs", WHITE)]
    x = (w - sum(d.textlength(t, font=font) for t, _ in parts)) / 2
    for text, color in parts:
        d.text((x, h / 2), text, font=font, fill=color, anchor="lm")
        x += d.textlength(text, font=font)
    return img.resize((1440, 480), Image.LANCZOS)


def draw_balloon() -> Image.Image:
    w = h = 1000 * SS
    img = Image.new("RGB", (w, h), SKY)
    d = ImageDraw.Draw(img)
    for cx, cy, r in [(0.22, 0.2, 0.07), (0.3, 0.19, 0.09), (0.38, 0.21, 0.06), (0.75, 0.33, 0.06), (0.82, 0.31, 0.08)]:
        d.ellipse([(cx - r) * w, (cy - r * 0.6) * h, (cx + r) * w, (cy + r * 0.6) * h], fill=WHITE)
    d.ellipse([-0.3 * w, 0.72 * h, 0.8 * w, 1.5 * h], fill=LIME)
    d.ellipse([0.35 * w, 0.78 * h, 1.4 * w, 1.6 * h], fill=GREEN)
    bx, by, br = 0.5 * w, 0.40 * h, 0.22 * w
    envelope = Image.new("L", (w, h), 0)
    ImageDraw.Draw(envelope).polygon(
        [(bx + br * math.sin(t), by - br * math.cos(t) * (1.0 if math.cos(t) > 0 else 1.25))
         for t in np.linspace(0, 2 * math.pi, 200)], fill=255)
    stripes = Image.new("RGB", (w, h))
    sd = ImageDraw.Draw(stripes)
    n = 7
    sw = 2 * br / n
    for i in range(n):
        sd.rectangle([bx - br + i * sw, 0, bx - br + (i + 1) * sw, h], fill=RED if i % 2 == 0 else YELLOW)
    img.paste(stripes, (0, 0), envelope)
    basket_y = by + br * 1.25 + 0.07 * h
    for sx in (-0.05, 0.05):
        d.line([(bx + sx * w * 1.6, by + br * 1.05), (bx + sx * w * 0.8, basket_y)], fill=BLACK, width=5 * SS)
    d.rectangle([bx - 0.045 * w, basket_y, bx + 0.045 * w, basket_y + 0.06 * h], fill=BROWN)
    return img.resize((1000, 1000), Image.LANCZOS)


def draw_fox() -> Image.Image:
    w = h = 1000 * SS
    img = Image.new("RGB", (w, h), CYAN)
    d = ImageDraw.Draw(img)

    def poly(points, color):
        d.polygon([(x * w, y * h) for x, y in points], fill=color)

    poly([(0.18, 0.12), (0.40, 0.36), (0.24, 0.48)], RED)      # ears
    poly([(0.82, 0.12), (0.60, 0.36), (0.76, 0.48)], RED)
    poly([(0.22, 0.20), (0.34, 0.36), (0.26, 0.42)], BLACK)
    poly([(0.78, 0.20), (0.66, 0.36), (0.74, 0.42)], BLACK)
    poly([(0.24, 0.40), (0.76, 0.40), (0.86, 0.56), (0.50, 0.90), (0.14, 0.56)], ORANGE)  # head
    poly([(0.14, 0.56), (0.40, 0.62), (0.50, 0.90)], WHITE)    # cheeks
    poly([(0.86, 0.56), (0.60, 0.62), (0.50, 0.90)], WHITE)
    poly([(0.44, 0.82), (0.56, 0.82), (0.50, 0.90)], BLACK)    # nose
    poly([(0.30, 0.52), (0.40, 0.52), (0.38, 0.57)], BLACK)    # eyes
    poly([(0.70, 0.52), (0.60, 0.52), (0.62, 0.57)], BLACK)
    return img.resize((1000, 1000), Image.LANCZOS)


def build_datapack(structures: dict[str, Path], out: Path) -> None:
    setup = [
        "# Clean, steady lighting and nothing wandering into frame.",
        "gamerule advance_time false",
        "gamerule advance_weather false",
        "gamerule spawn_mobs false",
        "time set noon",
        "weather clear",
        "kill @e[type=!player]",
        "forceload add -16 -16 160 48",
        *(f"place template i2bs:{name} {x} -60 0" for name, x in PLACEMENTS.items()),
        "gamemode spectator @s",
        "function i2bs:view/1",
        'tellraw @s {"text":"i2bs demo ready: press F1, then /function i2bs:view/1 to view/%d and F2 at each.","color":"gold"}' % len(VIEWS),
    ]
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("pack.mcmeta", '{"pack": {"description": "i2bs demo builds", "min_format": [107, 1], "max_format": 107}}\n')
        z.writestr("data/i2bs/function/setup.mcfunction", "\n".join(setup) + "\n")
        for i, view in enumerate(VIEWS, 1):
            z.writestr(f"data/i2bs/function/view/{i}.mcfunction", f"tp @s {view}\n")
        for name, path in structures.items():
            z.write(path, f"data/i2bs/structure/{name}.nbt")


def main() -> None:
    src, previews, build = HERE / "src", HERE / "previews", HERE / "build"
    for p in (src, previews, build):
        p.mkdir(exist_ok=True)
    for name, draw in (("wordmark", draw_wordmark), ("balloon", draw_balloon), ("fox", draw_fox)):
        draw().save(src / f"{name}.png")

    structures = {}
    for name, (height, wood) in BUILDS.items():
        base = build / name
        rc = cli.main([str(src / f"{name}.png"), str(base), "--height", str(height), "--wood", wood,
                       "--format", "nbt", "--preview"])
        if rc:
            raise SystemExit(rc)
        base.with_suffix(".preview.png").replace(previews / f"{name}.png")
        structures[name] = base.with_suffix(".nbt")

    build_datapack(structures, build / "i2bs-demo.zip")
    print(f"Datapack: {build / 'i2bs-demo.zip'}")


if __name__ == "__main__":
    main()
