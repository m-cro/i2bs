from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

from PIL import UnidentifiedImageError

from . import __version__
from .assets import BannerTextures, find_client_jar
from .colors import DYE_COLORS, MIXED_WOOD, WOOD_VARIANTS, parse_dye_names, parse_wood_names
from .image_io import open_image
from .image_map import attach_banner_tiles, image_to_slot_grid, render_preview, shelf_faces
from .litematic_writer import write_litematic
from .palette import (
    build_custom_palette, build_detailed_palette, build_shape_bank, dedupe_by_color, pattern_alphas, restrict_bank,
    restrict_palette,
)
from .schem_writer import write_schem
from .world_writer import write_world
from .structure_writer import write_structure

MODES = ("shape", "color", "plain")
# Older names: "detailed" became color; "custom" and "all" became plain.
OLD_MODES = {"detailed": "color", "custom": "plain", "all": "plain"}
FORMATS = ("schem", "litematic", "nbt", "world", "all")
SCHEMATIC_FORMATS = ("schem", "litematic", "nbt")  # what "all" writes


def build_palette(mode: str, assets_path: str | None, colors: tuple[str, ...]):
    if mode == "plain":
        return build_custom_palette(colors)
    if mode == "color":
        jar = find_client_jar(assets_path)
        print(f"Using client jar for textures: {jar}", file=sys.stderr)
        textures = BannerTextures(jar)
        return dedupe_by_color(restrict_palette(build_detailed_palette(textures), colors))
    raise ValueError(mode)


def _fail(message: str) -> int:
    print(f"i2bs: error: {message}", file=sys.stderr)
    return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="i2bs", description="Convert an image into a Minecraft schematic made of shelf blocks full of banners."
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("image", type=Path, help="Source image path")
    parser.add_argument("output", type=Path, help="Output path prefix (extension(s) added automatically)")
    parser.add_argument("--mode", choices=(*MODES, *OLD_MODES), metavar="{shape,color,plain}", default="shape", help="Pattern mode (default: shape). 'shape' compares each banner's patch of the image with what every banner actually looks like, so patterns follow edges (ignores --color-fidelity). 'color' (formerly 'detailed') picks banners and their pattern layers for the closest average color. 'plain' uses plain banners, one dye each (formerly 'custom'; 'all' still means plain in all 16 colors)")
    parser.add_argument("--colors", default=",".join(DYE_COLORS), metavar="NAMES", help=f"Comma-separated dye colors to use, in every mode: banners and their pattern layers use only these (default: all 16). One or more of: {', '.join(DYE_COLORS)}")
    parser.add_argument("--color-map", choices=("nearest", "scale"), default="nearest", help="Plain mode only. nearest: each pixel snaps to the closest selected color (default). scale (color range scaling): stretch the image's light-to-dark range across the selected colors, dark to light, so even a dim image uses all of them; --color-fidelity doesn't apply")
    parser.add_argument("--format", choices=FORMATS, default="all", help="Output format: a schematic, or world for a superflat Minecraft world (.zip) with the build in it; all writes the three schematics (default: all)")
    parser.add_argument("--height", type=int, required=True, help="Build height, in blocks (shelf rows)")
    parser.add_argument("--width", type=int, default=None, help="Build width, in blocks. Defaults to the image's own aspect ratio; setting this explicitly stretches/squashes the image to fit")
    parser.add_argument("--wood", choices=(*WOOD_VARIANTS, MIXED_WOOD), default="oak", help=f"Shelf wood variant (default: oak). '{MIXED_WOOD}' lets every block pick its own wood from --woods, whichever best matches the image around its banners")
    parser.add_argument("--woods", default=",".join(WOOD_VARIANTS), metavar="NAMES", help=f"Mixed wood only: comma-separated woods to choose from (default: all). One or more of: {', '.join(WOOD_VARIANTS)}")
    parser.add_argument("--color-fidelity", type=float, default=0, metavar="0-100", help="Dither strength: 0 is flat nearest-color (crisp, banded), 100 is full Floyd-Steinberg dithering (speckled, but colors average out closer to the original per region). Default: 0")
    parser.add_argument("--edge-priority", type=float, default=0, metavar="0-100", help="0: area-average resampling (BOX), most accurate average color per banner (default). 100: point-sampling (NEAREST), keeps sharp edges/text crisp at the cost of color accuracy. In-between values cross-fade the two")
    parser.add_argument("--layers", type=int, default=6, metavar="1-6", help="Shape and color modes: up to this many pattern layers per banner (default: 6). Extra layers are stacked only where they bring a banner closer to the image (its edges in shape mode, its average color in color mode); each costs another dye and loom step")
    parser.add_argument("--auto-crop", action="store_true", help="Trim thin frames/padding from the image")
    parser.add_argument("--auto-align", action="store_true", help="Line the banner grid up with the image: crop it to a whole number of source pixels per banner, and slide the grid up to half a banner to where edges (text especially) fall between banners")
    parser.add_argument("--auto-balance", "--auto-color", dest="auto_balance", action=argparse.BooleanOptionalAction, default=True, help="White-balance the image and stretch its levels from black to white first, so what was white in the photo can use white banners (default: on)")
    parser.add_argument("--prioritize-hue", dest="prioritize_hue", action=argparse.BooleanOptionalAction, default=True, help="Match the hue first: a wrong tint counts for more than a wrong brightness, so whites and grays stay neutral instead of turning pink (default: on; --no-prioritize-hue matches by plain RGB distance)")
    parser.add_argument("--rgb-match", dest="prioritize_hue", action="store_false", help=argparse.SUPPRESS)  # 1.4.1's name for --no-prioritize-hue
    parser.add_argument("--assets", type=str, default=None, metavar="JAR", help="Path to a Minecraft client jar (needed for shape and color modes); auto-detected from your Minecraft install (or $I2BS_JAR) if omitted")
    parser.add_argument("--preview", action="store_true", help="Also save a .preview.png of the finished wall, shelves and all (real banner and wood textures when a client jar is available, flat colors otherwise)")
    args = parser.parse_args(argv)
    try:
        args.colors = parse_dye_names(args.colors)
        args.woods = parse_wood_names(args.woods)
    except ValueError as exc:
        parser.error(str(exc))
    if args.wood == MIXED_WOOD and not args.woods:
        parser.error("--woods needs at least one wood when --wood is mixed")
    if args.mode == "all":
        args.colors = tuple(DYE_COLORS)
    args.mode = OLD_MODES.get(args.mode, args.mode)
    if not args.colors:
        parser.error("--colors needs at least one color")
    if args.height < 1:
        parser.error("--height must be at least 1")
    if args.width is not None and args.width < 1:
        parser.error("--width must be at least 1")
    for flag, value in (("--color-fidelity", args.color_fidelity), ("--edge-priority", args.edge_priority)):
        if not 0 <= value <= 100:
            parser.error(f"{flag} must be between 0 and 100")
    if not 1 <= args.layers <= 6:
        parser.error("--layers must be between 1 and 6")

    try:
        image = open_image(args.image)
    except FileNotFoundError:
        return _fail(f"image not found: {args.image}")
    except (UnidentifiedImageError, OSError) as exc:
        return _fail(f"couldn't read {args.image} as an image ({exc})")

    shape_bank = None
    try:
        if args.mode == "shape":
            shape_bank = restrict_bank(build_shape_bank(BannerTextures(find_client_jar(args.assets))), args.colors)
            palette = None
            print(f"Shape candidates: {len(shape_bank.entries)} banners", file=sys.stderr)
        else:
            palette = build_palette(args.mode, args.assets, args.colors)
            print(f"Palette size: {len(palette)} colors", file=sys.stderr)
    except FileNotFoundError as exc:
        return _fail(f"{exc}\n(Plain mode works without a Minecraft install.)")

    try:  # optional from here on: real wood/banner textures for wood picking and the preview
        textures = BannerTextures(find_client_jar(args.assets))
    except FileNotFoundError:
        textures = None
    mixed = args.wood == MIXED_WOOD
    grid = image_to_slot_grid(
        image, args.height, palette,
        dither_strength=0 if args.color_map == "scale" and args.mode == "plain" else args.color_fidelity / 100,
        edge_amount=args.edge_priority / 100, blocks_wide=args.width,
        shape_bank=shape_bank,
        color_map=args.color_map if args.mode == "plain" else "nearest",
        dyes=args.colors,
        auto_crop=args.auto_crop, auto_align=args.auto_align,
        auto_color=args.auto_balance, perceptual=args.prioritize_hue,
        max_layers=args.layers,
        pattern_alpha=pattern_alphas(textures) if textures is not None and args.mode == "color" else None,
        wood_faces=shelf_faces(textures, args.woods) if mixed else None,
    )
    print(f"Build size: {grid.block_cols} x {grid.block_rows} shelf blocks "
          f"({grid.block_cols * 3} x {grid.block_rows} banners)", file=sys.stderr)
    if mixed:
        counts = Counter(w for row in grid.woods for w in row)
        print("Woods: " + ", ".join(f"{w} x{n}" for w, n in counts.most_common()), file=sys.stderr)

    out_base = args.output
    out_base.parent.mkdir(parents=True, exist_ok=True)
    if args.preview:
        preview_path = out_base.with_suffix(".preview.png")
        if textures is None:
            print("No client jar found; the preview uses flat colors instead of real banners and wood.", file=sys.stderr)
        else:
            attach_banner_tiles(grid, textures)
        used = sorted({w for row in grid.woods for w in row}) if mixed else [args.wood]
        render_preview(grid, wood=args.wood, faces=shelf_faces(textures, used)).save(preview_path)
        print(f"Wrote {preview_path}", file=sys.stderr)

    formats = SCHEMATIC_FORMATS if args.format == "all" else (args.format,)
    for fmt in formats:
        if fmt == "schem":
            path = out_base.with_suffix(".schem")
            write_schem(grid, args.wood, path)
        elif fmt == "litematic":
            path = out_base.with_suffix(".litematic")
            write_litematic(grid, args.wood, path, name=out_base.stem)
        elif fmt == "nbt":
            path = out_base.with_suffix(".nbt")
            write_structure(grid, args.wood, path)
        elif fmt == "world":
            path = out_base.with_suffix(".zip")
            write_world(grid, args.wood, path, name=out_base.stem, icon=image)
        print(f"Wrote {path}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    sys.exit(main())
