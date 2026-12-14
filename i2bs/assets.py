"""Locate a local Minecraft client jar and pull banner textures out of it.

We only ever read textures the user already owns locally (their own game
install) to compute color math at build time -- nothing is redistributed.
"""

from __future__ import annotations

import io
import json
import os
import sys
import zipfile
from pathlib import Path

from PIL import Image

JAR_ENV_VAR = "I2BS_JAR"


def default_versions_dir() -> Path:
    """Where the vanilla launcher keeps installed versions on this OS."""
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "minecraft" / "versions"
    if sys.platform == "win32":
        return Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming")) / ".minecraft" / "versions"
    return Path.home() / ".minecraft" / "versions"


DEFAULT_VERSIONS_DIR = default_versions_dir()

BANNER_TEXTURE_DIR = "assets/minecraft/textures/entity/banner"
BLOCK_TEXTURE_DIR = "assets/minecraft/textures/block"
BASE_TEXTURE_NAME = "banner_base.png"

# Every placeable banner pattern mask shipped in textures/entity/banner,
# excluding banner_base.png itself (handled separately as the base layer).
PATTERN_IDS = (
    "base", "border", "bricks", "circle", "creeper", "cross", "curly_border",
    "diagonal_left", "diagonal_right", "diagonal_up_left", "diagonal_up_right",
    "flow", "flower", "globe", "gradient", "gradient_up", "guster",
    "half_horizontal", "half_horizontal_bottom", "half_vertical",
    "half_vertical_right", "mojang", "piglin", "rhombus", "skull",
    "small_stripes", "square_bottom_left", "square_bottom_right",
    "square_top_left", "square_top_right", "straight_cross", "stripe_bottom",
    "stripe_center", "stripe_downleft", "stripe_downright", "stripe_left",
    "stripe_middle", "stripe_right", "stripe_top", "triangle_bottom",
    "triangle_top", "triangles_bottom", "triangles_top",
)


def find_client_jar(explicit: str | None = None) -> Path:
    explicit = explicit or os.environ.get(JAR_ENV_VAR)
    if explicit:
        p = Path(explicit).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"Client jar path is not a file: {p}")
        return p

    if not DEFAULT_VERSIONS_DIR.is_dir():
        raise FileNotFoundError(
            "No local Minecraft installation found at "
            f"{DEFAULT_VERSIONS_DIR}. Pass --assets /path/to/client.jar "
            f"(or set ${JAR_ENV_VAR}) "
            "(a client jar new enough to include the shelf block and banner "
            "pattern textures)."
        )

    candidates: list[tuple[str, Path]] = []
    for version_dir in DEFAULT_VERSIONS_DIR.iterdir():
        json_path = version_dir / f"{version_dir.name}.json"
        jar_path = version_dir / f"{version_dir.name}.jar"
        if not jar_path.is_file() or not json_path.is_file():
            continue
        try:
            meta = json.loads(json_path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if meta.get("type") != "release" or "inheritsFrom" in meta:
            continue  # skip modloader profiles (Fabric/Forge) -- may have patched assets
        # Only jars new enough to contain the shelf block.
        try:
            with zipfile.ZipFile(jar_path) as z:
                z.getinfo("net/minecraft/world/level/block/ShelfBlock.class")
        except (KeyError, OSError, zipfile.BadZipFile):
            continue
        candidates.append((version_dir.name, jar_path))

    if not candidates:
        raise FileNotFoundError(
            f"No stable Minecraft client jar with the Shelf block was found under "
            f"{DEFAULT_VERSIONS_DIR}. Pass --assets /path/to/client.jar (or set ${JAR_ENV_VAR}) explicitly."
        )

    # Sort by releaseTime so we pick the newest stable release.
    def release_time(entry: tuple[str, Path]) -> str:
        name, jar_path = entry
        meta = json.loads((jar_path.parent / f"{name}.json").read_text())
        return meta.get("releaseTime", "")

    candidates.sort(key=release_time)
    return candidates[-1][1]


class BannerTextures:
    """Decoded RGBA arrays (as plain nested lists via PIL) for base + patterns."""

    def __init__(self, jar_path: Path):
        self.jar_path = jar_path
        self._shelf_cache: dict[str, Image.Image | None] = {}
        try:
            z = zipfile.ZipFile(jar_path)
        except (OSError, zipfile.BadZipFile) as exc:
            raise FileNotFoundError(f"Couldn't open {jar_path} as a Minecraft client jar: {exc}") from exc
        with z:
            try:
                self.base = self._load(z, BASE_TEXTURE_NAME)
            except KeyError:
                raise FileNotFoundError(
                    f"{jar_path} doesn't contain banner textures -- is it a Minecraft client jar?"
                ) from None
            self.patterns: dict[str, Image.Image] = {}
            for pattern_id in PATTERN_IDS:
                try:
                    self.patterns[pattern_id] = self._load(z, f"{pattern_id}.png")
                except KeyError:
                    continue

    def shelf_texture(self, wood: str) -> Image.Image | None:
        """The 32x32 `<wood>_shelf.png` block texture, or None if the jar lacks it."""
        if wood not in self._shelf_cache:
            try:
                with zipfile.ZipFile(self.jar_path) as z:
                    data = z.read(f"{BLOCK_TEXTURE_DIR}/{wood}_shelf.png")
                self._shelf_cache[wood] = Image.open(io.BytesIO(data)).convert("RGBA")
            except (KeyError, OSError, zipfile.BadZipFile):
                self._shelf_cache[wood] = None
        return self._shelf_cache[wood]

    @staticmethod
    def _load(z: zipfile.ZipFile, filename: str) -> Image.Image:
        data = z.read(f"{BANNER_TEXTURE_DIR}/{filename}")
        return Image.open(io.BytesIO(data)).convert("RGBA")
