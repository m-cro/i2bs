"""Open user images, including HEIC/HEIF photos from phones."""

from __future__ import annotations

from PIL import Image, ImageOps

try:
    from pillow_heif import register_heif_opener
except ImportError:  # pragma: no cover - pillow-heif is a dependency, but stay usable without it
    pass
else:
    register_heif_opener()


def open_image(fp) -> Image.Image:
    """Open and fully load an image from a path or file object, upright per its EXIF orientation."""
    image = Image.open(fp)
    image.load()
    return ImageOps.exif_transpose(image)
