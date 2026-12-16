"""Open user images, including HEIC/HEIF photos from phones."""

from __future__ import annotations

from PIL import Image, ImageOps

try:
    from pillow_heif import register_heif_opener
except ImportError:  # pragma: no cover - pillow-heif is a dependency, but stay usable without it
    pass
else:
    register_heif_opener()


class ImageTooLarge(ValueError):
    """The image has more pixels than allowed (checked from its header, before decoding)."""


def open_image(fp, max_pixels: int | None = None) -> Image.Image:
    """Open and fully load an image from a path or file object, upright per its EXIF orientation.

    `max_pixels` refuses bigger images before decoding them. (Pillow's own
    MAX_IMAGE_PIXELS only warns until an image has twice that many.)"""
    image = Image.open(fp)
    if max_pixels is not None and image.width * image.height > max_pixels:
        image.close()
        raise ImageTooLarge(f"{image.width}x{image.height} is over {max_pixels} pixels")
    image.load()
    return ImageOps.exif_transpose(image)
