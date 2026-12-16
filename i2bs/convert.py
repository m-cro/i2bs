"""Convert HEIC, TIFF and WebP uploads to JPEG or PNG, keeping as much metadata as possible.

Used for the upload archive. Kept: EXIF (camera, dates, GPS, orientation), XMP,
the ICC color profile (when it matches the output's color space) and DPI.
Lost: IPTC and Photoshop data from TIFFs (Pillow can't write them to a JPEG or
PNG), and every frame, page or image after the first.

Lossy sources (HEIC, lossy WebP) become JPEGs. Lossless ones (TIFF, lossless
WebP) and anything with transparency become PNGs, so no detail is lost.
"""

from __future__ import annotations

import io
import logging

from PIL import Image, PngImagePlugin

from . import image_io  # noqa: F401 -- registers the HEIC/HEIF opener

log = logging.getLogger("i2bs")

CONVERTED_FORMATS = {"HEIF", "TIFF", "WEBP"}
JPEG_QUALITY = 92

# TIFF tags that describe the TIFF file's own pixel layout (sizes, strips, tiles,
# compression, sample format...), or metadata that's carried separately (XMP, IPTC,
# Photoshop, ICC). Wrong or meaningless in the EXIF of a JPEG or PNG.
_TIFF_ONLY_TAGS = {
    254, 255, 256, 257, 258, 259, 262, 263, 264, 265, 266, 273, 277, 278, 279, 280, 281, 284, 290, 291,
    292, 293, 317, 318, 319, 320, 321, 322, 323, 324, 325, 330, 332, 334, 338, 339, 340, 341, 347, 529,
    530, 531, 532, 700, 33723, 34377, 34675, 37724,
}
_EXIF_SUB_IFDS = (0x8769, 0x8825, 0xA005)  # Exif, GPS, Interop


def _webp_is_lossless(data: bytes) -> bool:
    i = 12  # after "RIFF" <size> "WEBP"
    while i + 8 <= len(data):
        fourcc, size = data[i:i + 4], int.from_bytes(data[i + 4:i + 8], "little")
        if fourcc in (b"VP8 ", b"VP8L"):
            return fourcc == b"VP8L"
        i += 8 + size + (size & 1)
    return False


def _exif_bytes(image: Image.Image) -> bytes | None:
    exif = image.getexif()
    for ifd in _EXIF_SUB_IFDS:
        exif.get_ifd(ifd)  # load sub-IFDs so tobytes() writes them out
    if image.format == "TIFF":
        for tag in _TIFF_ONLY_TAGS & set(exif):
            del exif[tag]
    return exif.tobytes() if len(exif) else None


def _xmp_bytes(image: Image.Image) -> bytes | None:
    xmp = image.info.get("xmp")
    if xmp is None and image.format == "TIFF":
        xmp = image.tag_v2.get(700)
        if isinstance(xmp, tuple):
            xmp = bytes(xmp)
    if isinstance(xmp, str):
        xmp = xmp.encode()
    return xmp or None


def convert_upload(data: bytes) -> tuple[bytes, str] | None:
    """(new bytes, ".jpg" or ".png") for a HEIC/TIFF/WebP upload; None for anything else."""
    image = Image.open(io.BytesIO(data))
    fmt = image.format
    if fmt not in CONVERTED_FORMATS:
        return None
    image.load()  # HEIC and TIFF come out upright with orientation reset; WebP keeps its EXIF orientation

    alpha = image.mode in ("RGBA", "LA", "PA", "RGBa", "La") or "transparency" in image.info
    gray = image.mode in ("1", "L", "LA", "La", "I", "I;16", "F")
    lossless = fmt == "TIFF" or (fmt == "WEBP" and _webp_is_lossless(data))
    as_png = alpha or lossless
    if as_png and not alpha and image.mode.startswith("I;16"):
        pixels = image.convert("I;16")  # PNG stores 16-bit gray as is; "L" would clip it
    else:
        pixels = image.convert(("L" if gray else "RGB") + ("A" if alpha else ""))
    pixels.info = {}  # save() falls back to info's ICC profile etc.; only pass what's chosen below

    icc = image.info.get("icc_profile")
    if icc and icc[16:20] != (b"GRAY" if gray else b"RGB "):
        icc = None  # e.g. a CMYK profile no longer describes the converted pixels
    meta = {"exif": _exif_bytes(image), "xmp": _xmp_bytes(image), "icc_profile": icc, "dpi": image.info.get("dpi")}

    # JPEG caps EXIF and XMP at 64 KB each; drop the biggest pieces if a save fails.
    for drop in ((), ("xmp",), ("xmp", "exif"), ("xmp", "exif", "icc_profile")):
        kwargs = {k: v for k, v in meta.items() if v and k not in drop}
        buf = io.BytesIO()
        try:
            if as_png:
                if "xmp" in kwargs:
                    info = PngImagePlugin.PngInfo()
                    info.add_itxt("XML:com.adobe.xmp", kwargs.pop("xmp").decode("utf-8", "replace"))
                    kwargs["pnginfo"] = info
                pixels.save(buf, format="PNG", **kwargs)
            else:
                pixels.save(buf, format="JPEG", quality=JPEG_QUALITY, **kwargs)
        except (ValueError, OSError) as exc:
            log.debug("Converting the %s upload without %s failed: %s", fmt, drop or "dropping anything", exc)
            continue
        if drop:
            log.warning("Saved the %s upload without its %s (too large for the format)", fmt, ", ".join(drop))
        return buf.getvalue(), ".png" if as_png else ".jpg"
    return None
