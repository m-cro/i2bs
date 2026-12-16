import io

import numpy as np
import pytest
from PIL import Image, ImageCms, ImageOps

from i2bs.convert import convert_upload

SRGB = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
XMP = b'<x:xmpmeta xmlns:x="adobe:ns:meta/">xmp-marker</x:xmpmeta>'


def _exif(orientation=None):
    exif = Image.Exif()
    exif[0x010F] = "TestMake"
    exif[0x0110] = "TestModel"
    if orientation:
        exif[0x0112] = orientation
    exif.get_ifd(0x8825).update({1: "N", 2: (43.0, 4.0, 30.0)})  # GPS
    exif.get_ifd(0x8769)[0x9003] = "2026:01:01 12:00:00"  # DateTimeOriginal
    return exif


def _source(mode="RGB"):
    """60x40, left half dark, so a wrong rotation shows."""
    arr = np.full((40, 60, len(mode)), 200, np.uint8)
    arr[:, :30, :3] = 40
    return Image.fromarray(arr.squeeze(), mode)


def _encode(fmt, image=None, **kwargs):
    buf = io.BytesIO()
    (image or _source()).save(buf, format=fmt, **kwargs)
    return buf.getvalue()


def _convert(data):
    out, ext = convert_upload(data)
    return Image.open(io.BytesIO(out)), ext


def _assert_metadata(image):
    exif = image.getexif()
    assert (exif[0x010F], exif[0x0110]) == ("TestMake", "TestModel")
    assert exif.get_ifd(0x8825)[1] == "N"
    assert exif.get_ifd(0x8769)[0x9003] == "2026:01:01 12:00:00"


def _upright_is_portrait_dark_top(image):
    up = np.asarray(ImageOps.exif_transpose(image).convert("L"), dtype=float)
    return up.shape == (60, 40) and up[:30].mean() < up[30:].mean()


def test_jpeg_and_png_are_left_alone():
    assert convert_upload(_encode("JPEG")) is None
    assert convert_upload(_encode("PNG")) is None


def test_heic_becomes_jpeg_with_metadata():
    pytest.importorskip("pillow_heif")
    image, ext = _convert(_encode("HEIF", exif=_exif(6).tobytes(), icc_profile=SRGB, xmp=XMP))
    assert (ext, image.format) == (".jpg", "JPEG")
    _assert_metadata(image)
    assert image.info["icc_profile"] == SRGB
    assert XMP in image.info["xmp"]
    assert _upright_is_portrait_dark_top(image)


def test_lossy_webp_becomes_jpeg_keeping_orientation():
    image, ext = _convert(_encode("WEBP", quality=90, exif=_exif(6).tobytes(), icc_profile=SRGB, xmp=XMP))
    assert ext == ".jpg"
    _assert_metadata(image)
    assert image.getexif()[0x0112] == 6
    assert XMP in image.info["xmp"] and image.info["icc_profile"] == SRGB
    assert _upright_is_portrait_dark_top(image)


def test_lossless_webp_becomes_identical_png():
    data = _encode("WEBP", lossless=True, exif=_exif().tobytes(), xmp=XMP)
    image, ext = _convert(data)
    assert (ext, image.format) == (".png", "PNG")
    _assert_metadata(image)
    assert XMP.decode() in image.info["XML:com.adobe.xmp"]
    assert np.array_equal(np.asarray(image), np.asarray(_source()))


def test_transparent_webp_becomes_png():
    image, ext = _convert(_encode("WEBP", _source("RGBA"), quality=80))
    assert ext == ".png" and image.mode == "RGBA"


def test_tiff_becomes_png_without_tiff_layout_tags():
    image, ext = _convert(_encode("TIFF", exif=_exif(6).tobytes(), icc_profile=SRGB, dpi=(300, 300)))
    assert (ext, image.format) == (".png", "PNG")
    _assert_metadata(image)
    assert not {256, 257, 259, 273, 279} & set(image.getexif())  # width, height, compression, strips
    assert image.info["icc_profile"] == SRGB
    assert round(image.info["dpi"][0]) == 300
    assert _upright_is_portrait_dark_top(image)


def test_tiff_xmp_tag_is_kept():
    data = _encode("TIFF", tiffinfo={700: XMP})
    image, _ = _convert(data)
    assert XMP.decode() in image.info["XML:com.adobe.xmp"]


def test_cmyk_profile_is_dropped_with_cmyk_pixels():
    fake_cmyk_icc = SRGB[:16] + b"CMYK" + SRGB[20:]
    image, ext = _convert(_encode("TIFF", Image.new("CMYK", (8, 8)), icc_profile=fake_cmyk_icc))
    assert ext == ".png" and image.mode == "RGB" and "icc_profile" not in image.info


def test_oversized_xmp_is_dropped_but_exif_kept():
    big_xmp = b'<x:xmpmeta xmlns:x="adobe:ns:meta/">' + b"x" * 100_000 + b"</x:xmpmeta>"
    image, ext = _convert(_encode("WEBP", quality=90, exif=_exif().tobytes(), xmp=big_xmp))
    assert ext == ".jpg" and "xmp" not in image.info
    _assert_metadata(image)


def test_16_bit_gray_tiff_stays_16_bit():
    arr = (np.arange(64 * 64, dtype=np.uint16) * 16).reshape(64, 64)
    image, ext = _convert(_encode("TIFF", Image.fromarray(arr)))
    assert ext == ".png" and image.mode.startswith("I")
    assert np.array_equal(np.asarray(image).astype(np.uint16), arr)
