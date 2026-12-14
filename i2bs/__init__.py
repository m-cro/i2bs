"""Turn images into Minecraft pixel art built from shelves full of banners."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("i2bs")
except PackageNotFoundError:  # running from a source tree that isn't installed
    __version__ = "0.0.0+unknown"
