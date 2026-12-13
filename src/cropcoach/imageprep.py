"""Turn any photo file into what the models expect: upright RGB, at most MAX_SIDE px per side.

Used by the test-set script and the demo app, so the app sees photos exactly as they were evaluated.
"""

from __future__ import annotations

from PIL import Image, ImageOps

MAX_SIDE = 1024  # GAICD photos are at most 1024 px per side; keep ours on the same scale

try:  # iPhone photos are HEIC by default
    from pillow_heif import register_heif_opener

    register_heif_opener()
    HEIC_OK = True
except ImportError:
    HEIC_OK = False


def open_upright(source) -> Image.Image:
    """Open a path or file-like object, rotate it upright using its EXIF orientation, convert to RGB."""
    with Image.open(source) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def shrink(image: Image.Image, max_side: int = MAX_SIDE) -> Image.Image:
    """A copy with the longest side at most max_side (never enlarged)."""
    out = image.copy()
    out.thumbnail((max_side, max_side), Image.LANCZOS)
    return out


def prepare(source) -> Image.Image:
    """open_upright + shrink: the working image for candidates and scoring."""
    return shrink(open_upright(source))
