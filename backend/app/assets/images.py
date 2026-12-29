"""Reference-image decoding for identity references (FR-VID-11) and image-conditioned assets.

Only PNG and JPEG are accepted. Pillow decodes the image with its decompression-bomb guard
(`Image.MAX_IMAGE_PIXELS`, errors instead of warnings), and the pixels are re-encoded as a plain RGB(A)
PNG: metadata, ICC/EXIF payloads and trailing data are dropped, so the stored file is ours.
"""

from __future__ import annotations

import hashlib
import io
import warnings
from dataclasses import dataclass

from PIL import Image

MAX_PIXELS = 40_000_000  # ≈ 8K × 5K
MAX_SIDE = 8192
MIN_SIDE = 16


class ImageError(Exception):
    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


@dataclass(frozen=True)
class DecodedImage:
    png: bytes
    sha256: str  # hex sha256 of the re-encoded PNG
    width: int
    height: int
    source_format: str  # "png" | "jpeg"


def decode_reference_image(data: bytes) -> DecodedImage:
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        fmt = "png"
    elif data[:3] == b"\xff\xd8\xff":
        fmt = "jpeg"
    else:
        raise ImageError(415, "unsupported_media_type", "Reference images must be PNG or JPEG files.")
    Image.MAX_IMAGE_PIXELS = MAX_PIXELS
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data), formats=["PNG" if fmt == "png" else "JPEG"]) as im:
                w, h = im.size
                if max(w, h) > MAX_SIDE or w * h > MAX_PIXELS:
                    raise ImageError(
                        422, "image_too_large", f"The image is {w}×{h}; the limit is {MAX_SIDE} px a side."
                    )
                if min(w, h) < MIN_SIDE:
                    raise ImageError(
                        422, "invalid_image", f"The image is {w}×{h}; it must be at least {MIN_SIDE} px."
                    )
                im.load()
                mode = "RGBA" if im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info else "RGB"
                rgb = im.convert(mode)
    except ImageError:
        raise
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise ImageError(422, "image_too_large", "The image has too many pixels.") from exc
    except (OSError, ValueError, SyntaxError) as exc:
        raise ImageError(
            422, "invalid_image", "The image could not be decoded (corrupt or truncated file)."
        ) from exc
    out = io.BytesIO()
    rgb.save(out, format="PNG", optimize=False)
    png = out.getvalue()
    return DecodedImage(png, hashlib.sha256(png).hexdigest(), rgb.width, rgb.height, fmt)
