"""Decodes images into patch-aligned uint8 RGB, as each family's tower takes them."""

import base64
import hashlib
import io
import itertools
import math
import re
import struct
import threading
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import partial

from .lru import LRUCache

PATCH = 16
MERGE = 2
FACTOR = PATCH * MERGE
INKLING_PATCH = 20
INKLING_FACTOR = INKLING_PATCH * MERGE
MUSE_PATCH = 14
MUSE_FACTOR = MUSE_PATCH * MERGE
PIXTRAL_PATCH = 14
PIXTRAL_FACTOR = PIXTRAL_PATCH * MERGE
# The longer side of the largest image, a larger one's once it is resized.
PIXTRAL_SIDE = 1540
# The normalization of its pixels, which the engine applies.
PIXTRAL_MEAN = (0.48145466, 0.4578275, 0.40821073)
PIXTRAL_STD = (0.26862954, 0.26130258, 0.27577711)
# DeepSeek-V4.1 视觉编码器参数：14 像素分块，3x3 对齐器下采样，每张图最多 1024 个语言 token。
DEEPSEEK41_PATCH = 14
DEEPSEEK41_DOWNSAMPLE = 3
DEEPSEEK41_MAX_TOKENS = 1024
DEEPSEEK41_MIN_PIXELS = 295_936
DEEPSEEK41_PAD_COLOR = (127, 127, 127)
# The 8-pixel checkerboard of light and darker grey Inkling's preprocessing
# composites a transparent image onto (transformers' Inkling2ImageProcessor).
CHECKERBOARD = 8
CHECKERBOARD_GREYS = (204, 153)
# Qwen3-VL's shortest_edge floor.
MIN_PIXELS = 65_536
# 16,384 patches, the protocol's per-image ceiling.
MAX_PIXELS = 4_194_304
# The longer side over the shorter, at most (Qwen2-VL's smart resize).
MAX_ASPECT = 200
# Bounds the work of a full-resolution decode, whatever the resized budget.
MAX_SOURCE_PIXELS = 64 * 1024 * 1024
# A JPEG past this decodes reduced, though its decoder still visits every block.
MAX_FULL_JPEG_PIXELS = MAX_SOURCE_PIXELS // 2
# Each scan visits every block, however few bytes it holds: pixels bound only one.
MAX_JPEG_SCANS = 100
MAX_IMAGE_BYTES = 32 * 1024 * 1024
IMAGE_FORMATS = ("JPEG", "PNG", "WEBP", "GIF")


class ImageError(ValueError):
    pass


# Anthropic's words, on which Claude Code replaces the image instead of failing.
UNPROCESSABLE = "Could not process image"


@dataclass(frozen=True, slots=True)
class PreparedImage:
    grid_height: int
    grid_width: int
    pixels: bytes
    digest_lo: int
    digest_hi: int
    # The side of a grid patch in pixels.
    patch: int = PATCH
    # The image's own size before its padding; zero, the whole grid.
    content_height: int = 0
    content_width: int = 0
    # The grids its pixels hold back to back, a temporal group's for a video.
    frames: int = 1
    # The side of the square of merged cells the tower averages into one token.
    pool: int = 1
    # Whether the format's image_break stands between two rows of tokens.
    row_breaks: bool = False
    # Whether the tower takes a whole grid of 14-pixel patches at once, downsampling
    # it three by three: DeepSeek-V4.1 counts those tokens its own way. The patch
    # value cannot stand in, since Muse and Pixtral take 14-pixel patches too.
    whole_grid: bool = False

    @property
    def tokens(self) -> int:
        """Language tokens the image occupies."""
        if self.whole_grid:
            # The aligner's three-by-three downsample, a break after each row,
            # and the image's own delimiters.
            llm_h = math.ceil(self.grid_height / DEEPSEEK41_DOWNSAMPLE)
            llm_w = math.ceil(self.grid_width / DEEPSEEK41_DOWNSAMPLE)
            return llm_h * (llm_w + 1) + 2
        side = MERGE * self.pool
        rows = self.grid_height // side
        return rows * (self.grid_width // side) + (rows - 1) * self.row_breaks

    def placeholders(self, pad: int, separator: int | None) -> list[int]:
        """Those tokens in a prompt, separator between two rows."""
        if not self.row_breaks:
            return [pad] * self.tokens
        row = [pad] * (self.grid_width // (MERGE * self.pool))
        return row + ([separator] + row) * (self.grid_height // (MERGE * self.pool) - 1)


# Taken beside the standard alphabet: whitespace and the URL-safe characters.
_BASE64_ALPHABET = bytes.maketrans(b"-_", b"+/")
_BASE64_WHITESPACE = b" \t\n\r"


def data_url_header(url: str) -> tuple[str, int]:
    """The header and payload offset, without copying the base64 text."""
    end = url.find(",")
    return (url[:end], end + 1) if end >= 0 else (url, len(url))


def decode_base64(encoded: str, start: int = 0) -> bytes:
    """Decodes base64, standard or URL-safe, wrapped or not, padded or not."""
    text = encoded[start:].encode("ascii")
    # Avoid a second full-size copy of an ordinary data URL's payload.
    if any(char in text for char in b"-_" + _BASE64_WHITESPACE):
        text = text.translate(_BASE64_ALPHABET, _BASE64_WHITESPACE)
    text += b"=" * (-len(text) % 4)
    return base64.b64decode(text, validate=True)


def base64_limit(size: int) -> int:
    """The longest base64 text of `size` bytes: padded, and wrapped at 76 columns."""
    characters = 4 * ((size + 2) // 3)
    return characters + 2 * ((characters + 75) // 76)


def decode_data_url(url) -> bytes:
    if not isinstance(url, str) or not url.startswith("data:"):
        raise ImageError("only data: image URLs are supported")
    header, start = data_url_header(url)
    if ";base64" not in header:
        raise ImageError("image data URLs must be base64-encoded")
    if len(url) - start > base64_limit(MAX_IMAGE_BYTES):
        raise ImageError("image exceeds the size limit")
    try:
        raw = decode_base64(url, start)
    except (ValueError, TypeError) as error:
        raise ImageError("image data URL is not valid base64") from error
    if len(raw) > MAX_IMAGE_BYTES:
        raise ImageError("image exceeds the size limit")
    return raw


def max_patches(max_pixels: int) -> int:
    """The most patches within max_pixels: a multiple of 4, as sides are merge units."""
    return max_pixels // (PATCH * PATCH) // 4 * 4


def smart_resize(height: int, width: int, max_pixels: int) -> tuple[int, int]:
    """Qwen2-VL's smart resize: merge-aligned sides within the pixel budget."""
    if max(height, width) / min(height, width) > MAX_ASPECT:
        raise ImageError(f"absolute aspect ratio must be at most {MAX_ASPECT}")
    h_bar = round(height / FACTOR) * FACTOR
    w_bar = round(width / FACTOR) * FACTOR
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(FACTOR, math.floor(height / beta / FACTOR) * FACTOR)
        w_bar = max(FACTOR, math.floor(width / beta / FACTOR) * FACTOR)
    elif h_bar * w_bar < MIN_PIXELS:
        beta = math.sqrt(MIN_PIXELS / (height * width))
        h_bar = math.ceil(height * beta / FACTOR) * FACTOR
        w_bar = math.ceil(width * beta / FACTOR) * FACTOR
    # Upscaling to the minimum can overshoot a small cap, which takes precedence.
    while h_bar * w_bar > max_pixels:
        if h_bar >= w_bar and h_bar > FACTOR:
            h_bar -= FACTOR
        else:
            w_bar -= FACTOR
    return h_bar, w_bar


# A marker that a length follows, or EOI; TEM, RSTn, SOI and reserved ones have none.
_JPEG_SEGMENT = re.compile(rb"\xff[\xc0-\xcf\xd9-\xfe]")


def _jpeg_scans(payload: bytes) -> int:
    """The SOS markers before a JPEG's EOI, stepping over each segment by its length."""
    scans = 0
    position = 2
    while marker := _JPEG_SEGMENT.search(payload, position):
        code = payload[marker.start() + 1]
        if code == 0xD9:
            break
        if code == 0xDA:
            scans += 1
        length = payload[marker.end() : marker.end() + 2]
        position = marker.end() + int.from_bytes(length, "big")
    return scans


def _open(payload: bytes, size: Callable[[int, int], tuple[int, int]]):
    """The image, and what `size` gives its stored sides, asked before any decoding."""
    from PIL import Image

    jpeg = payload.startswith(b"\xff\xd8")
    scans = _jpeg_scans(payload) if jpeg else 0
    if scans > MAX_JPEG_SCANS:
        raise ImageError(UNPROCESSABLE)
    decoded = Image.open(io.BytesIO(payload), formats=IMAGE_FORMATS)
    pixels = decoded.height * decoded.width
    if pixels > MAX_SOURCE_PIXELS:
        raise ImageError(
            f"source image exceeds the pixel limit: {pixels} pixels > "
            f"{MAX_SOURCE_PIXELS}"
        )
    height, width = size(decoded.height, decoded.width)
    if jpeg and pixels > MAX_FULL_JPEG_PIXELS:
        # The blocks visited are bounded, not the scans or the pixels alone.
        if scans * pixels > MAX_JPEG_SCANS * MAX_FULL_JPEG_PIXELS:
            raise ImageError(UNPROCESSABLE)
        decoded.draft("RGB", (width, height))
    elif decoded.mode == "I;16":
        # Pillow's conversion cuts 16-bit gray off at 255 instead of scaling it.
        decoded = decoded.point(lambda value: value / 256)
    return decoded, (height, width)


def _upright(decoded):
    """Turns an image upright in place; whether its sides swapped, by its EXIF tag."""
    from PIL import ExifTags, ImageOps

    stored = decoded.size
    # Outside the try: Pillow raises a decode error only once.
    decoded.load()
    try:
        orientation = decoded.getexif().get(ExifTags.Base.Orientation)
        ImageOps.exif_transpose(decoded, in_place=True)
    except Exception:
        # A malformed tag leaves the stored orientation.
        return decoded.size != stored
    return orientation in (5, 6, 7, 8)


@contextmanager
def _decoding(payload, size):
    """The image upright, the height and width that `size` gives it, and whether it was
    turned. Whatever else fails in the block is UNPROCESSABLE."""
    try:
        decoded, sides = _open(payload, size)
        with decoded:
            turned = _upright(decoded)
            yield decoded, *(reversed(sides) if turned else sides), turned
    except ImageError:
        raise
    except Exception as error:
        raise ImageError(UNPROCESSABLE) from error


def digest(grid_height, grid_width, pixels, content=None):
    """The 128-bit digest of a grid's pixels and, for a padded image, its own size."""
    head = struct.pack("<II", grid_height, grid_width)
    if content is not None:
        head += struct.pack("<II", *content)
    digest = hashlib.sha256(head)
    digest.update(pixels)
    return struct.unpack_from("<QQ", digest.digest())


def _on_white(decoded):
    """An image in RGB, a transparent one composited: its hidden pixels usually store black."""
    from PIL import Image

    if not decoded.has_transparency_data:
        # To convert an image in RGB would copy it.
        return decoded if decoded.mode == "RGB" else decoded.convert("RGB")
    rgba = decoded.convert("RGBA")
    image = Image.new("RGB", rgba.size, (255, 255, 255))
    image.paste(rgba, mask=rgba)
    return image


def prepare(payload: bytes, max_pixels: int = MAX_PIXELS) -> PreparedImage:
    """Decode, convert to RGB, resize into the grid, and digest the pixels."""
    from PIL import Image

    size = partial(smart_resize, max_pixels=max_pixels)
    with _decoding(payload, size) as (decoded, height, width, _):
        image = _on_white(decoded)
        if (image.height, image.width) != (height, width):
            image = image.resize((width, height), Image.Resampling.BICUBIC)
        pixels = image.tobytes()
    grid_height, grid_width = height // PATCH, width // PATCH
    digest_lo, digest_hi = digest(grid_height, grid_width, pixels)
    return PreparedImage(grid_height, grid_width, pixels, digest_lo, digest_hi)


def inkling_size(height: int, width: int, max_pixels: int) -> tuple[int, int]:
    """The image's own size, scaled down only if its padded tokens exceed the budget."""
    tokens = max_patches(max_pixels) // (MERGE * MERGE)

    def fits(first, second):
        return (
            math.ceil(first / INKLING_FACTOR) * math.ceil(second / INKLING_FACTOR)
            <= tokens
        )

    if fits(height, width):
        return height, width
    longer, shorter = max(height, width), min(height, width)

    def scaled(side):
        """The shorter side, scaled as the longer one is to side."""
        return max(1, (shorter * side + longer // 2) // longer)

    # The tokens grow with the longer side: bisect for the largest that fits.
    low, high = 1, longer
    while low < high:
        middle = (low + high + 1) // 2
        if fits(middle, scaled(middle)):
            low = middle
        else:
            high = middle - 1
    return (low, scaled(low)) if height >= width else (scaled(low), low)


def composite_on_checkerboard(rgba):
    """An RGBA image over Inkling's checkerboard, rounded as its processor does."""
    import numpy as np
    from PIL import Image

    values = np.asarray(rgba)
    height, width = values.shape[:2]
    composite = np.empty((height, width, 3), np.uint8)
    columns = (np.arange(width) // CHECKERBOARD)[None, :]
    band = max(1, (1 << 20) // width)
    for top in range(0, height, band):
        rows = (np.arange(top, min(top + band, height)) // CHECKERBOARD)[:, None]
        grey = np.where((rows + columns) % 2 == 0, *CHECKERBOARD_GREYS)
        grey = grey.astype(np.uint32)[..., None]
        part = values[top : top + band].astype(np.uint32)
        alpha = part[..., 3:]
        composite[top : top + band] = (
            part[..., :3] * alpha + grey * (255 - alpha) + 127
        ) // 255
    return Image.fromarray(composite, "RGB")


def prepare_inkling(payload: bytes, max_pixels: int = MAX_PIXELS) -> PreparedImage:
    """An image as Inkling 2 takes it; the encoder reads its zero padding as -1."""
    from PIL import Image

    size = partial(inkling_size, max_pixels=max_pixels)
    with _decoding(payload, size) as (decoded, height, width, _):
        # Resized before it is composited, so that the squares keep their 8 pixels.
        transparent = decoded.has_transparency_data
        image = decoded.convert("RGBA" if transparent else "RGB")
        if (image.height, image.width) != (height, width):
            image = image.resize((width, height), Image.Resampling.BILINEAR)
        if transparent:
            image = composite_on_checkerboard(image)
        grid_height = math.ceil(height / INKLING_FACTOR) * MERGE
        grid_width = math.ceil(width / INKLING_FACTOR) * MERGE
        canvas = Image.new(
            "RGB", (grid_width * INKLING_PATCH, grid_height * INKLING_PATCH)
        )
        canvas.paste(image, (0, 0))
        pixels = canvas.tobytes()
    digest_lo, digest_hi = digest(grid_height, grid_width, pixels, (height, width))
    return PreparedImage(
        grid_height,
        grid_width,
        pixels,
        digest_lo,
        digest_hi,
        INKLING_PATCH,
        height,
        width,
    )


def nearest_grid(height: int, width: int, side: int, cells: int):
    """Muse's smart_resize in rows and columns; None if one row exceeds `cells`."""
    # Ties go by the set's order, as in the reference: keep its expression.
    rows, columns = height / side, width / side
    ratio = columns / rows
    if rows * columns > cells:
        rows = (cells / ratio) ** 0.5
        columns = rows * ratio
    grids = list(
        set(
            itertools.product(
                [math.floor(rows), math.ceil(rows)],
                [math.floor(columns), math.ceil(columns)],
            )
        )
    )
    grids = [grid for grid in grids if min(grid) >= 1 and grid[0] * grid[1] <= cells]
    if not grids:
        return None
    return min(grids, key=lambda grid: abs(grid[0] / grid[1] - height / width))


def muse_size(height: int, width: int, max_pixels: int) -> tuple[int, int]:
    """The size in whole 28-pixel tokens within the token budget."""
    tokens = max_patches(max_pixels) // (MERGE * MERGE)
    grid = nearest_grid(height, width, MUSE_FACTOR, tokens)
    if grid is None:
        raise ImageError(
            f"image is too narrow: one row of {MUSE_FACTOR}-pixel tokens along "
            f"it exceeds the limit of {tokens} tokens an image"
        )
    rows, columns = grid
    return rows * MUSE_FACTOR, columns * MUSE_FACTOR


def prepare_muse(payload: bytes, max_pixels: int = MAX_PIXELS) -> PreparedImage:
    """An image as Muse Glimmer takes it; transparent pixels show their colour."""
    from PIL import Image

    stored = []

    def size(height, width):
        """The larger of the stored and the turned sides' grids, on each side."""
        stored[:] = height, width
        sizes = (
            muse_size(height, width, max_pixels),
            muse_size(width, height, max_pixels)[::-1],
        )
        return tuple(map(max, *sizes))

    with _decoding(payload, size) as (decoded, _, _, turned):
        height, width = muse_size(*(reversed(stored) if turned else stored), max_pixels)
        image = decoded.convert("RGB")
        if (image.height, image.width) != (height, width):
            image = image.resize((width, height), Image.Resampling.LANCZOS)
        pixels = image.tobytes()
    grid_height, grid_width = height // MUSE_PATCH, width // MUSE_PATCH
    digest_lo, digest_hi = digest(grid_height, grid_width, pixels)
    return PreparedImage(
        grid_height, grid_width, pixels, digest_lo, digest_hi, MUSE_PATCH
    )


def pixtral_size(height: int, width: int, max_pixels: int) -> tuple[int, int]:
    """The size in whole 28-pixel tokens that cover the image, its longer side at most
    PIXTRAL_SIDE, or less where the tokens would exceed the budget."""
    tokens = max_patches(max_pixels) // (MERGE * MERGE)
    for side in range(PIXTRAL_SIDE, 0, -PIXTRAL_FACTOR):
        ratio = max(height, width) / side
        if ratio > 1:
            sides = [max(round(edge / ratio), 1) for edge in (height, width)]
        else:
            sides = [height, width]
        rows, columns = (math.ceil(edge / PIXTRAL_FACTOR) for edge in sides)
        if rows * columns <= tokens:
            break
    return rows * PIXTRAL_FACTOR, columns * PIXTRAL_FACTOR


def average_rows(values, size: int):
    """values, uint8 or float32, resampled to `size` rows, each the mean of the part of
    the rows it covers, as OpenCV's INTER_AREA."""
    import numpy as np

    source = len(values)
    # Where each new row begins: a row of values, and how far into it.
    first, past = np.divmod(np.arange(size + 1) * source, size)
    share = (past / size).astype(np.float32).reshape(-1, *[1] * (values.ndim - 1))
    cut = values[np.minimum(first, source - 1)] * share
    sums = np.add.reduceat(values, first[:-1], axis=0, dtype=np.float32)
    # reduceat gives a run of no rows its first one.
    sums[first[1:] == first[:-1]] = 0
    return (sums + cut[1:] - cut[:-1]) * np.float32(size / source)


def average(values, height: int, width: int):
    """values resampled to a size, the longer side first: the shorter one may grow, at
    the length that the longer one then has."""
    import numpy as np

    if values.shape[1] > values.shape[0]:
        return average(values.swapaxes(0, 1), width, height).swapaxes(0, 1)
    # In strips, as numpy sums bytes from a copy of them all in floats.
    strips = np.array_split(values, values.shape[1] // 256 + 1, axis=1)
    columns = np.hstack([average_rows(strip, height) for strip in strips])
    return average_rows(columns.swapaxes(0, 1), width).swapaxes(0, 1)


def prepare_pixtral(payload: bytes, max_pixels: int = MAX_PIXELS) -> PreparedImage:
    """An image as mistral-common 2 prepares it for Mistral 5, rounded to 8 bits."""
    import numpy as np

    size = partial(pixtral_size, max_pixels=max_pixels)
    with _decoding(payload, size) as (decoded, height, width, _):
        values = np.asarray(_on_white(decoded))
        if values.shape[:2] != (height, width):
            values = np.rint(average(values, height, width))
        pixels = values.astype(np.uint8).tobytes()
    grid_height, grid_width = height // PIXTRAL_PATCH, width // PIXTRAL_PATCH
    digest_lo, digest_hi = digest(grid_height, grid_width, pixels)
    return PreparedImage(
        grid_height,
        grid_width,
        pixels,
        digest_lo,
        digest_hi,
        PIXTRAL_PATCH,
        row_breaks=True,
    )


def _deepseek41_solve_resize_ratio(
    height: int, width: int, patch: int, downsample: int, max_tokens: int
) -> tuple[int, int]:
    """在保持纵横比的前提下，求解不超过 max_tokens 的最大 14 像素对齐输出尺寸（与官方 image_processor.py 一致）。

    参数：
        height: 放缩前的图像高度（像素）。
        width: 放缩前的图像宽度（像素）。
        patch: 视觉分块边长（14）。
        downsample: 对齐器空间下采样倍率（3）。
        max_tokens: 单图允许的最大 LLM token 数。
    返回值：
        (best_height, best_width) 像素尺寸元组（均为 patch 的正整数倍）。
    """
    ratio = height / width
    max_w_float = math.sqrt((max_tokens - 2) / ratio + 0.25) - 0.5
    max_h_float = max_w_float * ratio
    cell = patch * downsample
    if max_w_float < 1.0:
        return max(cell, (max_tokens - 2) // 2 * cell), cell
    if max_h_float < 1.0:
        return cell, max(cell, (max_tokens - 3) * cell)
    beta = min(
        math.floor(max_w_float) * cell / width,
        math.floor(max_h_float) * cell / height,
    )
    return (
        max(patch, math.floor(height * beta / patch) * patch),
        max(patch, math.floor(width * beta / patch) * patch),
    )


def deepseek41_grid(height: int, width: int, max_pixels: int = MAX_PIXELS) -> tuple[int, int]:
    """规划 DeepSeek-V4.1 视觉输入像素尺寸（对齐 14 像素，严格匹配官方 plan_image_grid + safe_resize）。

    参数：
        height: 原图高度（像素）。
        width: 原图宽度（像素）。
        max_pixels: 服务侧像素预算上限。
    返回值：
        (best_height, best_width) 像素尺寸元组（均为 14 的倍数）。
    """
    if height <= 0 or width <= 0:
        raise ImageError("image dimensions must be positive")
    if not MIN_PIXELS <= max_pixels <= MAX_PIXELS:
        raise ImageError("invalid image pixel budget")
    p = DEEPSEEK41_PATCH
    d = DEEPSEEK41_DOWNSAMPLE
    # 默认预算（4M 像素）允许满额 1024 token；更小的服务预算按对齐单元等比缩减 token 上限。
    if max_pixels >= MAX_PIXELS:
        max_tokens = DEEPSEEK41_MAX_TOKENS
    else:
        max_tokens = min(
            DEEPSEEK41_MAX_TOKENS, max(4, max_pixels // ((p * d) * (p * d)))
        )
    w, h = width, height
    if 0 < w * h < DEEPSEEK41_MIN_PIXELS:
        scale = (DEEPSEEK41_MIN_PIXELS / (w * h)) ** 0.5
        w = max(1, int(w * scale))
        h = max(1, int(h * scale))
    best_w = math.ceil(w / p) * p
    best_h = math.ceil(h / p) * p
    llm_h = math.ceil((best_h // p) / d)
    llm_w = math.ceil((best_w // p) / d)
    if llm_h * (llm_w + 1) + 2 > max_tokens:
        best_h, best_w = _deepseek41_solve_resize_ratio(h, w, p, d, max_tokens)
    return best_h, best_w


def prepare_deepseek41(payload: bytes, max_pixels: int = MAX_PIXELS) -> PreparedImage:
    """按 DeepSeek-V4.1 官方预处理管线解码、扶正、等比填充至 (127, 127, 127) 并计算摘要。

    参数：
        payload: 原始压缩图像字节（JPEG/PNG/WEBP/GIF）。
        max_pixels: 服务侧像素预算上限。
    返回值：
        对齐到 14 像素网格的 PreparedImage 对象。
    """
    from PIL import Image, ImageOps

    try:
        with Image.open(io.BytesIO(payload), formats=IMAGE_FORMATS) as decoded:
            if decoded.height * decoded.width > MAX_SOURCE_PIXELS:
                raise ImageError("source image exceeds the pixel limit")
            _upright(decoded)
            if decoded.has_transparency_data:
                rgba = decoded.convert("RGBA")
                image = Image.new("RGB", rgba.size, (255, 255, 255))
                image.paste(rgba, mask=rgba)
            else:
                image = decoded.convert("RGB")
            best_height, best_width = deepseek41_grid(
                image.height, image.width, max_pixels
            )
            image = ImageOps.pad(
                image, (best_width, best_height), color=DEEPSEEK41_PAD_COLOR
            )
            pixels = image.tobytes()
    except ImageError:
        raise
    except Exception as error:
        raise ImageError(UNPROCESSABLE) from error
    grid_height = best_height // DEEPSEEK41_PATCH
    grid_width = best_width // DEEPSEEK41_PATCH
    digest_lo, digest_hi = digest(grid_height, grid_width, pixels)
    return PreparedImage(
        grid_height,
        grid_width,
        pixels,
        digest_lo,
        digest_hi,
        DEEPSEEK41_PATCH,
        whole_grid=True,
    )


@dataclass(frozen=True)
class ImageFormat:
    """How a tower takes images; `defaulted`: its processor's config may be missing."""

    name: str
    patch: int
    prepare: Callable[[bytes, int], PreparedImage]
    defaulted: bool = False
    temporal_patch: int = 1


QWEN_IMAGES = ImageFormat("qwen", PATCH, prepare, temporal_patch=2)
INKLING_IMAGES = ImageFormat("inkling", INKLING_PATCH, prepare_inkling, defaulted=True)
MUSE_IMAGES = ImageFormat("muse", MUSE_PATCH, prepare_muse, temporal_patch=2)
PIXTRAL_IMAGES = ImageFormat("pixtral", PIXTRAL_PATCH, prepare_pixtral)
DEEPSEEK41_IMAGES = ImageFormat(
    "deepseek41", DEEPSEEK41_PATCH, prepare_deepseek41, defaulted=True
)


class ImageCache:
    """Byte-budgeted LRU of prepared images, and descriptions of more without pixels, by
    the text of their data URLs: a known image is not decoded to find it."""

    BUDGET_BYTES = 256 * 1024 * 1024
    DESCRIPTIONS = 4096

    def __init__(self, preparation=prepare, max_pixels=MAX_PIXELS):
        self._prepare = preparation
        self._max_pixels = max_pixels
        self._lock = threading.Lock()
        self._entries = LRUCache(self.BUDGET_BYTES)
        self._descriptions = LRUCache(self.DESCRIPTIONS)

    @staticmethod
    def key(url: str) -> bytes:
        return hashlib.sha256(url.encode("utf-8", "surrogatepass")).digest()

    def prepare(self, url: str, key=None) -> PreparedImage:
        key = key or self.key(url)
        with self._lock:
            prepared = self._entries.get(key)
        prepared = prepared or self._prepare(decode_data_url(url), self._max_pixels)
        with self._lock:
            self._entries.put(key, prepared, len(prepared.pixels))
            self._descriptions.put(key, replace(prepared, pixels=b""), 1)
        return prepared

    def describe(self, url: str) -> PreparedImage:
        """The prepared image without its pixels, which the cache remembers longer."""
        key = self.key(url)
        with self._lock:
            described = self._descriptions.get(key)
        return described or replace(self.prepare(url, key), pixels=b"")

    def stats(self) -> dict:
        with self._lock:
            return {
                "entries": len(self._entries),
                "bytes": self._entries.bytes,
                "budget_bytes": self._entries.budget_bytes,
            }
