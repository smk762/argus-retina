"""Property tests for the two image decoders (#75): ``guard.decode_image`` (SingGuard's base64 request image, through
Pillow) and ``sidecar.decode_bgr`` (every detector's multipart image, through OpenCV).

Both read bytes a caller sent. Whatever those are, the decoder answers an image inside its limits or raises its one
documented error (``ValueError``, ``UnreadableImage``), which the routes answer as the caller's mistake (a 400, a
422). Any other exception would be a 500. The damaged inputs start from real encoded images, since random bytes never get past a decoder's first check.
"""

from __future__ import annotations

import base64
import io
from unittest import mock

import cv2
import numpy as np
import pytest
from hypothesis import example, given
from hypothesis import strategies as st
from PIL import Image

from argus_retina import sidecar
from argus_retina.guard import decode_image
from argus_retina.sidecar import UnreadableImage, decode_bgr

# Pillow warns about each damaged tag it skips; the damaged files here are deliberate.
pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")

# Sideways and mirrored EXIF orientations swap width and height once the image is upright.
TURNED = {5, 6, 7, 8}


def encode(
    size: tuple[int, int], fmt: str, mode: str = "RGB", orientation: int | None = None, frames: int = 1
) -> bytes:
    """A *size* image of *mode* as *fmt* bytes, with a gradient so a codec has something to compress."""
    width, height = size
    ramp = np.linspace(0, 255, width * height, dtype=np.uint8).reshape(height, width)
    image = Image.fromarray(ramp, "L").convert(mode)
    save: dict = {}
    if orientation is not None:
        exif = Image.Exif()
        exif[0x0112] = orientation
        save["exif"] = exif
    if frames > 1:
        save.update(save_all=True, append_images=[image.copy() for _ in range(frames - 1)])
        if fmt == "GIF":  # identical frames would be merged into one
            save["append_images"] = [Image.new(mode, size, i + 1) for i in range(frames - 1)]
    out = io.BytesIO()
    image.save(out, fmt, **save)
    return out.getvalue()


# format -> the modes it stores
FORMATS = {
    "PNG": ["L", "RGB", "RGBA", "P", "1", "LA", "I;16"],
    "JPEG": ["L", "RGB", "CMYK"],
    "BMP": ["L", "RGB", "P"],
    "GIF": ["L", "P"],
    "WEBP": ["RGB", "RGBA"],
    "TIFF": ["L", "RGB", "RGBA", "1", "I;16"],
}
sizes = st.tuples(st.integers(1, 40), st.integers(1, 40))


@st.composite
def encoded_images(draw, oriented=("JPEG", "PNG", "WEBP", "TIFF")) -> tuple[bytes, tuple[int, int], int | None]:
    """A valid single-frame image: its bytes, its stored size, and its orientation tag when it has one (only the
    *oriented* formats are given one)."""
    fmt = draw(st.sampled_from(sorted(FORMATS)))
    mode = draw(st.sampled_from(FORMATS[fmt]))
    size = draw(sizes)
    orientation = draw(st.one_of(st.none(), st.integers(1, 8))) if fmt in oriented else None
    return encode(size, fmt, mode, orientation), size, orientation


# A small corpus to damage: every format, with EXIF, an alpha channel, a palette and several frames among them.
CORPUS = [
    encode((9, 7), "PNG", "RGB"),
    encode((9, 7), "PNG", "P"),
    encode((5, 12), "PNG", "RGBA", orientation=6),
    encode((16, 16), "JPEG", "RGB"),
    encode((17, 9), "JPEG", "L", orientation=8),
    encode((8, 8), "JPEG", "CMYK"),
    encode((6, 6), "BMP", "RGB"),
    encode((6, 6), "GIF", "P"),
    encode((6, 6), "GIF", "P", frames=3),
    encode((8, 5), "WEBP", "RGB"),
    encode((8, 5), "WEBP", "RGB", orientation=6),  # its EXIF block has no checksum, so damage reaches the reader
    encode((8, 5), "WEBP", "RGBA", frames=2),
    encode((7, 7), "TIFF", "RGB", orientation=3),
    encode((7, 7), "TIFF", "L", frames=2),
]
edits = st.lists(
    st.tuples(
        st.sampled_from(["set", "insert", "delete", "truncate", "repeat"]), st.integers(0, 4096), st.binary(max_size=4)
    ),
    max_size=6,
)


def damage(data: bytes, changes: list[tuple[str, int, bytes]]) -> bytes:
    raw = bytearray(data)
    for kind, where, new in changes:
        at = where % (len(raw) + 1)
        if kind == "set":
            raw[at : at + len(new)] = new
        elif kind == "insert":
            raw[at:at] = new
        elif kind == "delete":
            del raw[at : at + 1 + len(new)]
        elif kind == "truncate":
            del raw[at:]
        else:
            raw[at:at] = raw[at : at + 8 * (1 + len(new))]
    return bytes(raw)


damaged_images = st.builds(damage, st.sampled_from(CORPUS), edits)
any_bytes = st.one_of(st.binary(max_size=64), damaged_images)


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


# ── guard.decode_image ──────────────────────────────────────────────────────

any_text = st.text(st.characters(codec="utf-8", exclude_categories=["Cs"]), max_size=80)
# Small limits, so a damaged header that declares a large image is refused instead of allocated.
edges = st.integers(1, 64)
pixel_limits = st.integers(1, 4096)


def assert_within(image: Image.Image, max_edge: int, max_pixels: int) -> None:
    width, height = image.size
    assert 1 <= width <= max_edge and 1 <= height <= max_edge
    assert width * height <= max_pixels
    assert image.im is not None  # decoded, not a lazy file handle
    assert getattr(image, "n_frames", 1) == 1


# Damaged files that got past the decoder as something other than a ValueError (#75), as base64: what Pillow raised
# while counting the frames, reading the pixels or turning the image upright.
DAMAGED = [
    # a PNG with a chunk cut short (SyntaxError)
    "iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAAAAABX3VL4AAAAAElEQVR4nGNgCGVY9R8AA60B/2f7ygkAAAAASUVORK5CYII=",
    # a GIF that ends before its second frame (IndexError), and inside that frame's header (struct.error)
    "R0lGODdhAgACAIEAAAAAAFVVVaqqqv///ywAAAAAAgACAAAIBwABBBAwICAAIQ==",
    "R0lGODdhAgACAIEAAAAAAFVVVaqqqv///ywAAAAAAgACAAAIBwABBBAwICAAIfkEAQAAAAAs",
    # a TIFF whose next-frame offset points nowhere (TypeError)
    "SUkqAAgAAAAJAAABBAABAAAAAgAAAAEBBAABAAAAAgAAAAIBAwABAAAACAAAAAMBAwABAAAAAQAAAAYBAwABAAAAAQAAABEBBAABAAAAegAAABYB"
    "BAABAAAAAgAAABcBBAABAAAABAAAABwBAwABAAAAAQAAAIgAAAA=",
    # a TIFF whose second frame is cut short (SyntaxError)
    "SUkqAAgAAAAJAAABBAABAAAAAgAAAAEBBAABAAAAAgAAAAIBAwABAAAACAAAAAMBAwABAAAAAQAAAAYBAwABAAAAAQAAABEBBAABAAAAegAAABYB"
    "BAABAAAAAgAAABcBBAABAAAABAAAABwBAwABAAAAAQAAAIgAAAAAVar/AABJSSoACAAAAAkAAAEEAAEAAAACAAAAAQEEAAEAAAACAAAA",
    # a TIFF whose second frame has no photometric tag (KeyError)
    "SUkqAAgAAAAJAAABBAABAAAAAgAAAAEBBAABAAAAAgAAAAIBAwABAAAACAAAAAMBAwABAAAAAQAAAAYBAwABAAAAAQAAABEBBAABAAAAegAAABYB"
    "BAABAAAAAgAAABcBBAABAAAABAAAABwBAwABAAAAAQAAAIgAAAAAVar/AABJSSoACAAAAAkAAAEEAAEAAAACAAAAAQEEAAEAAAACAAAAAgEDAAEA"
    "AAAIAAAAAwEDAAEAAAAAAAAGAQMAAQAAAAEAAAARAQQAAQAAAPoAAAAWAQQAAQAAAAIAAAAXAQQAAQAAAAQAAAAcAQMAAQAAAAEAAAAAAAAAAFWq"
    "/wAA",
    # a PNG and a WebP whose EXIF block is not EXIF (SyntaxError, from reading the orientation)
    "iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAAAAABX3VL4AAAAEWVYSWZub3QgYSBUSUZGIGhlYWRlcmrSq+IAAAAOSURBVHicY2RnYGJgAAAANQAL"
    "pFpEuwAAAABJRU5ErkJggg==",
    "UklGRkoAAABXRUJQVlA4WAoAAAAIAAAAAQAAAQAAVlA4TBEAAAAvAUAAAAfQgx70oP+BiOh/AABFWElGEQAAAG5vdCBhIFRJRkYgaGVhZGVyAA==",
]


def pinned(test):
    for encoded in DAMAGED:
        test = example(encoded=encoded, max_edge=8, max_pixels=64)(test)
    return test


@pytest.mark.parametrize("encoded", DAMAGED)
def test_each_pinned_damaged_file_is_a_value_error(encoded: str) -> None:
    with pytest.raises(ValueError):
        decode_image(encoded)


@given(
    encoded=st.one_of(
        any_text,
        any_text.map(lambda t: "data:image/png;base64," + t),
        any_bytes.map(b64),
        any_bytes.map(lambda raw: "data:;base64," + b64(raw)),
        st.tuples(any_bytes.map(b64), st.integers(0, 200), any_text).map(lambda p: p[0][: p[1]] + p[2] + p[0][p[1] :]),
    ),
    max_edge=edges,
    max_pixels=pixel_limits,
)
@example(encoded="", max_edge=8, max_pixels=64)
@example(encoded="data:", max_edge=8, max_pixels=64)
@example(encoded="é", max_edge=8, max_pixels=64)
@example(encoded="====", max_edge=8, max_pixels=64)
@pinned
def test_decode_image_answers_a_bounded_image_or_a_value_error(encoded, max_edge, max_pixels) -> None:
    try:
        image = decode_image(encoded, max_pixels=max_pixels, max_edge=max_edge)
    except ValueError:
        return
    assert_within(image, max_edge, max_pixels)


@given(image=encoded_images(), max_edge=edges, max_pixels=pixel_limits, as_url=st.booleans(), wrap=st.integers(0, 76))
# A 16-bit grayscale PNG shrunk 2x or more: Pillow refused to resize the I;16 mode ("image has wrong mode").
@example(image=(encode((1, 4), "PNG", "I;16"), (1, 4), None), max_edge=1, max_pixels=4, as_url=False, wrap=0)
def test_a_valid_image_decodes_upright_within_the_edge_and_pixel_limits(
    image, max_edge, max_pixels, as_url, wrap
) -> None:
    data, (width, height), orientation = image
    text = b64(data)
    if wrap:  # base64 from a mail-style encoder: line breaks every *wrap* characters
        text = "\n".join(text[i : i + wrap] for i in range(0, len(text), wrap))
    encoded = ("data:image/x;base64," if as_url else "  ") + text + "\n"
    if width * height > max_pixels:
        with pytest.raises(ValueError):
            decode_image(encoded, max_pixels=max_pixels, max_edge=max_edge)
        return
    out = decode_image(encoded, max_pixels=max_pixels, max_edge=max_edge)
    assert_within(out, max_edge, max_pixels)
    upright = (height, width) if orientation in TURNED else (width, height)
    if max(upright) <= max_edge:
        assert out.size == upright  # small enough: as stored, turned upright
    else:
        # Scaled so the long side is exactly the limit, the other side in proportion (to the pixel).
        long_side, short_side = max(upright), min(upright)
        assert max(out.size) == max_edge
        assert abs(min(out.size) - max(1.0, short_side * max_edge / long_side)) <= 1
        assert out.size[0] >= out.size[1] if upright[0] > upright[1] else out.size[0] <= out.size[1]


@given(
    fmt=st.sampled_from(["GIF", "WEBP", "TIFF", "PNG"]),
    size=sizes,
    frames=st.integers(2, 4),
    max_edge=edges,
)
def test_an_image_with_more_than_one_frame_is_refused(fmt, size, frames, max_edge) -> None:
    mode = "P" if fmt == "GIF" else "RGB"
    data = encode(size, fmt, mode, frames=frames)
    with Image.open(io.BytesIO(data)) as stored:
        if getattr(stored, "n_frames", 1) < 2:  # the encoder folded the frames into one
            return
    with pytest.raises(ValueError):
        decode_image(b64(data), max_edge=max_edge)


@given(
    fmt=st.sampled_from(["PNG", "TIFF"]),
    pixels=st.lists(st.integers(0, 65535), min_size=1, max_size=64),
    max_edge=edges,
)
@example(fmt="PNG", pixels=[0, 257, 40000, 65535], max_edge=2048)
def test_a_16_bit_grayscale_image_is_scaled_to_8_bits_not_clipped(fmt, pixels, max_edge) -> None:
    out = io.BytesIO()
    Image.fromarray(np.array([pixels], np.uint16)).save(out, fmt)
    image = decode_image(b64(out.getvalue()), max_edge=max_edge)
    assert image.mode == "L"
    if len(pixels) <= max_edge:  # not resampled: each value is the 16-bit one scaled to 0-255
        assert [image.getpixel((x, 0)) for x in range(len(pixels))] == [round(v / 257) for v in pixels]
    else:
        assert max(image.size) == max_edge


# ── sidecar.decode_bgr ──────────────────────────────────────────────────────


def assert_bgr(mat: np.ndarray) -> None:
    assert mat.ndim == 3 and mat.shape[2] == 3 and mat.dtype == np.uint8
    assert mat.shape[0] >= 1 and mat.shape[1] >= 1
    assert mat.shape[0] * mat.shape[1] <= sidecar.MAX_PIXELS


@given(any_bytes)
@example(b"")
@example(b"not an image")
@example(b"\x89PNG\r\n\x1a\n")
def test_decode_bgr_answers_three_channel_bgr_or_unreadable_image(data: bytes) -> None:
    try:
        mat = decode_bgr(data)
    except UnreadableImage:
        return
    except cv2.error as exc:
        # Only the server running out of memory passes through as itself (a 500, not the caller's fault).
        assert exc.code == cv2.Error.StsNoMem
        return
    assert_bgr(mat)


# The formats that carry orientation as EXIF metadata. A TIFF's own Orientation tag is left out: OpenCV's TIFF reader
# turns the image by it whatever flag it is given, so a TIFF tagged 5 to 8 comes back with its sides swapped.
EXIF_FORMATS = ("JPEG", "PNG", "WEBP")


@given(image=encoded_images(oriented=EXIF_FORMATS))
def test_decode_bgr_keeps_the_stored_size_and_ignores_exif_rotation(image) -> None:
    data, (width, height), _orientation = image
    mat = decode_bgr(data)
    assert_bgr(mat)
    assert mat.shape == (height, width, 3)  # stored pixel order: an EXIF orientation turns nothing


@given(image=encoded_images(oriented=EXIF_FORMATS), budget=st.integers(1, 1600))
def test_a_decoded_image_over_the_pixel_budget_is_unreadable(image, budget) -> None:
    data, (width, height), _orientation = image
    with mock.patch.object(sidecar, "MAX_PIXELS", budget):
        if width * height > budget:
            with pytest.raises(UnreadableImage):
                decode_bgr(data)
        else:
            assert decode_bgr(data).shape == (height, width, 3)
