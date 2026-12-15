"""Camera geometry and pixel conversion for openpilot VisionIPC."""

from math import atan, degrees
from typing import Protocol

import cv2
import numpy as np

WIDTH = 1928
HEIGHT = 1208
NARROW_FOV = degrees(2 * atan(WIDTH / (2 * 2648)))
WIDE_FOV = degrees(2 * atan(WIDTH / (2 * 567)))


class _BgraImage(Protocol):
    width: int
    height: int
    raw_data: bytes


def to_nv12(
    image: _BgraImage, layout: tuple[int, int, int, int], *, upscale: bool = False
) -> bytes:
    """Convert a CARLA BGRA frame to the requested padded NV12 layout."""
    width, height = image.width, image.height
    if any(not isinstance(value, int) or value <= 0 or value % 2 for value in (width, height)):
        raise ValueError("NV12 requires positive, even image dimensions")
    if upscale:
        width *= 2
        height *= 2
    if (
        not isinstance(layout, tuple)
        or len(layout) != 4
        or any(type(value) is not int for value in layout)
    ):
        raise ValueError("NV12 layout requires four integers")
    stride, y_height, uv_height, size = layout
    if stride < width or y_height < height or uv_height < height // 2:
        raise ValueError("NV12 layout is too small for the image")
    plane_size = stride * (y_height + uv_height)
    if size < plane_size:
        raise ValueError("NV12 buffer size is too small for the planes")

    try:
        raw_data = memoryview(image.raw_data)
    except (TypeError, ValueError) as error:
        raise ValueError("BGRA data must be a contiguous byte buffer") from error
    if raw_data.itemsize != 1 or not raw_data.c_contiguous:
        raise ValueError("BGRA data must be a contiguous byte buffer")
    if raw_data.nbytes != image.width * image.height * 4:
        raise ValueError("BGRA data must have four bytes per pixel")

    bgra = np.frombuffer(raw_data, dtype=np.uint8).reshape(image.height, image.width, 4)
    if upscale:
        bgra = cv2.resize(bgra, (width, height), interpolation=cv2.INTER_LINEAR)
    i420 = cv2.cvtColor(bgra, cv2.COLOR_BGRA2YUV_I420).ravel()
    y_size = width * height
    u, v = i420[y_size:].reshape(2, height // 2, width // 2)

    nv12 = np.zeros(size, dtype=np.uint8)
    rows = nv12[:plane_size].reshape(y_height + uv_height, stride)
    rows[:height, :width] = i420[:y_size].reshape(height, width)
    uv_rows = rows[y_height : y_height + height // 2, :width]
    uv_rows[:, 0::2] = u
    uv_rows[:, 1::2] = v
    return nv12.tobytes()
