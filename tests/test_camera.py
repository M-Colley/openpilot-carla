from types import SimpleNamespace

import numpy as np
import pytest

from openpilot_carla.camera import HEIGHT, NARROW_FOV, WIDE_FOV, WIDTH, to_nv12


def test_horizontal_field_of_view():
    assert (WIDTH, HEIGHT) == (1928, 1208)
    assert NARROW_FOV == pytest.approx(40.0, abs=0.02)
    assert WIDE_FOV == pytest.approx(119.07, abs=0.02)


def test_nv12_planes_color_order_and_padding():
    red, green, blue, black = (
        bytes((0, 0, 255, 7)),
        bytes((0, 255, 0, 20)),
        bytes((255, 0, 0, 255)),
        bytes((0, 0, 0, 0)),
    )
    bgra = (red * 2 + green * 2) * 2 + (blue * 2 + black * 2) * 2
    image = SimpleNamespace(width=4, height=4, raw_data=bgra)

    nv12 = to_nv12(image, (8, 6, 4, 88))

    assert nv12 == (
        bytes((82, 82, 145, 145, 0, 0, 0, 0)) * 2
        + bytes((41, 41, 16, 16, 0, 0, 0, 0)) * 2
        + bytes(16)
        + bytes((90, 240, 54, 34, 0, 0, 0, 0))
        + bytes((240, 110, 128, 128, 0, 0, 0, 0))
        + bytes(24)
    )


def test_tightly_packed_nv12():
    image = SimpleNamespace(width=2, height=2, raw_data=bytes(16))
    assert to_nv12(image, (2, 2, 1, 6)) == bytes((16, 16, 16, 16, 128, 128))


def test_remote_stream_is_resized_before_nv12_padding():
    image = SimpleNamespace(width=2, height=2, raw_data=bytes([0, 0, 255, 255]) * 4)
    nv12 = to_nv12(image, (6, 4, 2, 40), upscale=True)
    assert nv12 == (bytes([82] * 4 + [0, 0]) * 4 + bytes([90, 240, 90, 240, 0, 0]) * 2 + bytes(4))


@pytest.mark.parametrize(("width", "height"), [(0, 2), (2, -2), (3, 2), (2, 3), (2.0, 2)])
def test_nv12_rejects_invalid_image_dimensions(width, height):
    image = SimpleNamespace(width=width, height=height, raw_data=bytes(16))
    with pytest.raises(ValueError, match="positive, even"):
        to_nv12(image, (2, 2, 1, 6))


@pytest.mark.parametrize(
    "raw_data",
    [bytes(12), bytes(17), "invalid", memoryview(bytes(32))[::2], np.zeros(4, dtype=np.uint32)],
)
def test_nv12_rejects_invalid_bgra_data(raw_data):
    image = SimpleNamespace(width=2, height=2, raw_data=raw_data)
    with pytest.raises(ValueError, match="BGRA data"):
        to_nv12(image, (2, 2, 1, 6))


@pytest.mark.parametrize(
    "layout",
    [
        None,
        (2, 2, 6),
        (2.0, 2, 1, 6),
        (1, 2, 1, 6),
        (2, 1, 1, 6),
        (2, 2, 0, 6),
        (2, 2, 1, 5),
    ],
)
def test_nv12_rejects_invalid_layout(layout):
    image = SimpleNamespace(width=2, height=2, raw_data=bytes(16))
    with pytest.raises(ValueError, match="NV12"):
        to_nv12(image, layout)


def test_nv12_at_openpilot_resolution():
    # get_nv12_info(1928, 1208) from openpilot's camerad.
    stride, y_height, uv_height, size = 2048, 1216, 608, 4_804_608
    image = SimpleNamespace(width=WIDTH, height=HEIGHT, raw_data=bytes(WIDTH * HEIGHT * 4))

    nv12 = to_nv12(image, (stride, y_height, uv_height, size))

    assert len(nv12) == size
    plane_size = stride * (y_height + uv_height)
    rows = np.frombuffer(nv12, dtype=np.uint8, count=plane_size).reshape(-1, stride)
    assert np.all(rows[:HEIGHT, :WIDTH] == 16)
    assert np.all(rows[y_height : y_height + HEIGHT // 2, :WIDTH] == 128)
    assert not rows[:, WIDTH:].any()
    assert not rows[HEIGHT:y_height].any()
    assert not rows[y_height + HEIGHT // 2 :].any()
    assert nv12[plane_size:] == bytes(size - plane_size)
