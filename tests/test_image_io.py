import cv2
import numpy as np
import pytest

from coin_app.image_io import decode_image_bytes


def test_decode_image_bytes_converts_in_memory_png_to_bgr() -> None:
    source = np.zeros((12, 16, 3), dtype=np.uint8)
    success, encoded = cv2.imencode(".png", source)
    assert success

    decoded = decode_image_bytes(encoded.tobytes())

    assert decoded.shape == source.shape
    assert decoded.dtype == np.uint8


def test_decode_image_bytes_reports_invalid_input() -> None:
    with pytest.raises(ValueError, match="형식을 읽을 수 없습니다"):
        decode_image_bytes(b"not an image")
