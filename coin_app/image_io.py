"""이미지 바이트를 디스크에 쓰지 않고 메모리에서 디코딩한다."""

from __future__ import annotations

import cv2
import numpy as np

from coin_app.detection import ImageArray


def decode_image_bytes(image_bytes: bytes) -> ImageArray:
    """업로드/카메라 바이트를 BGR 배열로 변환한다."""
    if not image_bytes:
        raise ValueError("이미지 데이터가 비어 있습니다.")

    encoded = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("이미지 형식을 읽을 수 없습니다. PNG 또는 JPEG 파일을 확인하세요.")
    return image
