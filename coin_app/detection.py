"""OpenCV로 동전 후보 원을 검출하고 미리보기 이미지를 만든다."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray


ImageArray = NDArray[np.uint8]


@dataclass(frozen=True)
class CoinCandidate:
    center_x: int
    center_y: int
    radius: int


def to_grayscale(image: ImageArray) -> ImageArray:
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("비어 있지 않은 NumPy 이미지가 필요합니다.")
    if image.dtype != np.uint8:
        raise ValueError("이미지 픽셀 형식은 uint8이어야 합니다.")

    if image.ndim == 2:
        return image
    if image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    raise ValueError("이미지는 그레이스케일, BGR 또는 BGRA 형식이어야 합니다.")


def detect_coin_candidates(image: ImageArray) -> list[CoinCandidate]:
    """명암 보정과 Hough 원 검출로 동전 후보의 중심과 반지름을 반환한다."""
    gray = to_grayscale(image)
    height, width = gray.shape
    short_edge = min(height, width)
    if short_edge < 64:
        raise ValueError("이미지의 짧은 변은 최소 64픽셀이어야 합니다.")

    equalized = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    blurred = cv2.GaussianBlur(equalized, (9, 9), 2)
    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=max(1, round(short_edge * 0.128)),
        param1=120,
        param2=30,
        minRadius=max(1, round(short_edge * 0.072)),
        maxRadius=max(2, round(short_edge * 0.145)),
    )
    if circles is None:
        return []

    candidates = [
        CoinCandidate(center_x=int(round(x)), center_y=int(round(y)), radius=int(round(radius)))
        for x, y, radius in circles[0]
    ]
    return sorted(candidates, key=lambda candidate: (candidate.center_y, candidate.center_x))


def annotate_coin_candidates(
    image: ImageArray, candidates: list[CoinCandidate]
) -> ImageArray:
    """후보 원과 번호를 그린 BGR 미리보기 이미지를 반환한다."""
    to_grayscale(image)
    if image.ndim == 2:
        annotated = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.shape[2] == 4:
        annotated = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    else:
        annotated = image.copy()

    for index, candidate in enumerate(candidates, start=1):
        center = (candidate.center_x, candidate.center_y)
        cv2.circle(annotated, center, candidate.radius, (40, 180, 40), 3)
        cv2.circle(annotated, center, 4, (0, 0, 255), -1)
        cv2.putText(
            annotated,
            str(index),
            (candidate.center_x + 8, candidate.center_y - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (40, 80, 220),
            2,
            cv2.LINE_AA,
        )
    return annotated
