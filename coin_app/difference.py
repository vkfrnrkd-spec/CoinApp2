"""두 그림을 정렬한 뒤 OpenCV로 차이 영역을 찾는다."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from coin_app.detection import ImageArray, to_grayscale


@dataclass(frozen=True)
class DifferenceRegion:
    x: int
    y: int
    width: int
    height: int


@dataclass(frozen=True)
class DifferenceResult:
    regions: tuple[DifferenceRegion, ...]
    aligned_second: ImageArray


def detect_difference_regions(
    image_a: ImageArray, image_b: ImageArray
) -> DifferenceResult:
    """B를 A에 회전·이동 정렬하고 차이 후보 상자를 반환한다."""
    gray_a = to_grayscale(image_a)
    gray_b = to_grayscale(image_b)
    if image_a.shape != image_b.shape:
        raise ValueError("두 이미지의 크기와 채널 수가 같아야 합니다.")

    height, width = gray_a.shape
    reference = gray_a.astype(np.float32) / 255.0
    moving = gray_b.astype(np.float32) / 255.0
    transform = np.eye(2, 3, dtype=np.float32)
    criteria = (
        cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
        200,
        1e-7,
    )
    try:
        cv2.findTransformECC(
            reference,
            moving,
            transform,
            cv2.MOTION_EUCLIDEAN,
            criteria,
        )
    except cv2.error as error:
        raise ValueError(f"두 그림을 정렬하지 못했습니다: {error}") from error

    aligned_second = cv2.warpAffine(
        image_b,
        transform,
        (width, height),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
    )
    valid_pixels = cv2.warpAffine(
        np.full((height, width), 255, dtype=np.uint8),
        transform,
        (width, height),
        flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
    )
    valid_pixels = cv2.erode(valid_pixels, np.ones((5, 5), dtype=np.uint8))

    color_difference = cv2.absdiff(image_a, aligned_second).max(axis=2)
    difference_mask = np.where(
        (color_difference > 35) & (valid_pixels > 0), 255, 0
    ).astype(np.uint8)
    difference_mask = cv2.morphologyEx(
        difference_mask,
        cv2.MORPH_CLOSE,
        np.ones((5, 5), dtype=np.uint8),
    )

    component_count, _, stats, _ = cv2.connectedComponentsWithStats(
        difference_mask, connectivity=8
    )
    regions: list[DifferenceRegion] = []
    for stat in stats[1:component_count]:
        x, y, box_width, box_height, area = map(int, stat)
        if area < 80:
            continue
        if x == 0 or y == 0 or x + box_width >= width or y + box_height >= height:
            continue
        regions.append(
            DifferenceRegion(
                x=x,
                y=y,
                width=box_width,
                height=box_height,
            )
        )

    regions.sort(key=lambda region: (region.y, region.x))
    return DifferenceResult(regions=tuple(regions), aligned_second=aligned_second)
