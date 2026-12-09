"""분류된 동전 후보를 화면 표시용 이미지에 그린다."""

from __future__ import annotations

import cv2

from coin_app.classification import ClassifiedCoin
from coin_app.detection import ImageArray, to_grayscale


def annotate_classified_coins(
    image: ImageArray, coins: list[ClassifiedCoin]
) -> ImageArray:
    """액면 또는 검토 표식을 그린 BGR 미리보기 이미지를 반환한다."""
    to_grayscale(image)
    if image.ndim == 2:
        annotated = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.shape[2] == 4:
        annotated = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    else:
        annotated = image.copy()

    for coin in coins:
        candidate = coin.candidate
        is_uncertain = coin.denomination is None
        color = (0, 140, 220) if is_uncertain else (40, 180, 40)
        label = "검토" if is_uncertain else f"{coin.denomination}원"
        center = (candidate.center_x, candidate.center_y)
        cv2.circle(annotated, center, candidate.radius, color, 3)
        cv2.putText(
            annotated,
            label,
            (candidate.center_x + candidate.radius // 2, candidate.center_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            color,
            2,
            cv2.LINE_AA,
        )
    return annotated
