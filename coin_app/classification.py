"""OpenCV 영상 특징으로 동전 후보의 액면을 분류하고 합계를 계산한다."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from coin_app.detection import CoinCandidate, ImageArray, to_grayscale


DENOMINATIONS = (10, 50, 100, 500)


@dataclass(frozen=True)
class ClassifiedCoin:
    candidate: CoinCandidate
    denomination: int | None


@dataclass(frozen=True)
class CoinSummary:
    n_10: int
    n_50: int
    n_100: int
    n_500: int
    total_won: int
    uncertain_count: int


def _coin_crop(
    image: ImageArray, candidate: CoinCandidate
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    gray = to_grayscale(image)
    if image.ndim == 2:
        hsv = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        hsv = cv2.cvtColor(hsv, cv2.COLOR_BGR2HSV)
    elif image.shape[2] == 4:
        hsv = cv2.cvtColor(image, cv2.COLOR_BGRA2HSV)
    else:
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    half_size = max(1, round(candidate.radius * 0.65))
    x0 = max(0, candidate.center_x - half_size)
    y0 = max(0, candidate.center_y - half_size)
    x1 = min(gray.shape[1], candidate.center_x + half_size + 1)
    y1 = min(gray.shape[0], candidate.center_y + half_size + 1)
    gray_crop = gray[y0:y1, x0:x1]
    hsv_crop = hsv[y0:y1, x0:x1]

    yy, xx = np.ogrid[y0:y1, x0:x1]
    face_mask = (
        (xx - candidate.center_x) ** 2 + (yy - candidate.center_y) ** 2
        <= (candidate.radius * 0.58) ** 2
    )
    return gray_crop, hsv_crop, face_mask


def classify_coin_candidate(
    image: ImageArray, candidate: CoinCandidate
) -> ClassifiedCoin:
    """구리색과 숫자 윤곽의 연결 요소를 사용해 한 후보의 액면을 분류한다."""
    gray_crop, hsv_crop, face_mask = _coin_crop(image, candidate)
    hue = hsv_crop[:, :, 0]
    saturation = hsv_crop[:, :, 1]
    value = hsv_crop[:, :, 2]
    copper_pixels = (
        (hue >= 5)
        & (hue <= 24)
        & (saturation >= 70)
        & (value >= 55)
        & face_mask
    )
    copper_ratio = float(np.count_nonzero(copper_pixels) / np.count_nonzero(face_mask))
    if copper_ratio >= 0.2:
        return ClassifiedCoin(candidate, 10)

    _, binary = cv2.threshold(
        gray_crop, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    component_count, _, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
    min_area = max(40, round(candidate.radius**2 * 0.035))
    glyphs = [
        tuple(map(int, stat))
        for stat in stats[1:component_count]
        if stat[cv2.CC_STAT_AREA] >= min_area
    ]
    glyphs.sort(key=lambda stat: stat[cv2.CC_STAT_LEFT])

    if len(glyphs) == 2:
        return ClassifiedCoin(candidate, 50)
    if len(glyphs) == 3:
        area_ratio = min(glyph[cv2.CC_STAT_AREA] for glyph in glyphs) / max(
            glyph[cv2.CC_STAT_AREA] for glyph in glyphs
        )
        if area_ratio <= 0.70:
            return ClassifiedCoin(candidate, 100)
        if area_ratio >= 0.75:
            return ClassifiedCoin(candidate, 500)
    return ClassifiedCoin(candidate, None)


def summarize_coins(coins: list[ClassifiedCoin]) -> CoinSummary:
    """분류된 동전의 개수와 합계를 계산하고 미확정 후보 수를 보존한다."""
    counts = {denomination: 0 for denomination in DENOMINATIONS}
    uncertain_count = 0
    for coin in coins:
        if coin.denomination is None:
            uncertain_count += 1
        elif coin.denomination in counts:
            counts[coin.denomination] += 1
        else:
            raise ValueError(f"지원하지 않는 액면입니다: {coin.denomination}")

    total_won = sum(
        denomination * count for denomination, count in counts.items()
    )
    return CoinSummary(
        n_10=counts[10],
        n_50=counts[50],
        n_100=counts[100],
        n_500=counts[500],
        total_won=total_won,
        uncertain_count=uncertain_count,
    )
