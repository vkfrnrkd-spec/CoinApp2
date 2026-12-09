from pathlib import Path

import cv2
import numpy as np
import pytest

from coin_app.answers import load_coin_answers
from coin_app.detection import annotate_coin_candidates, detect_coin_candidates


PROJECT_ROOT = Path(__file__).resolve().parents[1]
COIN_IMAGE_DIR = PROJECT_ROOT / "sample_images" / "coins"


def test_candidate_count_matches_each_coin_example_answer() -> None:
    answers = load_coin_answers(COIN_IMAGE_DIR / "answers.csv")

    for answer in answers:
        image_path = COIN_IMAGE_DIR / answer.file
        image = cv2.imread(str(image_path))
        assert image is not None, f"이미지를 읽을 수 없습니다: {image_path}"

        candidates = detect_coin_candidates(image)

        assert len(candidates) == answer.count, answer.file


def test_candidate_annotation_returns_a_colored_preview() -> None:
    image = np.zeros((100, 100), dtype=np.uint8)

    annotated = annotate_coin_candidates(image, [])

    assert annotated.shape == (100, 100, 3)


def test_candidate_detection_rejects_too_small_images() -> None:
    image = np.zeros((32, 32, 3), dtype=np.uint8)

    with pytest.raises(ValueError, match="최소 64픽셀"):
        detect_coin_candidates(image)
