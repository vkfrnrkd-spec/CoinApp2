from pathlib import Path

import cv2

from coin_app.answers import load_coin_answers
from coin_app.classification import (
    classify_coin_candidate,
    summarize_coins,
)
from coin_app.detection import detect_coin_candidates


PROJECT_ROOT = Path(__file__).resolve().parents[1]
COIN_IMAGE_DIR = PROJECT_ROOT / "sample_images" / "coins"


def test_denomination_counts_and_totals_match_every_coin_answer() -> None:
    answers = load_coin_answers(COIN_IMAGE_DIR / "answers.csv")

    for answer in answers:
        image_path = COIN_IMAGE_DIR / answer.file
        image = cv2.imread(str(image_path))
        assert image is not None, f"이미지를 읽을 수 없습니다: {image_path}"

        candidates = detect_coin_candidates(image)
        classified = [classify_coin_candidate(image, candidate) for candidate in candidates]
        summary = summarize_coins(classified)

        assert summary.n_10 == answer.n_10, answer.file
        assert summary.n_50 == answer.n_50, answer.file
        assert summary.n_100 == answer.n_100, answer.file
        assert summary.n_500 == answer.n_500, answer.file
        assert summary.total_won == answer.total_won, answer.file
        assert summary.uncertain_count == 0, answer.file
