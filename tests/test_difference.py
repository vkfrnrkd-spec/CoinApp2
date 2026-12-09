from itertools import permutations
from pathlib import Path

import cv2
import pytest

from coin_app.answers import DiffBox, load_diff_answers
from coin_app.difference import DifferenceRegion, detect_difference_regions


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DIFF_IMAGE_DIR = PROJECT_ROOT / "sample_images" / "diff"


def _intersection_over_union(
    expected: DiffBox, detected: DifferenceRegion
) -> float:
    left = max(expected.x, detected.x)
    top = max(expected.y, detected.y)
    right = min(expected.x + expected.width, detected.x + detected.width)
    bottom = min(expected.y + expected.height, detected.y + detected.height)
    intersection = max(0, right - left) * max(0, bottom - top)
    union = (
        expected.width * expected.height
        + detected.width * detected.height
        - intersection
    )
    return intersection / union


def _has_one_to_one_matches(
    expected: tuple[DiffBox, ...], detected: tuple[DifferenceRegion, ...]
) -> bool:
    return any(
        all(_intersection_over_union(target, actual) >= 0.5 for target, actual in zip(expected, ordering, strict=True))
        for ordering in permutations(detected)
    )


def test_difference_boxes_match_both_answer_pairs() -> None:
    answers = load_diff_answers(DIFF_IMAGE_DIR / "answers.csv")

    for answer in answers:
        image_a = cv2.imread(str(DIFF_IMAGE_DIR / f"{answer.pair}_a.png"))
        image_b = cv2.imread(str(DIFF_IMAGE_DIR / f"{answer.pair}_b.png"))
        assert image_a is not None
        assert image_b is not None

        result = detect_difference_regions(image_a, image_b)

        assert len(result.regions) == answer.n_diff, answer.pair
        assert _has_one_to_one_matches(answer.boxes, result.regions), answer.pair
        assert result.aligned_second.shape == image_a.shape


def test_difference_detection_rejects_mismatched_image_sizes() -> None:
    image_a = cv2.imread(str(DIFF_IMAGE_DIR / "diff_01_a.png"))
    image_b = cv2.imread(str(DIFF_IMAGE_DIR / "diff_01_b.png"))
    assert image_a is not None
    assert image_b is not None

    with pytest.raises(ValueError, match="크기와 채널 수"):
        detect_difference_regions(image_a, image_b[:, :-1])
