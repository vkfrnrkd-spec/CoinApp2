from pathlib import Path

import pytest

from coin_app.answers import load_coin_answers, load_diff_answers


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_coin_answers_read_all_examples_and_consistent_totals() -> None:
    answers = load_coin_answers(PROJECT_ROOT / "sample_images" / "coins" / "answers.csv")

    assert len(answers) == 6
    for answer in answers:
        assert answer.count == answer.n_10 + answer.n_50 + answer.n_100 + answer.n_500
        assert answer.total_won == (
            10 * answer.n_10
            + 50 * answer.n_50
            + 100 * answer.n_100
            + 500 * answer.n_500
        )


def test_diff_answers_read_all_pairs_and_boxes() -> None:
    answers = load_diff_answers(PROJECT_ROOT / "sample_images" / "diff" / "answers.csv")

    assert len(answers) == 2
    assert [answer.pair for answer in answers] == ["diff_01", "diff_02"]
    assert all(answer.n_diff == 5 and len(answer.boxes) == 5 for answer in answers)
    assert answers[0].boxes[0].x == 152


def test_coin_answers_reject_total_that_does_not_match_counts(tmp_path: Path) -> None:
    csv_path = tmp_path / "answers.csv"
    csv_path.write_text(
        "file,n_10,n_50,n_100,n_500,count,total_won\n"
        "one.png,1,0,0,0,1,50\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="total_won"):
        load_coin_answers(csv_path)


def test_diff_answers_reject_box_count_that_does_not_match(tmp_path: Path) -> None:
    csv_path = tmp_path / "answers.csv"
    csv_path.write_text(
        "pair,n_diff,boxes\n"
        'sample,2,"1,2,3,4"\n',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="boxes"):
        load_diff_answers(csv_path)


def test_answers_reject_missing_required_column(tmp_path: Path) -> None:
    csv_path = tmp_path / "answers.csv"
    csv_path.write_text("file,count\none.png,1\n", encoding="utf-8")

    with pytest.raises(ValueError, match="필수 CSV 열"):
        load_coin_answers(csv_path)
