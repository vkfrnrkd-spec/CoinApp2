"""예제 정답 CSV를 읽고 형식을 검증한다."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path


COIN_COLUMNS = ("file", "n_10", "n_50", "n_100", "n_500", "count", "total_won")
DIFF_COLUMNS = ("pair", "n_diff", "boxes")
DENOMINATIONS = (10, 50, 100, 500)


@dataclass(frozen=True)
class CoinAnswer:
    file: str
    n_10: int
    n_50: int
    n_100: int
    n_500: int
    count: int
    total_won: int
    note: str


@dataclass(frozen=True)
class DiffBox:
    x: int
    y: int
    width: int
    height: int


@dataclass(frozen=True)
class DiffAnswer:
    pair: str
    n_diff: int
    boxes: tuple[DiffBox, ...]
    note: str


def _read_rows(path: Path, required_columns: tuple[str, ...]) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        columns = reader.fieldnames
        if columns is None:
            raise ValueError(f"{path}: CSV 헤더가 없습니다.")
        if len(columns) != len(set(columns)):
            raise ValueError(f"{path}: 중복된 CSV 열 이름이 있습니다.")

        missing_columns = set(required_columns) - set(columns)
        if missing_columns:
            missing = ", ".join(sorted(missing_columns))
            raise ValueError(f"{path}: 필수 CSV 열이 없습니다: {missing}")

        rows: list[dict[str, str]] = []
        for line_number, row in enumerate(reader, start=2):
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"{path}:{line_number}: 열 개수가 헤더와 다릅니다.")
            rows.append(row)

    if not rows:
        raise ValueError(f"{path}: 정답 행이 없습니다.")
    return rows


def _parse_nonnegative_int(value: str, field: str, path: Path, line_number: int) -> int:
    try:
        parsed = int(value)
    except ValueError as error:
        raise ValueError(
            f"{path}:{line_number}: {field} 값은 정수여야 합니다: {value!r}"
        ) from error
    if parsed < 0:
        raise ValueError(f"{path}:{line_number}: {field} 값은 음수일 수 없습니다.")
    return parsed


def load_coin_answers(path: Path) -> list[CoinAnswer]:
    """동전 정답을 읽고 개수·액면 합계의 일관성을 확인한다."""
    rows = _read_rows(path, COIN_COLUMNS)
    answers: list[CoinAnswer] = []

    for line_number, row in enumerate(rows, start=2):
        counts = {
            denomination: _parse_nonnegative_int(
                row[f"n_{denomination}"], f"n_{denomination}", path, line_number
            )
            for denomination in DENOMINATIONS
        }
        count = _parse_nonnegative_int(row["count"], "count", path, line_number)
        total_won = _parse_nonnegative_int(
            row["total_won"], "total_won", path, line_number
        )
        if count != sum(counts.values()):
            raise ValueError(f"{path}:{line_number}: count와 액면별 개수가 일치하지 않습니다.")
        calculated_total = sum(
            denomination * coin_count for denomination, coin_count in counts.items()
        )
        if total_won != calculated_total:
            raise ValueError(f"{path}:{line_number}: total_won과 계산 금액이 일치하지 않습니다.")
        if not row["file"]:
            raise ValueError(f"{path}:{line_number}: file 값이 비어 있습니다.")

        answers.append(
            CoinAnswer(
                file=row["file"],
                n_10=counts[10],
                n_50=counts[50],
                n_100=counts[100],
                n_500=counts[500],
                count=count,
                total_won=total_won,
                note=row.get("note", ""),
            )
        )

    return answers


def _parse_boxes(value: str, path: Path, line_number: int) -> tuple[DiffBox, ...]:
    boxes: list[DiffBox] = []
    for box_text in value.split(";"):
        parts = box_text.split(",")
        if len(parts) != 4:
            raise ValueError(
                f"{path}:{line_number}: boxes는 x,y,width,height 형식이어야 합니다."
            )
        x, y, width, height = (
            _parse_nonnegative_int(part, "box 좌표/크기", path, line_number)
            for part in parts
        )
        if width == 0 or height == 0:
            raise ValueError(f"{path}:{line_number}: box의 너비와 높이는 0보다 커야 합니다.")
        boxes.append(DiffBox(x=x, y=y, width=width, height=height))
    return tuple(boxes)


def load_diff_answers(path: Path) -> list[DiffAnswer]:
    """틀린 그림 찾기 정답과 A 이미지 기준 상자를 읽고 검증한다."""
    rows = _read_rows(path, DIFF_COLUMNS)
    answers: list[DiffAnswer] = []

    for line_number, row in enumerate(rows, start=2):
        n_diff = _parse_nonnegative_int(row["n_diff"], "n_diff", path, line_number)
        boxes = _parse_boxes(row["boxes"], path, line_number)
        if len(boxes) != n_diff:
            raise ValueError(f"{path}:{line_number}: n_diff와 boxes 개수가 일치하지 않습니다.")
        if not row["pair"]:
            raise ValueError(f"{path}:{line_number}: pair 값이 비어 있습니다.")

        answers.append(
            DiffAnswer(
                pair=row["pair"],
                n_diff=n_diff,
                boxes=boxes,
                note=row.get("note", ""),
            )
        )

    return answers
