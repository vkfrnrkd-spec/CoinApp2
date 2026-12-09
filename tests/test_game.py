from pathlib import Path

from streamlit.testing.v1 import AppTest

from coin_app.answers import DiffBox
from coin_app.game import (
    GAME_DURATION_SECONDS,
    process_game_click,
    register_game_click,
    remaining_seconds,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_PATH = PROJECT_ROOT / "app.py"


def test_remaining_seconds_stops_at_zero() -> None:
    assert remaining_seconds(10.0, 10.0) == GAME_DURATION_SECONDS
    assert remaining_seconds(10.0, 69.1) == 1
    assert remaining_seconds(10.0, 70.0) == 0
    assert remaining_seconds(10.0, 71.0) == 0


def test_game_click_counts_new_box_once_and_rejects_outside() -> None:
    boxes = (DiffBox(x=10, y=20, width=30, height=40),)

    correct = register_game_click(boxes, frozenset(), 10, 20)
    duplicate = register_game_click(boxes, correct.found_indices, 39, 59)
    wrong = register_game_click(boxes, duplicate.found_indices, 40, 60)

    assert correct.outcome == "correct"
    assert correct.found_indices == frozenset({0})
    assert duplicate.outcome == "duplicate"
    assert duplicate.found_indices == frozenset({0})
    assert wrong.outcome == "wrong"
    assert wrong.found_indices == frozenset({0})


def test_game_click_after_timeout_or_before_ready_is_ignored() -> None:
    boxes = (DiffBox(x=10, y=20, width=30, height=40),)

    expired = process_game_click(
        boxes,
        frozenset(),
        15,
        25,
        started_at=0,
        ready_at=1,
        now=GAME_DURATION_SECONDS,
    )
    still_preparing = process_game_click(
        boxes,
        frozenset(),
        15,
        25,
        started_at=10,
        ready_at=11,
        now=10.5,
    )

    assert expired.outcome == "inactive"
    assert expired.found_indices == frozenset()
    assert still_preparing.outcome == "inactive"
    assert still_preparing.found_indices == frozenset()


def test_game_tab_starts_with_sixty_seconds() -> None:
    app = AppTest.from_file(str(APP_PATH))
    app.session_state["app_tab"] = "틀린 그림 찾기"
    app.run()

    assert not app.exception
    assert app.selectbox(key="diff_pair").value == "diff_01"
    app.button(key="start_difference_game").click().run()

    assert not app.exception
    assert app.session_state["difference_game_state"]["started_at"] is not None
    metrics = {metric.label: metric.value for metric in app.metric}
    assert metrics["남은 시간"] == "60초"
    assert metrics["찾은 차이"] == "0 / 5"
    assert not any(button.label == "60초 시작" for button in app.button)
