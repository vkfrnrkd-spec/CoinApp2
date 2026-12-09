"""틀린 그림 찾기 게임의 상태 계산과 클릭 가능한 이미지 UI."""

from __future__ import annotations

import base64
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import streamlit as st

from coin_app.answers import DiffAnswer, DiffBox, load_diff_answers
from coin_app.detection import ImageArray
from coin_app.difference import detect_difference_regions


GAME_DURATION_SECONDS = 60


@dataclass(frozen=True)
class ClickResult:
    found_indices: frozenset[int]
    outcome: Literal["correct", "duplicate", "wrong", "inactive"]


def remaining_seconds(started_at: float, now: float) -> int:
    """60초 제한 시간의 남은 초를 올림해 계산한다."""
    return max(0, math.ceil(started_at + GAME_DURATION_SECONDS - now))


def register_game_click(
    boxes: tuple[DiffBox, ...],
    found_indices: frozenset[int],
    x: float,
    y: float,
) -> ClickResult:
    """A 이미지 좌표의 클릭을 새 정답, 중복 정답, 오답으로 판정한다."""
    for index, box in enumerate(boxes):
        if box.x <= x < box.x + box.width and box.y <= y < box.y + box.height:
            if index in found_indices:
                return ClickResult(found_indices, "duplicate")
            return ClickResult(found_indices | {index}, "correct")
    return ClickResult(found_indices, "wrong")


def process_game_click(
    boxes: tuple[DiffBox, ...],
    found_indices: frozenset[int],
    x: float,
    y: float,
    *,
    started_at: float,
    ready_at: float,
    now: float,
) -> ClickResult:
    """제한 시간과 준비 상태를 확인한 뒤 클릭을 판정한다."""
    if (
        remaining_seconds(started_at, now) == 0
        or now < ready_at
        or len(found_indices) == len(boxes)
    ):
        return ClickResult(found_indices, "inactive")
    return register_game_click(boxes, found_indices, x, y)


def _image_data_uri(image: ImageArray) -> str:
    success, encoded = cv2.imencode(".png", image)
    if not success:
        raise ValueError("게임 이미지를 화면용 데이터로 변환하지 못했습니다.")
    image_data = base64.b64encode(encoded).decode("ascii")
    return f"data:image/png;base64,{image_data}"


_CLICKABLE_IMAGES = st.components.v2.component(
    "coin_difference_clickable_images",
    html="""
    <div class="game-images" role="group" aria-label="틀린 그림 찾기">
      <section class="image-panel" data-side="a">
        <h3>그림 A</h3>
        <button class="image-button" type="button">
          <img alt="" />
          <svg aria-hidden="true"></svg>
          <span class="keyboard-cursor" aria-hidden="true"></span>
        </button>
      </section>
      <section class="image-panel" data-side="b">
        <h3>그림 B</h3>
        <button class="image-button" type="button">
          <img alt="" />
          <svg aria-hidden="true"></svg>
          <span class="keyboard-cursor" aria-hidden="true"></span>
        </button>
      </section>
    </div>
    """,
    css="""
    .game-images {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 1rem;
      color: var(--st-text-color);
      font-family: var(--st-font);
    }
    .image-panel h3 {
      margin: 0 0 0.5rem;
      font-size: 1rem;
    }
    .image-button {
      position: relative;
      display: block;
      width: 100%;
      padding: 0;
      overflow: hidden;
      border: 1px solid var(--st-border-color);
      border-radius: var(--st-base-radius);
      background: var(--st-secondary-background-color);
      cursor: crosshair;
    }
    .image-button:focus-visible {
      outline: 3px solid var(--st-primary-color);
      outline-offset: 2px;
    }
    .image-button img {
      display: block;
      width: 100%;
      height: auto;
    }
    .image-button svg {
      position: absolute;
      inset: 0;
      width: 100%;
      height: 100%;
      pointer-events: none;
    }
    .image-button rect {
      fill: none;
      stroke: var(--st-primary-color);
      stroke-width: 4;
      vector-effect: non-scaling-stroke;
    }
    .keyboard-cursor {
      position: absolute;
      top: 50%;
      left: 50%;
      width: 1rem;
      height: 1rem;
      border: 2px solid var(--st-primary-color);
      border-radius: 50%;
      box-shadow: 0 0 0 2px var(--st-background-color);
      pointer-events: none;
      transform: translate(-50%, -50%);
      visibility: hidden;
    }
    .image-button:hover .keyboard-cursor,
    .image-button:focus-visible .keyboard-cursor {
      visibility: visible;
    }
    @media (max-width: 640px) {
      .game-images {
        grid-template-columns: 1fr;
      }
    }
    """,
    js="""
    export default function (component) {
      const { data, parentElement, setTriggerValue } = component;

      for (const side of ["a", "b"]) {
        const panel = parentElement.querySelector(`[data-side="${side}"]`);
        const button = panel.querySelector(".image-button");
        const image = button.querySelector("img");
        const overlay = button.querySelector("svg");
        const cursor = button.querySelector(".keyboard-cursor");
        const imageData = side === "a" ? data.image_a : data.image_b;
        const point = {
          x: Math.floor(data.image_width / 2),
          y: Math.floor(data.image_height / 2),
        };

        if (image.src !== imageData) image.src = imageData;
        button.disabled = !data.active;
        button.setAttribute(
          "aria-label",
          `그림 ${side.toUpperCase()}에서 차이 위치를 선택합니다. 마우스로 클릭하거나 화살표 키로 이동하고 Enter를 누르세요.`
        );
        button.setAttribute("aria-keyshortcuts", "ArrowLeft ArrowRight ArrowUp ArrowDown Enter");

        overlay.setAttribute("viewBox", `0 0 ${data.image_width} ${data.image_height}`);
        overlay.replaceChildren();
        for (const box of data.found_boxes) {
          const rectangle = document.createElementNS("http://www.w3.org/2000/svg", "rect");
          rectangle.setAttribute("x", box.x);
          rectangle.setAttribute("y", box.y);
          rectangle.setAttribute("width", box.width);
          rectangle.setAttribute("height", box.height);
          overlay.appendChild(rectangle);
        }

        const showKeyboardPoint = () => {
          cursor.style.left = `${(point.x / data.image_width) * 100}%`;
          cursor.style.top = `${(point.y / data.image_height) * 100}%`;
        };
        const emitClick = (x, y) => {
          setTriggerValue("clicked", {
            x: Math.max(0, Math.min(data.image_width - 1, Math.floor(x))),
            y: Math.max(0, Math.min(data.image_height - 1, Math.floor(y))),
          });
        };

        button.onpointermove = (event) => {
          const bounds = image.getBoundingClientRect();
          point.x = Math.floor((event.clientX - bounds.left) * data.image_width / bounds.width);
          point.y = Math.floor((event.clientY - bounds.top) * data.image_height / bounds.height);
          showKeyboardPoint();
        };
        button.onclick = (event) => {
          if (event.detail === 0) {
            emitClick(point.x, point.y);
            return;
          }
          const bounds = image.getBoundingClientRect();
          if (
            event.clientX < bounds.left || event.clientX >= bounds.right ||
            event.clientY < bounds.top || event.clientY >= bounds.bottom
          ) return;
          emitClick(
            (event.clientX - bounds.left) * data.image_width / bounds.width,
            (event.clientY - bounds.top) * data.image_height / bounds.height
          );
        };
        button.onkeydown = (event) => {
          const step = Math.max(1, Math.floor(Math.min(data.image_width, data.image_height) / 100));
          const movements = {
            ArrowLeft: [-step, 0],
            ArrowRight: [step, 0],
            ArrowUp: [0, -step],
            ArrowDown: [0, step],
          };
          if (movements[event.key]) {
            event.preventDefault();
            point.x = Math.max(0, Math.min(data.image_width - 1, point.x + movements[event.key][0]));
            point.y = Math.max(0, Math.min(data.image_height - 1, point.y + movements[event.key][1]));
            showKeyboardPoint();
          }
        };
      }
    }
    """,
)


def clickable_game_images(
    image_a: ImageArray,
    aligned_image_b: ImageArray,
    found_boxes: tuple[DiffBox, ...],
    *,
    active: bool,
):
    """정렬된 이미지 쌍을 표시하고 원본 픽셀 기준 클릭을 반환한다."""
    height, width = image_a.shape[:2]
    return _CLICKABLE_IMAGES(
        key="difference_game_images",
        data={
            "image_a": _image_data_uri(image_a),
            "image_b": _image_data_uri(aligned_image_b),
            "image_width": width,
            "image_height": height,
            "found_boxes": [
                {
                    "x": box.x,
                    "y": box.y,
                    "width": box.width,
                    "height": box.height,
                }
                for box in found_boxes
            ],
            "active": active,
        },
        width="stretch",
        height=500,
        on_clicked_change=lambda: None,
    )


_GAME_STATE_KEY = "difference_game_state"


def _new_game_state(pair: str) -> dict[str, object]:
    return {
        "pair": pair,
        "started_at": None,
        "ready_at": None,
        "found_indices": frozenset(),
        "feedback": None,
    }


def _load_pair_images(image_dir: Path, answer: DiffAnswer) -> tuple[ImageArray, ImageArray]:
    image_a_path = image_dir / f"{answer.pair}_a.png"
    image_b_path = image_dir / f"{answer.pair}_b.png"
    image_a = cv2.imread(str(image_a_path), cv2.IMREAD_COLOR)
    image_b = cv2.imread(str(image_b_path), cv2.IMREAD_COLOR)
    if image_a is None:
        raise ValueError(f"그림 A를 읽지 못했습니다: {image_a_path.name}")
    if image_b is None:
        raise ValueError(f"그림 B를 읽지 못했습니다: {image_b_path.name}")
    return image_a, image_b


def _read_click_payload(payload: object) -> tuple[float, float]:
    if not isinstance(payload, dict) or set(payload) != {"x", "y"}:
        raise ValueError("클릭 좌표를 읽지 못했습니다.")
    x, y = payload["x"], payload["y"]
    if (
        isinstance(x, bool)
        or isinstance(y, bool)
        or not isinstance(x, (int, float))
        or not isinstance(y, (int, float))
        or not math.isfinite(x)
        or not math.isfinite(y)
    ):
        raise ValueError("클릭 좌표가 올바른 숫자가 아닙니다.")
    return float(x), float(y)


@st.fragment(run_every="1s")
def _render_active_game(
    answer: DiffAnswer,
    image_a: ImageArray,
    aligned_image_b: ImageArray,
) -> None:
    game_state = st.session_state[_GAME_STATE_KEY]
    started_at = game_state["started_at"]
    if not isinstance(started_at, (int, float)):
        raise ValueError("게임 시작 시각을 읽지 못했습니다.")

    now = time.monotonic()
    remaining = remaining_seconds(started_at, now)
    ready_at = game_state["ready_at"]
    if not isinstance(ready_at, (int, float)):
        raise ValueError("게임 준비 시각을 읽지 못했습니다.")
    found_indices = game_state["found_indices"]
    if not isinstance(found_indices, frozenset):
        raise ValueError("게임 진행 상태가 올바르지 않습니다.")
    active = (
        remaining > 0
        and now >= ready_at
        and len(found_indices) < answer.n_diff
    )
    found_boxes = tuple(
        box for index, box in enumerate(answer.boxes) if index in found_indices
    )
    component_result = clickable_game_images(
        image_a,
        aligned_image_b,
        found_boxes,
        active=active,
    )

    clicked = component_result.clicked
    if clicked is not None:
        try:
            x, y = _read_click_payload(clicked)
        except ValueError as error:
            st.error(f"클릭 위치를 처리하지 못했습니다: {error}")
            return
        click_result = process_game_click(
            answer.boxes,
            found_indices,
            x,
            y,
            started_at=started_at,
            ready_at=ready_at,
            now=time.monotonic(),
        )
        if click_result.outcome != "inactive":
            game_state["found_indices"] = click_result.found_indices
            game_state["feedback"] = click_result.outcome
        st.rerun(scope="fragment")

    remaining = remaining_seconds(started_at, time.monotonic())
    found_indices = game_state["found_indices"]
    st.metric("남은 시간", f"{remaining}초")
    st.metric("찾은 차이", f"{len(found_indices)} / {answer.n_diff}")
    st.progress(
        (GAME_DURATION_SECONDS - remaining) / GAME_DURATION_SECONDS,
        text="제한 시간 진행",
    )

    if len(found_indices) == answer.n_diff:
        st.success("모든 차이를 찾았습니다!")
    elif remaining == 0:
        st.warning(
            f"시간이 끝났습니다. {answer.n_diff - len(found_indices)}개 차이가 남았습니다."
        )
    elif time.monotonic() < ready_at:
        st.info("준비 중입니다. 잠시 후 그림을 클릭할 수 있습니다.")
    elif game_state["feedback"] == "correct":
        st.success("정답입니다! 다른 차이도 찾아보세요.")
    elif game_state["feedback"] == "duplicate":
        st.info("이미 찾은 차이입니다. 점수는 중복되지 않습니다.")
    elif game_state["feedback"] == "wrong":
        st.warning("이 위치는 정답이 아닙니다. 다시 찾아보세요.")


def render_difference_game(image_dir: Path, answer_path: Path) -> None:
    """예제 쌍을 선택하고 60초 차이 찾기 게임을 표시한다."""
    try:
        answers = load_diff_answers(answer_path)
    except (OSError, ValueError) as error:
        st.error(f"차이 찾기 정답 파일을 읽지 못했습니다: {error}")
        return

    pairs = [answer.pair for answer in answers]
    selected_pair = st.selectbox(
        "예제 그림 쌍 선택",
        options=pairs,
        key="diff_pair",
    )
    answer = next(answer for answer in answers if answer.pair == selected_pair)
    game_state = st.session_state.get(_GAME_STATE_KEY)
    if not isinstance(game_state, dict) or game_state.get("pair") != selected_pair:
        game_state = _new_game_state(selected_pair)
        st.session_state[_GAME_STATE_KEY] = game_state

    try:
        image_a, image_b = _load_pair_images(image_dir, answer)
        detection = detect_difference_regions(image_a, image_b)
    except (OSError, ValueError, cv2.error) as error:
        st.error(f"그림 쌍을 분석하지 못했습니다: {error}")
        return

    if len(detection.regions) != answer.n_diff:
        st.warning(
            f"이 예제에서 차이 후보 {len(detection.regions)}개를 찾았지만 "
            f"정답은 {answer.n_diff}개입니다. 후보 영역을 확인해 주세요."
        )

    started_at = game_state["started_at"]
    if started_at is None:
        st.info(
            "정렬된 두 그림을 비교해 차이라고 생각하는 위치를 클릭하세요. "
            "제한 시간은 60초입니다."
        )
        if not st.button(
            "60초 시작",
            key="start_difference_game",
            type="primary",
        ):
            return
        started_at = time.monotonic()
        game_state["started_at"] = started_at
        game_state["ready_at"] = started_at + 1.0
        game_state["found_indices"] = frozenset()
        game_state["feedback"] = None
        st.rerun()

    if not isinstance(started_at, (int, float)):
        st.error("게임 시작 시각이 올바르지 않습니다.")
        return
    _render_active_game(answer, image_a, detection.aligned_second)
