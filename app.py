from pathlib import Path

import cv2
import streamlit as st

from coin_app.answers import load_coin_answers
from coin_app.classification import classify_coin_candidate, summarize_coins
from coin_app.detection import detect_coin_candidates
from coin_app.game import render_difference_game
from coin_app.image_io import decode_image_bytes
from coin_app.presentation import annotate_classified_coins


PROJECT_ROOT = Path(__file__).resolve().parent
COIN_IMAGE_DIR = PROJECT_ROOT / "sample_images" / "coins"
DIFF_IMAGE_DIR = PROJECT_ROOT / "sample_images" / "diff"
COIN_ANSWER_PATH = COIN_IMAGE_DIR / "answers.csv"
DIFF_ANSWER_PATH = DIFF_IMAGE_DIR / "answers.csv"
IMAGE_SOURCES = ("예제 이미지", "파일 업로드", "카메라 촬영")

st.set_page_config(page_title="한국 동전 합계와 틀린 그림 찾기")
st.title("한국 동전 합계와 틀린 그림 찾기")
st.caption("동전 사진은 현재 세션에서 처리하며 파일로 저장하거나 외부 서비스로 보내지 않습니다.")

try:
    coin_answers = load_coin_answers(COIN_ANSWER_PATH)
except (OSError, ValueError) as error:
    st.error(f"예제 정답 파일을 읽지 못했습니다: {error}")
    st.stop()

coin_tab, game_tab = st.tabs(
    ["동전 합계", "틀린 그림 찾기"],
    on_change="rerun",
    key="app_tab",
)

if coin_tab.open:
    with coin_tab:
        source = st.segmented_control(
            "사진 가져오기",
            options=IMAGE_SOURCES,
            default="예제 이미지",
            key="image_source",
        )

        image = None
        image_name = ""

        if source == "예제 이미지":
            image_name = st.selectbox(
                "예제 사진 선택",
                options=[answer.file for answer in coin_answers],
                key="sample_image",
            )
            image_path = COIN_IMAGE_DIR / image_name
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                st.error(f"예제 사진을 읽지 못했습니다: {image_path.name}")
        elif source == "파일 업로드":
            uploaded_file = st.file_uploader(
                "동전 사진 업로드",
                type=["png", "jpg", "jpeg"],
                key="uploaded_coin_photo",
            )
            if uploaded_file is not None:
                image_name = uploaded_file.name
                try:
                    image = decode_image_bytes(uploaded_file.getvalue())
                except (ValueError, cv2.error) as error:
                    st.error(f"업로드한 사진을 처리하지 못했습니다: {error}")
        elif source == "카메라 촬영":
            camera_photo = st.camera_input(
                "카메라로 동전 사진 촬영",
                key="camera_coin_photo",
            )
            if camera_photo is not None:
                image_name = "카메라 촬영 사진"
                try:
                    image = decode_image_bytes(camera_photo.getvalue())
                except (ValueError, cv2.error) as error:
                    st.error(f"카메라 사진을 처리하지 못했습니다: {error}")

        if image is not None:
            try:
                candidates = detect_coin_candidates(image)
                classified_coins = [
                    classify_coin_candidate(image, candidate) for candidate in candidates
                ]
                summary = summarize_coins(classified_coins)
                preview = annotate_classified_coins(image, classified_coins)
            except (ValueError, cv2.error) as error:
                st.error(f"사진 분석 중 오류가 발생했습니다: {error}")
            else:
                st.image(
                    preview,
                    caption=image_name,
                    alt="동전 후보 위치와 액면 분류를 표시한 사진",
                    width="stretch",
                )
                if not candidates:
                    st.warning("동전 후보를 찾지 못했습니다. 사진을 밝고 선명하게 다시 촬영해 주세요.")

                metric_columns = st.columns(5)
                denomination_results = (
                    ("10원", summary.n_10, summary.n_10 * 10),
                    ("50원", summary.n_50, summary.n_50 * 50),
                    ("100원", summary.n_100, summary.n_100 * 100),
                    ("500원", summary.n_500, summary.n_500 * 500),
                )
                for column, (label, count, amount) in zip(
                    metric_columns, denomination_results, strict=False
                ):
                    column.metric(label, f"{count}개", f"{amount:,}원", delta_color="off")
                metric_columns[4].metric("합계", f"{summary.total_won:,}원")

                if summary.uncertain_count:
                    st.warning(
                        f"액면을 구분하지 못한 동전 {summary.uncertain_count}개가 있습니다. "
                        "이 동전은 합계 금액에 포함되지 않았으니 표시된 영역을 확인해 주세요."
                    )

if game_tab.open:
    with game_tab:
        render_difference_game(DIFF_IMAGE_DIR, DIFF_ANSWER_PATH)
