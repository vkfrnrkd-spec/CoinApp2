from pathlib import Path

import cv2
from streamlit.testing.v1 import AppTest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_PATH = PROJECT_ROOT / "app.py"
SAMPLE_IMAGE_PATH = PROJECT_ROOT / "sample_images" / "coins" / "coins_01_white.png"


def test_app_displays_default_sample_total() -> None:
    app = AppTest.from_file(str(APP_PATH)).run()

    assert not app.exception
    assert app.metric[4].label == "합계"
    assert app.metric[4].value == "760원"


def test_app_updates_total_when_sample_changes() -> None:
    app = AppTest.from_file(str(APP_PATH)).run()

    app.selectbox(key="sample_image").select("coins_05_no500.png").run()

    assert not app.exception
    assert app.metric[4].value == "270원"


def test_app_accepts_uploaded_image_without_writing_it() -> None:
    success, encoded = cv2.imencode(".png", cv2.imread(str(SAMPLE_IMAGE_PATH)))
    assert success
    image_bytes = encoded.tobytes()

    app = AppTest.from_file(str(APP_PATH)).run()
    app.segmented_control(key="image_source").set_value("파일 업로드").run()
    app.file_uploader(key="uploaded_coin_photo").upload("coins.png", image_bytes).run()

    assert not app.exception
    assert app.metric[4].value == "760원"


def test_app_accepts_camera_image() -> None:
    success, encoded = cv2.imencode(".jpg", cv2.imread(str(SAMPLE_IMAGE_PATH)))
    assert success

    app = AppTest.from_file(str(APP_PATH)).run()
    app.segmented_control(key="image_source").set_value("카메라 촬영").run()
    app.camera_input(key="camera_coin_photo").upload(
        "capture.jpg", encoded.tobytes()
    ).run()

    assert not app.exception
    assert app.metric[4].value == "760원"


def test_app_reports_invalid_uploaded_image() -> None:
    app = AppTest.from_file(str(APP_PATH)).run()
    app.segmented_control(key="image_source").set_value("파일 업로드").run()
    app.file_uploader(key="uploaded_coin_photo").upload("broken.png", b"not an image").run()

    assert not app.exception
    assert app.error
