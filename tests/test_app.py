from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_streamlit_app_loads_and_processes_face_upload():
    project_dir = Path(__file__).parents[1]
    app_path = project_dir / "app" / "streamlit_app.py"

    app = AppTest.from_file(str(app_path)).run(timeout=30)

    assert not app.exception
    assert not app.error
    assert len(app.file_uploader) == 2

    sample_path = sorted((project_dir / "data" / "sober").glob("*.jpg"))[0]
    app.file_uploader[0].upload(sample_path.name, sample_path.read_bytes()).run(timeout=30)

    assert not app.exception
    assert not app.error
    assert len(app.metric) == 10
    assert len(app.image) == 2
    assert app.image[0].captions == ["Image 1 uploaded face image."]
    assert "yellow mesh lines" in app.image[1].captions[0]
