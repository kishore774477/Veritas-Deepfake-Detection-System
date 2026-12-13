import io

import cv2
from fastapi.testclient import TestClient

from veritas.server import create_app
from veritas.synthetic import add_checkerboard_artifact, make_natural_image


def _client():
    return TestClient(create_app())


def _png_bytes(image):
    ok, buf = cv2.imencode(".png", image)
    assert ok
    return io.BytesIO(buf.tobytes())


def test_meta_endpoint():
    r = _client().get("/api/meta")
    assert r.status_code == 200
    data = r.json()
    assert data["name"] == "Veritas"
    assert "jittery_video" in data["demo_cases"]


def test_demo_natural_case():
    r = _client().get("/api/demo/natural")
    assert r.status_code == 200
    assert r.json()["verdict"] == "no forensic signals fired"


def test_demo_manipulated_case():
    r = _client().get("/api/demo/manipulated")
    assert r.status_code == 200
    data = r.json()
    assert "frequency_artifact" in data["fired_signals"]
    assert data["preview"][0].startswith("data:image/png;base64,")


def test_demo_unknown_case_404():
    r = _client().get("/api/demo/not-a-real-case")
    assert r.status_code == 404


def test_analyze_image_upload():
    base = make_natural_image(seed=20)
    manipulated = add_checkerboard_artifact(base, amplitude=6)
    r = _client().post("/api/analyze/image", files={"file": ("test.png", _png_bytes(manipulated), "image/png")})
    assert r.status_code == 200
    assert "frequency_artifact" in r.json()["fired_signals"]


def test_analyze_video_upload_requires_at_least_three_frames():
    base = make_natural_image(seed=21)
    files = [("files", (f"f{i}.png", _png_bytes(base), "image/png")) for i in range(2)]
    r = _client().post("/api/analyze/video", files=files)
    assert r.status_code == 400


def test_sweep_endpoint():
    r = _client().get("/api/sweep?trials=5")
    assert r.status_code == 200
    assert set(r.json()) == {"frequency", "compression", "temporal"}


def test_dashboard_is_served():
    r = _client().get("/web/index.html")
    assert r.status_code == 200
    assert "Veritas" in r.text
