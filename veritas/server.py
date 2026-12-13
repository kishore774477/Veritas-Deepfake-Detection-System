import base64
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

from . import synthetic
from .analyzer import analyze_image, analyze_video
from .evaluate import full_sweep

ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = ROOT / "web"


def _to_data_url(image: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", image)
    if not ok:
        return ""
    return "data:image/png;base64," + base64.b64encode(buf).decode("ascii")


def _decode_upload(data: bytes) -> np.ndarray:
    arr = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise HTTPException(status_code=400, detail="could not decode image")
    return image


def _build_demo_case(case: str):
    base = synthetic.make_natural_image(seed=1)
    if case == "natural":
        return "image", base
    if case == "manipulated":
        return "image", synthetic.add_checkerboard_artifact(base, amplitude=8)
    if case == "compressed":
        return "image", synthetic.jpeg_roundtrip(base, quality=85)
    if case == "smooth_video":
        return "video", synthetic.make_smooth_sequence(base, seed=1)
    if case == "jittery_video":
        return "video", synthetic.make_jittery_sequence(base, seed=1)
    raise HTTPException(status_code=404, detail=f"unknown demo case: {case}")


def create_app() -> FastAPI:
    app = FastAPI(title="Veritas")
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

    @app.get("/api/meta")
    def meta():
        return {
            "name": "Veritas",
            "demo_cases": ["natural", "manipulated", "compressed", "smooth_video", "jittery_video"],
        }

    @app.get("/api/demo/{case}")
    def demo(case: str):
        kind, payload = _build_demo_case(case)
        if kind == "image":
            report = analyze_image(payload)
            report["preview"] = [_to_data_url(payload)]
        else:
            report = analyze_video(payload)
            report["preview"] = [_to_data_url(f) for f in payload[:6]]
        return report

    @app.post("/api/analyze/image")
    async def analyze_image_upload(file: UploadFile = File(...)):
        image = _decode_upload(await file.read())
        report = analyze_image(image)
        report["preview"] = [_to_data_url(image)]
        return report

    @app.post("/api/analyze/video")
    async def analyze_video_upload(files: list[UploadFile] = File(...)):
        if len(files) < 3:
            raise HTTPException(status_code=400, detail="need at least 3 frames to assess temporal consistency")
        frames = [_decode_upload(await f.read()) for f in files]
        report = analyze_video(frames)
        report["preview"] = [_to_data_url(f) for f in frames[:6]]
        return report

    @app.get("/api/sweep")
    def sweep(trials: int = 15):
        return full_sweep(n_trials=trials)

    if WEB_DIR.exists():
        app.mount("/web", StaticFiles(directory=str(WEB_DIR)), name="web")

        @app.get("/")
        def index():
            return RedirectResponse(url="/web/index.html")

    return app


app = create_app()
