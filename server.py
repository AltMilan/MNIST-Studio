"""
MNIST Studio — Production Starlette + Uvicorn Web Server.

Serves the interactive Handwritten Digit Recognition web application and
REST API endpoints backed by the upgraded multi-model TensorFlow service.

Usage:
    python server.py
    # or: uvicorn server:app --host 127.0.0.1 --port 8000 --reload
"""

from __future__ import annotations

import base64
import csv
import io
import json
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import uvicorn
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response, StreamingResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from src.ml_service import DigitRecognitionService

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
SCREENSHOTS_DIR = BASE_DIR / "screenshots"
DATA_DIR = BASE_DIR / "data"
FEEDBACK_FILE = DATA_DIR / "feedback.jsonl"

STATIC_DIR.mkdir(exist_ok=True)
SCREENSHOTS_DIR.mkdir(exist_ok=True)

# Global singleton ML service (initialized at startup)
ml_service: DigitRecognitionService | None = None


def get_service() -> DigitRecognitionService:
    global ml_service
    if ml_service is None:
        ml_service = DigitRecognitionService()
    return ml_service


def _parse_bool(val: Any, default: bool = True) -> bool:
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in ("1", "true", "yes", "on")


def _decode_data_url(data_url: str) -> bytes:
    """Decode a base64 data URL (or raw base64 string) into bytes."""
    if "," in data_url:
        _, b64 = data_url.split(",", 1)
    else:
        b64 = data_url
    return base64.b64decode(b64)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

async def index_page(request: Request) -> Response:
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        return JSONResponse({"error": "Frontend not found (static/index.html missing)."}, status_code=404)
    return FileResponse(index_path)


async def health(request: Request) -> JSONResponse:
    import tensorflow as tf

    svc = get_service()
    return JSONResponse({
        "status": "ok",
        "tensorflow_version": tf.__version__,
        "loaded_models": svc.available_model_ids(),
        "gradcam_ready": list(svc.gradcam_models.keys()),
        "metrics_available": bool(svc.metrics_cache),
        "server_time": time.strftime("%Y-%m-%d %H:%M:%S"),
    })


async def get_models(request: Request) -> JSONResponse:
    svc = get_service()
    return JSONResponse(svc.get_models_summary())


async def get_metrics(request: Request) -> JSONResponse:
    svc = get_service()
    metrics = svc.get_metrics()
    if not metrics:
        return JSONResponse(
            {"error": "Metrics not generated yet. Run `python scripts/train_model.py`."},
            status_code=404,
        )
    return JSONResponse(metrics)


async def get_errors(request: Request) -> JSONResponse:
    svc = get_service()
    return JSONResponse({"samples": svc.get_error_samples()})


async def get_samples(request: Request) -> JSONResponse:
    svc = get_service()
    samples = svc.metrics_cache.get("samples", [])
    return JSONResponse({"samples": samples})


async def predict(request: Request) -> JSONResponse:
    """Accept multipart file upload OR JSON payload with base64 data URL."""
    svc = get_service()
    content_type = (request.headers.get("content-type") or "").lower()

    image_bytes: bytes | None = None
    model_id: str = "ensemble"
    mode: str = "single"
    enhance_photo: bool = True
    include_gradcam: bool = True

    try:
        if "multipart/form-data" in content_type:
            form = await request.form()
            upload = form.get("file")
            if upload is None or not hasattr(upload, "read"):
                return JSONResponse({"ok": False, "error": "No image file provided."}, status_code=400)
            image_bytes = await upload.read()
            model_id = str(form.get("model_id") or "ensemble")
            mode = str(form.get("mode") or "single").lower()
            enhance_photo = _parse_bool(form.get("enhance_photo"), True)
            include_gradcam = _parse_bool(form.get("gradcam"), True)
        else:
            body = await request.json()
            data_url = body.get("image")
            if not data_url or not isinstance(data_url, str):
                return JSONResponse({"ok": False, "error": "Missing base64 'image' field."}, status_code=400)
            image_bytes = _decode_data_url(data_url)
            model_id = str(body.get("model_id") or "ensemble")
            mode = str(body.get("mode") or "single").lower()
            enhance_photo = _parse_bool(body.get("enhance_photo"), True)
            include_gradcam = _parse_bool(body.get("gradcam"), True)

        if not image_bytes:
            return JSONResponse({"ok": False, "error": "Empty image payload."}, status_code=400)

        if len(image_bytes) > 12 * 1024 * 1024:
            return JSONResponse({"ok": False, "error": "Image too large (max 12 MB)."}, status_code=413)

        if mode == "multi":
            result = svc.predict_multi(
                image_bytes,
                model_id=model_id,
                enhance_photo=enhance_photo,
                include_gradcam=include_gradcam,
            )
        else:
            result = svc.predict_single(
                image_bytes,
                model_id=model_id,
                enhance_photo=enhance_photo,
                include_gradcam=include_gradcam,
            )

        status = 200 if result.get("ok") else 422
        return JSONResponse(result, status_code=status)

    except Exception as exc:
        return JSONResponse({"ok": False, "error": f"Prediction error: {exc}"}, status_code=500)


async def predict_batch(request: Request) -> JSONResponse:
    svc = get_service()
    try:
        form = await request.form()
        raw_files = form.getlist("files")
        if not raw_files:
            return JSONResponse({"ok": False, "error": "No files uploaded."}, status_code=400)

        model_id = str(form.get("model_id") or "ensemble")
        enhance_photo = _parse_bool(form.get("enhance_photo"), True)

        payload: list[tuple[str, bytes]] = []
        for item in raw_files[:40]:
            if hasattr(item, "read"):
                data = await item.read()
                if data:
                    name = getattr(item, "filename", "image.png") or "image.png"
                    payload.append((name, data))

        if not payload:
            return JSONResponse({"ok": False, "error": "Uploaded files were empty."}, status_code=400)

        result = svc.predict_batch(payload, model_id=model_id, enhance_photo=enhance_photo)
        return JSONResponse(result)
    except Exception as exc:
        return JSONResponse({"ok": False, "error": f"Batch prediction error: {exc}"}, status_code=500)


def _read_feedback_entries() -> list[dict[str, Any]]:
    if not FEEDBACK_FILE.exists():
        return []
    entries = []
    for line in FEEDBACK_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            entries.append(json.loads(line))
        except Exception:
            continue
    return entries


async def get_feedback(request: Request) -> JSONResponse:
    entries = _read_feedback_entries()
    total = len(entries)
    correct = sum(1 for e in entries if e.get("is_correct"))
    accuracy = round((correct / total) * 100.0, 2) if total else None
    return JSONResponse({
        "total": total,
        "correct": correct,
        "incorrect": total - correct,
        "user_verified_accuracy": accuracy,
        "entries": list(reversed(entries[-100:])),
    })


async def post_feedback(request: Request) -> JSONResponse:
    try:
        body = await request.json()
        predicted = int(body["predicted_digit"])
        true_digit = int(body["true_digit"])
        if not (0 <= predicted <= 9 and 0 <= true_digit <= 9):
            return JSONResponse({"ok": False, "error": "Digits must be between 0 and 9."}, status_code=400)

        entry = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "predicted_digit": predicted,
            "true_digit": true_digit,
            "is_correct": predicted == true_digit,
            "model_id": str(body.get("model_id") or "unknown"),
            "confidence": round(float(body.get("confidence", 0.0)), 2),
            "mode": str(body.get("mode") or "single"),
            "source": str(body.get("source") or "canvas"),
        }
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        with FEEDBACK_FILE.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")

        return JSONResponse({"ok": True, "entry": entry})
    except Exception as exc:
        return JSONResponse({"ok": False, "error": f"Failed saving feedback: {exc}"}, status_code=400)


async def export_feedback_csv(request: Request) -> Response:
    entries = _read_feedback_entries()
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["timestamp", "model_id", "mode", "source", "predicted_digit", "true_digit", "is_correct", "confidence"])
    for e in entries:
        writer.writerow([
            e.get("timestamp", ""),
            e.get("model_id", ""),
            e.get("mode", ""),
            e.get("source", ""),
            e.get("predicted_digit", ""),
            e.get("true_digit", ""),
            e.get("is_correct", ""),
            e.get("confidence", ""),
        ])
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="mnist_feedback_log.csv"'},
    )


async def clear_feedback(request: Request) -> JSONResponse:
    if FEEDBACK_FILE.exists():
        FEEDBACK_FILE.unlink()
    return JSONResponse({"ok": True})


@asynccontextmanager
async def lifespan(app: Starlette):
    print("Starting MNIST Studio API server...")
    get_service()
    print("Models loaded and ready!")
    yield


routes = [
    Route("/", index_page, methods=["GET"]),
    Route("/api/health", health, methods=["GET"]),
    Route("/api/models", get_models, methods=["GET"]),
    Route("/api/metrics", get_metrics, methods=["GET"]),
    Route("/api/errors", get_errors, methods=["GET"]),
    Route("/api/samples", get_samples, methods=["GET"]),
    Route("/api/predict", predict, methods=["POST"]),
    Route("/api/predict-batch", predict_batch, methods=["POST"]),
    Route("/api/feedback", get_feedback, methods=["GET"]),
    Route("/api/feedback", post_feedback, methods=["POST"]),
    Route("/api/feedback/export", export_feedback_csv, methods=["GET"]),
    Route("/api/feedback", clear_feedback, methods=["DELETE"]),
    Mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static"),
    Mount("/screenshots", StaticFiles(directory=str(SCREENSHOTS_DIR)), name="screenshots"),
]

middleware = [
    Middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
]

app = Starlette(
    debug=False,
    routes=routes,
    middleware=middleware,
    lifespan=lifespan,
)


if __name__ == "__main__":
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8000"))
    print(f"\n  MNIST Studio running at -> http://{host}:{port}\n")
    uvicorn.run(app, host=host, port=port, log_level="info")
