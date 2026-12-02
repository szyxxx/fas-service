"""FastAPI REST server for FAS (Face Anti-Spoofing) service."""
from __future__ import annotations

import base64
import binascii
import hmac
import logging
import re
import struct
import threading
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
import uvicorn
from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .config import Settings, load_settings
from .pipeline import FASPipeline
from .schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    ErrorResponse,
    FASResult,
    HealthResponse,
    PredictRequest,
    PredictResponse,
    VideoPredictRequest,
    VideoPredictResponse,
)

logger = logging.getLogger(__name__)

# ── lazily initialised singletons (guarded by _lock) ──
_pipeline: FASPipeline | None = None
_settings: Settings | None = None
_lock = threading.RLock()

_DATA_URI_RE = re.compile(r"^data:[^;,]*;base64,", re.IGNORECASE)
_WS_RE = re.compile(r"\s+")


def _get_settings() -> Settings:
    global _settings
    if _settings is None:
        with _lock:
            if _settings is None:
                _settings = load_settings()
    return _settings


def _get_pipeline() -> FASPipeline:
    global _pipeline
    if _pipeline is None:
        with _lock:
            if _pipeline is None:
                _pipeline = FASPipeline(settings=_get_settings())
    return _pipeline


# ── input validation helpers ──


def _probe_pixels(raw: bytes) -> int | None:
    """Pixel count from the PNG/JPEG header without decoding (None if unknown)."""
    try:
        if raw[:8] == b"\x89PNG\r\n\x1a\n" and len(raw) >= 24:
            w, h = struct.unpack(">II", raw[16:24])
            return w * h
        if raw[:2] == b"\xff\xd8":
            i = 2
            while i + 9 < len(raw):
                if raw[i] != 0xFF:
                    i += 1
                    continue
                marker = raw[i + 1]
                if marker == 0xFF:
                    i += 1
                    continue
                if marker in (0x01, 0xD8) or 0xD0 <= marker <= 0xD7:
                    i += 2
                    continue
                seglen = struct.unpack(">H", raw[i + 2 : i + 4])[0]
                if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
                    h, w = struct.unpack(">HH", raw[i + 5 : i + 9])
                    return w * h
                i += 2 + seglen
    except struct.error:
        pass
    return None


def _decode_image(raw: bytes) -> np.ndarray:
    """Decode raw bytes to BGR numpy array, enforcing `api.max_image_pixels` (HTTP 400)."""
    max_px = _get_settings().api.max_image_pixels
    probed = _probe_pixels(raw)
    if probed is not None and probed > max_px:
        raise HTTPException(status_code=400, detail=f"Image too large: {probed} pixels exceeds max {max_px}")
    img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Cannot decode image")
    if img.shape[0] * img.shape[1] > max_px:
        raise HTTPException(status_code=400, detail=f"Image too large: exceeds max {max_px} pixels")
    return img


def _decode_base64_image(b64: str) -> np.ndarray:
    """Strictly decode a (optionally data-URI prefixed) base64 image to BGR."""
    max_bytes = _get_settings().api.max_upload_bytes
    payload = _WS_RE.sub("", _DATA_URI_RE.sub("", b64.strip(), count=1))
    if len(payload) * 3 // 4 > max_bytes + 3:
        raise HTTPException(status_code=413, detail=f"Image exceeds max upload size of {max_bytes} bytes")
    try:
        raw = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError):
        raise HTTPException(status_code=400, detail="Invalid base64 image")
    if len(raw) > max_bytes:
        raise HTTPException(status_code=413, detail=f"Image exceeds max upload size of {max_bytes} bytes")
    return _decode_image(raw)


async def _read_limited(file: UploadFile, limit: int, what: str) -> bytes:
    raw = await file.read(limit + 1)
    if len(raw) > limit:
        raise HTTPException(status_code=413, detail=f"{what} exceeds max size of {limit} bytes")
    return raw


def _check_image_bytes(raw: bytes) -> FASResult:
    img = _decode_image(raw)
    try:
        return _get_pipeline().check(img)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))


def _http_detail(exc: Exception) -> str:
    return str(exc.detail) if isinstance(exc, HTTPException) else str(exc)


# ── auth ──


def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    """Enforce X-API-Key when `api.api_key` is configured."""
    expected = _get_settings().api.api_key
    if not expected:
        return
    if x_api_key is None or not hmac.compare_digest(x_api_key.encode(), expected.encode()):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


_auth = [Depends(require_api_key)]


# ── app ──


@asynccontextmanager
async def lifespan(_app: FastAPI):
    await run_in_threadpool(_get_pipeline)  # load models before serving
    yield


app = FastAPI(
    title="FAS Service",
    description="Face Anti-Spoofing (Presentation Attack Detection) service for eKYC",
    version="0.1.0",
    lifespan=lifespan,
)

_cors = _get_settings().api.cors_origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors,
    allow_credentials=(_cors != ["*"]),
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(ValueError)
async def value_error_handler(request, exc: ValueError):
    return JSONResponse(
        status_code=422,
        content=ErrorResponse(error=str(exc)).model_dump(),
    )


@app.exception_handler(RuntimeError)
async def runtime_error_handler(request, exc: RuntimeError):
    logger.error("Inference failure: %s", exc)
    return JSONResponse(
        status_code=503,
        content=ErrorResponse(error="Inference unavailable", detail=str(exc)).model_dump(),
    )


# ── routes ──


@app.post("/api/v1/predict", response_model=PredictResponse, dependencies=_auth)
async def predict_upload(file: UploadFile = File(...)):
    """Predict liveness from an uploaded image file."""
    raw = await _read_limited(file, _get_settings().api.max_upload_bytes, "Upload")
    result = await run_in_threadpool(_check_image_bytes, raw)
    return PredictResponse(result=result)


@app.post("/api/v1/predict/json", response_model=PredictResponse, dependencies=_auth)
def predict_base64(body: PredictRequest):
    """Predict liveness from a base64-encoded image."""
    img = _decode_base64_image(body.image_base64)
    try:
        result = _get_pipeline().check(img)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    return PredictResponse(result=result)


@app.post("/api/v1/predict/batch", response_model=BatchPredictResponse, dependencies=_auth)
def predict_batch(body: BatchPredictRequest):
    """Batch prediction from base64-encoded images."""
    pipeline = _get_pipeline()
    settings = _get_settings()

    if len(body.images) > settings.api.max_batch_size:
        raise HTTPException(
            status_code=400,
            detail=f"Batch size {len(body.images)} exceeds max {settings.api.max_batch_size}",
        )

    results: list[FASResult | dict] = []
    ok = 0
    fail = 0
    for b64 in body.images:
        try:
            img = _decode_base64_image(b64)
            results.append(pipeline.check(img))
            ok += 1
        except RuntimeError as e:
            raise HTTPException(status_code=503, detail=str(e)) from e
        except Exception as e:
            results.append({"error": _http_detail(e)})
            fail += 1

    return BatchPredictResponse(
        results=results, total=len(body.images), successful=ok, failed=fail
    )


@app.post("/api/v1/predict/frames", response_model=VideoPredictResponse, dependencies=_auth)
def predict_frames(body: VideoPredictRequest):
    """Liveness over several base64-encoded frames of the same subject."""
    max_frames = _get_settings().api.max_video_frames
    if len(body.frames) > max_frames:
        raise HTTPException(
            status_code=400,
            detail=f"Frame count {len(body.frames)} exceeds max {max_frames}",
        )
    frames = [_decode_base64_image(b64) for b64 in body.frames]
    try:
        result = _get_pipeline().check_frames(frames)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    return VideoPredictResponse(result=result)


def _check_video(raw: bytes):
    try:
        return _get_pipeline().check_video_bytes(raw, _get_settings().api.max_video_frames)
    except ValueError as e:
        msg = str(e)
        code = 400 if msg.startswith("Cannot") else 422
        raise HTTPException(status_code=code, detail=msg)


@app.post("/api/v1/predict/video", response_model=VideoPredictResponse, dependencies=_auth)
async def predict_video(file: UploadFile = File(...)):
    """Liveness from an uploaded short video (frames sampled evenly)."""
    raw = await _read_limited(file, _get_settings().api.max_video_bytes, "Video")
    result = await run_in_threadpool(_check_video, raw)
    return VideoPredictResponse(result=result)


@app.get("/api/v1/health", response_model=HealthResponse)
def health():
    """Health check with real model status (HTTP 503 when degraded)."""
    pipeline = _get_pipeline()
    ready = pipeline.is_ready and pipeline.detector_loaded
    body = HealthResponse(
        status="ok" if ready else "degraded",
        models_loaded=pipeline.model_status,
        face_detector_loaded=pipeline.detector_loaded,
    )
    if not ready:
        return JSONResponse(status_code=503, content=body.model_dump())
    return body


@app.get("/api/v1/config", dependencies=_auth)
def get_config():
    """Return current configuration (sanitized: no API key, no directory paths)."""
    settings = _get_settings()
    if not settings.api.expose_config:
        raise HTTPException(status_code=404, detail="Not found")
    data = settings.model_dump()
    data["api"]["api_key"] = "***" if settings.api.api_key else None
    data["face_detection"]["model_path"] = Path(data["face_detection"]["model_path"]).name
    for m in data["pad_models"]:
        m["path"] = Path(m["path"]).name
    return data


def main():
    """Entry point for ``fas-service`` console script."""
    settings = load_settings()
    logging.basicConfig(level=logging.INFO)
    uvicorn.run(
        "fas_service.api:app",
        host=settings.api.host,
        port=settings.api.port,
        log_level="info",
    )


if __name__ == "__main__":
    main()
