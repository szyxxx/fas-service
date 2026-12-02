"""Integration tests for FAS Service REST API."""
import base64
import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from fas_service import api as api_module
from fas_service.api import app

client = TestClient(app)

HYBRID_MODELS = {"fas_convnext_tiny_s15", "fas_dinov2_s_s25", "minifas_v1se"}


@pytest.fixture
def secured_settings(monkeypatch):
    """Per-test copy of the live settings; monkeypatch restores `api._settings` afterwards."""
    settings = api_module._get_settings().model_copy(deep=True)
    monkeypatch.setattr(api_module, "_settings", settings)
    return settings


def _encode_to_bytes(img: np.ndarray, ext: str = ".jpg") -> bytes:
    _, buf = cv2.imencode(ext, img)
    return buf.tobytes()


def _encode_to_base64(img: np.ndarray, ext: str = ".jpg") -> str:
    raw = _encode_to_bytes(img, ext)
    return base64.b64encode(raw).decode("utf-8")


def test_health_endpoint():
    resp = client.get("/api/v1/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert set(data["models_loaded"]) == HYBRID_MODELS
    assert all(data["models_loaded"].values())
    assert data["face_detector_loaded"] is True


def test_config_endpoint():
    resp = client.get("/api/v1/config")
    assert resp.status_code == 200
    data = resp.json()
    assert "face_detection" in data
    assert "pad_models" in data
    assert "ensemble" in data
    assert "api" in data


def test_predict_file_upload(sample_face_image):
    img_bytes = _encode_to_bytes(sample_face_image)
    files = {"file": ("test.jpg", img_bytes, "image/jpeg")}
    resp = client.post("/api/v1/predict", files=files)
    assert resp.status_code == 200
    data = resp.json()
    assert data["success"] is True
    res = data["result"]
    assert "is_live" in res
    assert "verdict" in res
    assert "spoof_probability" in res
    assert res["face_bbox"] is not None
    assert res["face_bbox"]["w"] > 0


def test_predict_file_no_face(blank_image):
    img_bytes = _encode_to_bytes(blank_image)
    files = {"file": ("blank.jpg", img_bytes, "image/jpeg")}
    resp = client.post("/api/v1/predict", files=files)
    assert resp.status_code == 422
    assert "No face detected" in resp.json()["detail"]


def test_predict_file_corrupt():
    files = {"file": ("bad.jpg", b"not-a-valid-image", "image/jpeg")}
    resp = client.post("/api/v1/predict", files=files)
    assert resp.status_code == 400


def test_predict_json_base64(sample_face_image):
    b64_str = _encode_to_base64(sample_face_image)
    resp = client.post("/api/v1/predict/json", json={"image_base64": b64_str})
    assert resp.status_code == 200
    data = resp.json()
    assert data["success"] is True
    assert "is_live" in data["result"]


def test_predict_json_invalid_base64():
    resp = client.post("/api/v1/predict/json", json={"image_base64": "!!!not_valid_b64!!!"})
    assert resp.status_code in (400, 422)


def test_predict_batch(sample_face_image, blank_image):
    b64_good = _encode_to_base64(sample_face_image)
    b64_blank = _encode_to_base64(blank_image)

    resp = client.post("/api/v1/predict/batch", json={"images": [b64_good, b64_blank]})
    assert resp.status_code == 200
    data = resp.json()
    assert data["total"] == 2
    assert data["successful"] == 1
    assert data["failed"] == 1
    assert len(data["results"]) == 2


def test_predict_batch_exceeds_limit(blank_image):
    b64 = _encode_to_base64(blank_image)
    # Default limit is 16
    resp = client.post("/api/v1/predict/batch", json={"images": [b64] * 17})
    assert resp.status_code == 400
    assert "exceeds max" in resp.json()["detail"]



# ───────────────────────── Phase 4 additions ─────────────────────────


def test_predict_returns_hybrid_fields(sample_face_image):
    resp = client.post("/api/v1/predict/json", json={"image_base64": _encode_to_base64(sample_face_image)})
    assert resp.status_code == 200
    res = resp.json()["result"]
    assert set(res["scores"]) == HYBRID_MODELS
    assert res["ensemble_strategy"] == "logit_stacking"
    assert res["operating_mode"] == "balanced"
    assert res["quality"]["passed"] is True
    assert set(res["attack_probs"]) == {"live", "replay", "print", "print_cut", "paper_mask", "mask3d"}


def test_health_degraded_returns_503(monkeypatch):
    pipeline = api_module._get_pipeline()
    monkeypatch.setattr(pipeline, "_models", {})
    monkeypatch.setattr(pipeline, "_model_status", {name: False for name in HYBRID_MODELS})
    resp = client.get("/api/v1/health")
    assert resp.status_code == 503
    data = resp.json()
    assert data["status"] == "degraded"
    assert not any(data["models_loaded"].values())
    # monkeypatch undo → healthy again (no state leak)
    monkeypatch.undo()
    assert client.get("/api/v1/health").status_code == 200


def test_health_degraded_when_partial_model_missing(monkeypatch):
    """One of three enabled models failed to load → degraded (503), not a silent partial ensemble."""
    pipeline = api_module._get_pipeline()
    missing = "fas_dinov2_s_s25"
    monkeypatch.setattr(pipeline, "_models", {k: v for k, v in pipeline._models.items() if k != missing})
    monkeypatch.setattr(pipeline, "_model_status", {n: n != missing for n in HYBRID_MODELS})
    assert pipeline.is_ready is False
    resp = client.get("/api/v1/health")
    assert resp.status_code == 503
    data = resp.json()
    assert data["status"] == "degraded"
    assert data["models_loaded"][missing] is False
    assert sum(data["models_loaded"].values()) == 2
    monkeypatch.undo()
    assert client.get("/api/v1/health").status_code == 200


def test_predict_video_uses_video_operating_threshold(video_bytes, perturbed_frames):
    pipeline = api_module._get_pipeline()
    assert pipeline.settings.ensemble.operating_mode == "balanced"
    resp = client.post("/api/v1/predict/video", files={"file": ("clip.mp4", video_bytes, "video/mp4")})
    assert resp.status_code == 200
    res = resp.json()["result"]
    assert res["decision_threshold"] == pytest.approx(0.2756)
    assert res["operating_mode"] == "balanced"

    frames = [_encode_to_base64(f) for f in perturbed_frames(3)]
    res = client.post("/api/v1/predict/frames", json={"frames": frames}).json()["result"]
    assert res["decision_threshold"] == pytest.approx(0.2756)
    # single-image endpoint keeps the frame-level threshold
    single = client.post("/api/v1/predict/json", json={"image_base64": frames[0]}).json()["result"]
    assert single["decision_threshold"] == pytest.approx(0.3921)


def test_partial_model_failure_returns_503(sample_face_image, monkeypatch):
    pipeline = api_module._get_pipeline()
    victim = pipeline._models["minifas_v1se"]

    def boom(*a, **k):
        raise RuntimeError("simulated model crash")

    monkeypatch.setattr(victim, "predict_detail", boom)
    resp = client.post("/api/v1/predict/json", json={"image_base64": _encode_to_base64(sample_face_image)})
    assert resp.status_code == 503
    assert "Incomplete PAD ensemble" in resp.json()["detail"]


def test_config_sanitized(secured_settings):
    resp = client.get("/api/v1/config")
    assert resp.status_code == 200
    data = resp.json()
    assert "/home/" not in resp.text and "\\" not in resp.text
    assert "/" not in data["face_detection"]["model_path"]
    assert [m["name"] for m in data["pad_models"]] == [
        "fas_convnext_tiny_s15", "fas_dinov2_s_s25", "minifas_v1se"]
    for m in data["pad_models"]:
        assert "/" not in m["path"] and m["path"].endswith(".onnx")
    assert data["api"]["api_key"] is None

    secured_settings.api.api_key = "test-secret-key"
    resp = client.get("/api/v1/config", headers={"X-API-Key": "test-secret-key"})
    assert resp.status_code == 200
    assert resp.json()["api"]["api_key"] == "***"
    assert "test-secret-key" not in resp.text

    secured_settings.api.expose_config = False
    assert client.get("/api/v1/config", headers={"X-API-Key": "test-secret-key"}).status_code == 404


def test_api_key_auth(secured_settings, sample_face_image):
    secured_settings.api.api_key = "test-secret-key"
    body = {"image_base64": _encode_to_base64(sample_face_image)}

    assert client.post("/api/v1/predict/json", json=body).status_code == 401
    assert client.post("/api/v1/predict/json", json=body, headers={"X-API-Key": "wrong"}).status_code == 401
    ok = client.post("/api/v1/predict/json", json=body, headers={"X-API-Key": "test-secret-key"})
    assert ok.status_code == 200 and ok.json()["success"] is True

    # health stays public
    assert client.get("/api/v1/health").status_code == 200
    # other protected routes too
    assert client.get("/api/v1/config").status_code == 401


def test_upload_size_limit_returns_413(secured_settings, sample_face_image):
    img_bytes = _encode_to_bytes(sample_face_image)
    secured_settings.api.max_upload_bytes = len(img_bytes) // 2
    resp = client.post("/api/v1/predict", files={"file": ("big.jpg", img_bytes, "image/jpeg")})
    assert resp.status_code == 413
    resp = client.post(
        "/api/v1/predict/json", json={"image_base64": base64.b64encode(img_bytes).decode()}
    )
    assert resp.status_code == 413


def test_predict_frames_endpoint(perturbed_frames):
    frames = [_encode_to_base64(f) for f in perturbed_frames(3)]
    resp = client.post("/api/v1/predict/frames", json={"frames": frames})
    assert resp.status_code == 200
    data = resp.json()
    assert data["success"] is True
    res = data["result"]
    assert res["total_frames"] == 3 and res["valid_frames"] == 3
    assert res["verdict"] in ("LIVE", "SPOOF", "UNCERTAIN")
    assert set(res["pooled_scores"]) == HYBRID_MODELS
    assert res["temporal_frame_diff"] > 0
    assert res["pooling_strategy"] == "trimmed_mean"
    assert len(res["frames"]) == 3


def test_predict_frames_limits_and_errors(blank_image, secured_settings):
    b64 = _encode_to_base64(blank_image)
    secured_settings.api.max_video_frames = 2
    resp = client.post("/api/v1/predict/frames", json={"frames": [b64] * 3})
    assert resp.status_code == 400 and "exceeds max" in resp.json()["detail"]
    resp = client.post("/api/v1/predict/frames", json={"frames": [b64, b64]})
    assert resp.status_code == 422  # no face in any frame


def test_predict_video_endpoint(video_bytes):
    resp = client.post("/api/v1/predict/video", files={"file": ("clip.mp4", video_bytes, "video/mp4")})
    assert resp.status_code == 200
    data = resp.json()
    assert data["success"] is True
    assert data["result"]["valid_frames"] >= 2
    assert set(data["result"]["pooled_scores"]) == HYBRID_MODELS

    bad = client.post("/api/v1/predict/video", files={"file": ("bad.mp4", b"corrupt-bytes", "video/mp4")})
    assert bad.status_code == 400


def test_video_size_limit_returns_413(secured_settings, video_bytes):
    secured_settings.api.max_video_bytes = len(video_bytes) // 2
    resp = client.post("/api/v1/predict/video", files={"file": ("clip.mp4", video_bytes, "video/mp4")})
    assert resp.status_code == 413


def test_predict_batch_partial_failure_returns_503(monkeypatch, sample_face_image):
    pipeline = api_module._get_pipeline()
    victim = pipeline._models["minifas_v1se"]

    def boom(*a, **k):
        raise RuntimeError("onnx boom")

    monkeypatch.setattr(victim, "predict_detail", boom)
    b64 = _encode_to_base64(sample_face_image)
    resp = client.post("/api/v1/predict/batch", json={"images": [b64]})
    assert resp.status_code == 503
    assert "Incomplete PAD ensemble" in resp.json()["detail"]
