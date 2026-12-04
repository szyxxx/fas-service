# Integration Guide: Service & Python Package

The **recommended** way to integrate is the single-file model + [`sdk/python/fas_hybrid.py`](../sdk/python/fas_hybrid.py),
specified in [MODEL_CARD.md](MODEL_CARD.md). This page covers the two other options that use the full
`fas_service` package with the split ONNX models: an in-process Python pipeline and a FastAPI microservice.

## Setup

```bash
git clone https://github.com/szyxxx/fas-service.git
cd fas-service
uv sync                                                     # Python 3.12 environment

# Fine-tuned split models from Release v1.0.0, SHA-256 verified
# (uses authenticated `gh` automatically for private repos, or GITHUB_TOKEN / GH_TOKEN)
uv run python scripts/download_models.py                   # FP32 (198 MB)
uv run python scripts/download_models.py --precision fp16  # 99 MB, same accuracy
uv run python scripts/download_models.py --precision int8  # 57 MB, ~2x faster CPU
uv run python scripts/download_models.py --fused --precision all   # single-file fas_hybrid*.onnx + YuNet

uv run pytest tests/ -v                                     # 64 tests
```

YuNet, MiniFASNet V1SE/V2 and `anti-spoof-mn3` are committed in `models/`. To use FP16/INT8 split models,
point `path:` in `config.yaml` at them; calibration and stacking weights stay unchanged:

```yaml
pad_models:
  - name: fas_convnext_tiny_s15
    path: "models/fas_convnext_tiny_s15_fp16.onnx"   # or _int8.onnx
    # ...keep temperature / bias / weight unchanged
  - name: fas_dinov2_s_s25
    path: "models/fas_dinov2_s_s25_fp16.onnx"        # or _int8.onnx
    # ...
```

## In-Process Python (`FASPipeline`)

```python
import cv2
from fas_service import FASPipeline, FASVerdict

# Initialize once at worker/service startup
pipeline = FASPipeline.from_config("config.yaml")

# 1. Single-frame check
result = pipeline.check(cv2.imread("selfie.jpg"))  # raises ValueError if no face detected
if result.quality and not result.quality.passed:
    # e.g., ["too_dark"], ["too_blurry"], ["multi_face"], ["face_too_small"]
    print("Prompt user to recapture:", result.quality.reasons)
elif result.is_live:
    print(f"LIVE (confidence={result.confidence:.3f}, p_spoof={result.spoof_probability:.4f})")
    face_box = result.face_bbox  # reuse bbox for downstream face recognition
elif result.verdict == FASVerdict.UNCERTAIN:
    print("Borderline score — request retry")
else:
    print("SPOOF detected:", result.attack_probs)

# 2. Multi-frame video burst (recommended for stronger accuracy)
video = pipeline.check_frames(frames_bgr)  # returns VideoFASResult
print(
    video.verdict,
    video.valid_frames,
    video.spoof_probability,
    video.temporal_frame_diff,
    video.warnings,
)

# 3. Direct from uploaded video bytes
with open("kyc_clip.mp4", "rb") as f:
    video = pipeline.check_video_bytes(f.read())
```

## REST Microservice

```bash
uv run fas-service            # http://0.0.0.0:8000, Swagger UI at /docs
```

| Method & Route | Description |
| :--- | :--- |
| `POST /api/v1/predict` | Multipart image file upload (`file`) → `PredictResponse` |
| `POST /api/v1/predict/json` | JSON `{"image_base64": "..."}` (supports data-URI prefix, strict validation) |
| `POST /api/v1/predict/batch` | JSON `{"images": [...]}` up to `api.max_batch_size` (fails with `503` if ensemble incomplete) |
| `POST /api/v1/predict/frames` | JSON `{"frames": [...]}` — single-subject multi-frame `trimmed_mean` pooling |
| `POST /api/v1/predict/video` | Multipart video upload (`file`) — auto-rotation, pixel cap, bounded-RAM sampling |
| `GET /api/v1/health` | Real detector & per-model load status (returns HTTP `503` when `degraded`; exempt from auth) |
| `GET /api/v1/config` | Sanitized config (basenames only, redacted `api_key`; disable with `api.expose_config: false`) |

```bash
# Single image with optional API key
curl -X POST http://localhost:8000/api/v1/predict \
  -H "X-API-Key: $FAS_API_KEY" \
  -F "file=@selfie.jpg"

# Video clip liveness check
curl -X POST http://localhost:8000/api/v1/predict/video \
  -H "X-API-Key: $FAS_API_KEY" \
  -F "file=@kyc_clip.mp4"
```

**Environment Overrides**: Any field in `config.yaml` can be overridden via `FAS_` environment variables (using `__` for nesting):

```bash
export FAS_API__PORT=9000
export FAS_API__API_KEY="your-secret-token"
export FAS_API__EXPOSE_CONFIG=false
export FAS_ENSEMBLE__OPERATING_MODE=strict_security
export FAS_ENSEMBLE__MIN_TEMPORAL_DIFF=1.0
export FAS_ONNX_DEVICE=cpu
```

Example `/api/v1/predict` response:

```json
{
  "success": true,
  "result": {
    "is_live": true,
    "verdict": "LIVE",
    "confidence": 0.7039,
    "spoof_probability": 0.2961,
    "scores": {
      "fas_convnext_tiny_s15": 0.0712,
      "fas_dinov2_s_s25": 0.0578,
      "minifas_v1se": 0.9701
    },
    "face_bbox": { "x": 129.5, "y": 118.1, "w": 78.4, "h": 106.8, "detection_score": 0.932 },
    "decision_threshold": 0.3921,
    "ensemble_strategy": "logit_stacking",
    "operating_mode": "balanced",
    "quality": {
      "passed": true,
      "reasons": [],
      "sharpness": 235.2,
      "brightness": 111.4,
      "face_min_side": 78.4,
      "roll_deg": 0.0,
      "yaw_ratio": 0.14,
      "n_faces": 1
    },
    "attack_probs": {
      "live": 0.954,
      "replay": 0.011,
      "print": 0.007,
      "print_cut": 0.007,
      "paper_mask": 0.009,
      "mask3d": 0.012
    }
  }
}
```

## Deployment Hardening

- Set `FAS_API__API_KEY`, restrict `cors_origins` (avoid `"*"` with credentials), set `api.expose_config: false`, and run behind HTTPS + rate limiting.
- `ensemble.require_all_models: true` (always enforced for `logit_stacking`) fails closed with HTTP `503` instead of serving partial, uncalibrated scores.
- Optionally set `ensemble.min_temporal_diff` (e.g. `1.0`) to flag near-identical frames (`static_frames_suspected`) in video requests.
- Recalibrate `operating_points` / `video_operating_points` on your own devices before hard-blocking (see [MODEL_CARD.md §9](MODEL_CARD.md#9-deployment-checklist)).
