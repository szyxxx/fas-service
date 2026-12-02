"""Pydantic schemas for FAS service API request/response models."""
from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class FASVerdict(str, Enum):
    """Face anti-spoofing verdict."""

    LIVE = "LIVE"
    SPOOF = "SPOOF"
    UNCERTAIN = "UNCERTAIN"


class FaceBBox(BaseModel):
    """Face bounding box in pixel coordinates."""

    x: float
    y: float
    w: float
    h: float
    detection_score: float = Field(ge=0.0, le=1.0)


class FaceQuality(BaseModel):
    """Face-quality gate measurements and verdict."""

    passed: bool
    reasons: list[str] = Field(default_factory=list)
    sharpness: float
    brightness: float
    face_min_side: float
    roll_deg: float
    yaw_ratio: float
    n_faces: int


class FASResult(BaseModel):
    """Structured result from the FAS pipeline."""

    is_live: bool
    verdict: FASVerdict
    confidence: float = Field(ge=0.0, le=1.0)
    spoof_probability: float = Field(ge=0.0, le=1.0)
    scores: dict[str, float] = Field(
        default_factory=dict,
        description="Per-model spoof probabilities",
    )
    face_bbox: Optional[FaceBBox] = None
    decision_threshold: float = Field(ge=0.0, le=1.0)
    ensemble_strategy: str = "weighted"
    quality: Optional[FaceQuality] = None
    attack_probs: Optional[dict[str, float]] = None
    operating_mode: str = "custom"


class VideoFrameSummary(BaseModel):
    """Per-frame summary inside a video/multi-frame result."""

    frame_index: int
    face_detected: bool
    quality_passed: bool
    spoof_probability: Optional[float] = None
    verdict: Optional[FASVerdict] = None
    quality_reasons: list[str] = Field(default_factory=list)


class VideoFASResult(BaseModel):
    """Aggregated result over several frames of the same subject."""

    is_live: bool
    verdict: FASVerdict
    confidence: float = Field(ge=0.0, le=1.0)
    spoof_probability: float = Field(ge=0.0, le=1.0)
    pooled_scores: dict[str, float] = Field(default_factory=dict)
    attack_probs: Optional[dict[str, float]] = None
    total_frames: int
    valid_frames: int
    rejected_quality_frames: int
    no_face_frames: int
    pooling_strategy: str
    decision_threshold: float = Field(ge=0.0, le=1.0)
    operating_mode: str = "custom"
    temporal_motion_std: float
    temporal_frame_diff: float
    temporal_score_std: float
    frames: list[VideoFrameSummary] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


# ── API request / response models ──


class PredictRequest(BaseModel):
    """Base64-encoded image prediction request."""

    image_base64: str = Field(
        ...,
        max_length=15_000_000,
        description="Base64-encoded image (JPEG/PNG)",
    )


class BatchPredictRequest(BaseModel):
    """Batch prediction request with multiple base64 images."""

    images: list[str] = Field(..., min_length=1, description="List of base64-encoded images")


class VideoPredictRequest(BaseModel):
    """Multi-frame prediction request with base64-encoded frames."""

    frames: list[str] = Field(..., min_length=1, description="Base64-encoded frames (same subject)")


class PredictResponse(BaseModel):
    """Single prediction response."""

    success: bool = True
    result: FASResult


class BatchPredictResponse(BaseModel):
    """Batch prediction response."""

    success: bool = True
    results: list[FASResult | dict]
    total: int
    successful: int
    failed: int


class VideoPredictResponse(BaseModel):
    """Video / multi-frame prediction response."""

    success: bool = True
    result: VideoFASResult


class HealthResponse(BaseModel):
    """Health check response."""

    status: str = "ok"
    models_loaded: dict[str, bool] = Field(default_factory=dict)
    face_detector_loaded: bool = False
    version: str = "0.1.0"


class ErrorResponse(BaseModel):
    """Error response."""

    success: bool = False
    error: str
    detail: Optional[str] = None

