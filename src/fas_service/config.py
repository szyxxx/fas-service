"""Configuration with Pydantic Settings.

Precedence (highest first): explicit ``Settings(...)`` kwargs, ``FAS_*`` environment
variables, ``.env``, YAML file (only via :meth:`Settings.from_yaml`), file secrets, defaults.
"""
from __future__ import annotations

from contextvars import ContextVar
from pathlib import Path
from typing import Any, Literal, Optional

import yaml
from pydantic import BaseModel, Field
from pydantic.fields import FieldInfo
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "config.yaml"

# YAML path consulted by `_YamlConfigSource` while `Settings.from_yaml` is constructing.
_yaml_path_ctx: ContextVar[Path | None] = ContextVar("fas_yaml_path", default=None)


class FaceDetectionConfig(BaseModel):
    """Face detection parameters."""

    model_path: str = str(PROJECT_ROOT / "models" / "face_detection_yunet_2023mar.onnx")
    score_threshold: float = 0.6
    max_side: int = 640


class PADModelConfig(BaseModel):
    """Single PAD model entry."""

    name: str
    path: str
    weight: float = 1.0
    enabled: bool = True
    model_type: Literal["auto", "minifas", "mn3", "timm"] = "auto"
    scale: Optional[float] = None
    input_size: Optional[int] = None
    color_order: Literal["RGB", "BGR"] = "RGB"
    crop_mode: Literal["context", "scaled_rect", "scaled_square"] = "context"
    mean: list[float] = Field(default_factory=lambda: [0.485, 0.456, 0.406])
    std: list[float] = Field(default_factory=lambda: [0.229, 0.224, 0.225])
    temperature: float = Field(1.0, gt=0.0)
    bias: float = 0.0


class EnsembleConfig(BaseModel):
    """Ensemble strategy parameters."""

    strategy: Literal[
        "average", "weighted", "max_conservative", "logit_weighted", "logit_stacking"
    ] = "weighted"
    spoof_threshold: float = Field(0.25, ge=0.0, le=1.0)
    uncertain_margin: float = Field(
        0.08,
        ge=0.0,
        le=0.5,
        description="Margin around threshold for UNCERTAIN verdict",
    )
    stacking_bias: float = 0.0
    operating_mode: Literal["custom", "balanced", "ekyc_convenience", "strict_security"] = "custom"
    operating_points: dict[str, dict[str, float]] = Field(default_factory=dict)
    video_operating_points: dict[str, dict[str, float]] = Field(default_factory=dict)
    require_all_models: bool = True
    video_pooling: Literal["mean", "trimmed_mean", "p75", "max"] = "trimmed_mean"
    video_min_valid_frames: int = Field(2, ge=1)
    min_temporal_diff: float = Field(0.0, ge=0.0)


class QualityGateConfig(BaseModel):
    """Face-quality gate thresholds."""

    enabled: bool = True
    min_face_size: int = 64
    min_sharpness: float = 15.0
    min_brightness: float = 25.0
    max_brightness: float = 240.0
    max_roll_deg: float = 35.0
    max_yaw_ratio: float = 0.65
    reject_multi_face: bool = True
    multi_face_area_ratio: float = 0.25


class APIConfig(BaseModel):
    """API server parameters."""

    host: str = "0.0.0.0"
    port: int = 8000
    cors_origins: list[str] = ["*"]
    max_batch_size: int = 16
    api_key: Optional[str] = None
    max_upload_bytes: int = 10 * 1024 * 1024
    max_image_pixels: int = 20_000_000
    max_video_bytes: int = 50 * 1024 * 1024
    max_video_frames: int = 16
    expose_config: bool = True


def _default_pad_models() -> list[PADModelConfig]:
    """Production `hybrid_ens` ensemble (mirrors config.yaml; calibration in reports/calibration.json)."""
    models = PROJECT_ROOT / "models"
    return [
        PADModelConfig(
            name="fas_convnext_tiny_s15", path=str(models / "fas_convnext_tiny_s15.onnx"),
            model_type="timm", scale=1.5, input_size=224, color_order="RGB", crop_mode="context",
            temperature=1.145623, bias=1.044379, weight=0.216203,
        ),
        PADModelConfig(
            name="fas_dinov2_s_s25", path=str(models / "fas_dinov2_s_s25.onnx"),
            model_type="timm", scale=2.5, input_size=224, color_order="RGB", crop_mode="context",
            temperature=0.656437, bias=1.303269, weight=0.791362,
        ),
        PADModelConfig(
            name="minifas_v1se", path=str(models / "4_0_0_80x80_MiniFASNetV1SE.onnx"),
            model_type="minifas", scale=4.0,
            temperature=2.985394, bias=0.454959, weight=0.508974,
        ),
    ]


def _default_ensemble() -> EnsembleConfig:
    """Production ensemble: logit stacking + calibrated operating points (balanced)."""
    return EnsembleConfig(
        strategy="logit_stacking",
        stacking_bias=0.126300,
        operating_mode="balanced",
        spoof_threshold=0.3921,
        uncertain_margin=0.08,
        operating_points={
            "strict_security": {"spoof_threshold": 0.3506, "uncertain_margin": 0.08},
            "balanced": {"spoof_threshold": 0.3921, "uncertain_margin": 0.08},
            "ekyc_convenience": {"spoof_threshold": 0.4245, "uncertain_margin": 0.08},
        },
        video_operating_points={
            "strict_security": {"spoof_threshold": 0.2407, "uncertain_margin": 0.08},
            "balanced": {"spoof_threshold": 0.2756, "uncertain_margin": 0.08},
            "ekyc_convenience": {"spoof_threshold": 0.3203, "uncertain_margin": 0.08},
        },
        require_all_models=True,
        video_pooling="trimmed_mean",
        video_min_valid_frames=2,
        min_temporal_diff=0.0,
    )


class _YamlConfigSource(PydanticBaseSettingsSource):
    """Settings source reading the YAML file named by `_yaml_path_ctx` (if any)."""

    def get_field_value(self, field: FieldInfo, field_name: str) -> tuple[Any, str, bool]:
        return None, field_name, False  # unused: __call__ returns the whole mapping

    def __call__(self) -> dict[str, Any]:
        path = _yaml_path_ctx.get()
        if path is None or not path.exists():
            return {}
        with open(path) as f:
            data = yaml.safe_load(f) or {}
        return data if isinstance(data, dict) else {}


class Settings(BaseSettings):
    """Root settings — explicit kwargs > FAS_* env > YAML (via from_yaml) > defaults."""

    face_detection: FaceDetectionConfig = Field(default_factory=FaceDetectionConfig)
    pad_models: list[PADModelConfig] = Field(default_factory=_default_pad_models)
    ensemble: EnsembleConfig = Field(default_factory=_default_ensemble)
    quality_gate: QualityGateConfig = Field(default_factory=QualityGateConfig)
    api: APIConfig = Field(default_factory=APIConfig)
    onnx_threads: int = 0
    onnx_device: Literal["auto", "cpu", "cuda"] = "auto"

    model_config = {"env_prefix": "FAS_", "env_nested_delimiter": "__"}

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            _YamlConfigSource(settings_cls),
            file_secret_settings,
        )

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> Settings:
        """Load settings from YAML; `FAS_*` env vars override YAML values."""
        cfg_path = Path(path) if path else DEFAULT_CONFIG
        token = _yaml_path_ctx.set(cfg_path)
        try:
            return cls()
        finally:
            _yaml_path_ctx.reset(token)


def load_settings(config_path: Optional[str | Path] = None) -> Settings:
    """Convenience loader."""
    return Settings.from_yaml(config_path)
