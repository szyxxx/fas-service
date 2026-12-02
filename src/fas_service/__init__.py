"""FAS Service — Face Anti-Spoofing (Presentation Attack Detection).

Public API re-exports for convenient importing.
"""
from .schemas import FASResult, FASVerdict, FaceBBox, FaceQuality, VideoFASResult, VideoFrameSummary
from .pipeline import FASPipeline
from .config import Settings, load_settings

__all__ = [
    "FASPipeline",
    "FASResult",
    "FASVerdict",
    "FaceBBox",
    "FaceQuality",
    "VideoFASResult",
    "VideoFrameSummary",
    "Settings",
    "load_settings",
]
