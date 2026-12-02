"""Deteksi wajah (YuNet) dan pemotongan wilayah wajah untuk model PAD."""
from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .config import QualityGateConfig
from .schemas import FaceQuality

MODEL_DIR = Path(__file__).resolve().parents[2] / "models"


@dataclass
class Face:
    """Kotak wajah dalam piksel citra asal: x, y, lebar, tinggi."""

    x: float
    y: float
    w: float
    h: float
    score: float
    landmarks: np.ndarray | None = None  # 5 titik (x, y)

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        return (self.x, self.y, self.w, self.h)


class FaceDetector:
    """Pembungkus YuNet. Citra besar diperkecil dulu supaya waktu deteksi stabil."""

    def __init__(self, model_path: str | Path | None = None, score_thr: float = 0.6, max_side: int = 640):
        path = str(model_path or MODEL_DIR / "face_detection_yunet_2023mar.onnx")
        self._det = cv2.FaceDetectorYN.create(path, "", (320, 320), score_thr, 0.3, 50)
        self.max_side = max_side
        self._lock = threading.Lock()  # cv2.FaceDetectorYN is stateful (input size) → not thread-safe

    def detect(self, img_bgr: np.ndarray) -> list[Face]:
        h, w = img_bgr.shape[:2]
        s = min(1.0, self.max_side / max(h, w))
        small = cv2.resize(img_bgr, (max(1, round(w * s)), max(1, round(h * s)))) if s < 1.0 else img_bgr
        with self._lock:
            self._det.setInputSize((small.shape[1], small.shape[0]))
            _, out = self._det.detect(small)
        faces: list[Face] = []
        if out is None:
            return faces
        for r in out:
            x, y, bw, bh = (r[:4] / s).tolist()
            faces.append(Face(x, y, bw, bh, float(r[14]), (r[4:14] / s).reshape(5, 2)))
        faces.sort(key=lambda f: f.w * f.h, reverse=True)
        return faces


def scaled_box(src_w: int, src_h: int, bbox, scale: float) -> tuple[int, int, int, int]:
    """Kotak persegi panjang `scale` kali kotak wajah, digeser agar tetap di dalam citra.

    Mengikuti cara Silent-Face-Anti-Spoofing: skala diturunkan bila kotak melebihi citra.
    Mengembalikan (x1, y1, x2, y2) inklusif.
    """
    x, y, bw, bh = bbox
    bw, bh = max(bw, 1.0), max(bh, 1.0)
    scale = min((src_h - 1) / bh, (src_w - 1) / bw, scale)
    nw, nh = bw * scale, bh * scale
    cx, cy = x + bw / 2, y + bh / 2
    x1, y1, x2, y2 = cx - nw / 2, cy - nh / 2, cx + nw / 2, cy + nh / 2
    if x1 < 0:
        x2 -= x1
        x1 = 0
    if y1 < 0:
        y2 -= y1
        y1 = 0
    if x2 > src_w - 1:
        x1 -= x2 - src_w + 1
        x2 = src_w - 1
    if y2 > src_h - 1:
        y1 -= y2 - src_h + 1
        y2 = src_h - 1
    return int(max(x1, 0)), int(max(y1, 0)), int(x2), int(y2)


def crop_scaled(img_bgr: np.ndarray, bbox, scale: float, out_size: int | None = None) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    x1, y1, x2, y2 = scaled_box(w, h, bbox, scale)
    crop = img_bgr[y1 : y2 + 1, x1 : x2 + 1]
    if out_size:
        crop = cv2.resize(crop, (out_size, out_size), interpolation=cv2.INTER_AREA if crop.shape[0] > out_size else cv2.INTER_LINEAR)
    return crop


def square_box(bbox) -> tuple[float, float, float, float]:
    """Kotak wajah dijadikan persegi (sisi = sisi terpanjang), pusat tetap."""
    x, y, bw, bh = bbox
    s = max(bw, bh)
    return (x + bw / 2 - s / 2, y + bh / 2 - s / 2, s, s)


def context_crop(img_bgr: np.ndarray, bbox, scale: float = 3.0, out_size: int = 336) -> np.ndarray:
    """Persegi `scale` x sisi terpanjang kotak wajah, wajah di tengah, luar citra diisi hitam."""
    x, y, w, h = bbox
    side = max(float(w), float(h), 1.0) * scale
    cx, cy = x + w / 2, y + h / 2
    k = out_size / side
    m = np.array([[k, 0, out_size / 2 - cx * k], [0, k, out_size / 2 - cy * k]], np.float32)
    interp = cv2.INTER_AREA if side > out_size else cv2.INTER_LINEAR
    return cv2.warpAffine(
        img_bgr, m, (out_size, out_size), flags=interp,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )


def assess_face_quality(img_bgr: np.ndarray, faces: list[Face], cfg: QualityGateConfig) -> FaceQuality:
    """Quality gate for the largest face (`faces[0]`): size, blur, exposure, pose, multi-face."""
    face = faces[0]
    ih, iw = img_bgr.shape[:2]
    x1, y1 = max(int(face.x), 0), max(int(face.y), 0)
    x2, y2 = min(int(face.x + face.w), iw), min(int(face.y + face.h), ih)
    roi = img_bgr[y1:y2, x1:x2]
    if roi.size == 0:
        sharpness, brightness = 0.0, 0.0
    else:
        g = cv2.cvtColor(cv2.resize(roi, (128, 128)), cv2.COLOR_BGR2GRAY)
        sharpness = float(cv2.Laplacian(g, cv2.CV_64F).var())
        brightness = float(g.mean())

    face_min_side = float(min(face.w, face.h))

    roll_deg, yaw_ratio = 0.0, 0.0
    if face.landmarks is not None and len(face.landmarks) >= 3:
        re, le, nose = face.landmarks[0], face.landmarks[1], face.landmarks[2]
        roll_deg = abs(float(np.degrees(np.arctan2(le[1] - re[1], le[0] - re[0]))))
        eye_dist = max(float(np.hypot(le[0] - re[0], le[1] - re[1])), 1.0)
        yaw_ratio = abs(float(nose[0] - (re[0] + le[0]) / 2.0)) / eye_dist

    reasons: list[str] = []
    if face_min_side < cfg.min_face_size:
        reasons.append("face_too_small")
    if sharpness < cfg.min_sharpness:
        reasons.append("too_blurry")
    if brightness < cfg.min_brightness:
        reasons.append("too_dark")
    if brightness > cfg.max_brightness:
        reasons.append("too_bright")
    if roll_deg > cfg.max_roll_deg:
        reasons.append("excessive_roll")
    if yaw_ratio > cfg.max_yaw_ratio:
        reasons.append("excessive_yaw")
    if (
        cfg.reject_multi_face
        and len(faces) > 1
        and (faces[1].w * faces[1].h) >= cfg.multi_face_area_ratio * max(face.w * face.h, 1.0)
    ):
        reasons.append("multi_face")

    return FaceQuality(
        passed=not reasons,
        reasons=reasons,
        sharpness=sharpness,
        brightness=brightness,
        face_min_side=face_min_side,
        roll_deg=roll_deg,
        yaw_ratio=yaw_ratio,
        n_faces=len(faces),
    )
