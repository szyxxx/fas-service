"""fas_hybrid — reference integration for the single-file FAS model (`fas_hybrid*.onnx`).

One file, three dependencies (numpy, opencv-python[-headless] >= 4.8, onnxruntime >= 1.16).
It does everything around the ONNX graph that has to match training exactly:

    frame (BGR) -> YuNet face box -> quality gate -> 3 crops -> fas_hybrid.onnx -> threshold -> verdict

Thresholds, calibration and the quality-gate defaults are read from the ONNX metadata (`fas.spec`),
so swapping the model file is enough to pick up a recalibrated release.

    from fas_hybrid import FASHybrid
    fas = FASHybrid("models/fas_hybrid_fp16.onnx", "models/face_detection_yunet_2023mar.onnx")
    r = fas.predict(cv2.imread("selfie.jpg"))          # single frame
    r = fas.predict_frames(frames_bgr)                  # 2..16 frames of one subject
    if r["verdict"] == "LIVE": ...

Contract: docs/MODEL_CARD.md. Porting to another language: re-implement `make_crops` +
`assess_quality` + `decide` (about 80 lines) and run the ONNX with any ONNX Runtime binding.
"""
from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np
import onnxruntime as ort

__all__ = ["FASHybrid", "FaceBox", "QualityConfig", "make_crops", "context_crop", "crop_scaled", "assess_quality"]
__version__ = "1.0.0"

LIVE, SPOOF, UNCERTAIN = "LIVE", "SPOOF", "UNCERTAIN"


# ──────────────────────────────────────────────────────────────────────────── geometry / crops
@dataclass
class FaceBox:
    """Face box in ORIGINAL image pixels (x, y = top-left), YuNet convention."""

    x: float
    y: float
    w: float
    h: float
    score: float = 1.0
    landmarks: Optional[np.ndarray] = None  # 5x2: right eye, left eye, nose, mouth R, mouth L

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        return (self.x, self.y, self.w, self.h)


def context_crop(img_bgr: np.ndarray, bbox, scale: float, out_size: int) -> np.ndarray:
    """Square of side `scale * max(w, h)` centred on the face; outside the image is black (0)."""
    x, y, w, h = bbox
    side = max(float(w), float(h), 1.0) * scale
    cx, cy = x + w / 2, y + h / 2
    k = out_size / side
    m = np.array([[k, 0, out_size / 2 - cx * k], [0, k, out_size / 2 - cy * k]], np.float32)
    interp = cv2.INTER_AREA if side > out_size else cv2.INTER_LINEAR
    return cv2.warpAffine(img_bgr, m, (out_size, out_size), flags=interp,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def scaled_box(src_w: int, src_h: int, bbox, scale: float) -> tuple[int, int, int, int]:
    """Silent-Face box: `scale` x face box (not square), shrunk/shifted to stay inside the image."""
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


def crop_scaled(img_bgr: np.ndarray, bbox, scale: float) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    x1, y1, x2, y2 = scaled_box(w, h, bbox, scale)
    return img_bgr[y1 : y2 + 1, x1 : x2 + 1]


def make_crops(img_bgr: np.ndarray, bbox) -> dict[str, np.ndarray]:
    """The three uint8 RGB HWC crops the model expects, from the FULL original frame (not an aligned face)."""
    s15 = context_crop(img_bgr, bbox, 1.5, 224)
    s25 = context_crop(img_bgr, bbox, 2.5, 224)
    s40 = cv2.resize(crop_scaled(img_bgr, bbox, 4.0), (80, 80), interpolation=cv2.INTER_LINEAR)
    return {k: np.ascontiguousarray(cv2.cvtColor(v, cv2.COLOR_BGR2RGB))
            for k, v in (("crop_s15", s15), ("crop_s25", s25), ("crop_s40", s40))}


# ──────────────────────────────────────────────────────────────────────────── quality gate
@dataclass
class QualityConfig:
    enabled: bool = True
    min_face_size: float = 64          # px, shorter side of the face box
    min_sharpness: float = 15.0        # Laplacian variance, 128x128 gray face
    min_brightness: float = 25.0
    max_brightness: float = 240.0
    max_roll_deg: float = 35.0
    max_yaw_ratio: float = 0.65
    reject_multi_face: bool = True
    multi_face_area_ratio: float = 0.25


def assess_quality(img_bgr: np.ndarray, faces: Sequence[FaceBox], cfg: QualityConfig) -> dict:
    """Quality of faces[0] (largest). Returns {passed, reasons, metrics...}."""
    face = faces[0]
    ih, iw = img_bgr.shape[:2]
    x1, y1 = max(int(face.x), 0), max(int(face.y), 0)
    x2, y2 = min(int(face.x + face.w), iw), min(int(face.y + face.h), ih)
    roi = img_bgr[y1:y2, x1:x2]
    if roi.size == 0:
        sharpness = brightness = 0.0
    else:
        g = cv2.cvtColor(cv2.resize(roi, (128, 128)), cv2.COLOR_BGR2GRAY)
        sharpness = float(cv2.Laplacian(g, cv2.CV_64F).var())
        brightness = float(g.mean())
    face_min_side = float(min(face.w, face.h))
    roll_deg = yaw_ratio = 0.0
    if face.landmarks is not None and len(face.landmarks) >= 3:
        re, le, nose = face.landmarks[0], face.landmarks[1], face.landmarks[2]
        roll_deg = abs(float(np.degrees(np.arctan2(le[1] - re[1], le[0] - re[0]))))
        eye = max(float(np.hypot(le[0] - re[0], le[1] - re[1])), 1.0)
        yaw_ratio = abs(float(nose[0] - (re[0] + le[0]) / 2.0)) / eye
    reasons = []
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
    if (cfg.reject_multi_face and len(faces) > 1
            and faces[1].w * faces[1].h >= cfg.multi_face_area_ratio * max(face.w * face.h, 1.0)):
        reasons.append("multi_face")
    return {"passed": not reasons, "reasons": reasons, "sharpness": sharpness, "brightness": brightness,
            "face_min_side": face_min_side, "roll_deg": roll_deg, "yaw_ratio": yaw_ratio, "n_faces": len(faces)}


# ──────────────────────────────────────────────────────────────────────────── model
class FASHybrid:
    """Single-file FAS model + reference pre/post-processing.

    mode: "strict_security" | "balanced" | "ekyc_convenience" (thresholds from the model metadata).
    detector_path: YuNet ONNX. Required unless you always pass `bbox=` (then it MUST be a YuNet box,
                   see docs/MODEL_CARD.md#face-box).
    """

    def __init__(self, model_path: str | Path, detector_path: str | Path | None = None, mode: str = "balanced",
                 quality: QualityConfig | None = None, providers: Sequence[str] | None = None, threads: int = 0):
        so = ort.SessionOptions()
        if threads:
            so.intra_op_num_threads = threads
        avail = ort.get_available_providers()
        providers = list(providers) if providers else [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in avail]
        self.session = ort.InferenceSession(str(model_path), sess_options=so, providers=providers)
        meta = self.session.get_modelmeta().custom_metadata_map
        if "fas.spec" not in meta:
            raise ValueError(f"{model_path} has no fas.spec metadata — not a fas_hybrid model")
        self.spec: dict = json.loads(meta["fas.spec"])
        ops = self.spec["operating_points"]
        if mode not in ops["frame"]:
            raise ValueError(f"mode must be one of {sorted(ops['frame'])}")
        self.mode = mode
        if quality is None:
            q = {k: v for k, v in self.spec.get("quality_gate", {}).items() if k in QualityConfig.__dataclass_fields__}
            quality = QualityConfig(**q)
        self.quality = quality
        self._det = None
        self._det_lock = threading.Lock()  # cv2.FaceDetectorYN is stateful (input size)
        if detector_path is not None:
            fd = self.spec.get("face_detector", {})
            self._det_thr = float(fd.get("score_threshold", 0.6))
            self._det_max_side = int(fd.get("max_side", 640))
            self._det = cv2.FaceDetectorYN.create(str(detector_path), "", (320, 320), self._det_thr, 0.3, 50)

    # ── thresholds ──
    def threshold(self, level: str = "frame") -> tuple[float, float]:
        key = "frame" if level == "frame" else "video_trimmed_mean"
        op = self.spec["operating_points"][key][self.mode]
        return float(op["spoof_threshold"]), float(op["uncertain_margin"])

    @staticmethod
    def decide(spoof_prob: float, thr: float, margin: float) -> tuple[str, float]:
        if spoof_prob >= thr + margin:
            return SPOOF, spoof_prob
        if spoof_prob <= thr - margin:
            return LIVE, 1.0 - spoof_prob
        return UNCERTAIN, 1.0 - abs(spoof_prob - thr) / margin if margin > 0 else 0.0

    # ── detection ──
    def detect(self, img_bgr: np.ndarray) -> list[FaceBox]:
        """YuNet faces, largest first, in original-image pixels."""
        if self._det is None:
            raise RuntimeError("No detector loaded: pass detector_path=... or call predict(..., bbox=...)")
        h, w = img_bgr.shape[:2]
        s = min(1.0, self._det_max_side / max(h, w))
        small = cv2.resize(img_bgr, (max(1, round(w * s)), max(1, round(h * s)))) if s < 1.0 else img_bgr
        with self._det_lock:
            self._det.setInputSize((small.shape[1], small.shape[0]))
            _, out = self._det.detect(small)
        faces = [] if out is None else [
            FaceBox(*(r[:4] / s).tolist(), score=float(r[14]), landmarks=(r[4:14] / s).reshape(5, 2)) for r in out]
        faces.sort(key=lambda f: f.w * f.h, reverse=True)
        return faces

    # ── raw model ──
    def run(self, crops: Sequence[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
        """Batch inference on precomputed crops (from `make_crops`). Returns the four output arrays."""
        feeds = {k: np.stack([c[k] for c in crops]).astype(np.uint8) for k in ("crop_s15", "crop_s25", "crop_s40")}
        names = [o.name for o in self.session.get_outputs()]
        return dict(zip(names, self.session.run(names, feeds)))

    def _detail(self, out: dict[str, np.ndarray], i: int) -> dict:
        return {
            "model_logits": {n: float(v) for n, v in zip(self.spec["model_order"], out["model_logits"][i])},
            "attack_probs": {c: float(v) for c, v in zip(self.spec["attack_classes"], out["attack_probs"][i])},
        }

    @staticmethod
    def _valid_box(img_bgr: np.ndarray, f: FaceBox) -> bool:
        h, w = img_bgr.shape[:2]
        vals = (f.x, f.y, f.w, f.h)
        return (all(np.isfinite(v) for v in vals) and f.w >= 1 and f.h >= 1
                and f.x < w and f.y < h and f.x + f.w > 0 and f.y + f.h > 0)

    def _face_for(self, img_bgr: np.ndarray, bbox) -> tuple[Optional[FaceBox], list[FaceBox], Optional[str]]:
        """(face, all faces, failure reason). An external `bbox` is a FaceBox (keep its landmarks so roll/yaw
        can be checked) or (x, y, w, h); with an external box the multi-face check cannot run."""
        if img_bgr is None or getattr(img_bgr, "ndim", 0) != 3 or img_bgr.shape[2] != 3 or img_bgr.dtype != np.uint8:
            return None, [], "invalid_image"
        if bbox is not None:
            f = bbox if isinstance(bbox, FaceBox) else FaceBox(*map(float, list(bbox)[:4]))
            return (f, [f], None) if self._valid_box(img_bgr, f) else (None, [], "invalid_bbox")
        faces = self.detect(img_bgr)
        return (faces[0], faces, None) if faces else (None, faces, "no_face")

    def _quality(self, img_bgr: np.ndarray, faces: list[FaceBox], external: bool) -> dict:
        q = assess_quality(img_bgr, faces, self.quality)
        skipped = (["multi_face"] if external else []) + (["roll", "yaw"] if faces[0].landmarks is None else [])
        if skipped:
            q["checks_skipped"] = skipped
        return q

    # ── high level ──
    def predict(self, img_bgr: np.ndarray, bbox=None, check_quality: bool | None = None) -> dict:
        """Single frame. `img_bgr`: full original frame, uint8 BGR (OpenCV order)."""
        thr, margin = self.threshold("frame")
        base = {"is_live": False, "verdict": UNCERTAIN, "confidence": 0.0, "spoof_prob": None, "threshold": thr,
                "margin": margin, "mode": self.mode, "level": "frame", "reasons": [], "face": None, "quality": None}
        face, faces, why = self._face_for(img_bgr, bbox)
        if face is None:
            return {**base, "reasons": [why]}
        base["face"] = {"x": face.x, "y": face.y, "w": face.w, "h": face.h, "score": face.score}
        use_q = self.quality.enabled if check_quality is None else check_quality
        if use_q:
            q = self._quality(img_bgr, faces, bbox is not None)
            base["quality"] = q
            if not q["passed"]:
                return {**base, "reasons": list(q["reasons"])}
        out = self.run([make_crops(img_bgr, face.bbox)])
        p = float(out["spoof_prob"][0])
        verdict, conf = self.decide(p, thr, margin)
        return {**base, "is_live": verdict == LIVE, "verdict": verdict, "confidence": float(np.clip(conf, 0, 1)),
                "spoof_prob": p, **self._detail(out, 0)}

    def predict_frames(self, frames_bgr: Sequence[np.ndarray], bboxes: Sequence | None = None,
                       check_quality: bool | None = None) -> dict:
        """Several frames of ONE subject (e.g. 8 frames over ~1 s). Trimmed-mean pooling + video thresholds."""
        thr, margin = self.threshold("video")
        use_q = self.quality.enabled if check_quality is None else check_quality
        frames_out, crops, valid_idx = [], [], []
        for i, img in enumerate(frames_bgr):
            ext = None if bboxes is None else bboxes[i]
            face, faces, why = self._face_for(img, ext)
            if face is None:
                frames_out.append({"index": i, "face": False, "quality_passed": False, "reasons": [why]})
                continue
            if use_q:
                q = self._quality(img, faces, ext is not None)
                if not q["passed"]:
                    frames_out.append({"index": i, "face": True, "quality_passed": False, "reasons": q["reasons"]})
                    continue
            frames_out.append({"index": i, "face": True, "quality_passed": True, "reasons": []})
            crops.append(make_crops(img, face.bbox))
            valid_idx.append(len(frames_out) - 1)
        base = {"is_live": False, "verdict": UNCERTAIN, "confidence": 0.0, "spoof_prob": None, "threshold": thr,
                "margin": margin, "mode": self.mode, "level": "video", "reasons": [], "total_frames": len(frames_bgr),
                "valid_frames": len(crops), "frames": frames_out}
        min_valid = int(self.spec.get("video", {}).get("min_valid_frames", 2))
        if len(crops) < min_valid:
            if not frames_out:
                why = ["no_frames"]
            elif all(not f["face"] for f in frames_out):
                why = ["no_face"]
            else:
                why = ["insufficient_valid_frames"]
            return {**base, "reasons": why}
        out = self.run(crops)
        probs = out["spoof_prob"].astype(np.float64)
        fthr, fmargin = self.threshold("frame")
        for j, fi in enumerate(valid_idx):
            frames_out[fi]["spoof_prob"] = float(probs[j])
            frames_out[fi]["verdict"] = self.decide(float(probs[j]), fthr, fmargin)[0]
        k = int(0.2 * probs.size)
        s = np.sort(probs)
        pooled = float(s[k : probs.size - k].mean()) if probs.size - 2 * k >= 1 else float(probs.mean())
        verdict, conf = self.decide(pooled, thr, margin)
        return {**base, "is_live": verdict == LIVE, "verdict": verdict, "confidence": float(np.clip(conf, 0, 1)),
                "spoof_prob": pooled, "frame_spoof_prob_std": float(probs.std()),
                "attack_probs": {c: float(v) for c, v in zip(self.spec["attack_classes"], out["attack_probs"].mean(0))}}


if __name__ == "__main__":  # python fas_hybrid.py model.onnx yunet.onnx image.jpg [more images = one video]
    import sys

    if len(sys.argv) < 4:
        raise SystemExit("usage: python fas_hybrid.py MODEL.onnx YUNET.onnx IMAGE [IMAGE ...]")
    fas = FASHybrid(sys.argv[1], sys.argv[2])
    imgs = [cv2.imread(p, cv2.IMREAD_COLOR) for p in sys.argv[3:]]
    res = fas.predict(imgs[0]) if len(imgs) == 1 else fas.predict_frames(imgs)
    print(json.dumps(res, indent=2, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else str(o)))
