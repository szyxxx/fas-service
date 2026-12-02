"""Main FAS Pipeline — modular, importable without the API server.

Usage:
    from fas_service.pipeline import FASPipeline
    pipeline = FASPipeline()                        # defaults
    pipeline = FASPipeline.from_config("config.yaml")
    result   = pipeline.check(image_bgr)            # np.ndarray BGR
    video    = pipeline.check_frames([f1, f2, ...]) # list of BGR frames
"""
from __future__ import annotations

import logging
import os
import random
import tempfile
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .config import PROJECT_ROOT, PADModelConfig, Settings, load_settings
from .face import Face, FaceDetector, assess_face_quality, context_crop
from .pad_models import ATTACK_CLASSES, AntiSpoofMN3, MiniFASNet, TimmONNX, prob_to_logit, sigmoid
from .schemas import (
    FASResult,
    FASVerdict,
    FaceBBox,
    FaceQuality,
    VideoFASResult,
    VideoFrameSummary,
)

logger = logging.getLogger(__name__)

_MINIFAS_SCALES = {"minifasnetv2": 2.7, "minifas_v2": 2.7, "minifasnetv1se": 4.0, "minifas_v1se": 4.0}


def _resolve_path(path: str) -> str:
    p = Path(path)
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    return str(p)


def _infer_model_type(cfg: PADModelConfig) -> str:
    """Resolve model_type="auto" from known name/file patterns only."""
    name, fname = cfg.name.lower(), Path(cfg.path).name.lower()
    if "minifasnet" in fname or name.startswith("minifas"):
        return "minifas"
    if "mn3" in fname or name == "mn3":
        return "mn3"
    if "timm" in fname or name.startswith("timm"):
        return "timm"
    raise ValueError(
        f"Cannot infer model type for PAD model '{cfg.name}' ({cfg.path}); "
        "set model_type to one of: minifas, mn3, timm"
    )


def _build_model(cfg: PADModelConfig, threads: int, device: str):
    """Instantiate a PAD model from its config entry. Raises ValueError for unknown models."""
    path = _resolve_path(cfg.path)
    mtype = cfg.model_type if cfg.model_type != "auto" else _infer_model_type(cfg)

    if mtype == "minifas":
        name, fname = cfg.name.lower(), Path(cfg.path).name.lower()
        scale = cfg.scale
        if scale is None:
            scale = next((s for k, s in _MINIFAS_SCALES.items() if k in fname or k == name), None)
        if scale is None:
            raise ValueError(f"MiniFASNet model '{cfg.name}' needs an explicit 'scale'")
        return MiniFASNet(
            path, scale=scale, threads=threads,
            temperature=cfg.temperature, bias=cfg.bias, device=device,
        )
    if mtype == "mn3":
        return AntiSpoofMN3(
            path, threads=threads, scale=cfg.scale if cfg.scale is not None else 1.0,
            temperature=cfg.temperature, bias=cfg.bias, device=device,
        )
    if mtype == "timm":
        return TimmONNX(
            path,
            scale=cfg.scale if cfg.scale is not None else 1.5,
            input_size=cfg.input_size or 224,
            color_order=cfg.color_order,
            crop_mode=cfg.crop_mode,
            mean=cfg.mean,
            std=cfg.std,
            threads=threads,
            device=device,
            temperature=cfg.temperature,
            bias=cfg.bias,
        )
    raise ValueError(f"Unknown PAD model type: {mtype}")


def _pool(values: np.ndarray, how: str) -> float:
    """Pool 1-D array of per-frame values."""
    if values.size == 0:
        raise ValueError("Nothing to pool")
    if how == "mean":
        return float(values.mean())
    if how == "max":
        return float(values.max())
    if how == "p75":
        return float(np.percentile(values, 75))
    if how == "trimmed_mean":
        k = int(0.2 * values.size)
        s = np.sort(values)
        return float(s[k : values.size - k].mean()) if values.size - 2 * k >= 1 else float(values.mean())
    raise ValueError(f"Unknown pooling strategy: {how}")


class FASPipeline:
    """Face Anti-Spoofing pipeline: detect → quality gate → score → ensemble → verdict.

    Designed for direct import by downstream face-verification code without
    needing the REST API.
    """

    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or load_settings()
        self._detector = FaceDetector(
            model_path=_resolve_path(self.settings.face_detection.model_path),
            score_thr=self.settings.face_detection.score_threshold,
            max_side=self.settings.face_detection.max_side,
        )
        self._models: dict[str, object] = {}
        self._weights: dict[str, float] = {}
        self._model_status: dict[str, bool] = {}
        self._expected_models: list[str] = [m.name for m in self.settings.pad_models if m.enabled]
        for m in self.settings.pad_models:
            if not m.enabled:
                continue
            try:
                self._models[m.name] = _build_model(m, self.settings.onnx_threads, self.settings.onnx_device)
                self._weights[m.name] = m.weight
                self._model_status[m.name] = True
                logger.info("Loaded PAD model: %s", m.name)
            except Exception:
                self._model_status[m.name] = False
                logger.exception("Failed to load PAD model: %s", m.name)

    # ── public API ──

    @classmethod
    def from_config(cls, path: str | Path) -> FASPipeline:
        """Create pipeline from a YAML config file."""
        return cls(settings=load_settings(path))

    def check(self, image_bgr: np.ndarray, check_quality: bool | None = None) -> FASResult:
        """Run full FAS check on a single BGR image.

        Returns FASResult with verdict, confidence, per-model scores, etc.
        Raises ValueError if no face is detected; RuntimeError if the PAD ensemble is incomplete
        (require_all_models / logit_stacking) or every PAD model fails.
        If the quality gate rejects the face, returns UNCERTAIN with empty scores.
        """
        faces = self._detector.detect(image_bgr)
        if not faces:
            raise ValueError("No face detected in image")

        face = faces[0]  # largest face
        bbox = self._bbox(face)
        quality: FaceQuality | None = None
        if self._quality_enabled(check_quality):
            quality = assess_face_quality(image_bgr, faces, self.settings.quality_gate)
            if not quality.passed:
                return FASResult(
                    is_live=False,
                    verdict=FASVerdict.UNCERTAIN,
                    confidence=0.0,
                    spoof_probability=self.effective_threshold,
                    scores={},
                    face_bbox=bbox,
                    decision_threshold=self.effective_threshold,
                    ensemble_strategy=self.settings.ensemble.strategy,
                    quality=quality,
                    operating_mode=self.settings.ensemble.operating_mode,
                )

        probs, logits, attack = self._score_all(image_bgr, face)  # raises RuntimeError on incomplete ensemble
        ensemble_score = self._ensemble(probs, logits)
        verdict, confidence = self._decide(ensemble_score)

        return FASResult(
            is_live=verdict == FASVerdict.LIVE,
            verdict=verdict,
            confidence=confidence,
            spoof_probability=ensemble_score,
            scores=probs,
            face_bbox=bbox,
            decision_threshold=self.effective_threshold,
            ensemble_strategy=self.settings.ensemble.strategy,
            quality=quality,
            attack_probs=attack,
            operating_mode=self.settings.ensemble.operating_mode,
        )

    def check_frames(
        self, frames_bgr: list[np.ndarray], check_quality: bool | None = None
    ) -> VideoFASResult:
        """Run FAS over several frames of one subject and pool the per-frame scores.

        Raises ValueError for no frames / no face in any frame, RuntimeError if the PAD ensemble is
        incomplete (require_all_models / logit_stacking) or all models fail.
        """
        if not frames_bgr:
            raise ValueError("No frames provided")

        ens = self.settings.ensemble
        use_quality = self._quality_enabled(check_quality)
        total = len(frames_bgr)

        summaries: list[VideoFrameSummary] = []
        valid: list[tuple[int, np.ndarray, Face]] = []  # (summary index, frame, face)
        no_face = rejected = 0
        for i, frame in enumerate(frames_bgr):
            faces = self._detector.detect(frame)
            if not faces:
                no_face += 1
                summaries.append(VideoFrameSummary(frame_index=i, face_detected=False, quality_passed=False))
                continue
            if use_quality:
                q = assess_face_quality(frame, faces, self.settings.quality_gate)
                if not q.passed:
                    rejected += 1
                    summaries.append(VideoFrameSummary(
                        frame_index=i, face_detected=True, quality_passed=False, quality_reasons=q.reasons,
                    ))
                    continue
            summaries.append(VideoFrameSummary(frame_index=i, face_detected=True, quality_passed=True))
            valid.append((len(summaries) - 1, frame, faces[0]))

        n_valid = len(valid)
        if n_valid == 0 and no_face == total:
            raise ValueError("No face detected in any frame")

        thr = self.effective_video_threshold
        margin = self.effective_video_margin
        warnings: list[str] = []
        base = dict(
            total_frames=total,
            valid_frames=n_valid,
            rejected_quality_frames=rejected,
            no_face_frames=no_face,
            pooling_strategy=ens.video_pooling,
            decision_threshold=thr,
            operating_mode=ens.operating_mode,
            frames=summaries,
        )

        if n_valid < ens.video_min_valid_frames:
            return VideoFASResult(
                is_live=False,
                verdict=FASVerdict.UNCERTAIN,
                confidence=0.0,
                spoof_probability=thr,
                temporal_motion_std=0.0,
                temporal_frame_diff=0.0,
                temporal_score_std=0.0,
                warnings=["insufficient_valid_frames"],
                **base,
            )

        # ── per-frame scoring ──
        per_probs, per_logits, per_attack = self._score_frames([(f, face) for _, f, face in valid])

        frame_probs = np.array([self._ensemble(p, l) for p, l in zip(per_probs, per_logits)], np.float64)
        for (si, _, _), fp in zip(valid, frame_probs):
            summaries[si].spoof_probability = float(fp)
            summaries[si].verdict = self._decide(float(fp))[0]

        # ── temporal statistics ──
        diff, motion = self._temporal_stats([(f, face) for _, f, face in valid])
        score_std = float(frame_probs.std()) if n_valid >= 2 else 0.0

        # ── pooling ──
        pooled_prob = float(np.clip(_pool(frame_probs, ens.video_pooling), 0.0, 1.0))
        names = sorted({n for p in per_probs for n in p})
        pooled_scores = {
            n: _pool(np.array([p[n] for p in per_probs if n in p], np.float64), ens.video_pooling)
            for n in names
        }
        attack_list = [a for a in per_attack if a]
        attack_probs = (
            {c: float(np.mean([a[c] for a in attack_list])) for c in ATTACK_CLASSES} if attack_list else None
        )

        verdict, confidence = self._decide(pooled_prob, thr=thr, margin=margin)
        if ens.min_temporal_diff > 0 and n_valid >= 2 and diff < ens.min_temporal_diff:
            warnings.append("static_frames_suspected")
            if verdict == FASVerdict.LIVE:
                verdict, confidence = FASVerdict.UNCERTAIN, 0.0

        return VideoFASResult(
            is_live=verdict == FASVerdict.LIVE,
            verdict=verdict,
            confidence=float(np.clip(confidence, 0.0, 1.0)),
            spoof_probability=pooled_prob,
            pooled_scores=pooled_scores,
            attack_probs=attack_probs,
            temporal_motion_std=motion,
            temporal_frame_diff=diff,
            temporal_score_std=score_std,
            warnings=warnings,
            **base,
        )

    def check_video_bytes(self, video_bytes: bytes, max_frames: int | None = None) -> VideoFASResult:
        """Decode a video, sample frames evenly over 5%–95% of its length and run `check_frames`."""
        max_frames = max_frames or self.settings.api.max_video_frames
        frames = self._read_video_frames(video_bytes, max(1, max_frames))
        if not frames:
            raise ValueError("Cannot read any frames from video")
        frames = self._auto_rotate(frames)
        return self.check_frames(frames)

    def detect_faces(self, image_bgr: np.ndarray) -> list[Face]:
        """Expose face detection for callers that need it."""
        return self._detector.detect(image_bgr)

    @property
    def model_names(self) -> list[str]:
        return list(self._models.keys())

    @property
    def model_status(self) -> dict[str, bool]:
        return dict(self._model_status)

    @property
    def detector_loaded(self) -> bool:
        return self._detector is not None

    @property
    def is_ready(self) -> bool:
        if not self._models or not self.detector_loaded:
            return False
        if self._require_complete:
            return all(self._model_status.get(name, False) for name in self._expected_models)
        return True

    @property
    def _require_complete(self) -> bool:
        e = self.settings.ensemble
        return e.require_all_models or e.strategy == "logit_stacking"

    @property
    def effective_threshold(self) -> float:
        e = self.settings.ensemble
        op = e.operating_points.get(e.operating_mode, {}) if e.operating_mode != "custom" else {}
        return float(min(max(op.get("spoof_threshold", e.spoof_threshold), 0.0), 1.0))

    @property
    def effective_margin(self) -> float:
        e = self.settings.ensemble
        op = e.operating_points.get(e.operating_mode, {}) if e.operating_mode != "custom" else {}
        return float(min(max(op.get("uncertain_margin", e.uncertain_margin), 0.0), 0.5))

    @property
    def effective_video_threshold(self) -> float:
        e = self.settings.ensemble
        op = e.video_operating_points.get(e.operating_mode, {}) if e.operating_mode != "custom" else {}
        if "spoof_threshold" in op:
            return float(min(max(op["spoof_threshold"], 0.0), 1.0))
        return self.effective_threshold

    @property
    def effective_video_margin(self) -> float:
        e = self.settings.ensemble
        op = e.video_operating_points.get(e.operating_mode, {}) if e.operating_mode != "custom" else {}
        if "uncertain_margin" in op:
            return float(min(max(op["uncertain_margin"], 0.0), 0.5))
        return self.effective_margin

    # ── internals ──

    def _quality_enabled(self, check_quality: bool | None) -> bool:
        return self.settings.quality_gate.enabled if check_quality is None else check_quality

    @staticmethod
    def _bbox(face: Face) -> FaceBBox:
        return FaceBBox(
            x=face.x, y=face.y, w=face.w, h=face.h,
            detection_score=float(min(max(face.score, 0.0), 1.0)),
        )

    def _score_all(
        self, img: np.ndarray, face: Face
    ) -> tuple[dict[str, float], dict[str, float], Optional[dict[str, float]]]:
        """Return (calibrated probs, calibrated logits, weighted attack_probs | None)."""
        probs, logits, attacks = self._score_frames([(img, face)])
        return probs[0], logits[0], attacks[0]

    def _score_frames(
        self, items: list[tuple[np.ndarray, Face]]
    ) -> tuple[list[dict[str, float]], list[dict[str, float]], list[Optional[dict[str, float]]]]:
        """Score each (image, face) with every model; TimmONNX models are batched."""
        require_all = self._require_complete
        if require_all:
            missing = [n_ for n_ in self._expected_models if n_ not in self._models]
            if missing:
                raise RuntimeError(f"Incomplete PAD ensemble; failed to load: {missing}")

        n = len(items)
        failed_models: list[str] = []
        probs: list[dict[str, float]] = [{} for _ in range(n)]
        logits: list[dict[str, float]] = [{} for _ in range(n)]
        att_acc: list[dict[str, float]] = [{} for _ in range(n)]
        att_w: list[float] = [0.0] * n

        def _add_attack(i: int, name: str, attack: Optional[dict[str, float]]) -> None:
            if not attack:
                return
            w = self._weights.get(name, 1.0)
            for c, v in attack.items():
                att_acc[i][c] = att_acc[i].get(c, 0.0) + w * v
            att_w[i] += w

        for name, model in self._models.items():
            try:
                if isinstance(model, TimmONNX):
                    raw, attack = model.predict_batch([(img, f.bbox) for img, f in items])
                    cal = model.calibrated(raw)
                    for i in range(n):
                        probs[i][name] = float(sigmoid(cal[i]))
                        logits[i][name] = float(cal[i])
                        if attack is not None:
                            _add_attack(i, name, {c: float(v) for c, v in zip(ATTACK_CLASSES, attack[i])})
                else:
                    for i, (img, f) in enumerate(items):
                        p, lg, attack = model.predict_detail(img, f.bbox)
                        probs[i][name], logits[i][name] = float(p), float(lg)
                        _add_attack(i, name, attack)
            except Exception:
                logger.exception("Model %s failed", name)
                failed_models.append(name)
                for i in range(n):  # drop partial results so every frame uses the same model set
                    probs[i].pop(name, None)
                    logits[i].pop(name, None)

        if require_all and failed_models:
            raise RuntimeError(f"Incomplete PAD ensemble; failed during inference: {failed_models}")
        if not any(probs):
            raise RuntimeError("All PAD models failed during inference")

        attacks: list[Optional[dict[str, float]]] = [
            {c: v / att_w[i] for c, v in att_acc[i].items()} if att_w[i] > 0 else None for i in range(n)
        ]
        return probs, logits, attacks

    def _ensemble(self, scores: dict[str, float], logits: Optional[dict[str, float]] = None) -> float:
        """Combine per-model spoof probabilities into one spoof probability.

        `logits` (calibrated) is only used by the logit_* strategies; if absent it is
        derived from `scores`.
        """
        if not scores:
            return 1.0  # fail-safe: treat as spoof

        strategy = self.settings.ensemble.strategy

        if strategy == "average":
            return float(np.mean(list(scores.values())))

        elif strategy == "weighted":
            total_w = 0.0
            weighted = 0.0
            for name, score in scores.items():
                w = self._weights.get(name, 1.0)
                weighted += w * score
                total_w += w
            return weighted / total_w if total_w > 0 else float(np.mean(list(scores.values())))

        elif strategy == "max_conservative":
            # Most conservative: highest spoof probability wins
            return float(max(scores.values()))

        elif strategy in ("logit_weighted", "logit_stacking"):
            lg = {n: (logits[n] if logits and n in logits else float(prob_to_logit(s))) for n, s in scores.items()}
            if strategy == "logit_weighted":
                total_w = sum(self._weights.get(n, 1.0) for n in lg)
                if total_w <= 0:
                    return float(sigmoid(np.mean(list(lg.values()))))
                z = sum(self._weights.get(n, 1.0) * v for n, v in lg.items()) / total_w
            else:  # logit_stacking: learned linear combination, weights are coefficients
                z = sum(self._weights.get(n, 1.0) * v for n, v in lg.items()) + self.settings.ensemble.stacking_bias
            return float(sigmoid(z))

        else:
            logger.warning("Unknown strategy %s, falling back to average", strategy)
            return float(np.mean(list(scores.values())))

    def _decide(
        self, spoof_prob: float, thr: float | None = None, margin: float | None = None
    ) -> tuple[FASVerdict, float]:
        thr = self.effective_threshold if thr is None else thr
        margin = self.effective_margin if margin is None else margin

        if spoof_prob >= thr + margin:
            return FASVerdict.SPOOF, spoof_prob
        elif spoof_prob <= thr - margin:
            return FASVerdict.LIVE, 1.0 - spoof_prob
        else:
            return FASVerdict.UNCERTAIN, 1.0 - abs(spoof_prob - thr) / margin

    # ── video helpers ──

    @staticmethod
    def _temporal_stats(items: list[tuple[np.ndarray, Face]]) -> tuple[float, float]:
        """(mean abs diff of consecutive 64x64 gray face crops on a 0–255 scale,
        std of the face centre in face-size units)."""
        if len(items) < 2:
            return 0.0, 0.0
        crops, centers = [], []
        for img, f in items:
            c = context_crop(img, f.bbox, 1.5, 64)
            crops.append(cv2.cvtColor(c, cv2.COLOR_BGR2GRAY).astype(np.float32))
            side = max(f.w, f.h, 1.0)
            centers.append(((f.x + f.w / 2) / side, (f.y + f.h / 2) / side))
        diff = float(np.mean([np.abs(a - b).mean() for a, b in zip(crops[:-1], crops[1:])]))
        motion = float(np.sqrt(np.asarray(centers, np.float64).var(axis=0).sum()))
        return diff, motion

    def _read_video_frames(self, video_bytes: bytes, max_frames: int) -> list[np.ndarray]:
        """Decode up to `max_frames` frames spread over 5%–95% of the video.

        Every decoded frame is checked against `api.max_image_pixels` before being kept, and the
        sequential fallback keeps at most `max_frames` frames in memory (reservoir sampling).
        """
        max_pixels = self.settings.api.max_image_pixels

        def _check(fr: np.ndarray) -> None:
            if fr.shape[0] * fr.shape[1] > max_pixels:
                raise ValueError(
                    f"Video frame pixels {fr.shape[1]}x{fr.shape[0]} exceed limit {max_pixels}"
                )

        tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
        try:
            tmp.write(video_bytes)
            tmp.close()
            cap = cv2.VideoCapture(tmp.name)
            try:
                if not cap.isOpened():
                    raise ValueError("Cannot decode video")
                total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                frames: list[np.ndarray] = []
                if total > 0:
                    n = min(max_frames, total)
                    if n == 1:
                        idxs = [total // 2]
                    else:
                        idxs = sorted({
                            int(round(v)) for v in np.linspace(0.05 * (total - 1), 0.95 * (total - 1), n)
                        })
                    for idx in idxs:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                        ok, fr = cap.read()
                        if ok and fr is not None:
                            _check(fr)
                            frames.append(fr)
                if not frames:  # unknown frame count / seek unsupported → decode sequentially
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    max_scan = 600
                    rng = random.Random(0)
                    kept: list[tuple[int, np.ndarray]] = []  # reservoir: never more than max_frames frames
                    for idx in range(max_scan):
                        ok, fr = cap.read()
                        if not ok or fr is None:
                            break
                        _check(fr)
                        if idx < max_frames:
                            kept.append((idx, fr))
                        else:
                            j = rng.randint(0, idx)
                            if j < max_frames:
                                kept[j] = (idx, fr)
                    kept.sort(key=lambda t: t[0])
                    frames = [fr for _, fr in kept]
                return frames
            finally:
                cap.release()
        finally:
            try:
                os.unlink(tmp.name)
            except OSError:
                pass

    def _auto_rotate(self, frames: list[np.ndarray]) -> list[np.ndarray]:
        """Pick the rotation (0/90/180/270) with the best detector confidence on the middle frame."""
        mid = frames[len(frames) // 2]

        def conf(img: np.ndarray) -> float:
            faces = self._detector.detect(img)
            return max((f.score for f in faces), default=0.0)

        base = conf(mid)
        best_code, best = None, base
        for code in (cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE, cv2.ROTATE_180):
            c = conf(cv2.rotate(mid, code))
            if c > best:
                best_code, best = code, c
        if best_code is not None and best > base + 0.05:
            return [cv2.rotate(f, best_code) for f in frames]
        return frames
