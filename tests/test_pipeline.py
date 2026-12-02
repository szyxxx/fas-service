"""Unit tests for FAS pipeline and modular PAD components."""
from pathlib import Path

import cv2
import numpy as np
import pytest

from fas_service.config import Settings, load_settings, EnsembleConfig, PADModelConfig
from fas_service.face import FaceDetector, Face, scaled_box, crop_scaled, square_box, context_crop
from fas_service.pad_models import (
    ATTACK_CLASSES, MiniFASNet, AntiSpoofMN3, TimmONNX, load_baselines, sigmoid,
)
from fas_service.pipeline import FASPipeline, _build_model
from fas_service.schemas import FASResult, FASVerdict, FaceBBox, VideoFASResult

ROOT = Path(__file__).resolve().parent.parent
HYBRID_MODELS = ["fas_convnext_tiny_s15", "fas_dinov2_s_s25", "minifas_v1se"]


def test_face_detector(sample_face_image, blank_image):
    detector = FaceDetector()
    faces = detector.detect(sample_face_image)
    assert len(faces) >= 1
    face = faces[0]
    assert face.score > 0.5
    assert face.w > 0 and face.h > 0
    assert len(face.bbox) == 4

    # No face in blank image
    no_faces = detector.detect(blank_image)
    assert len(no_faces) == 0


def test_crop_utilities():
    bbox = (50, 50, 100, 100)
    # square_box
    sq = square_box(bbox)
    assert sq == (50, 50, 100, 100)

    # scaled_box
    x1, y1, x2, y2 = scaled_box(300, 300, bbox, scale=1.5)
    assert x1 >= 0 and y1 >= 0
    assert x2 <= 299 and y2 <= 299
    assert (x2 - x1) > 100

    # crop_scaled
    dummy = np.ones((300, 300, 3), dtype=np.uint8) * 128
    crop = crop_scaled(dummy, bbox, scale=1.5, out_size=80)
    assert crop.shape == (80, 80, 3)


def test_baseline_pad_models(sample_face_image):
    detector = FaceDetector()
    faces = detector.detect(sample_face_image)
    assert len(faces) > 0
    face = faces[0]

    baselines = load_baselines()
    assert "minifas_v2" in baselines
    assert "minifas_v1se" in baselines
    assert "mn3" in baselines

    for name, model in baselines.items():
        prob = model.spoof_prob(sample_face_image, face.bbox)
        assert isinstance(prob, float)
        assert 0.0 <= prob <= 1.0


def test_pipeline_check(pipeline, sample_face_image):
    assert pipeline.is_ready
    assert pipeline.model_names == HYBRID_MODELS

    result = pipeline.check(sample_face_image)
    assert isinstance(result, FASResult)
    assert isinstance(result.is_live, bool)
    assert isinstance(result.verdict, FASVerdict)
    assert 0.0 <= result.confidence <= 1.0
    assert 0.0 <= result.spoof_probability <= 1.0
    assert isinstance(result.scores, dict)
    assert set(result.scores) == set(HYBRID_MODELS)
    assert result.ensemble_strategy == "logit_stacking"
    assert result.operating_mode == "balanced"
    assert result.decision_threshold == pytest.approx(0.3921)
    assert result.attack_probs is not None
    assert result.face_bbox is not None
    assert result.face_bbox.w > 0


def test_pipeline_no_face_raises_value_error(pipeline, blank_image):
    with pytest.raises(ValueError, match="No face detected"):
        pipeline.check(blank_image)


def test_pipeline_from_config():
    root = Path(__file__).resolve().parent.parent
    config_path = root / "config.yaml"
    pipeline = FASPipeline.from_config(config_path)
    assert pipeline.is_ready
    assert pipeline.model_names == HYBRID_MODELS
    assert all(pipeline.model_status.values())


def test_default_settings_match_config_yaml():
    """`Settings()` defaults must describe the same hybrid_ens as config.yaml."""
    default = Settings()
    yaml_cfg = Settings.from_yaml(ROOT / "config.yaml")
    assert [m.name for m in default.pad_models] == HYBRID_MODELS
    for d, y in zip(default.pad_models, yaml_cfg.pad_models):
        assert (d.model_type, d.scale, d.temperature, d.bias, d.weight) == (
            y.model_type, y.scale, y.temperature, y.bias, y.weight)
        assert Path(d.path).name == Path(y.path).name
    assert default.ensemble == yaml_cfg.ensemble
    assert default.quality_gate == yaml_cfg.quality_gate


def test_ensemble_strategies():
    scores = {"minifas_v2": 0.2, "minifas_v1se": 0.4, "mn3": 0.6}
    pipeline = FASPipeline()

    # Average
    pipeline.settings.ensemble.strategy = "average"
    ens_avg = pipeline._ensemble(scores)
    assert abs(ens_avg - 0.4) < 1e-4

    # Max conservative
    pipeline.settings.ensemble.strategy = "max_conservative"
    ens_max = pipeline._ensemble(scores)
    assert abs(ens_max - 0.6) < 1e-4

    # Weighted
    pipeline.settings.ensemble.strategy = "weighted"
    pipeline._weights = {"minifas_v2": 0.1, "minifas_v1se": 0.7, "mn3": 0.2}
    ens_weighted = pipeline._ensemble(scores)
    expected = 0.1 * 0.2 + 0.7 * 0.4 + 0.2 * 0.6
    assert abs(ens_weighted - expected) < 1e-4


def test_verdict_decision_logic():
    settings = Settings(
        ensemble=EnsembleConfig(
            spoof_threshold=0.5,
            uncertain_margin=0.1,
        )
    )
    pipeline = FASPipeline(settings=settings)

    # Clearly live (<= 0.4)
    verdict, conf = pipeline._decide(0.2)
    assert verdict == FASVerdict.LIVE
    assert conf == pytest.approx(0.8)

    # Clearly spoof (>= 0.6)
    verdict, conf = pipeline._decide(0.8)
    assert verdict == FASVerdict.SPOOF
    assert conf == pytest.approx(0.8)

    # Uncertain (0.4 < score < 0.6)
    verdict, conf = pipeline._decide(0.52)
    assert verdict == FASVerdict.UNCERTAIN


def test_modular_integration_contract(pipeline, sample_face_image):
    """Verify the modular SDK usage contract required by downstream face verification."""
    result = pipeline.check(sample_face_image)

    # Verification colleague can check boolean directly:
    if result.is_live:
        # Proceed with facial feature extraction
        assert result.verdict == FASVerdict.LIVE
    else:
        # Reject spoof
        assert result.verdict in (FASVerdict.SPOOF, FASVerdict.UNCERTAIN)

    # collaegue can also read detected face bounding box to avoid re-running face detection:
    assert result.face_bbox is not None
    assert result.face_bbox.w > 0
    assert result.face_bbox.h > 0



# ───────────────────────── Phase 4 additions ─────────────────────────


def test_env_override_precedence(monkeypatch):
    """FAS_* env vars override YAML; untouched YAML fields stay intact."""
    monkeypatch.setenv("FAS_ENSEMBLE__SPOOF_THRESHOLD", "0.77")
    monkeypatch.setenv("FAS_API__PORT", "9123")
    s = Settings.from_yaml(ROOT / "config.yaml")

    assert s.ensemble.spoof_threshold == pytest.approx(0.77)
    assert s.api.port == 9123
    # untouched YAML values
    assert [m.name for m in s.pad_models] == HYBRID_MODELS
    assert s.ensemble.uncertain_margin == pytest.approx(0.08)
    assert s.ensemble.strategy == "logit_stacking"
    assert s.ensemble.operating_mode == "balanced"
    assert s.ensemble.operating_points["balanced"]["spoof_threshold"] == pytest.approx(0.3921)
    assert s.api.host == "0.0.0.0"
    assert s.api.max_batch_size == 16

    # explicit kwargs beat env
    assert Settings(api={"port": 1234}).api.port == 1234


def test_context_crop_and_timm_onnx(pipeline, sample_face_image):
    # ── context_crop: shape, centring and black padding outside the image ──
    img = np.full((100, 100, 3), 200, np.uint8)
    crop = context_crop(img, (0, 0, 40, 40), scale=3.0, out_size=224)
    assert crop.shape == (224, 224, 3) and crop.dtype == np.uint8
    assert crop[0, 0].sum() == 0                      # outside image → black padding
    assert crop[112, 112].tolist() == [200, 200, 200]  # face centre is inside the image

    # ── TimmONNX single vs batched parity ──
    face = pipeline.detect_faces(sample_face_image)[0]
    img2 = cv2.convertScaleAbs(sample_face_image, alpha=0.9, beta=10)
    items = [(sample_face_image, face.bbox), (img2, face.bbox)]
    for name in ("fas_convnext_tiny_s15", "fas_dinov2_s_s25"):
        model = pipeline._models[name]
        assert isinstance(model, TimmONNX)
        raw_b, att_b = model.predict_batch(items)
        assert raw_b.shape == (2,)
        for i, (im, bb) in enumerate(items):
            raw_s, att_s = model.predict_batch([(im, bb)])
            assert raw_s.shape == (1,)
            assert raw_b[i] == pytest.approx(raw_s[0], abs=1e-3)
            if att_b is not None:
                np.testing.assert_allclose(att_b[i], att_s[0], atol=1e-4)
        assert att_b is not None and att_b.shape == (2, 6)

        # multi-task attack head
        p, logit, attack = model.predict_detail(sample_face_image, face.bbox)
        assert set(attack) == {"live", "replay", "print", "print_cut", "paper_mask", "mask3d"}
        assert list(attack) == ATTACK_CLASSES
        assert sum(attack.values()) == pytest.approx(1.0, abs=1e-5)
        assert p == pytest.approx(float(sigmoid(logit)))


def test_logit_stacking_and_operating_mode_polarity(pipeline, sample_face_image):
    ens = pipeline.settings.ensemble
    assert ens.strategy == "logit_stacking"
    face = pipeline.detect_faces(sample_face_image)[0]

    # Independent manual computation: sigmoid(sum(w_i * cal_logit_i) + stacking_bias)
    z = ens.stacking_bias
    for cfg in pipeline.settings.pad_models:
        model = pipeline._models[cfg.name]
        z += cfg.weight * model.calibrated_logit(sample_face_image, face.bbox)
    expected = float(sigmoid(z))

    result = pipeline.check(sample_face_image)
    assert result.spoof_probability == pytest.approx(expected, abs=1e-4)
    # ...and the explicit formula via the pipeline's own scoring path
    _, logits, _ = pipeline._score_all(sample_face_image, face)
    manual = float(sigmoid(sum(pipeline._weights[n] * v for n, v in logits.items()) + ens.stacking_bias))
    assert pipeline._ensemble({n: float(sigmoid(v)) for n, v in logits.items()}, logits) == pytest.approx(manual)

    # Operating-mode polarity on the active config: lower threshold = stricter anti-spoof
    ops = ens.operating_points
    strict, bal, conv = (ops[m]["spoof_threshold"] for m in ("strict_security", "balanced", "ekyc_convenience"))
    assert strict <= bal <= conv
    assert strict == pytest.approx(0.3506) and bal == pytest.approx(0.3921) and conv == pytest.approx(0.4245)
    assert ens.operating_mode == "balanced"
    assert pipeline.effective_threshold == pytest.approx(bal)


def test_operating_mode_switch_changes_threshold(pipeline, monkeypatch):
    thr = {}
    for mode in ("strict_security", "balanced", "ekyc_convenience"):
        monkeypatch.setattr(pipeline.settings.ensemble, "operating_mode", mode)
        thr[mode] = pipeline.effective_threshold
    assert thr["strict_security"] <= thr["balanced"] <= thr["ekyc_convenience"]
    # a score between strict and convenience thresholds is stricter in strict mode
    monkeypatch.setattr(pipeline.settings.ensemble, "operating_mode", "custom")
    monkeypatch.setattr(pipeline.settings.ensemble, "spoof_threshold", 0.6)
    assert pipeline.effective_threshold == pytest.approx(0.6)


def test_all_models_failure_raises_runtime_error(pipeline, sample_face_image, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("simulated model crash")

    for model in pipeline._models.values():
        for attr in ("predict_batch", "predict_detail"):
            if hasattr(model, attr):
                monkeypatch.setattr(model, attr, boom)

    # logit_stacking / require_all_models → incomplete ensemble is reported explicitly
    with pytest.raises(RuntimeError, match="Incomplete PAD ensemble"):
        pipeline.check(sample_face_image)
    with pytest.raises(RuntimeError, match="Incomplete PAD ensemble"):
        pipeline.check_frames([sample_face_image, sample_face_image])

    # explicit opt-out: with every model failing there is still nothing to score
    monkeypatch.setattr(pipeline.settings.ensemble, "require_all_models", False)
    monkeypatch.setattr(pipeline.settings.ensemble, "strategy", "average")
    with pytest.raises(RuntimeError, match="All PAD models failed"):
        pipeline.check(sample_face_image)
    with pytest.raises(RuntimeError, match="All PAD models failed"):
        pipeline.check_frames([sample_face_image, sample_face_image])


def test_unknown_model_type_raises_value_error():
    # model_type=auto with an unrecognisable name/file must not silently fall back to MN3
    with pytest.raises(ValueError, match="Cannot infer model type"):
        _build_model(PADModelConfig(name="mystery", path="models/mystery.onnx"), 0, "cpu")
    # an explicitly invalid type that bypassed validation is rejected too
    bad = PADModelConfig(name="x", path="models/x.onnx").model_copy(update={"model_type": "bogus"})
    with pytest.raises(ValueError, match="Unknown PAD model type"):
        _build_model(bad, 0, "cpu")
    # config-level validation rejects unknown types outright
    with pytest.raises(ValueError):
        PADModelConfig(name="x", path="x.onnx", model_type="bogus")


def test_quality_gates(pipeline, sample_face_image):
    ok = pipeline.check(sample_face_image)
    assert ok.quality is not None and ok.quality.passed is True
    assert ok.quality.reasons == []
    assert ok.scores  # models actually ran

    cases = {
        "too_dark": cv2.convertScaleAbs(sample_face_image, alpha=0.15, beta=0),
        "too_blurry": cv2.GaussianBlur(sample_face_image, (0, 0), 4),
        "multi_face": np.hstack([sample_face_image, sample_face_image]),
    }
    for reason, img in cases.items():
        res = pipeline.check(img)
        assert res.verdict == FASVerdict.UNCERTAIN, reason
        assert res.is_live is False, reason
        assert res.quality is not None and res.quality.passed is False, reason
        assert reason in res.quality.reasons, (reason, res.quality.reasons)
        assert res.scores == {}  # rejected before PAD inference

    # gate can be bypassed per call
    assert pipeline.check(cases["too_blurry"], check_quality=False).scores


def test_check_frames_and_temporal_metrics(pipeline, sample_face_image, perturbed_frames, blank_image, monkeypatch):
    frames = perturbed_frames(3)
    res = pipeline.check_frames(frames)
    assert isinstance(res, VideoFASResult)
    assert res.total_frames == 3 and res.valid_frames == 3
    assert res.rejected_quality_frames == 0 and res.no_face_frames == 0
    assert res.temporal_frame_diff > 0
    assert set(res.pooled_scores) == set(HYBRID_MODELS)
    assert res.attack_probs is not None and set(res.attack_probs) == set(ATTACK_CLASSES)
    assert sum(res.attack_probs.values()) == pytest.approx(1.0, abs=1e-4)
    assert 0.0 <= res.spoof_probability <= 1.0
    assert res.pooling_strategy == "trimmed_mean"
    assert len(res.frames) == 3 and all(f.spoof_probability is not None for f in res.frames)

    # a single valid frame (< video_min_valid_frames) is UNCERTAIN, never LIVE
    one = pipeline.check_frames([sample_face_image])
    assert one.verdict == FASVerdict.UNCERTAIN and one.is_live is False
    assert "insufficient_valid_frames" in one.warnings and one.valid_frames == 1
    mixed = pipeline.check_frames([sample_face_image, blank_image])
    assert mixed.no_face_frames == 1 and "insufficient_valid_frames" in mixed.warnings

    # no frames / no face anywhere → ValueError
    with pytest.raises(ValueError):
        pipeline.check_frames([])
    with pytest.raises(ValueError, match="No face detected in any frame"):
        pipeline.check_frames([blank_image, blank_image])

    # identical frames + min_temporal_diff → static-frame warning, never LIVE
    monkeypatch.setattr(pipeline.settings.ensemble, "min_temporal_diff", 1.0)
    static = pipeline.check_frames([sample_face_image.copy() for _ in range(3)])
    assert static.temporal_frame_diff == pytest.approx(0.0, abs=1e-6)
    assert "static_frames_suspected" in static.warnings
    assert static.is_live is False


def test_check_video_bytes(pipeline, video_bytes):
    res = pipeline.check_video_bytes(video_bytes)
    assert isinstance(res, VideoFASResult)
    assert res.total_frames >= 2
    assert res.valid_frames >= 2
    assert res.verdict in set(FASVerdict)
    assert 0.0 <= res.spoof_probability <= 1.0
    assert set(res.pooled_scores) == set(HYBRID_MODELS)

    with pytest.raises(ValueError, match="Cannot"):
        pipeline.check_video_bytes(b"definitely not a video")


# ───────────────────────── Review-fix additions ─────────────────────────


def _boom(*a, **k):
    raise RuntimeError("simulated model crash")


def test_partial_model_failure_raises_and_degrades_is_ready(pipeline, sample_face_image, monkeypatch):
    # ── one model raising during inference → explicit failure, no silent partial ensemble ──
    victim = pipeline._models["fas_convnext_tiny_s15"]
    monkeypatch.setattr(victim, "predict_batch", _boom)
    assert pipeline.settings.ensemble.require_all_models is True
    with pytest.raises(RuntimeError, match="Incomplete PAD ensemble; failed during inference"):
        pipeline.check(sample_face_image)
    with pytest.raises(RuntimeError, match="Incomplete PAD ensemble"):
        pipeline.check_frames([sample_face_image, sample_face_image])

    # logit_stacking is always strict, even if require_all_models is switched off
    monkeypatch.setattr(pipeline.settings.ensemble, "require_all_models", False)
    with pytest.raises(RuntimeError, match="Incomplete PAD ensemble"):
        pipeline.check(sample_face_image)

    # explicit opt-in for a non-stacking strategy → degraded fallback over the surviving models
    monkeypatch.setattr(pipeline.settings.ensemble, "strategy", "average")
    res = pipeline.check(sample_face_image)
    assert set(res.scores) == set(HYBRID_MODELS) - {"fas_convnext_tiny_s15"}

    # ── one enabled model fails to load → pipeline not ready, status reflects it ──
    settings = Settings.from_yaml(ROOT / "config.yaml")
    settings.pad_models[0] = settings.pad_models[0].model_copy(update={"path": "models/does_not_exist.onnx"})
    broken = FASPipeline(settings=settings)
    missing = settings.pad_models[0].name
    assert broken.is_ready is False
    assert broken.model_status[missing] is False
    assert all(v for k, v in broken.model_status.items() if k != missing)
    with pytest.raises(RuntimeError, match="failed to load"):
        broken.check(sample_face_image)

    # opt-out (non-stacking + require_all_models=False) keeps the degraded pipeline "ready"
    broken.settings.ensemble.strategy = "average"
    broken.settings.ensemble.require_all_models = False
    assert broken.is_ready is True
    assert broken.check(sample_face_image).scores


def test_video_operating_points_used_in_check_frames(pipeline, perturbed_frames, monkeypatch):
    ens = pipeline.settings.ensemble
    assert ens.operating_mode == "balanced"
    assert pipeline.effective_threshold == pytest.approx(0.3921)
    assert pipeline.effective_video_threshold == pytest.approx(0.2756)
    assert pipeline.effective_video_threshold != pipeline.effective_threshold
    assert pipeline.effective_video_margin == pytest.approx(0.08)

    res = pipeline.check_frames(perturbed_frames(3))
    assert res.decision_threshold == pytest.approx(0.2756)
    assert res.operating_mode == "balanced"

    vops = ens.video_operating_points
    strict, bal, conv = (vops[m]["spoof_threshold"] for m in ("strict_security", "balanced", "ekyc_convenience"))
    assert strict <= bal <= conv
    assert (strict, bal, conv) == pytest.approx((0.2407, 0.2756, 0.3203))

    for mode, expected in (("strict_security", 0.2407), ("ekyc_convenience", 0.3203)):
        monkeypatch.setattr(ens, "operating_mode", mode)
        assert pipeline.effective_video_threshold == pytest.approx(expected)

    # custom mode and missing video points fall back to the frame-level setting
    monkeypatch.setattr(ens, "operating_mode", "custom")
    monkeypatch.setattr(ens, "spoof_threshold", 0.6)
    assert pipeline.effective_video_threshold == pytest.approx(0.6)
    monkeypatch.setattr(ens, "operating_mode", "balanced")
    monkeypatch.setattr(ens, "video_operating_points", {})
    assert pipeline.effective_video_threshold == pytest.approx(pipeline.effective_threshold)

    # _decide honours explicit threshold / margin overrides
    assert pipeline._decide(0.35)[0] == FASVerdict.UNCERTAIN
    assert pipeline._decide(0.35, thr=0.2756, margin=0.02)[0] == FASVerdict.SPOOF


def test_video_frame_pixel_limit_enforced(pipeline, video_bytes, monkeypatch):
    monkeypatch.setattr(pipeline.settings.api, "max_image_pixels", 10_000)
    with pytest.raises(ValueError, match="exceed"):
        pipeline.check_video_bytes(video_bytes)
    # the limit is a per-frame pixel count, so a generous value accepts the same clip
    monkeypatch.setattr(pipeline.settings.api, "max_image_pixels", 20_000_000)
    assert pipeline.check_video_bytes(video_bytes).total_frames >= 2


class _FakeCap:
    """VideoCapture stand-in: unknown frame count, 1000 tiny frames carrying their index."""

    reads = 0

    def __init__(self, *_a, **_k):
        _FakeCap.reads = 0

    def isOpened(self):
        return True

    def get(self, prop):
        return 0  # CAP_PROP_FRAME_COUNT unknown → sequential fallback

    def set(self, *_a):
        return True

    def read(self):
        i = _FakeCap.reads
        if i >= 1000:
            return False, None
        _FakeCap.reads += 1
        fr = np.zeros((4, 4, 3), np.uint8)
        fr[0, 0, 0], fr[0, 0, 1] = i % 256, i // 256
        return True, fr

    def release(self):
        pass


def test_fallback_video_decoder_bounded(pipeline, monkeypatch):
    monkeypatch.setattr(cv2, "VideoCapture", _FakeCap)

    def idx(fr):
        return int(fr[0, 0, 0]) + 256 * int(fr[0, 0, 1])

    frames = pipeline._read_video_frames(b"x", 8)
    assert len(frames) == 8                      # reservoir never exceeds max_frames
    assert _FakeCap.reads == 600                 # scan capped at max_scan
    ids = [idx(f) for f in frames]
    assert ids == sorted(ids) and len(set(ids)) == 8 and max(ids) < 600
    assert [idx(f) for f in pipeline._read_video_frames(b"x", 8)] == ids  # deterministic

    # short video: every frame kept, in order
    class Short(_FakeCap):
        def read(self):
            if _FakeCap.reads >= 5:
                return False, None
            return super().read()

    monkeypatch.setattr(cv2, "VideoCapture", Short)
    assert [idx(f) for f in pipeline._read_video_frames(b"x", 8)] == [0, 1, 2, 3, 4]


def test_quantized_onnx_variants_if_present():
    models_dir = ROOT / "models"
    specs = [("fas_convnext_tiny_s15", 1.5), ("fas_dinov2_s_s25", 2.5)]
    present = [
        (stem, scale, suffix)
        for stem, scale in specs
        for suffix in ("fp16", "int8")
        if (models_dir / f"{stem}_{suffix}.onnx").exists()
    ]
    if not present:
        pytest.skip("Quantized ONNX variants not present locally")

    rng = np.random.default_rng(7)
    img = rng.integers(0, 256, size=(256, 256, 3), dtype=np.uint8)
    bbox = (64.0, 64.0, 128.0, 128.0)

    fp32_cache: dict[str, float] = {}
    for stem, scale in specs:
        fp32_path = models_dir / f"{stem}.onnx"
        if fp32_path.exists():
            pad_fp32 = TimmONNX(fp32_path, scale=scale, input_size=224, device="cpu")
            fp32_cache[stem], _, _ = pad_fp32.predict_detail(img, bbox)

    for stem, scale, suffix in present:
        q_path = models_dir / f"{stem}_{suffix}.onnx"
        pad_q = TimmONNX(q_path, scale=scale, input_size=224, device="cpu")
        p_spoof, raw_logit, att = pad_q.predict_detail(img, bbox)
        assert np.isfinite(p_spoof) and 0.0 <= p_spoof <= 1.0
        assert np.isfinite(raw_logit)
        assert att is not None and list(att.keys()) == ATTACK_CLASSES
        assert sum(att.values()) == pytest.approx(1.0, abs=1e-4)
        if stem in fp32_cache:
            tol = 1e-2 if suffix == "fp16" else 0.25
            assert abs(p_spoof - fp32_cache[stem]) < tol
