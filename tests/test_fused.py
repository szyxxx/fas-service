"""Single-file model (models/fas_hybrid*.onnx) + reference SDK (sdk/python/fas_hybrid.py).

Skipped when the fused ONNX files are not present (build: scripts/export_fused_onnx.py,
or download: scripts/download_models.py --fused).
"""
from __future__ import annotations

import json
import sys

import numpy as np
import onnxruntime as ort
import pytest

from conftest import ROOT

sys.path.insert(0, str(ROOT / "sdk" / "python"))
from fas_hybrid import FASHybrid, make_crops  # noqa: E402

from fas_service.pad_models import ATTACK_CLASSES  # noqa: E402

YUNET = ROOT / "models" / "face_detection_yunet_2023mar.onnx"
FUSED = {p: ROOT / "models" / f"fas_hybrid{s}.onnx" for p, s in (("fp32", ""), ("fp16", "_fp16"), ("int8", "_int8"))}
PRESENT = [p for p, f in FUSED.items() if f.exists()]

pytestmark = pytest.mark.skipif(not PRESENT, reason="fused fas_hybrid ONNX not present locally")


@pytest.fixture(scope="module", params=PRESENT)
def fas(request):
    return FASHybrid(FUSED[request.param], YUNET, providers=["CPUExecutionProvider"])


def test_graph_contract(fas):
    s = fas.session
    ins = {i.name: (i.type, i.shape[1:]) for i in s.get_inputs()}
    assert ins == {
        "crop_s15": ("tensor(uint8)", [224, 224, 3]),
        "crop_s25": ("tensor(uint8)", [224, 224, 3]),
        "crop_s40": ("tensor(uint8)", [80, 80, 3]),
    }
    assert [o.name for o in s.get_outputs()] == ["spoof_prob", "spoof_logit", "model_logits", "attack_probs"]
    spec = fas.spec
    assert spec["attack_classes"] == ATTACK_CLASSES
    assert spec["model_order"] == ["fas_convnext_tiny_s15", "fas_dinov2_s_s25", "minifas_v1se"]
    fr = spec["operating_points"]["frame"]
    assert fr["strict_security"]["spoof_threshold"] <= fr["balanced"]["spoof_threshold"] <= fr["ekyc_convenience"]["spoof_threshold"]


def test_outputs_consistent_and_batch_invariant(fas):
    rng = np.random.default_rng(3)
    crops = [
        {"crop_s15": rng.integers(0, 256, (224, 224, 3), np.uint8),
         "crop_s25": rng.integers(0, 256, (224, 224, 3), np.uint8),
         "crop_s40": rng.integers(0, 256, (80, 80, 3), np.uint8)}
        for _ in range(3)
    ]
    out = fas.run(crops)
    assert out["spoof_prob"].shape == (3,) and out["model_logits"].shape == (3, 3) and out["attack_probs"].shape == (3, 6)
    # spoof_prob == sigmoid(spoof_logit) == sigmoid(w . model_logits + b)
    np.testing.assert_allclose(out["spoof_prob"], 1 / (1 + np.exp(-out["spoof_logit"])), atol=1e-6)
    cal = fas.spec["calibration"]
    w = np.array([cal[n]["weight"] for n in fas.spec["model_order"]])
    np.testing.assert_allclose(out["spoof_logit"], out["model_logits"] @ w + fas.spec["stacking_bias"], atol=1e-4)
    np.testing.assert_allclose(out["attack_probs"].sum(1), 1.0, atol=1e-5)
    # INT8 uses dynamic activation quantisation: the scale is computed over the whole batch tensor,
    # so a frame's score shifts slightly with its batch-mates (documented in docs/MODEL_CARD.md).
    atol = 0.05 if fas.spec["precision"] == "int8" else 1e-4
    for i in range(3):
        single = fas.run([crops[i]])
        np.testing.assert_allclose(single["spoof_prob"][0], out["spoof_prob"][i], atol=atol)


def test_fp32_matches_pipeline(pipeline, sample_face_image):
    if "fp32" not in PRESENT:
        pytest.skip("fp32 fused model not present")
    if not pipeline.detect_faces(sample_face_image):
        pytest.skip("sample face image unavailable")
    fas = FASHybrid(FUSED["fp32"], YUNET, providers=["CPUExecutionProvider"])
    r0 = pipeline.check(sample_face_image, check_quality=False)
    r1 = fas.predict(sample_face_image, check_quality=False)
    assert r1["spoof_prob"] == pytest.approx(r0.spoof_probability, abs=1e-4)
    assert r1["verdict"] == r0.verdict.value
    for c in ATTACK_CLASSES:
        assert r1["attack_probs"][c] == pytest.approx(r0.attack_probs[c], abs=1e-4)
    # same pipeline, gate on
    assert fas.predict(sample_face_image)["verdict"] == pipeline.check(sample_face_image).verdict.value


def test_frames_match_pipeline(pipeline, perturbed_frames):
    if "fp32" not in PRESENT:
        pytest.skip("fp32 fused model not present")
    frames = perturbed_frames(4)
    if not pipeline.detect_faces(frames[0]):
        pytest.skip("sample face image unavailable")
    fas = FASHybrid(FUSED["fp32"], YUNET, providers=["CPUExecutionProvider"])
    v0 = pipeline.check_frames(frames, check_quality=False)
    v1 = fas.predict_frames(frames, check_quality=False)
    assert v1["spoof_prob"] == pytest.approx(v0.spoof_probability, abs=1e-4)
    assert v1["verdict"] == v0.verdict.value
    assert v1["threshold"] == pytest.approx(v0.decision_threshold)


def test_no_face_and_external_bbox(fas, blank_image, sample_face_image):
    r = fas.predict(blank_image)
    assert r["verdict"] == "UNCERTAIN" and r["reasons"] == ["no_face"] and r["spoof_prob"] is None
    faces = fas.detect(sample_face_image)
    if not faces:
        pytest.skip("sample face image unavailable")
    a = fas.predict(sample_face_image, check_quality=False)
    b = fas.predict(sample_face_image, bbox=faces[0].bbox, check_quality=False)
    assert a["spoof_prob"] == pytest.approx(b["spoof_prob"], abs=1e-6)
    crops = make_crops(sample_face_image, faces[0].bbox)
    assert {k: v.shape for k, v in crops.items()} == {"crop_s15": (224, 224, 3), "crop_s25": (224, 224, 3), "crop_s40": (80, 80, 3)}
    assert all(v.dtype == np.uint8 for v in crops.values())


def test_invalid_inputs_and_skipped_checks(fas, sample_face_image):
    assert fas.predict(sample_face_image, bbox=(0, 0, 0, 10))["reasons"] == ["invalid_bbox"]
    assert fas.predict(sample_face_image, bbox=(10_000, 10_000, 50, 50))["reasons"] == ["invalid_bbox"]
    assert fas.predict(sample_face_image[..., 0])["reasons"] == ["invalid_image"]
    assert fas.predict_frames([])["reasons"] == ["no_frames"]
    assert fas.predict_frames([np.zeros((300, 300, 3), np.uint8)] * 2)["reasons"] == ["no_face"]
    h, w = sample_face_image.shape[:2]
    r = fas.predict(sample_face_image, bbox=(w * 0.25, h * 0.25, w * 0.5, h * 0.5))
    assert r["quality"]["checks_skipped"] == ["multi_face", "roll", "yaw"]
    # face partly outside the frame still yields valid crops
    r = fas.predict(sample_face_image, bbox=(-w * 0.3, -h * 0.3, w * 0.5, h * 0.5), check_quality=False)
    assert r["spoof_prob"] is not None and 0.0 <= r["spoof_prob"] <= 1.0


def test_metadata_readable_without_sdk():
    path = FUSED[PRESENT[0]]
    meta = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).get_modelmeta().custom_metadata_map
    spec = json.loads(meta["fas.spec"])
    assert meta["fas.version"] == spec["version"]
    assert set(spec["inputs"]) == {"crop_s15", "crop_s25", "crop_s40"}


def test_examples_quickstart_and_verification_flow(fas, sample_face_image, blank_image, monkeypatch):
    sys.path.insert(0, str(ROOT / "examples"))
    import face_verification as fv
    from quickstart import annotate

    r = fas.predict(sample_face_image)
    out = annotate(sample_face_image, r)
    assert out.shape == sample_face_image.shape and not np.array_equal(out, sample_face_image)
    assert fv.verify(fas, [blank_image], blank_image)["decision"] == "RETRY"
    assert fv.verify(fas, [blank_image], blank_image, attempt=fv.MAX_ATTEMPTS)["decision"] == "MANUAL_REVIEW"
    monkeypatch.setattr(fv, "match_faces", lambda img, face, ref: (True, 0.81))
    monkeypatch.setattr(fas, "predict", lambda *a, **k: {**r, "verdict": "LIVE", "spoof_prob": 0.05, "face": r["face"]})
    assert fv.verify(fas, [sample_face_image], sample_face_image)["decision"] == "ACCEPT"
    monkeypatch.setattr(fas, "predict", lambda *a, **k: {**r, "verdict": "SPOOF", "spoof_prob": 0.97})
    assert fv.verify(fas, [sample_face_image], sample_face_image)["decision"] == "REJECT"
