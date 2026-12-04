# FAS Hybrid — Model Card & Integration Spec

**Single-file face anti-spoofing (presentation attack detection) model for face-verification / eKYC pipelines.**
One ONNX file holds the whole calibrated ensemble; you feed three face crops and get back a spoof
probability, per-model scores and an attack-type estimate.

| | |
|---|---|
| **Model** | `fas_hybrid` v1.0.0 — ConvNeXt-Tiny @1.5x + DINOv2-Small @2.5x + MiniFASNet V1SE @4.0x, Platt-calibrated logit stacking |
| **Files** | `fas_hybrid.onnx` (FP32, 199.8 MB) · `fas_hybrid_fp16.onnx` (101.2 MB) · `fas_hybrid_int8.onnx` (58.9 MB) |
| **Also needed** | `face_detection_yunet_2023mar.onnx` (0.23 MB, OpenCV Zoo YuNet) — defines the face-box convention the crops are built from |
| **Runtime** | Any ONNX Runtime ≥ 1.14 (opset 17, standard ops only, no custom ops). Tested on ORT 1.26 CPU |
| **Reference code** | [`sdk/python/fas_hybrid.py`](../sdk/python/fas_hybrid.py) — one file, `numpy` + `opencv` + `onnxruntime` |
| **Headline (untouched test, 16,914 frames, 12 datasets)** | AUC **0.972**, EER **7.8 %** per frame · real multi-frame video AUC **0.989**, EER **5.7 %** |

> **Before go-live**, read [§8 Limitations](#8-limitations--known-weaknesses). Thresholds come from public datasets.
> On camera/device domains the model never saw, genuine-user rejection can be very high until you
> recalibrate on your own captures ([§9](#9-deployment-checklist)).

---

## 1. What is inside the file

```
 crop_s15 uint8 [N,224,224,3] RGB ─► /255, ImageNet norm ─► ConvNeXt-Tiny ─┬► spoof logit ─► /T+b ─┐
 crop_s25 uint8 [N,224,224,3] RGB ─► /255, ImageNet norm ─► DINOv2-Small  ─┼► spoof logit ─► /T+b ─┼► Σ wᵢ·zᵢ + b ─► sigmoid ─► spoof_prob
 crop_s40 uint8 [N, 80, 80,3] RGB ─► RGB→BGR, 0..255     ─► MiniFASNet V1SE ─► spoof logit ─► /T+b ─┘                 └► spoof_logit
                                                                          │                         └──────────────────► model_logits [N,3]
                                                                          └► attack heads (softmax, weight-averaged) ──► attack_probs [N,6]
```

Normalisation, colour conversion, calibration and stacking are all inside the graph. Your code only
has to produce the three **uint8 RGB crops** correctly. The thresholds and quality-gate defaults are
embedded in the ONNX metadata under `fas.spec` (JSON), so they always match the file you load:

```python
import json, onnxruntime as ort
sess = ort.InferenceSession("fas_hybrid_fp16.onnx")
spec = json.loads(sess.get_modelmeta().custom_metadata_map["fas.spec"])
spec["operating_points"]["frame"]["balanced"]   # {'spoof_threshold': 0.3921, 'uncertain_margin': 0.08}
```

## 2. Integrate in 3 steps (Python)

```bash
uv run python scripts/download_models.py --fused --precision fp16   # model + YuNet detector; or fp32 / int8
pip install numpy opencv-python-headless onnxruntime                  # in your own service
cp sdk/python/fas_hybrid.py <your-service>/                           # single file, no other deps
```

```python
import cv2
from fas_hybrid import FASHybrid

fas = FASHybrid("models/fas_hybrid_fp16.onnx", "models/face_detection_yunet_2023mar.onnx",
                mode="balanced")                    # strict_security | balanced | ekyc_convenience

r = fas.predict(cv2.imread("selfie.jpg"))           # full camera frame, BGR uint8
if r["verdict"] == "LIVE":
    ...                                             # continue to face matching
elif r["verdict"] == "SPOOF":
    ...                                             # block
else:                                               # UNCERTAIN: r["reasons"] says why
    ...                                             # ask the user to retry

v = fas.predict_frames(frames_bgr)                  # 2–16 frames of the same person (recommended)
```

`FASHybrid` is thread-safe for `predict*` calls (ORT sessions are; the YuNet detector is locked).
CLI smoke test: `python sdk/python/fas_hybrid.py models/fas_hybrid_fp16.onnx models/face_detection_yunet_2023mar.onnx selfie.jpg`.

### Recommended flow inside a face-verification service

```
camera frame (full resolution, not the aligned 112x112 face)
 ├─ your detector → align → face embedding → identity match ─┐
 └─ YuNet box → quality gate → 3 crops → fas_hybrid.onnx ────┴─► accept only if MATCH and LIVE
```

Run anti-spoofing on **the same frame(s)** used for matching, so an attacker cannot pass liveness on one image and match on another.

## 3. Input specification

### 3.1 Face box

All crops are defined relative to a face box `(x, y, w, h)` in **original-image pixels**, `x, y` = top-left corner,
in the **YuNet (`face_detection_yunet_2023mar`) convention**: the model was trained and calibrated on YuNet boxes.

- Detect on the frame downscaled so its longest side ≤ 640 px (score threshold 0.6, NMS 0.3), then map the box back to original pixels (`/ scale`). `FASHybrid.detect()` does this.
- If several faces are found, use the **largest** (`w*h`).
- Using another detector's box (RetinaFace, MTCNN, SCRFD, MediaPipe…) changes what "1.5x the face" contains and silently shifts scores. If you must, pass it with `predict(img, bbox=...)` and **re-validate thresholds** on your data first.
- With an external box the SDK cannot run the multi-face check, and roll/yaw are only checked when you pass a `FaceBox` with 5 landmarks (YuNet order: right eye, left eye, nose, right mouth corner, left mouth corner). Skipped checks are listed in `quality.checks_skipped`. Boxes with `w < 1`, `h < 1`, non-finite values or no overlap with the image return `invalid_bbox`.

### 3.2 The three crops

Always cut crops from the **full original frame** (uint8, OpenCV BGR in the formulas below, converted to RGB at the end).
Do **not** use an aligned/cropped face image: the 4.0x crop needs to see screen bezels, paper edges and hands.

| Input | Shape | Recipe |
|---|---|---|
| `crop_s15` | `[N,224,224,3]` uint8 RGB | `context_crop(img, box, scale=1.5, out=224)` |
| `crop_s25` | `[N,224,224,3]` uint8 RGB | `context_crop(img, box, scale=2.5, out=224)` |
| `crop_s40` | `[N,80,80,3]` uint8 RGB | `scaled_shift_crop(img, box, scale=4.0)` → resize to 80×80 (bilinear) |

Coordinates are continuous pixel coordinates as in OpenCV (`warpAffine` maps destination pixel `(u, v)` to source
`M⁻¹·(u, v, 1)`, pixel centres at integer positions, bilinear/area sampling). `AREA` = `cv2.INTER_AREA`,
`LINEAR` = `cv2.INTER_LINEAR` (bilinear, half-pixel centres, as in `cv2.resize`).

**`context_crop`** — square, centred on the face, padded with black outside the image:

```
side = max(w, h, 1) * scale
cx, cy = x + w/2, y + h/2
k = out / side
M = float32 [[k, 0, out/2 - cx*k],
             [0, k, out/2 - cy*k]]
crop = warpAffine(img, M, (out, out),
                  interpolation = AREA if side > out else LINEAR,
                  border = CONSTANT 0)
```

**`scaled_shift_crop`** (Silent-Face convention) — rectangular, shifted (not padded) to stay inside the image:

```
W, H = image width, height
w, h = max(w, 1), max(h, 1)                            # clamp first ...
s  = min((H-1)/h, (W-1)/w, scale)                      # shrink if it would not fit
nw, nh = w*s, h*s
cx, cy = x + w/2, y + h/2                              # ... then centre from the clamped w, h
x1, y1, x2, y2 = cx - nw/2, cy - nh/2, cx + nw/2, cy + nh/2
if x1 < 0:   x2 -= x1;          x1 = 0
if y1 < 0:   y2 -= y1;          y1 = 0
if x2 > W-1: x1 -= x2 - (W-1);  x2 = W-1
if y2 > H-1: y1 -= y2 - (H-1);  y2 = H-1
x1, y1, x2, y2 = int(max(x1,0)), int(max(y1,0)), int(x2), int(y2)   # truncate
crop = img[y1 : y2+1, x1 : x2+1]                       # inclusive
crop = resize(crop, (80, 80), LINEAR)
```

Reference implementations: `context_crop`, `scaled_box`, `make_crops` in [`sdk/python/fas_hybrid.py`](../sdk/python/fas_hybrid.py).
When porting to another language, check that your crops match the reference ones on a few images (mean absolute pixel difference ≈ 0): resize/warp interpolation is the usual source of drift.

### 3.3 Batching

`N` is dynamic. Batch frames of one video, or several users, freely. FP32/FP16 results do not depend on batch
composition (|Δ| < 1e-4). **INT8 uses dynamic activation quantisation**: a frame's score can move by up
to ~0.02 depending on its batch-mates. Use `N = 1` or a fixed batch if you need bit-stable INT8 scores.

## 4. Output specification

| Output | Shape | Meaning |
|---|---|---|
| `spoof_prob` | `[N]` float32 | Calibrated probability that the face is a presentation attack. **Higher = more likely spoof.** Compare against the operating-point threshold (§5) |
| `spoof_logit` | `[N]` float32 | `logit(spoof_prob)` = `Σ wᵢ·model_logitsᵢ + b`. Use it if you fuse with other signals |
| `model_logits` | `[N,3]` float32 | Calibrated logits of `fas_convnext_tiny_s15`, `fas_dinov2_s_s25`, `minifas_v1se` (in that order). Diagnostics; disagreement between them is a useful "needs review" signal |
| `attack_probs` | `[N,6]` float32 | `live, replay, print, print_cut, paper_mask, mask3d`. Auxiliary only (see §8), **never** use it for the accept/reject decision |

### SDK result (`FASHybrid.predict`)

```jsonc
{
  "verdict": "LIVE",                 // LIVE | SPOOF | UNCERTAIN
  "is_live": true,
  "spoof_prob": 0.0412,              // null when no score was computed (no face / quality fail)
  "confidence": 0.9588,              // LIVE: 1-p · SPOOF: p · UNCERTAIN: 1-|p-thr|/margin
  "threshold": 0.3921, "margin": 0.08, "mode": "balanced", "level": "frame",
  "reasons": [],                     // why UNCERTAIN without a score, see below
  "face": {"x": 129.5, "y": 118.1, "w": 78.4, "h": 106.8, "score": 0.93},
  "quality": {"passed": true, "reasons": [], "sharpness": 412.3, "brightness": 121.0,
              "face_min_side": 78.4, "roll_deg": 2.1, "yaw_ratio": 0.08, "n_faces": 1},
  "model_logits": {"fas_convnext_tiny_s15": -4.1, "fas_dinov2_s_s25": -3.2, "minifas_v1se": -2.7},
  "attack_probs": {"live": 0.97, "replay": 0.01, "print": 0.01, "print_cut": 0.0, "paper_mask": 0.0, "mask3d": 0.01}
}
```

`predict_frames` returns the same top-level fields plus `level: "video"`, `total_frames`, `valid_frames`,
`frame_spoof_prob_std` and a per-frame list (`spoof_prob`, frame-level `verdict`, `reasons`).

| `reasons` code | Meaning | Suggested user message |
|---|---|---|
| `no_face` | No face detected | "Face not found, look at the camera" |
| `face_too_small` | Shorter box side < 64 px | "Move closer" |
| `too_blurry` | Laplacian variance < 15 | "Hold still" |
| `too_dark` / `too_bright` | Mean face luminance < 25 / > 240 | "Improve lighting" |
| `excessive_roll` / `excessive_yaw` | Head tilted > 35° / turned (yaw ratio > 0.65) | "Look straight at the camera" |
| `multi_face` | A second face ≥ 25 % of the main face's area | "Only one person in the frame" |
| `insufficient_valid_frames` | Video: fewer than 2 frames passed detection + quality | "Try again" |
| `no_frames` | Video: empty frame list | (integration error) |
| `invalid_image` / `invalid_bbox` | Input is not an `HxWx3 uint8` image / external box unusable | (integration error) |

The SDK never raises for these cases (unlike `FASPipeline.check`, which raises `ValueError` on no face); it returns `UNCERTAIN` with `spoof_prob: null` and the reason.

## 5. Decision rule & operating modes

```
spoof_prob ≥ thr + margin  → SPOOF
spoof_prob ≤ thr − margin  → LIVE
otherwise                  → UNCERTAIN  (retry / step-up, never silently accept)
```

Thresholds were fit on the dev split only and frozen before testing. Single-frame and multi-frame
(video, trimmed-mean pooled) scores use **different** thresholds: pooled scores sit lower, so applying a
frame threshold to a video would be too lenient.

| Mode | Frame thr | Video thr | Margin | Dev target | **Test APCER / BPCER (frame)** | **Test APCER / BPCER (video)** |
|---|---|---|---|---|---|---|
| `strict_security` | 0.3506 | 0.2407 | ±0.08 | APCER ≤ 5 % | 8.4 % / 6.3 % | 13.2 % / 7.0 % |
| `balanced` *(default)* | 0.3921 | 0.2756 | ±0.08 | EER | 8.8 % / 5.2 % | 13.9 % / 6.2 % |
| `ekyc_convenience` | 0.4245 | 0.3203 | ±0.08 | BPCER ≤ 5 % | 9.1 % / 4.7 % | 14.8 % / 5.3 % |

APCER = share of attacks scored **below** the threshold (accepted as live); BPCER = share of genuine users scored **at or above** it (rejected).
These rates use the **binary** rule `spoof_prob ≥ thr` (ISO/IEC 30107-3 style). With the ±0.08 `UNCERTAIN`
band the SDK applies, part of those errors (and part of the correct decisions) become *retry* instead:
actual accept / reject / retry rates of the three-way rule must be measured on your traffic. Test numbers are on the whole public test
mix; on **real multi-frame videos only** the `balanced` video threshold gives **APCER 1.5 %, BPCER 14.1 %**.
For a stricter deployment the dev-derived `very_strict_apcer1` point (thr 0.1003) gives frame APCER 2.1 % at BPCER 37.6 % on test.

**Video pooling** (`predict_frames`): keep frames that pass detection + quality (need ≥ 2), score them in one
batch, sort, drop 20 % at each end (`k = int(0.2·n)`), average the rest → compare with the video threshold.

## 6. Performance

All numbers: [`reports/optimized_results.md`](../reports/optimized_results.md) / [`reports/optimized_eval.json`](../reports/optimized_eval.json).
Protocol: 12 public/own datasets, subject-disjoint train/dev/test; calibration, stacking, model selection and
thresholds fit on dev only, test evaluated once. `uq_webcam`, `uq_ondevice` and `nuaa` were never seen in training.
The single-file model is numerically identical to that evaluated pipeline: on 127 dev images max |Δ spoof_prob| ≤ 1.1e-7 and 0 verdict changes for FP32, FP16 and INT8 alike, each against the split-model pipeline at the same precision ([`reports/fused_parity.json`](../reports/fused_parity.json), reproduce with `scripts/verify_fused_parity.py`; `tests/test_fused.py` re-checks the contract and FP32 parity on every test run).

### 6.1 Overall (test, frozen)

| Subset | Legacy baseline (AUC / EER) | **fas_hybrid (AUC / EER)** |
|---|---|---|
| All test frames (16,914) | 0.9265 / 15.6 % | **0.9723 / 7.8 %** |
| Real multi-frame videos only (630 videos, trimmed mean) | 0.9086 / 17.3 % | **0.9885 / 5.7 %** |
| Seen domains, frame | 0.9049 / 20.1 % | **0.9806 / 8.2 %** |
| Unseen `nuaa` + `uq_webcam` + `uq_ondevice`, frame | 0.9189 / 14.2 % | **0.9893 / 3.6 %** |
| Unseen `uq_webcam` + `uq_ondevice` only, frame | 0.6817 / 40.8 % | **0.7726 / 33.7 %** ⚠ |

### 6.2 Per attack type (APCER, lower is better, 95 % Wilson CI)

| Attack | n frames | Frame @ `balanced` | Frame @ test EER thr | Video @ `balanced` |
|---|---|---|---|---|
| Printed photo | 2,591 | **0.0 %** [0.0–0.1] | 0.0 % | 0.0 % [0.0–2.1] |
| Screen replay | 1,048 | **2.3 %** [1.5–3.4] | 1.8 % | 3.6 % [1.8–7.3] |
| Print cut-out | 716 | **3.6 %** [2.5–5.3] | 3.2 % | 1.9 % [0.5–6.7] |
| Paper mask *(zero-shot)* | 585 | **5.5 %** [3.9–7.6] | 2.9 % | 2.0 % [0.4–10.5] |
| 3D mask / mannequin | 266 | **21.4 %** [16.9–26.7] | 18.8 % | 8.9 % [5.4–14.4] |
| Mixed replay/print (LCC-FASD) | 447 | 4.0 % [2.6–6.3] | 2.7 % | — |
| Unlabelled "spoof" (CelebA-Spoof 3,200 + SecondLife 302) | 3,502 | 18.5 % [17.2–19.8] | 16.8 % | — |

### 6.3 Per dataset (frame, `balanced` threshold)

| Dataset | AUC | EER | APCER | BPCER |
|---|---|---|---|---|
| casia | 0.9999 | 0.5 % | 0.1 % | 1.9 % |
| lcc | 0.9955 | 2.5 % | 4.0 % | 1.9 % |
| nuaa *(unseen)* | 1.0000 | 0.0 % | 0.0 % | 3.0 % |
| uq_pair | 0.9896 | 6.2 % | 0.0 % | 16.2 % |
| celeba | 0.9796 | 9.1 % | 17.0 % | 3.2 % |
| udp | 0.9139 | 19.6 % | 19.6 % | 11.8 % |
| secondlife | 0.8825 | 17.4 % | 22.0 % | 14.5 % |
| uq_ondevice *(unseen)* | 0.8037 | 28.4 % | 4.9 % | **62.5 %** |
| uq_webcam *(unseen)* | 0.7434 | 34.9 % | 8.8 % | **65.0 %** |

Failure-to-acquire (no face found) on test: 0.65 % overall.

### 6.4 Size & speed (CPU, ONNX Runtime 1.26, AMD Ryzen AI 7 350, 16 threads)

| File | Size | Graph only, B=1 | Graph only, B=8 (per img) | SDK `predict()` 720×1280 frame | SDK `predict_frames(8)` | Dev AUC / EER |
|---|---|---|---|---|---|---|
| `fas_hybrid.onnx` (FP32) | 199.8 MB | 107 ms | 120 ms | 151 ms | 681 ms | 0.9865 / 4.4 % |
| `fas_hybrid_fp16.onnx` | 101.2 MB | 102 ms | 89 ms | 152 ms | 677 ms | 0.9865 / 4.4 % |
| `fas_hybrid_int8.onnx` | 58.9 MB | **51 ms** | **40 ms** | **102 ms** | **444 ms** | 0.9854 / 4.8 % |

FP16 stores weights in half precision and computes in FP32, so it runs everywhere with the same accuracy.
INT8 quantises the transformer/linear layers: about 2x faster on CPU, 0.8 % of frame verdicts flip at
the `balanced` threshold (500-frame dev benchmark, [`reports/quantization_benchmark.json`](../reports/quantization_benchmark.json)).
**Recommendation: FP16** by default, INT8 for CPU-bound or edge deployments after checking on your own data.

## 7. Quality gate (recommended, in the SDK)

The model was not trained to judge bad captures; scoring tiny, blurred or badly lit faces raises both error
rates. Defaults (also in `fas.spec.quality_gate`): min face side 64 px · Laplacian variance ≥ 15 on a
128×128 gray face · mean luminance 25–240 · roll ≤ 35° · yaw ratio ≤ 0.65 (nose offset / eye distance from
YuNet landmarks) · reject when a second face ≥ 25 % of the main face's area is present.

Every reason with a real or labelled-synthetic example and its retry message:
[`assets/quality_gate.png`](assets/quality_gate.png). **Roll caveat:** YuNet's landmarks do not follow strong
in-plane rotation (a face rotated 40–70° is reported at 0–26° roll), so `excessive_roll` rarely fires. Do not
rely on it to reject rotated frames; if your capture UI allows rotation, check device orientation in the app.

## 8. Limitations & known weaknesses

- **Domain shift (most important).** On consumer webcams / low-end phone front cameras the model never saw
  (`uq_webcam`, `uq_ondevice`), ranking still works better than the baseline but the frozen thresholds
  reject **~63 % of genuine users**. Thresholds are not portable across capture domains; recalibrate (§9).
- **3D masks** remain the weakest attack (frame APCER 21 %, video 9 %). Mask data came from few subjects and sessions.
- **`attack_probs` is auxiliary.** The attack-type head never predicts `paper_mask` (recall 0 %) even though
  the liveness score catches paper masks. Use it for analytics/routing, not decisions.
- **Passive, single-modality RGB.** No depth/IR, no challenge-response. Not designed against digital
  injection (virtual cameras, deepfake streams fed into the app): combine with device attestation and
  injection detection on the capture side.
- **Silicone masks** were tested on one dataset only (119 frames, `uq_webcam`): 39 % missed at the balanced
  threshold. Typical misses: [`assets/failure_cases.png`](assets/failure_cases.png).
- **Not tested against** makeup/partial attacks, adversarial patches, or
  extreme capture conditions (IR-only, heavy motion blur) beyond what the quality gate rejects.
- **Dataset mix.** `nuaa` and `celeba` dominate the test frame counts; per-dataset and video numbers are more
  representative of a phone eKYC flow than the overall averages. Small datasets have wide confidence intervals.
- **No demographic analysis** has been performed; fairness across skin tone, age and gender is unverified.

## 9. Deployment checklist

1. Use full-resolution camera frames, YuNet boxes, and the reference crops (§3). Verify crops if you ported them.
2. Prefer `predict_frames` with ~8 frames spread over 1–2 s: it is more stable than a single frame.
3. Start in **shadow mode**: log `spoof_prob`, `reasons` and outcomes without blocking.
4. Collect ≥ 300 genuine sessions from your real devices/app, plus the attacks you care about (screen replay
   from common phones, prints of user photos, masks if relevant), and refit the thresholds
   (`scripts/calibrate_ensemble.py`, or pick the score quantile that gives your target BPCER/APCER).
5. Treat `UNCERTAIN` as "retry" (max 2–3 attempts) and route repeated `UNCERTAIN`/`SPOOF` to manual review.
6. Monitor the genuine rejection rate and the score distribution per device model after launch.

## 10. Files, integrity & versioning

| File | SHA-256 |
|---|---|
| `fas_hybrid.onnx` | `ef1382235355936fc741b0202765610e52be72bbf1826794ade03398f0f8abff` |
| `fas_hybrid_fp16.onnx` | `2efc1cb286738680ce6c50f59c849d1f435b1fce980d651c55934da867adaa48` |
| `fas_hybrid_int8.onnx` | `0f4aaaf7930f6772cb1a1a92fa83d9da52dc9455c39fbf1eb5f44bebea8fdfa1` |

`scripts/download_models.py --fused` checks these digests. ONNX metadata keys: `fas.version`, `fas.precision`,
`fas.spec`. The I/O contract (input names, dtypes, crop recipe, output names/order) is stable within a major
version; thresholds/calibration may change in minor versions and are always read from `fas.spec`.
Rebuild from the split models with `uv run python scripts/export_fused_onnx.py` (deterministic, same digests).

## 11. Licensing & data provenance

The weights derive from third-party components and datasets, each with its own terms: MiniFASNet V1SE
(Silent-Face-Anti-Spoofing, Apache-2.0, see `models/LICENSE_Silent-Face-Anti-Spoofing`), DINOv2 (Apache-2.0),
ConvNeXt ImageNet weights via timm, YuNet (OpenCV Zoo), and training data that includes academic
anti-spoofing datasets (e.g. CelebA-Spoof, CASIA-FASD, LCC-FASD, NUAA), several of which are licensed for
**non-commercial research only**. **Commercial distribution of these weights requires checking every dataset
and weight licence** (or retraining on commercially licensed / own data) before sale.
