# FAS Service — Calibrated Hybrid Face Anti-Spoofing (Presentation Attack Detection)

A modular, production-hardened **Face Anti-Spoofing (PAD)** engine and FastAPI microservice built around **ISO/IEC 30107-3** metrics (`APCER`, `BPCER`, `ACER`, `EER`). Designed for eKYC pipelines to validate physical liveness (*bona fide* vs. presentation attacks) before downstream 1:1 Face Verification.

It combines three complementary model families and spatial scales (**ConvNeXt-Tiny @ 1.5x** + **DINOv2-Small @ 2.5x** + **MiniFASNet V1SE @ 4.0x**) into a single Platt-calibrated, logit-stacked ONNX ensemble—eliminating PyTorch/GPU runtime dependencies while cutting **Paper Mask** bypasses from **79.5% → 2.9% (2.0% video)** zero-shot and **3D Mask / Mannequin** bypasses from **60.2% → 18.8% (8.9% video)**.

---

## Plug & Play: One ONNX File

The whole calibrated ensemble ships as **one self-contained ONNX file**: three backbones, input normalisation, Platt calibration, logit stacking and the attack-type head, with thresholds embedded in its metadata. Feed three `uint8` RGB face crops, get `spoof_prob`.

| File | Size | CPU latency (graph, B=1) | Test AUC / EER (frame) | Use when |
| :--- | :---: | :---: | :---: | :--- |
| `fas_hybrid_fp16.onnx` **(recommended)** | 101 MB | 102 ms | 0.9723 / 7.8 % | Default: same accuracy as FP32, half the size |
| `fas_hybrid_int8.onnx` | 59 MB | 51 ms | dev ΔAUC −0.001 | CPU-bound / edge, after checking on your data |
| `fas_hybrid.onnx` (FP32) | 200 MB | 107 ms | 0.9723 / 7.8 % | Reference |

```bash
uv run python scripts/download_models.py --fused --precision fp16   # fas_hybrid_fp16.onnx + YuNet detector
```

```python
from fas_hybrid import FASHybrid            # sdk/python/fas_hybrid.py: one file, numpy + opencv + onnxruntime
fas = FASHybrid("models/fas_hybrid_fp16.onnx", "models/face_detection_yunet_2023mar.onnx", mode="balanced")
r = fas.predict(frame_bgr)                   # {"verdict": "LIVE" | "SPOOF" | "UNCERTAIN", "spoof_prob": ..., "reasons": [...], ...}
v = fas.predict_frames(frames_bgr)           # 2–16 frames of one subject, video thresholds
```

| Input | Shape / dtype | How to make it (from the full camera frame + YuNet face box) |
| :--- | :--- | :--- |
| `crop_s15` | `[N,224,224,3]` uint8 RGB | square crop, 1.5 × max(w,h), face-centred, black padding |
| `crop_s25` | `[N,224,224,3]` uint8 RGB | square crop, 2.5 × max(w,h), face-centred, black padding |
| `crop_s40` | `[N,80,80,3]` uint8 RGB | 4.0 × box, shifted to stay inside the image (Silent-Face), resized to 80×80 |

| Output | Shape | Meaning |
| :--- | :--- | :--- |
| `spoof_prob` | `[N]` | calibrated p(spoof); `≥ thr+0.08` SPOOF, `≤ thr−0.08` LIVE, else UNCERTAIN (`balanced` thr: 0.3921 frame, 0.2756 video) |
| `spoof_logit` | `[N]` | logit of `spoof_prob` |
| `model_logits` | `[N,3]` | calibrated per-model logits (ConvNeXt, DINOv2, MiniFASNet) |
| `attack_probs` | `[N,6]` | live / replay / print / print_cut / paper_mask / mask3d (auxiliary only) |

**Full integration spec, exact crop formulas, result schema, operating modes, performance tables and limitations: [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md).** The single file is numerically identical to the evaluated pipeline (max |Δp| ≤ 1.1e-7, 0 verdict changes on 127 dev images for all three precisions; [`reports/fused_parity.json`](reports/fused_parity.json), `scripts/verify_fused_parity.py`).

---

## Why `fas-service`? Key Advantages

| Capability | What Was Built & Why It Matters |
| :--- | :--- |
| **Multi-Architecture, Multi-Scale Hybrid (`hybrid_ens`)** | Fuses local micro-texture (**ConvNeXt-Tiny**, 1.5× face), cross-domain 3D geometry (**DINOv2-Small**, 2.5× face, LoRA merged cleanly into standard `Linear` layers), and ultra-wide context (**MiniFASNet V1SE**, 4.0× face) to catch screen bezels, print grain, paper cutouts, and 3D masks simultaneously. |
| **Zero-Shot Mask & Hard-Attack Resilience** | Trained with **multi-task supervision** (Focal Label-Smoothed BCE + 6-class attack head + **DeepPixBiS-style patch map supervision**) and **domain generalization** (**SSDG-SupCon** + same-class **MixStyle** + FAS camera/lens/glare/noise augmentations) across **12 subject-disjoint datasets** (64,617 face frames, zero group leakage). |
| **Dev-Only Platt Calibration & Logit-Space Stacking** | Replaces naive probability averaging over wildly mis-scaled models (`V1SE` EER threshold `0.074` vs. `MN3` `0.952`) with per-model Platt temperature/bias calibration and L2-regularized logit stacking (`sigmoid(Σ wᵢ·cal_logitᵢ + b)`) fit strictly on group-balanced `dev`. |
| **Separate Frame & Video Operating Points** | Ships monotonically ordered operating modes (`strict_security ≤ balanced ≤ ekyc_convenience`) with distinct calibrated thresholds for single frames (`operating_points`: `0.3506 / 0.3921 / 0.4245`) and multi-frame video pooling (`video_operating_points`: `0.2407 / 0.2756 / 0.3203`). |
| **Zero Train/Serve Skew & Dynamic-Batch ONNX** | Both training prep and inference share the identical affine `context_crop()` implementation. Dynamic-batch ONNX export achieves **`< 2.9e-5` PyTorch↔ORT parity** and processes an **8-frame video burst in ~448 ms (~56 ms/frame)** on CPU (~3× faster per frame than single-shot inference). |
| **Fail-Closed Reliability & Face Quality Gate** | Built-in quality screening (min face size, Laplacian sharpness, brightness bounds, landmark roll/yaw, multi-face rejection) routes poor captures to `UNCERTAIN` with actionable `quality.reasons`. Strict ensemble enforcement (`require_all_models: true`) fails closed with HTTP `503` instead of serving uncalibrated partial scores. |
| **Hardened API & Dual Integration** | Import `FASPipeline` in-process with zero HTTP latency, or run the FastAPI microservice with thread-safe YuNet locking, bounded-RAM reservoir video decoding, pixel/upload caps (`413`/`400`), optional `X-API-Key` auth, sanitized `/config`, real `/health`, and `FAS_*` env overrides. |

---

## System Architecture

```mermaid
flowchart LR
    IN["Input Image / Video Frames"] --> DET["Thread-Safe YuNet Face Detector"]
    DET -->|"No Face"| ERR["ValueError / HTTP 422"]
    DET -->|"Face + 5 Landmarks"| QG["Face Quality Gate (Size, Blur, Exposure, Roll/Yaw, Multi-Face)"]
    QG -->|"Failed"| UNC["UNCERTAIN + quality.reasons"]
    QG -->|"Passed"| CROP["Unified context_crop + MiniFAS Scale"]
    CROP --> M1["ConvNeXt-Tiny 1.5x (224px ONNX)"]
    CROP --> M2["DINOv2-Small 2.5x (224px ONNX)"]
    CROP --> M3["MiniFASNet V1SE 4.0x (80px ONNX)"]
    M1 -->|"Calibrated Logit + Attack Probs"| STACK["Logit-Space Stacker (sigmoid)"]
    M2 -->|"Calibrated Logit + Attack Probs"| STACK
    M3 -->|"Calibrated Logit"| STACK
    STACK -->|"Single Image: operating_points"| DEC["Tri-Verdict Engine: LIVE / UNCERTAIN / SPOOF"]
    STACK -->|"Multi-Frame: trimmed_mean + video_operating_points"| DEC
```

---

## Benchmark Results: Before vs. After Optimization

All parameters, Platt calibration constants, stacking weights, candidate selection (`hybrid_ens`), and operating thresholds were frozen strictly from `dev` (5 balanced domain groups, 6,390 frames) and evaluated **once** on the untouched `test` split (**16,914 face-detected frames** across 12 datasets, with `uq_webcam`, `uq_ondevice`, and `nuaa` held out 100% unseen).

![Legacy Baseline vs hybrid_ens Benchmark](reports/figures/optimized_comparison.png)

### Overall & Cross-Domain Discrimination (Untouched Test)

| Evaluation Subset | Legacy Baseline (`AUC / EER`) | `hybrid_ens` (`AUC / EER`) | Delta |
| :--- | :---: | :---: | :---: |
| **Overall — Frame** (`16,914` frames) | `0.9265 / 15.63%` | **`0.9723 / 7.76%`** | `+0.0458 AUC` / `-7.87 pp EER` |
| **Overall — `vid` Trimmed-Mean** (`5,891` groups) | `0.8879 / 19.76%` | **`0.9716 / 9.90%`** | `+0.0837 AUC` / `-9.86 pp EER` |
| **Seen Domains — Frame** | `0.9049 / 20.12%` | **`0.9806 / 8.20%`** | `+0.0757 AUC` / `-11.92 pp EER` |
| **Unseen (`uq_ondevice` + `uq_webcam`) — Frame** | `0.6817 / 40.79%` | **`0.7726 / 33.69%`** | `+0.0909 AUC` / `-7.10 pp EER` |
| **Unseen (`uq_ondevice` + `uq_webcam`) — Video** | `0.6889 / 40.00%` | **`0.7872 / 34.72%`** | `+0.0983 AUC` / `-5.28 pp EER` |
| **Unseen + `nuaa` — Frame** | `0.9189 / 14.18%` | **`0.9893 / 3.58%`** | `+0.0704 AUC` / `-10.60 pp EER` |
| **True Multi-Frame Video Only** (`630` `vid`s with ≥2 frames) | `0.9086 / 17.30%` | **`0.9885 / 5.73%`** | `+0.0799 AUC` / `-11.57 pp EER` |

> **Grouping transparency**: `celeba` and `secondlife` have strictly 1 frame per `vid`, mixed datasets (`axon_fas`, `casia`, `udp`, `uq_pair`, `uq_webcam`) contain both multi-frame videos and single-frame images, and sequence sets (`lcc`, `nuaa`, `uq_display`, `axon_cut`, `uq_ondevice`) always have ≥2 frames per `vid`. The **`true_video_only_test`** row isolates genuine multi-frame videos (`630` of `5,891` test `vid`s; at the frozen video `balanced` threshold `0.2756`, APCER is **1.5%** and BPCER is **14.1%**). Full per-dataset tables and Failure-to-Acquire (FTA = `0.65%` overall test) breakdowns live in [`reports/optimized_results.md`](reports/optimized_results.md).

### Per-Attack Resilience (APCER — Attack Acceptance Rate, Lower Is Better)

![Presentation Attack Vulnerability Reduction](reports/figures/optimized_attack_apcer.png)

| Attack Species | Test Samples (`n` frames) | Legacy Frame @ Test EER | `hybrid_ens` Frame @ Test EER | `hybrid_ens` Video @ `balanced` (`0.2756`) |
| :--- | :---: | :---: | :---: | :---: |
| **Paper Mask** *(zero-shot)* | `585` | `79.5%` | **`2.9%`** `[1.8–4.6]` | **`2.0%`** `[0.4–10.5]` |
| **3D Mask / Mannequin** | `266` | `60.2%` | **`18.8%`** `[14.6–23.9]` | **`8.9%`** `[5.4–14.4]` |
| **Print Cutout** | `716` | `15.2%` | **`3.2%`** `[2.1–4.8]` | **`1.9%`** `[0.5–6.7]` |
| **Screen Replay** | `1,048` | `5.7%` | **`1.8%`** `[1.2–2.8]` | **`3.6%`** `[1.8–7.3]` |
| **Printed Photo** | `2,591` | `2.4%` | **`0.0%`** `[0.0–0.1]` | **`0.0%`** `[0.0–2.1]` |

*(Brackets show 95% Wilson confidence intervals from [`reports/optimized_eval.json`](reports/optimized_eval.json).)*

### Calibrated Operating Modes & CPU Latency

| Operating Mode | Frame Threshold (`check()`) | Video Threshold (`check_frames()`) | Uncertain Margin | Behavior |
| :--- | :---: | :---: | :---: | :--- |
| **`strict_security`** | `0.3506` | `0.2407` | `±0.08` | Targets `APCER ≤ 5%` on dev (lowest spoof bypass) |
| **`balanced`** *(default)* | `0.3921` | `0.2756` | `±0.08` | Dev EER operating point |
| **`ekyc_convenience`** | `0.4245` | `0.3203` | `±0.08` | Targets `BPCER ≤ 5%` on dev (lowest genuine friction) |

- **Measured CPU Latency (ONNX Runtime, 336×336 image)**:
  - Single-frame `check()`: **~170 ms** median (`162–202 ms`).
  - 8-frame `check_frames()`: **~448 ms** median (**~56 ms/frame**, ~3× faster per frame via batched `TimmONNX` execution).

---

## Visual Diagnostics & Real Inference Showcase

Unlike black-box liveness scripts that emit only a raw probability, `fas-service` exposes full geometric, quality, per-model, and attack-class telemetry at every stage of the pipeline.

### 1. Verbose Pipeline Anatomy (Landmarks, Multi-Scale Crops & Calibration)

![Verbose Pipeline Anatomy](reports/figures/visual_pipeline_anatomy.png)

Each image goes through four transparent, inspectable stages (reproducible via `uv run python scripts/generate_visual_showcase.py`):

1. **5-Point Landmark & Quality Telemetry**: YuNet extracts the face box plus 5 facial landmarks (`right eye`, `left eye`, `nose`, `right mouth`, `left mouth`) used to compute in-plane **roll** (`roll_deg`) and horizontal **yaw** (`yaw_ratio`), alongside minimum face side, Laplacian blur sharpness, grayscale brightness, and `n_faces` count.
2. **Concentric Multi-Scale Spatial Context**: Instead of relying on a single crop scale, `hybrid_ens` inspects **`1.5x`** (micro-texture on facial skin), **`2.5x`** (head contour & mask boundaries), and **`4.0x`** (screen bezels & paper edges).
3. **Zero-Skew Cropping**: `ConvNeXt-Tiny` and `DINOv2-Small` receive `224×224` RGB crops via unified `context_crop()`, while `MiniFASNet V1SE` uses its native `80×80` BGR crop.
4. **Calibrated Logit-Stacking & Attack Telemetry**: Look at Row 2 (`3D Mask Attack`): `MiniFASNet V1SE` alone (`p=0.106`) and the legacy baseline (`p=0.010`) are completely fooled, whereas `ConvNeXt 1.5x` (`0.961`) and `DINOv2 2.5x` (`0.989`) flag the mask decisively—raising `hybrid_ens` to **`p=0.963` (`SPOOF`)** while the auxiliary head identifies **`mask3d: 92.2%`**.

### 2. Real Untouched Test Gallery: Legacy Baseline vs. `hybrid_ens` + Quality Gate

![Real Inference Comparison: Legacy vs hybrid_ens](reports/figures/visual_before_after_cases.png)

- **Case 1 (Bona Fide Live)**: Legacy stalls in `UNCERTAIN` (`p=0.181`, false retry); `hybrid_ens` passes cleanly as **`LIVE`** (`p=0.031`, `live: 96%`).
- **Case 2 (Zero-Shot Paper Mask on Unseen Mobile)**: Legacy accepts as `LIVE` (`p=0.131`); `hybrid_ens` catches it (**`SPOOF`, `p=0.930`**) despite zero paper-mask samples in training.
- **Cases 3 & 4 (3D Mask & Mannequin)**: Legacy fails completely (`p=0.010` / `0.002` → `LIVE`); `hybrid_ens` catches both at **`p=0.963`** and **`p=0.982`** (`mask3d` top class `92%` / `87%`).
- **Case 5 (Print Cutout)**: Legacy misses as `UNCERTAIN` (`p=0.185`); `hybrid_ens` rejects at **`p=0.996`** (`print_cut: 87%`).
- **Case 6 (Multi-Face Attack)**: Legacy scores only the largest face box and ignores the second face; `fas-service` detects `n_faces=2` and blocks via **Quality Gate** (`UNCERTAIN`, `reasons=['multi_face']`).

---

## Comparison With Other FAS Approaches & Baselines

| Dimension | Silent-Face (`MiniFASNet V1SE/V2`) | OpenVINO `anti-spoof-mn3` | Legacy Uncalibrated Ensemble | Typical Single-Backbone ViT / DINOv2 | **`fas-service` (`hybrid_ens`, Ours)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Architecture & Scale** | Single CNN family (`2.7x` / `4.0x` @ 80px) | Single MobileNetV3 (`1.0x` @ 128px) | Raw probability avg (`V2 + V1SE + MN3`) | Single ViT/DINOv2 @ 1 scale | **3-family multi-scale** (`ConvNeXt 1.5x` + `DINOv2 2.5x` + `V1SE 4.0x`) |
| **Paper Mask APCER** *(test @ EER)* | `86.7%–87.2%` *(old)* | `54.5%` *(old)* | `79.5%` | Often fails bezel/print edges | **`2.9%` frame / `2.0%` video** *(zero-shot)* |
| **3D / Mannequin APCER** *(test @ EER)* | `61.3%–80.7%` *(old)* | `56.3%` *(old)* | `60.2%` | Strong geometry, weaker fine print/moiré | **`18.8%` frame / `8.9%` video** |
| **Unseen Mobile/Webcam AUC** | `~0.66–0.70` | `~0.60–0.65` | `0.6817` | Variable without DG losses | **`0.7726` frame / `0.7872` video** |
| **Calibration & Thresholding** | Uncalibrated softmax (`EER thr 0.074`) | Uncalibrated (`EER thr 0.952`) | Uncalibrated weighted sum | Raw sigmoid (`0.5` cutoff) | **Dev Platt + L2 logit stacking**; separate frame & video modes |
| **Train / Serve Crop Parity** | Original repo shift-crop | Original repo crop | Mismatched across models | Often mismatched during export | **Unified `context_crop()`** (`< 2.9e-5` ORT parity) |
| **Landmarks & Quality Gate** | None | None | None | Rarely integrated | **Built-in 5-pt roll/yaw, blur, brightness, size & multi-face gate** |
| **Video / Temporal Defense** | Single frame only | Single frame only | Single frame only | Usually single frame | **Batched `trimmed_mean` pooling + motion/frame-diff stats** |
| **Production Fail-Closed API** | Research script only | Model weights only | Partial-model fallback (`fake SPOOF`) | PyTorch GPU required | **CPU ONNX (~56 ms/fr batched), HTTP 503 fail-closed, `X-API-Key`, pixel/RAM caps** |

---

## Honest Production Readiness & Deployment Guidance

`fas-service` is ready for **staging, shadow-mode rollout, and pilot eKYC deployments**, with three essential operational caveats before hard-blocking live financial traffic:

1. **Recalibrate Thresholds on Target Devices**: On completely unseen webcam and low-end mobile front cameras (`uq_webcam` + `uq_ondevice`), AUC/EER improved substantially (`0.6817 → 0.7726`), but frozen thresholds derived from public `dev` sets still produce high genuine rejection (**BPCER ~63.7%** at `0.3921`). Before going live in hard-block mode, collect ~100–300 genuine captures from your target mobile app/devices in shadow mode and re-fit `operating_points` / `video_operating_points` with `scripts/calibrate_ensemble.py`.
2. **Pair with Client-Side Capture Integrity for Digital Injection**: Server-side RGB PAD models mitigate physical presentation attacks (prints, screens, cutouts, paper/3D masks), not virtual cameras, video stream injection, or real-time deepfakes. Combine with mobile SDK camera integrity checks and optionally enable `ensemble.min_temporal_diff` (e.g., `1.0`) to flag static/identical frame injection (`static_frames_suspected`).
3. **Diagnostic Role of `attack_probs`**: The auxiliary 6-class attack head (`live`, `replay`, `print`, `print_cut`, `paper_mask`, `mask3d`) provides helpful telemetry (`71.0–72.5%` 6-class accuracy), but its `paper_mask` class recall is `0%`—always rely on the calibrated `liveness` logit (`verdict` / `spoof_probability`) for decisions.
4. **Hardening Checklist at Deploy Time**: Set `FAS_API__API_KEY`, restrict `cors_origins` (avoid `"*"` with credentials), set `api.expose_config: false`, and place behind HTTPS + rate limiting.

---

## Quickstart

### 1. Install Dependencies & Fetch Fine-Tuned Weights

Lightweight baselines (`face_detection_yunet_2023mar.onnx`, `MiniFASNetV1SE`, `MiniFASNetV2`, `anti-spoof-mn3`) are included in `models/`. The two fine-tuned ensemble models are distributed via **GitHub Releases (`v1.0.0`)** with SHA-256 verification in **FP32** (`111.40 MB` + `86.66 MB`), **FP16** (`55.87 MB` + `43.54 MB`), and **INT8** (`33.99 MB` + `23.24 MB`) precisions:

```bash
git clone https://github.com/szyxxx/fas-service.git
cd fas-service

# Install Python 3.12 environment with uv
uv sync

# Download and verify fine-tuned ONNX models from Release v1.0.0
# (Uses authenticated `gh` CLI automatically for private repos, or GITHUB_TOKEN env var)
uv run python scripts/download_models.py                 # default FP32 (198.06 MB)
uv run python scripts/download_models.py --precision fp16  # 50% smaller (99.41 MB), lossless accuracy
uv run python scripts/download_models.py --precision int8  # 71% smaller (57.23 MB), ~2x faster CPU
uv run python scripts/download_models.py --precision all   # fetch & verify all 6 ONNX variants
uv run python scripts/download_models.py --fused --precision all  # single-file fas_hybrid{,_fp16,_int8}.onnx

# Run full automated test suite (61 tests: pipeline, quality gate, video, API, auth, config, quantized + single-file ONNX)
uv run pytest tests/ -v
```

### Model Precision Variants (FP32 / FP16 / INT8)

Measured on a **500-frame stratified `dev` benchmark** (`100` frames/group across `celeba`, `casia`, `lcc`, `secondlife`, and `ponsel`, `seed=42`, ONNX Runtime `CPUExecutionProvider`; see [reports/quantization_benchmark.json](reports/quantization_benchmark.json)):

| Precision | ConvNeXt / DINOv2 / Total | CPU Latency B=1 (`ms`) | CPU Latency B=8 (`ms/img`) | `hybrid_ens` Dev AUC (`ΔAUC`) | Dev EER | `mean\|Δp\|` | Flip `@0.3921` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **FP32** (default) | `111.40` + `86.66` = **`198.06 MB`** | `76.4` + `68.8` | `51.6` + `66.2` | `0.9865` (`+0.0000`) | `4.40%` | `0.0000` | `0.0%` |
| **FP16** (balanced) | `55.87` + `43.54` = **`99.41 MB`** (`-49.8%`) | `72.5` + `67.6` | `49.3` + `65.2` | `0.9865` (`+0.0000`) | `4.40%` | `0.00005` | `0.0%` |
| **INT8** (CPU / compact) | `33.99` + `23.24` = **`57.23 MB`** (`-71.1%`) | `46.9` + `31.0` | `29.6` + `30.4` | `0.9854` (`-0.0011`) | `4.80%` | `0.0081` | `0.8%` |

- **How quantization is built**: FP16 stores `>=2D` weight tensors in IEEE FP16 with prepended `Cast->FP32` nodes so every CPU/GPU ONNX Runtime execution provider runs cleanly with zero verdict flips. INT8 applies ONNX Runtime per-channel dynamic `QInt8` quantization to `MatMul` and `Gemm` layers, deliberately skipping depthwise/stem `ConvInteger` kernels that degrade CPU latency.
- **Drop-in `config.yaml` swap**: Existing Platt calibration (`temperature`, `bias`) and stacking weights remain compatible without recalibration—simply point `path:` to `_fp16.onnx` or `_int8.onnx`:

```yaml
pad_models:
  - name: fas_convnext_tiny_s15
    path: "models/fas_convnext_tiny_s15_fp16.onnx"   # or _int8.onnx
    # ...keep temperature / bias / weight unchanged
  - name: fas_dinov2_s_s25
    path: "models/fas_dinov2_s_s25_fp16.onnx"        # or _int8.onnx
    # ...
```

To regenerate all three precision variants locally from checkpoints:

```bash
uv run python scripts/export_onnx.py reports/runs/fas_convnext_tiny_s15/best.pt models/fas_convnext_tiny_s15.onnx --precision all
uv run python scripts/export_onnx.py reports/runs/fas_dinov2_s_s25/best.pt models/fas_dinov2_s_s25.onnx --precision all
uv run python scripts/export_fused_onnx.py   # fuse split models + config.yaml calibration -> models/fas_hybrid{,_fp16,_int8}.onnx
```

### 2. Start the REST API Microservice

```bash
uv run fas-service
# Listening on http://0.0.0.0:8000 (Swagger UI at /docs)
```

---

## Integration Guide

### Option 0: Single-File Model + `sdk/python/fas_hybrid.py` (Plug & Play)

See [Plug & Play: One ONNX File](#plug--play-one-onnx-file) and [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md). Copy one Python file (or port its ~80 lines of crop/quality/threshold logic) into your service; no `fas_service` package, PyTorch or config file needed.

### Option 1: In-Process Python SDK (Full Service Package)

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

### Option 2: FastAPI Microservice Endpoints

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

---

## Reproducible Training, Export & Calibration Pipeline

All training, ONNX export, and dev-only calibration scripts live in [`scripts/`](scripts/):

```bash
# 1. Prepare context crops (3.0x unified context_crop @ 336px) and per-dataset manifests
uv run python scripts/prep_data.py lcc axon_fas secondlife nuaa celeba

# 2. Build subject-disjoint train/dev/test index with automated leakage assertion
uv run python scripts/build_index.py

# 3. Train local-texture CNN + cross-domain ViT (requires CUDA GPU)
uv run python scripts/train.py \
  --name fas_convnext_tiny_s15 --arch convnext_tiny.in12k_ft_in1k \
  --scale 1.5 --res 224 --epochs 8 --epoch-size 24000 --bs 64 \
  --lr 1.5e-4 --wd 0.05 --mixstyle-p 0.5 --seed 42

uv run python scripts/train.py \
  --name fas_dinov2_s_s25 --arch vit_small_patch14_dinov2.lvd142m \
  --scale 2.5 --res 224 --epochs 8 --epoch-size 20000 --bs 48 \
  --lr 1.5e-4 --wd 0.05 --lora-rank 8 --unfreeze-last-blocks 4 --seed 42

# 4. Merge LoRA weights and export dynamic-batch ONNX (verifies <1e-3 PyTorch vs ORT parity)
uv run python scripts/export_onnx.py reports/runs/fas_convnext_tiny_s15/best.pt models/fas_convnext_tiny_s15.onnx
uv run python scripts/export_onnx.py reports/runs/fas_dinov2_s_s25/best.pt models/fas_dinov2_s_s25.onnx

# 5. Fit dev-only Platt calibration, logit stacker & operating points, then evaluate test once
uv run python scripts/calibrate_ensemble.py --rescore
```

---

## Repository Structure

```text
fas-service/
├── config.yaml                          # Active production configuration (hybrid_ens)
├── pyproject.toml                       # Package & dependency definitions (uv)
├── models/
│   ├── face_detection_yunet_2023mar.onnx
│   ├── 4_0_0_80x80_MiniFASNetV1SE.onnx
│   ├── 2.7_80x80_MiniFASNetV2.onnx
│   ├── anti-spoof-mn3.onnx
│   └── LICENSE_Silent-Face-Anti-Spoofing
├── src/fas_service/
│   ├── __init__.py                      # Public SDK exports
│   ├── api.py                           # Hardened FastAPI microservice
│   ├── config.py                        # Pydantic Settings (env > YAML > defaults)
│   ├── face.py                          # Thread-safe YuNet wrapper, context_crop, quality gate
│   ├── metrics.py                       # ISO/IEC 30107-3 metrics & Wilson CI
│   ├── pad_models.py                    # TimmONNX (dynamic batch), MiniFASNet, AntiSpoofMN3
│   ├── pipeline.py                      # FASPipeline orchestration, logit stacking, video pooling
│   └── schemas.py                       # Request/response & quality schemas
├── sdk/python/fas_hybrid.py             # Standalone reference integration for the single-file model
├── scripts/
│   ├── download_models.py               # Fetches & SHA-256 verifies Release v1.0.0 ONNX weights (FP32/FP16/INT8, split or --fused)
│   ├── export_fused_onnx.py             # Fuses hybrid_ens + calibration into one ONNX (fas_hybrid*.onnx)
│   ├── verify_fused_parity.py           # Single-file model + SDK vs FASPipeline on dev images -> reports/fused_parity.json
│   ├── prep_data.py                     # Unified dataset preprocessor & face crop cache
│   ├── build_index.py                   # Leak-free subject-disjoint split builder
│   ├── train.py                         # Multi-task + Patch + SSDG-SupCon + MixStyle/LoRA trainer
│   ├── export_onnx.py                   # LoRA merge + dynamic-batch ONNX exporter (FP32/FP16/INT8) & parity verifier
│   ├── calibrate_ensemble.py            # Dev-only Platt + logit stacker + untouched test evaluator
│   ├── generate_readme_charts.py        # Benchmark figure generator
│   └── generate_visual_showcase.py      # Landmark, multi-scale & Before/After showcase generator
├── tests/                               # 61 automated unit & integration tests
│   ├── conftest.py
│   ├── test_pipeline.py
│   ├── test_fused.py                    # Single-file model contract + parity with FASPipeline
│   └── test_api.py
├── docs/
│   ├── MODEL_CARD.md                    # Integration spec (I/O, crops, thresholds), performance, limitations
│   └── ...                              # SRS (IEEE 830), PRD, and architecture reports
└── reports/
    ├── optimized_results.md             # Full Before-vs-After benchmark report
    ├── calibration.json                 # Fitted Platt parameters, weights & operating points
    ├── optimized_eval.json              # Detailed JSON evaluation across all subsets & attacks
    ├── quantization_benchmark.json      # 500-frame dev FP32 vs FP16 vs INT8 size, latency & accuracy benchmark
    ├── fused_parity.json                # Single-file model vs split pipeline parity (all precisions)
    ├── baseline_* / ensemble_search.json
    └── figures/                         # Benchmark & architecture visuals
```
