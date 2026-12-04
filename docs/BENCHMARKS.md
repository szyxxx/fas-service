# Benchmarks & Visual Evidence

Detailed evaluation of `hybrid_ens` (the model inside `fas_hybrid*.onnx`). Integration spec and the short
performance summary: [MODEL_CARD.md](MODEL_CARD.md). Raw numbers: [`reports/optimized_results.md`](../reports/optimized_results.md).

## Before vs. After Optimization (Untouched Test)

All parameters, Platt calibration constants, stacking weights, candidate selection (`hybrid_ens`), and operating thresholds were frozen strictly from `dev` (5 balanced domain groups, 6,390 frames) and evaluated **once** on the untouched `test` split (**16,914 face-detected frames** across 12 datasets, with `uq_webcam`, `uq_ondevice`, and `nuaa` held out 100% unseen).

![Legacy Baseline vs hybrid_ens Benchmark](../reports/figures/optimized_comparison.png)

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

> **Grouping transparency**: `celeba` and `secondlife` have strictly 1 frame per `vid`, mixed datasets (`axon_fas`, `casia`, `udp`, `uq_pair`, `uq_webcam`) contain both multi-frame videos and single-frame images, and sequence sets (`lcc`, `nuaa`, `uq_display`, `axon_cut`, `uq_ondevice`) always have ≥2 frames per `vid`. The **`true_video_only_test`** row isolates genuine multi-frame videos (`630` of `5,891` test `vid`s; at the frozen video `balanced` threshold `0.2756`, APCER is **1.5%** and BPCER is **14.1%**). Full per-dataset tables and Failure-to-Acquire (FTA = `0.65%` overall test) breakdowns live in [`reports/optimized_results.md`](../reports/optimized_results.md).

### Per-Attack Resilience (APCER — Attack Acceptance Rate, Lower Is Better)

![Presentation Attack Vulnerability Reduction](../reports/figures/optimized_attack_apcer.png)

| Attack Species | Test Samples (`n` frames) | Legacy Frame @ Test EER | `hybrid_ens` Frame @ Test EER | `hybrid_ens` Video @ `balanced` (`0.2756`) |
| :--- | :---: | :---: | :---: | :---: |
| **Paper Mask** *(zero-shot)* | `585` | `79.5%` | **`2.9%`** `[1.8–4.6]` | **`2.0%`** `[0.4–10.5]` |
| **3D Mask / Mannequin** | `266` | `60.2%` | **`18.8%`** `[14.6–23.9]` | **`8.9%`** `[5.4–14.4]` |
| **Print Cutout** | `716` | `15.2%` | **`3.2%`** `[2.1–4.8]` | **`1.9%`** `[0.5–6.7]` |
| **Screen Replay** | `1,048` | `5.7%` | **`1.8%`** `[1.2–2.8]` | **`3.6%`** `[1.8–7.3]` |
| **Printed Photo** | `2,591` | `2.4%` | **`0.0%`** `[0.0–0.1]` | **`0.0%`** `[0.0–2.1]` |

*(Brackets show 95% Wilson confidence intervals from [`reports/optimized_eval.json`](../reports/optimized_eval.json).)*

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

![Verbose Pipeline Anatomy](../reports/figures/visual_pipeline_anatomy.png)

Each image goes through four transparent, inspectable stages (reproducible via `uv run python scripts/generate_visual_showcase.py`):

1. **5-Point Landmark & Quality Telemetry**: YuNet extracts the face box plus 5 facial landmarks (`right eye`, `left eye`, `nose`, `right mouth`, `left mouth`) used to compute in-plane **roll** (`roll_deg`) and horizontal **yaw** (`yaw_ratio`), alongside minimum face side, Laplacian blur sharpness, grayscale brightness, and `n_faces` count.
2. **Concentric Multi-Scale Spatial Context**: Instead of relying on a single crop scale, `hybrid_ens` inspects **`1.5x`** (micro-texture on facial skin), **`2.5x`** (head contour & mask boundaries), and **`4.0x`** (screen bezels & paper edges).
3. **Zero-Skew Cropping**: `ConvNeXt-Tiny` and `DINOv2-Small` receive `224×224` RGB crops via unified `context_crop()`, while `MiniFASNet V1SE` uses its native `80×80` BGR crop.
4. **Calibrated Logit-Stacking & Attack Telemetry**: Look at Row 2 (`3D Mask Attack`): `MiniFASNet V1SE` alone (`p=0.106`) and the legacy baseline (`p=0.010`) are completely fooled, whereas `ConvNeXt 1.5x` (`0.961`) and `DINOv2 2.5x` (`0.989`) flag the mask decisively—raising `hybrid_ens` to **`p=0.963` (`SPOOF`)** while the auxiliary head identifies **`mask3d: 92.2%`**.

### 2. Real Untouched Test Gallery: Legacy Baseline vs. `hybrid_ens` + Quality Gate

![Real Inference Comparison: Legacy vs hybrid_ens](../reports/figures/visual_before_after_cases.png)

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

> Figures for other projects marked *(old)* come from this repository's earlier baseline evaluation; the
> "typical single-backbone" column is a qualitative summary, not a measured result.

---

## Precision Variants of the Split Models

Measured on a **500-frame stratified `dev` benchmark** (`100` frames/group across `celeba`, `casia`, `lcc`, `secondlife`, and `ponsel`, `seed=42`, ONNX Runtime `CPUExecutionProvider`; see [reports/quantization_benchmark.json](../reports/quantization_benchmark.json)):

| Precision | ConvNeXt / DINOv2 / Total | CPU Latency B=1 (`ms`) | CPU Latency B=8 (`ms/img`) | `hybrid_ens` Dev AUC (`ΔAUC`) | Dev EER | `mean\|Δp\|` | Flip `@0.3921` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **FP32** (default) | `111.40` + `86.66` = **`198.06 MB`** | `76.4` + `68.8` | `51.6` + `66.2` | `0.9865` (`+0.0000`) | `4.40%` | `0.0000` | `0.0%` |
| **FP16** (balanced) | `55.87` + `43.54` = **`99.41 MB`** (`-49.8%`) | `72.5` + `67.6` | `49.3` + `65.2` | `0.9865` (`+0.0000`) | `4.40%` | `0.00005` | `0.0%` |
| **INT8** (CPU / compact) | `33.99` + `23.24` = **`57.23 MB`** (`-71.1%`) | `46.9` + `31.0` | `29.6` + `30.4` | `0.9854` (`-0.0011`) | `4.80%` | `0.0081` | `0.8%` |

- **How quantization is built**: FP16 stores `>=2D` weight tensors in IEEE FP16 with prepended `Cast->FP32` nodes so every CPU/GPU ONNX Runtime execution provider runs cleanly with zero verdict flips. INT8 applies ONNX Runtime per-channel dynamic `QInt8` quantization to `MatMul` and `Gemm` layers, deliberately skipping depthwise/stem `ConvInteger` kernels that degrade CPU latency.
