# Design, Training & Reproduction

How `hybrid_ens` is built, and how to reproduce every artifact from raw data.

## Design

| Capability | What Was Built & Why It Matters |
| :--- | :--- |
| **Multi-Architecture, Multi-Scale Hybrid (`hybrid_ens`)** | Fuses local micro-texture (**ConvNeXt-Tiny**, 1.5× face), cross-domain 3D geometry (**DINOv2-Small**, 2.5× face, LoRA merged cleanly into standard `Linear` layers), and ultra-wide context (**MiniFASNet V1SE**, 4.0× face) to catch screen bezels, print grain, paper cutouts, and 3D masks simultaneously. |
| **Zero-Shot Mask & Hard-Attack Resilience** | Trained with **multi-task supervision** (Focal Label-Smoothed BCE + 6-class attack head + **DeepPixBiS-style patch map supervision**) and **domain generalization** (**SSDG-SupCon** + same-class **MixStyle** + FAS camera/lens/glare/noise augmentations) across **12 subject-disjoint datasets** (64,617 face frames, zero group leakage). |
| **Dev-Only Platt Calibration & Logit-Space Stacking** | Replaces naive probability averaging over wildly mis-scaled models (`V1SE` EER threshold `0.074` vs. `MN3` `0.952`) with per-model Platt temperature/bias calibration and L2-regularized logit stacking (`sigmoid(Σ wᵢ·cal_logitᵢ + b)`) fit strictly on group-balanced `dev`. |
| **Separate Frame & Video Operating Points** | Ships monotonically ordered operating modes (`strict_security ≤ balanced ≤ ekyc_convenience`) with distinct calibrated thresholds for single frames (`operating_points`: `0.3506 / 0.3921 / 0.4245`) and multi-frame video pooling (`video_operating_points`: `0.2407 / 0.2756 / 0.3203`). |
| **Zero Train/Serve Skew & Dynamic-Batch ONNX** | Both training prep and inference share the identical affine `context_crop()` implementation. Dynamic-batch ONNX export achieves **`< 2.9e-5` PyTorch↔ORT parity** and processes an **8-frame video burst in ~448 ms (~56 ms/frame)** on CPU (~3× faster per frame than single-shot inference). |
| **Fail-Closed Reliability & Face Quality Gate** | Built-in quality screening (min face size, Laplacian sharpness, brightness bounds, landmark roll/yaw, multi-face rejection) routes poor captures to `UNCERTAIN` with actionable `quality.reasons`. Strict ensemble enforcement (`require_all_models: true`) fails closed with HTTP `503` instead of serving uncalibrated partial scores. |

## Architecture (service pipeline)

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

## Reproducible Training, Export & Calibration

All training, ONNX export, and dev-only calibration scripts live in [`scripts/`](../scripts/):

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

Regenerate the precision variants and the single-file model:

```bash
uv run python scripts/export_onnx.py reports/runs/fas_convnext_tiny_s15/best.pt models/fas_convnext_tiny_s15.onnx --precision all
uv run python scripts/export_onnx.py reports/runs/fas_dinov2_s_s25/best.pt models/fas_dinov2_s_s25.onnx --precision all
uv run python scripts/export_fused_onnx.py      # -> models/fas_hybrid{,_fp16,_int8}.onnx (deterministic)
uv run python scripts/verify_fused_parity.py    # -> reports/fused_parity.json
```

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
├── examples/                            # quickstart.py, face_verification.py, webcam.py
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
│   ├── generate_usage_figures.py        # README usage figures (docs/assets/) from the shipped model
│   ├── benchmark_compare.py             # 9-model head-to-head on the test split -> reports/benchmark_compare.json
│   └── generate_visual_showcase.py      # Landmark, multi-scale & Before/After showcase generator
├── tests/                               # 64 automated unit & integration tests
│   ├── conftest.py
│   ├── test_pipeline.py
│   ├── test_fused.py                    # Single-file model contract + parity with FASPipeline
│   └── test_api.py
├── docs/
│   ├── MODEL_CARD.md                    # Integration spec (I/O, crops, thresholds), performance, limitations
│   ├── INTEGRATION.md                   # REST service & FASPipeline
│   ├── BENCHMARKS.md                    # Detailed results & visual evidence
│   ├── TRAINING.md                      # This file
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
