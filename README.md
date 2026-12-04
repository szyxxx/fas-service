# FAS Hybrid — Plug & Play Face Anti-Spoofing

**One ONNX file that tells you whether the face in front of the camera is a real person or a presentation attack**
(printed photo, screen replay, cut-out, paper mask, 3D mask). Built to sit in front of 1:1 face verification in
eKYC and login flows. CPU-only, no PyTorch, ~100–150 ms per frame end-to-end on a laptop CPU.

- **Test AUC 0.972 / EER 7.8 %** per frame on 16,914 untouched test frames from 12 datasets; **AUC 0.989 / EER 5.7 %** on real multi-frame videos.
- **Paper-mask bypass 79.5 % → 2.9 %** (zero-shot) and **3D-mask bypass 60.2 % → 18.8 %** vs. the open-source baseline ensemble.
- **101 MB** FP16 model (59 MB INT8). Thresholds, calibration and quality-gate defaults are embedded in the file.
- Evaluated per **ISO/IEC 30107-3** (APCER / BPCER / EER), with calibration and thresholds frozen on dev before testing.

Under the hood: ConvNeXt-Tiny (1.5× face) + DINOv2-Small (2.5×) + MiniFASNet V1SE (4.0×), Platt-calibrated and logit-stacked.

---

## Quickstart

```bash
uv run python scripts/download_models.py --fused --precision fp16   # fas_hybrid_fp16.onnx + YuNet detector
pip install numpy opencv-python-headless onnxruntime                 # in your service
cp sdk/python/fas_hybrid.py <your-service>/                          # one file, no other dependencies
```

```python
import cv2
from fas_hybrid import FASHybrid

fas = FASHybrid("models/fas_hybrid_fp16.onnx", "models/face_detection_yunet_2023mar.onnx", mode="balanced")

r = fas.predict(cv2.imread("selfie.jpg"))   # full camera frame, BGR
r["verdict"]      # "LIVE" | "SPOOF" | "UNCERTAIN"
r["spoof_prob"]   # 0..1, higher = more likely an attack
r["reasons"]      # why there is no score, e.g. ["too_blurry"], ["multi_face"], ["no_face"]

v = fas.predict_frames(frames_bgr)          # 2–16 frames of one person: more robust, own thresholds
```

Accept the user only if face verification **matches** and the verdict is **`LIVE`**. Treat `UNCERTAIN` as "ask to retry".

## The Model

| File | Size | CPU latency (B=1) | Use when |
| :--- | :---: | :---: | :--- |
| `fas_hybrid_fp16.onnx` **(recommended)** | 101 MB | 102 ms | Default: same accuracy as FP32 |
| `fas_hybrid_int8.onnx` | 59 MB | 51 ms | CPU-bound or edge; 0.8 % of verdicts differ from FP32 |
| `fas_hybrid.onnx` (FP32) | 200 MB | 107 ms | Reference |
| `face_detection_yunet_2023mar.onnx` | 0.2 MB | — | Required face detector (defines the face box the crops use) |

| Input | Shape | What it is (cut from the full frame around the YuNet face box) |
| :--- | :--- | :--- |
| `crop_s15` | `[N,224,224,3]` uint8 RGB | square crop, 1.5 × face size, black padding |
| `crop_s25` | `[N,224,224,3]` uint8 RGB | square crop, 2.5 × face size, black padding |
| `crop_s40` | `[N,80,80,3]` uint8 RGB | 4.0 × face box, kept inside the image, resized to 80×80 |

| Output | Shape | Meaning |
| :--- | :--- | :--- |
| `spoof_prob` | `[N]` | calibrated probability of an attack (the decision value) |
| `spoof_logit` | `[N]` | logit of `spoof_prob`, for fusing with other signals |
| `model_logits` | `[N,3]` | per-backbone calibrated scores (diagnostics) |
| `attack_probs` | `[N,6]` | live / replay / print / print_cut / paper_mask / mask3d (analytics only) |

Decision with the `balanced` mode: `spoof_prob ≥ 0.4721` → SPOOF, `≤ 0.3121` → LIVE, otherwise UNCERTAIN
(threshold 0.3921 ± 0.08; video threshold 0.2756). `strict_security` and `ekyc_convenience` modes are also built in.

Porting to Go, Kotlin, Java, C++ or another language: reimplement the crop, quality and threshold logic (~80 lines)
from the [exact spec](docs/MODEL_CARD.md#3-input-specification) and run the file with any ONNX Runtime ≥ 1.14.

## Performance

![Attack acceptance rate per attack type](reports/figures/optimized_attack_apcer.png)

| Attack (test) | Frames | Accepted as live (APCER) at test EER threshold | Video, `balanced` |
| :--- | :---: | :---: | :---: |
| Printed photo | 2,591 | **0.0 %** | 0.0 % |
| Screen replay | 1,048 | **1.8 %** | 3.6 % |
| Print cut-out | 716 | **3.2 %** | 1.9 % |
| Paper mask *(never seen in training)* | 585 | **2.9 %** | 2.0 % |
| 3D mask / mannequin | 266 | **18.8 %** | 8.9 % |

The single file gives the same scores as the evaluated pipeline (max |Δp| ≤ 1.1e-7, 0 verdict changes; [`reports/fused_parity.json`](reports/fused_parity.json)).
Per-dataset results, operating points and latency: [MODEL_CARD.md §6](docs/MODEL_CARD.md#6-performance) · full study: [BENCHMARKS.md](docs/BENCHMARKS.md).

## Limitations

- **New cameras need recalibration.** On webcams and phones absent from training, the default thresholds reject about 63 % of genuine users. Run in shadow mode on your own devices first and refit the thresholds ([checklist](docs/MODEL_CARD.md#9-deployment-checklist)).
- **3D masks** remain the hardest attack (18.8 % frame / 8.9 % video acceptance).
- **Physical attacks only.** It does not detect virtual cameras, stream injection or deepfakes. Pair it with capture-integrity checks in your app.

All limitations: [MODEL_CARD.md §8](docs/MODEL_CARD.md#8-limitations--known-weaknesses).

## Other Ways to Run It

- **REST microservice** (FastAPI: image, batch, frames, video endpoints, API key, health checks): `uv sync && uv run fas-service`. See [INTEGRATION.md](docs/INTEGRATION.md#rest-microservice).
- **Python package** (`FASPipeline`, split models, `config.yaml`): see [INTEGRATION.md](docs/INTEGRATION.md#in-process-python-faspipeline).

## Documentation

| Document | For |
| :--- | :--- |
| [docs/MODEL_CARD.md](docs/MODEL_CARD.md) | Integrators: exact I/O contract, crop formulas, result schema, thresholds, performance, limitations |
| [docs/INTEGRATION.md](docs/INTEGRATION.md) | Running the REST service or the full Python package |
| [docs/BENCHMARKS.md](docs/BENCHMARKS.md) | Before/after results, cross-domain tests, visual examples, comparison with other approaches |
| [docs/TRAINING.md](docs/TRAINING.md) | Design, training, export and calibration from scratch; repository layout |
| [reports/optimized_results.md](reports/optimized_results.md) | Full evaluation report (per dataset, per attack, confidence intervals) |

## License

No licence has been granted for this repository yet; all rights reserved. The model weights derive from third-party
components and from academic datasets that are partly licensed for **non-commercial research only**. Check every
dataset and weight licence before commercial use ([MODEL_CARD.md §11](docs/MODEL_CARD.md#11-licensing--data-provenance)).
