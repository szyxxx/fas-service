# FAS Hybrid — Plug & Play Face Anti-Spoofing

**One ONNX file that tells you whether the face in front of the camera is a real person or a presentation attack**
(printed photo, screen replay, cut-out, paper mask, 3D mask). It sits in front of face verification in eKYC and
face-login flows. CPU-only, no PyTorch, ~100–150 ms per frame end-to-end on a laptop CPU.

![fas.predict on typical test images](docs/assets/usage_gallery.png)

- **Test AUC 0.972 / EER 7.8 %** per frame on 16,914 untouched test frames from 12 datasets; **AUC 0.989 / EER 5.7 %** on real multi-frame videos.
- **Paper-mask bypass 79.5 % → 2.9 %** (never seen in training) and **3D-mask bypass 60.2 % → 18.8 %** vs. the open-source baseline ensemble.
- **101 MB** FP16 model (59 MB INT8). Thresholds and calibration are embedded in the file.

---

## How It Works

![What the model sees and what you get back](docs/assets/usage_pipeline.png)

1. **You pass the full camera frame.** The SDK finds the face with the bundled YuNet detector and checks quality (size, blur, light, pose, a second face).
2. **It cuts three crops around the face**: 1.5× (skin texture), 2.5× (head outline, mask edges) and 4.0× (screen bezels, paper edges, hands).
3. **`fas_hybrid.onnx` scores all three at once** and returns a calibrated `spoof_prob`. The SDK turns it into `LIVE`, `SPOOF` or `UNCERTAIN`.

## How to Use

### Step 1: Get the files

```bash
git clone https://github.com/szyxxx/fas-service.git && cd fas-service
uv run python scripts/download_models.py --fused --precision fp16   # -> models/fas_hybrid_fp16.onnx + YuNet
```

In your own service you only need two model files, one Python file and three packages:

```text
models/fas_hybrid_fp16.onnx                  # the model (101 MB)
models/face_detection_yunet_2023mar.onnx     # face detector (0.2 MB)
sdk/python/fas_hybrid.py                     # pip install numpy opencv-python-headless onnxruntime
```

### Step 2: Try it on an image

```bash
python examples/quickstart.py selfie.jpg                # prints the result, saves selfie_fas.jpg with the verdict drawn on it
python examples/quickstart.py f1.jpg f2.jpg f3.jpg      # several frames of one person -> video mode
```

### Step 3: Call it from your code

```python
import cv2
from fas_hybrid import FASHybrid

# load once at startup (thread-safe, reuse for every request)
fas = FASHybrid("models/fas_hybrid_fp16.onnx", "models/face_detection_yunet_2023mar.onnx", mode="balanced")

result = fas.predict(cv2.imread("selfie.jpg"))   # full camera frame, BGR, as OpenCV loads it
print(result["verdict"], result["spoof_prob"])   # LIVE 0.0314
```

What `result` contains (real output for the genuine user above, trimmed):

```jsonc
{
  "verdict": "LIVE",                 // LIVE | SPOOF | UNCERTAIN
  "is_live": true,
  "spoof_prob": 0.0314,              // 0..1, higher = more likely an attack; null if not scored
  "confidence": 0.9686,
  "threshold": 0.3921, "margin": 0.08, "mode": "balanced",
  "reasons": [],                     // why it was not scored, e.g. ["too_blurry"], ["multi_face"], ["no_face"]
  "face": {"x": 306.3, "y": 486.3, "w": 503.0, "h": 692.0, "score": 0.93},
  "quality": {"passed": true, "sharpness": 629.8, "brightness": 129.3, "roll_deg": 0.7, "yaw_ratio": 0.03, "n_faces": 1},
  "attack_probs": {"live": 0.957, "replay": 0.012, "print": 0.007, "print_cut": 0.007, "paper_mask": 0.008, "mask3d": 0.010}
}
```

### Step 4: Act on the verdict

| `verdict` | Meaning | What your app should do |
| :--- | :--- | :--- |
| `LIVE` | `spoof_prob ≤ 0.3121` | Continue to face matching |
| `SPOOF` | `spoof_prob ≥ 0.4721` | Reject and log it as an attack attempt |
| `UNCERTAIN` with `reasons` | Bad capture, not scored | Ask to retry with a hint: `too_dark` → "improve lighting", `multi_face` → "only you in the frame", ... |
| `UNCERTAIN`, empty `reasons` | Borderline score (0.3121–0.4721) | Ask to retry; after 2–3 tries send to manual review |

Values are for `mode="balanced"`. Use `strict_security` to block more attacks or `ekyc_convenience` to reject fewer genuine users.

### Step 5: Put it in front of face verification

```mermaid
flowchart LR
    CAM["Camera frames<br/>(full resolution)"] --> FAS["fas.predict_frames(frames)"]
    FAS -->|SPOOF| REJ["Reject + log attack"]
    FAS -->|UNCERTAIN| RETRY["Ask user to retry<br/>(message from reasons)"]
    FAS -->|LIVE| MATCH["Your face matcher<br/>same frame, same face box"]
    MATCH -->|match| OK["Accept"]
    MATCH -->|no match| REJ2["Reject"]
```

Check liveness **on the same frames you match on**, and accept only when the verdict is `LIVE` **and** the face matches.
[`examples/face_verification.py`](examples/face_verification.py) implements this flow with retry messages and a manual-review fallback; plug your matcher into `match_faces()`.

### Video and webcam

Scoring 2–16 frames from one capture (e.g. 8 frames over 1 s) is more robust than a single photo:

```python
result = fas.predict_frames(frames_bgr)   # same result format, plus per-frame details; uses video thresholds
```

```bash
python examples/webcam.py                                    # live demo with the verdict drawn on the stream
python examples/webcam.py --source clip.mp4 --save out.mp4 --no-show
```

### Not using Python?

Run the ONNX file with any ONNX Runtime binding (Go, Java/Kotlin, C#, C++, Node, ...) and port the crop, quality and
threshold logic (~80 lines) from the [exact spec](docs/MODEL_CARD.md#3-input-specification):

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

## See It in Action

Each example below is the test frame closest to the **median score** of its group, not a hand-picked best case
(selection rule in [EXAMPLES.md](docs/EXAMPLES.md)). The captions show what the SDK returned for that frame.

![Every attack species in the test set](docs/assets/gallery_attacks.png)

| More figures ([docs/EXAMPLES.md](docs/EXAMPLES.md)) | What you see |
| :--- | :--- |
| [Genuine users](docs/assets/gallery_genuine.png) | One genuine user per dataset; on the 2 unseen cameras the typical user is rejected with the shipped thresholds |
| [Quality gate](docs/assets/quality_gate.png) | Blur, darkness, distance, head turn, second person, no face → `UNCERTAIN` + retry message |
| [Attack-type head](docs/assets/attack_types.png) | `attack_probs` for live, replay, print, print cut-out, paper mask, 3D mask |
| [Video mode](docs/assets/video_mode.png) | `predict_frames` on real clips: per-frame scores and pooled verdict |
| [Score distribution](docs/assets/score_distribution.png) | All 16,914 test frames and what each operating mode does with them |
| [Failure cases](docs/assets/failure_cases.png) | Typical misses (silicone mask, unlabelled spoofs, mannequin) and a false alarm |

## Model Files

| File | Size | CPU latency (B=1) | Use when |
| :--- | :---: | :---: | :--- |
| `fas_hybrid_fp16.onnx` **(recommended)** | 101 MB | 102 ms | Default: same accuracy as FP32 |
| `fas_hybrid_int8.onnx` | 59 MB | 51 ms | CPU-bound or edge; 0.8 % of verdicts differ from FP32 |
| `fas_hybrid.onnx` (FP32) | 200 MB | 107 ms | Reference |
| `face_detection_yunet_2023mar.onnx` | 0.2 MB | — | Required face detector (defines the face box the crops use) |

## Performance

How many attacks each model lets through when all of them reject the same 5 % of genuine users (APCER at BPCER = 5 %,
16,914 untouched test frames, lower is better):

| Attack (test) | Frames | Best open-source model¹ | Previous production ensemble² | **fas_hybrid** |
| :--- | :---: | :---: | :---: | :---: |
| Printed photo | 2,591 | 5.0 % | 5.4 % | **0.0 %** |
| Print cut-out | 716 | 25.4 % | 23.2 % | **3.8 %** |
| Screen replay | 1,048 | 16.8 % | 14.9 % | **2.3 %** |
| Replay/print mix | 447 | 28.6 % | 35.6 % | **4.3 %** |
| Paper mask *(not in training)* | 585 | 57.1 % | 93.0 % | **5.8 %** |
| 3D / silicone mask | 266 | 65.4 % | 93.6 % | **21.8 %** |
| Unlabelled spoof (CelebA-Spoof, SecondLife) | 3,502 | 23.4 % | 55.1 % | **18.6 %** |
| **All attacks** | 9,155 | 33.3 % | 36.5 % | **8.9 %** |

¹ Best of MiniFASNet V2, MiniFASNet V1SE (Silent-Face) and OpenVINO anti-spoof-mn3, chosen per row. ² MiniFAS V2 + V1SE + MN3 averaged.

![Attack species heatmap](reports/figures/bench_species_heatmap.png)

The single file gives the same scores as the evaluated pipeline (max |Δp| ≤ 1.1e-7, 0 verdict changes; [`reports/fused_parity.json`](reports/fused_parity.json)).
**Full comparison of 9 models on 14 attack species, unseen cameras, video, size and speed, including where fas_hybrid is not the best: [docs/BENCHMARKS.md](docs/BENCHMARKS.md).**

## Limitations

- **New cameras need recalibration.** On webcams and phones absent from training, the default thresholds reject about 63 % of genuine users. Run in shadow mode on your own devices first and refit the thresholds ([checklist](docs/MODEL_CARD.md#9-deployment-checklist)).
- **3D and silicone masks** remain the hardest attacks (21.8 % accepted at BPCER 5 %; silicone alone 38.7 %).
- **Physical attacks only.** It does not detect virtual cameras, stream injection or deepfakes. Pair it with capture-integrity checks in your app.

All limitations: [MODEL_CARD.md §8](docs/MODEL_CARD.md#8-limitations--known-weaknesses).

## Other Ways to Run It

- **REST microservice** (FastAPI: image, batch, frames, video endpoints, API key, health checks): `uv sync && uv run fas-service`. See [INTEGRATION.md](docs/INTEGRATION.md#rest-microservice).
- **Python package** (`FASPipeline`, split models, `config.yaml`): see [INTEGRATION.md](docs/INTEGRATION.md#in-process-python-faspipeline).

## Documentation

| Document | For |
| :--- | :--- |
| [docs/MODEL_CARD.md](docs/MODEL_CARD.md) | Integrators: exact I/O contract, crop formulas, result schema, thresholds, performance, limitations |
| [docs/EXAMPLES.md](docs/EXAMPLES.md) | Visual examples: every attack species, genuine users, quality gate, video, failures |
| [examples/](examples/) | `quickstart.py` (one image → annotated result), `face_verification.py` (full flow), `webcam.py` (live demo) |
| [docs/INTEGRATION.md](docs/INTEGRATION.md) | Running the REST service or the full Python package |
| [docs/BENCHMARKS.md](docs/BENCHMARKS.md) | Head-to-head vs. 8 other models: 7 attack types, 14 attack species, unseen cameras, video, size & speed |
| [docs/TRAINING.md](docs/TRAINING.md) | Design, training, export and calibration from scratch; repository layout |
| [reports/optimized_results.md](reports/optimized_results.md) | Full evaluation report (per dataset, per attack, confidence intervals) |

## License

No licence has been granted for this repository yet; all rights reserved. The model weights derive from third-party
components and from academic datasets that are partly licensed for **non-commercial research only**. Check every
dataset and weight licence before commercial use ([MODEL_CARD.md §11](docs/MODEL_CARD.md#11-licensing--data-provenance)).
