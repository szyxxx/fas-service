# Visual Examples

What `fas_hybrid` returns on real images, for every attack type in the test set, for genuine users on seen and
unseen cameras, for bad captures, for video and where it fails.

**How the examples were chosen.** Nothing is hand-picked by result. All images are from the untouched **test
split**. A "typical" example is chosen per group (attack species, dataset, missed frames, ...):

- Take the group's frames whose media is available locally (a few test sources, e.g. NUAA, are not).
- Rank them by distance to the **median `fas_hybrid` score** of those frames.
- Show the first one that the SDK can score, i.e. one that passes the quality gate.

So roughly half of the group scores better and half worse. The exceptions are fixed images:

- the two test images in the pipeline figure;
- the quality-gate cases, which are real genuine test frames or labelled synthetic edits of test images.

 Every verdict, `spoof_prob` and `attack_probs` value shown is the live output of
`fas.predict` / `fas.predict_frames` from [`sdk/python/fas_hybrid.py`](../sdk/python/fas_hybrid.py), running
`models/fas_hybrid_fp16.onnx` in `mode="balanced"`. Group-level rates come from
[`reports/benchmark_compare.json`](../reports/benchmark_compare.json).

To regenerate the figures, run `uv run python scripts/benchmark_compare.py`, then
`uv run python scripts/generate_usage_figures.py`.

| # | Figure | Shows |
| :-- | :--- | :--- |
| 1 | [Every attack species](#1-every-attack-species) | All 14 attack species in the test set, blocked rates vs. the previous ensemble |
| 2 | [Genuine users](#2-genuine-users-on-seen-and-unseen-cameras) | One genuine user per dataset, including the two unseen cameras |
| 3 | [Quality gate](#3-quality-gate-and-retry-messages) | Every reason a frame is not scored, and the retry message for the user |
| 4 | [Attack-type head](#4-attack-type-head-attack_probs) | `attack_probs` per attack class |
| 5 | [Video mode](#5-video-mode-predict_frames) | Per-frame scores and the pooled verdict on real clips |
| 6 | [Score distribution & modes](#6-score-distribution-and-operating-modes) | All test frames and what `strict` / `balanced` / `convenience` do |
| 7 | [Failure cases](#7-failure-cases) | Typical misses and false alarms |

How the input becomes three crops is shown in [`usage_pipeline.png`](assets/usage_pipeline.png), in the
[README](../README.md#how-it-works).

---

## 1. Every Attack Species

![Every attack species](assets/gallery_attacks.png)

- **Every one of the 14 typical examples is blocked**, including the 4 species marked ★ that have no example in the training data:
  - full paper masks
  - paper masks with eye holes
  - paper face outlines
  - silicone masks
- **"blocked"** is the share of the whole species with `spoof_prob` ≥ the balanced threshold (binary rule, as in
  [BENCHMARKS §5](BENCHMARKS.md#5-at-each-models-shipped-threshold)). With the SDK's UNCERTAIN band, some of
  these frames become a retry instead of SPOOF (see §6). For example, **paper mask
  with eye holes: 100 % blocked, vs. 0.9 % for the previous MiniFASNet + MN3 ensemble**. For 3D masks it is
  98 % vs. 10 %, and for mannequins 86 % vs. 25 %.
- The weakest species are silicone masks (61 % blocked), SecondLife unlabelled spoofs (66 %, includes
  artwork and stylised images) and CelebA-Spoof mixed attacks (83 %). Their misses are shown in [§7](#7-failure-cases).

## 2. Genuine Users on Seen and Unseen Cameras

![Genuine users](assets/gallery_genuine.png)

- On cameras seen in training, 86–100 % of genuine frames score below the balanced threshold (binary rule). With
  the SDK's three-way rule some of them land in the UNCERTAIN band and become a retry (§6).
- **On the two unseen cameras (UQ webcam, UQ on-device phone) the typical genuine user is rejected.** Their scores
  shift up, and only 35–38 % score below the balanced threshold. With the three-way rule, 30.8 % are LIVE (§6).
  **This is the main deployment risk.** Collect genuine and attack captures from your own devices, refit and
  validate the thresholds on them before going live; see [MODEL_CARD §9](MODEL_CARD.md#9-deployment-checklist).
  How much of the gap recalibration closes on a given device has not been measured here. The previous ensemble
  accepts more of these users only because it also accepts 82 % of attacks on those cameras.

## 3. Quality Gate and Retry Messages

![Quality gate](assets/quality_gate.png)

When a frame cannot be judged reliably, the SDK does not score it. It returns `UNCERTAIN` with machine-readable
`reasons`, and the app maps each reason to a hint for the user; see `RETRY_MESSAGES` in
[`examples/face_verification.py`](../examples/face_verification.py).

- Four of the cases are **real genuine webcam frames** from the test set: user too far away, motion blur, too dark
  and head turned.
- Three are labelled synthetic edits of genuine test images: a background-only strip, over-exposure, and two
  people side by side.
- **Known gap:** `excessive_roll` (head tilt > 35°) is computed from YuNet's eye landmarks. YuNet does not track
  strong in-plane rotation: a face rotated 40–70° is reported at 0–26° of roll. The check therefore rarely fires
  and is not shown with a fabricated example.

## 4. Attack-Type Head (`attack_probs`)

![Attack-type head](assets/attack_types.png)

`attack_probs` tells you what kind of attack a frame looks like. Use it for analytics and fraud reporting
(replay vs. print vs. mask), **not for the decision**. The decision uses `spoof_prob`.

The head had no paper-mask training examples. It therefore labels paper masks as the nearest type it knows (usually
`mask3d` or `replay`), while `spoof_prob` still blocks them.

## 5. Video Mode (`predict_frames`)

![Video mode](assets/video_mode.png)

`fas.predict_frames(frames)` scores every frame, skips frames that fail the quality gate (grey borders, e.g.
`excessive_yaw`), pools the rest with a trimmed mean and applies the video thresholds.

- Attacks stay far above the threshold on every frame: screen replay, a paper mask on an unseen phone and a
  silicone mask on an unseen webcam.
- The last row is a genuine user on the **unseen** webcam. Per-frame scores swing between 0.14 and 0.93, and the
  pooled score (0.42) lands on SPOOF. This is the same domain-shift problem as in §2. The frame-to-frame noise is
  why pooling several frames is preferred over a single photo.

## 6. Score Distribution and Operating Modes

![Score distribution](assets/score_distribution.png)

The figure shows all 16,914 test frames. The tables use the SDK's three-way rule: LIVE, retry (UNCERTAIN) and SPOOF.

| Test frames, `balanced` | Genuine: LIVE / retry / SPOOF | Attacks: LIVE / retry / SPOOF |
| :--- | :---: | :---: |
| Cameras seen in training | 95.3 / 1.3 / 3.4 % | 10.3 / 2.2 / 87.5 % |
| NUAA (unseen 2010 webcam) | 93.8 / 4.5 / 1.6 % | 0.0 / 0.0 / 100 % |
| UQ webcam + UQ phone (unseen) | **30.8 / 14.6 / 54.6 %** | 5.5 / 3.4 / 91.1 % |

- On seen cameras, genuine and attack scores are well separated. The three modes move only about 1 point of
  traffic, because few frames fall between 0.35 and 0.42.
- On the unseen UQ cameras, the genuine distribution spreads across the whole range. No choice among the three
  shipped modes fixes that. Thresholds have to be refit and validated on target-device data, and whether an
  acceptable trade-off exists on a given device has to be measured there.
- Of the 657 seen-camera attack frames accepted as LIVE, 592 are CelebA-Spoof and SecondLife unlabelled spoofs
  (see §7).

## 7. Failure Cases

![Failure cases](assets/failure_cases.png)

This figure shows the four attack species with the highest miss rate at the balanced threshold, each by its typical
missed frame, plus a typical false rejection of a genuine user on a seen camera.

| Missed species | Missed at balanced | Note |
| :--- | :---: | :--- |
| Silicone mask ★ | 39 % of 119 | Hardest physical attack, one dataset only |
| SecondLife unlabelled spoofs | 34 % of 302 | Unlabelled type; includes paintings and stylised art |
| CelebA-Spoof mixed | 17 % of 3,200 | Attack type not labelled in our index |
| Mannequin head | 14 % of 65 | SecondLife mannequin photos |

Mitigations for high-risk flows:

- `strict_security` mode;
- video mode;
- an active challenge (blink or head turn);
- capture-integrity checks against injection attacks, which this model does not cover.
