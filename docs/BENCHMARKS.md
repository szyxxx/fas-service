# Benchmarks: fas_hybrid vs. Other Face Anti-Spoofing Models

Every model below was run on **the same 16,914 untouched test frames** (7,759 genuine, 9,155 attacks, 12 datasets,
3 of them never used in training), with the same face detector and the same metric code. Nothing on the test split was
used to train, calibrate, select or threshold any model. Reproduce everything with
`uv run python scripts/benchmark_compare.py` → [`reports/benchmark_compare.json`](../reports/benchmark_compare.json).

**Summary**

- **Fewest attacks accepted overall.** At the same user friction (5 % of genuine users rejected), `fas_hybrid` accepts **8.9 %** of attacks. The best open-source model accepts **33.3 %** and the previous production ensemble **36.5 %**.
- **Best of all 9 models on 5 of 7 attack types** at that operating point: printed photo **0.0 %**, print cut-out **3.8 %**, screen replay **2.3 %**, replay/print mix **4.3 %**, unlabelled CelebA-Spoof/SecondLife attacks **18.6 %**. On the other two (paper and 3D masks) one of our own variants is slightly better.
- **Masks are where open-source models fail.** On paper masks they accept **57–95 %** and on 3D/silicone masks **65–95 %**. `fas_hybrid` accepts **5.8 %** and **21.8 %**, and its training data contained no paper or silicone masks.
- **Not the best everywhere.** Our own ConvNeXt-only model has a slightly higher overall AUC (0.978 vs 0.972), and our other variants are better on silicone masks and mannequins ([§11](#11-where-fas_hybrid-is-not-the-best)). All models, ours included, struggle on unseen webcams and phones ([§7](#7-unseen-cameras-the-main-weakness)).

Contents: [1 Protocol](#1-protocol) · [2 Leaderboard](#2-overall-leaderboard) · [3 Per attack type](#3-per-attack-type) ·
[4 Per attack species](#4-per-attack-species-14-kinds-of-attack) · [5 Shipped thresholds](#5-at-each-models-shipped-threshold) ·
[6 DET curves](#6-trade-off-curves) · [7 Unseen cameras](#7-unseen-cameras-the-main-weakness) · [8 Per dataset](#8-per-dataset) ·
[9 Video](#9-multi-frame-video) · [10 Size & speed](#10-size--speed) · [11 Where it is not best](#11-where-fas_hybrid-is-not-the-best) ·
[12 Visual examples](#12-visual-examples) · [13 Precision variants](#13-precision-variants-of-the-split-models) · [14 Caveats](#14-caveats-for-comparing-with-other-numbers)

---

## 1. Protocol

### Models compared

| Model | Type | Source / training data | Input |
| :--- | :--- | :--- | :--- |
| MiniFAS V2 | open-source | Silent-Face-Anti-Spoofing (Minivision), `2.7_80x80_MiniFASNetV2` | 80×80, 2.7× face |
| MiniFAS V1SE | open-source | Silent-Face-Anti-Spoofing (Minivision), `4_0_0_80x80_MiniFASNetV1SE` | 80×80, 4.0× face |
| OpenVINO MN3 | open-source | OpenVINO Training Extensions `anti-spoof-mn3`, trained on CelebA-Spoof | 128×128, 1.0× face |
| Legacy ens. | previous production | V2 + V1SE + MN3 averaged in probability space (0.1 / 0.7 / 0.2) | — |
| Legacy ens. cal. | previous production, improved | The same three models with dev-fitted Platt calibration + logit stacking | — |
| ConvNeXt | ours, single | ConvNeXt-Tiny fine-tuned on the train split of 9 datasets | 224×224, 1.5× face |
| DINOv2 | ours, single | DINOv2-Small + LoRA fine-tuned on the same data | 224×224, 2.5× face |
| ConvNeXt+DINOv2 | ours, ensemble | Calibrated stacking of the two above | — |
| **fas_hybrid** | **ours, shipped** | ConvNeXt + DINOv2 + MiniFAS V1SE, calibrated stacking (= `fas_hybrid*.onnx`) | 3 crops |

### Test set

| Attack type | Frames | Attack species inside (datasets) |
| :--- | :---: | :--- |
| Genuine (bona fide) | 7,759 | casia, celeba, lcc, nuaa, secondlife, udp, uq_ondevice, uq_pair, uq_webcam, axon_fas |
| Printed photo | 2,591 | flat prints (casia, nuaa, secondlife, uq_webcam) |
| Print cut-out | 716 | prints with eye/mouth holes (axon_cut, casia, uq_webcam) |
| Screen replay | 1,048 | monitor, display, phone and tablet replays (axon_fas, casia, secondlife, udp, uq_display, uq_pair, uq_webcam) |
| Replay/print mix | 447 | LCC-FASD attacks (lcc) |
| Paper mask ★ | 585 | full paper mask, mask with eye holes, paper face outline (uq_ondevice, uq_webcam) |
| 3D / silicone mask | 266 | rigid/latex masks, mannequin heads (secondlife), silicone masks ★ (uq_webcam) |
| Unlabelled spoof | 3,502 | CelebA-Spoof attacks without a type label (celeba), SecondLife "unknown" (secondlife) |

★ = **attack species absent from our training data** (zero-shot). `nuaa`, `uq_webcam` and `uq_ondevice` are
**datasets absent from training** (unseen cameras and people).

### How to read the numbers

- **APCER**: share of attacks accepted as genuine. **BPCER**: share of genuine users rejected. Both are lower-is-better (ISO/IEC 30107-3).
- **"APCER @ BPCER 5 %"** is the main comparison. For each model we pick the threshold at which exactly 5 % of genuine test users are rejected, then count the attacks it lets through. **Every model pays the same user friction**, so differences come from how well the model separates attacks from genuine users, not from where its threshold happens to sit.
- **"At its own dev threshold"** ([§5](#5-at-each-models-shipped-threshold)): each model's `balanced` threshold, frozen on dev the way it would ship. This is realistic, but models land at different BPCERs.
- **AUC**: threshold-free separation quality (1.0 = perfect).
- Bold = best value in the row or column. 95 % Wilson confidence intervals are in the JSON and in §3.

---

## 2. Overall Leaderboard

| Model | Type | AUC ↑ | EER ↓ | APCER @ BPCER 5 % ↓ | APCER @ BPCER 1 % ↓ | BPCER @ APCER 5 % ↓ | APCER / BPCER at its own dev threshold |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| MiniFAS V2 | open-source | 0.8561 | 22.3 | 37.0 | 50.5 | 76.0 | 26.8 / 15.1 |
| MiniFAS V1SE | open-source | 0.8320 | 24.9 | 40.8 | 52.7 | 80.2 | 28.2 / 17.5 |
| OpenVINO MN3 | open-source | 0.9481 | 10.8 | 33.3 | 65.1 | 17.3 | 27.9 / 6.1 |
| Legacy ens. | previous production | 0.9265 | 15.6 | 36.5 | 42.0 | 31.1 | 25.1 / 11.8 |
| Legacy ens. cal. | previous production | 0.9446 | 11.6 | 19.6 | 34.9 | 36.1 | 20.5 / 4.7 |
| ConvNeXt | ours, single | **0.9776** | **7.2** | 10.0 | 35.1 | **11.3** | 5.2 / 10.5 |
| DINOv2 | ours, single | 0.9574 | 9.2 | 11.4 | 27.5 | 35.2 | 8.2 / 13.5 |
| ConvNeXt+DINOv2 | ours, ensemble | 0.9646 | 8.5 | 10.1 | 26.6 | 28.3 | 7.9 / 10.3 |
| **fas_hybrid** | ours, shipped | 0.9723 | 7.8 | **8.9** | **21.8** | 20.3 | 8.8 / 5.2 |

`fas_hybrid` accepts the fewest attacks at both 5 % and 1 % user friction. ConvNeXt alone has the best AUC/EER, but
it accepts more attacks once fewer than ~10 % of genuine users may be rejected (see the DET curves in §6). That low-friction
region is the one eKYC products operate in, which is why the hybrid model was chosen (selection was made on dev, not on this test).

---

## 3. Per Attack Type

![APCER per attack type](../reports/figures/bench_attack_bars.png)

**Attacks accepted as live (APCER %) at BPCER = 5 %, all models:**

| Attack type | Frames | MiniFAS V2 | MiniFAS V1SE | OpenVINO MN3 | Legacy ens. | Legacy ens. cal. | ConvNeXt | DINOv2 | ConvNeXt+DINOv2 | **fas_hybrid** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Printed photo | 2,591 | 5.0 | 6.6 | 41.6 | 5.4 | 3.2 | 0.2 | 0.2 | 0.1 | **0.0** |
| Print cut-out | 716 | 25.4 | 27.4 | 36.2 | 23.2 | 19.7 | 5.4 | 4.5 | 4.2 | **3.8** |
| Screen replay | 1,048 | 16.8 | 19.8 | 24.6 | 14.9 | 9.2 | 3.2 | 6.5 | 3.8 | **2.3** |
| Replay/print mix (LCC) | 447 | 50.3 | 48.5 | 28.6 | 35.6 | 11.4 | 16.6 | 9.8 | 8.3 | **4.3** |
| Paper mask ★ | 585 | 92.0 | 95.2 | 57.1 | 93.0 | 82.1 | 5.0 | 5.5 | **2.9** | 5.8 |
| 3D / silicone mask | 266 | 84.2 | 94.7 | 65.4 | 93.6 | 69.2 | 20.7 | 19.9 | **18.4** | 21.8 |
| Unlabelled spoof (CelebA-Spoof, SecondLife) | 3,502 | 54.6 | 61.0 | 23.4 | 55.1 | 21.6 | 19.3 | 23.2 | 21.4 | **18.6** |

**fas_hybrid in detail, with 95 % confidence intervals:**

| Attack type | Frames | fas_hybrid APCER @ BPCER 5 % [95 % CI] | Best open-source model, same protocol | fas_hybrid APCER @ shipped `balanced` threshold [95 % CI] | fas_hybrid AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Printed photo | 2,591 | 0.0 [0.0–0.1] | 5.0 (MiniFAS V2) | 0.0 [0.0–0.1] | 1.000 |
| Print cut-out | 716 | 3.8 [2.6–5.4] | 23.2 (Legacy ens.) | 3.6 [2.5–5.3] | 0.983 |
| Screen replay | 1,048 | 2.3 [1.5–3.4] | 14.9 (Legacy ens.) | 2.3 [1.5–3.4] | 0.991 |
| Replay/print mix (LCC) | 447 | 4.3 [2.7–6.5] | 28.6 (OpenVINO MN3) | 4.0 [2.6–6.3] | 0.987 |
| Paper mask ★ | 585 | 5.8 [4.2–8.0] | 57.1 (OpenVINO MN3) | 5.5 [3.9–7.6] | 0.982 |
| 3D / silicone mask | 266 | 21.8 [17.3–27.1] | 65.4 (OpenVINO MN3) | 21.4 [16.9–26.7] | 0.932 |
| Unlabelled spoof (CelebA-Spoof, SecondLife) | 3,502 | 18.6 [17.4–20.0] | 23.4 (OpenVINO MN3) | 18.5 [17.2–19.8] | 0.944 |

**Threshold-free view: AUC of each attack type vs. all genuine frames** (higher is better):

| Attack type | Frames | MiniFAS V2 | MiniFAS V1SE | OpenVINO MN3 | Legacy ens. | Legacy ens. cal. | ConvNeXt | DINOv2 | ConvNeXt+DINOv2 | **fas_hybrid** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Printed photo | 2,591 | 0.976 | 0.977 | 0.947 | 0.989 | 0.993 | 0.992 | 0.999 | 0.999 | **1.000** |
| Print cut-out | 716 | 0.900 | 0.900 | 0.942 | 0.936 | 0.948 | 0.977 | **0.986** | **0.986** | 0.983 |
| Screen replay | 1,048 | 0.954 | 0.940 | 0.957 | 0.966 | 0.979 | 0.990 | 0.982 | 0.988 | **0.991** |
| Replay/print mix (LCC) | 447 | 0.905 | 0.912 | 0.968 | 0.955 | 0.981 | 0.970 | 0.975 | 0.979 | **0.987** |
| Paper mask ★ | 585 | 0.410 | 0.333 | 0.917 | 0.744 | 0.673 | 0.985 | 0.984 | **0.987** | 0.982 |
| 3D / silicone mask | 266 | 0.518 | 0.434 | 0.787 | 0.649 | 0.659 | 0.949 | 0.952 | **0.957** | 0.932 |
| Unlabelled spoof (CelebA-Spoof, SecondLife) | 3,502 | 0.823 | 0.782 | 0.962 | 0.914 | 0.960 | **0.965** | 0.907 | 0.922 | 0.944 |

---

## 4. Per Attack Species (14 kinds of attack)

The attack types above split into 14 concrete species. Same protocol: APCER % at BPCER = 5 %.

![Attack species heatmap](../reports/figures/bench_species_heatmap.png)

| Attack species | Frames | Source datasets | MiniFAS V2 | MiniFAS V1SE | OpenVINO MN3 | Legacy ens. | Legacy ens. cal. | ConvNeXt | DINOv2 | ConvNeXt+DINOv2 | **fas_hybrid** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Printed photo (flat) | 2,591 | casia, nuaa, secondlife, uq_webcam | 5.0 | 6.6 | 41.6 | 5.4 | 3.2 | 0.2 | 0.2 | 0.1 | **0.0** |
| Printed photo with cut-outs (eyes/mouth) | 716 | axon_cut, casia, uq_webcam | 25.4 | 27.4 | 36.2 | 23.2 | 19.7 | 5.4 | 4.5 | 4.2 | **3.8** |
| Replay on monitor / display | 244 | axon_fas, uq_display, uq_webcam | 45.9 | 48.0 | 48.8 | 41.0 | 29.1 | 6.6 | 11.5 | 5.7 | **2.9** |
| Replay on phone / tablet | 235 | axon_fas, secondlife, udp, uq_pair | 21.7 | 27.2 | 19.1 | 20.4 | 10.6 | 7.7 | 10.6 | 8.5 | **6.8** |
| Video replay (CASIA-FASD, iPad) | 569 | casia | 2.3 | 4.6 | 16.5 | 1.4 | **0.0** | **0.0** | 2.6 | 1.1 | 0.2 |
| Replay + print mix (LCC-FASD) | 447 | lcc | 50.3 | 48.5 | 28.6 | 35.6 | 11.4 | 16.6 | 9.8 | 8.3 | **4.3** |
| Paper mask, full face ★ | 229 | uq_ondevice, uq_webcam | 79.9 | 87.8 | 70.7 | 82.1 | 68.1 | **6.1** | 10.9 | 7.0 | 7.9 |
| Paper mask with eye holes ★ | 116 | uq_ondevice | 100.0 | 100.0 | 30.2 | 100.0 | 84.5 | 2.6 | **0.0** | **0.0** | **0.0** |
| Paper face outline / cut-out head ★ | 240 | uq_ondevice, uq_webcam | 99.6 | 100.0 | 57.1 | 100.0 | 94.2 | 5.0 | 2.9 | **0.4** | 6.7 |
| 3D mask (rigid/latex) | 82 | secondlife | 91.5 | 95.1 | 54.9 | 92.7 | 70.7 | 3.7 | 6.1 | 3.7 | **2.4** |
| Mannequin head | 65 | secondlife | 83.1 | 84.6 | 93.8 | 83.1 | 84.6 | 15.4 | **13.8** | **13.8** | 15.4 |
| Silicone mask ★ | 119 | uq_webcam | 79.8 | 100.0 | 57.1 | 100.0 | 59.7 | 35.3 | 32.8 | **31.1** | 38.7 |
| CelebA-Spoof mixed attacks (unlabelled type) | 3,200 | celeba | 53.1 | 59.8 | 17.8 | 53.6 | 17.8 | 18.2 | 21.1 | 19.5 | **17.2** |
| SecondLife unlabelled spoofs | 302 | secondlife | 70.9 | 73.5 | 82.5 | 71.2 | 61.6 | **31.1** | 46.4 | 41.7 | 34.4 |

AUC per species (attack species vs. all genuine frames):

| Attack species | Frames | MiniFAS V2 | MiniFAS V1SE | OpenVINO MN3 | Legacy ens. | Legacy ens. cal. | ConvNeXt | DINOv2 | ConvNeXt+DINOv2 | **fas_hybrid** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Printed photo (flat) | 2,591 | 0.976 | 0.977 | 0.947 | 0.989 | 0.993 | 0.992 | 0.999 | 0.999 | **1.000** |
| Printed photo with cut-outs (eyes/mouth) | 716 | 0.900 | 0.900 | 0.942 | 0.936 | 0.948 | 0.977 | **0.986** | **0.986** | 0.983 |
| Replay on monitor / display | 244 | 0.895 | 0.852 | 0.923 | 0.906 | 0.945 | 0.985 | 0.976 | 0.983 | **0.992** |
| Replay on phone / tablet | 235 | 0.920 | 0.910 | 0.953 | 0.953 | 0.965 | **0.973** | 0.958 | 0.971 | 0.972 |
| Video replay (CASIA-FASD, iPad) | 569 | 0.993 | 0.991 | 0.974 | 0.998 | **0.999** | **0.999** | 0.995 | 0.998 | **0.999** |
| Replay + print mix (LCC-FASD) | 447 | 0.905 | 0.912 | 0.968 | 0.955 | 0.981 | 0.970 | 0.975 | 0.979 | **0.987** |
| Paper mask, full face ★ | 229 | 0.601 | 0.514 | 0.881 | 0.704 | 0.758 | 0.984 | 0.980 | **0.985** | 0.980 |
| Paper mask with eye holes ★ | 116 | 0.312 | 0.288 | 0.964 | 0.813 | 0.806 | 0.990 | 0.990 | **0.991** | **0.991** |
| Paper face outline / cut-out head ★ | 240 | 0.275 | 0.183 | 0.928 | 0.749 | 0.528 | 0.984 | 0.984 | **0.987** | 0.980 |
| 3D mask (rigid/latex) | 82 | 0.513 | 0.409 | 0.911 | 0.736 | 0.747 | 0.990 | 0.987 | **0.991** | 0.990 |
| Mannequin head | 65 | 0.547 | 0.485 | 0.608 | 0.544 | 0.559 | 0.945 | 0.953 | **0.957** | 0.942 |
| Silicone mask ★ | 119 | 0.507 | 0.424 | 0.799 | 0.646 | 0.654 | 0.922 | 0.928 | **0.933** | 0.888 |
| CelebA-Spoof mixed attacks (unlabelled type) | 3,200 | 0.829 | 0.787 | **0.976** | 0.926 | 0.973 | 0.970 | 0.915 | 0.930 | 0.951 |
| SecondLife unlabelled spoofs | 302 | 0.763 | 0.723 | 0.819 | 0.785 | 0.825 | **0.913** | 0.818 | 0.841 | 0.866 |

What this shows:

- **Silent-Face MiniFASNet models do not detect masks at all.** On paper masks with eye holes or paper outlines they accept 99–100 %, and their AUC there is below 0.5, which is worse than guessing. OpenVINO MN3 does better on masks but accepts 42 % of plain printed photos.
- **fas_hybrid stays below 8 % on every print, replay and paper-mask species**, including the three paper-mask species it never saw in training.
- **Hardest for every model: silicone masks (≥ 31 %), unlabelled SecondLife spoofs (≥ 31 %) and mannequins (≥ 13 %).**

---

## 5. At Each Model's Shipped Threshold

Here each model uses its own `balanced` threshold, frozen on dev, as it would run in production. The last row shows the
user friction that threshold produced on test. Models with a lower APCER *and* a similar or lower BPCER are strictly better.

| Attack type | Frames | MiniFAS V2 | MiniFAS V1SE | OpenVINO MN3 | Legacy ens. | Legacy ens. cal. | ConvNeXt | DINOv2 | ConvNeXt+DINOv2 | **fas_hybrid** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Printed photo | 2,591 | 3.8 | 3.6 | 34.7 | 3.3 | 3.5 | 0.1 | **0.0** | **0.0** | **0.0** |
| Print cut-out | 716 | 19.8 | 16.5 | 31.8 | 18.7 | 20.3 | 4.5 | 3.4 | **3.2** | 3.6 |
| Screen replay | 1,048 | 10.2 | 9.6 | 19.8 | 8.9 | 9.6 | **2.3** | 3.0 | 2.6 | **2.3** |
| Replay/print mix (LCC) | 447 | 22.4 | 15.9 | 20.1 | 12.1 | 13.6 | 6.3 | **2.5** | 2.7 | 4.0 |
| Paper mask ★ | 585 | 86.8 | 89.7 | 47.5 | 89.9 | 83.1 | 1.5 | 0.7 | **0.3** | 5.5 |
| 3D / silicone mask | 266 | 71.1 | 86.1 | 59.4 | 80.1 | 69.9 | 16.5 | 12.4 | **12.0** | 21.4 |
| Unlabelled spoof (CelebA-Spoof, SecondLife) | 3,502 | 37.5 | 41.4 | 19.8 | 34.1 | 23.1 | **9.7** | 18.5 | 17.9 | 18.5 |
| *Genuine users rejected (BPCER) at that threshold* | 7,759 | 15.1 | 17.5 | 6.1 | 11.8 | 4.7 | 10.5 | 13.5 | 10.3 | 5.2 |

Three models land near 5–6 % genuine rejection: `fas_hybrid` (5.2 %), the calibrated legacy ensemble (4.7 %) and OpenVINO MN3 (6.1 %).
At that friction the legacy ensemble accepts 83 % of paper masks and 70 % of 3D masks, and MN3 accepts 48 % and 59 %;
`fas_hybrid` accepts 5.5 % and 21.4 %.
ConvNeXt and DINOv2 alone show lower APCERs here partly because they reject 2–3× more genuine users (10.5 % / 13.5 %).

---

## 6. Trade-off Curves

![DET curves](../reports/figures/bench_det_curves.png)

Each curve covers every possible threshold. **Left (all test frames):** `fas_hybrid` (thick green) is the lowest curve
for BPCER below ~10 %; ConvNeXt is lower above that. All open-source baselines sit far above both. **Right (unseen webcams and
phones):** all models degrade; `fas_hybrid` is lowest for most BPCER values above ~10 %, but no model reaches low APCER at low BPCER there.

---

## 7. Unseen Cameras: the Main Weakness

| Domain (AUC / EER %) | MiniFAS V2 | MiniFAS V1SE | OpenVINO MN3 | Legacy ens. | Legacy ens. cal. | ConvNeXt | DINOv2 | ConvNeXt+DINOv2 | **fas_hybrid** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Seen domains (9 datasets) | 0.8418 / 24.7 | 0.8415 / 24.9 | 0.9114 / 18.0 | 0.9049 / 20.1 | 0.9364 / 14.9 | 0.9740 / **7.8** | 0.9770 / 8.4 | 0.9800 / 8.0 | **0.9806** / 8.2 |
| Unseen webcam + phone (uq_webcam, uq_ondevice) | 0.6634 / 33.4 | 0.7100 / **29.5** | 0.6021 / 43.7 | 0.6817 / 40.8 | 0.7082 / 34.6 | 0.7613 / 32.0 | 0.7344 / 37.1 | 0.7454 / 35.8 | **0.7726** / 33.7 |
| All unseen (+ NUAA) | 0.8191 / 25.3 | 0.7916 / 28.3 | 0.9600 / 9.2 | 0.9189 / 14.2 | 0.9095 / 16.1 | 0.9885 / 3.9 | 0.9903 / 4.2 | **0.9919** / **3.6** | 0.9893 / **3.6** |

With each model's own dev threshold, on unseen webcams and phones (`uq_webcam` + `uq_ondevice`):

| Model | APCER at own dev threshold | BPCER at own dev threshold |
| :--- | :---: | :---: |
| MiniFAS V2 | 80.4 | 8.3 |
| MiniFAS V1SE | 83.0 | 2.5 |
| OpenVINO MN3 | 55.2 | 31.7 |
| Legacy ens. | 82.2 | 2.9 |
| Legacy ens. cal. | 79.4 | 4.2 |
| ConvNeXt | 4.5 | 73.8 |
| DINOv2 | 2.8 | 76.2 |
| ConvNeXt+DINOv2 | 2.7 | 75.8 |
| **fas_hybrid** | 7.5 | 63.7 |

The open-source models keep genuine rejection low there only because they **accept almost every attack (55–83 %)**.
Our models catch most attacks (3–8 % APCER) but **reject 64–76 % of genuine users**, because the score distribution shifts on new
cameras. Ranking quality (AUC) is the best of all models, so the fix is recalibrating the threshold on the target devices,
not retraining ([MODEL_CARD §9](MODEL_CARD.md#9-deployment-checklist)).

---

## 8. Per Dataset

AUC per test dataset (higher is better):

| Dataset | Genuine / attack | MiniFAS V2 | MiniFAS V1SE | OpenVINO MN3 | Legacy ens. | Legacy ens. cal. | ConvNeXt | DINOv2 | ConvNeXt+DINOv2 | **fas_hybrid** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| axon_fas | 10 / 60 | 0.957 | 0.997 | 0.953 | **1.000** | 0.997 | 0.998 | **1.000** | **1.000** | **1.000** |
| casia | 591 / 1,817 | 0.979 | 0.984 | 0.799 | 0.985 | 0.984 | 0.999 | **1.000** | **1.000** | **1.000** |
| celeba | 1,348 / 3,200 | 0.800 | 0.774 | **0.998** | 0.910 | 0.981 | 0.977 | 0.976 | 0.980 | 0.980 |
| lcc | 159 / 447 | 0.946 | 0.950 | 0.943 | 0.962 | 0.971 | 0.990 | 0.988 | 0.992 | **0.996** |
| nuaa (unseen) | 5,105 / 1,748 | **1.000** | **1.000** | 0.989 | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** |
| secondlife | 138 / 550 | 0.718 | 0.737 | 0.486 | 0.671 | 0.662 | 0.853 | 0.857 | 0.865 | **0.883** |
| udp | 51 / 46 | 0.810 | 0.839 | 0.751 | 0.875 | 0.861 | **0.916** | 0.902 | 0.913 | 0.914 |
| uq_ondevice (unseen) | 120 / 345 | 0.502 | 0.602 | 0.612 | 0.637 | 0.605 | **0.859** | 0.771 | 0.790 | 0.804 |
| uq_pair | 117 / 109 | 0.947 | 0.968 | 0.805 | 0.971 | 0.976 | 0.957 | 0.979 | 0.980 | **0.990** |
| uq_webcam (unseen) | 120 / 693 | 0.690 | 0.720 | 0.645 | 0.719 | 0.737 | 0.710 | 0.700 | 0.709 | **0.743** |

Attack-only datasets: APCER % at each model's own dev threshold:

| Dataset | Attacks | MiniFAS V2 | MiniFAS V1SE | OpenVINO MN3 | Legacy ens. | Legacy ens. cal. | ConvNeXt | DINOv2 | ConvNeXt+DINOv2 | **fas_hybrid** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| axon_cut (attacks only) | 60 | 46.7 | 40.0 | **33.3** | 40.0 | 38.3 | 53.3 | 38.3 | 38.3 | 43.3 |
| uq_display (attacks only) | 80 | 25.0 | 18.8 | 1.2 | 10.0 | **0.0** | 11.2 | 8.8 | 7.5 | 8.8 |

OpenVINO MN3 wins on `celeba` because it was **trained on CelebA-Spoof**, so that column is in-domain for MN3.

---

## 9. Multi-Frame Video

Real multi-frame captures only (630 videos (156 genuine / 474 attack)), frame scores pooled with a trimmed mean as `predict_frames` does:

| Model | AUC ↑ | EER ↓ | APCER @ BPCER 5 % ↓ |
| :--- | :---: | :---: | :---: |
| MiniFAS V2 | 0.8693 | 19.2 | 24.3 |
| MiniFAS V1SE | 0.8827 | 17.4 | 24.7 |
| OpenVINO MN3 | 0.8044 | 29.5 | 68.4 |
| Legacy ens. | 0.9086 | 17.3 | 22.6 |
| Legacy ens. cal. | 0.9007 | 18.5 | 23.4 |
| ConvNeXt | 0.9740 | 8.2 | 12.4 |
| DINOv2 | 0.9849 | 6.5 | 11.8 |
| ConvNeXt+DINOv2 | 0.9856 | 6.5 | **11.4** |
| **fas_hybrid** | **0.9885** | **5.7** | 12.2 |

APCER % per attack type at video BPCER = 5 %:

| Attack type | Videos | MiniFAS V2 | MiniFAS V1SE | OpenVINO MN3 | Legacy ens. | Legacy ens. cal. | ConvNeXt | DINOv2 | ConvNeXt+DINOv2 | **fas_hybrid** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Printed photo | 144 | 6.9 | 9.0 | 71.5 | 7.6 | 8.3 | 2.8 | 0.7 | 0.7 | **0.0** |
| Print cut-out | 105 | 16.2 | 16.2 | 66.7 | 16.2 | 17.1 | 6.7 | 5.7 | 5.7 | **4.8** |
| Screen replay | 126 | 10.3 | 11.9 | 61.9 | 7.1 | 7.9 | **6.3** | 11.1 | 10.3 | 9.5 |
| Replay/print mix (LCC) | 39 | 51.3 | 41.0 | 48.7 | 35.9 | 35.9 | 56.4 | 35.9 | 35.9 | **33.3** |
| Paper mask ★ | 50 | 94.0 | 92.0 | 88.0 | 92.0 | 94.0 | **26.0** | 34.0 | 30.0 | 46.0 |
| 3D / silicone mask | 10 | 80.0 | 100.0 | 100.0 | 100.0 | 100.0 | 50.0 | **40.0** | 50.0 | 50.0 |

Video counts are small; 3D/silicone has only 10 videos, so treat those rows as indicative. Forcing BPCER to 5 % on only 156 genuine
videos (most from unseen cameras) pushes every model's threshold up. With the shipped video threshold (`balanced`,
0.2756) `fas_hybrid` accepts 2.0 % of paper-mask and 8.9 % of 3D-mask videos at 14.1 % BPCER
([optimized_results §6–7](../reports/optimized_results.md)).

---

## 10. Size & Speed

CPU, ONNX Runtime 1.26, AMD Ryzen AI 7 350, batch 1, model graph only (no detection), same machine for all.

| Model | File size | CPU latency / frame | APCER @ BPCER 5 % |
| :--- | :---: | :---: | :---: |
| MiniFAS V2 | 1.7 MB | 5 ms | 37.0 % |
| MiniFAS V1SE | 1.7 MB | 5 ms | 40.8 % |
| OpenVINO MN3 | 12.3 MB | 6 ms | 33.3 % |
| Legacy ens. (all three) | 15.8 MB | ~17 ms | 36.5 % |
| ConvNeXt (FP32) | 111.4 MB | 39 ms | 10.0 % |
| DINOv2 (FP32) | 86.7 MB | 49 ms | 11.4 % |
| **fas_hybrid FP16** | **101.2 MB** | **102 ms** | **8.9 %** |
| **fas_hybrid INT8** | **58.9 MB** | **51 ms** | not measured on test (dev ΔAUC −0.001, 0.8 % verdict flips vs FP32) |

The open-source models are 8–20× faster and much smaller, but accept ~4× more attacks. For a once-per-session eKYC
check on a server CPU, ~50–100 ms is usually acceptable. For on-device use the INT8 file is the starting point.

---

## 11. Where fas_hybrid Is Not the Best

Reported for completeness. All of these come from the tables above.

- **Overall AUC/EER:** ConvNeXt alone has 0.9776 / 7.2 % vs. 0.9723 / 7.8 %. fas_hybrid was selected on dev for its low-friction behaviour (§2, §6).
- **Silicone masks** (38.7 % vs. 31.1 % for ConvNeXt+DINOv2), **mannequins** (15.4 % vs. 13.8 %), **paper outlines** (6.7 % vs. 0.4 %) and **full paper masks** (7.9 % vs. 6.1 %). Adding MiniFAS V1SE helps replays and prints but slightly hurts some mask species.
- **Unseen phone camera `uq_ondevice`:** ConvNeXt alone has AUC 0.859 vs. 0.804.
- **CelebA-Spoof:** OpenVINO MN3 has AUC 0.998 vs. 0.980 (in-domain for MN3).
- **Video, paper masks at BPCER 5 %:** ConvNeXt accepts 26 % of videos vs. 46 % (50 videos; see §9 caveat).

---

## 12. Visual Examples

Unlike black-box liveness scripts that emit only a raw probability, `fas-service` exposes full geometric, quality, per-model, and attack-class telemetry at every stage of the pipeline.

### 12.1 Verbose Pipeline Anatomy (Landmarks, Multi-Scale Crops & Calibration)

![Verbose Pipeline Anatomy](../reports/figures/visual_pipeline_anatomy.png)

Each image goes through four transparent, inspectable stages (reproducible via `uv run python scripts/generate_visual_showcase.py`):

1. **5-Point Landmark & Quality Telemetry**: YuNet extracts the face box plus 5 facial landmarks (`right eye`, `left eye`, `nose`, `right mouth`, `left mouth`) used to compute in-plane **roll** (`roll_deg`) and horizontal **yaw** (`yaw_ratio`), alongside minimum face side, Laplacian blur sharpness, grayscale brightness, and `n_faces` count.
2. **Concentric Multi-Scale Spatial Context**: Instead of relying on a single crop scale, `hybrid_ens` inspects **`1.5x`** (micro-texture on facial skin), **`2.5x`** (head contour & mask boundaries), and **`4.0x`** (screen bezels & paper edges).
3. **Zero-Skew Cropping**: `ConvNeXt-Tiny` and `DINOv2-Small` receive `224×224` RGB crops via unified `context_crop()`, while `MiniFASNet V1SE` uses its native `80×80` BGR crop.
4. **Calibrated Logit-Stacking & Attack Telemetry**: Look at Row 2 (`3D Mask Attack`): `MiniFASNet V1SE` alone (`p=0.106`) and the legacy baseline (`p=0.010`) are completely fooled, whereas `ConvNeXt 1.5x` (`0.961`) and `DINOv2 2.5x` (`0.989`) flag the mask decisively—raising `hybrid_ens` to **`p=0.963` (`SPOOF`)** while the auxiliary head identifies **`mask3d: 92.2%`**.

### 12.2 Real Untouched Test Gallery: Legacy Baseline vs. `hybrid_ens` + Quality Gate

![Real Inference Comparison: Legacy vs hybrid_ens](../reports/figures/visual_before_after_cases.png)

- **Case 1 (Bona Fide Live)**: Legacy stalls in `UNCERTAIN` (`p=0.181`, false retry); `hybrid_ens` passes cleanly as **`LIVE`** (`p=0.031`, `live: 96%`).
- **Case 2 (Zero-Shot Paper Mask on Unseen Mobile)**: Legacy accepts as `LIVE` (`p=0.131`); `hybrid_ens` catches it (**`SPOOF`, `p=0.930`**) despite zero paper-mask samples in training.
- **Cases 3 & 4 (3D Mask & Mannequin)**: Legacy fails completely (`p=0.010` / `0.002` → `LIVE`); `hybrid_ens` catches both at **`p=0.963`** and **`p=0.982`** (`mask3d` top class `92%` / `87%`).
- **Case 5 (Print Cutout)**: Legacy misses as `UNCERTAIN` (`p=0.185`); `hybrid_ens` rejects at **`p=0.996`** (`print_cut: 87%`).
- **Case 6 (Multi-Face Attack)**: Legacy scores only the largest face box and ignores the second face; `fas-service` detects `n_faces=2` and blocks via **Quality Gate** (`UNCERTAIN`, `reasons=['multi_face']`).


---

---

## 13. Precision Variants of the Split Models

Measured on a **500-frame stratified `dev` benchmark** (`100` frames/group across `celeba`, `casia`, `lcc`, `secondlife`, and `ponsel`, `seed=42`, ONNX Runtime `CPUExecutionProvider`; see [reports/quantization_benchmark.json](../reports/quantization_benchmark.json)):

| Precision | ConvNeXt / DINOv2 / Total | CPU Latency B=1 (`ms`) | CPU Latency B=8 (`ms/img`) | `hybrid_ens` Dev AUC (`ΔAUC`) | Dev EER | `mean\|Δp\|` | Flip `@0.3921` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **FP32** (default) | `111.40` + `86.66` = **`198.06 MB`** | `76.4` + `68.8` | `51.6` + `66.2` | `0.9865` (`+0.0000`) | `4.40%` | `0.0000` | `0.0%` |
| **FP16** (balanced) | `55.87` + `43.54` = **`99.41 MB`** (`-49.8%`) | `72.5` + `67.6` | `49.3` + `65.2` | `0.9865` (`+0.0000`) | `4.40%` | `0.00005` | `0.0%` |
| **INT8** (CPU / compact) | `33.99` + `23.24` = **`57.23 MB`** (`-71.1%`) | `46.9` + `31.0` | `29.6` + `30.4` | `0.9854` (`-0.0011`) | `4.80%` | `0.0081` | `0.8%` |

- **How quantization is built**: FP16 stores `>=2D` weight tensors in IEEE FP16 with prepended `Cast->FP32` nodes so every CPU/GPU ONNX Runtime execution provider runs cleanly with zero verdict flips. INT8 applies ONNX Runtime per-channel dynamic `QInt8` quantization to `MatMul` and `Gemm` layers, deliberately skipping depthwise/stem `ConvInteger` kernels that degrade CPU latency.

---

## 14. Caveats for Comparing with Other Numbers

- **Not comparable to paper leaderboards.** Published FAS results (OULU-NPU protocols, CASIA↔Replay cross-tests, etc.) use other splits and metrics. The numbers here only compare models on this repository's test set.
- **Open-source models are used as released**, with their original crops. They were not fine-tuned on our data. That is a fair test of what you would get by dropping them in, but not of what their architectures could reach after retraining.
- **Our models saw the training splits of 9 of the 12 test datasets** (different subjects and videos). The unseen-dataset rows (§7, §8) are the honest estimate for a new deployment.
- **Small subsets** (mannequin n=65, 3D mask n=82, video masks) have wide confidence intervals; see `reports/benchmark_compare.json` for the k/n counts and Wilson intervals of every cell.
- Earlier figures in [`reports/baseline_results.md`](../reports/baseline_results.md) came from an older test split and are superseded by this page.
