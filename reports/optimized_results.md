# Laporan Optimasi FAS: Baseline Lama vs Model Fine-Tuned + Kalibrasi Logit

*Dibuat otomatis oleh `scripts/calibrate_ensemble.py` pada 2026-12-02 17:41. Seluruh kalibrasi, bobot stacking, pemilihan kandidat, dan ambang operasi diturunkan **hanya dari dev**; test dievaluasi satu kali dengan parameter beku.*

## 1. Ringkasan

- **Pemenang (dipilih dari dev)**: `hybrid_ens` (rata-rata EER video dev 5 grup = 3.48%).
- **Test keseluruhan, frame**: AUC 0.9265 → **0.9723** (+0.0458); EER 15.63% → **7.76%** (-7.88 poin).
- **Test keseluruhan, video (trimmed-mean)**: AUC 0.8879 → **0.9716**; EER 19.76% → **9.90%** (-9.86 poin).
- **Domain tak terlihat tanpa NUAA** (`uq_webcam`+`uq_ondevice`, frame): AUC 0.6817 / EER 40.79% → **0.7726 / 33.69%**. Angka laporan lama untuk set yang sama: 0.6590 / 42.40%.
- **Domain tak terlihat semua** (+`nuaa`, frame): AUC 0.9189 / EER 14.18% → **0.9893 / 3.58%**.
- **Peringatan domain tak terlihat**: pada ambang `balanced` beku dari dev, `hybrid_ens` menolak pengguna asli (BPCER) sebesar 63.7% [57.5–69.6] pada `uq_webcam`+`uq_ondevice` (APCER 7.5%). Perbaikan EER/AUC di sana nyata tetapi **belum cukup untuk dipakai tanpa adaptasi domain**; ambang dev tidak transferabel ke domain ini.
- Informasi pasca-hoc (TIDAK dipakai untuk seleksi): kandidat dengan EER test frame terendah adalah `convnext_only` (7.23%) dan dengan EER unseen-tanpa-NUAA terendah `convnext_only` (32.03%); pemenang dev `hybrid_ens` bukan yang terbaik di semua metrik test. Selisih antar kandidat fine-tuned kecil dibanding selisihnya terhadap baseline lama.
- Catatan kejujuran: dev dipakai untuk melatih/memilih checkpoint (model fine-tuned), mem-fit kalibrasi, dan memilih kandidat, sehingga EER dev **optimistis**. Hanya angka test yang boleh dibaca sebagai estimasi generalisasi.

## 2. Seleksi kandidat (hanya dev)

Peringkat berdasarkan rata-rata EER video (mean-pooling) di 5 grup dev; tie-break: rata-rata BPCER@APCER=5% lalu AUC.

| Peringkat | Kandidat | Rata-rata EER dev | Rata-rata BPCER@APCER5 dev | Rata-rata AUC dev |
|:---|:---:|:---:|:---:|:---:|
| 1 | `hybrid_ens` ← **dipilih** | 3.48% | 8.79% | 0.9835 |
| 2 | `dinov2_only` | 4.37% | 12.30% | 0.9820 |
| 3 | `finetuned_ens` | 6.41% | 11.35% | 0.9815 |
| 4 | `convnext_only` | 9.93% | 19.68% | 0.9350 |
| 5 | `legacy_baseline_calibrated` | 10.22% | 25.98% | 0.9225 |
| 6 | `legacy_baseline_raw` | 12.30% | 29.91% | 0.9210 |

Bobot hasil fit (dev, berbobot seimbang-grup):

| Model | Temperature (T) | Bias | Catatan |
|:---|:---:|:---:|:---:|
| `fas_convnext_tiny_s15` | 1.1456 | +1.0444 | cal_logit = logit_mentah / T + bias |
| `fas_dinov2_s_s25` | 0.6564 | +1.3033 | cal_logit = logit_mentah / T + bias |
| `minifas_v1se` | 2.9854 | +0.4550 | cal_logit = logit_mentah / T + bias |
| `minifas_v2` | 2.8921 | +0.3785 | cal_logit = logit_mentah / T + bias |
| `mn3` | 3.8260 | -0.3631 | cal_logit = logit_mentah / T + bias |

| Kandidat | Model | Bobot stacking | Bias stacking |
|:---|:---:|:---:|:---:|
| `convnext_only` | fas_convnext_tiny_s15 | 1.000 | +0.000 |
| `dinov2_only` | fas_dinov2_s_s25 | 1.000 | +0.000 |
| `finetuned_ens` | fas_convnext_tiny_s15, fas_dinov2_s_s25 | 0.172, 0.907 | +0.047 |
| `hybrid_ens` | fas_convnext_tiny_s15, fas_dinov2_s_s25, minifas_v1se | 0.216, 0.791, 0.509 | +0.126 |
| `legacy_baseline_calibrated` | minifas_v2, minifas_v1se, mn3 | 0.507, 0.383, 0.658 | +0.063 |
| `legacy_baseline_raw` | s_minifas_v2, s_minifas_v1se, s_mn3 | 0.10, 0.70, 0.20 (ruang probabilitas) | — |

## 3. Perbandingan Test Keseluruhan (semua kandidat)

**Tingkat frame**

| Kandidat | AUC | EER | BPCER@APCER5% | BPCER@APCER1% | n (bona fide/serangan) |
|:---|:---:|:---:|:---:|:---:|:---:|
| `legacy_baseline_raw` | 0.9265 | 15.63% | 31.07% | 72.69% | 7759/9155 |
| `legacy_baseline_calibrated` | 0.9446 | 11.58% | 36.11% | 78.88% | 7759/9155 |
| `convnext_only` | 0.9776 | 7.23% | 11.25% | 27.92% | 7759/9155 |
| `dinov2_only` | 0.9574 | 9.24% | 35.20% | 78.32% | 7759/9155 |
| `finetuned_ens` | 0.9646 | 8.53% | 28.32% | 70.61% | 7759/9155 |
| `hybrid_ens` ★ | 0.9723 | 7.76% | 20.31% | 50.81% | 7759/9155 |

**Tingkat video — mean pooling**

| Kandidat | AUC | EER | BPCER@APCER5% | BPCER@APCER1% | n (bona fide/serangan) |
|:---|:---:|:---:|:---:|:---:|:---:|
| `legacy_baseline_raw` | 0.8873 | 19.93% | 34.33% | 69.63% | 1666/4225 |
| `legacy_baseline_calibrated` | 0.9419 | 12.24% | 23.77% | 68.73% | 1666/4225 |
| `convnext_only` | 0.9665 | 9.18% | 15.91% | 32.59% | 1666/4225 |
| `dinov2_only` | 0.9654 | 10.46% | 18.19% | 45.50% | 1666/4225 |
| `finetuned_ens` | 0.9699 | 10.08% | 15.61% | 35.95% | 1666/4225 |
| `hybrid_ens` ★ | 0.9715 | 10.14% | 15.91% | 33.49% | 1666/4225 |

**Tingkat video — trimmed-mean pooling (default pipeline)**

| Kandidat | AUC | EER | BPCER@APCER5% | BPCER@APCER1% | n (bona fide/serangan) |
|:---|:---:|:---:|:---:|:---:|:---:|
| `legacy_baseline_raw` | 0.8879 | 19.76% | 34.63% | 69.27% | 1666/4225 |
| `legacy_baseline_calibrated` | 0.9417 | 12.29% | 23.53% | 68.55% | 1666/4225 |
| `convnext_only` | 0.9664 | 9.18% | 15.91% | 32.41% | 1666/4225 |
| `dinov2_only` | 0.9656 | 10.44% | 17.95% | 45.44% | 1666/4225 |
| `finetuned_ens` | 0.9701 | 10.08% | 15.25% | 35.89% | 1666/4225 |
| `hybrid_ens` ★ | 0.9716 | 9.90% | 15.97% | 33.43% | 1666/4225 |

**Tingkat video sungguhan — hanya `vid` dengan >= 2 frame (`true_video_only_test`), trimmed-mean pooling**

| Kandidat | AUC | EER | BPCER@APCER5% | BPCER@APCER1% | n vid (bona fide/serangan) |
|:---|:---:|:---:|:---:|:---:|:---:|
| `legacy_baseline_raw` | 0.9086 | 17.30% | 57.69% | 77.56% | 156/474 |
| `legacy_baseline_calibrated` | 0.9007 | 18.47% | 67.31% | 95.51% | 156/474 |
| `convnext_only` | 0.9740 | 8.18% | 10.26% | 17.95% | 156/474 |
| `dinov2_only` | 0.9849 | 6.48% | 8.97% | 12.82% | 156/474 |
| `finetuned_ens` | 0.9856 | 6.48% | 8.33% | 13.46% | 156/474 |
| `hybrid_ens` ★ | 0.9885 | 5.73% | 5.77% | 14.74% | 156/474 |

Hanya 630 dari 5891 `vid` test punya >= 2 frame; sisanya (celeba, secondlife, dan selfie 1-frame di dataset campuran) dikeluarkan karena pooling tidak bermakna untuk 1 frame. Lihat §7 untuk rincian frame per `vid`.

## 4. Lintas Domain (frame dan video trimmed-mean)

**Tingkat frame**

| Kandidat | Seen AUC | Seen EER | Unseen tanpa NUAA AUC | Unseen tanpa NUAA EER | Unseen semua AUC | Unseen semua EER |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| `legacy_baseline_raw` | 0.9049 | 20.12% | 0.6817 | 40.79% | 0.9189 | 14.18% |
| `legacy_baseline_calibrated` | 0.9364 | 14.91% | 0.7082 | 34.58% | 0.9095 | 16.11% |
| `convnext_only` | 0.9740 | 7.79% | 0.7613 | 32.03% | 0.9885 | 3.91% |
| `dinov2_only` | 0.9770 | 8.45% | 0.7344 | 37.09% | 0.9903 | 4.23% |
| `finetuned_ens` | 0.9800 | 8.04% | 0.7454 | 35.84% | 0.9919 | 3.55% |
| `hybrid_ens` ★ | 0.9806 | 8.20% | 0.7726 | 33.69% | 0.9893 | 3.58% |

**Tingkat video (trimmed-mean)**

| Kandidat | Seen AUC | Seen EER | Unseen tanpa NUAA AUC | Unseen tanpa NUAA EER | Unseen semua AUC | Unseen semua EER |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| `legacy_baseline_raw` | 0.8893 | 19.93% | 0.6889 | 40.00% | 0.8232 | 26.67% |
| `legacy_baseline_calibrated` | 0.9450 | 11.84% | 0.7283 | 30.00% | 0.8135 | 22.59% |
| `convnext_only` | 0.9681 | 9.07% | 0.7794 | 30.00% | 0.9172 | 13.70% |
| `dinov2_only` | 0.9686 | 10.00% | 0.7411 | 34.72% | 0.9210 | 17.78% |
| `finetuned_ens` | 0.9729 | 9.51% | 0.7567 | 34.72% | 0.9263 | 17.78% |
| `hybrid_ens` ★ | 0.9735 | 9.63% | 0.7872 | 34.72% | 0.9327 | 17.78% |

`seen` = celeba, casia, lcc, secondlife, uq_pair, udp, axon_cut, uq_display, axon_fas. `unseen_no_nuaa` = uq_webcam + uq_ondevice (dapat dibandingkan dengan laporan lama). `unseen_all` menambah nuaa.

## 5. Per Dataset Test — Baseline Lama vs Pemenang (ambang `balanced` beku dari dev, tingkat frame)

| Dataset | n (BF/atk) | AUC lama | AUC baru | EER lama | EER baru | BPCER@APCER5 baru | APCER baru @balanced (CI95) | BPCER baru @balanced (CI95) | FTA |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| axon_cut | 0/60 | — | — | — | — | — | 43.3% [31.6–55.9] | — | 0.00% |
| axon_fas | 10/60 | 1.0000 | 1.0000 | 0.00% | 0.00% | 0.00% | 0.0% [0.0–6.0] | 0.0% [0.0–27.8] | 0.00% |
| casia | 591/1817 | 0.9852 | 0.9999 | 6.24% | 0.50% | 0.00% | 0.1% [0.0–0.3] | 1.9% [1.0–3.3] | 0.00% |
| celeba | 1348/3200 | 0.9099 | 0.9796 | 17.72% | 9.14% | 12.83% | 17.0% [15.7–18.3] | 3.2% [2.4–4.3] | 0.11% |
| lcc | 159/447 | 0.9620 | 0.9955 | 10.72% | 2.49% | 1.89% | 4.0% [2.6–6.3] | 1.9% [0.6–5.4] | 0.00% |
| nuaa | 5105/1748 | 1.0000 | 1.0000 | 0.00% | 0.00% | 0.00% | 0.0% [0.0–0.2] | 3.0% [2.5–3.5] | 0.00% |
| secondlife | 138/550 | 0.6714 | 0.8825 | 40.65% | 17.42% | 50.72% | 22.0% [18.7–25.6] | 14.5% [9.6–21.3] | 6.01% |
| udp | 51/46 | 0.8751 | 0.9139 | 25.79% | 19.59% | 49.02% | 19.6% [10.7–33.2] | 11.8% [5.5–23.4] | 3.00% |
| uq_display | 0/80 | — | — | — | — | — | 8.8% [4.3–17.0] | — | 4.76% |
| uq_ondevice | 120/345 | 0.6367 | 0.8037 | 41.00% | 28.37% | 60.83% | 4.9% [3.1–7.7] | 62.5% [53.6–70.6] | 3.12% |
| uq_pair | 117/109 | 0.9711 | 0.9896 | 8.40% | 6.20% | 8.55% | 0.0% [0.0–3.4] | 16.2% [10.6–24.0] | 5.04% |
| uq_webcam | 120/693 | 0.7192 | 0.7434 | 37.51% | 34.89% | 75.83% | 8.8% [6.9–11.1] | 65.0% [56.1–72.9] | 3.21% |

Dataset satu-kelas (mis. `axon_cut`, `uq_display`: hanya serangan) tidak punya AUC/EER; hanya APCER yang bermakna. Nilai Wilson CI lebar untuk n kecil — jangan membaca selisih kecil pada dataset kecil sebagai perbaikan nyata.

## 6. Per Jenis Serangan (APCER, tingkat frame) — Test

**APCER pada ambang `balanced` beku dari dev (masing-masing kandidat memakai ambangnya sendiri)**

| Jenis serangan | n | Baseline lama | `hybrid_ens` baru |
|:---|:---:|:---:|:---:|
| replay | 1048 | 8.9% [7.3–10.7] | 2.3% [1.5–3.4] |
| print | 2591 | 3.3% [2.7–4.1] | 0.0% [0.0–0.1] |
| print_cut | 716 | 18.7% [16.0–21.7] | 3.6% [2.5–5.3] |
| paper_mask | 585 | 89.9% [87.2–92.1] | 5.5% [3.9–7.6] |
| mask3d | 266 | 80.1% [74.9–84.4] | 21.4% [16.9–26.7] |
| replay_print | 447 | 12.1% [9.4–15.4] | 4.0% [2.6–6.3] |
| spoof | 3502 | 34.1% [32.5–35.7] | 18.5% [17.2–19.8] |

**APCER pada ambang EER test keseluruhan (sebanding dengan `baseline_results.md` lama)**

| Jenis serangan | n | Baseline lama | `hybrid_ens` baru |
|:---|:---:|:---:|:---:|
| replay | 1048 | 5.7% [4.5–7.3] | 1.8% [1.2–2.8] |
| print | 2591 | 2.4% [1.8–3.0] | 0.0% [0.0–0.1] |
| print_cut | 716 | 15.2% [12.8–18.0] | 3.2% [2.1–4.8] |
| paper_mask | 585 | 79.5% [76.0–82.6] | 2.9% [1.8–4.6] |
| mask3d | 266 | 60.2% [54.2–65.8] | 18.8% [14.6–23.9] |
| replay_print | 447 | 4.7% [3.1–7.1] | 2.7% [1.5–4.6] |
| spoof | 3502 | 15.8% [14.7–17.1] | 16.8% [15.6–18.1] |

**Fokus serangan sulit (tingkat video trimmed-mean, ambang `balanced` beku)**

| Jenis serangan | n video | Baseline lama | `hybrid_ens` baru |
|:---|:---:|:---:|:---:|
| paper_mask | 50 | 90.0% [78.6–95.7] | 2.0% [0.4–10.5] |
| mask3d | 157 | 84.1% [77.5–89.0] | 8.9% [5.4–14.4] |
| print_cut | 105 | 11.4% [6.7–18.9] | 1.9% [0.5–6.7] |
| print | 178 | 7.3% [4.3–12.1] | 0.0% [0.0–2.1] |
| replay | 194 | 8.2% [5.1–13.0] | 3.6% [1.8–7.3] |

## 7. Agregasi Video vs Frame

Level `video_*` = pooling per-frame **per `vid`** (kunci pengelompokan di indeks data), bukan selalu video sungguhan. Jumlah frame (dengan wajah terdeteksi) per `vid` pada split test:

| Dataset | n vid | n frame | frame/vid min | median | rata-rata | maks | vid dgn >= 2 frame | vid 1-frame |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| axon_cut | 5 | 60 | 12 | 12 | 12.0 | 12 | 5 | 0 |
| axon_fas | 15 | 70 | 1 | 1 | 4.7 | 12 | 5 | 10 |
| casia | 360 | 2408 | 1 | 7 | 6.7 | 19 | 359 | 1 |
| celeba | 4548 | 4548 | 1 | 1 | 1.0 | 1 | 0 | 4548 |
| lcc | 48 | 606 | 2 | 10 | 12.6 | 86 | 48 | 0 |
| nuaa | 70 | 6853 | 23 | 25 | 97.9 | 492 | 70 | 0 |
| secondlife | 688 | 688 | 1 | 1 | 1.0 | 1 | 0 | 688 |
| udp | 11 | 97 | 1 | 12 | 8.8 | 12 | 8 | 3 |
| uq_display | 7 | 80 | 10 | 12 | 11.4 | 12 | 7 | 0 |
| uq_ondevice | 40 | 465 | 6 | 12 | 11.6 | 12 | 40 | 0 |
| uq_pair | 29 | 226 | 1 | 11 | 7.8 | 12 | 19 | 10 |
| uq_webcam | 70 | 813 | 1 | 12 | 11.6 | 12 | 69 | 1 |

- **Tepat 1 frame per `vid`** (level video = level frame): `celeba`, `secondlife`.
- **Selalu >= 2 frame per `vid`** (urutan frame / sesi): `axon_cut` (median 12), `lcc` (median 10), `nuaa` (median 25), `uq_display` (median 12), `uq_ondevice` (median 12).
- **Campuran** (sebagian video multi-frame, sebagian selfie 1-frame): `axon_fas` (5 vid >= 2 frame, 10 vid 1-frame), `casia` (359 vid >= 2 frame, 1 vid 1-frame), `udp` (8 vid >= 2 frame, 3 vid 1-frame), `uq_pair` (19 vid >= 2 frame, 10 vid 1-frame), `uq_webcam` (69 vid >= 2 frame, 1 vid 1-frame).

Karena itu pooling video memengaruhi juga `casia`, `lcc`, `nuaa`, dan sebagian `uq_pair`/`udp`/`axon_fas`, bukan hanya dataset video murni; sebaliknya `celeba` dan `secondlife` (1 frame/`vid`) tidak berubah oleh pooling. Metrik `video_*` di atas = *pooled `vid`-level* (campuran); metrik video sungguhan ada pada blok `true_video_only_test` (hanya `vid` >= 2 frame) di bawah.

| Kandidat | Level | AUC test | EER test | BPCER@APCER5 | AUC unseen tanpa NUAA | EER unseen tanpa NUAA |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| `legacy_baseline_raw` | frame | 0.9265 | 15.63% | 31.07% | 0.6817 | 40.79% |
| `legacy_baseline_raw` | video_mean | 0.8873 | 19.93% | 34.33% | 0.7089 | 40.00% |
| `legacy_baseline_raw` | video_trimmed_mean | 0.8879 | 19.76% | 34.63% | 0.6889 | 40.00% |
| `hybrid_ens` | frame | 0.9723 | 7.76% | 20.31% | 0.7726 | 33.69% |
| `hybrid_ens` | video_mean | 0.9715 | 10.14% | 15.91% | 0.8028 | 34.17% |
| `hybrid_ens` | video_trimmed_mean | 0.9716 | 9.90% | 15.97% | 0.7872 | 34.72% |

**`true_video_only_test` — hanya `vid` dengan >= 2 frame (video sungguhan), test, ambang beku dari dev:**

| Kandidat | Level | n vid (BF/atk) | AUC test | EER test | BPCER@APCER5 | AUC unseen tanpa NUAA | EER unseen tanpa NUAA |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `legacy_baseline_raw` | video_mean | 156/474 | 0.9085 | 17.30% | 58.33% | 0.7056 | 40.22% |
| `legacy_baseline_raw` | video_trimmed_mean | 156/474 | 0.9086 | 17.30% | 57.69% | 0.6854 | 40.22% |
| `hybrid_ens` | video_mean | 156/474 | 0.9893 | 5.73% | 5.77% | 0.8006 | 34.35% |
| `hybrid_ens` | video_trimmed_mean | 156/474 | 0.9885 | 5.73% | 5.77% | 0.7848 | 34.92% |

`hybrid_ens` pada ambang video `balanced` (0.2756), hanya video sungguhan: APCER 1.5% [0.7–3.0], BPCER 14.1% [9.5–20.4].

## 8. Titik Operasi (diturunkan dari dev berbobot seimbang-grup; polaritas benar)

`skor >= ambang` ⇒ spoof. **Ambang lebih RENDAH = lebih ketat anti-spoof** (APCER turun, BPCER naik); ambang lebih TINGGI = lebih nyaman bagi pengguna asli. Syarat polaritas: `strict_security <= balanced <= ekyc_convenience`.

**Pemenang `hybrid_ens` — level frame**

| Mode | Ambang spoof | Margin ragu | APCER dev | BPCER dev | APCER test | BPCER test | ACER test | APCER unseen* | BPCER unseen* |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| strict_security | 0.3506 | ±0.080 | 5.0% | 6.5% | 8.4% | 6.3% | 7.3% | 6.0% | 67.1% |
| balanced | 0.3921 | ±0.080 | 6.2% | 6.2% | 8.8% | 5.2% | 7.0% | 7.5% | 63.7% |
| ekyc_convenience | 0.4245 | ±0.080 | 6.8% | 4.9% | 9.1% | 4.7% | 6.9% | 7.9% | 59.6% |
| very_strict_apcer1 | 0.1003 | ±0.080 | 1.0% | 19.6% | 2.1% | 37.6% | 19.8% | 1.4% | 77.5% |

**Pemenang `hybrid_ens` — level video_trimmed_mean**

| Mode | Ambang spoof | Margin ragu | APCER dev | BPCER dev | APCER test | BPCER test | ACER test | APCER unseen* | BPCER unseen* |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| strict_security | 0.2407 | ±0.080 | 4.0% | 5.9% | 13.2% | 7.0% | 10.1% | 4.4% | 75.0% |
| balanced | 0.2756 | ±0.080 | 5.3% | 5.3% | 13.9% | 6.2% | 10.1% | 5.6% | 75.0% |
| ekyc_convenience | 0.3203 | ±0.080 | 5.4% | 5.0% | 14.8% | 5.3% | 10.1% | 5.6% | 65.0% |
| very_strict_apcer1 | 0.1003 | ±0.080 | 1.0% | 18.5% | 3.9% | 17.2% | 10.5% | 1.1% | 80.0% |

**Penerapan di `config.yaml`**: titik operasi level `frame` → `ensemble.operating_points` (dipakai `check()` / endpoint gambar tunggal); titik operasi level `video_trimmed_mean` → `ensemble.video_operating_points` (dipakai `check_frames()` / `check_video_bytes()` / endpoint video dan frames). Skor ter-pool lebih rendah daripada skor frame, sehingga ambang video lebih rendah; memakai ambang frame untuk video akan terlalu longgar. Pool `trimmed_mean` adalah default (`video_pooling`).

\* unseen = uq_webcam + uq_ondevice. Titik `ekyc_convenience`/`strict_security` bisa terjepit ke ambang EER bila EER dev < 5% (lihat `clamped_to_eer` di `calibration.json`). Pada domain tak terlihat, APCER/BPCER bisa jauh lebih buruk daripada target dev — ambang dev tidak otomatis transferabel.

**Baseline lama pada ambang `config.yaml` lama (0.25)**: 

| Level | APCER test | BPCER test | ACER test | APCER unseen* | BPCER unseen* |
|:---|:---:|:---:|:---:|:---:|:---:|
| frame | 23.6% | 12.4% | 18.0% | 80.4% | 2.9% |
| video_trimmed_mean | 30.8% | 16.9% | 23.9% | 82.2% | 0.0% |

## 9. Failure-to-Acquire (FTA) — tidak ada wajah terdeteksi

FTA dihitung dari semua baris sebelum filter `face == 1`. Skor PAD hanya dihitung untuk frame yang wajahnya terdeteksi; FTA adalah kegagalan akuisisi (pengguna diminta mengulang), bukan keputusan PAD, tetapi tetap harus dilaporkan.

| Dataset (test) | Total baris | Wajah ok | FTA | FTA rate | FTA live | FTA spoof |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| axon_cut | 60 | 60 | 0 | 0.00% | 0/0 | 0/60 |
| axon_fas | 70 | 70 | 0 | 0.00% | 0/10 | 0/60 |
| casia | 2408 | 2408 | 0 | 0.00% | 0/591 | 0/1817 |
| celeba | 4553 | 4548 | 5 | 0.11% | 0/1348 | 5/3205 |
| lcc | 606 | 606 | 0 | 0.00% | 0/159 | 0/447 |
| nuaa | 6853 | 6853 | 0 | 0.00% | 0/5105 | 0/1748 |
| secondlife | 732 | 688 | 44 | 6.01% | 2/140 | 42/592 |
| udp | 100 | 97 | 3 | 3.00% | 1/52 | 2/48 |
| uq_display | 84 | 80 | 4 | 4.76% | 0/0 | 4/84 |
| uq_ondevice | 480 | 465 | 15 | 3.12% | 0/120 | 15/360 |
| uq_pair | 238 | 226 | 12 | 5.04% | 1/118 | 11/120 |
| uq_webcam | 840 | 813 | 27 | 3.21% | 0/120 | 27/720 |
| **Total test** | 17024 | 16914 | 110 | 0.65% | 4/7763 | 106/9261 |

Dev: 6440 baris, 6390 wajah ok, FTA 50 (0.78%).

## 10. Klasifikasi Jenis Serangan (kepala multi-tugas, test)

| Model | n serangan berlabel | Akurasi 6-kelas | Recall serangan≠live | replay | print | print_cut | paper_mask | mask3d |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `fas_convnext_tiny_s15` | 5206 | 71.0% | 92.6% | 89.6% (n=1048) | 84.6% (n=2591) | 53.9% (n=716) | 0.0% (n=585) | 67.3% (n=266) |
| `fas_dinov2_s_s25` | 5206 | 72.5% | 91.5% | 84.1% (n=1048) | 92.7% (n=2591) | 43.4% (n=716) | 0.0% (n=585) | 67.7% (n=266) |

Hanya sebagai sinyal tambahan (`attack_probs`); keputusan live/spoof tetap dari logit liveness yang dikalibrasi. Recall `paper_mask` = 0% menunjukkan kepala jenis serangan **tidak boleh diandalkan** untuk mengenali topeng kertas, walau kepala liveness mendeteksinya.

## 11. Verifikasi Paritas & Integritas Data

- ONNX (ORT CPU, `TimmONNX.predict_batch`) vs PyTorch FP32 GPU, `fas_convnext_tiny_s15`, 200 crop acak: max|Δ liveness_logit| = **5.13e-06** (lulus, batas 1e-3).
- ONNX (ORT CPU, `TimmONNX.predict_batch`) vs PyTorch FP32 GPU, `fas_dinov2_s_s25`, 200 crop acak: max|Δ liveness_logit| = **2.88e-05** (lulus, batas 1e-3).
- Citra penuh (FaceDetector + `TimmONNX.spoof_prob`) vs crop-cache 336 px, `fas_convnext_tiny_s15`, 50 citra: mean|Δp| = **0.0247** (maks 0.1351), korelasi prob = 0.9945, korelasi logit = 0.9955; selisih bbox maks vs indeks = 0.00 px.
- Citra penuh (FaceDetector + `TimmONNX.spoof_prob`) vs crop-cache 336 px, `fas_dinov2_s_s25`, 50 citra: mean|Δp| = **0.0197** (maks 0.2878), korelasi prob = 0.9921, korelasi logit = 0.9955; selisih bbox maks vs indeks = 0.00 px.
- Rumus stacking `FASPipeline._ensemble` vs `LogisticRegression.predict_proba`: selisih maks = 2.22e-16 (semua kandidat ter-stack).
- Skor baseline hilang (NaN) pada baris `face == 1`: {'s_minifas_v2': 0, 's_minifas_v1se': 0, 's_mn3': 0}.  Logit baseline = `prob_to_logit(s)` (klip ε=1e-6 ⇒ |logit| ≤ 13.8).

## 12. Batasan & Peringatan

- **Optimisme dev**: model fine-tuned memilih checkpoint di dev, dan stacker/kalibrasi di-fit di dev; peringkat kandidat di dev bias ke model yang dilatih untuknya. Test (frozen) adalah satu-satunya estimasi jujur.
- **Komposisi test**: nuaa (6.853) dan celeba (4.548) mendominasi hitungan frame; metrik 'keseluruhan' tidak sama dengan performa pada distribusi eKYC ponsel. Gunakan angka per dataset/unseen.
- **n kecil**: `udp`, `axon_*`, `uq_display`, `uq_pair` hanya puluhan–ratusan frame; lihat CI Wilson.
- **Tingkat video** memakai pooling probabilitas per-frame (mean / trimmed-mean 20%) persis `FASPipeline`; dataset gambar tunggal tidak diuntungkan pooling.
- **Ambang tidak transferabel penuh**: ambang dev (domain terlihat) menghasilkan APCER/BPCER test yang bisa jauh dari target 5%; ini temuan, bukan bug.
- **Serangan mask** (`paper_mask`, `mask3d`) berasal dari sedikit subjek/sesi; perbaikan harus dibaca bersama CI.
- Pemenang `hybrid_ens` **sudah aktif di `config.yaml`**: `ensemble.operating_points` (level frame) dipakai `check()` / endpoint gambar tunggal, `ensemble.video_operating_points` (level `video_trimmed_mean`) dipakai `check_frames()` / `check_video_bytes()` / endpoint video. Semua nilai bersumber dari `reports/calibration.json` → `suggested_config`; `ensemble.require_all_models: true` menolak (HTTP 503) hasil dari ensemble yang tidak lengkap.
- Level `video_*` adalah pooling per `vid`, bukan selalu video sungguhan (lihat §7); metrik video murni ada di `true_video_only_test`.
