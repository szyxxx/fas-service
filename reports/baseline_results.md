# Laporan Hasil Pengujian & Benchmark Face Anti-Spoofing (FAS)

| Parameter | Nilai |
| --- | --- |
| **Proyek** | FAS Service — Presentation Attack Detection |
| **Dataset** | 24,855 frame total (8 dataset: CelebA, CASIA-FASD, LCC, UDP, UQ-Pair, UQ-Display, UQ-Webcam, UQ-OnDevice) |
| **Metrik Evaluasi** | ISO/IEC 30107-3 (APCER, BPCER, ACER, EER, AUC-ROC) |
| **Perangkat Uji** | NVIDIA GeForce RTX 5060 Laptop (CUDA 13.2, TensorRT/ONNX Runtime CPU/GPU) |
| **Tanggal Pengujian** | November 2026 |

---

## 1. Ringkasan Eksekutif

Pengujian komprehensif dilakukan pada **4,296 frame himpunan uji (test set)** dan **268 frame himpunan validasi (dev set)** yang mencakup 5 kategori serangan utama (*replay/screen attack, print attack, print cutout, paper mask, dan 3D mask*).

### Temuan Utama:
1. **Model Tunggal Terbaik**: `minifas_v1se` (skala crop 4.0x) mencapai AUC **0.8115** dan EER **26.55%** pada pengujian general, serta AUC **0.9626** dan EER **9.87%** pada domain terlihat (*seen domains*).
2. **Ensemble Multi-Model Terbaik**:
   - Bobot hasil grid-search (`minifas_v2: 0.05`, `minifas_v1se: 0.75`, `mn3: 0.20`) menghasilkan AUC tertinggi sebesar **0.8291** dan EER **26.66%** pada test set, serta EER **2.18%** pada dev set.
   - Pada domain pasangan video ponsel (*UQ-Pair*), ensemble mencapai AUC **0.9728** dan EER **7.69%**.
3. **Agregasi Tingkat Video**: Pengambilan rata-rata skor pada tingkat video (meniru alur video 30 detik Tapera) meningkatkan AUC menjadi **0.8781** dan menurunkan EER ke **20.70%**.
4. **Karakteristik Serangan**:
   - Serangan *Replay/Layar HP* terdeteksi sangat baik dengan APCER **7.26% - 7.56%**.
   - Serangan *Foto Cetak (Print)* terdeteksi dengan APCER **9.51% - 10.25%**.
   - Serangan *Masker Kertas/3D* lebih baik dideteksi oleh `mn3` (APCER 54.53% vs 87.18%), membuktikan pentingnya penggabungan arsitektur model yang berbeda (ensemble).

---

## 2. Tabel Perbandingan Model pada Test Set

| Model / Arsitektur | Skala Input | AUC (ROC) | EER (%) | BPCER @ APCER=5% | BPCER @ APCER=1% |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **MiniFASNet V2** (`2.7_80x80`) | 2.7x face | 0.7918 | 28.38% | 92.29% | 100.0% |
| **MiniFASNet V1SE** (`4.0_80x80`) | 4.0x face | 0.8115 | 26.55% | 92.48% | 100.0% |
| **MiniFASNet Ensemble** (V2 + V1SE) | 2.7x & 4.0x | 0.8088 | 27.06% | 89.71% | 100.0% |
| **Anti-Spoof MN3** (MobileNetV3) | 1.0x face | 0.7181 | 35.51% | 75.05% | 85.71% |
| **Ensemble All (Rata-rata 1/3)** | Multi | 0.8260 | 27.05% | 77.14% | 91.52% |
| **Ensemble Tuned (Grid-Search Optimal)** | Multi | **0.8291** | **26.66%** | **75.52%** | **90.19%** |

> **Catatan**: Bobot ensemble tertala: `minifas_v2 = 0.05 - 0.10`, `minifas_v1se = 0.70 - 0.75`, `mn3 = 0.20`.

---

## 3. Kinerja per Domain Dataset (Test Set)

| Dataset | Karakteristik | MiniFASNet V1SE | Ensemble All | Catatan |
| :--- | :--- | :---: | :---: | :--- |
| **CASIA-FASD** | Web/Kamera Statis (Cetak, Replay) | AUC: **0.9836**<br>EER: **6.94%** | AUC: **0.9815**<br>EER: **7.10%** | Sangat akurat pada setting pencahayaan normal |
| **UQ-Pair** | Video HP Asli vs Replay Layar Ponsel | AUC: **0.9559**<br>EER: **12.62%** | AUC: **0.9728**<br>EER: **7.69%** | **Paling representatif untuk eKYC Tapera** |
| **UniDataPro (UDP)** | Swafoto + Video Replay Ponsel | AUC: **0.8393**<br>EER: **25.79%** | AUC: **0.8636**<br>EER: **29.92%** | Variasi resolusi kamera HP beragam |
| **UQ-Webcam** *(Unseen)* | Webcam Laptop (Pencahayaan liar) | AUC: **0.7205**<br>EER: **35.03%** | AUC: **0.6959**<br>EER: **38.36%** | Noise sensor & blur gerak tinggi |
| **UQ-OnDevice** *(Unseen)* | Kamera Depan HP Rendah | AUC: **0.6023**<br>EER: **40.00%** | AUC: **0.6201**<br>EER: **42.55%** | Distorsi lensa wide-angle ekstrim |

---

## 4. Evaluasi Ketahanan terhadap Jenis Serangan (APCER @ Ambang EER)

Metrik APCER (*Attack Presentation Classification Error Rate*) mengukur persentase serangan yang lolos / diterima sebagai orang asli pada ambang EER (semakin rendah semakin aman):

| Jenis Serangan | Jumlah Sampel ($N$) | MiniFASNet V2 | MiniFASNet V1SE | Anti-Spoof MN3 | Ensemble All |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Replay (Layar HP / Tablet / Monitor)** | 992 | 9.78% | **7.26%** | 20.56% | **7.56%** |
| **Print (Foto Kertas Kualitas Tinggi)** | 810 | 11.73% | **9.51%** | 36.79% | **10.25%** |
| **Print Cutout (Foto Berlubang Mata/Mulut)** | 740 | 20.14% | **14.32%** | 35.68% | **19.59%** |
| **Paper Mask (Topeng Kertas)** | 585 | 86.67% | 87.18% | **54.53%** | 86.15% |
| **3D Silicone / Mannequin Mask** | 119 | 61.34% | 80.67% | **56.30%** | **59.66%** |

---

## 5. Analisis Tingkat Video vs Frame Tunggal

Dalam alur Tapera eKYC, pengguna merekam video stream 30 detik (atau mengirim multi-frame). Pengujian membuktikan bahwa agregasi temporal (mean score per video) secara drastis meningkatkan keandalan deteksi:

| Skema Prediksi | AUC Test | EER Test | BPCER @ APCER=5% |
| :--- | :---: | :---: | :---: |
| **Frame Tunggal (Single-shot)** | 0.8260 | 27.05% | 77.14% |
| **Agregasi Multi-Frame (Video Level)** | **0.8781** | **20.70%** | **58.20%** |

---

## 6. Rekomendasi Ambang Keputusan (Operating Points)

Berdasarkan analisis ROC kurva pada model ensemble:

| Mode Operasional | Ambang ($Threshold$) | Margin Ragu | BPCER (Penolakan Palsu) | APCER (Kelolosan Spoof) | Rekomendasi Penggunaan |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Balanced (EER)** | **0.25** | ±0.08 | ~26.6% | ~26.6% | Pengujian awal, baseline dev |
| **Operational eKYC** | **0.67** | ±0.10 | **< 5.0%** | ~37.5% | **Direkomendasikan untuk Tapera**: Mengutamakan kenyamanan pengguna bona fide agar tidak frustrasi ditolak |
| **Strict Security** | **0.87** | ±0.05 | **< 1.0%** | ~49.2% | Transaksi bernilai tinggi, verifikasi pencairan saldo Tapera |

---

## 7. Kesimpulan & Rekomendasi Teknis untuk Integrasi

1. **Gunakan Ensemble Tertala**: Menggabungkan `minifas_v1se` (bobot 0.70) dengan `mn3` (bobot 0.20) dan `minifas_v2` (bobot 0.10) memberikan proteksi optimal untuk serangan layar dan foto cetak.
2. **Modular SDK Langsung**: Teman yang mengerjakan Face Verification dapat mengimpor `FASPipeline` secara langsung dalam modul Python yang sama tanpa overhead HTTP:
   ```python
   from fas_service import FASPipeline
   pipeline = FASPipeline()
   res = pipeline.check(frame_bgr)
   if res.is_live:
       # Lanjutkan ke face verification
       embeddings = face_verifier.extract(frame_bgr, res.face_bbox)
   ```
3. **Agregasi Frame**: Jangan mengandalkan hanya 1 frame. Ambil 5–10 frame dari video 30 detik Tapera, lalu lakukan *average pooling* pada `spoof_probability`.

