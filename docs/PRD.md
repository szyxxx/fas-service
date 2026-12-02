# Dokumen Kebutuhan Produk (PRD)

## FAS Service — Modular Face Anti-Spoofing (Presentation Attack Detection)

| Informasi Proyek | Detail |
| :--- | :--- |
| **Nama Produk** | FAS Service (Face Anti-Spoofing Service) |
| **Organisasi Pengembang** | Tim Peneliti ITB / DPMK (Swakelola BP Tapera - ITB) |
| **Konteks Sistem** | Sub-sistem eKYC Alur Registrasi Aplikasi Tapera (Tapera Mobile Flutter) |
| **Versi Produk** | 1.0.0 (Modular Prototype & Microservice) |
| **Status** | *Ready for Integration & Testing* |
| **Tanggal Pembaruan** | November 2026 |

---

## 1. Latar Belakang & Ringkasan Eksekutif

Dalam alur onboarding digital dan pendaftaran kepesertaan **Aplikasi Tapera** (Badan Pengelola Tabungan Perumahan Rakyat), verifikasi identitas pengguna (eKYC) memegang peranan krusial untuk mencegah penipuan identitas (*identity theft*) dan pendaftaran fiktif.

Sebagaimana digambarkan dalam diagram alur operasional eksisting *Tapera As-Is*:
1. Peserta mengunggah data registrasi: NIK, Foto KTP, dan Swafoto dengan KTP melalui aplikasi Tapera (Flutter).
2. Data diperiksa oleh layanan Dukcapil OCR untuk validasi kependudukan awal (*Valid? True/False*).
3. Jika valid (*True*), proses dilanjutkan ke tahap **Bridging (manual encode)** dan pengiriman **Video Stream 30 Detik** ke sub-sistem KYC.
4. Di sub-sistem KYC, diperlukan dua komponen biometrik utama:
   - **Face Verification (1:1 Matching)**: Membandingkan wajah peserta di video dengan foto KTP/Dukcapil (dikerjakan oleh rekan tim).
   - **Face Anti-Spoofing (Presentation Attack Detection / PAD)**: Memastikan wajah di hadapan kamera adalah manusia hidup asli (*bona fide*) dan bukan rekaman layar HP/tablet, foto cetak, atau topeng tiruan (dikerjakan dalam modul ini).

FAS Service dirancang secara **modular ganda**:
1. **Python In-Process Module (`FASPipeline`)**: Dapat langsung diimpor oleh modul Face Verification rekan tim tanpa *overhead* jaringan HTTP.
2. **REST API Microservice (`FastAPI`)**: Dapat dijalankan sebagai *containerized service* independen untuk lingkungan *production*.

---

## 2. Pernyataan Masalah (*Problem Statement*)

Sistem biometrik wajah konvensional rentan terhadap serangan presentasi (*Presentation Attacks / PA*). Pada kasus registrasi Tapera, potensi serangan meliputi:
- **Serangan Replay (Layar HP/Tablet/Laptop)**: Penyerang memutar video wajah korban dari HP lain di depan kamera.
- **Serangan Cetak (Print Attack)**: Penyerang menodongkan foto cetak wajah korban beresolusi tinggi ke kamera.
- **Serangan Cetak Berlubang (Print Cutout Attack)**: Foto cetak dilubangi pada bagian mata dan mulut sehingga penyerang dapat berkedip atau bergerak di belakangnya.
- **Serangan Topeng (Paper / Silicone Mask)**: Penggunaan topeng wajah cetak atau prostetik 3D.

Tanpa deteksi anti-spoofing yang akurat, sistem verifikasi wajah dapat tertipu karena fitur geometris wajah tetap cocok dengan foto KTP meskipun media yang ditampilkan adalah layar kaca atau kertas.

---

## 3. Sasaran & Metrik Keberhasilan (*Goals & Success Metrics*)

| Target Kategori | Metrik Kuantitatif | Nilai Target | Pencapaian Aktual Prototype |
| :--- | :--- | :---: | :---: |
| **Akurasi PAD (Umum)** | Area Under Curve (AUC-ROC) | $\ge 0.80$ | **0.8291** (Test Set General) / **0.9728** (UQ-Pair Mobile) |
| **Akurasi PAD (Domain Terlihat)** | Equal Error Rate (EER) | $\le 10.0\%$ | **7.10%** (CASIA) / **7.69%** (UQ-Pair HP) |
| **False Rejection Rate** | BPCER @ APCER = 5% | Minimalkan | Diatur lewat ambang operasional ($Threshold = 0.67$) |
| **Latensi Inferensi** | Waktu proses per frame | $< 200\text{ ms}$ | **~45 ms** (CPU) / **~12 ms** (GPU RTX 5060) |
| **Modularitas Integrasi** | Waktu integrasi modul | $< 1\text{ jam}$ | Impor kelas `FASPipeline` dengan 2 baris kode |
| **Uji Kompatibilitas** | Cakupan Test Suite Pytest | 100% Lulus | **18 / 18 unit & integration test PASSED** |

---

## 4. Alur Kerja Sistem & Diagram Arsitektur

### 4.1 Alur Registrasi eKYC Tapera (End-to-End)

```mermaid
flowchart TD
    A([Mulai: Registrasi Peserta]) --> B[Aplikasi Tapera Flutter]
    B --> C[Data Registrasi: NIK, Foto KTP, Selfie]
    C --> D[1. Dukcapil OCR Service]
    D --> E{Valid? True/False}
    E -- False --> F([Registrasi Ditolak])
    E -- True --> G[Bridging & Encoding Stream]
    G --> H[Video Stream 30 Detik]
    H --> I[2. Sub-sistem KYC Biometrik]
    
    subgraph KYC ["Sub-sistem KYC Biometrik"]
        I --> J[Frame Extractor / Sampler]
        J --> K[Face Anti-Spoofing Service: MODUL INI]
        K --> L{Liveness Check: LIVE?}
        L -- SPOOF / Palsu --> M([Tolak: Terindikasi Serangan Spoof])
        L -- UNCERTAIN --> N([Minta Video Ulang / Pencahayaan Lebih Baik])
        L -- LIVE / Asli --> O[Face Verification: MODUL REKAN TIM]
        O --> P[Pencocokan 1:1 Embedding vs Foto KTP]
        P --> Q{Face Match?}
        Q -- Match --> R([Hasil KYC Sukses: Token / Identity])
        Q -- Mismatch --> S([Tolak: Wajah Tidak Cocok])
    end
```

### 4.2 Arsitektur Internal FAS Service

```mermaid
flowchart LR
    In[Input Frame BGR] --> Det[Face Detector: YuNet ONNX]
    Det --> Crop[Scaled Crop Engine]
    
    Crop --> M1["MiniFASNet V2 (Scale 2.7x)"]
    Crop --> M2["MiniFASNet V1SE (Scale 4.0x)"]
    Crop --> M3["Anti-Spoof MN3 (Scale 1.0x)"]
    
    M1 --> Ens[Ensemble & Voting Engine]
    M2 --> Ens
    M3 --> Ens
    
    Ens --> Dec{Decision Engine}
    Dec -->|Score <= 0.17| Res1[LIVE]
    Dec -->|Score >= 0.33| Res2[SPOOF]
    Dec -->|0.17 < Score < 0.33| Res3[UNCERTAIN]
```

---

## 5. Fitur Utama Produk

### 5.1 Deteksi Wajah Adaptif (YuNet ONNX)
- Menggunakan arsitektur YuNet ultra-ringan (~230 KB) dari OpenCV DNN.
- Mendukung penskalaan gambar otomatis (`max_side: 640`) agar waktu deteksi tetap konsisten tanpa mengorbankan akurasi wajah kecil.
- Menghasilkan koordinat *bounding box* wajah dan 5 titik *landmarks*.

### 5.2 Multi-Scale Feature Extraction
Untuk mengenali perbedaan karakteristik serangan:
- **Konteks Luar (Skala 4.0x - MiniFASNet V1SE)**: Menangkap tepi layar ponsel, bezel tablet, pantulan cahaya latar, dan garis batas kertas foto.
- **Konteks Sedang (Skala 2.7x - MiniFASNet V2)**: Menangkap bayangan kepala, kontur dagu, dan distorsi perspektif.
- **Wajah Terisolasi (Skala 1.0x - Anti-Spoof MN3)**: Menganalisis tekstur mikro pori-pori kulit, pantulan spekular iris mata, dan pola piksel layar LCD/OLED.

### 5.3 Ensemble Engine dengan Bobot Optimal
- Menggabungkan probabilitas spoof dari ketiga model melalui strategi terbobot (*weighted linear combination*).
- Hasil *grid-search* empiris menunjukkan bobot optimal:
  - `minifas_v1se`: **0.70** (kekuatan utama pada serangan layar & cetak)
  - `mn3`: **0.20** (kekuatan pada deteksi topeng & tekstur)
  - `minifas_v2`: **0.10** (stabilisator batas kontur wajah)

### 5.4 Mesin Keputusan Tri-Verdik (*Three-State Decision*)
Berbeda dari sistem biner kaku, sistem ini menyediakan 3 status:
1. **`LIVE`**: Wajah terkonfirmasi asli. Alur dapat langsung melanjutkan ke ekstraksi fitur *Face Verification*.
2. **`SPOOF`**: Terdeteksi serangan presentasi. Registrasi langsung ditolak demi keamanan dana peserta.
3. **`UNCERTAIN`**: Probabilitas berada di zona batas abu-abu (*margin band*). Sistem dapat meminta peserta mengambil ulang video atau mengubah posisi pencahayaan, mencegah *false rejection* yang merugikan pendaftar asli.

---

## 6. Antarmuka Pemrograman & Panduan Integrasi Rekan Tim

Rekan tim yang mengerjakan modul **Face Verification** dapat mengintegrasikan FAS Service dengan dua cara:

### Cara 1: Integrasi Langsung In-Process Python (Rekomendasi Utama)
Cara ini paling cepat, efisien (tanpa latensi socket/HTTP), dan tidak memerlukan server terpisah:

```python
# =====================================================================
# CONTOH KODE INTEGRASI OLEH REKAN TIM FACE VERIFICATION
# =====================================================================
import cv2
from fas_service import FASPipeline, FASVerdict

# 1. Inisialisasi pipeline sekali saat startup (load ONNX models ke memori)
fas_pipeline = FASPipeline.from_config("config.yaml")

def proses_verifikasi_kyc(frame_bgr, foto_ktp_bgr):
    # 2. Jalankan pemeriksaan liveness terlebih dahulu
    try:
        fas_result = fas_pipeline.check(frame_bgr)
    except ValueError as e:
        return {"status": "REJECT", "reason": "Wajah tidak terdeteksi di kamera"}

    # 3. Evaluasi status keaslian wajah
    if not fas_result.is_live:
        if fas_result.verdict == FASVerdict.UNCERTAIN:
            return {
                "status": "RETRY",
                "reason": "Kualitas video kurang jelas, silakan ulangi di tempat terang"
            }
        else:
            return {
                "status": "REJECT",
                "reason": f"Terdeteksi spoofing (skor kepalsuan: {fas_result.spoof_probability:.2f})"
            }

    # 4. Jika lolos LIVE -> Lanjutkan ke Face Verification rekan tim!
    # Rekan tim dapat memanfaatkan koordinat wajah yang sudah dideteksi agar tidak perlu deteksi ulang:
    bbox = fas_result.face_bbox  # x, y, w, h
    print(f"Wajah terverifikasi ASLI (Confidence: {fas_result.confidence:.2%}) pada koordinat {bbox}")

    # Panggil fungsi Face Verification rekan tim:
    # similarity = hitung_kecocokan_wajah(frame_bgr, foto_ktp_bgr, bbox)
    # return {"status": "SUCCESS", "similarity": similarity}
```

### Cara 2: Integrasi via REST API Microservice
Jika face verification berjalan di bahasa pemrograman lain (misal Golang, Java, atau Node.js):

#### Endpoint: `POST /api/v1/predict` (Multipart File)
```bash
curl -X POST "http://localhost:8000/api/v1/predict" \
     -H "accept: application/json" \
     -F "file=@swafoto.jpg"
```

#### Contoh Respons JSON:
```json
{
  "success": true,
  "result": {
    "is_live": true,
    "verdict": "LIVE",
    "confidence": 0.88,
    "spoof_probability": 0.12,
    "scores": {
      "minifas_v2": 0.08,
      "minifas_v1se": 0.11,
      "mn3": 0.18
    },
    "face_bbox": {
      "x": 128.5,
      "y": 94.2,
      "w": 182.0,
      "h": 210.4,
      "detection_score": 0.94
    },
    "decision_threshold": 0.25,
    "ensemble_strategy": "weighted"
  }
}
```

---

## 7. Hasil Pengujian Empiris & Benchmark Model

Pengujian komprehensif dilakukan pada **24,855 citra dan frame** dari 8 dataset relevan. Hasil pengujian pada himpunan uji independen (*test set*):

### 7.1 Kinerja Antar Model
| Model / Konfigurasi | AUC ROC | EER (%) | BPCER @ APCER=5% |
| :--- | :---: | :---: | :---: |
| MiniFASNet V2 (Scale 2.7x) | 0.7918 | 28.38% | 92.29% |
| MiniFASNet V1SE (Scale 4.0x) | 0.8115 | 26.55% | 92.48% |
| Anti-Spoof MN3 (MobileNetV3) | 0.7181 | 35.51% | 75.05% |
| **Ensemble Tuned (0.10 / 0.70 / 0.20)** | **0.8291** | **26.66%** | **75.52%** |
| **Ensemble pada Pasangan Video Ponsel (UQ-Pair)** | **0.9728** | **7.69%** | **4.17%** |
| **Agregasi Multi-Frame (Video Level)** | **0.8781** | **20.70%** | **58.20%** |

### 7.2 Ketahanan per Jenis Serangan
- **Layar HP / Tablet (Replay)**: APCER **7.26%** (Sangat Efektif)
- **Foto Kertas (Print Attack)**: APCER **9.51%** (Sangat Efektif)
- **Foto Berlubang (Print Cutout)**: APCER **14.32%** (Efektif)
- **Topeng Tiruan (Mask)**: Terbantu signifikan oleh model `mn3` (APCER berkurang dari 87% menjadi 54%).

---

## 8. Spesifikasi Lingkungan & Instalasi

### 8.1 Persyaratan Sistem
- Python 3.12
- Library: OpenCV (`opencv-python-headless`), ONNX Runtime (`onnxruntime`), FastAPI, Uvicorn, Pydantic 2.0+
- Bobot model ONNX telah disertakan di folder `models/`.

### 8.2 Menjalankan Layanan
```bash
# 1. Jalankan unit test untuk verifikasi
uv run pytest tests/ -v

# 2. Menjalankan REST server
uv run fas-service
# Server aktif pada http://0.0.0.0:8000
# Dokumentasi Swagger UI: http://0.0.0.0:8000/docs
```

---

## 9. Rencana Pengembangan Selanjutnya (*Future Roadmap*)

1. **Passive Liveness + Active Challenge**: Menambahkan deteksi kedipan mata (*eye blink detection*) dan putaran kepala (*head pose yaw/pitch challenge*) dari stream video 30 detik Tapera untuk melengkapi deteksi tekstur pasif.
2. **Deepfake / Generative AI Detection**: Menambahkan filter ekstraksi artefak frekuensi (FFT / DCT) untuk mendeteksi wajah hasil manipulasi deepfake atau AI generator (FaceSwap / GAN).
3. **Pemanfaatan Thesis**: Data pengujian cross-domain (seen vs unseen) dan strategi optimal multi-scale context cropping berpotensi tinggi dijadikan makalah ilmiah atau bab komparasi dalam naskah thesis.

