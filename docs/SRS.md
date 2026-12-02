# Spesifikasi Kebutuhan Perangkat Lunak (SRS)

## FAS Service — Face Anti-Spoofing (Presentation Attack Detection)

| Field           | Nilai                                                                 |
| --------------- | --------------------------------------------------------------------- |
| **Proyek**      | FAS Service                                                           |
| **Organisasi**  | DPMK / Pikir ITB / Swokelola BP Tapera-ITB                           |
| **Versi**       | 0.1.0                                                                 |
| **Standar**     | IEEE 830-1998 (adaptasi)                                              |
| **Tanggal**     | November 2026                                                         |

---

## Daftar Isi

1. [Pendahuluan](#1-pendahuluan)
2. [Deskripsi Umum](#2-deskripsi-umum)
3. [Kebutuhan Spesifik](#3-kebutuhan-spesifik)
4. [Arsitektur Sistem](#4-arsitektur-sistem)
5. [Kebutuhan Data](#5-kebutuhan-data)
6. [Atribut Kualitas](#6-atribut-kualitas)
7. [Lampiran](#7-lampiran)

---

## 1. Pendahuluan

### 1.1 Tujuan

Dokumen ini mendeskripsikan kebutuhan fungsional dan non-fungsional untuk **FAS Service** — layanan modular deteksi serangan presentasi (*Presentation Attack Detection / PAD*) pada wajah. Layanan ini digunakan dalam alur registrasi eKYC **Aplikasi Tapera** untuk memastikan bahwa wajah yang direkam berasal dari orang hidup (*bona fide*) dan bukan dari media tiruan (*spoof*).

### 1.2 Lingkup

FAS Service mencakup:

- **Deteksi wajah** menggunakan model YuNet (OpenCV DNN).
- **Klasifikasi anti-spoofing multi-model** menggunakan tiga model ONNX: MiniFASNet V2, MiniFASNet V1SE, dan anti-spoof-mn3 (MobileNetV3).
- **Ensemble scoring** dengan berbagai strategi penggabungan skor.
- **REST API** (FastAPI) untuk integrasi layanan.
- **Python SDK** (`FASPipeline`) untuk integrasi langsung sebagai library.
- **Analisis frame video** untuk sesi KYC 30 detik.

FAS Service **tidak** mencakup:

- Verifikasi identitas wajah (*face verification*) — ditangani oleh layanan terpisah.
- OCR dokumen identitas — ditangani oleh layanan Dukcapil.
- Antarmuka pengguna — disediakan oleh Aplikasi Tapera (Flutter).

### 1.3 Definisi, Akronim, dan Singkatan

| Istilah          | Definisi                                                                                         |
| ---------------- | ------------------------------------------------------------------------------------------------ |
| **PAD**          | Presentation Attack Detection — deteksi serangan presentasi                                      |
| **APCER**        | Attack Presentation Classification Error Rate — proporsi serangan yang lolos sebagai bona fide   |
| **BPCER**        | Bona Fide Presentation Classification Error Rate — proporsi wajah asli yang ditolak              |
| **ACER**         | Average Classification Error Rate — (APCER + BPCER) / 2                                         |
| **EER**          | Equal Error Rate — titik di mana APCER = BPCER                                                  |
| **AUC**          | Area Under the ROC Curve                                                                         |
| **eKYC**         | Electronic Know Your Customer                                                                    |
| **Bona fide**    | Presentasi wajah asli dari orang hidup                                                           |
| **Spoof**        | Presentasi wajah tiruan (cetak, layar, topeng, dll.)                                             |
| **ONNX**         | Open Neural Network Exchange — format model interoperable                                        |
| **FAS**          | Face Anti-Spoofing                                                                               |
| **NIK**          | Nomor Induk Kependudukan                                                                         |
| **KTP**          | Kartu Tanda Penduduk                                                                             |
| **Dukcapil**     | Direktorat Jenderal Kependudukan dan Pencatatan Sipil                                            |
| **BP Tapera**    | Badan Pengelola Tabungan Perumahan Rakyat                                                        |
| **ISO 30107-3**  | Standar internasional untuk pengujian dan pelaporan metrik PAD                                   |

### 1.4 Referensi

1. **ISO/IEC 30107-3:2023** — Biometric presentation attack detection — Part 3: Testing and reporting
2. **ISO/IEC 30107-1:2023** — Biometric presentation attack detection — Part 1: Framework
3. Yu, Z., et al. (2020). "Searching Central Difference Convolutional Networks for Face Anti-Spoofing" — *CVPR 2020*
4. Silent-Face-Anti-Spoofing, Minivision. Lisensi Apache 2.0.
5. OpenVINO Training Extensions — anti-spoof-mn3. Intel.
6. Shi, W., et al. (2023). "YuNet: A Tiny Millisecond-level Face Detector" — *Machine Intelligence Research*
7. **CelebA-Spoof** dataset — Zhang, Y., et al. (2020). ECCV 2020.

### 1.5 Gambaran Umum Dokumen

Bagian 2 mendeskripsikan konteks produk dan batasan umum. Bagian 3 merinci kebutuhan fungsional, non-fungsional, dan antarmuka. Bagian 4 menjelaskan arsitektur sistem. Bagian 5 mendeskripsikan kebutuhan data. Bagian 6 mendefinisikan atribut kualitas.

---

## 2. Deskripsi Umum

### 2.1 Perspektif Produk

FAS Service merupakan komponen dalam ekosistem eKYC Aplikasi Tapera. Posisinya dalam alur registrasi:

```mermaid
flowchart LR
    A["Aplikasi Tapera\n(Flutter)"] --> B["Dukcapil OCR\nService"]
    B -->|Valid| C["Bridging\n(Manual Encode)"]
    C --> D["Video Stream\n30 detik"]
    D --> E["KYC Service"]
    E --> F["FAS Service\n(Anti-Spoofing)"]
    E --> G["Face Verification\nService"]
    F -->|Verdict: LIVE/SPOOF| E
    G -->|Match/No Match| E
    E -->|Status| A
```

FAS Service bersifat **modular** dan dapat digunakan dalam dua mode:

1. **Standalone REST API** — layanan mandiri yang menerima permintaan HTTP.
2. **Embedded Library** — diimpor langsung oleh layanan KYC sebagai modul Python.

### 2.2 Fungsi Produk

Fungsi utama FAS Service:

- **FN-01**: Mendeteksi wajah dalam citra atau frame video.
- **FN-02**: Mengklasifikasikan presentasi sebagai *bona fide* atau *spoof* menggunakan ensemble multi-model.
- **FN-03**: Menyediakan skor kepercayaan (*confidence score*) dan probabilitas spoof.
- **FN-04**: Mendukung analisis batch dan frame-by-frame dari video stream.
- **FN-05**: Menyediakan REST API untuk integrasi layanan.
- **FN-06**: Menyediakan SDK Python untuk integrasi langsung.

### 2.3 Karakteristik Pengguna

| Kategori Pengguna       | Deskripsi                                                       |
| ----------------------- | --------------------------------------------------------------- |
| **Peserta Tapera**      | Pengguna akhir yang melakukan registrasi eKYC via aplikasi      |
| **Developer Integrasi** | Tim yang mengintegrasikan FAS Service ke dalam layanan KYC      |
| **Operator Sistem**     | Tim yang mengelola deployment dan monitoring layanan             |
| **Data Scientist**      | Tim yang mengevaluasi dan meningkatkan performa model            |

> [!NOTE]
> Peserta Tapera tidak berinteraksi langsung dengan FAS Service; mereka berinteraksi melalui Aplikasi Tapera yang memanggil layanan KYC.

### 2.4 Batasan

1. **Lingkungan runtime**: Python ≥ 3.12, < 3.13.
2. **Inferensi model**: Menggunakan ONNX Runtime dengan `CPUExecutionProvider` (tanpa GPU wajib).
3. **Format model**: Semua model PAD dalam format ONNX.
4. **Privasi data**: Citra wajah tidak disimpan secara permanen di server; hanya diproses dalam memori.
5. **Ketergantungan**: Tidak bergantung pada layanan eksternal saat inferensi (semua model berjalan lokal).
6. **Bahasa pemrograman**: Python (FastAPI untuk API, NumPy/OpenCV untuk pemrosesan citra).

### 2.5 Asumsi dan Ketergantungan

1. Citra masukan memiliki resolusi minimal 320×320 piksel.
2. Wajah dalam citra cukup besar dan menghadap kamera (tidak terlalu miring).
3. Layanan face verification disediakan oleh modul terpisah dan tidak bergantung pada FAS Service secara langsung.
4. Model ONNX tersedia di direktori `models/` saat deployment.
5. Koneksi jaringan stabil antara Aplikasi Tapera dan server KYC.

---

## 3. Kebutuhan Spesifik

### 3.1 Kebutuhan Fungsional

#### 3.1.1 Deteksi Wajah (FR-DET)

| ID        | Kebutuhan                                                                                                   |
| --------- | ----------------------------------------------------------------------------------------------------------- |
| FR-DET-01 | Sistem HARUS mendeteksi wajah dalam citra BGR menggunakan model YuNet (ONNX).                               |
| FR-DET-02 | Sistem HARUS mengembalikan bounding box `(x, y, w, h)`, skor deteksi, dan 5 titik landmark wajah.          |
| FR-DET-03 | Sistem HARUS menskala citra yang lebih besar dari `max_side` (default 640 px) sebelum deteksi.              |
| FR-DET-04 | Sistem HARUS mengurutkan wajah terdeteksi berdasarkan luas bounding box (terbesar dahulu).                  |
| FR-DET-05 | Sistem HARUS menolak permintaan dengan respons yang jelas jika tidak ada wajah terdeteksi.                  |
| FR-DET-06 | Ambang skor deteksi default HARUS 0.6 dan HARUS dapat dikonfigurasi.                                       |

#### 3.1.2 Klasifikasi PAD Multi-Model (FR-PAD)

| ID        | Kebutuhan                                                                                                                    |
| --------- | ---------------------------------------------------------------------------------------------------------------------------- |
| FR-PAD-01 | Sistem HARUS menjalankan tiga model PAD secara paralel atau sekuensial untuk setiap wajah terdeteksi.                        |
| FR-PAD-02 | **MiniFASNet V2**: Crop 2.7× bounding box → resize 80×80 → inferensi → softmax 3-kelas → `p(spoof) = 1 - prob[1]`.         |
| FR-PAD-03 | **MiniFASNet V1SE**: Crop 4.0× bounding box → resize 80×80 → inferensi → softmax 3-kelas → `p(spoof) = 1 - prob[1]`.       |
| FR-PAD-04 | **anti-spoof-mn3**: Crop bbox → resize 128×128 → RGB normalize (mean/std) → inferensi → `p(spoof) = prob[1]`.               |
| FR-PAD-05 | Setiap model HARUS mengembalikan skor `p(spoof)` dalam rentang `[0, 1]`.                                                    |
| FR-PAD-06 | Sistem HARUS mendukung penambahan model baru tanpa mengubah kode pipeline inti.                                              |

#### 3.1.3 Ensemble Scoring (FR-ENS)

| ID        | Kebutuhan                                                                                                    |
| --------- | ------------------------------------------------------------------------------------------------------------ |
| FR-ENS-01 | Sistem HARUS mendukung minimal tiga strategi ensemble: `average`, `weighted`, dan `max-conservative`.        |
| FR-ENS-02 | Strategi `average`: rata-rata aritmetik dari semua skor `p(spoof)`.                                          |
| FR-ENS-03 | Strategi `weighted`: rata-rata tertimbang sesuai bobot yang dikonfigurasi per model.                         |
| FR-ENS-04 | Strategi `max-conservative`: mengambil skor `p(spoof)` tertinggi dari semua model (paling konservatif).      |
| FR-ENS-05 | Skor ensemble HARUS dibandingkan dengan ambang batas (*threshold*) untuk menghasilkan keputusan akhir.       |
| FR-ENS-06 | Ambang batas default HARUS sesuai dengan titik operasi EER dan HARUS dapat dikonfigurasi.                    |

#### 3.1.4 Keputusan Akhir (FR-VER)

| ID        | Kebutuhan                                                                                                    |
| --------- | ------------------------------------------------------------------------------------------------------------ |
| FR-VER-01 | Sistem HARUS menghasilkan keputusan akhir berupa enum `FASVerdict`: `LIVE`, `SPOOF`, atau `UNCERTAIN`.       |
| FR-VER-02 | `LIVE`: skor ensemble < ambang batas bawah.                                                                  |
| FR-VER-03 | `SPOOF`: skor ensemble ≥ ambang batas atas.                                                                  |
| FR-VER-04 | `UNCERTAIN`: skor berada di zona abu-abu antara kedua ambang (opsional, dapat dinonaktifkan).                |
| FR-VER-05 | Hasil HARUS mencakup: `is_live`, `confidence`, `spoof_probability`, `scores` (per model), `face_bbox`.       |

#### 3.1.5 REST API (FR-API)

| ID        | Kebutuhan                                                                                                    |
| --------- | ------------------------------------------------------------------------------------------------------------ |
| FR-API-01 | `POST /api/v1/predict` — menerima satu citra (file upload atau base64) dan mengembalikan `FASResult` JSON.   |
| FR-API-02 | `POST /api/v1/predict/batch` — menerima beberapa citra dan mengembalikan array `FASResult`.                  |
| FR-API-03 | `GET /api/v1/health` — mengembalikan status kesehatan layanan termasuk status masing-masing model.           |
| FR-API-04 | `GET /api/v1/config` — mengembalikan konfigurasi aktif (tanpa informasi sensitif).                           |
| FR-API-05 | Semua endpoint HARUS mengembalikan respons JSON dengan Content-Type `application/json`.                      |
| FR-API-06 | CORS HARUS diaktifkan dan dapat dikonfigurasi.                                                               |
| FR-API-07 | Validasi request HARUS menggunakan model Pydantic dengan pesan error yang informatif.                        |
| FR-API-08 | Server HARUS dijalankan menggunakan uvicorn melalui fungsi `main()` pada entry point `fas_service.api:main`. |

#### 3.1.6 Analisis Frame Video (FR-VID)

| ID        | Kebutuhan                                                                                                    |
| --------- | ------------------------------------------------------------------------------------------------------------ |
| FR-VID-01 | Sistem HARUS mampu menganalisis frame individu dari video stream KYC 30 detik.                               |
| FR-VID-02 | Sistem HARUS mendukung sampling frame secara merata dari video (default 12 frame per video).                 |
| FR-VID-03 | Untuk keputusan tingkat video, sistem HARUS mengagregasi skor frame (rata-rata, median, atau voting).        |
| FR-VID-04 | Sistem HARUS menangani rotasi video secara otomatis (0°, 90°, 180°, 270°).                                   |

#### 3.1.7 Konfigurasi (FR-CFG)

| ID        | Kebutuhan                                                                                                    |
| --------- | ------------------------------------------------------------------------------------------------------------ |
| FR-CFG-01 | Sistem HARUS mendukung konfigurasi melalui file YAML (`config.yaml`).                                       |
| FR-CFG-02 | Sistem HARUS mendukung override konfigurasi melalui variabel lingkungan (*environment variables*).           |
| FR-CFG-03 | Konfigurasi HARUS mencakup: path model, bobot ensemble, ambang batas, port API, parameter deteksi wajah.    |
| FR-CFG-04 | Konfigurasi HARUS divalidasi menggunakan Pydantic Settings.                                                  |

### 3.2 Kebutuhan Non-Fungsional

#### 3.2.1 Performa (NFR-PERF)

| ID          | Kebutuhan                                                                                                  |
| ----------- | ---------------------------------------------------------------------------------------------------------- |
| NFR-PERF-01 | Latensi end-to-end (deteksi wajah + inferensi 3 model + ensemble) HARUS < **200 ms** per frame pada CPU.  |
| NFR-PERF-02 | Deteksi wajah (YuNet) HARUS selesai dalam < **30 ms** per frame.                                          |
| NFR-PERF-03 | Masing-masing model PAD HARUS selesai inferensi dalam < **50 ms** per frame.                               |
| NFR-PERF-04 | Throughput minimum: **5 request/detik** pada satu instance CPU (4 core).                                   |
| NFR-PERF-05 | Penggunaan memori tidak boleh melebihi **1 GB** saat semua model termuat.                                  |

#### 3.2.2 Akurasi (NFR-ACC)

| ID         | Kebutuhan                                                                                                   |
| ---------- | ----------------------------------------------------------------------------------------------------------- |
| NFR-ACC-01 | EER ensemble HARUS ≤ **5%** pada dataset gabungan (seen + unseen domains).                                  |
| NFR-ACC-02 | BPCER@APCER=5% HARUS ≤ **10%** (titik operasi eKYC — menghindari penolakan bona fide berlebihan).          |
| NFR-ACC-03 | BPCER@APCER=1% HARUS ≤ **20%** (titik operasi ketat).                                                      |
| NFR-ACC-04 | APCER per jenis serangan tidak boleh melebihi **15%** pada ambang EER (menurut ISO 30107-3).                |
| NFR-ACC-05 | Performa pada domain tak terlihat (unseen) tidak boleh turun lebih dari **5 poin persentase** dari seen.    |
| NFR-ACC-06 | Metrik HARUS dilaporkan sesuai standar ISO/IEC 30107-3.                                                     |

#### 3.2.3 Keandalan dan Ketersediaan (NFR-REL)

| ID         | Kebutuhan                                                                                                   |
| ---------- | ----------------------------------------------------------------------------------------------------------- |
| NFR-REL-01 | Layanan HARUS tersedia **99.5%** waktu (di luar jadwal pemeliharaan terjadwal).                             |
| NFR-REL-02 | Sistem HARUS menangani error secara graceful: citra rusak, format tidak didukung, model gagal load.         |
| NFR-REL-03 | Health check endpoint HARUS melaporkan status setiap model secara independen.                                |
| NFR-REL-04 | Sistem HARUS dapat di-restart tanpa kehilangan state (stateless per request).                               |

#### 3.2.4 Keamanan (NFR-SEC)

| ID         | Kebutuhan                                                                                                   |
| ---------- | ----------------------------------------------------------------------------------------------------------- |
| NFR-SEC-01 | Citra wajah TIDAK BOLEH disimpan ke disk secara permanen selama proses inferensi.                           |
| NFR-SEC-02 | API HARUS mendukung autentikasi melalui token/header (dikonfigurasi di level deployment).                   |
| NFR-SEC-03 | Batas ukuran request HARUS diterapkan (default: 10 MB per citra).                                           |
| NFR-SEC-04 | Log TIDAK BOLEH mencatat data citra atau data biometrik.                                                    |

#### 3.2.5 Portabilitas (NFR-PORT)

| ID          | Kebutuhan                                                                                                  |
| ----------- | ---------------------------------------------------------------------------------------------------------- |
| NFR-PORT-01 | Sistem HARUS berjalan pada Linux (Ubuntu 22.04+) dan macOS.                                                |
| NFR-PORT-02 | Semua dependensi HARUS dapat diinstal melalui `uv` atau `pip` dari PyPI.                                  |
| NFR-PORT-03 | Model ONNX HARUS dapat dijalankan pada `CPUExecutionProvider` tanpa ketergantungan GPU.                    |

### 3.3 Kebutuhan Antarmuka

#### 3.3.1 Antarmuka REST API

##### `POST /api/v1/predict`

**Request:**

```
Content-Type: multipart/form-data
```

| Parameter  | Tipe           | Wajib | Deskripsi                                  |
| ---------- | -------------- | ----- | ------------------------------------------ |
| `file`     | File (binary)  | *     | Citra dalam format JPEG/PNG                |
| `image`    | String (base64)| *     | Citra dalam encoding base64                |

> \* Salah satu dari `file` atau `image` wajib dikirim.

**Response (200 OK):**

```json
{
  "verdict": "LIVE",
  "is_live": true,
  "confidence": 0.92,
  "spoof_probability": 0.08,
  "scores": {
    "minifas_v2": 0.05,
    "minifas_v1se": 0.12,
    "mn3": 0.07
  },
  "face_bbox": {
    "x": 120,
    "y": 85,
    "w": 200,
    "h": 250
  },
  "decision_threshold": 0.5
}
```

**Response (422 Unprocessable Entity):**

```json
{
  "detail": "Tidak ada wajah terdeteksi dalam citra"
}
```

##### `POST /api/v1/predict/batch`

**Request:**

```
Content-Type: multipart/form-data
```

| Parameter  | Tipe            | Wajib | Deskripsi                                  |
| ---------- | --------------- | ----- | ------------------------------------------ |
| `files`    | File[] (binary) | Ya    | Array citra dalam format JPEG/PNG          |

**Response (200 OK):**

```json
{
  "results": [
    { "verdict": "LIVE", "is_live": true, "confidence": 0.92, "..." : "..." },
    { "verdict": "SPOOF", "is_live": false, "confidence": 0.85, "..." : "..." }
  ],
  "summary": {
    "total": 2,
    "live": 1,
    "spoof": 1,
    "uncertain": 0
  }
}
```

##### `GET /api/v1/health`

**Response (200 OK):**

```json
{
  "status": "healthy",
  "models": {
    "face_detector": { "loaded": true, "model": "yunet_2023mar" },
    "minifas_v2": { "loaded": true, "model": "2.7_80x80_MiniFASNetV2.onnx" },
    "minifas_v1se": { "loaded": true, "model": "4_0_0_80x80_MiniFASNetV1SE.onnx" },
    "mn3": { "loaded": true, "model": "anti-spoof-mn3.onnx" }
  },
  "version": "0.1.0"
}
```

##### `GET /api/v1/config`

**Response (200 OK):**

```json
{
  "ensemble_strategy": "weighted",
  "ensemble_weights": { "minifas_v2": 0.3, "minifas_v1se": 0.3, "mn3": 0.4 },
  "decision_threshold": 0.5,
  "face_detection": { "score_threshold": 0.6, "max_side": 640 }
}
```

#### 3.3.2 Antarmuka Python SDK

```python
from fas_service.pipeline import FASPipeline

# Inisialisasi dari konfigurasi YAML
pipeline = FASPipeline.from_config("config.yaml")

# Atau inisialisasi default
pipeline = FASPipeline()

# Cek satu citra (BGR numpy array)
result = pipeline.check(image_bgr)  # np.ndarray, shape (H, W, 3), dtype uint8

# Akses hasil
if result.is_live:
    # Lanjutkan ke face verification
    pass
else:
    # Tolak: presentasi spoof terdeteksi
    pass

# Detail hasil
print(result.verdict)            # FASVerdict.LIVE | SPOOF | UNCERTAIN
print(result.confidence)         # float [0, 1]
print(result.spoof_probability)  # float [0, 1]
print(result.scores)             # {"minifas_v2": 0.05, "minifas_v1se": 0.12, "mn3": 0.07}
print(result.face_bbox)          # {"x": 120, "y": 85, "w": 200, "h": 250}
print(result.decision_threshold) # float
```

#### 3.3.3 Kontrak Integrasi dengan Face Verification

```python
# Alur integrasi di layanan KYC
from fas_service.pipeline import FASPipeline

fas = FASPipeline()

def kyc_check(image_bgr):
    # Langkah 1: Anti-spoofing
    fas_result = fas.check(image_bgr)
    if not fas_result.is_live:
        return {"status": "rejected", "reason": "spoof_detected",
                "spoof_probability": fas_result.spoof_probability}

    # Langkah 2: Face verification (layanan terpisah)
    face_match = face_verification_service.verify(image_bgr)
    return {"status": "approved" if face_match else "rejected",
            "anti_spoof": fas_result.__dict__,
            "face_match": face_match}
```

---

## 4. Arsitektur Sistem

### 4.1 Diagram Komponen

```mermaid
graph TD
    subgraph FAS["FAS Service"]
        CFG["config.py\n(Pydantic Settings)"]
        API["api.py\n(FastAPI REST)"]
        SCH["schemas.py\n(Pydantic Models)"]
        PIP["pipeline.py\n(FASPipeline)"]
        FACE["face.py\n(YuNet Detector)"]
        PAD["pad_models.py\n(MiniFAS / MN3)"]
        MET["metrics.py\n(ISO 30107-3)"]
    end

    API --> SCH
    API --> PIP
    API --> CFG
    PIP --> FACE
    PIP --> PAD
    PIP --> CFG
    PAD --> FACE

    ONNX["models/\n(ONNX Files)"]
    FACE --> ONNX
    PAD --> ONNX

    EXT_KYC["KYC Service\n(External)"] -->|REST atau import| API
    EXT_KYC -->|import| PIP
```

### 4.2 Deskripsi Modul

| Modul              | Tanggung Jawab                                                                         |
| ------------------- | -------------------------------------------------------------------------------------- |
| `config.py`         | Kelas konfigurasi Pydantic Settings; muat YAML + override env var                      |
| `api.py`            | Endpoint FastAPI, validasi request, error handling, CORS, entry point uvicorn           |
| `schemas.py`        | Model Pydantic untuk request/response: `FASResult`, `FASVerdict`, `HealthResponse`     |
| `pipeline.py`       | Kelas `FASPipeline`: orkestrator deteksi wajah → inferensi multi-model → ensemble      |
| `face.py`           | Pembungkus YuNet: `FaceDetector`, `Face` dataclass, fungsi crop/scale                  |
| `pad_models.py`     | Pembungkus model PAD: `MiniFASNet`, `AntiSpoofMN3`, `load_baselines()`                 |
| `metrics.py`        | Fungsi metrik ISO 30107-3: `apcer_bpcer()`, `eer()`, `auc()`, `summary()`             |

### 4.3 Alur Pemrosesan Pipeline

```mermaid
flowchart TD
    A["Input: Citra BGR\n(np.ndarray)"] --> B["FaceDetector.detect()"]
    B -->|Tidak ada wajah| C["Return: Error\n'No face detected'"]
    B -->|Wajah ditemukan| D["Pilih wajah terbesar"]
    D --> E1["MiniFASNet V2\ncrop 2.7×, 80×80"]
    D --> E2["MiniFASNet V1SE\ncrop 4.0×, 80×80"]
    D --> E3["AntiSpoofMN3\ncrop bbox, 128×128"]
    E1 --> F["p_spoof_v2"]
    E2 --> G["p_spoof_v1se"]
    E3 --> H["p_spoof_mn3"]
    F --> I["Ensemble Strategy"]
    G --> I
    H --> I
    I --> J["Skor Ensemble"]
    J --> K{"skor < threshold?"}
    K -->|Ya| L["Verdict: LIVE"]
    K -->|Tidak| M["Verdict: SPOOF"]
```

---

## 5. Kebutuhan Data

### 5.1 Format Input

| Jenis Input   | Format                        | Resolusi Minimum | Channel | Catatan                              |
| ------------- | ----------------------------- | ---------------- | ------- | ------------------------------------ |
| Citra tunggal | JPEG, PNG                     | 320 × 320 px     | BGR     | Via file upload atau base64          |
| Frame video   | Frame dari MJPEG/H.264 stream | 320 × 320 px     | BGR     | Diencode per frame atau batch        |
| SDK input     | `np.ndarray`                  | 320 × 320 px     | BGR     | Shape `(H, W, 3)`, dtype `uint8`    |

### 5.2 Format Output (FASResult Schema)

```json
{
  "verdict": "string (LIVE | SPOOF | UNCERTAIN)",
  "is_live": "boolean",
  "confidence": "float [0, 1]",
  "spoof_probability": "float [0, 1]",
  "scores": {
    "minifas_v2": "float [0, 1]",
    "minifas_v1se": "float [0, 1]",
    "mn3": "float [0, 1]"
  },
  "face_bbox": {
    "x": "float",
    "y": "float",
    "w": "float",
    "h": "float"
  },
  "decision_threshold": "float"
}
```

### 5.3 Model ONNX yang Digunakan

| Model                            | File                               | Ukuran  | Input Size | Deskripsi                                  |
| -------------------------------- | ---------------------------------- | ------- | ---------- | ------------------------------------------ |
| YuNet Face Detector              | `face_detection_yunet_2023mar.onnx`| ~232 KB | Dinamis    | Deteksi wajah, 5-landmark                  |
| MiniFASNet V2                    | `2.7_80x80_MiniFASNetV2.onnx`     | ~1.7 MB | 80 × 80    | PAD 3-kelas, crop scale 2.7               |
| MiniFASNet V1SE                  | `4_0_0_80x80_MiniFASNetV1SE.onnx` | ~1.7 MB | 80 × 80    | PAD 3-kelas, crop scale 4.0               |
| anti-spoof-mn3 (MobileNetV3)    | `anti-spoof-mn3.onnx`             | ~12 MB  | 128 × 128  | PAD biner, CelebA-Spoof trained            |

### 5.4 Dataset Evaluasi

| Dataset          | Tipe              | Jenis Serangan           | Split          | Domain         |
| ---------------- | ----------------- | ------------------------ | -------------- | -------------- |
| CelebA-Spoof     | Citra (parquet)   | Campuran                 | train/dev/test | Terlihat       |
| CASIA-FASD       | Citra (frame)     | Print, print cut, replay | train/test     | Terlihat       |
| LCC-FASD         | Citra             | Replay/print             | dev/test       | Terlihat       |
| UniqueData       | Video             | Replay                   | train/dev/test | Terlihat       |
| UniDataPro       | Video + citra     | Replay                   | train/dev/test | Terlihat       |
| Axon Cut         | Video             | Print cut-out            | train/dev/test | Terlihat       |
| UQ Display       | Video             | Replay                   | train/dev/test | Terlihat       |
| Axon FAS         | Video + citra     | Replay                   | train/dev/test | Terlihat       |
| **UQ Webcam**    | Video             | Print, replay, mask      | **test only**  | **Tak terlihat** |
| **UQ On-Device** | Video             | Print, replay, mask      | **test only**  | **Tak terlihat** |
| **NUAA**         | Citra             | Print                    | **test only**  | **Tak terlihat** |
| **SecondLife**    | Citra             | Print, replay, 3D mask   | **test only**  | **Tak terlihat** |

---

## 6. Atribut Kualitas

### 6.1 Matriks Atribut Kualitas

| Atribut            | Target                                           | Metode Verifikasi                          |
| ------------------ | ------------------------------------------------ | ------------------------------------------ |
| **Latensi**        | < 200 ms per frame (CPU)                         | Benchmark dengan `time.perf_counter()`     |
| **Akurasi**        | EER ≤ 5%, BPCER@APCER=5% ≤ 10%                  | Evaluasi pada dataset gabungan             |
| **Ketersediaan**   | 99.5% uptime                                     | Monitoring health check endpoint           |
| **Modularitas**    | Dapat digunakan sebagai library atau REST API     | Test integrasi kedua mode                  |
| **Portabilitas**   | Berjalan pada Linux dan macOS, CPU-only           | CI/CD pipeline multi-platform              |
| **Keamanan**       | Tanpa persistensi citra, log bersih               | Review kode dan audit                      |
| **Maintainability**| Menambah model baru tanpa ubah pipeline inti      | Test dengan model dummy                    |
| **Testability**    | Unit test, integration test, benchmark tersedia   | `pytest` test suite                        |

### 6.2 Standar Kepatuhan

- **ISO/IEC 30107-3:2023** — Semua metrik akurasi dilaporkan sesuai standar ini.
- **ISO/IEC 30107-1:2023** — Framework PAD diikuti dalam desain sistem.
- Pelaporan metrik HARUS mencakup: APCER per jenis serangan, BPCER, ACER, EER, AUC, dan interval kepercayaan (Wilson).

---

## 7. Lampiran

### 7.1 Struktur Direktori Proyek

```
fas-service/
├── src/fas_service/
│   ├── __init__.py          # Ekspor publik: FASPipeline, FASResult, FASVerdict
│   ├── api.py               # FastAPI REST server + main()
│   ├── config.py            # Pydantic Settings (YAML + env)
│   ├── face.py              # YuNet face detector
│   ├── metrics.py           # Metrik ISO 30107-3
│   ├── pad_models.py        # Pembungkus model PAD ONNX
│   ├── pipeline.py          # FASPipeline orchestrator
│   └── schemas.py           # Pydantic request/response models
├── models/                  # File model ONNX
│   ├── face_detection_yunet_2023mar.onnx
│   ├── 2.7_80x80_MiniFASNetV2.onnx
│   ├── 4_0_0_80x80_MiniFASNetV1SE.onnx
│   └── anti-spoof-mn3.onnx
├── tests/
│   ├── test_pipeline.py     # Unit test pipeline
│   └── test_api.py          # Integration test API
├── scripts/
│   ├── prep_data.py         # Preprocessing dataset
│   ├── build_index.py       # Gabung indeks dataset
│   └── train.py             # Training model baru
├── config.yaml              # Konfigurasi default
├── pyproject.toml           # Metadata proyek & dependensi
└── docs/
    ├── SRS.md               # Dokumen ini
    └── PRD.md               # Product Requirements Document
```

### 7.2 Konfigurasi Default (config.yaml)

```yaml
models:
  face_detector:
    path: models/face_detection_yunet_2023mar.onnx
    score_threshold: 0.6
    max_side: 640
  minifas_v2:
    path: models/2.7_80x80_MiniFASNetV2.onnx
    scale: 2.7
  minifas_v1se:
    path: models/4_0_0_80x80_MiniFASNetV1SE.onnx
    scale: 4.0
  mn3:
    path: models/anti-spoof-mn3.onnx

ensemble:
  strategy: weighted
  weights:
    minifas_v2: 0.3
    minifas_v1se: 0.3
    mn3: 0.4

threshold:
  decision: 0.5
  uncertain_band: 0.1  # zona UNCERTAIN: [decision - band, decision + band]

api:
  host: 0.0.0.0
  port: 8000
  cors_origins:
    - "*"
```

### 7.3 Matriks Ketertelusuran Kebutuhan

| Kebutuhan   | Modul Implementasi          | Test Case                    |
| ----------- | --------------------------- | ---------------------------- |
| FR-DET-*    | `face.py`                   | `test_pipeline.py::test_det` |
| FR-PAD-*    | `pad_models.py`             | `test_pipeline.py::test_pad` |
| FR-ENS-*    | `pipeline.py`               | `test_pipeline.py::test_ens` |
| FR-VER-*    | `pipeline.py`, `schemas.py` | `test_pipeline.py::test_ver` |
| FR-API-*    | `api.py`, `schemas.py`      | `test_api.py::test_*`        |
| FR-VID-*    | `pipeline.py`               | `test_pipeline.py::test_vid` |
| FR-CFG-*    | `config.py`                 | `test_pipeline.py::test_cfg` |
| NFR-PERF-*  | Seluruh modul               | Benchmark script             |
| NFR-ACC-*   | `metrics.py`, eval scripts  | `scripts/eval_baselines.py`  |

---

*Dokumen ini akan diperbarui seiring perkembangan proyek. Versi terakhir diperbarui pada November 2026.*
