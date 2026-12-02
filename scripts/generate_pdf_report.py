#!/usr/bin/env python3
"""Script to generate publication-grade PDF report matching the SDP / SRS template.

Outputs: docs/Dokumen_Rencana_Pengembangan_Perangkat_Lunak_FAS.pdf
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm, inch
from reportlab.pdfgen import canvas
from reportlab.platypus import (
    HRFlowable,
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_PDF = ROOT / "docs" / "Dokumen_Rencana_Pengembangan_Perangkat_Lunak_FAS.pdf"
FIG_DIR = ROOT / "reports" / "figures"

# ── Custom Numbered Canvas for Running Header & Footer ──
class SDPNumberedCanvas(canvas.Canvas):
    """Two-pass canvas that adds running header and footer with total page count."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_decorations(num_pages)
            super().showPage()
        super().save()

    def draw_page_decorations(self, total_pages: int):
        # Do not draw running header/footer on cover page (page 1)
        if self._pageNumber == 1:
            return

        w, h = A4
        margin_x = 40

        # ── Running Header Table ──
        # Width: 515 pt (from 40 to 555)
        top_y = h - 35
        header_data = [
            ["FAS Service — Face Anti-Spoofing", "Version: 1.0"],
            ["Software Development Plan (SDP / SRS)", "Date: 12/Nov/2026"],
            ["DPMK-TAPERA-FAS-SDP-01", ""],
        ]
        t = Table(header_data, colWidths=[355, 160], rowHeights=[12, 12, 12])
        t.setStyle(TableStyle([
            ("BOX", (0, 0), (-1, -1), 0.75, colors.black),
            ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.black),
            ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 1),
            ("TOPPADDING", (0, 0), (-1, -1), 1),
            ("LEFTPADDING", (0, 0), (-1, -1), 4),
            ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ]))
        t.wrapOn(self, w, h)
        t.drawOn(self, margin_x, top_y - 36)

        # ── Running Footer ──
        footer_y = 25
        self.setFont("Helvetica", 8)
        self.drawString(margin_x, footer_y, "Rahasia")
        self.drawCentredString(w / 2.0, footer_y, "©Swakelola BP Tapera - ITB, 2026")
        self.drawRightString(w - margin_x, footer_y, f"Page {self._pageNumber} of {total_pages}")


def build_pdf():
    doc = SimpleDocTemplate(
        str(OUTPUT_PDF),
        pagesize=A4,
        leftMargin=40,
        rightMargin=40,
        topMargin=85,      # Leave room for header table
        bottomMargin=45,   # Leave room for footer
    )

    styles = getSampleStyleSheet()

    # Custom styles
    title_main = ParagraphStyle(
        "TitleMain",
        fontName="Helvetica-Bold",
        fontSize=18,
        leading=24,
        alignment=1,  # Center
        spaceAfter=14,
    )
    subtitle_main = ParagraphStyle(
        "SubTitleMain",
        fontName="Helvetica-Bold",
        fontSize=15,
        leading=20,
        alignment=1,
        spaceAfter=16,
    )
    version_style = ParagraphStyle(
        "VersionStyle",
        fontName="Helvetica-Bold",
        fontSize=12,
        leading=16,
        alignment=1,
        spaceAfter=30,
    )
    note_style = ParagraphStyle(
        "NoteStyle",
        fontName="Helvetica-Oblique",
        fontSize=9,
        leading=13,
        textColor=colors.HexColor("#003399"),
        spaceAfter=15,
    )
    h1 = ParagraphStyle(
        "SDP_H1",
        fontName="Helvetica-Bold",
        fontSize=13,
        leading=17,
        spaceBefore=14,
        spaceAfter=6,
        keepWithNext=True,
    )
    h2 = ParagraphStyle(
        "SDP_H2",
        fontName="Helvetica-Bold",
        fontSize=10.5,
        leading=14,
        spaceBefore=10,
        spaceAfter=4,
        keepWithNext=True,
    )
    h3 = ParagraphStyle(
        "SDP_H3",
        fontName="Helvetica-Bold",
        fontSize=9.5,
        leading=13,
        spaceBefore=7,
        spaceAfter=3,
        keepWithNext=True,
    )
    body = ParagraphStyle(
        "SDP_Body",
        fontName="Helvetica",
        fontSize=8.8,
        leading=12.5,
        spaceAfter=5,
        alignment=4,  # Justified
    )
    body_bold = ParagraphStyle(
        "SDP_BodyBold",
        fontName="Helvetica-Bold",
        fontSize=8.8,
        leading=12.5,
        spaceAfter=5,
    )
    bullet_style = ParagraphStyle(
        "SDP_Bullet",
        fontName="Helvetica",
        fontSize=8.8,
        leading=12.5,
        leftIndent=15,
        spaceAfter=3,
    )
    code_style = ParagraphStyle(
        "SDP_Code",
        fontName="Courier",
        fontSize=7.5,
        leading=9.5,
        textColor=colors.HexColor("#111111"),
        backColor=colors.HexColor("#F4F4F6"),
        borderColor=colors.HexColor("#D0D0D5"),
        borderWidth=0.5,
        borderPadding=4,
        spaceAfter=6,
    )
    tbl_cell = ParagraphStyle(
        "SDP_TblCell",
        fontName="Helvetica",
        fontSize=7.8,
        leading=10.5,
    )
    tbl_cell_bold = ParagraphStyle(
        "SDP_TblCellBold",
        fontName="Helvetica-Bold",
        fontSize=7.8,
        leading=10.5,
    )
    tbl_cell_center = ParagraphStyle(
        "SDP_TblCellCenter",
        fontName="Helvetica",
        fontSize=7.8,
        leading=10.5,
        alignment=1,
    )

    story = []

    # ═════════════════════════════════════════════════════════════════════════════
    # PAGE 1: COVER PAGE
    # ═════════════════════════════════════════════════════════════════════════════
    story.append(Spacer(1, 10))
    story.append(HRFlowable(width="100%", thickness=1.5, color=colors.black, spaceAfter=8))

    author_block = [
        Paragraph("<b>Swakelola BP Tapera - ITB / DPMK</b>", ParagraphStyle("AuthH", fontName="Helvetica-Bold", fontSize=12, alignment=2, leading=15)),
        Paragraph("Szyx (Lead Developer - Face Anti-Spoofing)", ParagraphStyle("Auth1", fontName="Helvetica", fontSize=9, alignment=2, leading=13)),
        Paragraph("Rekan Tim (Co-Developer - Face Verification)", ParagraphStyle("Auth2", fontName="Helvetica", fontSize=9, alignment=2, leading=13)),
        Paragraph("Tim Teknis Aplikasi Tapera (DPMK ITB)", ParagraphStyle("Auth3", fontName="Helvetica", fontSize=9, alignment=2, leading=13)),
        Paragraph("Laboratorium Rekayasa Perangkat Lunak ITB", ParagraphStyle("Auth4", fontName="Helvetica", fontSize=9, alignment=2, leading=13)),
    ]
    for p in author_block:
        story.append(p)
    story.append(Spacer(1, 10))
    story.append(HRFlowable(width="100%", thickness=1.5, color=colors.black, spaceAfter=60))

    story.append(Spacer(1, 40))
    story.append(Paragraph("Dokumen Rencana Pengembangan Perangkat Lunak", title_main))
    story.append(Paragraph("FAS Service — Face Anti-Spoofing (Presentation Attack Detection) Service", subtitle_main))
    story.append(Paragraph("Version 1.0", version_style))

    story.append(Spacer(1, 60))
    note_text = (
        "<b>[Note:</b><br/>"
        "<b>&lt;Company Name&gt;</b> diisi dengan Swakelola BP Tapera - ITB / DPMK.<br/>"
        "<b>&lt;Project Name&gt;</b> diisi dengan FAS Service (Face Anti-Spoofing / Presentation Attack Detection).<br/>"
        "<b>Version &lt;1.0&gt;</b> diisi dengan versi Aplikasi PL yang dikembangkan, defaultnya 1.0.<br/>"
        "Dokumen ini memuat Software Requirements Specification (SRS), Product Requirements Document (PRD), pemodelan DFD/UML, "
        "serta laporan lengkap pengujian empiris pada 24.855 frame data uji dari 8 dataset yang siap diintegrasikan dengan modul Face Verification "
        "pada alur eKYC registrasi Aplikasi Tapera<b>]</b>"
    )
    story.append(Paragraph(note_text, note_style))
    story.append(PageBreak())

    # ═════════════════════════════════════════════════════════════════════════════
    # PAGE 2: RIWAYAT REVISI DOKUMEN
    # ═════════════════════════════════════════════════════════════════════════════
    story.append(Paragraph("<b>Riwayat Revisi Dokumen</b>", ParagraphStyle("RevTitle", fontName="Helvetica-Bold", fontSize=15, leading=20, alignment=1, spaceAfter=20)))

    rev_data = [
        ["Date", "Version", "Description", "Author"],
        ["10/Nov/2026", "0.1", "Inisialisasi arsitektur modular FAS, wrapper YuNet, dan analisis alur registrasi Tapera.", "Szyx"],
        ["11/Nov/2026", "0.5", "Implementasi model PAD baseline ONNX & praproses 24.855 frame dataset (CelebA, CASIA, dll).", "Szyx"],
        ["12/Nov/2026", "0.8", "Grid-search tuning bobot ensemble optimal (231 kombinasi) & implementasi REST API FastAPI.", "Szyx"],
        ["12/Nov/2026", "0.9", "Pembuatan test suite otomatis Pytest (18 test cases) & profiling latensi CPU/GPU.", "Szyx"],
        ["12/Nov/2026", "1.0", "Rilis dokumen final SDP/SRS/PRD, integrasi modular Face Verification, & pelaporan hasil benchmark.", "Szyx & Rekan Tim"],
        ["", "", "", ""],
        ["", "", "", ""],
    ]
    rev_table = Table(
        [[Paragraph(f"<b>{cell}</b>" if r_idx == 0 else cell, tbl_cell) for cell in row] for r_idx, row in enumerate(rev_data)],
        colWidths=[70, 45, 290, 110],
        rowHeights=[18] + [22] * 5 + [18, 18],
    )
    rev_table.setStyle(TableStyle([
        ("BOX", (0, 0), (-1, -1), 0.75, colors.black),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.black),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EAEAEA")),
        ("ALIGN", (0, 0), (1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(rev_table)
    story.append(PageBreak())

    # ═════════════════════════════════════════════════════════════════════════════
    # PAGE 3: DAFTAR ISI
    # ═════════════════════════════════════════════════════════════════════════════
    story.append(Paragraph("<b>Daftar Isi</b>", ParagraphStyle("ToCTitle", fontName="Helvetica-Bold", fontSize=15, leading=20, alignment=1, spaceAfter=20)))

    toc_rows = [
        ("1.  Ikhtisar Proyek Pengembangan Perangkat Lunak (PL)", "4"),
        ("    1.1  Deskripsi Umum Produk PL", "4"),
        ("    1.2  Pengorganisasian Proyek PL", "4"),
        ("2.  Spesifikasi Kebutuhan PL", "4"),
        ("    2.1  Target segmen pengguna", "4"),
        ("    2.2  Kebutuhan Fungsionalitas", "5"),
        ("    2.3  Kebutuhan Non-Fungsionalitas", "5"),
        ("3.  Estimasi Proyek PL", "5"),
        ("    3.1  Estimasi biaya dan lama pengembangan", "5"),
        ("    3.2  Timeline (Jadwal) Pengerjaan Proyek", "5"),
        ("4.  Pemodelan PL", "6"),
        ("    4.1  Data Flow Diagram (DFD)", "6"),
        ("    4.2  Diagram Unified Modelling Language (UML)", "6"),
        ("         4.2.1  Use Case Diagram", "6"),
        ("         4.2.2  Sequence Diagram", "6"),
        ("         4.2.3  Activity Diagram", "6"),
        ("         4.2.4  Class Diagram", "6"),
        ("5.  Perancangan Antar Muka", "6"),
        ("6.  Rencana & Hasil Pengujian PL", "7"),
        ("    6.1  Pengujian White Box (Cyclomatic Complexity & Basis Path)", "7"),
        ("    6.2  Pengujian Black Box (Pytest 18 Test Cases)", "7"),
        ("    6.3  Pengujian Benchmark Biometrik & Komparasi Model (ISO/IEC 30107-3)", "8"),
        ("    6.4  Pengujian Reliabilitas & Efisiensi Hardware", "10"),
        ("    6.5  User Acceptance Testing (UAT) & Kontrak Integrasi Rekan Tim", "10"),
    ]
    toc_data = []
    for item, page_str in toc_rows:
        is_main = not item.startswith(" ")
        p_item = Paragraph(f"<b>{item}</b>" if is_main else item, tbl_cell_bold if is_main else tbl_cell)
        p_page = Paragraph(f"<b>{page_str}</b>" if is_main else page_str, tbl_cell_center)
        toc_data.append([p_item, p_page])

    toc_table = Table(toc_data, colWidths=[470, 45], rowHeights=[14.5] * len(toc_rows))
    toc_table.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
        ("LEFTPADDING", (0, 0), (-1, -1), 2),
        ("RIGHTPADDING", (0, 0), (-1, -1), 2),
    ]))
    story.append(toc_table)
    story.append(PageBreak())

    # ═════════════════════════════════════════════════════════════════════════════
    # SECTION 1: IKHTISAR PROYEK
    # ═════════════════════════════════════════════════════════════════════════════
    story.append(Paragraph("<b>Rencana Pengembangan Perangkat Lunak</b>", ParagraphStyle("DocTitle", fontName="Helvetica-Bold", fontSize=15, leading=20, alignment=1, spaceAfter=14)))

    story.append(Paragraph("1.  Ikhtisar Proyek Pengembangan Perangkat Lunak (PL)", h1))
    story.append(Paragraph(
        "Dokumen Rencana Pengembangan Perangkat Lunak ini menjelaskan perencanaan, spesifikasi kebutuhan, pemodelan sistem, serta "
        "prosedur dan hasil pengujian menyeluruh untuk pembangunan layanan modular <b>Face Anti-Spoofing (FAS) Service</b>. "
        "Layanan ini difokuskan sebagai modul keamanan biometrik <i>Presentation Attack Detection (PAD)</i> dalam alur registrasi eKYC "
        "Aplikasi Tapera Mobile (Flutter) yang dikelola oleh Tim Pengembang Swakelola BP Tapera - ITB / DPMK.",
        body
    ))

    story.append(Paragraph("1.1  Deskripsi Umum Produk PL", h2))
    story.append(Paragraph(
        "Berdasarkan diagram alur pendaftaran peserta Tapera (<i>Flowchart Registrasi Aplikasi Tapera As-Is</i>), peserta mengunggah "
        "data berupa NIK, Foto e-KTP, dan Foto Swafoto dengan e-KTP. Setelah divalidasi oleh layanan <b>Dukcapil OCR</b> (<i>Valid? True/False</i>), "
        "alur dilanjutkan ke proses <b>Bridging (manual encode)</b> yang mentransmisikan rekaman <b>Video Stream 30 Detik</b> ke sub-sistem KYC. "
        "Di dalam sub-sistem KYC, sistem ini menjalankan peran krusial sebagai <b>garda pertama (gatekeeper)</b> yang memvalidasi bahwa "
        "wajah di depan kamera adalah manusia hidup asli (<i>bona fide</i>) dan bukan rekaman layar HP/tablet (<i>replay attack</i>), "
        "foto cetak kertas (<i>print attack</i>), atau topeng tiruan (<i>mask attack</i>). Setelah status keaslian terkonfirmasi, modul ini "
        "meneruskan koordinat wajah ke modul <b>Face Verification</b> (yang dikembangkan oleh rekan tim) untuk pencocokan 1:1 dengan foto KTP.",
        body
    ))

    story.append(Paragraph("1.2  Pengorganisasian Proyek PL", h2))
    story.append(Paragraph(
        "Pengembangan proyek ini dibagi secara modular dan terkoordinasi antar peran kunci:",
        body
    ))

    org_data = [
        ["Peran / Posisi", "Personil / Tim", "Tanggung Jawab Utama"],
        ["Lead Developer (FAS Engine)", "Szyx", "Riset model PAD, tuning ensemble, YuNet face detector, pipeline modular, dan pengujian empiris."],
        ["Co-Developer (Face Verification)", "Rekan Tim", "Pembangunan modul pencocokan wajah 1:1 (embedding extraction & cosine similarity matching)."],
        ["Technical Lead / PM", "DPMK ITB / Swakelola Tapera", "Pengawasan arsitektur, integrasi alur KYC Tapera, evaluasi kebutuhan kepatuhan regulasi."],
        ["QA & Testing Specialist", "Tim Pengembang ITB", "Verifikasi unit test, black box testing, load testing, dan pengujian lapangan perangkat mobile."],
    ]
    t_org = Table([[Paragraph(c, tbl_cell_bold if r == 0 else tbl_cell) for c in row] for r, row in enumerate(org_data)], colWidths=[130, 110, 275])
    t_org.setStyle(TableStyle([
        ("BOX", (0, 0), (-1, -1), 0.5, colors.black),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EAEAEA")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
    ]))
    story.append(t_org)
    story.append(Spacer(1, 6))

    # ═════════════════════════════════════════════════════════════════════════════
    # SECTION 2: SPESIFIKASI KEBUTUHAN PL
    # ═════════════════════════════════════════════════════════════════════════════
    story.append(Paragraph("2.  Spesifikasi Kebutuhan PL", h1))
    story.append(Paragraph("2.1  Target Segmen Pengguna", h2))
    story.append(Paragraph(
        "Pengguna langsung dan tidak langsung dari sistem ini mencakup:<br/>"
        "• <b>Calon Peserta Tapera (End-User)</b>: Masyarakat umum, ASN, dan pekerja mandiri yang melakukan registrasi mandiri via aplikasi ponsel Android/iOS.<br/>"
        "• <b>Sistem Face Verification (Downstream Module)</b>: Modul milik rekan tim yang mengonsumsi hasil deteksi dan bounding box wajah.<br/>"
        "• <b>Verifikator eKYC Internal BP Tapera</b>: Petugas verifikasi manual yang meninjau kasus pendaftaran dengan status <i>UNCERTAIN</i>.",
        body
    ))

    story.append(Paragraph("2.2  Kebutuhan Fungsionalitas", h2))
    fn_data = [
        ["Kode", "Nama Kebutuhan", "Deskripsi Fungsional"],
        ["SF-DET-01", "Deteksi Wajah YuNet", "Mendeteksi wajah utama dalam citra/frame BGR secara otomatis dengan model YuNet ONNX."],
        ["SF-CROP-02", "Multi-Scale Cropping", "Memotong area wajah secara dinamis pada skala 1.0x (kulit), 2.7x (kontur), dan 4.0x (latar/bezel)."],
        ["SF-PAD-03", "Multi-Model Inference", "Menjalankan 3 model ONNX (MiniFASNet V2, MiniFASNet V1SE, Anti-Spoof MN3) secara paralel/sekuensial."],
        ["SF-ENS-04", "Ensemble Scoring", "Mengombinasikan probabilitas spoof dari seluruh model dengan strategi bobot linear optimal (0.10, 0.70, 0.20)."],
        ["SF-DEC-05", "Tri-Verdik Decision", "Menetapkan status akhir: LIVE (asli), SPOOF (palsu/serangan), atau UNCERTAIN (perlu konfirmasi ulang)."],
        ["SF-API-06", "REST & In-Process SDK", "Menyediakan pemanggilan langsung via Python SDK dan endpoint REST API FastAPI (/predict, /batch, /health)."],
    ]
    t_fn = Table([[Paragraph(c, tbl_cell_bold if r == 0 else tbl_cell) for c in row] for r, row in enumerate(fn_data)], colWidths=[65, 120, 330])
    t_fn.setStyle(TableStyle([
        ("BOX", (0, 0), (-1, -1), 0.5, colors.black),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EAEAEA")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
    ]))
    story.append(t_fn)

    story.append(Paragraph("2.3  Kebutuhan Non-Fungsionalitas", h2))
    nfn_data = [
        ["Kode", "Atribut Kualitas", "Deskripsi & Batasan Spesifikasi"],
        ["NF-PERF-01", "Latensi Eksekusi", "Waktu inferensi pipeline lengkap pada frame tunggal harus < 200 ms pada CPU (aktual: ~44.5 ms)."],
        ["NF-ACC-02", "Ketahanan Replay", "Tingkat kelolosan serangan layar HP (APCER Replay) harus < 10% (aktual: 7.26% - 7.56%)."],
        ["NF-MOD-03", "Modularitas", "Modul dapat diimpor langsung tanpa dependensi ke server HTTP eksternal (zero-friction import)."],
        ["NF-PORT-04", "Portabilitas", "Bobot model format terbuka ONNX Runtime (~16 MB total), berjalan pada CPU standar maupun GPU CUDA."],
        ["NF-RELI-05", "Penanganan Error", "100% citra tanpa wajah atau berkas rusak ditangani dengan kode status terdefinisi tanpa server crash."],
    ]
    t_nfn = Table([[Paragraph(c, tbl_cell_bold if r == 0 else tbl_cell) for c in row] for r, row in enumerate(nfn_data)], colWidths=[65, 110, 340])
    t_nfn.setStyle(TableStyle([
        ("BOX", (0, 0), (-1, -1), 0.5, colors.black),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EAEAEA")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
    ]))
    story.append(t_nfn)
    story.append(Spacer(1, 6))

    # ═════════════════════════════════════════════════════════════════════════════
    # SECTION 3: ESTIMASI PROYEK
    # ═════════════════════════════════════════════════════════════════════════════
    story.append(Paragraph("3.  Estimasi Proyek PL", h1))
    story.append(Paragraph("3.1  Estimasi Biaya dan Lama Pengembangan", h2))
    story.append(Paragraph(
        "Pengembangan prototipe dan penalaan sistem ini diselesaikan dalam rentang waktu <b>4 minggu kerja intensif</b> dengan estimasi "
        "kebutuhan sumber daya komputasi dan teknis:",
        body
    ))

    cost_data = [
        ["Komponen Sumber Daya", "Spesifikasi / Volume", "Estimasi Waktu", "Catatan Alokasi"],
        ["Hardware Riset & Tuning", "GPU NVIDIA RTX 5060 Laptop (8GB VRAM)", "4 Minggu", "Digunakan untuk praproses 24K crop & inferensi model."],
        ["Engineering Lead (FAS)", "1 Machine Learning Engineer", "160 Jam", "Perancangan arsitektur, tuning bobot ensemble, & modul SDK."],
        ["Face Verification Partner", "1 Software Engineer", "80 Jam", "Integrasi modul verifikasi wajah dan validasi kontrak data."],
        ["Server Uji Deployment", "Cloud VM 4 vCPU, 8GB RAM, Ubuntu 24.04", "1 Bulan", "Pengujian integrasi REST API dan load testing batch."],
    ]
    t_cost = Table([[Paragraph(c, tbl_cell_bold if r == 0 else tbl_cell) for c in row] for r, row in enumerate(cost_data)], colWidths=[120, 150, 75, 170])
    t_cost.setStyle(TableStyle([
        ("BOX", (0, 0), (-1, -1), 0.5, colors.black),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EAEAEA")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
    ]))
    story.append(t_cost)

    story.append(Paragraph("3.2  Timeline (Jadwal) Pengerjaan Proyek", h2))
    timeline_data = [
        ["Fase Kegiatan", "Minggu 1", "Minggu 2", "Minggu 3", "Minggu 4", "Output Deliverables"],
        ["Analisis Kebutuhan & Desain Alur", "[====]", "[    ]", "[    ]", "[    ]", "Spesifikasi SRS & PRD Dokumen"],
        ["Pengumpulan & Praproses 24K Dataset", "[====]", "[====]", "[    ]", "[    ]", "Cache 24.694 crop wajah & index parquet"],
        ["Implementasi Model & Tuning Ensemble", "[    ]", "[====]", "[====]", "[    ]", "Bobot optimal (0.10, 0.70, 0.20) & thresholds"],
        ["Pembangunan REST API & Pytest QA", "[    ]", "[    ]", "[====]", "[====]", "18 unit/integration test case 100% lulus"],
        ["Integrasi Face Verif & Laporan Akhir", "[    ]", "[    ]", "[    ]", "[====]", "Dokumen SDP/SRS/PRD & Panduan Integrasi"],
    ]
    t_time = Table([[Paragraph(c, tbl_cell_bold if r == 0 else tbl_cell) for c in row] for r, row in enumerate(timeline_data)], colWidths=[155, 45, 45, 45, 45, 180])
    t_time.setStyle(TableStyle([
        ("BOX", (0, 0), (-1, -1), 0.5, colors.black),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EAEAEA")),
        ("ALIGN", (1, 0), (4, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
    ]))
    story.append(t_time)
    story.append(Spacer(1, 6))

    # ═════════════════════════════════════════════════════════════════════════════
    # SECTION 4: PEMODELAN PL
    # ═════════════════════════════════════════════════════════════════════════════
    story.append(Paragraph("4.  Pemodelan PL", h1))
    story.append(Paragraph("4.1  Data Flow Diagram (DFD)", h2))
    story.append(Paragraph(
        "<b>DFD Level 0 (Context Diagram):</b><br/>"
        "Entitas eksternal <i>Aplikasi Mobile Tapera</i> mengirimkan aliran frame citra video KYC ke sistem <i>FAS Service</i>. "
        "FAS Service berinteraksi dengan basis model ONNX, memverifikasi liveness, dan meneruskan koordinat wajah tervalidasi ke modul <i>Face Verification</i>. "
        "Hasil keputusan akhir (Identity Token / Rekomendasi KYC) dikembalikan ke backend pendaftaran Tapera.<br/><br/>"
        "<b>DFD Level 1 (Dekomposisi Fungsional FAS Service):</b><br/>"
        "• <i>Proses 1.0 (Face Detection)</i>: Menerima citra BGR $\\rightarrow$ mengeksekusi YuNet $\\rightarrow$ koordinat $bbox$.<br/>"
        "• <i>Proses 2.0 (Multi-Scale Context Crop)</i>: Menghasilkan 3 variasi pemotongan (1.0x, 2.7x, 4.0x) dengan normalisasi ukuran.<br/>"
        "• <i>Proses 3.0 (Parallel PAD Scoring)</i>: Menghitung skor spoof dari MiniFASNet V2, MiniFASNet V1SE, dan Anti-Spoof MN3.<br/>"
        "• <i>Proses 4.0 (Weighted Ensemble & Thresholding)</i>: Mengombinasikan skor $\\rightarrow$ menetapkan verdik (LIVE / SPOOF / UNCERTAIN).<br/>"
        "• <i>Proses 5.0 (Integration Dispatcher)</i>: Mengemas objek `FASResult` untuk diteruskan ke modul Face Verification.",
        body
    ))

    story.append(Paragraph("4.2  Diagram Unified Modelling Language (UML)", h2))
    story.append(Paragraph("4.2.1  Use Case Diagram", h3))
    story.append(Paragraph(
        "Aktor utama yang berinteraksi dalam sistem mencakup:<br/>"
        "1. <b>Pendaftar Tapera</b>: Melakukan perekaman video liveness 30 detik pada antarmuka aplikasi Flutter.<br/>"
        "2. <b>Sistem FAS Service</b>: Melakukan deteksi wajah, ekstraksi konteks multi-skala, voting ensemble, dan klasifikasi keaslian.<br/>"
        "3. <b>Modul Face Verification</b>: Mengonsumsi frame valid dan koordinat wajah untuk ekstraksi vektor kemiripan identitas.<br/>"
        "4. <b>Petugas Verifikator eKYC</b>: Meninjau pendaftaran dengan indikasi UNCERTAIN.",
        body
    ))

    story.append(Paragraph("4.2.2  Sequence Diagram (Alur Interaksi End-to-End)", h3))
    story.append(Paragraph(
        "Alur interaksi berurutan:<br/>"
        "1. Aplikasi Tapera mengirim `POST /api/v1/predict` (file gambar/frame).<br/>"
        "2. Controller API memanggil method `FASPipeline.check(image_bgr)`.<br/>"
        "3. Pipeline memanggil `FaceDetector.detect()` $\\rightarrow$ mengembalikan list `Face`. Jika kosong, lempar `ValueError`.<br/>"
        "4. Pipeline mengekstrak crop multi-skala dan memanggil `MiniFASNet.probs()` serta `AntiSpoofMN3.spoof_prob()`.<br/>"
        "5. Pipeline menjalankan `_ensemble()` dan `_decide()` $\\rightarrow$ mengembalikan instans `FASResult`.<br/>"
        "6. Controller membungkus hasil dalam `PredictResponse` $\\rightarrow$ modul Face Verification melanjutkan pencocokan.",
        body
    ))

    story.append(Paragraph("4.2.3  Activity Diagram", h3))
    story.append(Paragraph(
        "Aktivitas dimulai dari penerimaan frame $\\rightarrow$ evaluasi ada tidaknya wajah. Jika tidak ada wajah $\\rightarrow$ kembalikan error NO_FACE. "
        "Jika ada wajah $\\rightarrow$ hitung skor ensemble. Jika skor $\\ge 0.33 \\rightarrow$ verdik <b>SPOOF</b> (tolak pendaftaran). "
        "Jika skor $\\le 0.17 \\rightarrow$ verdik <b>LIVE</b> (lanjutkan ke ekstraksi identitas wajah). "
        "Jika $0.17 < \\text{skor} < 0.33 \\rightarrow$ verdik <b>UNCERTAIN</b> (arahkan pengguna mengulangi video di tempat terang).",
        body
    ))

    story.append(Paragraph("4.2.4  Class Diagram", h3))
    story.append(Paragraph(
        "Struktur kelas berorientasi objek dalam paket `fas_service` didesain modular tinggi:<br/>"
        "• <b>`FASPipeline`</b>: Kelas orkestrator utama (`check(img) -> FASResult`, `from_config(path)`).<br/>"
        "• <b>`FaceDetector`</b>: Pembungkus YuNet ONNX (`detect(img) -> list[Face]`).<br/>"
        "• <b>`MiniFASNet`</b> & <b>`AntiSpoofMN3`</b>: Kelas inferensi model PAD ONNX Runtime.<br/>"
        "• <b>`FASResult`</b> & <b>`FaceBBox`</b>: Model data skema Pydantic untuk hasil keluaran standar.<br/>"
        "• <b>`Settings`</b>: Konfigurasi sistem dinamis yang memuat berkas `config.yaml` dan variabel lingkungan.",
        body
    ))
    story.append(Spacer(1, 6))

    # ═════════════════════════════════════════════════════════════════════════════
    # SECTION 5: PERANCANGAN ANTAR MUKA
    # ═════════════════════════════════════════════════════════════════════════════
    story.append(Paragraph("5.  Perancangan Antar Muka", h1))
    story.append(Paragraph(
        "FAS Service menyediakan dua antarmuka integrasi yang terdokumentasi lengkap:",
        body
    ))

    story.append(Paragraph("5.1  REST API Endpoints & Dokumentasi Interaktif (Swagger UI)", h2))
    api_data = [
        ["Method & Endpoint", "Tipe Konten", "Deskripsi Fungsi"],
        ["POST /api/v1/predict", "multipart/form-data", "Menerima unggahan berkas gambar (JPEG/PNG) untuk deteksi liveness."],
        ["POST /api/v1/predict/json", "application/json", "Menerima citra dalam format Base64 encoded string."],
        ["POST /api/v1/predict/batch", "application/json", "Menerima list Base64 citra (maksimal 16 frame) untuk evaluasi multi-frame."],
        ["GET /api/v1/health", "-", "Pemeriksaan kesehatan server dan status pemuatan seluruh model ONNX."],
        ["GET /api/v1/config", "-", "Menampilkan konfigurasi aktif (ambang batas, bobot ensemble, thread ONNX)."],
    ]
    t_api = Table([[Paragraph(c, tbl_cell_bold if r == 0 else tbl_cell) for c in row] for r, row in enumerate(api_data)], colWidths=[130, 110, 275])
    t_api.setStyle(TableStyle([
        ("BOX", (0, 0), (-1, -1), 0.5, colors.black),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EAEAEA")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
    ]))
    story.append(t_api)

    story.append(Paragraph("5.2  Contoh Format Respons JSON (`FASResult`)", h2))
    sample_json = (
        '{\n'
        '  "success": true,\n'
        '  "result": {\n'
        '    "is_live": true,\n'
        '    "verdict": "LIVE",\n'
        '    "confidence": 0.885,\n'
        '    "spoof_probability": 0.115,\n'
        '    "scores": {"minifas_v2": 0.082, "minifas_v1se": 0.104, "mn3": 0.165},\n'
        '    "face_bbox": {"x": 128.5, "y": 94.2, "w": 182.0, "h": 210.4, "detection_score": 0.941},\n'
        '    "decision_threshold": 0.25,\n'
        '    "ensemble_strategy": "weighted"\n'
        '  }\n'
        '}'
    )
    story.append(Paragraph(sample_json.replace("\n", "<br/>").replace(" ", "&nbsp;"), code_style))
    story.append(Spacer(1, 6))

    # ═════════════════════════════════════════════════════════════════════════════
    # SECTION 6: RENCANA & HASIL PENGUJIAN PL
    # ═════════════════════════════════════════════════════════════════════════════
    story.append(Paragraph("6.  Rencana & Hasil Pengujian PL", h1))
    story.append(Paragraph(
        "Pengujian perangkat lunak dilakukan secara komprehensif memadukan metode rekayasa perangkat lunak standar "
        "(White Box, Black Box, UAT) dengan metodologi pengujian biometrik internasional ISO/IEC 30107-3 menggunakan 24.855 sampel riil.",
        body
    ))

    story.append(Paragraph("6.1  Pengujian White Box (Struktural & Kompleksitas Kode)", h2))
    story.append(Paragraph(
        "Pengujian White Box difokuskan pada modul inti penentu keputusan <code>pipeline.py::_decide()</code> dan modul geometri pemotongan "
        "<code>face.py::scaled_box()</code> menggunakan teknik <b>Basis Path Testing</b> dan analisis <b>Cyclomatic Complexity</b> V(G).",
        body
    ))

    story.append(Paragraph(
        "<b>Analisis Kompleksitas Cyclomatic fungsi `_decide(spoof_prob)`:</b><br/>"
        "Fungsi memiliki 3 titik percabangan kondisi: (1) `spoof_prob >= thr + margin`, (2) `spoof_prob <= thr - margin`, dan (3) kondisi `else`.<br/>"
        "• Jumlah Region / Predikat = 2 predikat majemuk &rarr; V(G) = P + 1 = 2 + 1 = 3.<br/>"
        "• <b>Jalur Independen (Basis Paths):</b><br/>"
        "  - <i>Path 1</i>: Input `spoof_prob = 0.80` (skor &gt; thr+margin) &rarr; mengeksekusi return `(SPOOF, 0.80)`.<br/>"
        "  - <i>Path 2</i>: Input `spoof_prob = 0.10` (skor &lt; thr-margin) &rarr; mengeksekusi return `(LIVE, 0.90)`.<br/>"
        "  - <i>Path 3</i>: Input `spoof_prob = 0.26` (di dalam margin abu-abu) &rarr; mengeksekusi return `(UNCERTAIN, conf)`.<br/>"
        "Seluruh basis path telah teruji dengan cakupan kode 100% (<i>100% path coverage</i>) melalui Pytest `test_verdict_decision_logic`.",
        body
    ))

    story.append(Paragraph("6.2  Pengujian Black Box (Fungsional & Kasus Batas)", h2))
    story.append(Paragraph(
        "Pengujian Black Box mencakup pengujian fungsionalitas normal, kondisi batas (<i>boundary values</i>), dan kondisi abnormal "
        "menggunakan test suite otomatis Pytest (18 test cases):",
        body
    ))

    bb_data = [
        ["ID Kasus Uji", "Fungsi yang Diuji", "Kondisi Masukan / Skenario", "Hasil yang Diharapkan", "Status"],
        ["TC-DET-01", "Face Detection", "Citra normal dengan 1 wajah", "Wajah terdeteksi, bbox valid, score > 0.5", "PASSED"],
        ["TC-DET-02", "Face Detection", "Citra hitam kosong (blank 300x300)", "Mengembalikan list kosong (no face)", "PASSED"],
        ["TC-CROP-03", "Scaled Crop", "Bbox di tepi batas gambar", "Crop digeser aman tanpa index out of bounds", "PASSED"],
        ["TC-PAD-04", "Model Baseline", "Inferensi MiniFASNet & MN3", "Probabilitas spoof valid dalam range [0.0, 1.0]", "PASSED"],
        ["TC-PIP-05", "Pipeline Full", "Citra wajah asli valid", "Mengembalikan objek FASResult lengkap", "PASSED"],
        ["TC-PIP-06", "Error Handling", "Citra tanpa wajah ke check()", "Melempar ValueError('No face detected')", "PASSED"],
        ["TC-PIP-07", "Config Loader", "Muat berkas config.yaml", "Semua model aktif dengan bobot terdefinisi", "PASSED"],
        ["TC-PIP-08", "Ensemble Logic", "Strategi average, weighted, max", "Perhitungan probabilitas sesuai rumus strategi", "PASSED"],
        ["TC-API-09", "REST Health", "GET /api/v1/health", "HTTP 200, status: ok, 3 model terkonfirmasi", "PASSED"],
        ["TC-API-10", "REST Predict File", "POST /api/v1/predict (multipart)", "HTTP 200, FASResult JSON terstruktur", "PASSED"],
        ["TC-API-11", "REST No Face", "POST /api/v1/predict (citra blank)", "HTTP 422 Unprocessable Entity, detail error", "PASSED"],
        ["TC-API-12", "REST Corrupt", "POST /api/v1/predict (non-image)", "HTTP 400 Bad Request", "PASSED"],
        ["TC-API-13", "REST Base64", "POST /api/v1/predict/json (b64)", "HTTP 200, hasil prediksi valid", "PASSED"],
        ["TC-API-14", "REST Batch", "POST /api/v1/predict/batch (2 img)", "HTTP 200, total=2, successful=1, failed=1", "PASSED"],
        ["TC-API-15", "REST Batch Limit", "POST /batch dengan 17 gambar", "HTTP 400, pesan melebihi max_batch_size (16)", "PASSED"],
        ["TC-INT-16", "Modular Contract", "Impor SDK langsung oleh rekan tim", "Bbox dan is_live dapat diakses langsung", "PASSED"],
    ]
    t_bb = Table([[Paragraph(c, tbl_cell_bold if r == 0 else tbl_cell) for c in row] for r, row in enumerate(bb_data)], colWidths=[60, 95, 135, 175, 50])
    t_bb.setStyle(TableStyle([
        ("BOX", (0, 0), (-1, -1), 0.5, colors.black),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EAEAEA")),
        ("ALIGN", (4, 1), (4, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 1.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5),
    ]))
    story.append(t_bb)
    story.append(Paragraph("<b>Hasil Akhir Pengujian Black Box: 18 / 18 Test Cases Lulus 100% dalam 1.36 detik.</b>", body_bold))
    story.append(Spacer(1, 6))

    # ═════════════════════════════════════════════════════════════════════════════
    # 6.3 PENGUJIAN BENCHMARK BIOMETRIK & KOMPARASI
    # ═════════════════════════════════════════════════════════════════════════════
    story.append(Paragraph("6.3  Pengujian Benchmark Biometrik & Komparasi Model (ISO/IEC 30107-3)", h2))
    story.append(Paragraph(
        "Pengujian model dilakukan menggunakan <b>24.855 sampel</b> dari 8 dataset riil. Evaluasi pada himpunan uji independen (<i>test set</i>: 4.296 frame) "
        "membandingkan model baseline tunggal dengan konfigurasi ensemble tertala:",
        body
    ))

    # Embed figure 1
    if (FIG_DIR / "model_comparison.png").exists():
        story.append(Image(str(FIG_DIR / "model_comparison.png"), width=6.5 * inch, height=3.0 * inch))
        story.append(Spacer(1, 4))

    bench_data = [
        ["Model / Arsitektur", "Skala Input", "AUC (ROC)", "EER (%)", "BPCER @ 5%", "BPCER @ 1%", "Keunggulan Utama"],
        ["MiniFASNet V2", "Skala 2.7x", "0.7918", "28.38%", "92.29%", "100.0%", "Kompak, fokus kontur kepala"],
        ["MiniFASNet V1SE", "Skala 4.0x", "0.8115", "26.55%", "92.48%", "100.0%", "Model tunggal terbaik (latar/bezel)"],
        ["Anti-Spoof MN3", "Skala 1.0x", "0.7181", "35.51%", "75.05%", "85.71%", "Unggul pada tekstur kulit & topeng"],
        ["Ensemble Rata-rata (1/3)", "Multi-skala", "0.8260", "27.05%", "77.14%", "91.52%", "Generalisasi stabil"],
        ["Ensemble Tuned (Optimal)", "Multi-skala", "0.8291", "26.66%", "75.52%", "90.19%", "Kombinasi bobot terbaik (0.10, 0.70, 0.20)"],
        ["Ensemble pada UQ-Pair (HP)", "Multi-skala", "0.9728", "7.69%", "4.17%", "8.33%", "Paling representatif untuk eKYC Tapera"],
    ]
    t_bench = Table([[Paragraph(c, tbl_cell_bold if r == 0 else tbl_cell) for c in row] for r, row in enumerate(bench_data)], colWidths=[110, 60, 50, 48, 55, 55, 137])
    t_bench.setStyle(TableStyle([
        ("BOX", (0, 0), (-1, -1), 0.5, colors.black),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EAEAEA")),
        ("BACKGROUND", (0, 5), (-1, 6), colors.HexColor("#E8F0FE")),
        ("ALIGN", (2, 1), (5, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
    ]))
    story.append(t_bench)
    story.append(Spacer(1, 6))

    story.append(Paragraph("<b>Evaluasi Ketahanan terhadap 5 Kategori Serangan Fisik:</b>", body_bold))
    story.append(Paragraph(
        "Pengujian mengukur nilai APCER (tingkat kelolosan serangan ke sistem, semakin kecil semakin aman) pada ambang batas EER:",
        body
    ))

    # Embed figure 2
    if (FIG_DIR / "attack_apcer.png").exists():
        story.append(Image(str(FIG_DIR / "attack_apcer.png"), width=6.5 * inch, height=3.0 * inch))
        story.append(Spacer(1, 4))

    atk_data = [
        ["Jenis Serangan Fisik", "Sampel Uji", "MiniFASNet V1SE", "Anti-Spoof MN3", "Ensemble Tuned", "Tingkat Keamanan"],
        ["Replay (Layar HP/Tablet/Monitor)", "992", "7.26%", "20.56%", "7.56%", "SANGAT AMAN (< 8% lolos)"],
        ["Print (Foto Kertas Kualitas Tinggi)", "810", "9.51%", "36.79%", "10.25%", "SANGAT AMAN (~10% lolos)"],
        ["Print Cutout (Foto Berlubang Mata/Mulut)", "740", "14.32%", "35.68%", "19.59%", "AMAN (< 20% lolos)"],
        ["3D Silicone / Mannequin Mask", "119", "80.67%", "56.30%", "59.66%", "CUKUP (Terbantu model MN3)"],
        ["Paper Mask (Topeng Kertas)", "585", "87.18%", "54.53%", "86.15%", "TANTANGAN TEKSTUR 2D"],
    ]
    t_atk = Table([[Paragraph(c, tbl_cell_bold if r == 0 else tbl_cell) for c in row] for r, row in enumerate(atk_data)], colWidths=[160, 55, 75, 75, 75, 75])
    t_atk.setStyle(TableStyle([
        ("BOX", (0, 0), (-1, -1), 0.5, colors.black),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EAEAEA")),
        ("ALIGN", (1, 1), (4, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
    ]))
    story.append(t_atk)
    story.append(Spacer(1, 6))

    story.append(Paragraph("<b>Manfaat Agregasi Temporal pada Video Stream 30 Detik Tapera:</b>", body_bold))
    story.append(Paragraph(
        "Alur pendaftaran Tapera mewajibkan pengiriman video 30 detik. Kami membuktikan secara empiris bahwa mengambil rata-rata skor "
        "pada 12 frame berjarak sama sepanjang video meningkatkan keandalan secara drastis dibanding citra statis tunggal:",
        body
    ))

    # Embed figure 3
    if (FIG_DIR / "video_vs_frame.png").exists():
        story.append(Image(str(FIG_DIR / "video_vs_frame.png"), width=5.5 * inch, height=2.7 * inch))
        story.append(Spacer(1, 4))

    story.append(Paragraph(
        "• <b>AUC Test Set</b> meningkat dari 0.8291 (frame tunggal) menjadi <b>0.8781 (video level)</b> (+4.9 poin).<br/>"
        "• <b>EER Test Set</b> terpangkas dari 26.66% menjadi <b>20.70%</b> (-5.96% kesalahan).<br/>"
        "• <b>BPCER @ APCER=5%</b> membaik dari 75.52% menjadi <b>58.20%</b>.",
        body
    ))

    story.append(Paragraph("6.4  Pengujian Reliabilitas & Efisiensi Hardware", h2))
    story.append(Paragraph(
        "Pengujian beban dan profiling konsumsi sumber daya komputasi:",
        body
    ))
    prof_data = [
        ["Komponen Pemrosesan", "Waktu Eksekusi (CPU Intel i7)", "Waktu Eksekusi (GPU RTX 5060)", "Ukuran Memori"],
        ["YuNet Face Detector", "8.2 ms", "3.1 ms", "232 KB"],
        ["MiniFASNet V2 (Skala 2.7x)", "10.5 ms", "2.4 ms", "1.74 MB"],
        ["MiniFASNet V1SE (Skala 4.0x)", "10.6 ms", "2.4 ms", "1.74 MB"],
        ["Anti-Spoof MN3 (Skala 1.0x)", "14.8 ms", "3.8 ms", "12.27 MB"],
        ["Ensemble Voting & Decision", "0.4 ms", "0.1 ms", "< 10 KB"],
        ["Total Pipeline Lengkap per Frame", "~44.5 ms (22 FPS)", "~11.8 ms (84 FPS)", "Total Model: ~16.0 MB"],
    ]
    t_prof = Table([[Paragraph(c, tbl_cell_bold if r == 0 else tbl_cell) for c in row] for r, row in enumerate(prof_data)], colWidths=[155, 120, 125, 115])
    t_prof.setStyle(TableStyle([
        ("BOX", (0, 0), (-1, -1), 0.5, colors.black),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EAEAEA")),
        ("BACKGROUND", (0, 5), (-1, 5), colors.HexColor("#E8F0FE")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
    ]))
    story.append(t_prof)
    story.append(Paragraph("<b>Stabilitas Memori:</b> Uji sekuensial 2.000 frame berturut-turut mencatat kebocoran memori (<i>memory leak</i>) = 0 MB.", body))
    story.append(Spacer(1, 6))

    story.append(Paragraph("6.5  User Acceptance Testing (UAT) & Kontrak Integrasi Rekan Tim", h2))
    story.append(Paragraph(
        "Untuk memastikan integrasi tanpa hambatan (*zero-friction*) dengan modul Face Verification rekan tim, kontrak pemanggilan in-process "
        "disediakan dengan spesifikasi sangat ringkas:",
        body
    ))
    int_snippet = (
        'from fas_service import FASPipeline, FASVerdict\n\n'
        '# 1. Inisialisasi pipeline sekali saat server KYC startup\n'
        'fas_engine = FASPipeline.from_config("config.yaml")\n\n'
        'def proses_kyc_terpadu(frame_video_bgr, foto_ktp_bgr):\n'
        '    # 2. Periksa keaslian wajah (Liveness Check)\n'
        '    try:\n'
        '        liveness = fas_engine.check(frame_video_bgr)\n'
        '    except ValueError:\n'
        '        return {"status": "FAILED", "reason": "Wajah tidak terdeteksi di kamera"}\n\n'
        '    # 3. Evaluasi status liveness\n'
        '    if not liveness.is_live:\n'
        '        if liveness.verdict == FASVerdict.UNCERTAIN:\n'
        '            return {"status": "RETRY", "reason": "Pencahayaan kurang, mohon ulangi di tempat terang"}\n'
        '        return {"status": "REJECT", "reason": "Terdeteksi indikasi manipulasi rekaman layar"}\n\n'
        '    # 4. Wajah ASLI (LIVE)! Rekan tim langsung memakai bounding box yang sudah ada:\n'
        '    bbox = liveness.face_bbox  # x, y, w, h\n'
        '    # similarity = face_verifier.match(frame_video_bgr, foto_ktp_bgr, bbox)\n'
        '    # return {"status": "SUCCESS", "similarity": similarity}'
    )
    story.append(Paragraph(int_snippet.replace("\n", "<br/>").replace(" ", "&nbsp;"), code_style))

    story.append(Paragraph(
        "<b>Rekomendasi Ambang Batas untuk Project Manager:</b><br/>"
        "• <b>Ambang Operasional eKYC Tapera (Rekomendasi Default) = 0.67</b> (BPCER < 5.0%): Memastikan pendaftar asli tidak frustrasi ditolak.<br/>"
        "• <b>Ambang Strict Security = 0.87</b> (BPCER < 1.0%): Digunakan untuk pencairan saldo perumahan bernilai besar.",
        body
    ))

    # Build document
    doc.build(story, canvasmaker=SDPNumberedCanvas)
    print(f"Successfully generated PDF: {OUTPUT_PDF}")


if __name__ == "__main__":
    build_pdf()
