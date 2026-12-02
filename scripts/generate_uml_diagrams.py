"""Generate professional UML and DFD diagrams for FAS Service report."""
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as patches

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Common styling
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 8.5,
})


def draw_dfd():
    fig, ax = plt.subplots(figsize=(8.0, 4.8), dpi=220)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    # Title
    ax.text(50, 97, "DATA FLOW DIAGRAM (DFD) — FAS SERVICE eKYC TAPERA", ha="center", va="center", fontsize=11, fontweight="bold", color="#002244")

    # Outer entity: Aplikasi Tapera (Flutter)
    e1 = patches.Rectangle((3, 68), 20, 18, fc="#E8F0FE", ec="#1A73E8", lw=1.5)
    ax.add_patch(e1)
    ax.text(13, 79, "Aplikasi Tapera\n(Mobile Flutter)", ha="center", va="center", fontweight="bold", color="#1A73E8")

    # Outer entity: Dukcapil OCR
    e2 = patches.Rectangle((3, 20), 20, 18, fc="#E8F0FE", ec="#1A73E8", lw=1.5)
    ax.add_patch(e2)
    ax.text(13, 29, "Dukcapil OCR\nService", ha="center", va="center", fontweight="bold", color="#1A73E8")

    # Outer entity: Face Verification Engine (Rekan Tim)
    e3 = patches.Rectangle((77, 68), 20, 18, fc="#E6F4EA", ec="#137333", lw=1.5)
    ax.add_patch(e3)
    ax.text(87, 79, "Face Verification\n(Rekan Tim)", ha="center", va="center", fontweight="bold", color="#137333")

    # Outer entity: Backend Database Tapera
    e4 = patches.Rectangle((77, 20), 20, 18, fc="#FCE8E6", ec="#C5221F", lw=1.5)
    ax.add_patch(e4)
    ax.text(87, 29, "Database eKYC\nBP Tapera", ha="center", va="center", fontweight="bold", color="#C5221F")

    # Process 1.0: Face Detection (YuNet)
    p1 = patches.Circle((37, 77), 8, fc="#FFF0D4", ec="#F2994A", lw=1.5)
    ax.add_patch(p1)
    ax.text(37, 77, "1.0\nDeteksi\nWajah", ha="center", va="center", fontweight="bold")

    # Process 2.0: Multi-Scale Cropping
    p2 = patches.Circle((57, 77), 8, fc="#FFF0D4", ec="#F2994A", lw=1.5)
    ax.add_patch(p2)
    ax.text(57, 77, "2.0\nMulti-Scale\nCrop", ha="center", va="center", fontweight="bold")

    # Process 3.0: Multi-Model PAD Scoring
    p3 = patches.Circle((57, 47), 8, fc="#FFF0D4", ec="#F2994A", lw=1.5)
    ax.add_patch(p3)
    ax.text(57, 47, "3.0\nInferensi\nPAD ONNX", ha="center", va="center", fontweight="bold")

    # Process 4.0: Ensemble & Decision
    p4 = patches.Circle((37, 47), 8, fc="#FFF0D4", ec="#F2994A", lw=1.5)
    ax.add_patch(p4)
    ax.text(37, 47, "4.0\nEnsemble\n& Verdik", ha="center", va="center", fontweight="bold")

    # Process 5.0: KYC Decision & Token
    p5 = patches.Circle((60, 22), 7, fc="#E8EAED", ec="#5F6368", lw=1.5)
    ax.add_patch(p5)
    ax.text(60, 22, "5.0\nKYC\nToken", ha="center", va="center", fontweight="bold")

    # Arrows
    def arrow(x1, y1, x2, y2, txt="", offset=(0, 0)):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="->", color="#333333", lw=1.2))
        if txt:
            mx, my = (x1 + x2)/2 + offset[0], (y1 + y2)/2 + offset[1]
            ax.text(mx, my, txt, fontsize=7, ha="center", va="center", backgroundcolor="white")

    arrow(23, 77, 29, 77, "Video 30s")
    arrow(45, 77, 49, 77, "bbox")
    arrow(57, 69, 57, 55, "3 Crops")
    arrow(49, 47, 45, 47, "3 Skor")
    arrow(37, 55, 37, 69, "feedback")
    arrow(65, 77, 77, 77, "LIVE + bbox")
    arrow(87, 68, 87, 38, "Match?")
    arrow(23, 29, 53, 22, "Valid e-KTP")
    arrow(67, 22, 77, 22, "Simpan Status")
    arrow(37, 39, 23, 20, "SPOOF / Reject", offset=(2, -2))

    plt.tight_layout()
    fig.savefig(FIG_DIR / "dfd_diagram.png", bbox_inches="tight")
    plt.close(fig)
    print("Saved dfd_diagram.png")


def draw_use_case():
    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=220)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    ax.text(50, 97, "USE CASE DIAGRAM — SISTEM eKYC FAS & FACE VERIFICATION", ha="center", va="center", fontsize=11, fontweight="bold", color="#002244")

    # System boundary box
    sys_box = patches.FancyBboxPatch((24, 5), 52, 88, boxstyle="round,pad=0.5", fc="#FAFAFA", ec="#70757A", lw=1.2)
    ax.add_patch(sys_box)
    ax.text(50, 90, "Sub-sistem eKYC Biometrik Tapera", ha="center", va="center", fontsize=9, fontweight="bold", color="#3C4043")

    # Actors
    def draw_actor(x, y, name):
        # Head
        ax.add_patch(patches.Circle((x, y + 5), 2.5, fc="white", ec="#1A73E8", lw=1.5))
        # Body
        ax.plot([x, x], [y + 2.5, y - 4], color="#1A73E8", lw=1.5)
        # Arms
        ax.plot([x - 4, x + 4], [y, y], color="#1A73E8", lw=1.5)
        # Legs
        ax.plot([x, x - 3], [y - 4, y - 10], color="#1A73E8", lw=1.5)
        ax.plot([x, x + 3], [y - 4, y - 10], color="#1A73E8", lw=1.5)
        ax.text(x, y - 14, name, ha="center", va="center", fontsize=7.5, fontweight="bold")

    draw_actor(12, 60, "Calon Peserta\nTapera")
    draw_actor(12, 22, "Verifikator\nInternal eKYC")
    draw_actor(88, 60, "Modul Face\nVerification")
    draw_actor(88, 22, "Layanan\nDukcapil OCR")

    # Use Cases (Ellipses)
    ucs = [
        (50, 78, "UC-01: Rekam Video KYC 30s"),
        (50, 64, "UC-02: Deteksi & Crop Wajah"),
        (50, 50, "UC-03: Cek Liveness (Anti-Spoofing)"),
        (50, 36, "UC-04: Tentukan Tri-Verdik"),
        (50, 22, "UC-05: Verifikasi 1:1 Foto KTP"),
        (50, 10, "UC-06: Tinjau Status UNCERTAIN"),
    ]

    for x, y, label in ucs:
        ell = patches.Ellipse((x, y), 38, 8.5, fc="#E8F0FE", ec="#1A73E8", lw=1.2)
        ax.add_patch(ell)
        ax.text(x, y, label, ha="center", va="center", fontsize=7.2, fontweight="bold", color="#174EA6")

    # Associations (Lines)
    ax.plot([15, 31], [60, 78], color="#555555", lw=1.0)
    ax.plot([15, 31], [22, 10], color="#555555", lw=1.0)
    ax.plot([69, 85], [22, 60], color="#555555", lw=1.0)
    ax.plot([69, 85], [36, 60], color="#555555", lw=1.0)
    ax.plot([69, 85], [22, 22], color="#555555", lw=1.0)

    # Include relations
    ax.annotate("<<include>>", xy=(50, 68), xytext=(50, 74),
                arrowprops=dict(arrowstyle="->", linestyle="dashed", color="#5F6368", lw=0.9),
                fontsize=6.5, ha="center", va="center")
    ax.annotate("<<include>>", xy=(50, 54), xytext=(50, 60),
                arrowprops=dict(arrowstyle="->", linestyle="dashed", color="#5F6368", lw=0.9),
                fontsize=6.5, ha="center", va="center")
    ax.annotate("<<include>>", xy=(50, 40), xytext=(50, 46),
                arrowprops=dict(arrowstyle="->", linestyle="dashed", color="#5F6368", lw=0.9),
                fontsize=6.5, ha="center", va="center")

    plt.tight_layout()
    fig.savefig(FIG_DIR / "use_case_diagram.png", bbox_inches="tight")
    plt.close(fig)
    print("Saved use_case_diagram.png")


def draw_sequence_diagram():
    fig, ax = plt.subplots(figsize=(8.0, 5.2), dpi=220)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    ax.text(50, 97, "SEQUENCE DIAGRAM — VERIFIKASI KEASLIAN & IDENTITAS WAJAH", ha="center", va="center", fontsize=11, fontweight="bold", color="#002244")

    # Lifelines
    roles = [
        (10, "Pendaftar"),
        (28, "App Tapera"),
        (48, "FAS Service API"),
        (68, "YuNet / ONNX"),
        (88, "Face Verifier"),
    ]

    for x, name in roles:
        box = patches.Rectangle((x - 8, 88), 16, 6, fc="#E8F0FE", ec="#1A73E8", lw=1.2)
        ax.add_patch(box)
        ax.text(x, 91, name, ha="center", va="center", fontsize=7.5, fontweight="bold")
        ax.plot([x, x], [88, 8], linestyle="--", color="#AAAAAA", lw=1.0)

    # Messages
    msgs = [
        (10, 28, 83, "1: Mulai KYC (Rekam Video 30s)", False),
        (28, 48, 75, "2: POST /predict (Frame BGR)", False),
        (48, 68, 67, "3: detect(img) & infer PAD", False),
        (68, 48, 59, "4: return bbox + 3 Skor PAD", True),
        (48, 48, 51, "5: _ensemble() & _decide()", False),
        (48, 28, 43, "6: return FASResult (is_live, bbox)", True),
        (28, 88, 35, "7: match(frame, foto_ktp, bbox)", False),
        (88, 28, 27, "8: return similarity score", True),
        (28, 10, 19, "9: Tampilkan Hasil KYC Sukses", True),
    ]

    for x1, x2, y, text, is_ret in msgs:
        if x1 == x2:  # Self-call
            ax.plot([x1, x1 + 5, x1 + 5, x1], [y + 2, y + 2, y - 2, y - 2], color="#1A73E8", lw=1.2)
            ax.annotate("", xy=(x1, y - 2), xytext=(x1 + 2, y - 2),
                        arrowprops=dict(arrowstyle="->", color="#1A73E8", lw=1.2))
            ax.text(x1 + 6, y, text, fontsize=6.8, ha="left", va="center")
        else:
            style = "dashed" if is_ret else "solid"
            color = "#137333" if is_ret else "#1A73E8"
            ax.annotate("", xy=(x2, y), xytext=(x1, y),
                        arrowprops=dict(arrowstyle="->", color=color, lw=1.1, linestyle=style))
            mx = (x1 + x2)/2
            ax.text(mx, y + 2.2, text, fontsize=6.8, ha="center", va="bottom", backgroundcolor="white")

    plt.tight_layout()
    fig.savefig(FIG_DIR / "sequence_diagram.png", bbox_inches="tight")
    plt.close(fig)
    print("Saved sequence_diagram.png")


def draw_activity_diagram():
    fig, ax = plt.subplots(figsize=(7.5, 5.0), dpi=220)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    ax.text(50, 97, "ACTIVITY DIAGRAM — ALUR LOGIKA KEPUTUSAN FAS SERVICE", ha="center", va="center", fontsize=11, fontweight="bold", color="#002244")

    # Start Node
    ax.add_patch(patches.Circle((50, 90), 2.5, fc="black", ec="black"))

    # Actions
    def act(x, y, w, h, text):
        box = patches.FancyBboxPatch((x - w/2, y - h/2), w, h, boxstyle="round,pad=0.2", fc="#E8F0FE", ec="#1A73E8", lw=1.2)
        ax.add_patch(box)
        ax.text(x, y, text, ha="center", va="center", fontsize=7.2, fontweight="bold")

    def decision(x, y, text):
        d = patches.Polygon([[x, y + 3.5], [x + 5, y], [x, y - 3.5], [x - 5, y]], fc="#FFF0D4", ec="#F2994A", lw=1.2)
        ax.add_patch(d)
        ax.text(x, y, text, ha="center", va="center", fontsize=6.5, fontweight="bold")

    act(50, 80, 36, 6, "Terima Frame Citra BGR")
    decision(50, 69, "Ada\nWajah?")
    act(80, 69, 22, 6, "Lempar Error NO_FACE")
    act(50, 58, 42, 6, "Crop Multi-Skala (1.0x, 2.7x, 4.0x)")
    act(50, 48, 42, 6, "Inferensi 3 Model ONNX & Hitung Bobot")
    decision(50, 37, "Skor\nSpoof?")

    act(18, 25, 26, 6, "SPOOF: Tolak Pendaftaran")
    act(50, 25, 30, 6, "UNCERTAIN: Ulangi Video")
    act(82, 25, 28, 6, "LIVE: Verifikasi Wajah 1:1")

    # End Node
    def end_node(x, y):
        ax.add_patch(patches.Circle((x, y), 2.8, fc="white", ec="black", lw=1.2))
        ax.add_patch(patches.Circle((x, y), 1.8, fc="black", ec="black"))

    end_node(18, 12)
    end_node(50, 12)
    end_node(82, 12)

    # Connectors
    def conn(x1, y1, x2, y2, label=""):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="->", color="#333333", lw=1.0))
        if label:
            mx, my = (x1+x2)/2, (y1+y2)/2
            ax.text(mx + 2, my, label, fontsize=6.5, fontweight="bold", va="center")

    conn(50, 87.5, 50, 83)
    conn(50, 77, 50, 72.5)
    conn(55, 69, 69, 69, "[Tidak]")
    conn(50, 65.5, 50, 61, "[Ya]")
    conn(50, 55, 50, 51)
    conn(50, 45, 50, 40.5)

    conn(45, 37, 18, 28, "[>= 0.33]")
    conn(50, 33.5, 50, 28, "[Abu-abu]")
    conn(55, 37, 82, 28, "[<= 0.17]")

    conn(18, 22, 18, 15)
    conn(50, 22, 50, 15)
    conn(82, 22, 82, 15)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "activity_diagram.png", bbox_inches="tight")
    plt.close(fig)
    print("Saved activity_diagram.png")


def draw_class_diagram():
    fig, ax = plt.subplots(figsize=(8.0, 5.0), dpi=220)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    ax.text(50, 97, "CLASS DIAGRAM — ARSITEKTUR KELAS MODULAR FAS SERVICE", ha="center", va="center", fontsize=11, fontweight="bold", color="#002244")

    def uml_class(x, y, w, h, name, attrs, methods):
        # Outer box
        rect = patches.Rectangle((x, y), w, h, fc="#FFFFFF", ec="#1A73E8", lw=1.2)
        ax.add_patch(rect)
        # Header bar
        header = patches.Rectangle((x, y + h - 4.5), w, 4.5, fc="#E8F0FE", ec="#1A73E8", lw=1.0)
        ax.add_patch(header)
        ax.text(x + w/2, y + h - 2.5, name, ha="center", va="center", fontsize=7.2, fontweight="bold", color="#174EA6")

        # Attributes text
        sep_y = y + h - 4.5
        curr_y = sep_y - 2.5
        for a in attrs:
            ax.text(x + 1.5, curr_y, a, fontsize=6.2, va="center")
            curr_y -= 2.8

        # Separator line
        method_sep = y + len(methods) * 2.8 + 2
        ax.plot([x, x + w], [method_sep, method_sep], color="#1A73E8", lw=0.6)

        # Methods text
        curr_y = method_sep - 2.2
        for m in methods:
            ax.text(x + 1.5, curr_y, m, fontsize=6.2, va="center")
            curr_y -= 2.8

    # Classes
    uml_class(3, 56, 30, 36, "FASPipeline",
              ["- settings: Settings", "- _detector: FaceDetector", "- _models: dict", "- _weights: dict"],
              ["+ check(img: np.ndarray): FASResult", "+ from_config(path): FASPipeline", "- _ensemble(scores): float", "- _decide(prob): tuple"])

    uml_class(38, 64, 28, 28, "FaceDetector",
              ["- _det: cv2.FaceDetectorYN", "- max_side: int", "- score_thr: float"],
              ["+ detect(img): list[Face]"])

    uml_class(71, 64, 26, 28, "Face",
              ["+ x: float", "+ y: float", "+ w: float", "+ h: float", "+ score: float"],
              ["+ bbox(): tuple", "+ landmarks: ndarray"])

    uml_class(38, 24, 28, 32, "MiniFASNet",
              ["- sess: InferenceSession", "+ scale: float", "+ div255: bool"],
              ["+ prep(img, bbox): ndarray", "+ probs(img, bbox): ndarray", "+ spoof_prob(img, bbox): float"])

    uml_class(71, 24, 26, 32, "AntiSpoofMN3",
              ["- sess: InferenceSession", "+ scale: float", "- MEAN: ndarray", "- STD: ndarray"],
              ["+ prep(img, bbox): ndarray", "+ spoof_prob(img, bbox): float"])

    uml_class(3, 14, 30, 34, "FASResult (Pydantic)",
              ["+ is_live: bool", "+ verdict: FASVerdict", "+ confidence: float", "+ spoof_probability: float", "+ scores: dict", "+ face_bbox: FaceBBox"],
              ["+ model_dump(): dict"])

    # Association arrows
    ax.annotate("", xy=(38, 77), xytext=(33, 77), arrowprops=dict(arrowstyle="->", color="#555555", lw=1.0))
    ax.annotate("", xy=(71, 77), xytext=(66, 77), arrowprops=dict(arrowstyle="->", color="#555555", lw=1.0))
    ax.annotate("", xy=(38, 44), xytext=(33, 62), arrowprops=dict(arrowstyle="->", color="#555555", lw=1.0))
    ax.annotate("", xy=(71, 44), xytext=(33, 60), arrowprops=dict(arrowstyle="->", color="#555555", lw=1.0))
    ax.annotate("", xy=(18, 48), xytext=(18, 56), arrowprops=dict(arrowstyle="->", color="#555555", lw=1.0))

    plt.tight_layout()
    fig.savefig(FIG_DIR / "class_diagram.png", bbox_inches="tight")
    plt.close(fig)
    print("Saved class_diagram.png")


if __name__ == "__main__":
    draw_dfd()
    draw_use_case()
    draw_sequence_diagram()
    draw_activity_diagram()
    draw_class_diagram()

