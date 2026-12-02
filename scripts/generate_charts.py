"""Generate charts for the FAS technical report PDF."""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Set styling
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "figure.titlesize": 11,
})


def plot_model_comparison():
    models = ["MiniFASNet V2\n(2.7x)", "MiniFASNet V1SE\n(4.0x)", "Anti-Spoof MN3\n(1.0x)", "Ensemble All\n(1/3 each)", "Ensemble Tuned\n(Optimal)", "UQ-Pair Mobile\n(Real Phone)"]
    auc = [0.7918, 0.8115, 0.7181, 0.8260, 0.8291, 0.9728]
    eer = [0.2838, 0.2655, 0.3551, 0.2705, 0.2666, 0.0769]

    x = np.arange(len(models))
    width = 0.35

    fig, ax = plt.subplots(figsize=(6.5, 3.0), dpi=200)
    bars1 = ax.bar(x - width/2, auc, width, label="AUC (ROC)", color="#1f77b4", edgecolor="black", alpha=0.9)
    bars2 = ax.bar(x + width/2, eer, width, label="EER (Lower is better)", color="#d62728", edgecolor="black", alpha=0.9)

    ax.set_ylabel("Nilai Metrik")
    ax.set_title("Komparasi Kinerja Model Face Anti-Spoofing (Test Set)")
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylim(0, 1.1)
    ax.legend(loc="upper right", frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.5)

    for bar in bars1:
        yval = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, yval + 0.02, f"{yval:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    for bar in bars2:
        yval = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, yval + 0.02, f"{yval:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    plt.tight_layout()
    fig.savefig(FIG_DIR / "model_comparison.png")
    plt.close(fig)
    print("Saved model_comparison.png")


def plot_attack_apcer():
    attacks = ["Replay (Layar HP)", "Print (Foto Kertas)", "Print Cutout", "3D Silicone Mask", "Paper Mask"]
    apcer_v1se = [7.26, 9.51, 14.32, 80.67, 87.18]
    apcer_mn3 = [20.56, 36.79, 35.68, 56.30, 54.53]
    apcer_tuned = [7.56, 10.25, 19.59, 59.66, 86.15]

    x = np.arange(len(attacks))
    width = 0.25

    fig, ax = plt.subplots(figsize=(6.5, 3.0), dpi=200)
    b1 = ax.bar(x - width, apcer_v1se, width, label="MiniFASNet V1SE", color="#2ca02c", edgecolor="black", alpha=0.85)
    b2 = ax.bar(x, apcer_mn3, width, label="Anti-Spoof MN3", color="#ff7f0e", edgecolor="black", alpha=0.85)
    b3 = ax.bar(x + width, apcer_tuned, width, label="Ensemble Tuned", color="#1f77b4", edgecolor="black", alpha=0.85)

    ax.set_ylabel("APCER (%) - Semakin Rendah Semakin Aman")
    ax.set_title("Ketahanan terhadap 5 Kategori Serangan Presentasi Fisik (@ Ambang EER)")
    ax.set_xticks(x)
    ax.set_xticklabels(attacks, fontsize=8)
    ax.set_ylim(0, 100)
    ax.legend(loc="upper left", frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.5)

    for b in b3:
        yval = b.get_height()
        ax.text(b.get_x() + b.get_width()/2, yval + 1.5, f"{yval:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    plt.tight_layout()
    fig.savefig(FIG_DIR / "attack_apcer.png")
    plt.close(fig)
    print("Saved attack_apcer.png")


def plot_video_vs_frame():
    categories = ["AUC (ROC)", "EER (%)", "BPCER @ APCER=5% (%)"]
    single_frame = [0.8291 * 100, 26.66, 75.52]
    video_level = [0.8781 * 100, 20.70, 58.20]

    x = np.arange(len(categories))
    width = 0.35

    fig, ax = plt.subplots(figsize=(5.5, 2.7), dpi=200)
    ax.bar(x - width/2, single_frame, width, label="Single-Shot Frame Tunggal", color="#9467bd", edgecolor="black", alpha=0.85)
    ax.bar(x + width/2, video_level, width, label="Agregasi Video Stream 30s", color="#2ca02c", edgecolor="black", alpha=0.85)

    ax.set_ylabel("Persentase (%)")
    ax.set_title("Manfaat Agregasi Temporal: Frame Tunggal vs Video 30s")
    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.set_ylim(0, 110)
    ax.legend(loc="upper right", frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.5)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "video_vs_frame.png")
    plt.close(fig)
    print("Saved video_vs_frame.png")


if __name__ == "__main__":
    plot_model_comparison()
    plot_attack_apcer()
    plot_video_vs_frame()

