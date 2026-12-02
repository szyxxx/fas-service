#!/usr/bin/env python3
"""Generate publication-grade English benchmark charts from reports/optimized_eval.json."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EVAL_JSON = ROOT / "reports" / "optimized_eval.json"
FIG_DIR = ROOT / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "#ffffff",
    "axes.facecolor": "#ffffff",
})


def _extract_subset(cand_test: dict, key: str) -> tuple[float, float]:
    if key == "true_video":
        blk = cand_test["video_trimmed_mean"]["true_video_only_test"]["overall"]
    else:
        blk = cand_test["frame"][key]
    return float(blk["auc"]) * 100.0, float(blk["eer"]) * 100.0


def plot_domain_comparison(eval_data: dict) -> Path:
    c_old = eval_data["candidates"]["legacy_baseline_raw"]["test"]
    c_new = eval_data["candidates"]["hybrid_ens"]["test"]

    subsets = [
        ("Overall\n(Frame)", "overall"),
        ("Seen Domains\n(Frame)", "seen"),
        ("True Video\n(>=2 frames)", "true_video"),
        ("Unseen + NUAA\n(Zero-Shot)", "unseen_all"),
        ("Unseen Mobile\n& Webcam", "unseen_no_nuaa"),
    ]

    old_auc, old_eer, new_auc, new_eer = [], [], [], []
    for _, key in subsets:
        oa, oe = _extract_subset(c_old, key)
        na, ne = _extract_subset(c_new, key)
        old_auc.append(oa)
        old_eer.append(oe)
        new_auc.append(na)
        new_eer.append(ne)

    x = np.arange(len(subsets))
    w = 0.35

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=200)
    fig.suptitle(
        "Untouched Test Split (16,914 Frames): Legacy Baseline vs. Calibrated hybrid_ens",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    # Left: AUC ROC (%)
    b1 = ax1.bar(x - w / 2, old_auc, w, label="Legacy Baseline", color="#94a3b8", edgecolor="#475569", linewidth=0.7)
    b2 = ax1.bar(x + w / 2, new_auc, w, label="hybrid_ens (Ours)", color="#0284c7", edgecolor="#0369a1", linewidth=0.7)
    ax1.set_title("ROC AUC (%) — Higher is Better")
    ax1.set_ylabel("ROC AUC (%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([s[0] for s in subsets])
    ax1.set_ylim(50, 116)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.legend(loc="upper right", frameon=True, facecolor="#ffffff", framealpha=0.95)
    for bar in b1:
        v = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.9, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.3, color="#334155")
    for bar in b2:
        v = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.9, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#0c4a6e")

    # Right: EER (%)
    b3 = ax2.bar(x - w / 2, old_eer, w, label="Legacy Baseline", color="#f87171", edgecolor="#dc2626", linewidth=0.7)
    b4 = ax2.bar(x + w / 2, new_eer, w, label="hybrid_ens (Ours)", color="#10b981", edgecolor="#059669", linewidth=0.7)
    ax2.set_title("Equal Error Rate (EER %) — Lower is Better")
    ax2.set_ylabel("EER (%)")
    ax2.set_xticks(x)
    ax2.set_xticklabels([s[0] for s in subsets])
    ax2.set_ylim(0, 49)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.legend(loc="upper left", frameon=True, facecolor="#ffffff", framealpha=0.95)
    for bar in b3:
        v = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.3, color="#991b1b")
    for bar in b4:
        v = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#065f46")

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out = FIG_DIR / "optimized_comparison.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def plot_attack_apcer(eval_data: dict) -> Path:
    t_old_fr = eval_data["candidates"]["legacy_baseline_raw"]["test"]["frame"]["overall"]["at"]["test_eer"]["per_attack"]
    t_new_fr = eval_data["candidates"]["hybrid_ens"]["test"]["frame"]["overall"]["at"]["test_eer"]["per_attack"]
    t_new_vid = eval_data["candidates"]["hybrid_ens"]["test"]["video_trimmed_mean"]["overall"]["at"]["balanced"]["per_attack"]

    attacks = [
        ("paper_mask", f"Paper Mask (Zero-Shot)\n[n={t_new_fr['paper_mask']['n']} frames]"),
        ("mask3d", f"3D Mask / Mannequin\n[n={t_new_fr['mask3d']['n']} frames]"),
        ("print_cut", f"Print Cutout\n[n={t_new_fr['print_cut']['n']} frames]"),
        ("replay", f"Screen Replay\n[n={t_new_fr['replay']['n']} frames]"),
        ("print", f"Printed Photo\n[n={t_new_fr['print']['n']} frames]"),
    ]

    y = np.arange(len(attacks))
    h = 0.25

    v_old = [t_old_fr[k]["apcer"] * 100.0 for k, _ in attacks]
    v_new_fr = [t_new_fr[k]["apcer"] * 100.0 for k, _ in attacks]
    v_new_vid = [t_new_vid[k]["apcer"] * 100.0 for k, _ in attacks]

    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=200)
    b1 = ax.barh(y - h, v_old, h, label="Legacy Baseline (Frame @ Test EER)", color="#ef4444", edgecolor="#b91c1c", linewidth=0.7)
    b2 = ax.barh(y, v_new_fr, h, label="hybrid_ens (Frame @ Test EER)", color="#0284c7", edgecolor="#0369a1", linewidth=0.7)
    b3 = ax.barh(y + h, v_new_vid, h, label="hybrid_ens (Video Trimmed-Mean @ Balanced)", color="#10b981", edgecolor="#059669", linewidth=0.7)

    ax.axvline(15.0, color="#64748b", linestyle="--", linewidth=1.2, label="SRS Per-Attack Target (<=15%)")
    ax.set_yticks(y)
    ax.set_yticklabels([lbl for _, lbl in attacks])
    ax.invert_yaxis()
    ax.set_xlabel("APCER (%) — Attack Acceptance Rate (Lower is More Secure)")
    ax.set_title("Presentation Attack Vulnerability Reduction Across Spoof Species", pad=12)
    ax.set_xlim(0, 96)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", frameon=True, facecolor="#ffffff", framealpha=0.95)

    for bars, color, bold in ((b1, "#991b1b", False), (b2, "#0c4a6e", True), (b3, "#065f46", True)):
        for bar in bars:
            val = bar.get_width()
            ax.text(
                val + 1.0,
                bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}%",
                va="center",
                ha="left",
                fontsize=8.8,
                fontweight="bold" if bold else "normal",
                color=color,
            )

    fig.tight_layout()
    out = FIG_DIR / "optimized_attack_apcer.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def main() -> None:
    eval_data = json.loads(EVAL_JSON.read_text())
    p1 = plot_domain_comparison(eval_data)
    p2 = plot_attack_apcer(eval_data)
    print("Generated:", p1)
    print("Generated:", p2)


if __name__ == "__main__":
    main()
