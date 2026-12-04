"""README usage figures, produced by running the shipped single-file model through sdk/python/fas_hybrid.py.

    uv run python scripts/generate_usage_figures.py
      -> docs/assets/usage_pipeline.png   frame -> face box -> 3 crops -> outputs (live vs replay)
      -> docs/assets/usage_gallery.png    six real test-split cases and what the SDK returns

All images are from the untouched test split.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sdk" / "python"))
from fas_hybrid import FASHybrid, make_crops  # noqa: E402

OUT = ROOT / "docs" / "assets"
RAW = ROOT / "data" / "raw"
COL = {"LIVE": "#2e9e44", "SPOOF": "#d62f2f", "UNCERTAIN": "#e69b00"}


def video_frame(path: Path, idx: int):
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, fr = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"cannot read frame {idx} of {path}")
    return fr


def rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def focus(img, face, k: float = 2.6):
    """Crop around the face for display (keeps aspect, clipped to the image). Returns crop, offset."""
    h, w = img.shape[:2]
    if face is None:
        return img, (0, 0)
    side = max(face["w"], face["h"]) * k
    cx, cy = face["x"] + face["w"] / 2, face["y"] + face["h"] / 2
    x1, y1 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
    x2, y2 = int(min(w, cx + side / 2)), int(min(h, cy + side / 2))
    return img[y1:y2, x1:x2], (x1, y1)


def draw_box(ax, face, off, color, lw=2.5):
    if face:
        ax.add_patch(Rectangle((face["x"] - off[0], face["y"] - off[1]), face["w"], face["h"],
                               fill=False, ec=color, lw=lw))


def label_of(r) -> str:
    if r["spoof_prob"] is None:
        return f"{r['verdict']}  ·  retry: {', '.join(r['reasons'])}"
    return f"{r['verdict']}  ·  spoof_prob = {r['spoof_prob']:.3f}"


def pipeline_figure(fas: FASHybrid) -> Path:
    cases = [("Genuine user", cv2.imread(str(RAW / "secondlife/realperson/real_039.jpg"))),
             ("Photo shown on a phone screen", cv2.imread(str(RAW / "secondlife/fake_screen/screen_024.jpg")))]
    fig = plt.figure(figsize=(16, 7.4), dpi=120)
    gs = fig.add_gridspec(2, 5, width_ratios=[1.25, 1, 1, 1, 1.55], wspace=0.12, hspace=0.32)
    heads = ["① Full camera frame\n+ YuNet face box", "② crop_s15\n224×224 · 1.5× face", "crop_s25\n224×224 · 2.5× face",
             "crop_s40\n80×80 · 4.0× face", "③ fas_hybrid.onnx → SDK result"]
    thr, margin = fas.threshold("frame")
    for row, (name, img) in enumerate(cases):
        r = fas.predict(img)
        face = r["face"]
        crops = make_crops(img, (face["x"], face["y"], face["w"], face["h"]))
        ax = fig.add_subplot(gs[row, 0])
        view, off = focus(img, face, 3.2)
        ax.imshow(rgb(view))
        draw_box(ax, face, off, COL[r["verdict"]])
        ax.set_ylabel(name, fontsize=12, fontweight="bold")
        for c, key in enumerate(("crop_s15", "crop_s25", "crop_s40"), start=1):
            a = fig.add_subplot(gs[row, c])
            a.imshow(crops[key], interpolation="nearest" if key == "crop_s40" else "antialiased")
            a.set_xticks([]), a.set_yticks([])
        for c, a in enumerate(fig.axes[-4:]):
            if row == 0:
                a.set_title(heads[c], fontsize=10.5)
            a.set_xticks([]), a.set_yticks([])
        # output panel
        a = fig.add_subplot(gs[row, 4])
        if row == 0:
            a.set_title(heads[4], fontsize=10.5)
        a.set_xlim(0, 1), a.set_ylim(0, 1), a.axis("off")
        p = r["spoof_prob"]
        a.add_patch(Rectangle((0.05, 0.70), 0.9, 0.09, fc="#eeeeee", ec="#999999"))
        a.add_patch(Rectangle((0.05 + 0.9 * (thr - margin), 0.70), 0.9 * 2 * margin, 0.09, fc="#f6dc9c", ec="none"))
        a.add_patch(Rectangle((0.05, 0.70), 0.9 * p, 0.09, fc=COL[r["verdict"]], alpha=0.85, ec="none"))
        a.plot([0.05 + 0.9 * thr] * 2, [0.67, 0.82], color="black", lw=1.2)
        a.text(0.05, 0.84, "spoof_prob", fontsize=9, color="#444444")
        a.text(0.05 + 0.9 * thr, 0.61, f"threshold {thr}", fontsize=8, ha="center", color="#444444")
        a.text(0.05, 0.63, "0", fontsize=8, color="#666666"), a.text(0.95, 0.63, "1", fontsize=8, ha="right", color="#666666")
        a.text(0.05, 0.44, label_of(r), fontsize=12.5, fontweight="bold", color=COL[r["verdict"]])
        top = sorted(r["attack_probs"].items(), key=lambda kv: -kv[1])[:2]
        lines = [f'"verdict": "{r["verdict"]}",  "is_live": {str(r["is_live"]).lower()}',
                 f'"spoof_prob": {p:.4f},  "reasons": []',
                 '"attack_probs": {' + ", ".join(f'"{k}": {v:.2f}' for k, v in top) + ", ...}"]
        for i, t in enumerate(lines):
            a.text(0.05, 0.30 - i * 0.1, t, fontsize=8.6, family="monospace", color="#333333")
    fig.suptitle("What the model sees and what you get back  (real test images, fas_hybrid_fp16.onnx, mode = balanced)",
                 fontsize=13, fontweight="bold", y=0.995)
    out = OUT / "usage_pipeline.png"
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def gallery_figure(fas: FASHybrid) -> Path:
    cases = [
        ("Genuine user", cv2.imread(str(RAW / "secondlife/realperson/real_002.jpg"))),
        ("Screen replay", cv2.imread(str(RAW / "secondlife/fake_screen/screen_028.jpg"))),
        ("Printed photo", cv2.imread(str(RAW / "secondlife/fake_printed/printed_004.jpg"))),
        ("3D mask", cv2.imread(str(RAW / "secondlife/fake_mask/mask_024.jpg"))),
        ("Paper mask, unseen phone\n(no paper masks in training)", video_frame(RAW / "uq_ondevice/files/mask_cut/0.mp4", 131)),
        ("Screen replay, head turned\n(quality gate rejects before scoring)", cv2.imread(str(RAW / "secondlife/fake_screen/screen_027.jpg"))),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15, 11.6), dpi=110)
    for ax, (name, img) in zip(axes.flat, cases):
        r = fas.predict(img)
        view, off = focus(img, r["face"], 2.6)
        ax.imshow(rgb(view))
        draw_box(ax, r["face"], off, COL[r["verdict"]], lw=3)
        ax.set_title(name, fontsize=12, fontweight="bold")
        ax.set_xlabel(label_of(r), fontsize=12, color=COL[r["verdict"]], fontweight="bold")
        ax.set_xticks([]), ax.set_yticks([])
        for s in ax.spines.values():
            s.set_edgecolor(COL[r["verdict"]]), s.set_linewidth(3)
    fig.suptitle("fas.predict(frame) on real test-split images  ·  green = LIVE, red = SPOOF, amber = UNCERTAIN (retry)",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97), h_pad=3.0)
    out = OUT / "usage_gallery.png"
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fas = FASHybrid(ROOT / "models/fas_hybrid_fp16.onnx", ROOT / "models/face_detection_yunet_2023mar.onnx",
                    providers=["CPUExecutionProvider"])
    for p in (pipeline_figure(fas), gallery_figure(fas)):
        print("wrote", p)


if __name__ == "__main__":
    main()
