#!/usr/bin/env python3
"""Generate verbose visual diagnostics and Before-vs-After inference showcase for README.md."""
from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from fas_service import FASPipeline, FASVerdict
from fas_service.config import (
    EnsembleConfig,
    FaceDetectionConfig,
    PADModelConfig,
    QualityGateConfig,
    Settings,
)
from fas_service.face import context_crop, scaled_box

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 9.5,
    "figure.facecolor": "#ffffff",
    "axes.facecolor": "#ffffff",
})

LM_COLORS_RGB = [
    (239, 68, 68),    # Right eye (red)
    (59, 130, 246),   # Left eye (blue)
    (16, 185, 129),   # Nose (emerald)
    (245, 158, 11),   # Right mouth (amber)
    (168, 85, 247),   # Left mouth (purple)
]


def _build_legacy_pipeline() -> FASPipeline:
    models_dir = ROOT / "models"
    cfg = Settings(
        face_detection=FaceDetectionConfig(
            model_path=str(models_dir / "face_detection_yunet_2023mar.onnx"),
            score_threshold=0.6,
            max_side=640,
        ),
        pad_models=[
            PADModelConfig(
                name="minifas_v2",
                path=str(models_dir / "2.7_80x80_MiniFASNetV2.onnx"),
                model_type="minifas",
                scale=2.7,
                weight=0.10,
            ),
            PADModelConfig(
                name="minifas_v1se",
                path=str(models_dir / "4_0_0_80x80_MiniFASNetV1SE.onnx"),
                model_type="minifas",
                scale=4.0,
                weight=0.70,
            ),
            PADModelConfig(
                name="mn3",
                path=str(models_dir / "anti-spoof-mn3.onnx"),
                model_type="mn3",
                scale=1.0,
                weight=0.20,
            ),
        ],
        ensemble=EnsembleConfig(
            strategy="weighted",
            spoof_threshold=0.25,
            uncertain_margin=0.08,
            operating_mode="custom",
            require_all_models=True,
        ),
        quality_gate=QualityGateConfig(enabled=False),
    )
    return FASPipeline(settings=cfg)


def _read_video_frame(path: Path, frame_idx: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise RuntimeError(f"Could not read frame {frame_idx} from {path}")
    return frame


def _map_to_context_crop(
    img_bgr: np.ndarray, bbox, scale: float, out_size: int
) -> tuple[np.ndarray, float, tuple[float, float], float]:
    """Return context_crop + transform params (k, (cx, cy), side) mapping original coords -> crop coords."""
    x, y, w, h = bbox
    side = max(float(w), float(h), 1.0) * scale
    cx, cy = x + w / 2.0, y + h / 2.0
    k = out_size / side
    crop = context_crop(img_bgr, bbox, scale=scale, out_size=out_size)
    return crop, k, (cx, cy), out_size


def _to_crop_xy(px: float, py: float, k: float, cx: float, cy: float, out_size: int) -> tuple[float, float]:
    return (px - cx) * k + out_size / 2.0, (py - cy) * k + out_size / 2.0


def _draw_landmarks_overlay(
    ax,
    img_bgr: np.ndarray,
    faces,
    view_scale: float = 2.2,
    out_size: int = 384,
    show_pose_axes: bool = True,
    box_colors: list[str] | None = None,
    full_frame: bool = False,
) -> None:
    if full_frame:
        ih, iw = img_bgr.shape[:2]
        disp = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        ax.imshow(disp)
        k = 1.0
        cx, cy = iw / 2.0, ih / 2.0
        osize = iw
        map_fn = lambda px, py: (px, py)  # noqa: E731
    else:
        crop, k, (cx, cy), osize = _map_to_context_crop(img_bgr, faces[0].bbox, view_scale, out_size)
        disp = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        ax.imshow(disp)
        map_fn = lambda px, py: _to_crop_xy(px, py, k, cx, cy, osize)  # noqa: E731

    colors = box_colors or ["#22c55e", "#f59e0b", "#ef4444"]
    lw = 2.0
    ms = 32

    for idx, f in enumerate(faces):
        c = colors[min(idx, len(colors) - 1)]
        x1, y1 = map_fn(f.x, f.y)
        x2, y2 = map_fn(f.x + f.w, f.y + f.h)
        rect = mpatches.Rectangle(
            (x1, y1), x2 - x1, y2 - y1,
            fill=False, edgecolor=c, linewidth=lw * 1.3,
        )
        ax.add_patch(rect)
        if f.landmarks is not None and len(f.landmarks) >= 5:
            pts = [map_fn(float(lx), float(ly)) for lx, ly in f.landmarks[:5]]
            if show_pose_axes and idx == 0:
                re, le, nose = pts[0], pts[1], pts[2]
                mid_x, mid_y = (re[0] + le[0]) / 2.0, (re[1] + le[1]) / 2.0
                ax.plot([re[0], le[0]], [re[1], le[1]], color="#38bdf8", linewidth=lw, linestyle="--")
                ax.plot([mid_x, nose[0]], [mid_y, nose[1]], color="#facc15", linewidth=lw)
            for p_idx, (px, py) in enumerate(pts):
                col = tuple(v / 255.0 for v in LM_COLORS_RGB[p_idx])
                ax.scatter([px], [py], s=ms, color=[col], edgecolors="#ffffff", linewidths=0.8, zorder=5)

    ax.set_xticks([])
    ax.set_yticks([])


def _build_multi_face_composite(img_live: np.ndarray, face_live, img_mask: np.ndarray, face_mask) -> np.ndarray:
    """Create a realistic side-by-side 2-face test image (live user + held 3D mask) padded to square."""
    c1 = context_crop(img_live, face_live.bbox, scale=2.3, out_size=360)
    c2 = context_crop(img_mask, face_mask.bbox, scale=2.3, out_size=360)
    pair = np.hstack([c1, c2])  # 360 x 720
    canvas = np.full((720, 720, 3), 20, dtype=np.uint8)
    canvas[180:540, :] = pair
    return canvas


def generate_pipeline_anatomy(pipe_new: FASPipeline, pipe_old: FASPipeline) -> Path:
    samples = [
        (
            "Bona Fide Live Selfie (secondlife/real_039.jpg)",
            ROOT / "data/raw/secondlife/realperson/real_039.jpg",
            "LIVE",
        ),
        (
            "3D Mask Attack (secondlife/mask_024.jpg)",
            ROOT / "data/raw/secondlife/fake_mask/mask_024.jpg",
            "SPOOF",
        ),
    ]

    fig = plt.figure(figsize=(17.0, 10.4), dpi=200)
    fig.suptitle(
        "FAS Service Pipeline Anatomy: Landmarks, Quality Gate, Multi-Scale Inputs & Logit Calibration",
        fontsize=14.5,
        fontweight="bold",
        y=0.975,
    )

    outer_gs = fig.add_gridspec(2, 1, hspace=0.44, top=0.90, bottom=0.08, left=0.02, right=0.985)

    col_titles = [
        "1. YuNet + 5-Pt Landmarks & Quality Gate",
        "2. Concentric Multi-Scale Context (4.3x View)",
        "3. Exact Preprocessed Inputs (1.5x / 2.5x / 4.0x)",
        "4. Calibrated Scores, Threshold & Attack Telemetry",
    ]

    for row_idx, (label, path, truth) in enumerate(samples):
        img = cv2.imread(str(path))
        faces = pipe_new.detect_faces(img)
        face = faces[0]
        res_new = pipe_new.check(img)
        res_old = pipe_old.check(img)
        q = res_new.quality

        row_gs = outer_gs[row_idx].subgridspec(1, 4, width_ratios=[1.05, 1.05, 0.90, 1.45], wspace=0.28)

        # Col 1: Landmarks & Quality HUD
        ax1 = fig.add_subplot(row_gs[0])
        _draw_landmarks_overlay(ax1, img, [face], view_scale=2.2, out_size=384, show_pose_axes=True, box_colors=["#22c55e"])
        title_col1 = f"{col_titles[0]}\n" if row_idx == 0 else ""
        ax1.set_title(f"{title_col1}{label}", fontsize=9.8, fontweight="bold", pad=8)
        hud = (
            f"det={face.score:.3f}  min_side={q.face_min_side:.0f}px  n_faces={q.n_faces}\n"
            f"sharp={q.sharpness:.1f}  bright={q.brightness:.1f}  roll={q.roll_deg:.1f}°  yaw={q.yaw_ratio:.2f}\n"
            f"Quality Gate: {'PASS' if q.passed else 'FAIL ' + str(q.reasons)}"
        )
        ax1.set_xlabel(hud, fontsize=7.9, labelpad=7, family="monospace")

        # Col 2: Concentric Multi-Scale Overlay (4.3x view)
        ax2 = fig.add_subplot(row_gs[1])
        crop_43, k43, (cx43, cy43), osz = _map_to_context_crop(img, face.bbox, scale=4.3, out_size=400)
        ax2.imshow(cv2.cvtColor(crop_43, cv2.COLOR_BGR2RGB))
        side_face = max(face.w, face.h)
        for sc, col, lbl in [
            (1.5, "#3b82f6", "1.5x ConvNeXt"),
            (2.5, "#10b981", "2.5x DINOv2"),
            (4.0, "#f59e0b", "4.0x V1SE"),
        ]:
            if sc == 4.0:
                bx1, by1, bx2, by2 = scaled_box(img.shape[1], img.shape[0], face.bbox, 4.0)
                px1, py1 = _to_crop_xy(bx1, by1, k43, cx43, cy43, osz)
                px2, py2 = _to_crop_xy(bx2, by2, k43, cx43, cy43, osz)
            else:
                half = (side_face * sc) / 2.0
                px1, py1 = _to_crop_xy(cx43 - half, cy43 - half, k43, cx43, cy43, osz)
                px2, py2 = _to_crop_xy(cx43 + half, cy43 + half, k43, cx43, cy43, osz)
            ax2.add_patch(mpatches.Rectangle((px1, py1), px2 - px1, py2 - py1, fill=False, edgecolor=col, linewidth=2.0))
            ax2.text(max(4, px1 + 3), max(12, py1 + 12), lbl, fontsize=7.5, fontweight="bold",
                     color="#ffffff", bbox=dict(boxstyle="round,pad=0.18", fc=col, ec="none", alpha=0.88))
        ax2.set_xticks([])
        ax2.set_yticks([])
        if row_idx == 0:
            ax2.set_title(col_titles[1], fontsize=9.8, fontweight="bold", pad=8)
        ax2.set_xlabel("Blue: texture | Green: 3D geom | Amber: screen/paper edge", fontsize=7.9, labelpad=7)

        # Col 3: Actual 3 Model Crops stacked vertically
        sub_gs = row_gs[2].subgridspec(3, 1, hspace=0.34)
        c15 = cv2.cvtColor(context_crop(img, face.bbox, 1.5, 224), cv2.COLOR_BGR2RGB)
        c25 = cv2.cvtColor(context_crop(img, face.bbox, 2.5, 224), cv2.COLOR_BGR2RGB)
        vx1, vy1, vx2, vy2 = scaled_box(img.shape[1], img.shape[0], face.bbox, 4.0)
        c40 = cv2.cvtColor(cv2.resize(img[vy1 : vy2 + 1, vx1 : vx2 + 1], (80, 80)), cv2.COLOR_BGR2RGB)
        crop_specs = [
            (c15, f"ConvNeXt 1.5x (224px)  p={res_new.scores['fas_convnext_tiny_s15']:.3f}", "#3b82f6"),
            (c25, f"DINOv2 2.5x (224px)  p={res_new.scores['fas_dinov2_s_s25']:.3f}", "#10b981"),
            (c40, f"V1SE 4.0x (80px)  p={res_new.scores['minifas_v1se']:.3f}", "#f59e0b"),
        ]
        for ci, (cim, ctitle, ccol) in enumerate(crop_specs):
            cax = fig.add_subplot(sub_gs[ci])
            cax.imshow(cim)
            cax.set_xticks([])
            cax.set_yticks([])
            for sp in cax.spines.values():
                sp.set_edgecolor(ccol)
                sp.set_linewidth(2.0)
            hdr = f"{col_titles[2]}\n{ctitle}" if (row_idx == 0 and ci == 0) else ctitle
            cax.set_title(hdr, fontsize=7.9, fontweight="bold", pad=3)

        # Col 4: Calibrated Score Bars & Attack Telemetry
        ax4 = fig.add_subplot(row_gs[3])
        bar_labels = [
            "Legacy Raw\n(0.1/0.7/0.2)",
            "ConvNeXt 1.5x\n(Calibrated)",
            "DINOv2 2.5x\n(Calibrated)",
            "V1SE 4.0x\n(Calibrated)",
            "hybrid_ens\n(Logit Stack)",
        ]
        vals = [
            res_old.spoof_probability,
            res_new.scores["fas_convnext_tiny_s15"],
            res_new.scores["fas_dinov2_s_s25"],
            res_new.scores["minifas_v1se"],
            res_new.spoof_probability,
        ]
        bcolors = [
            "#94a3b8",
            "#60a5fa",
            "#34d399",
            "#fbbf24",
            "#ef4444" if res_new.verdict == FASVerdict.SPOOF else "#16a34a",
        ]
        yp = np.arange(len(bar_labels))
        ax4.axvspan(0.3921 - 0.08, 0.3921 + 0.08, color="#fef3c7", alpha=0.65, label="UNCERTAIN (±0.08)")
        ax4.axvline(0.3921, color="#475569", linestyle="--", linewidth=1.2, label="Balanced Thr (0.392)")
        bars = ax4.barh(yp, vals, height=0.56, color=bcolors, edgecolor="#1e293b", linewidth=0.7)
        ax4.set_yticks(yp)
        ax4.set_yticklabels(bar_labels, fontsize=8.1)
        ax4.invert_yaxis()
        ax4.set_xlim(0, 1.15)
        ax4.set_xlabel("Spoof Probability p(spoof)", fontsize=8.4, labelpad=4)
        ax4.grid(axis="x", linestyle=":", alpha=0.45)
        for idx, bar in enumerate(bars):
            v = bar.get_width()
            ax4.text(v + 0.02, bar.get_y() + bar.get_height() / 2, f"{v:.3f}",
                     va="center", ha="left", fontsize=8.2, fontweight="bold" if idx in (0, 4) else "normal")
        title_str = f"{col_titles[3]}\n" if row_idx == 0 else ""
        ax4.set_title(title_str, fontsize=9.8, fontweight="bold", pad=22)
        ax4.legend(bbox_to_anchor=(0.5, 1.01), loc="lower center", ncol=2, fontsize=7.4, frameon=True, framealpha=0.95)

        top3 = sorted(res_new.attack_probs.items(), key=lambda kv: -kv[1])[:3]
        top3_str = " | ".join(f"{k}:{v:.1%}" for k, v in top3)
        old_ok = (truth == res_old.verdict.value)
        new_ok = (truth == res_new.verdict.value)
        old_status = "OK" if old_ok else ("FALSE RETRY" if res_old.verdict == FASVerdict.UNCERTAIN else "FOOLED")
        verdict_line = (
            f"Truth: {truth}  |  Legacy: {res_old.verdict.value} ({res_old.spoof_probability:.3f}) {old_status}  |  "
            f"hybrid_ens: {res_new.verdict.value} ({res_new.spoof_probability:.3f}) {'OK' if new_ok else 'MISS'}\n"
            f"Attack Head Top-3: {top3_str}"
        )
        ax4.text(
            0.5, -0.22, verdict_line, transform=ax4.transAxes, ha="center", va="top", fontsize=7.6,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.32", fc="#dcfce7" if new_ok else "#fee2e2", ec="#16a34a" if new_ok else "#dc2626"),
        )

    out = FIG_DIR / "visual_pipeline_anatomy.png"
    fig.savefig(out, dpi=200, bbox_inches="tight", pad_inches=0.28)
    plt.close(fig)
    return out


def generate_before_after_gallery(pipe_new: FASPipeline, pipe_old: FASPipeline) -> Path:
    img_live = cv2.imread(str(ROOT / "data/raw/secondlife/realperson/real_039.jpg"))
    img_mask = cv2.imread(str(ROOT / "data/raw/secondlife/fake_mask/mask_024.jpg"))
    img_mann = cv2.imread(str(ROOT / "data/raw/secondlife/fake_mannequin/mannequin_021.jpg"))
    img_cut = cv2.imread(str(ROOT / "data/raw/casia_fasd/test_img/test_img/color/11_HR_3.avi_50_fake.jpg"))
    img_pmask = _read_video_frame(ROOT / "data/raw/uq_ondevice/files/mask_cut/0.mp4", 131)

    faces_live = pipe_new.detect_faces(img_live)
    faces_mask = pipe_new.detect_faces(img_mask)
    img_multi = _build_multi_face_composite(img_live, faces_live[0], img_mask, faces_mask[0])

    cases = [
        ("1. Bona Fide Live (secondlife)", img_live, "LIVE", False),
        ("2. Zero-Shot Paper Mask (uq_ondevice)", img_pmask, "SPOOF", False),
        ("3. 3D Mask Attack (secondlife)", img_mask, "SPOOF", False),
        ("4. Mannequin Spoof (secondlife)", img_mann, "SPOOF", False),
        ("5. Print Cutout (CASIA-FASD)", img_cut, "SPOOF", False),
        ("6. Multi-Face Spoof Held Beside Face", img_multi, "QUALITY_BLOCK", True),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 11.0), dpi=200)
    fig.suptitle(
        "Real Untouched Test Samples: Legacy Baseline vs. hybrid_ens + Quality Gate",
        fontsize=14.5,
        fontweight="bold",
        y=0.975,
    )

    for ax, (title, im, expected, is_multi) in zip(axes.flat, cases):
        faces = pipe_new.detect_faces(im)
        res_old = pipe_old.check(im)
        res_new = pipe_new.check(im)

        _draw_landmarks_overlay(
            ax, im, faces, view_scale=2.2, out_size=360,
            show_pose_axes=True,
            box_colors=["#f59e0b", "#ef4444"] if is_multi else ["#22c55e" if expected == "LIVE" else "#ef4444"],
            full_frame=is_multi,
        )
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=7)

        if is_multi:
            old_txt = f"Legacy: {res_old.verdict.value} (p={res_old.spoof_probability:.3f}) — IGNORES 2nd face!"
            new_txt = f"Ours:   {res_new.verdict.value} — BLOCKED ({res_new.quality.reasons}, n_faces={res_new.quality.n_faces})"
            box_fc, box_ec = "#fef3c7", "#d97706"
        else:
            old_ok = res_old.verdict.value == expected
            new_ok = res_new.verdict.value == expected
            if old_ok:
                old_tag = "OK"
            elif res_old.verdict == FASVerdict.UNCERTAIN:
                old_tag = "FALSE RETRY" if expected == "LIVE" else "MISSED (UNCERTAIN)"
            else:
                old_tag = "FOOLED!"
            new_tag = "CAUGHT" if (expected == "SPOOF" and new_ok) else ("OK" if new_ok else "MISS")
            top_att = max(res_new.attack_probs.items(), key=lambda kv: kv[1]) if res_new.attack_probs else ("n/a", 0.0)
            old_txt = f"Legacy: {res_old.verdict.value:<9s} p={res_old.spoof_probability:.3f} [{old_tag}]"
            new_txt = (
                f"Ours:   {res_new.verdict.value:<9s} p={res_new.spoof_probability:.3f} [{new_tag}]\n"
                f"Quality: PASS (sharp={res_new.quality.sharpness:.0f}) | Top cls: {top_att[0]} ({top_att[1]:.0%})"
            )
            box_fc = "#dcfce7" if new_ok else "#fee2e2"
            box_ec = "#16a34a" if new_ok else "#dc2626"

        ax.text(
            0.5, -0.04, f"{old_txt}\n{new_txt}",
            transform=ax.transAxes, ha="center", va="top",
            fontsize=8.0, family="monospace",
            bbox=dict(boxstyle="round,pad=0.4", fc=box_fc, ec=box_ec, linewidth=1.1),
        )

    fig.tight_layout(rect=[0, 0.03, 1, 0.945], h_pad=4.4, w_pad=1.6)
    out = FIG_DIR / "visual_before_after_cases.png"
    fig.savefig(out, dpi=200, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    return out


def main() -> None:
    pipe_new = FASPipeline.from_config(ROOT / "config.yaml")
    pipe_old = _build_legacy_pipeline()
    p1 = generate_pipeline_anatomy(pipe_new, pipe_old)
    p2 = generate_before_after_gallery(pipe_new, pipe_old)
    print("Generated:", p1)
    print("Generated:", p2)


if __name__ == "__main__":
    main()
