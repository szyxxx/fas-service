"""Visual examples for README.md and docs/EXAMPLES.md, produced by running the shipped single-file model
(models/fas_hybrid_fp16.onnx) through sdk/python/fas_hybrid.py on the untouched TEST split.

    uv run python scripts/generate_usage_figures.py

Writes docs/assets/:
    usage_pipeline.png      frame -> face box -> 3 crops -> SDK result (genuine vs replay)
    usage_gallery.png       README hero: 2 genuine users + 6 attack species
    gallery_attacks.png     one typical example for EVERY attack species in the test set (14)
    gallery_genuine.png     one typical genuine user per test dataset, seen and unseen cameras
    quality_gate.png        every quality-gate reason and the retry message the app shows
    attack_types.png        the attack-type head (attack_probs) on one example per class
    video_mode.png          predict_frames on real multi-frame clips: per-frame scores + pooled verdict
    score_distribution.png  spoof_prob of every test frame, the 3 operating modes and what each does
    failure_cases.png       typical misses: the hardest attack species and a falsely rejected genuine user

No hand-picking by result: a "typical" example is the test frame whose fas_hybrid score is closest to the median of its
group (ties -> uid order) among frames that are available locally and pass the quality gate. Frame scores come
from scripts/benchmark_compare.load_scores(); the figures show what the SDK returns for that frame.
Group-level rates come from reports/benchmark_compare.json (run scripts/benchmark_compare.py first).
"""
from __future__ import annotations

import json
import sys
import textwrap
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
for p in ("sdk/python", "scripts", "examples"):
    sys.path.insert(0, str(ROOT / p))
import benchmark_compare as bc  # noqa: E402
import calibrate_ensemble as ce  # noqa: E402
from face_verification import RETRY_MESSAGES  # noqa: E402
from fas_hybrid import FASHybrid, make_crops  # noqa: E402

OUT = ROOT / "docs" / "assets"
RAW = ROOT / "data" / "raw"
COL = {"LIVE": "#2e9e44", "SPOOF": "#d62f2f", "UNCERTAIN": "#e69b00"}
INK, MUTED = "#222222", "#555555"
C_GENUINE, C_ATTACK = "#3a6ea5", "#c8662a"  # categorical pair for the histograms (not verdict colours)
UNSEEN_SPECIES = {"paper_mask_full", "paper_mask_cut", "paper_outline", "silicone"}
DS_NAME = {"axon_fas": "Axon selfie", "axon_cut": "Axon cut-out", "casia": "CASIA-FASD", "celeba": "CelebA-Spoof",
           "lcc": "LCC-FASD", "secondlife": "SecondLife", "udp": "UniDataPro", "uq_display": "UQ display",
           "uq_pair": "UQ pair", "uq_webcam": "UQ webcam", "uq_ondevice": "UQ on-device phone", "nuaa": "NUAA"}
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#888888"})


# ───────────────────────────────────────────────────────────── data
class Data:
    def __init__(self, fas: FASHybrid):
        self.fas = fas
        df, score = bc.load_scores()
        df["s"] = score["hybrid_ens"]
        df["s_legacy"] = score["legacy_baseline_raw"]
        self.test_all = df[df.split == "test"].reset_index(drop=True)
        avail = np.array([Path(s).exists() for s in self.test_all.src])
        self.t = self.test_all[avail].reset_index(drop=True)
        self.bench = json.loads((ROOT / "reports" / "benchmark_compare.json").read_text())
        self.hyb = self.bench["models"]["hybrid_ens"]
        self.leg = self.bench["models"]["legacy_baseline_raw"]
        self.thr_dev = self.hyb["dev_balanced_threshold"]
        self._pq: dict[str, dict[str, bytes]] = {}

    def frame(self, row) -> np.ndarray | None:
        src = row.src
        if src.endswith(".parquet"):  # CelebA-Spoof shards
            if src not in self._pq:
                import pyarrow.parquet as pq
                col = pq.read_table(src, columns=["Filepath"]).column("Filepath").to_pylist()
                self._pq[src] = {Path(d["path"]).stem: d["bytes"] for d in col}
            b = self._pq[src].get(str(row.uid))
            return None if b is None else cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)
        if row.media == "video":
            cap = cv2.VideoCapture(src)
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(row.frame))
            ok, fr = cap.read()
            cap.release()
            if not ok:
                return None
            rot = int(row.rot or 0)
            codes = {90: cv2.ROTATE_90_CLOCKWISE, 270: cv2.ROTATE_90_COUNTERCLOCKWISE, 180: cv2.ROTATE_180}
            return cv2.rotate(fr, codes[rot]) if rot in codes else fr
        return cv2.imread(src, cv2.IMREAD_COLOR)

    def typical(self, mask: np.ndarray, n_try: int = 40):
        """(row, image, SDK result) for the frame nearest the group's median score that the SDK can score."""
        g = self.t[mask]
        if g.empty:
            raise SystemExit("empty group")
        g = g.assign(_d=(g.s - g.s.median()).abs()).sort_values(["_d", "uid"], kind="stable")
        for _, row in g.head(n_try).iterrows():
            img = self.frame(row)
            if img is None:
                continue
            r = self.fas.predict(img)
            if r["spoof_prob"] is not None:
                return row, img, r
        raise SystemExit(f"no scorable frame among {n_try} candidates")

    def by_uid(self, dataset: str, uid: str) -> np.ndarray:
        row = self.test_all[(self.test_all.dataset == dataset) & (self.test_all.uid == uid)]
        if len(row) != 1:
            raise SystemExit(f"{dataset}/{uid} not in the test index")
        img = self.frame(row.iloc[0])
        if img is None:
            raise SystemExit(f"{dataset}/{uid}: media not available locally")
        return img

    def species(self, key: str) -> tuple:
        return next(sp for sp in bc.SPECIES if sp[0] == key)

    def species_mask(self, key: str) -> np.ndarray:
        return bc.species_mask(self.t, self.species(key))


# ───────────────────────────────────────────────────────────── drawing helpers
def rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def face_view(img, face, k: float = 2.4, size: int = 360):
    """Square display view around the face: `k` x face size, capped at the frame size and shifted to stay inside
    the frame (light grey only where the frame itself is smaller). Returns the view and the face box in it."""
    if face is None:
        return full_view(img, None, size)
    ih, iw = img.shape[:2]
    x, y, w, h = face["x"], face["y"], face["w"], face["h"]
    side = min(max(w, h) * k, max(ih, iw))

    def origin(c, n):
        return (n - side) / 2 if n <= side else float(np.clip(c - side / 2, 0, n - side))

    x0, y0 = origin(x + w / 2, iw), origin(y + h / 2, ih)
    s = size / side
    m = np.array([[s, 0, -x0 * s], [0, s, -y0 * s]], np.float32)
    view = cv2.warpAffine(img, m, (size, size), flags=cv2.INTER_AREA if side > size else cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=(235, 235, 235))
    return rgb(view), ((x - x0) * s, (y - y0) * s, w * s, h * s)


def full_view(img, face, size: int = 360):
    """Whole frame letterboxed into a square (grey bars) and the face box in view pixels."""
    h, w = img.shape[:2]
    s = size / max(h, w)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    canvas = np.full((size, size, 3), 235, np.uint8)
    ox, oy = (size - nw) // 2, (size - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = rgb(cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA))
    box = None if face is None else (face["x"] * s + ox, face["y"] * s + oy, face["w"] * s, face["h"] * s)
    return canvas, box


def verdict_line(r) -> str:
    if r["spoof_prob"] is None:
        return f"UNCERTAIN · retry: {', '.join(r['reasons'])}"
    return f"{r['verdict']} · spoof_prob {r['spoof_prob']:.3f}"


def head_line(r) -> str:
    k, v = max(r["attack_probs"].items(), key=lambda kv: kv[1])
    return f"attack head: {k} {v:.2f}"


def pct(x: float) -> str:
    return f"{100 * x:.0f} %" if x >= 0.01 or x == 0 else f"{100 * x:.1f} %"


def tile(ax, img, r, title: str, lines=(), full: bool = False, k: float = 2.4, fs: float = 11.0):
    view, box = full_view(img, r["face"]) if full else face_view(img, r["face"], k)
    color = COL[r["verdict"]]
    ax.imshow(view)
    if box is not None:
        ax.add_patch(Rectangle(box[:2], box[2], box[3], fill=False, ec=color, lw=2.5))
    ax.set_title(title, fontsize=fs, fontweight="bold", color=INK, pad=6)
    ax.set_xticks([]), ax.set_yticks([])
    for s in ax.spines.values():
        s.set_edgecolor(color), s.set_linewidth(3.5)
    ax.text(0.5, -0.035, verdict_line(r), transform=ax.transAxes, ha="center", va="top",
            fontsize=fs + 0.5, fontweight="bold", color=color)
    for i, line in enumerate(lines):
        ax.text(0.5, -0.115 - 0.072 * i, line, transform=ax.transAxes, ha="center", va="top",
                fontsize=fs - 1.6, color=MUTED)


def note(ax, title: str, body: str, width: int = 44):
    ax.axis("off")
    ax.text(0.0, 1.0, title, fontsize=12, fontweight="bold", va="top", color=INK, transform=ax.transAxes)
    wrapped = "\n".join(textwrap.fill(p, width) for p in body.split("\n"))
    ax.text(0.0, 0.88, wrapped, fontsize=9.6, va="top", color=MUTED, transform=ax.transAxes, linespacing=1.45)


def save(fig, name: str) -> Path:
    out = OUT / name
    fig.savefig(out, bbox_inches="tight", facecolor="white", dpi=fig.dpi)
    plt.close(fig)
    return out


def sp_title(d: Data, key: str) -> str:
    name = d.species(key)[1].replace(" (unlabelled type)", "").replace("CelebA-Spoof mixed attacks", "CelebA-Spoof mixed")
    return textwrap.fill(name + (" ★" if key in UNSEEN_SPECIES else ""), 30)


# ───────────────────────────────────────────────────────────── figures
def pipeline_figure(d: Data) -> Path:
    fas = d.fas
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
        view, box = face_view(img, face, 3.2)
        ax.imshow(view)
        ax.add_patch(Rectangle(box[:2], box[2], box[3], fill=False, ec=COL[r["verdict"]], lw=2.5))
        ax.set_ylabel(name, fontsize=12, fontweight="bold")
        for c, key in enumerate(("crop_s15", "crop_s25", "crop_s40"), start=1):
            a = fig.add_subplot(gs[row, c])
            a.imshow(crops[key], interpolation="nearest" if key == "crop_s40" else "antialiased")
        for c, a in enumerate(fig.axes[-4:]):
            if row == 0:
                a.set_title(heads[c], fontsize=10.5)
            a.set_xticks([]), a.set_yticks([])
        a = fig.add_subplot(gs[row, 4])
        if row == 0:
            a.set_title(heads[4], fontsize=10.5)
        a.set_xlim(0, 1), a.set_ylim(0, 1), a.axis("off")
        p = r["spoof_prob"]
        a.add_patch(Rectangle((0.05, 0.70), 0.9, 0.09, fc="#eeeeee", ec="#999999"))
        a.add_patch(Rectangle((0.05 + 0.9 * (thr - margin), 0.70), 0.9 * 2 * margin, 0.09, fc="#f6dc9c", ec="none"))
        a.add_patch(Rectangle((0.05, 0.70), 0.9 * p, 0.09, fc=COL[r["verdict"]], alpha=0.85, ec="none"))
        a.plot([0.05 + 0.9 * thr] * 2, [0.67, 0.82], color="black", lw=1.2)
        a.text(0.05, 0.84, "spoof_prob", fontsize=9, color=MUTED)
        a.text(0.05 + 0.9 * thr, 0.61, f"threshold {thr}", fontsize=8, ha="center", color=MUTED)
        a.text(0.05, 0.63, "0", fontsize=8, color="#666666"), a.text(0.95, 0.63, "1", fontsize=8, ha="right", color="#666666")
        a.text(0.05, 0.44, verdict_line(r), fontsize=12.5, fontweight="bold", color=COL[r["verdict"]])
        top = sorted(r["attack_probs"].items(), key=lambda kv: -kv[1])[:2]
        lines = [f'"verdict": "{r["verdict"]}",  "is_live": {str(r["is_live"]).lower()}',
                 f'"spoof_prob": {p:.4f},  "reasons": []',
                 '"attack_probs": {' + ", ".join(f'"{k}": {v:.2f}' for k, v in top) + ", ...}"]
        for i, t in enumerate(lines):
            a.text(0.05, 0.30 - i * 0.1, t, fontsize=8.6, family="monospace", color="#333333")
    fig.suptitle("What the model sees and what you get back  (real test images, fas_hybrid_fp16.onnx, mode = balanced)",
                 fontsize=13, fontweight="bold", y=0.995)
    return save(fig, "usage_pipeline.png")


def hero_figure(d: Data) -> Path:
    t = d.t
    cases = [("Genuine user · SecondLife", d.typical(((t.dataset == "secondlife") & (t.label == 0)).to_numpy())),
             ("Genuine user · CASIA-FASD", d.typical(((t.dataset == "casia") & (t.label == 0)).to_numpy()))]
    for key, name in (("print_photo", "Printed photo"), ("replay_phone", "Replay on a phone"),
                      ("print_cut", "Print with eye cut-outs"), ("paper_mask_cut", "Paper mask with eye holes ★"),
                      ("mask3d_rigid", "3D mask"), ("silicone", "Silicone mask ★")):
        cases.append((name, d.typical(d.species_mask(key))))
    fig, axes = plt.subplots(2, 4, figsize=(17, 10.4), dpi=110)
    for ax, (name, (row, img, r)) in zip(axes.flat, cases):
        tile(ax, img, r, name, [head_line(r)], fs=12)
    fig.suptitle("fas.predict(frame) on typical test-split images  ·  green = LIVE, red = SPOOF  ·  ★ = attack type absent "
                 "from training", fontsize=13, fontweight="bold")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.92, bottom=0.05, wspace=0.07, hspace=0.3)
    return save(fig, "usage_gallery.png")


def attacks_figure(d: Data) -> Path:
    fig, axes = plt.subplots(3, 5, figsize=(21, 16.2), dpi=100)
    for ax, sp in zip(axes.flat, bc.SPECIES):
        key = sp[0]
        _, img, r = d.typical(d.species_mask(key))
        hs, ls = d.hyb["per_species"][key], d.leg["per_species"][key]
        caught_h = 1 - hs["apcer_at_dev_threshold"]["rate"]
        caught_l = 1 - ls["apcer_at_dev_threshold"]["rate"]
        names = [DS_NAME[x] for x in hs["datasets"]]
        src = ", ".join(names) if len(names) <= 3 else ", ".join(names[:2]) + f" + {len(names) - 2} more"
        tile(ax, img, r, sp_title(d, key),
             [head_line(r), f"blocked: {pct(caught_h)} of {hs['n']:,} frames · old ensemble {pct(caught_l)}",
              f"test data: {src}"], fs=11)
    note(axes.flat[-1], "How to read this",
         "One typical example per attack species: the test frame with the median fas_hybrid score of its "
         "species, so roughly half the frames of that species score higher and half lower.\n"
         f"blocked = share of the species' test frames with spoof_prob ≥ {d.thr_dev:.4f} (balanced threshold, "
         "binary rule). old ensemble = MiniFASNet V2 + V1SE + OpenVINO MN3 at its own balanced threshold.\n"
         "attack head = most likely class from attack_probs (analytics only, not used for the verdict).\n"
         "★ = no example of this attack type in the training data (zero-shot).\n"
         "Misses are shown in failure_cases.png.")
    fig.suptitle("Every attack species in the test set: what fas.predict returns", fontsize=15, fontweight="bold")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.94, bottom=0.05, wspace=0.1, hspace=0.5)
    return save(fig, "gallery_attacks.png")


def genuine_figure(d: Data) -> Path:
    t = d.t
    dsets = [x for x in ("casia", "celeba", "lcc", "secondlife", "axon_fas", "uq_webcam", "uq_ondevice")
             if ((t.dataset == x) & (t.label == 0)).any()]
    fig, axes = plt.subplots(2, 4, figsize=(17.5, 11.4), dpi=105)
    for ax, ds in zip(axes.flat, dsets):
        _, img, r = d.typical(((t.dataset == ds) & (t.label == 0)).to_numpy())
        ph, pl = d.hyb["per_dataset"][ds], d.leg["per_dataset"][ds]
        seen = ds in ce.SEEN
        title = f"{DS_NAME[ds]}\n" + ("camera seen in training" if seen else "UNSEEN camera")
        tile(ax, img, r, title,
             [head_line(r), (f"genuine accepted: {pct(1 - ph['bpcer_at_dev_threshold'])} of {ph['n_bonafide']:,}"
                             f" · old ensemble {pct(1 - pl['bpcer_at_dev_threshold'])}")], fs=11.5)
    note(axes.flat[-1], "How to read this",
         "One typical genuine user per test dataset (median fas_hybrid score of that dataset's genuine frames).\n"
         f"genuine accepted = share of genuine test frames with spoof_prob < {d.thr_dev:.4f} (balanced, binary rule).\n"
         "On the two UNSEEN cameras the default thresholds reject most genuine users: their score distribution "
         "shifts up (see score_distribution.png). Run in shadow mode on your own devices and refit the thresholds "
         "before going live (MODEL_CARD §9). The old ensemble accepts more of them only because it also accepts "
         f"{pct(d.leg['domains']['unseen_webcam_phone']['apcer_at_dev_threshold'])} of attacks on those cameras.",
         width=40)
    fig.suptitle("Genuine users across cameras: what fas.predict returns", fontsize=15, fontweight="bold")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.05, wspace=0.12, hspace=0.42)
    return save(fig, "gallery_genuine.png")


def failure_figure(d: Data) -> Path:
    t, thr = d.t, d.thr_dev
    ranked = sorted(bc.SPECIES, key=lambda sp: -d.hyb["per_species"][sp[0]]["apcer_at_dev_threshold"]["rate"])
    picks = []
    for sp in ranked:
        m = d.species_mask(sp[0]) & (t.s.to_numpy() < thr)
        if m.sum() >= 3:
            picks.append((sp[0], d.typical(m)))
        if len(picks) == 4:
            break
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 11.6), dpi=105)
    for ax, (key, (row, img, r)) in zip(axes.flat, picks):
        hs = d.hyb["per_species"][key]
        tile(ax, img, r, f"Missed: {sp_title(d, key)}",
             [head_line(r), (f"missed: {pct(hs['apcer_at_dev_threshold']['rate'])} of {hs['n']:,} frames"
                             f" ({', '.join(DS_NAME[x] for x in hs['datasets'])})")], fs=11.5)
    m = ((t.label == 0) & t.dataset.isin(ce.SEEN) & (t.s >= thr)).to_numpy()
    row, img, r = d.typical(m)
    seen = d.test_all[(d.test_all.label == 0) & d.test_all.dataset.isin(ce.SEEN)]
    tile(axes.flat[4], img, r, f"False alarm: genuine user\n{DS_NAME[row.dataset]} (seen camera)",
         [head_line(r), f"rejected: {pct((seen.s >= thr).mean())} of {len(seen):,} genuine frames on seen cameras"], fs=11.5)
    note(axes.flat[5], "Where fas_hybrid still fails",
         "The four attack species with the highest miss rate at the balanced threshold (binary rule: spoof_prob below "
         f"{thr:.4f} = missed), each shown by its typical "
         "missed frame (median score among the misses), plus a typical false rejection of a genuine user.\n"
         f"Hardest here: {', '.join(d.species(k)[1] for k, _ in picks)}. Mitigations: strict_security "
         "mode, video mode (predict_frames) and an active challenge (blink/turn) for high-risk flows.\n"
         "Genuine users on unseen cameras are covered in gallery_genuine.png.", width=40)
    fig.suptitle("Typical failures (shown so you can judge the risk)", fontsize=15, fontweight="bold")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.05, wspace=0.1, hspace=0.42)
    return save(fig, "failure_cases.png")


def quality_figure(d: Data) -> Path:
    fas = d.fas
    base = cv2.imread(str(RAW / "secondlife/realperson/real_002.jpg"))
    h = base.shape[0]

    def background():  # widest full-height strip beside the face of a genuine webcam frame
        img = d.by_uid("uq_webcam", "real_1__f00211")
        f = fas.detect(img)[0]
        left, right = int(f.x) - 10, int(f.x + f.w) + 10
        return img[:, :left] if left > img.shape[1] - right else img[:, right:]

    def pair():
        other = cv2.imread(str(RAW / "secondlife/realperson/real_039.jpg"))
        other = cv2.resize(other, (round(other.shape[1] * h / other.shape[0]), h))
        return np.hstack([base, other])

    cases = [
        ("no_face", "Camera pointed away", "synthetic: background strip of a genuine webcam frame", background()),
        ("face_too_small", "User too far from the camera", "real genuine webcam frame",
         d.by_uid("uq_webcam", "real_1__f00362")),
        ("too_blurry", "Motion blur", "real genuine webcam frame", d.by_uid("uq_webcam", "real_1__f00399")),
        ("too_dark", "Too dark", "real genuine webcam frame", d.by_uid("uq_webcam", "real_4__f00007")),
        ("too_bright", "Over-exposed", "synthetic: genuine test image, brightness + 150",
         np.clip(base.astype(np.int16) + 150, 0, 255).astype(np.uint8)),
        ("excessive_yaw", "Head turned away", "real genuine webcam frame", d.by_uid("uq_webcam", "real_4__f00107")),
        ("multi_face", "Second person in frame", "synthetic: two genuine test images side by side", pair()),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(17.5, 11.2), dpi=105)
    note(axes.flat[-1], "Also checked: excessive_roll",
         "Head tilt (roll > 35°) is measured from the YuNet eye landmarks. YuNet's landmarks do not follow strong "
         "in-plane rotation (a face rotated 40–70° is reported at 0–26° roll), so this check rarely fires and is "
         "not shown with a fake example. Do not rely on it to reject rotated frames.\n"
         "Each reason maps to a retry hint in examples/face_verification.py (RETRY_MESSAGES). After 3 failed "
         "attempts that example sends the user to manual review.", width=40)
    for ax, (reason, name, how, img) in zip(axes.flat, cases):
        r = fas.predict(img)
        if reason not in r["reasons"]:
            raise SystemExit(f"{reason}: SDK returned {r['reasons']} (verdict {r['verdict']})")
        q = r["quality"] or {}
        metric = {"too_blurry": f"sharpness {q.get('sharpness', 0):.1f} (min 15)",
                  "too_dark": f"brightness {q.get('brightness', 0):.0f} (25–240)",
                  "too_bright": f"brightness {q.get('brightness', 0):.0f} (25–240)",
                  "excessive_yaw": f"yaw_ratio {q.get('yaw_ratio') or 0:.2f} (max 0.65)",
                  "face_too_small": f"face {min(r['face']['w'], r['face']['h']):.1f} px (min 64)" if r["face"] else "",
                  "multi_face": f"n_faces {q.get('n_faces', 0)}",
                  "no_face": "YuNet found no face"}[reason]
        extra = [x for x in r["reasons"] if x != reason]
        tile(ax, img, r, f"{name}\n" + textwrap.fill(f"({how})", 44),
             [metric + (f"  (+ {', '.join(extra)})" if extra else ""),
              textwrap.fill(f'app says: "{RETRY_MESSAGES[reason]}"', 40)], full=True, fs=11.5)
    fig.suptitle("Quality gate: frames that cannot be judged are never scored. The SDK returns UNCERTAIN + reasons, "
                 "the app asks for a retry", fontsize=13.5, fontweight="bold")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.88, bottom=0.05, wspace=0.12, hspace=0.62)
    return save(fig, "quality_gate.png")


def attack_types_figure(d: Data) -> Path:
    t = d.t
    classes = d.fas.spec["attack_classes"]
    cases = [("live", "Genuine user", d.typical(((t.dataset == "secondlife") & (t.label == 0)).to_numpy())),
             ("replay", "Screen replay (phone)", d.typical(d.species_mask("replay_phone"))),
             ("print", "Printed photo", d.typical(d.species_mask("print_photo"))),
             ("print_cut", "Print with cut-outs", d.typical(d.species_mask("print_cut"))),
             ("paper_mask", "Paper mask, full face ★", d.typical(d.species_mask("paper_mask_full"))),
             ("mask3d", "3D mask", d.typical(d.species_mask("mask3d_rigid")))]
    fig = plt.figure(figsize=(19, 7.6), dpi=105)
    gs = fig.add_gridspec(2, 12, width_ratios=[1, 0.36, 0.95, 0.22] * 3, hspace=0.42, wspace=0.0,
                          left=0.01, right=0.99, top=0.88, bottom=0.1)
    for i, (true, name, (row, img, r)) in enumerate(cases):
        c0 = 4 * (i % 3)
        ax = fig.add_subplot(gs[i // 3, c0])
        view, box = face_view(img, r["face"], 2.2)
        ax.imshow(view)
        ax.add_patch(Rectangle(box[:2], box[2], box[3], fill=False, ec=COL[r["verdict"]], lw=2))
        ax.set_xticks([]), ax.set_yticks([])
        ax.set_title(f"True: {name}", fontsize=11.5, fontweight="bold", loc="left")
        ax.text(0.5, -0.04, verdict_line(r), transform=ax.transAxes, ha="center", va="top", fontsize=10.5,
                fontweight="bold", color=COL[r["verdict"]])
        b = fig.add_subplot(gs[i // 3, c0 + 2])
        vals = [r["attack_probs"][c] for c in classes]
        b.barh(range(len(classes)), vals, height=0.62, color=["#2f5d8a" if c == true else "#b9c4cf" for c in classes])
        b.set_yticks(range(len(classes)), classes, fontsize=9.5)
        b.invert_yaxis()
        b.set_xlim(0, 1.18), b.set_xticks([0, 0.5, 1]), b.tick_params(axis="x", labelsize=8.5)
        for s in ("top", "right"):
            b.spines[s].set_visible(False)
        top = int(np.argmax(vals))
        for j in {top, classes.index(true)}:
            b.text(vals[j] + 0.02, j, f"{vals[j]:.2f}", va="center", fontsize=9, color=INK)
        b.set_title("attack_probs", fontsize=9.5, color=MUTED)
    fig.text(0.01, 0.0, "★ The attack-type head had no paper-mask training examples, so it reports the nearest type it "
             "knows (here mask3d). spoof_prob still flags paper masks: 94–100 % blocked per paper-mask species "
             "(gallery_attacks.png).", fontsize=10, color=MUTED)
    fig.suptitle("Attack-type head: which kind of attack it looks like (dark bar = true class). Analytics only; "
                 "the LIVE/SPOOF decision uses spoof_prob", fontsize=13, fontweight="bold", y=0.98)
    return save(fig, "attack_types.png")


def video_figure(d: Data) -> Path:
    t, fas = d.t, d.fas
    groups = [("Genuine user", "CASIA-FASD, seen camera", (t.dataset == "casia") & (t.label == 0)),
              ("Screen replay", "UQ display, seen", (t.dataset == "uq_display") & (t.label == 1)),
              ("Paper mask with eye holes ★", "UQ on-device phone, unseen camera",
               (t.dataset == "uq_ondevice") & (t.subtype == "mask_cut")),
              ("Silicone mask ★", "UQ webcam, unseen camera", (t.dataset == "uq_webcam") & (t.subtype == "silicone")),
              ("Genuine user", "UQ webcam, UNSEEN camera", (t.dataset == "uq_webcam") & (t.label == 0))]
    vthr, vmargin = fas.threshold("video")
    n_thumb = 8
    fig = plt.figure(figsize=(21, 2.55 * len(groups)), dpi=100)
    outer = fig.add_gridspec(len(groups), 2, width_ratios=[n_thumb, 4.2], hspace=0.62, wspace=0.08,
                             left=0.04, right=0.99, top=0.93, bottom=0.04)
    for gi, (name, where, mask) in enumerate(groups):
        g = t[mask.to_numpy()]
        sizes = g.groupby("vid").size()
        g = g[g.vid.isin(sizes[sizes >= 6].index)]
        pooled = g.groupby("vid").s.apply(lambda s: _trimmed(np.sort(s.to_numpy())))
        vid = (pooled - pooled.median()).abs().sort_values(kind="stable").index[0]
        rows = g[g.vid == vid].sort_values("frame")
        frames = [d.frame(rw) for _, rw in rows.iterrows()]
        frames = [f for f in frames if f is not None]
        res = fas.predict_frames(frames)
        inner = outer[gi, 0].subgridspec(1, n_thumb, wspace=0.04)
        pick = np.linspace(0, len(frames) - 1, n_thumb).round().astype(int)
        for j, fi in enumerate(pick):
            ax = fig.add_subplot(inner[j])
            fr = res["frames"][fi]
            r1 = fas.predict(frames[fi], check_quality=False) if fr["face"] else {"face": None}
            view, _ = face_view(frames[fi], r1["face"], 2.0, 200)
            c = COL.get(fr.get("verdict"), "#999999")
            ax.imshow(view)
            ax.set_xticks([]), ax.set_yticks([])
            for s in ax.spines.values():
                s.set_edgecolor(c), s.set_linewidth(3)
            ax.set_xlabel(f"#{fi}: {fr['spoof_prob']:.2f}" if "spoof_prob" in fr else f"#{fi}: {','.join(fr['reasons'])}",
                          fontsize=9, color=MUTED)
            if j == 0:
                ax.set_ylabel(textwrap.fill(name, 16) + "\n" + textwrap.fill(where, 20), fontsize=10.5,
                              fontweight="bold", color=INK)
        ax = fig.add_subplot(outer[gi, 1])
        xs = [f["index"] for f in res["frames"] if "spoof_prob" in f]
        ys = [f["spoof_prob"] for f in res["frames"] if "spoof_prob" in f]
        ax.axhspan(vthr - vmargin, vthr + vmargin, color="#f6dc9c", alpha=0.6, lw=0)
        ax.axhline(vthr, color="black", lw=1, ls="--")
        ax.plot(xs, ys, color="#888888", lw=1.2, zorder=1)
        ax.scatter(xs, ys, c=[COL[f["verdict"]] for f in res["frames"] if "spoof_prob" in f], s=46, zorder=2,
                   edgecolors="white", linewidths=1.2)
        if res["spoof_prob"] is not None:
            ax.axhline(res["spoof_prob"], color=COL[res["verdict"]], lw=2.2)
        ax.set_ylim(-0.03, 1.03), ax.set_xlim(-0.5, len(frames) - 0.5)
        ax.set_yticks([0, 0.5, 1]), ax.tick_params(labelsize=8.5)
        ax.set_xlabel("frame", fontsize=9, color=MUTED)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        verdict = verdict_line(res).replace("spoof_prob", "pooled")
        ax.set_title(f"predict_frames({len(frames)} frames) → {verdict}", fontsize=11, fontweight="bold",
                     color=COL[res["verdict"]], loc="left")
    fig.suptitle(f"Video mode: per-frame spoof_prob (dots), trimmed-mean pooled score (solid line), video threshold "
                 f"{vthr:.4f} (dashed) and UNCERTAIN band (amber)", fontsize=13.5, fontweight="bold", y=0.995)
    return save(fig, "video_mode.png")


def _trimmed(s: np.ndarray) -> float:
    k = int(0.2 * s.size)
    return float(s[k:s.size - k].mean()) if s.size - 2 * k >= 1 else float(s.mean())


def distribution_figure(d: Data) -> Path:
    t = d.test_all
    fr = d.fas.spec["operating_points"]["frame"]
    modes = [("strict_security", "strict"), ("balanced", "balanced"), ("ekyc_convenience", "convenience")]
    panels = [("Cameras seen in training (9 datasets)", t.dataset.isin(ce.SEEN)),
              ("Unseen: NUAA (2010 webcam, print attacks)", t.dataset == "nuaa"),
              ("Unseen: UQ webcam + UQ on-device phone", t.dataset.isin(ce.UNSEEN_NO_NUAA))]
    fig = plt.figure(figsize=(22, 9.2), dpi=100)
    gs = fig.add_gridspec(2, 3, height_ratios=[2.2, 1], hspace=0.14, wspace=0.1)
    bins = np.linspace(0, 1, 51)
    for pi, (title, m) in enumerate(panels):
        g = t[m.to_numpy()]
        ax = fig.add_subplot(gs[0, pi])
        op = fr["balanced"]
        ax.axvspan(op["spoof_threshold"] - op["uncertain_margin"], op["spoof_threshold"] + op["uncertain_margin"],
                   color="#f6dc9c", alpha=0.55, lw=0)
        for lab, color, name in ((0, C_GENUINE, "genuine"), (1, C_ATTACK, "attacks")):
            s = g.s[g.label == lab].to_numpy()
            hist, _ = np.histogram(s, bins)
            ax.stairs(100 * hist / max(1, s.size), bins, color=color, lw=2,
                      label=f"{name} ({s.size:,} frames)", fill=False)
        for key, short in modes:
            x = fr[key]["spoof_threshold"]
            ax.axvline(x, color="#333333", lw=1, ls={"strict": ":", "balanced": "--", "convenience": "-."}[short])
        ax.set_yscale("log"), ax.set_ylim(0.01, 150), ax.set_xlim(0, 1)
        ax.set_title(title, fontsize=12.5, fontweight="bold", loc="left")
        ax.set_xlabel("spoof_prob", fontsize=10)
        if pi == 0:
            ax.set_ylabel("% of frames in bin (log scale)", fontsize=10)
        ax.legend(loc="upper center", fontsize=10, frameon=True, framealpha=0.92, edgecolor="none")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.text(fr["balanced"]["spoof_threshold"], 0.012, " uncertain band\n (balanced)", fontsize=8.5, color=MUTED)
        # what each mode does to this traffic (3-way rule, like the SDK)
        cells = []
        for key, short in modes:
            thr, mg = fr[key]["spoof_threshold"], fr[key]["uncertain_margin"]
            row = [f"{short} ({thr:.3f})"]
            for lab in (0, 1):
                s = g.s[g.label == lab].to_numpy()
                live, spoof = (s <= thr - mg).mean(), (s >= thr + mg).mean()
                row.append(f"{100 * live:.1f} / {100 * (1 - live - spoof):.1f} / {100 * spoof:.1f}")
            cells.append(row)
        tb = fig.add_subplot(gs[1, pi])
        tb.axis("off")
        tab = tb.table(cellText=cells, colLabels=["mode (threshold)", "genuine %\nLIVE / retry / SPOOF",
                                                  "attacks %\nLIVE / retry / SPOOF"],
                       loc="upper center", cellLoc="center", colWidths=[0.32, 0.34, 0.34])
        tab.auto_set_font_size(False), tab.set_fontsize(10), tab.scale(1, 1.9)
        for (rr, cc), cell in tab.get_celld().items():
            cell.set_edgecolor("#cccccc")
            if rr == 0:
                cell.set_text_props(fontweight="bold"), cell.set_facecolor("#f2f2f2"), cell.set_height(0.36)
    fig.suptitle("Score distribution of every test frame and what the three operating modes do with it  "
                 "(lines: strict ⋯  balanced - -  convenience -·)", fontsize=13.5, fontweight="bold", y=0.985)
    return save(fig, "score_distribution.png")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fas = FASHybrid(ROOT / "models/fas_hybrid_fp16.onnx", ROOT / "models/face_detection_yunet_2023mar.onnx",
                    providers=["CPUExecutionProvider"])
    d = Data(fas)
    only = set(sys.argv[1:])
    for fn in (pipeline_figure, hero_figure, attacks_figure, genuine_figure, failure_figure, quality_figure,
               attack_types_figure, video_figure, distribution_figure):
        if not only or fn.__name__ in only:
            print("wrote", fn(d).relative_to(ROOT), flush=True)


if __name__ == "__main__":
    main()
