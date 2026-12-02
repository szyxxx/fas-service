#!/usr/bin/env python3
"""Fase 4A — kalibrasi per-model, stacking logit, pemilihan ensemble (HANYA dev), lalu SATU kali evaluasi test.

Alur:
  1. Muat `data/cache/index_all.parquet`; hitung FTA (failure-to-acquire) per dataset SEBELUM filter `face == 1`.
  2. Skor semua crop 336 px dev+test persis seperti serving: `TimmONNX.prep(crop_336, (112,112,112,112))`
     (336 / 3,0 = 112; pusat 168) -> forward PyTorch FP32 GPU (LoRA tergabung) -> logit liveness + logit 6 kelas serangan.
     Paritas diverifikasi: ONNX vs PyTorch (200 crop acak) dan citra-penuh vs crop-cache (50 citra mentah).
  3. Kalibrasi Platt per model + stacking logit (L2, C=0,5) HANYA pada dev berbobot seimbang-grup (5 grup x 2 kelas).
  4. Pilih kandidat dengan rata-rata EER video dev (5 grup) terendah; titik operasi (strict/balanced/ekyc) dari dev.
  5. Evaluasi SEMUA kandidat pada test dengan parameter beku dari dev. Test tidak dipakai untuk fit/seleksi/ambang apa pun.

Keluaran: reports/calibration.json, reports/optimized_eval.json, reports/optimized_results.md,
          reports/runs/eval_preds.parquet (cache skor mentah).

Pakai: uv run python scripts/calibrate_ensemble.py [--rescore]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from export_onnx import load_model  # noqa: E402  (menonaktifkan fused-attn timm sebelum FASNet dibuat)
from fas_service import metrics as M  # noqa: E402
from fas_service.face import FaceDetector  # noqa: E402
from fas_service.pad_models import ATTACK_CLASSES, TimmONNX, prob_to_logit, sigmoid  # noqa: E402
from fas_service.pipeline import FASPipeline, _pool  # noqa: E402

REPORTS = ROOT / "reports"
CACHE_PARQUET = REPORTS / "runs" / "eval_preds.parquet"
CROP_BBOX = (112.0, 112.0, 112.0, 112.0)  # crop cache = konteks 3,0x, wajah (336/3 = 112 px) di tengah (168, 168)
DEV_GROUPS = ("celeba", "casia", "lcc", "secondlife", "ponsel")
PONSEL = ("axon_cut", "axon_fas", "udp", "uq_display", "uq_pair")
SEEN = ("celeba", "casia", "lcc", "secondlife", "uq_pair", "udp", "axon_cut", "uq_display", "axon_fas")
UNSEEN_NO_NUAA = ("uq_webcam", "uq_ondevice")
UNSEEN_ALL = UNSEEN_NO_NUAA + ("nuaa",)
ATTACK_TYPES = ("replay", "print", "print_cut", "paper_mask", "mask3d", "replay_print", "spoof")
CLS_ATTACKS = ("replay", "print", "print_cut", "paper_mask", "mask3d")  # berlabel jenis (untuk akurasi multi-tugas)
LEVELS = ("frame", "video_mean", "video_trimmed_mean")
OPS = ("strict_security", "balanced", "ekyc_convenience")

FT_MODELS = {  # nama -> (path ONNX, skala crop)
    "fas_convnext_tiny_s15": ("models/fas_convnext_tiny_s15.onnx", 1.5),
    "fas_dinov2_s_s25": ("models/fas_dinov2_s_s25.onnx", 2.5),
}
BASE_PATHS = {"minifas_v2": "models/2.7_80x80_MiniFASNetV2.onnx", "minifas_v1se": "models/4_0_0_80x80_MiniFASNetV1SE.onnx",
              "mn3": "models/anti-spoof-mn3.onnx"}
BASE_COLS = {"minifas_v2": "s_minifas_v2", "minifas_v1se": "s_minifas_v1se", "mn3": "s_mn3"}
ALL_MODELS = ("fas_convnext_tiny_s15", "fas_dinov2_s_s25", "minifas_v1se", "minifas_v2", "mn3")
CANDIDATES = {  # kandidat -> model yang di-stack (bobot/bias dipelajari pada dev)
    "convnext_only": ["fas_convnext_tiny_s15"],
    "dinov2_only": ["fas_dinov2_s_s25"],
    "finetuned_ens": ["fas_convnext_tiny_s15", "fas_dinov2_s_s25"],
    "hybrid_ens": ["fas_convnext_tiny_s15", "fas_dinov2_s_s25", "minifas_v1se"],
    "legacy_baseline_calibrated": ["minifas_v2", "minifas_v1se", "mn3"],
}
CAND_ORDER = ("legacy_baseline_raw", "legacy_baseline_calibrated", "convnext_only", "dinov2_only", "finetuned_ens", "hybrid_ens")
LEGACY_W = {"s_minifas_v2": 0.10, "s_minifas_v1se": 0.70, "s_mn3": 0.20}  # persis config.yaml lama
LEGACY_THR = 0.25  # spoof_threshold config.yaml lama


# ------------------------------------------------------------------------------------------------ util
def clean(o):
    """Konversi numpy/NaN -> tipe JSON murni."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if (math.isnan(o) or math.isinf(o)) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    return o


def log(*a):
    print(*a, flush=True)


# ------------------------------------------------------------------------------------------------ FTA
def fta_table(idx: pd.DataFrame) -> dict:
    """FTA dihitung dari SEMUA baris (sebelum filter face == 1)."""
    out = {}
    for split in ("dev", "test"):
        sub = idx[idx.split == split]
        per = {}
        for ds, g in sub.groupby("dataset"):
            tot, ok = len(g), int((g.face == 1).sum())
            per[ds] = {
                "total_rows": tot, "face_ok": ok, "fta_count": tot - ok, "fta_rate": (tot - ok) / tot,
                "fta_live": int(((g.face == 0) & (g.label == 0)).sum()), "n_live": int((g.label == 0).sum()),
                "fta_spoof": int(((g.face == 0) & (g.label == 1)).sum()), "n_spoof": int((g.label == 1).sum()),
            }
        tot, ok = len(sub), int((sub.face == 1).sum())
        per["__all__"] = {"total_rows": tot, "face_ok": ok, "fta_count": tot - ok, "fta_rate": (tot - ok) / tot,
                          "fta_live": int(((sub.face == 0) & (sub.label == 0)).sum()), "n_live": int((sub.label == 0).sum()),
                          "fta_spoof": int(((sub.face == 0) & (sub.label == 1)).sum()), "n_spoof": int((sub.label == 1).sum())}
        out[split] = per
    return out


# ------------------------------------------------------------------------------------------------ skor
def _load_pt(name: str):
    model, ck = load_model(str(REPORTS / "runs" / name / "best.pt"))
    return model, ck


def score_finetuned(df: pd.DataFrame, device: torch.device) -> pd.DataFrame:
    """Logit liveness mentah + logit 6 kelas serangan tiap crop, memakai TimmONNX.prep persis serving."""
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    paths = [str(ROOT / "data/cache/crops" / d / f"{u}.jpg") for d, u in zip(df.dataset, df.uid)]
    out = pd.DataFrame({"dataset": df.dataset.to_numpy(), "uid": df.uid.to_numpy(), "split": df.split.to_numpy()})
    for name, (onnx_path, scale) in FT_MODELS.items():
        model, ck = _load_pt(name)
        a = ck["args"]
        assert abs(a["scale"] - scale) < 1e-9 and a["res"] == 224, (name, a["scale"], a["res"])
        tim = TimmONNX(ROOT / onnx_path, scale=scale, input_size=224, mean=tuple(ck["mean"]), std=tuple(ck["std"]), device="cpu")
        model = model.to(device).eval()

        def prep(i, tim=tim):
            img = cv2.imread(paths[i], cv2.IMREAD_COLOR)
            if img is None:
                raise FileNotFoundError(paths[i])
            return tim.prep(img, CROP_BBOX)

        z = np.zeros(len(df), np.float64)
        att = np.zeros((len(df), len(ATTACK_CLASSES)), np.float64)
        t0 = time.time()
        with ThreadPoolExecutor(12) as ex, torch.no_grad():
            for lo in range(0, len(df), 256):
                hi = min(lo + 256, len(df))
                x = torch.from_numpy(np.stack(list(ex.map(prep, range(lo, hi)))).astype(np.float32)).to(device)
                o = model(x)
                z[lo:hi] = o["live_logit"].float().view(-1).cpu().numpy()
                att[lo:hi] = o["attack_logits"].float().cpu().numpy()
        log(f"  [{name}] {len(df)} crop dalam {time.time() - t0:.0f}s (mean={ck['mean']}, std={ck['std']})")
        out[f"z_{name}"] = z
        for k in range(len(ATTACK_CLASSES)):
            out[f"att_{name}_{k}"] = att[:, k]
        del model
        torch.cuda.empty_cache()
    return out


def load_or_score(df: pd.DataFrame, rescore: bool, device: torch.device) -> pd.DataFrame:
    ck_mtime = max((REPORTS / "runs" / n / "best.pt").stat().st_mtime for n in FT_MODELS)
    onnx_mtime = max((ROOT / p).stat().st_mtime for p, _ in FT_MODELS.values())
    if CACHE_PARQUET.exists() and not rescore and CACHE_PARQUET.stat().st_mtime > max(ck_mtime, onnx_mtime):
        c = pd.read_parquet(CACHE_PARQUET)
        key = set(zip(df.dataset, df.uid))
        if len(c) == len(df) and key == set(zip(c.dataset, c.uid)):
            log(f"Cache skor dipakai: {CACHE_PARQUET}")
            return c
        log("Cache tidak cocok dengan indeks -> hitung ulang")
    log("Menghitung skor fine-tuned (TimmONNX.prep + PyTorch FP32 GPU)...")
    c = score_finetuned(df, device)
    CACHE_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    c.to_parquet(CACHE_PARQUET)
    return c


# ------------------------------------------------------------------------------------------------ paritas
def parity_onnx_vs_torch(df: pd.DataFrame, n: int = 200, seed: int = 0) -> dict:
    """TimmONNX.predict_batch (ORT CPU) vs logit PyTorch GPU hasil skoring, pada n crop acak dev+test."""
    rng = np.random.default_rng(seed)
    sel = rng.choice(len(df), size=n, replace=False)
    res = {}
    for name, (onnx_path, scale) in FT_MODELS.items():
        ck = torch.load(REPORTS / "runs" / name / "best.pt", map_location="cpu", weights_only=False)
        tim = TimmONNX(ROOT / onnx_path, scale=scale, input_size=224, mean=tuple(ck["mean"]), std=tuple(ck["std"]), device="cpu")
        zs, probs = [], []
        for lo in range(0, n, 50):
            batch = []
            for i in sel[lo:lo + 50]:
                r = df.iloc[i]
                img = cv2.imread(str(ROOT / "data/cache/crops" / r.dataset / f"{r.uid}.jpg"), cv2.IMREAD_COLOR)
                batch.append((img, CROP_BBOX))
            z, p = tim.predict_batch(batch)
            zs.append(z)
            probs.append(p)
        z_onnx, p_onnx = np.concatenate(zs), np.concatenate(probs)
        z_torch = df[f"z_{name}"].to_numpy()[sel]
        att_t = df[[f"att_{name}_{k}" for k in range(len(ATTACK_CLASSES))]].to_numpy()[sel]
        e = np.exp(att_t - att_t.max(1, keepdims=True))
        p_torch = e / e.sum(1, keepdims=True)
        d = float(np.abs(z_onnx - z_torch).max())
        res[name] = {"n": int(n), "max_abs_diff_liveness_logit": d, "mean_abs_diff_liveness_logit": float(np.abs(z_onnx - z_torch).mean()),
                     "max_abs_diff_attack_probs": float(np.abs(p_onnx - p_torch).max()), "pass": bool(d < 1e-3)}
        log(f"  paritas ONNX vs PyTorch [{name}]: max|diff| liveness_logit = {d:.3e}  ({'LULUS' if d < 1e-3 else 'GAGAL'})")
        if d >= 1e-3:
            raise SystemExit(f"Paritas ONNX vs PyTorch GAGAL untuk {name}: {d:.3e} >= 1e-3")
    return res


def parity_full_vs_crop(idx_test: pd.DataFrame, scored: pd.DataFrame, n_total: int = 50, seed: int = 0) -> dict:
    """Citra mentah -> FaceDetector -> TimmONNX.spoof_prob(full_img, bbox)  vs  skor crop 336 px ter-cache."""
    rng = np.random.default_rng(seed)
    key = scored.set_index(["dataset", "uid"])
    pick = []
    for ds, k in (("casia", 17), ("secondlife", 17), ("lcc", 16)):
        c = idx_test[(idx_test.dataset == ds) & (idx_test.media == "image") & (idx_test.face == 1)]
        c = c[c.src.map(lambda p: Path(p).exists())]
        pick.append(c.iloc[rng.choice(len(c), size=min(k, len(c)), replace=False)])
    pick = pd.concat(pick)
    det = FaceDetector()
    out = {}
    for name, (onnx_path, scale) in FT_MODELS.items():
        ck = torch.load(REPORTS / "runs" / name / "best.pt", map_location="cpu", weights_only=False)
        tim = TimmONNX(ROOT / onnx_path, scale=scale, input_size=224, mean=tuple(ck["mean"]), std=tuple(ck["std"]), device="cpu")
        p_full, p_crop, z_full, z_crop, bb_diff, skipped = [], [], [], [], [], 0
        for _, r in pick.iterrows():
            img = cv2.imread(r.src, cv2.IMREAD_COLOR)
            faces = det.detect(img) if img is not None else []
            if not faces:
                skipped += 1
                continue
            f = faces[0]
            zf = tim.spoof_logit(img, f.bbox)
            p_full.append(float(sigmoid(zf)))
            z_full.append(zf)
            zc = float(key.loc[(r.dataset, r.uid), f"z_{name}"])
            p_crop.append(float(sigmoid(zc)))
            z_crop.append(zc)
            bb_diff.append(float(np.abs(np.array(f.bbox) - np.array([r.bx, r.by, r.bw, r.bh])).max()))
        pf, pc, zf_, zc_ = map(np.array, (p_full, p_crop, z_full, z_crop))
        out[name] = {
            "n_images": int(len(pf)), "n_skipped_no_face": int(skipped),
            "mean_abs_prob_diff": float(np.abs(pf - pc).mean()), "max_abs_prob_diff": float(np.abs(pf - pc).max()),
            "mean_abs_logit_diff": float(np.abs(zf_ - zc_).mean()),
            "corr_prob_pearson": float(np.corrcoef(pf, pc)[0, 1]), "corr_logit_pearson": float(np.corrcoef(zf_, zc_)[0, 1]),
            "max_bbox_abs_diff_px_vs_index": float(max(bb_diff)) if bb_diff else None,
            "datasets": pick.dataset.value_counts().to_dict(),
        }
        log(f"  paritas citra-penuh vs crop-cache [{name}]: n={len(pf)} mean|dp|={out[name]['mean_abs_prob_diff']:.4f} "
            f"corr(prob)={out[name]['corr_prob_pearson']:.4f} corr(logit)={out[name]['corr_logit_pearson']:.4f}")
    return out


# ------------------------------------------------------------------------------------------------ bobot & kurva berbobot
def balanced_weights(grp: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Tiap grup dev 1/5 massa; di dalam grup live dan spoof masing-masing 1/10. Dinormalkan ke jumlah = 1."""
    w = np.zeros(len(y), np.float64)
    for g in DEV_GROUPS:
        for c in (0, 1):
            m = (grp == g) & (y == c)
            assert m.any(), f"grup {g} kelas {c} kosong"
            w[m] = 0.1 / m.sum()
    assert abs(w.sum() - 1.0) < 1e-9
    return w


def weighted_curve(y, s, w):
    """Ambang kandidat (titik tengah skor unik) + APCER/BPCER berbobot. Semantik sama dengan metrics.roc_points."""
    order = np.argsort(s, kind="mergesort")
    s_, y_, w_ = s[order], y[order], w[order]
    u, start = np.unique(s_, return_index=True)
    thr = np.concatenate([[u[0] - 1e-6], (u[:-1] + u[1:]) / 2, [u[-1] + 1e-6]])
    ca = np.concatenate([[0.0], np.cumsum(np.where(y_ == 1, w_, 0.0))])
    cb = np.concatenate([[0.0], np.cumsum(np.where(y_ == 0, w_, 0.0))])
    before = np.concatenate([[0], start[1:], [len(s_)]])
    return thr, ca[before] / ca[-1], 1.0 - cb[before] / cb[-1]


def wapcer_bpcer(y, s, w, thr):
    att, bon = y == 1, y == 0
    return float(w[att & (s < thr)].sum() / w[att].sum()), float(w[bon & (s >= thr)].sum() / w[bon].sum())


def dev_operating_points(y, s, w, margin: float = 0.08) -> dict:
    """strict_security: APCER<=5% (ambang RENDAH = ketat); balanced: EER; ekyc_convenience: BPCER<=5% (ambang TINGGI).

    Semua dari dev berbobot-seimbang. Bila EER dev < 5%, ambang APCER<=5% / BPCER<=5% mentah bisa melewati ambang EER
    (polaritas terbalik); ambang kemudian dijepit sehingga strict <= balanced <= ekyc. `raw_threshold` menyimpan nilai asli."""
    thr, A, B = weighted_curve(y, s, w)
    d = np.abs(A - B)
    cand = np.where(d <= d.min() + 1e-12)[0]
    i = cand[len(cand) // 2]
    t_eer, eer = float(thr[i]), float((A[i] + B[i]) / 2)
    t_s5 = float(thr[np.where(A <= 0.05)[0][-1]])
    t_s1 = float(thr[np.where(A <= 0.01)[0][-1]])
    t_e5 = float(thr[np.where(B <= 0.05)[0][0]])
    t_s = min(t_s5, t_eer)
    t_s1c = min(t_s1, t_s)
    t_e = max(t_e5, t_eer)

    def pack(t, raw, target):
        a, b = wapcer_bpcer(y, s, w, t)
        m = float(min(margin, t, 1.0 - t))
        return {"spoof_threshold": float(t), "uncertain_margin": m, "dev_apcer": a, "dev_bpcer": b, "dev_acer": (a + b) / 2,
                "raw_threshold": float(raw), "clamped_to_eer": bool(abs(raw - t) > 1e-12), "target": target}

    ops = {"strict_security": pack(t_s, t_s5, "APCER<=5% (dev berbobot)"),
           "balanced": pack(t_eer, t_eer, "EER (dev berbobot)"),
           "ekyc_convenience": pack(t_e, t_e5, "BPCER<=5% (dev berbobot)"),
           "very_strict_apcer1": pack(t_s1c, t_s1, "APCER<=1% (dev berbobot; tambahan)")}
    ops["balanced"]["dev_eer"] = eer
    assert ops["strict_security"]["spoof_threshold"] <= ops["balanced"]["spoof_threshold"] <= ops["ekyc_convenience"]["spoof_threshold"], \
        "polaritas ambang terbalik"
    return ops


# ------------------------------------------------------------------------------------------------ kalibrasi
def fit_platt(z, y, w, c: float = 1e6) -> dict:
    """p = sigmoid(a*z + b), a>0 -> temperature = 1/a, bias = b (cal_logit = z/T + bias). Regularisasi diabaikan (C besar)."""
    lr = LogisticRegression(C=c, solver="lbfgs", max_iter=10000)
    lr.fit(z.reshape(-1, 1), y, sample_weight=w)
    a, b = float(lr.coef_[0, 0]), float(lr.intercept_[0])
    if a <= 0:
        raise RuntimeError(f"koefisien Platt tidak positif: a={a}")
    return {"a": a, "b": b, "temperature": 1.0 / a, "bias": b}


def fit_stacker(X, y, w, C: float = 0.5) -> dict:
    """L2-LogisticRegression(C) pada logit terkalibrasi; bila ada koefisien negatif -> refit L-BFGS-B dengan batas w>=0."""
    lr = LogisticRegression(C=C, solver="lbfgs", max_iter=10000)
    lr.fit(X, y, sample_weight=w)
    coef, bias = lr.coef_[0].copy(), float(lr.intercept_[0])
    method = "sklearn_lbfgs"
    if (coef < 0).any():
        k = X.shape[1]

        def obj(p):
            z = X @ p[:k] + p[k]
            ll = np.logaddexp(0, z) - y * z
            g = (1 / (1 + np.exp(-z)) - y) * w * C
            return 0.5 * (p[:k] ** 2).sum() + C * (w * ll).sum(), np.concatenate([X.T @ g + p[:k], [g.sum()]])

        r = minimize(obj, np.concatenate([np.clip(coef, 0, None), [bias]]), jac=True, method="L-BFGS-B",
                     bounds=[(0, None)] * k + [(None, None)])
        coef, bias, method = r.x[:k], float(r.x[k]), "bounded_lbfgsb_nonneg"
    return {"weights": [float(v) for v in coef], "stacking_bias": bias, "method": method, "nonneg": bool((coef >= 0).all()), "sk": lr}


def logit_stack(cal: dict[str, np.ndarray], models: list[str], weights, bias) -> np.ndarray:
    z = sum(w * cal[m] for m, w in zip(models, weights)) + bias
    return np.asarray(sigmoid(z), np.float64)


def verify_pipeline_formula(cal, models, weights, bias, sk, n: int = 1500, seed: int = 0) -> float:
    """Hitung lewat FASPipeline._ensemble (kode serving asli) dan bandingkan dengan LogisticRegression.predict_proba."""
    rng = np.random.default_rng(seed)
    ix = rng.choice(len(cal[models[0]]), size=min(n, len(cal[models[0]])), replace=False)
    fake = SimpleNamespace(settings=SimpleNamespace(ensemble=SimpleNamespace(strategy="logit_stacking", stacking_bias=bias)),
                           _weights=dict(zip(models, weights)))
    got = []
    for i in ix:
        logits = {m: float(cal[m][i]) for m in models}
        scores = {m: float(sigmoid(v)) for m, v in logits.items()}
        got.append(FASPipeline._ensemble(fake, scores, logits))
    ref = sk.predict_proba(np.stack([cal[m][ix] for m in models], 1))[:, 1]
    return float(np.abs(np.array(got) - ref).max())


# ------------------------------------------------------------------------------------------------ video & metrik
class VidIndex:
    """Indeks baris -> video; pooling dilakukan pada probabilitas per-frame (sama seperti FASPipeline.check_frames)."""

    def __init__(self, d: pd.DataFrame):
        g = d.groupby("vid", sort=True).indices
        self.vids = list(g.keys())
        self.ix = [np.asarray(g[v]) for v in self.vids]
        first = np.array([a[0] for a in self.ix])
        lab = d.label.to_numpy()
        assert all(len(np.unique(lab[a])) == 1 for a in self.ix), "label tidak konsisten dalam satu video"
        self.n = np.array([len(a) for a in self.ix])  # jumlah frame (face==1) per vid
        self.y = lab[first].astype(int)
        self.attack = d.attack.to_numpy()[first]
        self.dataset = d.dataset.to_numpy()[first]
        self.grp = d.grp.to_numpy()[first]

    def pool(self, s: np.ndarray, how: str) -> np.ndarray:
        out = np.full(len(self.ix), np.nan)
        for j, a in enumerate(self.ix):
            v = s[a]
            v = v[~np.isnan(v)]
            if v.size:
                out[j] = _pool(v, how)
        return out

    def frames_per_vid(self) -> dict:
        """Ringkasan jumlah frame per `vid` untuk tiap dataset: n_vids, n_frames, min/median/max, n_vids dengan >=2 frame."""
        out = {}
        for d in sorted(set(self.dataset)):
            n = self.n[self.dataset == d]
            out[d] = {"n_vids": int(len(n)), "n_frames": int(n.sum()), "min": int(n.min()), "median": float(np.median(n)), "mean": float(n.mean()),
                      "max": int(n.max()), "n_vids_ge2": int((n >= 2).sum()), "n_vids_1frame": int((n == 1).sum())}
        return out


def make_levels(d: pd.DataFrame, vi: VidIndex, s: np.ndarray) -> dict:
    lv = {"frame": dict(y=d.label.to_numpy().astype(int), s=s, attack=d.attack.to_numpy(), dataset=d.dataset.to_numpy(), grp=d.grp.to_numpy())}
    for lvl, how in (("video_mean", "mean"), ("video_trimmed_mean", "trimmed_mean")):
        lv[lvl] = dict(y=vi.y, s=vi.pool(s, how), attack=vi.attack, dataset=vi.dataset, grp=vi.grp, nframes=vi.n)
    return lv


def eval_block(y, s, attack, ops: dict, test_eer_thr: float | None) -> dict:
    y, s, attack = np.asarray(y, int), np.asarray(s, float), np.asarray(attack)
    ok = ~np.isnan(s)
    y, s, attack = y[ok], s[ok], attack[ok]
    nb, na = int((y == 0).sum()), int((y == 1).sum())
    out = {"n": int(len(y)), "n_bonafide": nb, "n_attack": na, "n_dropped_nan": int((~ok).sum())}
    if nb and na:
        e, t = M.eer(y, s)
        out.update(auc=M.auc(y, s), eer=e, eer_threshold=t, bpcer_at_apcer5=M.bpcer_at_apcer(y, s, 0.05)[0],
                   bpcer_at_apcer1=M.bpcer_at_apcer(y, s, 0.01)[0])
    thrs = dict(ops)
    if test_eer_thr is not None:
        thrs["test_eer"] = test_eer_thr
    at = {}
    for name, thr in thrs.items():
        a, b = M.apcer_bpcer(y, s, thr) if len(y) else (float("nan"), float("nan"))
        ka, kb = int((s[y == 1] < thr).sum()), int((s[y == 0] >= thr).sum())
        d = {"thr": float(thr), "apcer": a, "bpcer": b, "acer": (a + b) / 2 if (nb and na) else None,
             "apcer_k": ka, "apcer_n": na, "apcer_ci95": M.wilson(ka, na), "bpcer_k": kb, "bpcer_n": nb, "bpcer_ci95": M.wilson(kb, nb)}
        pa = {}
        for t in ATTACK_TYPES:
            m = (y == 1) & (attack == t)
            if m.any():
                k, n = int((s[m] < thr).sum()), int(m.sum())
                pa[t] = {"n": n, "k": k, "apcer": k / n, "ci95": M.wilson(k, n)}
        d["per_attack"] = pa
        at[name] = d
    out["at"] = at
    return out


def dev_group_report(lv: dict) -> dict:
    """Per grup dev: AUC/EER/BPCER@APCER5 (tidak berbobot di dalam grup; sama dengan train.dev_report) + sel = rata-rata EER."""
    rep = {}
    for g in DEV_GROUPS:
        m = lv["grp"] == g
        y, s = lv["y"][m], lv["s"][m]
        ok = ~np.isnan(s)
        y, s = y[ok], s[ok]
        rep[g] = {"n": int(len(y)), "auc": M.auc(y, s), "eer": M.eer(y, s)[0], "bpcer_at_apcer5": M.bpcer_at_apcer(y, s, 0.05)[0]}
    rep["sel_eer"] = float(np.mean([rep[g]["eer"] for g in DEV_GROUPS]))
    rep["sel_bpcer_at_apcer5"] = float(np.mean([rep[g]["bpcer_at_apcer5"] for g in DEV_GROUPS]))
    rep["sel_auc"] = float(np.mean([rep[g]["auc"] for g in DEV_GROUPS]))
    return rep


def _slice_report(y, s, attack, ds, ops_thr: dict, fta_test: dict) -> dict:
    """overall / seen / unseen_* / per_dataset untuk satu irisan data (ambang beku dari dev; ambang test_eer dihitung pada irisan ini)."""
    ok = ~np.isnan(s)
    t_eer = M.eer(y[ok], s[ok])[1] if len(np.unique(y[ok])) == 2 else None
    res = {"overall": eval_block(y, s, attack, ops_thr, t_eer)}
    for nm, members in (("seen", SEEN), ("unseen_all", UNSEEN_ALL), ("unseen_no_nuaa", UNSEEN_NO_NUAA)):
        m = np.isin(ds, members)
        res[nm] = eval_block(y[m], s[m], attack[m], ops_thr, t_eer)
    per = {}
    for d in sorted(set(ds)):
        m = ds == d
        b = eval_block(y[m], s[m], attack[m], ops_thr, t_eer)
        b["fta"] = fta_test.get(d)
        per[d] = b
    res["per_dataset"] = per
    return res


def eval_test(lv: dict, ops: dict, fta_test: dict) -> dict:
    """Satu level (frame/video) pada test dengan ambang beku dari dev.

    Pada level video juga ada `true_video_only_test`: hanya `vid` dengan >= 2 frame (video sungguhan),
    sehingga dataset 1-frame/`vid` (celeba, secondlife, selfie tunggal) tidak ikut dan tidak menggelembungkan metrik 'video'.
    """
    y, s, attack, ds = lv["y"], lv["s"], lv["attack"], lv["dataset"]
    ops_thr = {k: ops[k]["spoof_threshold"] for k in (*OPS, "very_strict_apcer1")}
    if "legacy_config_thr" in ops:
        ops_thr["legacy_config_thr"] = ops["legacy_config_thr"]["spoof_threshold"]
    res = _slice_report(y, s, attack, ds, ops_thr, fta_test)
    if "nframes" in lv:
        m = lv["nframes"] >= 2
        res["true_video_only_test"] = _slice_report(y[m], s[m], attack[m], ds[m], ops_thr, fta_test)
        res["true_video_only_test"]["n_vids_total"] = int(len(y))
        res["true_video_only_test"]["n_vids_ge2"] = int(m.sum())
    return res


def attack_classification(scored_test: pd.DataFrame, meta_test: pd.DataFrame) -> dict:
    out = {}
    cls_idx = {c: i for i, c in enumerate(ATTACK_CLASSES)}
    m = ((meta_test.label == 1) & meta_test.attack.isin(CLS_ATTACKS)).to_numpy()
    true = meta_test.attack[m].map(cls_idx).to_numpy()
    for name in FT_MODELS:
        att = scored_test[[f"att_{name}_{k}" for k in range(len(ATTACK_CLASSES))]].to_numpy()[m]
        pred = att.argmax(1)
        conf = np.zeros((len(CLS_ATTACKS), len(ATTACK_CLASSES)), int)
        for t, p in zip(true, pred):
            conf[t - 1, p] += 1
        out[name] = {
            "n": int(m.sum()), "accuracy_6class_argmax": float((pred == true).mean()),
            "binary_attack_vs_live_recall": float((pred != 0).mean()),
            "per_class": {c: {"n": int((true == cls_idx[c]).sum()), "recall": float((pred[true == cls_idx[c]] == cls_idx[c]).mean())}
                          for c in CLS_ATTACKS},
            "confusion_rows_true_cols_pred": {"true_order": list(CLS_ATTACKS), "pred_order": ATTACK_CLASSES, "matrix": conf.tolist()},
            "note": "kelas 'spoof' (CelebA) dan 'replay_print' (LCC) tidak punya label jenis -> dikeluarkan dari akurasi",
        }
    return out


# ------------------------------------------------------------------------------------------------ laporan
def pct(x, d=2):
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.{d}f}%"


def f4(x):
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.4f}"


def ci(c):
    return "—" if c is None or c[0] is None or math.isnan(c[0]) else f"[{100 * c[0]:.1f}–{100 * c[1]:.1f}]"


def rate_ci(d, key):
    if d is None or d.get(key) is None or (isinstance(d[key], float) and math.isnan(d[key])):
        return "—"
    return f"{pct(d[key], 1)} {ci(d[key + '_ci95'])}"


def build_report(R: dict, cal: dict, fta: dict, winner: str, parity: dict, attcls: dict, base_nan: dict, ranking: list, fpv: dict) -> str:
    T = lambda c, lvl: R[c]["test"][lvl]  # noqa: E731
    W, L = winner, "legacy_baseline_raw"
    ln: list[str] = []
    a = ln.append

    def row(cells):
        return "| " + " | ".join(str(c) for c in cells) + " |"

    def table(head, rows):
        a(row(head))
        a("|" + "|".join([":---"] + [":---:"] * (len(head) - 1)) + "|")
        for r in rows:
            a(row(r))
        a("")

    ov = lambda c, lvl, k: T(c, lvl)["overall"].get(k)  # noqa: E731
    a("# Laporan Optimasi FAS: Baseline Lama vs Model Fine-Tuned + Kalibrasi Logit")
    a("")
    a(f"*Dibuat otomatis oleh `scripts/calibrate_ensemble.py` pada {datetime.now():%Y-%m-%d %H:%M}. "
      "Seluruh kalibrasi, bobot stacking, pemilihan kandidat, dan ambang operasi diturunkan **hanya dari dev**; "
      "test dievaluasi satu kali dengan parameter beku.*")
    a("")
    a("## 1. Ringkasan")
    a("")
    d_auc, d_eer = ov(W, "frame", "auc") - ov(L, "frame", "auc"), ov(W, "frame", "eer") - ov(L, "frame", "eer")
    v_auc, v_eer = ov(W, "video_trimmed_mean", "auc") - ov(L, "video_trimmed_mean", "auc"), ov(W, "video_trimmed_mean", "eer") - ov(L, "video_trimmed_mean", "eer")
    un_w, un_l = T(W, "frame")["unseen_no_nuaa"], T(L, "frame")["unseen_no_nuaa"]
    ua_w, ua_l = T(W, "frame")["unseen_all"], T(L, "frame")["unseen_all"]
    a(f"- **Pemenang (dipilih dari dev)**: `{W}` (rata-rata EER video dev 5 grup = {pct(R[W]['dev']['groups']['video_mean']['sel_eer'])}).")
    a(f"- **Test keseluruhan, frame**: AUC {f4(ov(L, 'frame', 'auc'))} → **{f4(ov(W, 'frame', 'auc'))}** ({d_auc:+.4f}); "
      f"EER {pct(ov(L, 'frame', 'eer'))} → **{pct(ov(W, 'frame', 'eer'))}** ({100 * d_eer:+.2f} poin).")
    a(f"- **Test keseluruhan, video (trimmed-mean)**: AUC {f4(ov(L, 'video_trimmed_mean', 'auc'))} → **{f4(ov(W, 'video_trimmed_mean', 'auc'))}**; "
      f"EER {pct(ov(L, 'video_trimmed_mean', 'eer'))} → **{pct(ov(W, 'video_trimmed_mean', 'eer'))}** ({100 * v_eer:+.2f} poin).")
    a(f"- **Domain tak terlihat tanpa NUAA** (`uq_webcam`+`uq_ondevice`, frame): AUC {f4(un_l.get('auc'))} / EER {pct(un_l.get('eer'))} "
      f"→ **{f4(un_w.get('auc'))} / {pct(un_w.get('eer'))}**. Angka laporan lama untuk set yang sama: 0.6590 / 42.40%.")
    a(f"- **Domain tak terlihat semua** (+`nuaa`, frame): AUC {f4(ua_l.get('auc'))} / EER {pct(ua_l.get('eer'))} "
      f"→ **{f4(ua_w.get('auc'))} / {pct(ua_w.get('eer'))}**.")
    ub = T(W, "frame")["unseen_no_nuaa"]["at"]["balanced"]
    a(f"- **Peringatan domain tak terlihat**: pada ambang `balanced` beku dari dev, `{W}` menolak pengguna asli (BPCER) sebesar {pct(ub['bpcer'], 1)} "
      f"{ci(ub['bpcer_ci95'])} pada `uq_webcam`+`uq_ondevice` (APCER {pct(ub['apcer'], 1)}). Perbaikan EER/AUC di sana nyata tetapi **belum cukup untuk dipakai tanpa adaptasi domain**; "
      "ambang dev tidak transferabel ke domain ini.")
    best_ov = min(CAND_ORDER, key=lambda c: ov(c, "frame", "eer"))
    best_un = min(CAND_ORDER, key=lambda c: T(c, "frame")["unseen_no_nuaa"].get("eer", 1.0))
    if best_ov != W or best_un != W:
        a(f"- Informasi pasca-hoc (TIDAK dipakai untuk seleksi): kandidat dengan EER test frame terendah adalah `{best_ov}` ({pct(ov(best_ov, 'frame', 'eer'))}) dan "
          f"dengan EER unseen-tanpa-NUAA terendah `{best_un}` ({pct(T(best_un, 'frame')['unseen_no_nuaa'].get('eer'))}); pemenang dev `{W}` bukan yang terbaik di semua metrik test. "
          "Selisih antar kandidat fine-tuned kecil dibanding selisihnya terhadap baseline lama.")
    a("- Catatan kejujuran: dev dipakai untuk melatih/memilih checkpoint (model fine-tuned), mem-fit kalibrasi, dan memilih kandidat, sehingga EER dev **optimistis**. "
      "Hanya angka test yang boleh dibaca sebagai estimasi generalisasi.")
    a("")
    a("## 2. Seleksi kandidat (hanya dev)")
    a("")
    a("Peringkat berdasarkan rata-rata EER video (mean-pooling) di 5 grup dev; tie-break: rata-rata BPCER@APCER=5% lalu AUC.")
    a("")
    table(["Peringkat", "Kandidat", "Rata-rata EER dev", "Rata-rata BPCER@APCER5 dev", "Rata-rata AUC dev"],
          [[i + 1, f"`{c}`" + (" ← **dipilih**" if c == W else ""), pct(e), pct(b), f4(au)] for i, (c, e, b, au) in enumerate(ranking)])
    a("Bobot hasil fit (dev, berbobot seimbang-grup):")
    a("")
    table(["Model", "Temperature (T)", "Bias", "Catatan"],
          [[f"`{m}`", f"{v['temperature']:.4f}", f"{v['bias']:+.4f}", "cal_logit = logit_mentah / T + bias"] for m, v in cal["models"].items()])
    table(["Kandidat", "Model", "Bobot stacking", "Bias stacking"],
          [[f"`{c}`", ", ".join(v["models"]), ", ".join(f"{w:.3f}" for w in v["weights"]), f"{v['stacking_bias']:+.3f}"]
           for c, v in cal["candidates"].items() if c != "legacy_baseline_raw"] +
          [["`legacy_baseline_raw`", "s_minifas_v2, s_minifas_v1se, s_mn3", "0.10, 0.70, 0.20 (ruang probabilitas)", "—"]])

    a("## 3. Perbandingan Test Keseluruhan (semua kandidat)")
    a("")
    for lvl, ttl in (("frame", "Tingkat frame"), ("video_mean", "Tingkat video — mean pooling"), ("video_trimmed_mean", "Tingkat video — trimmed-mean pooling (default pipeline)")):
        a(f"**{ttl}**")
        a("")
        table(["Kandidat", "AUC", "EER", "BPCER@APCER5%", "BPCER@APCER1%", "n (bona fide/serangan)"],
              [[f"`{c}`" + (" ★" if c == W else ""), f4(ov(c, lvl, "auc")), pct(ov(c, lvl, "eer")), pct(ov(c, lvl, "bpcer_at_apcer5")),
                pct(ov(c, lvl, "bpcer_at_apcer1")), f"{T(c, lvl)['overall']['n_bonafide']}/{T(c, lvl)['overall']['n_attack']}"] for c in CAND_ORDER])

    a("**Tingkat video sungguhan — hanya `vid` dengan >= 2 frame (`true_video_only_test`), trimmed-mean pooling**")
    a("")
    tv = lambda c, k: T(c, "video_trimmed_mean")["true_video_only_test"]["overall"].get(k)  # noqa: E731
    table(["Kandidat", "AUC", "EER", "BPCER@APCER5%", "BPCER@APCER1%", "n vid (bona fide/serangan)"],
          [[f"`{c}`" + (" ★" if c == W else ""), f4(tv(c, "auc")), pct(tv(c, "eer")), pct(tv(c, "bpcer_at_apcer5")), pct(tv(c, "bpcer_at_apcer1")),
            f"{tv(c, 'n_bonafide')}/{tv(c, 'n_attack')}"] for c in CAND_ORDER])
    t0 = T(W, "video_trimmed_mean")["true_video_only_test"]
    a(f"Hanya {t0['n_vids_ge2']} dari {t0['n_vids_total']} `vid` test punya >= 2 frame; sisanya (celeba, secondlife, dan selfie 1-frame di dataset campuran) "
      "dikeluarkan karena pooling tidak bermakna untuk 1 frame. Lihat §7 untuk rincian frame per `vid`.")
    a("")

    a("## 4. Lintas Domain (frame dan video trimmed-mean)")
    a("")
    for lvl in ("frame", "video_trimmed_mean"):
        a(f"**Tingkat {'frame' if lvl == 'frame' else 'video (trimmed-mean)'}**")
        a("")
        rows = []
        for c in CAND_ORDER:
            r = [f"`{c}`" + (" ★" if c == W else "")]
            for dm in ("seen", "unseen_no_nuaa", "unseen_all"):
                b = T(c, lvl)[dm]
                r += [f4(b.get("auc")), pct(b.get("eer"))]
            rows.append(r)
        table(["Kandidat", "Seen AUC", "Seen EER", "Unseen tanpa NUAA AUC", "Unseen tanpa NUAA EER", "Unseen semua AUC", "Unseen semua EER"], rows)
    a("`seen` = celeba, casia, lcc, secondlife, uq_pair, udp, axon_cut, uq_display, axon_fas. "
      "`unseen_no_nuaa` = uq_webcam + uq_ondevice (dapat dibandingkan dengan laporan lama). `unseen_all` menambah nuaa.")
    a("")

    a("## 5. Per Dataset Test — Baseline Lama vs Pemenang (ambang `balanced` beku dari dev, tingkat frame)")
    a("")
    rows = []
    for d in sorted(T(W, "frame")["per_dataset"]):
        bl, bw = T(L, "frame")["per_dataset"][d], T(W, "frame")["per_dataset"][d]
        fa = bw["fta"]
        rows.append([d, f"{bw['n_bonafide']}/{bw['n_attack']}", f4(bl.get("auc")), f4(bw.get("auc")), pct(bl.get("eer")), pct(bw.get("eer")),
                     pct(bw.get("bpcer_at_apcer5")), rate_ci(bw["at"]["balanced"], "apcer"), rate_ci(bw["at"]["balanced"], "bpcer"),
                     pct(fa["fta_rate"]) if fa else "—"])
    table(["Dataset", "n (BF/atk)", "AUC lama", "AUC baru", "EER lama", "EER baru", "BPCER@APCER5 baru",
           "APCER baru @balanced (CI95)", "BPCER baru @balanced (CI95)", "FTA"], rows)
    a("Dataset satu-kelas (mis. `axon_cut`, `uq_display`: hanya serangan) tidak punya AUC/EER; hanya APCER yang bermakna. "
      "Nilai Wilson CI lebar untuk n kecil — jangan membaca selisih kecil pada dataset kecil sebagai perbaikan nyata.")
    a("")

    a("## 6. Per Jenis Serangan (APCER, tingkat frame) — Test")
    a("")
    for tag, key in (("ambang `balanced` beku dari dev (masing-masing kandidat memakai ambangnya sendiri)", "balanced"),
                     ("ambang EER test keseluruhan (sebanding dengan `baseline_results.md` lama)", "test_eer")):
        a(f"**APCER pada {tag}**")
        a("")
        rows = []
        for t in ATTACK_TYPES:
            bl = T(L, "frame")["overall"]["at"][key]["per_attack"].get(t)
            bw = T(W, "frame")["overall"]["at"][key]["per_attack"].get(t)
            if not bl:
                continue
            rows.append([t, bl["n"], f"{pct(bl['apcer'], 1)} {ci(bl['ci95'])}", f"{pct(bw['apcer'], 1)} {ci(bw['ci95'])}"])
        table(["Jenis serangan", "n", "Baseline lama", f"`{W}` baru"], rows)
    a("**Fokus serangan sulit (tingkat video trimmed-mean, ambang `balanced` beku)**")
    a("")
    rows = []
    for t in ("paper_mask", "mask3d", "print_cut", "print", "replay"):
        bl = T(L, "video_trimmed_mean")["overall"]["at"]["balanced"]["per_attack"].get(t)
        bw = T(W, "video_trimmed_mean")["overall"]["at"]["balanced"]["per_attack"].get(t)
        if bl and bw:
            rows.append([t, bl["n"], f"{pct(bl['apcer'], 1)} {ci(bl['ci95'])}", f"{pct(bw['apcer'], 1)} {ci(bw['ci95'])}"])
    table(["Jenis serangan", "n video", "Baseline lama", f"`{W}` baru"], rows)

    a("## 7. Agregasi Video vs Frame")
    a("")
    a("Level `video_*` = pooling per-frame **per `vid`** (kunci pengelompokan di indeks data), bukan selalu video sungguhan. "
      "Jumlah frame (dengan wajah terdeteksi) per `vid` pada split test:")
    a("")
    ft = fpv["test"]
    table(["Dataset", "n vid", "n frame", "frame/vid min", "median", "rata-rata", "maks", "vid dgn >= 2 frame", "vid 1-frame"],
          [[d, v["n_vids"], v["n_frames"], v["min"], f"{v['median']:g}", f"{v['mean']:.1f}", v["max"], v["n_vids_ge2"], v["n_vids_1frame"]] for d, v in ft.items()])
    single = [d for d, v in ft.items() if v["max"] == 1]
    multi = [d for d, v in ft.items() if v["min"] >= 2]
    mixed = [d for d, v in ft.items() if v["min"] == 1 and v["max"] >= 2]
    a(f"- **Tepat 1 frame per `vid`** (level video = level frame): {', '.join(f'`{d}`' for d in single) or '—'}.")
    a(f"- **Selalu >= 2 frame per `vid`** (urutan frame / sesi): {', '.join(f'`{d}` (median {ft[d]['median']:g})' for d in multi) or '—'}.")
    a(f"- **Campuran** (sebagian video multi-frame, sebagian selfie 1-frame): {', '.join(f'`{d}` ({ft[d]['n_vids_ge2']} vid >= 2 frame, {ft[d]['n_vids_1frame']} vid 1-frame)' for d in mixed) or '—'}.")
    a("")
    a("Karena itu pooling video memengaruhi juga `casia`, `lcc`, `nuaa`, dan sebagian `uq_pair`/`udp`/`axon_fas`, bukan hanya dataset video murni; "
      "sebaliknya `celeba` dan `secondlife` (1 frame/`vid`) tidak berubah oleh pooling. "
      "Metrik `video_*` di atas = *pooled `vid`-level* (campuran); metrik video sungguhan ada pada blok `true_video_only_test` (hanya `vid` >= 2 frame) di bawah.")
    a("")
    rows = []
    for c in (L, W):
        for lvl in LEVELS:
            rows.append([f"`{c}`", lvl, f4(ov(c, lvl, "auc")), pct(ov(c, lvl, "eer")), pct(ov(c, lvl, "bpcer_at_apcer5")),
                         f4(T(c, lvl)["unseen_no_nuaa"].get("auc")), pct(T(c, lvl)["unseen_no_nuaa"].get("eer"))])
    table(["Kandidat", "Level", "AUC test", "EER test", "BPCER@APCER5", "AUC unseen tanpa NUAA", "EER unseen tanpa NUAA"], rows)
    a("**`true_video_only_test` — hanya `vid` dengan >= 2 frame (video sungguhan), test, ambang beku dari dev:**")
    a("")
    rows = []
    for c in (L, W):
        for lvl in ("video_mean", "video_trimmed_mean"):
            b = T(c, lvl)["true_video_only_test"]
            o, u = b["overall"], b["unseen_no_nuaa"]
            rows.append([f"`{c}`", lvl, f"{o['n_bonafide']}/{o['n_attack']}", f4(o.get("auc")), pct(o.get("eer")), pct(o.get("bpcer_at_apcer5")),
                         f4(u.get("auc")), pct(u.get("eer"))])
    table(["Kandidat", "Level", "n vid (BF/atk)", "AUC test", "EER test", "BPCER@APCER5", "AUC unseen tanpa NUAA", "EER unseen tanpa NUAA"], rows)
    tb = T(W, "video_trimmed_mean")["true_video_only_test"]["overall"]["at"]["balanced"]
    a(f"`{W}` pada ambang video `balanced` ({tb['thr']:.4f}), hanya video sungguhan: APCER {pct(tb['apcer'], 1)} {ci(tb['apcer_ci95'])}, "
      f"BPCER {pct(tb['bpcer'], 1)} {ci(tb['bpcer_ci95'])}.")
    a("")

    a("## 8. Titik Operasi (diturunkan dari dev berbobot seimbang-grup; polaritas benar)")
    a("")
    a("`skor >= ambang` ⇒ spoof. **Ambang lebih RENDAH = lebih ketat anti-spoof** (APCER turun, BPCER naik); ambang lebih TINGGI = lebih nyaman bagi pengguna asli. "
      "Syarat polaritas: `strict_security <= balanced <= ekyc_convenience`.")
    a("")
    for lvl in ("frame", "video_trimmed_mean"):
        a(f"**Pemenang `{W}` — level {lvl}**")
        a("")
        ops = R[W]["dev"]["operating_points"][lvl]
        rows = []
        for o in (*OPS, "very_strict_apcer1"):
            tt = T(W, lvl)["overall"]["at"][o]
            ut = T(W, lvl)["unseen_no_nuaa"]["at"][o]
            rows.append([o, f"{ops[o]['spoof_threshold']:.4f}", f"±{ops[o]['uncertain_margin']:.3f}", pct(ops[o]["dev_apcer"], 1), pct(ops[o]["dev_bpcer"], 1),
                         pct(tt["apcer"], 1), pct(tt["bpcer"], 1), pct(tt["acer"], 1), pct(ut["apcer"], 1), pct(ut["bpcer"], 1)])
        table(["Mode", "Ambang spoof", "Margin ragu", "APCER dev", "BPCER dev", "APCER test", "BPCER test", "ACER test",
               "APCER unseen*", "BPCER unseen*"], rows)
    a("**Penerapan di `config.yaml`**: titik operasi level `frame` → `ensemble.operating_points` (dipakai `check()` / endpoint gambar tunggal); "
      "titik operasi level `video_trimmed_mean` → `ensemble.video_operating_points` (dipakai `check_frames()` / `check_video_bytes()` / endpoint video dan frames). "
      "Skor ter-pool lebih rendah daripada skor frame, sehingga ambang video lebih rendah; memakai ambang frame untuk video akan terlalu longgar. "
      "Pool `trimmed_mean` adalah default (`video_pooling`).")
    a("")
    a("\\* unseen = uq_webcam + uq_ondevice. Titik `ekyc_convenience`/`strict_security` bisa terjepit ke ambang EER bila EER dev < 5% (lihat `clamped_to_eer` di `calibration.json`). "
      "Pada domain tak terlihat, APCER/BPCER bisa jauh lebih buruk daripada target dev — ambang dev tidak otomatis transferabel.")
    a("")
    a(f"**Baseline lama pada ambang `config.yaml` lama ({LEGACY_THR})**: ")
    a("")
    rows = []
    for lvl in ("frame", "video_trimmed_mean"):
        b = T(L, lvl)["overall"]["at"]["legacy_config_thr"]
        u = T(L, lvl)["unseen_no_nuaa"]["at"]["legacy_config_thr"]
        rows.append([lvl, pct(b["apcer"], 1), pct(b["bpcer"], 1), pct(b["acer"], 1), pct(u["apcer"], 1), pct(u["bpcer"], 1)])
    table(["Level", "APCER test", "BPCER test", "ACER test", "APCER unseen*", "BPCER unseen*"], rows)

    a("## 9. Failure-to-Acquire (FTA) — tidak ada wajah terdeteksi")
    a("")
    a("FTA dihitung dari semua baris sebelum filter `face == 1`. Skor PAD hanya dihitung untuk frame yang wajahnya terdeteksi; "
      "FTA adalah kegagalan akuisisi (pengguna diminta mengulang), bukan keputusan PAD, tetapi tetap harus dilaporkan.")
    a("")
    rows = []
    for d in sorted(k for k in fta["test"] if k != "__all__"):
        f = fta["test"][d]
        rows.append([d, f["total_rows"], f["face_ok"], f["fta_count"], pct(f["fta_rate"]), f"{f['fta_live']}/{f['n_live']}", f"{f['fta_spoof']}/{f['n_spoof']}"])
    f = fta["test"]["__all__"]
    rows.append(["**Total test**", f["total_rows"], f["face_ok"], f["fta_count"], pct(f["fta_rate"]), f"{f['fta_live']}/{f['n_live']}", f"{f['fta_spoof']}/{f['n_spoof']}"])
    table(["Dataset (test)", "Total baris", "Wajah ok", "FTA", "FTA rate", "FTA live", "FTA spoof"], rows)
    f = fta["dev"]["__all__"]
    a(f"Dev: {f['total_rows']} baris, {f['face_ok']} wajah ok, FTA {f['fta_count']} ({pct(f['fta_rate'])}).")
    a("")

    a("## 10. Klasifikasi Jenis Serangan (kepala multi-tugas, test)")
    a("")
    rows = []
    for n, v in attcls.items():
        rows.append([f"`{n}`", v["n"], pct(v["accuracy_6class_argmax"], 1), pct(v["binary_attack_vs_live_recall"], 1)] +
                    [f"{pct(v['per_class'][c]['recall'], 1)} (n={v['per_class'][c]['n']})" for c in CLS_ATTACKS])
    table(["Model", "n serangan berlabel", "Akurasi 6-kelas", "Recall serangan≠live", *CLS_ATTACKS], rows)
    a("Hanya sebagai sinyal tambahan (`attack_probs`); keputusan live/spoof tetap dari logit liveness yang dikalibrasi. "
      "Recall `paper_mask` = 0% menunjukkan kepala jenis serangan **tidak boleh diandalkan** untuk mengenali topeng kertas, walau kepala liveness mendeteksinya.")
    a("")

    a("## 11. Verifikasi Paritas & Integritas Data")
    a("")
    for n, v in parity["onnx_vs_torch"].items():
        a(f"- ONNX (ORT CPU, `TimmONNX.predict_batch`) vs PyTorch FP32 GPU, `{n}`, {v['n']} crop acak: max|Δ liveness_logit| = **{v['max_abs_diff_liveness_logit']:.2e}** "
          f"({'lulus' if v['pass'] else 'GAGAL'}, batas 1e-3).")
    for n, v in parity["full_vs_crop"].items():
        a(f"- Citra penuh (FaceDetector + `TimmONNX.spoof_prob`) vs crop-cache 336 px, `{n}`, {v['n_images']} citra: "
          f"mean|Δp| = **{v['mean_abs_prob_diff']:.4f}** (maks {v['max_abs_prob_diff']:.4f}), korelasi prob = {v['corr_prob_pearson']:.4f}, korelasi logit = {v['corr_logit_pearson']:.4f}; "
          f"selisih bbox maks vs indeks = {v['max_bbox_abs_diff_px_vs_index']:.2f} px.")
    a(f"- Rumus stacking `FASPipeline._ensemble` vs `LogisticRegression.predict_proba`: selisih maks = {parity['stacking_formula_max_abs_diff']:.2e} (semua kandidat ter-stack).")
    a(f"- Skor baseline hilang (NaN) pada baris `face == 1`: {base_nan}.  Logit baseline = `prob_to_logit(s)` (klip ε=1e-6 ⇒ |logit| ≤ 13.8).")
    a("")

    a("## 12. Batasan & Peringatan")
    a("")
    a("- **Optimisme dev**: model fine-tuned memilih checkpoint di dev, dan stacker/kalibrasi di-fit di dev; peringkat kandidat di dev bias ke model yang dilatih untuknya. Test (frozen) adalah satu-satunya estimasi jujur.")
    a("- **Komposisi test**: nuaa (6.853) dan celeba (4.548) mendominasi hitungan frame; metrik 'keseluruhan' tidak sama dengan performa pada distribusi eKYC ponsel. Gunakan angka per dataset/unseen.")
    a("- **n kecil**: `udp`, `axon_*`, `uq_display`, `uq_pair` hanya puluhan–ratusan frame; lihat CI Wilson.")
    a("- **Tingkat video** memakai pooling probabilitas per-frame (mean / trimmed-mean 20%) persis `FASPipeline`; dataset gambar tunggal tidak diuntungkan pooling.")
    a("- **Ambang tidak transferabel penuh**: ambang dev (domain terlihat) menghasilkan APCER/BPCER test yang bisa jauh dari target 5%; ini temuan, bukan bug.")
    a("- **Serangan mask** (`paper_mask`, `mask3d`) berasal dari sedikit subjek/sesi; perbaikan harus dibaca bersama CI.")
    a("- Pemenang `hybrid_ens` **sudah aktif di `config.yaml`**: `ensemble.operating_points` (level frame) dipakai `check()` / endpoint gambar tunggal, "
      "`ensemble.video_operating_points` (level `video_trimmed_mean`) dipakai `check_frames()` / `check_video_bytes()` / endpoint video. "
      "Semua nilai bersumber dari `reports/calibration.json` → `suggested_config`; `ensemble.require_all_models: true` menolak (HTTP 503) hasil dari ensemble yang tidak lengkap.")
    a("- Level `video_*` adalah pooling per `vid`, bukan selalu video sungguhan (lihat §7); metrik video murni ada di `true_video_only_test`.")
    a("")
    return "\n".join(ln)


# ------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rescore", action="store_true", help="abaikan cache skor")
    args = ap.parse_args()
    t_start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1 ── data + FTA jujur
    idx = pd.read_parquet(ROOT / "data/cache/index_all.parquet")
    fta = fta_table(idx)
    log(f"FTA dev: {fta['dev']['__all__']['fta_count']}/{fta['dev']['__all__']['total_rows']}, "
        f"test: {fta['test']['__all__']['fta_count']}/{fta['test']['__all__']['total_rows']}")
    df = idx[(idx.face == 1) & idx.split.isin(["dev", "test"])].reset_index(drop=True)
    df["grp"] = df.dataset.map(lambda x: "ponsel" if x in PONSEL else x)
    assert set(df[df.split == "dev"].grp) == set(DEV_GROUPS), set(df[df.split == "dev"].grp)
    n_dev, n_test = int((df.split == "dev").sum()), int((df.split == "test").sum())
    log(f"Frame dengan wajah: dev={n_dev}, test={n_test}")
    assert (n_dev, n_test) == (6390, 16914), (n_dev, n_test)

    base_nan = {c: int(df[c].isna().sum()) for c in BASE_COLS.values()}
    log(f"NaN skor baseline pada face==1: {base_nan}")

    # 2 ── skor
    scored = load_or_score(df, args.rescore, device)
    scored = scored.set_index(["dataset", "uid"]).loc[list(zip(df.dataset, df.uid))].reset_index()
    for c in scored.columns:
        if c.startswith(("z_", "att_")):
            df[c] = scored[c].to_numpy()
    log("Verifikasi paritas...")
    parity = {"onnx_vs_torch": parity_onnx_vs_torch(df), "full_vs_crop": parity_full_vs_crop(df[df.split == "test"], df)}

    raw = {m: df[f"z_{m}"].to_numpy() for m in FT_MODELS}
    for m, col in BASE_COLS.items():
        raw[m] = np.asarray(prob_to_logit(df[col].to_numpy(dtype=np.float64)), np.float64)  # NaN tetap NaN

    # 3 ── fit pada dev (berbobot seimbang-grup; jumlah bobot dinormalkan = N_dev agar C=0,5 bermakna seperti pada sampel nyata)
    dev_m = (df.split == "dev").to_numpy()
    test_m = ~dev_m
    y_all = df.label.to_numpy().astype(int)
    w_dev = balanced_weights(df.grp.to_numpy()[dev_m], y_all[dev_m]) * dev_m.sum()
    y_dev = y_all[dev_m]

    models_cal: dict[str, dict] = {}
    cal = {}
    for m in ALL_MODELS:
        z = raw[m]
        ok = ~np.isnan(z[dev_m])
        p = fit_platt(z[dev_m][ok], y_dev[ok], w_dev[ok])
        models_cal[m] = p
        cal[m] = z / p["temperature"] + p["bias"]
        log(f"  Platt {m:24s}: T={p['temperature']:.4f} bias={p['bias']:+.4f}")

    cand_fit: dict[str, dict] = {}
    p_all: dict[str, np.ndarray] = {}
    max_form_diff = 0.0
    for c, ms in CANDIDATES.items():
        if len(ms) == 1:
            cand_fit[c] = {"models": ms, "weights": [1.0], "stacking_bias": 0.0, "method": "platt_only", "nonneg": True}
        else:
            X = np.stack([cal[m][dev_m] for m in ms], 1)
            ok = ~np.isnan(X).any(1)
            fit = fit_stacker(X[ok], y_dev[ok], w_dev[ok], C=0.5)
            diff = verify_pipeline_formula({m: cal[m][dev_m][ok] for m in ms}, ms, fit["weights"], fit["stacking_bias"], fit["sk"]) \
                if fit["method"] == "sklearn_lbfgs" else float("nan")
            if not math.isnan(diff):
                max_form_diff = max(max_form_diff, diff)
                assert diff < 1e-9, f"rumus pipeline != predict_proba: {diff}"
            cand_fit[c] = {"models": ms, **{k: v for k, v in fit.items() if k != "sk"}, "formula_vs_predict_proba_max_abs_diff": diff}
            log(f"  Stacker {c:28s}: w={np.round(fit['weights'], 3).tolist()} b={fit['stacking_bias']:+.3f} [{fit['method']}] Δformula={diff:.1e}")
        p_all[c] = logit_stack(cal, ms, cand_fit[c]["weights"], cand_fit[c]["stacking_bias"])
    p_all["legacy_baseline_raw"] = sum(w * df[col].to_numpy(dtype=np.float64) for col, w in LEGACY_W.items())
    cand_fit["legacy_baseline_raw"] = {"models": list(LEGACY_W), "weights": list(LEGACY_W.values()), "stacking_bias": 0.0, "method": "fixed_config_yaml_lama",
                                       "nonneg": True}
    parity["stacking_formula_max_abs_diff"] = max_form_diff

    # 4 ── dev: laporan grup, seleksi, titik operasi
    d_dev, d_test = df[dev_m].reset_index(drop=True), df[test_m].reset_index(drop=True)
    vi_dev, vi_test = VidIndex(d_dev), VidIndex(d_test)
    fpv = {"dev": vi_dev.frames_per_vid(), "test": vi_test.frames_per_vid()}
    R: dict[str, dict] = {}
    for c in CAND_ORDER:
        s_dev = p_all[c][dev_m]
        lv = make_levels(d_dev, vi_dev, s_dev)
        groups = {l: dev_group_report(lv[l]) for l in LEVELS}
        ops = {}
        for l in LEVELS:
            ok = ~np.isnan(lv[l]["s"])
            wl = balanced_weights(lv[l]["grp"][ok], lv[l]["y"][ok])
            ops[l] = dev_operating_points(lv[l]["y"][ok], lv[l]["s"][ok], wl)
            if c == "legacy_baseline_raw":
                a_, b_ = wapcer_bpcer(lv[l]["y"][ok], lv[l]["s"][ok], wl, LEGACY_THR)
                ops[l]["legacy_config_thr"] = {"spoof_threshold": LEGACY_THR, "dev_apcer": a_, "dev_bpcer": b_, "target": "ambang config.yaml lama"}
        R[c] = {"fit": cand_fit[c], "dev": {"groups": groups, "operating_points": ops}}

    ranking = sorted(CAND_ORDER, key=lambda c: (R[c]["dev"]["groups"]["video_mean"]["sel_eer"],
                                               R[c]["dev"]["groups"]["video_mean"]["sel_bpcer_at_apcer5"],
                                               -R[c]["dev"]["groups"]["video_mean"]["sel_auc"]))
    winner = ranking[0]
    rank_rows = [(c, R[c]["dev"]["groups"]["video_mean"]["sel_eer"], R[c]["dev"]["groups"]["video_mean"]["sel_bpcer_at_apcer5"],
                  R[c]["dev"]["groups"]["video_mean"]["sel_auc"]) for c in ranking]
    log("\nPeringkat dev (rata-rata EER video, mean pooling):")
    for i, (c, e, b, au) in enumerate(rank_rows):
        log(f"  {i + 1}. {c:28s} EER={100 * e:6.2f}%  BPCER@APCER5={100 * b:6.2f}%  AUC={au:.4f}")
    log(f"PEMENANG (dev): {winner}")

    # 5 ── satu kali evaluasi test (parameter beku)
    for c in CAND_ORDER:
        lv = make_levels(d_test, vi_test, p_all[c][test_m])
        R[c]["test"] = {l: eval_test(lv[l], R[c]["dev"]["operating_points"][l], fta["test"]) for l in LEVELS}
    attcls = attack_classification(df[test_m].reset_index(drop=True), d_test)

    # 6 ── keluaran
    def ops_cfg(c, lvl):
        return {o: {"spoof_threshold": R[c]["dev"]["operating_points"][lvl][o]["spoof_threshold"],
                    "uncertain_margin": R[c]["dev"]["operating_points"][lvl][o]["uncertain_margin"]} for o in OPS}

    fit_w = cand_fit[winner]
    suggested = {
        "note": "Sudah diterapkan ke config.yaml (hybrid_ens). operating_points_frame -> `ensemble.operating_points` (pipeline.check / endpoint gambar tunggal); "
                "operating_points_video_trimmed_mean -> `ensemble.video_operating_points` (check_frames / check_video_bytes / endpoint video).",
        "pad_models": [{"name": m, "path": FT_MODELS[m][0] if m in FT_MODELS else BASE_PATHS[m],
                        "model_type": "timm" if m in FT_MODELS else "auto",
                        **({"scale": FT_MODELS[m][1], "input_size": 224, "mean": parity_meta(m), "std": parity_meta(m, "std")} if m in FT_MODELS else {}),
                        "temperature": models_cal[m]["temperature"], "bias": models_cal[m]["bias"], "weight": w, "enabled": True}
                       for m, w in zip(fit_w["models"], fit_w["weights"])] if winner != "legacy_baseline_raw" else "config.yaml lama",
        "ensemble": {"strategy": "logit_stacking", "stacking_bias": fit_w["stacking_bias"], "video_pooling": "trimmed_mean",
                     "operating_points_frame": ops_cfg(winner, "frame"), "operating_points_video_trimmed_mean": ops_cfg(winner, "video_trimmed_mean")},
    }
    calibration = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "winner": winner, "selection_criterion": "min rata-rata EER video (mean pooling) lima grup dev; tie-break BPCER@APCER5 lalu AUC",
        "ranking_dev": [{"candidate": c, "mean_dev_group_video_eer": e, "mean_dev_group_video_bpcer_at_apcer5": b, "mean_dev_group_video_auc": au}
                        for c, e, b, au in rank_rows],
        "models": models_cal, "candidates": cand_fit,
        "dev_operating_points": {c: R[c]["dev"]["operating_points"] for c in CAND_ORDER},
        "suggested_config": suggested,
        "weighting": "dev berbobot seimbang-grup: 5 grup @ 1/5, tiap grup live/spoof @ 1/2; bobot dinormalkan ke jumlah=N_dev untuk fit (C=0,5)",
        "parity": parity, "fta": fta, "baseline_nan_in_face_rows": base_nan,
        "data": {"dev_frames": n_dev, "test_frames": n_test, "dev_vids": len(vi_dev.vids), "test_vids": len(vi_test.vids),
                 "frames_per_vid": fpv},
    }
    (REPORTS / "calibration.json").write_text(json.dumps(clean(calibration), indent=2, ensure_ascii=False))
    evalj = {"generated_at": calibration["generated_at"], "winner": winner, "levels": list(LEVELS), "candidates": R,
             "attack_classification_test": attcls, "fta": fta, "parity": parity, "frames_per_vid": fpv}
    (REPORTS / "optimized_eval.json").write_text(json.dumps(clean(evalj), indent=1, ensure_ascii=False))
    md = build_report(R, calibration, fta, winner, parity, attcls, base_nan, rank_rows, fpv)
    (REPORTS / "optimized_results.md").write_text(md)

    # 7 ── ringkasan konsol
    log("\n" + "=" * 100 + "\nRINGKASAN TEST (parameter beku dari dev)\n" + "=" * 100)
    for lvl in LEVELS:
        log(f"\n[{lvl}]  {'kandidat':28s} | overall AUC/EER | seen EER | unseen_no_nuaa AUC/EER | unseen_all AUC/EER")
        for c in CAND_ORDER:
            t = R[c]["test"][lvl]
            log(f"   {c:28s} | {t['overall']['auc']:.4f} / {100 * t['overall']['eer']:5.2f}% | {100 * t['seen']['eer']:5.2f}% | "
                f"{t['unseen_no_nuaa']['auc']:.4f} / {100 * t['unseen_no_nuaa']['eer']:5.2f}% | {t['unseen_all']['auc']:.4f} / {100 * t['unseen_all']['eer']:5.2f}%"
                + ("  ★" if c == winner else ""))
    log(f"\nSelesai dalam {time.time() - t_start:.0f}s. Keluaran: reports/calibration.json, optimized_eval.json, optimized_results.md")


_META: dict[str, dict] = {}


def parity_meta(name: str, key: str = "mean"):
    """mean/std checkpoint untuk model timm (agar config.yaml saran cocok persis dengan prep saat evaluasi)."""
    if name not in FT_MODELS:
        return None
    if name not in _META:
        ck = torch.load(REPORTS / "runs" / name / "best.pt", map_location="cpu", weights_only=False)
        _META[name] = {"mean": list(ck["mean"]), "std": list(ck["std"])}
    return _META[name][key]


if __name__ == "__main__":
    main()
