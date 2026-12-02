"""Metrik PAD mengikuti ISO/IEC 30107-3. Konvensi: skor = p(spoof); label 1 = serangan, 0 = bona fide.

APCER  = proporsi serangan yang diterima sebagai bona fide (skor < ambang).
BPCER  = proporsi bona fide yang ditolak sebagai serangan (skor >= ambang).
ACER   = (APCER + BPCER) / 2.
"""
from __future__ import annotations

import math

import numpy as np


def apcer_bpcer(y, s, thr: float) -> tuple[float, float]:
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    att, bon = s[y == 1], s[y == 0]
    apcer = float((att < thr).mean()) if len(att) else float("nan")
    bpcer = float((bon >= thr).mean()) if len(bon) else float("nan")
    return apcer, bpcer


def roc_points(y, s):
    """Ambang kandidat (titik tengah antar skor unik) beserta APCER dan BPCER-nya."""
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    u = np.unique(s)
    thr = np.concatenate([[u[0] - 1e-6], (u[:-1] + u[1:]) / 2, [u[-1] + 1e-6]])
    att, bon = np.sort(s[y == 1]), np.sort(s[y == 0])
    apcer = np.searchsorted(att, thr, side="left") / max(len(att), 1)
    bpcer = 1 - np.searchsorted(bon, thr, side="left") / max(len(bon), 1)
    return thr, apcer, bpcer


def auc(y, s) -> float:
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    n1, n0 = int((y == 1).sum()), int((y == 0).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    ss = s[order]
    i = 0
    while i < len(ss):
        j = i
        while j + 1 < len(ss) and ss[j + 1] == ss[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def eer(y, s) -> tuple[float, float]:
    thr, a, b = roc_points(y, s)
    i = int(np.argmin(np.abs(a - b)))
    return float((a[i] + b[i]) / 2), float(thr[i])


def bpcer_at_apcer(y, s, target: float) -> tuple[float, float]:
    """BPCER terkecil dengan APCER <= target, beserta ambangnya."""
    thr, a, b = roc_points(y, s)
    ok = np.where(a <= target)[0]
    i = ok[np.argmin(b[ok])]
    return float(b[i]), float(thr[i])


def thr_at_bpcer(y, s, target: float) -> float:
    """Ambang dengan APCER terkecil yang masih memenuhi BPCER <= target."""
    thr, a, b = roc_points(y, s)
    ok = np.where(b <= target)[0]
    return float(thr[ok[np.argmin(a[ok])]])


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def summary(y, s, thr: float | None = None, attack=None) -> dict:
    """Ringkasan satu himpunan uji. Bila `attack` diberikan, APCER ISO = APCER jenis serangan terburuk."""
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    out = {"n_bonafide": int((y == 0).sum()), "n_attack": int((y == 1).sum())}
    if out["n_bonafide"] and out["n_attack"]:
        e, _ = eer(y, s)
        out.update(auc=auc(y, s), eer=e, bpcer_at_apcer5=bpcer_at_apcer(y, s, 0.05)[0], bpcer_at_apcer1=bpcer_at_apcer(y, s, 0.01)[0])
    if thr is not None:
        a, b = apcer_bpcer(y, s, thr)
        out.update(thr=thr, apcer=a, bpcer=b)
        if out["n_bonafide"] and out["n_attack"]:
            out["acer"] = (a + b) / 2
        if attack is not None:
            attack = np.asarray(attack)
            per = {str(t): float((s[(y == 1) & (attack == t)] < thr).mean()) for t in np.unique(attack[y == 1])}
            out["apcer_per_attack"] = per
            if per:
                out["apcer_max"] = max(per.values())
                if out["n_bonafide"]:
                    out["acer_iso"] = (out["apcer_max"] + b) / 2
    return out
