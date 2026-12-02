#!/usr/bin/env python3
"""Evaluate all baseline PAD models and produce comprehensive benchmark results.

Evaluates: minifas_v2, minifas_v1se, minifas_ensemble, mn3, plus an ensemble-of-all.
Outputs: reports/baseline_eval.json, reports/optimal_thresholds.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from fas_service.metrics import auc, eer, bpcer_at_apcer, apcer_bpcer, thr_at_bpcer, summary


# ── helpers ──────────────────────────────────────────────────────────────────

def compute_metrics(y: np.ndarray, s: np.ndarray, attack: np.ndarray | None = None) -> dict:
    """Full metric suite for a label/score pair."""
    y, s = np.asarray(y, dtype=int), np.asarray(s, dtype=float)
    n_bon = int((y == 0).sum())
    n_att = int((y == 1).sum())
    if n_bon == 0 or n_att == 0:
        return {"n_bonafide": n_bon, "n_attack": n_att, "note": "insufficient_classes"}

    eer_val, eer_thr = eer(y, s)
    auc_val = auc(y, s)
    bpcer5, thr5 = bpcer_at_apcer(y, s, 0.05)
    bpcer1, thr1 = bpcer_at_apcer(y, s, 0.01)

    out = {
        "n_bonafide": n_bon,
        "n_attack": n_att,
        "auc": round(auc_val, 6),
        "eer": round(eer_val, 6),
        "eer_threshold": round(eer_thr, 6),
        "bpcer_at_apcer5": round(bpcer5, 6),
        "thr_at_apcer5": round(thr5, 6),
        "bpcer_at_apcer1": round(bpcer1, 6),
        "thr_at_apcer1": round(thr1, 6),
    }

    # Per-attack APCER at EER threshold
    if attack is not None:
        attack = np.asarray(attack)
        att_mask = y == 1
        apcer_per = {}
        for t in np.unique(attack[att_mask]):
            scores_t = s[(y == 1) & (attack == t)]
            apcer_per[str(t)] = round(float((scores_t < eer_thr).mean()), 6)
        out["apcer_per_attack_at_eer"] = apcer_per

    return out


def video_aggregate(df: pd.DataFrame, score_col: str) -> tuple[np.ndarray, np.ndarray]:
    """Aggregate frame scores to video level (mean score per video)."""
    grouped = df.groupby("vid").agg(
        label=("label", "first"),
        score=(score_col, "mean"),
    ).dropna(subset=["score"])
    return grouped["label"].values, grouped["score"].values


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    print("Loading dataset...")
    idx = pd.read_parquet(ROOT / "data" / "cache" / "index_all.parquet")

    # Drop rows with missing scores
    score_cols = ["s_minifas_v2", "s_minifas_v1se", "s_minifas_ens", "s_mn3"]
    idx = idx.dropna(subset=score_cols).copy()

    # Create ensemble-of-all (equal-weight average of v2, v1se, mn3)
    idx["s_ensemble_all"] = (idx["s_minifas_v2"] + idx["s_minifas_v1se"] + idx["s_mn3"]) / 3.0

    models = {
        "minifas_v2": "s_minifas_v2",
        "minifas_v1se": "s_minifas_v1se",
        "minifas_ensemble": "s_minifas_ens",
        "mn3": "s_mn3",
        "ensemble_all": "s_ensemble_all",
    }

    # Identify seen/unseen datasets
    train_datasets = set(idx[idx["split"] == "train"]["dataset"].unique())

    results = {}

    for model_name, col in models.items():
        print(f"\n{'='*60}")
        print(f"Evaluating: {model_name} ({col})")
        print(f"{'='*60}")

        model_results = {}

        # ── 1. Overall on test set ──
        test = idx[idx["split"] == "test"]
        y_test, s_test = test["label"].values, test[col].values
        attack_test = test["attack"].values

        overall = compute_metrics(y_test, s_test, attack_test)
        model_results["overall_test"] = overall
        print(f"  Overall test: AUC={overall.get('auc','N/A')}, EER={overall.get('eer','N/A')}")

        # Overall on dev set
        dev = idx[idx["split"] == "dev"]
        if len(dev) > 0:
            y_dev, s_dev = dev["label"].values, dev[col].values
            model_results["overall_dev"] = compute_metrics(y_dev, s_dev, dev["attack"].values)

        # ── 2. Per-dataset metrics ──
        per_dataset = {}
        for ds_name in sorted(test["dataset"].unique()):
            subset = test[test["dataset"] == ds_name]
            y_sub, s_sub = subset["label"].values, subset[col].values
            atk_sub = subset["attack"].values
            m = compute_metrics(y_sub, s_sub, atk_sub)
            per_dataset[ds_name] = m
            auc_val = m.get("auc")
            eer_val = m.get("eer")
            if isinstance(auc_val, (float, int)) and isinstance(eer_val, (float, int)):
                print(f"  {ds_name:20s}: AUC={auc_val:8.4f}  EER={eer_val:8.4f}")
            else:
                print(f"  {ds_name:20s}: {m.get('note', 'N/A')}")
        model_results["per_dataset"] = per_dataset

        # ── 3. Per-attack-type APCER at EER threshold ──
        eer_thr = overall.get("eer_threshold", None)
        if eer_thr is not None:
            per_attack = {}
            for atk in sorted(test[test["label"] == 1]["attack"].unique()):
                att_scores = test[(test["label"] == 1) & (test["attack"] == atk)][col].values
                apcer_val = float((att_scores < eer_thr).mean())
                per_attack[atk] = {"n": int(len(att_scores)), "apcer_at_eer": round(apcer_val, 6)}
                print(f"    Attack {atk:15s}: APCER@EER={apcer_val:.4f} (n={len(att_scores)})")
            model_results["per_attack_at_eer_thr"] = per_attack

        # ── 4. Video-level metrics ──
        y_vid, s_vid = video_aggregate(test, col)
        if len(y_vid) > 0:
            vid_attack = test.groupby("vid")["attack"].first().loc[
                test.groupby("vid")["label"].first().index
            ].values
            vid_metrics = compute_metrics(y_vid, s_vid)
            model_results["video_level_test"] = vid_metrics
            print(f"  Video-level: AUC={vid_metrics.get('auc','N/A')}, EER={vid_metrics.get('eer','N/A')}")

        # ── 5. Cross-domain (seen vs unseen) ──
        seen_test = test[test["dataset"].isin(train_datasets)]
        unseen_test = test[~test["dataset"].isin(train_datasets)]

        if len(seen_test) > 0:
            y_s, s_s = seen_test["label"].values, seen_test[col].values
            m_seen = compute_metrics(y_s, s_s)
            model_results["cross_domain_seen"] = m_seen
            print(f"  Seen domains: AUC={m_seen.get('auc','N/A')}, EER={m_seen.get('eer','N/A')}")

        if len(unseen_test) > 0:
            y_u, s_u = unseen_test["label"].values, unseen_test[col].values
            m_unseen = compute_metrics(y_u, s_u)
            model_results["cross_domain_unseen"] = m_unseen
            print(f"  Unseen domains: AUC={m_unseen.get('auc','N/A')}, EER={m_unseen.get('eer','N/A')}")

        results[model_name] = model_results

    # ── Optimal Thresholds ──
    print(f"\n{'='*60}")
    print("Computing optimal thresholds...")
    print(f"{'='*60}")

    thresholds = {}
    test = idx[idx["split"] == "test"]

    for model_name, col in models.items():
        y_test, s_test = test["label"].values, test[col].values
        n_bon = int((y_test == 0).sum())
        n_att = int((y_test == 1).sum())
        if n_bon == 0 or n_att == 0:
            continue

        eer_val, eer_thr = eer(y_test, s_test)

        # Threshold at BPCER ≤ 5%
        try:
            thr_bpcer5 = thr_at_bpcer(y_test, s_test, 0.05)
            a5, b5 = apcer_bpcer(y_test, s_test, thr_bpcer5)
        except Exception:
            thr_bpcer5, a5, b5 = None, None, None

        # Threshold at BPCER ≤ 1%
        try:
            thr_bpcer1 = thr_at_bpcer(y_test, s_test, 0.01)
            a1, b1 = apcer_bpcer(y_test, s_test, thr_bpcer1)
        except Exception:
            thr_bpcer1, a1, b1 = None, None, None

        t = {
            "eer_threshold": round(eer_thr, 6),
            "eer_value": round(eer_val, 6),
        }
        if thr_bpcer5 is not None:
            t["operational_threshold_bpcer5"] = round(thr_bpcer5, 6)
            t["apcer_at_bpcer5"] = round(a5, 6)
            t["bpcer_at_bpcer5"] = round(b5, 6)
        if thr_bpcer1 is not None:
            t["strict_threshold_bpcer1"] = round(thr_bpcer1, 6)
            t["apcer_at_bpcer1"] = round(a1, 6)
            t["bpcer_at_bpcer1"] = round(b1, 6)

        thresholds[model_name] = t
        print(f"  {model_name:25s}: EER_thr={eer_thr:.4f}  Op5%={thr_bpcer5:.4f}  Strict1%={thr_bpcer1:.4f}")

    # ── Save outputs ──
    reports_dir = ROOT / "reports"
    reports_dir.mkdir(exist_ok=True)

    with open(reports_dir / "baseline_eval.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nSaved: {reports_dir / 'baseline_eval.json'}")

    with open(reports_dir / "optimal_thresholds.json", "w") as f:
        json.dump(thresholds, f, indent=2, default=str)
    print(f"Saved: {reports_dir / 'optimal_thresholds.json'}")

    # ── Print summary table ──
    print(f"\n{'='*60}")
    print("SUMMARY TABLE (Test Set)")
    print(f"{'='*60}")
    print(f"{'Model':25s} {'AUC':>8s} {'EER':>8s} {'BPCER@5%':>10s} {'BPCER@1%':>10s}")
    print("-" * 65)
    for model_name in models:
        r = results[model_name].get("overall_test", {})
        a = r.get("auc", "N/A")
        e = r.get("eer", "N/A")
        b5 = r.get("bpcer_at_apcer5", "N/A")
        b1 = r.get("bpcer_at_apcer1", "N/A")
        a_str = f"{a:.4f}" if isinstance(a, float) else str(a)
        e_str = f"{e:.4f}" if isinstance(e, float) else str(e)
        b5_str = f"{b5:.4f}" if isinstance(b5, float) else str(b5)
        b1_str = f"{b1:.4f}" if isinstance(b1, float) else str(b1)
        print(f"{model_name:25s} {a_str:>8s} {e_str:>8s} {b5_str:>10s} {b1_str:>10s}")


if __name__ == "__main__":
    main()
