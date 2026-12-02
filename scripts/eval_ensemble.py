#!/usr/bin/env python3
"""Grid-search for optimal ensemble weights of (minifas_v2, minifas_v1se, mn3).

Searches on dev set, reports best weights and resulting metrics on test set.
Outputs: reports/ensemble_search.json
"""
from __future__ import annotations

import json
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from fas_service.metrics import auc, eer, bpcer_at_apcer


def compute_metrics(y: np.ndarray, s: np.ndarray) -> dict:
    y, s = np.asarray(y, dtype=int), np.asarray(s, dtype=float)
    n_bon = int((y == 0).sum())
    n_att = int((y == 1).sum())
    if n_bon == 0 or n_att == 0:
        return {"n_bonafide": n_bon, "n_attack": n_att, "note": "insufficient_classes"}

    eer_val, eer_thr = eer(y, s)
    auc_val = auc(y, s)
    bpcer5, _ = bpcer_at_apcer(y, s, 0.05)
    bpcer1, _ = bpcer_at_apcer(y, s, 0.01)

    return {
        "auc": round(auc_val, 6),
        "eer": round(eer_val, 6),
        "eer_threshold": round(eer_thr, 6),
        "bpcer_at_apcer5": round(bpcer5, 6),
        "bpcer_at_apcer1": round(bpcer1, 6),
    }


def main():
    print("Loading dataset...")
    idx = pd.read_parquet(ROOT / "data" / "cache" / "index_all.parquet")
    score_cols = ["s_minifas_v2", "s_minifas_v1se", "s_mn3"]
    idx = idx.dropna(subset=score_cols).copy()

    dev = idx[idx["split"] == "dev"]
    test = idx[idx["split"] == "test"]

    print(f"Dev set: {len(dev)} frames, Test set: {len(test)} frames")

    y_dev = dev["label"].values
    y_test = test["label"].values
    scores_dev = {c: dev[c].values for c in score_cols}
    scores_test = {c: test[c].values for c in score_cols}

    # Grid search: weights from 0 to 1 in steps of 0.05
    steps = np.arange(0.0, 1.05, 0.05)
    best_auc = -1
    best_eer = 1.0
    best_weights_auc = None
    best_weights_eer = None
    all_results = []

    print("Searching weight combinations...")
    n_combos = 0

    for w_v2 in steps:
        for w_v1se in steps:
            w_mn3 = 1.0 - w_v2 - w_v1se
            if w_mn3 < -0.001 or w_mn3 > 1.001:
                continue
            w_mn3 = max(0.0, min(1.0, w_mn3))

            # Compute ensemble score on dev
            s_ens = w_v2 * scores_dev["s_minifas_v2"] + w_v1se * scores_dev["s_minifas_v1se"] + w_mn3 * scores_dev["s_mn3"]

            n_bon = int((y_dev == 0).sum())
            n_att = int((y_dev == 1).sum())
            if n_bon == 0 or n_att == 0:
                continue

            a = auc(y_dev, s_ens)
            e, _ = eer(y_dev, s_ens)

            if a > best_auc:
                best_auc = a
                best_weights_auc = (round(float(w_v2), 3), round(float(w_v1se), 3), round(float(w_mn3), 3))

            if e < best_eer:
                best_eer = e
                best_weights_eer = (round(float(w_v2), 3), round(float(w_v1se), 3), round(float(w_mn3), 3))

            n_combos += 1

            all_results.append({
                "w_v2": round(float(w_v2), 3),
                "w_v1se": round(float(w_v1se), 3),
                "w_mn3": round(float(w_mn3), 3),
                "dev_auc": round(float(a), 6),
                "dev_eer": round(float(e), 6),
            })

    print(f"Evaluated {n_combos} weight combinations")
    print(f"\nBest by AUC:  w_v2={best_weights_auc[0]}, w_v1se={best_weights_auc[1]}, w_mn3={best_weights_auc[2]}  (dev AUC={best_auc:.6f})")
    print(f"Best by EER:  w_v2={best_weights_eer[0]}, w_v1se={best_weights_eer[1]}, w_mn3={best_weights_eer[2]}  (dev EER={best_eer:.6f})")

    # Evaluate best-AUC weights on test
    w = best_weights_auc
    s_test_auc = w[0] * scores_test["s_minifas_v2"] + w[1] * scores_test["s_minifas_v1se"] + w[2] * scores_test["s_mn3"]
    test_metrics_auc = compute_metrics(y_test, s_test_auc)

    # Evaluate best-EER weights on test
    w = best_weights_eer
    s_test_eer = w[0] * scores_test["s_minifas_v2"] + w[1] * scores_test["s_minifas_v1se"] + w[2] * scores_test["s_mn3"]
    test_metrics_eer = compute_metrics(y_test, s_test_eer)

    # Also evaluate equal-weight baseline on test
    s_test_eq = (scores_test["s_minifas_v2"] + scores_test["s_minifas_v1se"] + scores_test["s_mn3"]) / 3.0
    test_metrics_eq = compute_metrics(y_test, s_test_eq)

    # Also try 2-model combos on dev and test
    print("\n--- 2-model ensemble scan (top combos) ---")
    pairs = [
        ("v2+v1se", "s_minifas_v2", "s_minifas_v1se"),
        ("v2+mn3", "s_minifas_v2", "s_mn3"),
        ("v1se+mn3", "s_minifas_v1se", "s_mn3"),
    ]
    pair_results = {}
    for pair_name, c1, c2 in pairs:
        best_pair_auc = -1
        best_pw = None
        for w1 in steps:
            w2 = 1.0 - w1
            if w2 < -0.001:
                continue
            w2 = max(0.0, w2)
            s_dev_p = w1 * scores_dev[c1] + w2 * scores_dev[c2]
            a = auc(y_dev, s_dev_p)
            if a > best_pair_auc:
                best_pair_auc = a
                best_pw = (round(float(w1), 3), round(float(w2), 3))

        s_test_p = best_pw[0] * scores_test[c1] + best_pw[1] * scores_test[c2]
        pair_test = compute_metrics(y_test, s_test_p)
        pair_results[pair_name] = {
            "weights": {c1: best_pw[0], c2: best_pw[1]},
            "dev_auc": round(best_pair_auc, 6),
            "test_metrics": pair_test,
        }
        print(f"  {pair_name}: w=({best_pw[0]},{best_pw[1]}) dev_AUC={best_pair_auc:.6f} test_AUC={pair_test.get('auc','N/A')}")

    # Sort all_results by dev_auc descending, keep top 20
    all_results.sort(key=lambda x: x["dev_auc"], reverse=True)
    top_combos = all_results[:20]

    output = {
        "n_combinations_searched": n_combos,
        "best_by_auc": {
            "weights": {"s_minifas_v2": best_weights_auc[0], "s_minifas_v1se": best_weights_auc[1], "s_mn3": best_weights_auc[2]},
            "dev_auc": round(best_auc, 6),
            "test_metrics": test_metrics_auc,
        },
        "best_by_eer": {
            "weights": {"s_minifas_v2": best_weights_eer[0], "s_minifas_v1se": best_weights_eer[1], "s_mn3": best_weights_eer[2]},
            "dev_eer": round(best_eer, 6),
            "test_metrics": test_metrics_eer,
        },
        "equal_weight_baseline": {
            "weights": {"s_minifas_v2": 0.333, "s_minifas_v1se": 0.333, "s_mn3": 0.333},
            "test_metrics": test_metrics_eq,
        },
        "two_model_pairs": pair_results,
        "top_20_dev_auc": top_combos,
    }

    reports_dir = ROOT / "reports"
    reports_dir.mkdir(exist_ok=True)

    with open(reports_dir / "ensemble_search.json", "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved: {reports_dir / 'ensemble_search.json'}")

    # Print summary
    print(f"\n{'='*60}")
    print("ENSEMBLE SEARCH SUMMARY")
    print(f"{'='*60}")
    print(f"\nBest weights (by dev AUC): v2={best_weights_auc[0]}, v1se={best_weights_auc[1]}, mn3={best_weights_auc[2]}")
    print(f"  Test AUC:          {test_metrics_auc.get('auc', 'N/A')}")
    print(f"  Test EER:          {test_metrics_auc.get('eer', 'N/A')}")
    print(f"  Test BPCER@5%:     {test_metrics_auc.get('bpcer_at_apcer5', 'N/A')}")
    print(f"  Test BPCER@1%:     {test_metrics_auc.get('bpcer_at_apcer1', 'N/A')}")

    print(f"\nEqual weights (1/3 each):")
    print(f"  Test AUC:          {test_metrics_eq.get('auc', 'N/A')}")
    print(f"  Test EER:          {test_metrics_eq.get('eer', 'N/A')}")


if __name__ == "__main__":
    main()
