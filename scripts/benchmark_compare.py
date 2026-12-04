"""Head-to-head benchmark of every face anti-spoofing model in this repo on the SAME untouched test frames.

Models compared (all scored on identical face-detected test frames, 16,914 frames / 12 datasets):
  open-source baselines : MiniFASNet V2 (Silent-Face, 2.7x), MiniFASNet V1SE (Silent-Face, 4.0x),
                          OpenVINO anti-spoof-mn3 (CelebA-Spoof)
  previous production   : legacy ensemble (V2+V1SE+MN3, fixed probability weights), and the same three
                          models with dev-fitted calibration + logit stacking
  ours                  : ConvNeXt-Tiny 1.5x, DINOv2-Small 2.5x, ConvNeXt+DINOv2, hybrid_ens (= fas_hybrid.onnx)

Two threshold protocols per model:
  * fixed friction  : threshold chosen on TEST so that exactly 5 % of genuine users are rejected (BPCER = 5 %),
                      then APCER per attack. Same user friction for every model -> fairest comparison.
  * deployment      : the model's own `balanced` threshold frozen on DEV (dev EER), as it would ship.
Plus the threshold-free per-attack AUC (attack species vs all genuine test frames).

Inputs : data/cache/index_all.parquet, reports/runs/eval_preds.parquet, reports/calibration.json,
         reports/optimized_eval.json (frozen calibration / stacking fits)
Outputs: reports/benchmark_compare.json, reports/figures/bench_*.png

    uv run python scripts/benchmark_compare.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import calibrate_ensemble as ce  # noqa: E402
from fas_service import metrics as M  # noqa: E402
from fas_service.pad_models import prob_to_logit, sigmoid  # noqa: E402

REPORTS = ROOT / "reports"
FIG = REPORTS / "figures"

MODELS = {  # key -> (display name, family, how scored)
    "minifas_v2": ("MiniFASNet V2", "open-source", "single"),
    "minifas_v1se": ("MiniFASNet V1SE", "open-source", "single"),
    "mn3": ("OpenVINO anti-spoof-mn3", "open-source", "single"),
    "legacy_baseline_raw": ("Legacy ensemble (V2+V1SE+MN3)", "previous production", "cand"),
    "legacy_baseline_calibrated": ("Legacy ensemble, calibrated", "previous production", "cand"),
    "convnext_only": ("ConvNeXt-Tiny 1.5x (ours)", "ours, single", "cand"),
    "dinov2_only": ("DINOv2-Small 2.5x (ours)", "ours, single", "cand"),
    "finetuned_ens": ("ConvNeXt + DINOv2 (ours)", "ours, ensemble", "cand"),
    "hybrid_ens": ("fas_hybrid (ours, shipped)", "ours, shipped", "cand"),
}
SHORT = {"minifas_v2": "MiniFAS V2", "minifas_v1se": "MiniFAS V1SE", "mn3": "OpenVINO MN3",
         "legacy_baseline_raw": "Legacy ens.", "legacy_baseline_calibrated": "Legacy ens. cal.",
         "convnext_only": "ConvNeXt", "dinov2_only": "DINOv2", "finetuned_ens": "ConvNeXt+DINOv2",
         "hybrid_ens": "fas_hybrid"}

# attack species: (key, display, attack label, dataset filter or None, subtype filter or None)
SPECIES = [
    ("print_photo", "Printed photo (flat)", "print", None, None),
    ("print_cut", "Printed photo with cut-outs (eyes/mouth)", "print_cut", None, None),
    ("replay_monitor", "Replay on monitor / display", "replay", ("uq_webcam", "uq_display", "axon_fas"), ("monitor", None, "Replay_display_attacks_Screen")),
    ("replay_phone", "Replay on phone / tablet", "replay", ("secondlife", "axon_fas", "uq_pair", "udp"), ("fake_screen", "Replay_mobile_attacks_Galaxy_a54-Pixel7", None, None)),
    ("replay_casia", "Video replay (CASIA-FASD, iPad)", "replay", ("casia",), (None,)),
    ("replay_print_mix", "Replay + print mix (LCC-FASD)", "replay_print", None, None),
    ("paper_mask_full", "Paper mask, full face", "paper_mask", None, ("mask",)),
    ("paper_mask_cut", "Paper mask with eye holes", "paper_mask", None, ("mask_cut",)),
    ("paper_outline", "Paper face outline / cut-out head", "paper_mask", None, ("outline",)),
    ("mask3d_rigid", "3D mask (rigid/latex)", "mask3d", ("secondlife",), ("fake_mask",)),
    ("mannequin", "Mannequin head", "mask3d", ("secondlife",), ("fake_mannequin",)),
    ("silicone", "Silicone mask", "mask3d", ("uq_webcam",), ("silicone",)),
    ("celeba_mixed", "CelebA-Spoof mixed attacks (unlabelled type)", "spoof", ("celeba",), None),
    ("secondlife_unknown", "SecondLife unlabelled spoofs", "spoof", ("secondlife",), None),
]
ATTACKS = ["print", "print_cut", "replay", "replay_print", "paper_mask", "mask3d", "spoof"]
ATTACK_NAMES = {"print": "Printed photo", "print_cut": "Print cut-out", "replay": "Screen replay",
                "replay_print": "Replay/print mix", "paper_mask": "Paper mask", "mask3d": "3D / silicone mask",
                "spoof": "Unlabelled spoof (CelebA-Spoof)"}


def species_mask(d: pd.DataFrame, sp) -> np.ndarray:
    _, _, att, dsets, subs = sp
    m = (d.label.to_numpy() == 1) & (d.attack.to_numpy() == att)
    if dsets is None and subs is None:
        return m
    sub = d.subtype.to_numpy()
    ds = d.dataset.to_numpy()
    if dsets is None:
        return m & np.isin(sub, [s for s in subs if s is not None])
    if subs is None:
        return m & np.isin(ds, dsets)
    pair = np.zeros(len(d), bool)
    for dset, s in zip(dsets, subs):
        pair |= (ds == dset) & ((pd.isna(sub)) if s is None else (sub == s))
    return m & pair


def thr_at_bpcer(y, s, target):
    """Lowest threshold whose BPCER <= target (spoof if s >= thr): ties broken toward fewer accepted attacks."""
    bona = np.sort(s[y == 0])
    k = int(np.floor(target * len(bona)))  # allowed rejected genuine
    # reject the top-k genuine scores: thr = smallest value strictly above the (n-k)-th genuine score
    t = bona[len(bona) - k - 1] if k < len(bona) else bona[0]
    return float(np.nextafter(t, np.inf))


def rate(k, n):
    lo, hi = M.wilson(int(k), int(n))
    return {"k": int(k), "n": int(n), "rate": k / n if n else float("nan"), "ci95": [lo, hi]}


def load_scores() -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Face-detected dev+test frames and every model's frame score (same fits as the shipped models)."""
    idx = pd.read_parquet(ROOT / "data/cache/index_all.parquet")
    df = idx[(idx.face == 1) & idx.split.isin(["dev", "test"])].reset_index(drop=True)
    df["grp"] = df.dataset.map(lambda x: "ponsel" if x in ce.PONSEL else x)
    cache = pd.read_parquet(ce.CACHE_PARQUET).set_index(["dataset", "uid"]).loc[list(zip(df.dataset, df.uid))]
    for m in ce.FT_MODELS:
        df[f"z_{m}"] = cache[f"z_{m}"].to_numpy()

    calj = json.loads((REPORTS / "calibration.json").read_text())
    evj = json.loads((REPORTS / "optimized_eval.json").read_text())
    raw = {m: df[f"z_{m}"].to_numpy(np.float64) for m in ce.FT_MODELS}
    for m, col in ce.BASE_COLS.items():
        raw[m] = np.asarray(prob_to_logit(df[col].to_numpy(np.float64)), np.float64)
    cal = {m: raw[m] / calj["models"][m]["temperature"] + calj["models"][m]["bias"] for m in raw}

    score = {}
    for key, (_, _, kind) in MODELS.items():
        if kind == "single":
            score[key] = np.asarray(sigmoid(cal[key]), np.float64)
        elif key == "legacy_baseline_raw":
            score[key] = sum(w * df[c].to_numpy(np.float64) for c, w in ce.LEGACY_W.items())
        else:
            f = evj["candidates"][key]["fit"]
            score[key] = ce.logit_stack(cal, f["models"], f["weights"], f["stacking_bias"])
    return df, score


def main() -> None:
    t0 = time.time()
    df, score = load_scores()
    evj = json.loads((REPORTS / "optimized_eval.json").read_text())
    dev = (df.split == "dev").to_numpy()
    d_test = df[~dev].reset_index(drop=True)
    y = d_test.label.to_numpy().astype(int)
    attack = d_test.attack.to_numpy()
    ds = d_test.dataset.to_numpy()
    vi = ce.VidIndex(d_test)

    R: dict = {"generated_at": time.strftime("%Y-%m-%d %H:%M"), "n_test_frames": int(len(y)),
               "n_bonafide": int((y == 0).sum()), "n_attack": int((y == 1).sum()), "models": {}}
    for key, (name, family, _) in MODELS.items():
        s_dev = score[key][dev]
        ok = ~np.isnan(s_dev)
        w = ce.balanced_weights(df.grp.to_numpy()[dev][ok], df.label.to_numpy()[dev][ok].astype(int))
        ops = ce.dev_operating_points(df.label.to_numpy()[dev][ok].astype(int), s_dev[ok], w)
        thr_dev = ops["balanced"]["spoof_threshold"]
        if key in evj["candidates"]:
            stored = evj["candidates"][key]["dev"]["operating_points"]["frame"]["balanced"]["spoof_threshold"]
            assert abs(stored - thr_dev) < 1e-9, (key, stored, thr_dev)
        s = score[key][~dev]
        assert not np.isnan(s).any(), key
        e, t_eer = M.eer(y, s)
        thr5 = thr_at_bpcer(y, s, 0.05)
        thr1 = thr_at_bpcer(y, s, 0.01)
        r = {"name": name, "family": family, "dev_balanced_threshold": thr_dev,
             "overall": {"auc": M.auc(y, s), "eer": e, "bpcer_at_apcer5": M.bpcer_at_apcer(y, s, 0.05)[0],
                         "bpcer_at_apcer1": M.bpcer_at_apcer(y, s, 0.01)[0],
                         "apcer_at_bpcer5": float((s[y == 1] < thr5).mean()),
                         "apcer_at_bpcer1": float((s[y == 1] < thr1).mean()),
                         "at_dev_threshold": {"apcer": rate((s[y == 1] < thr_dev).sum(), (y == 1).sum()),
                                              "bpcer": rate((s[y == 0] >= thr_dev).sum(), (y == 0).sum())}},
             "per_attack": {}, "per_species": {}, "per_dataset": {}, "domains": {}}
        for a in ATTACKS:
            m = (y == 1) & (attack == a)
            ym = np.r_[np.zeros((y == 0).sum(), int), np.ones(m.sum(), int)]
            sm = np.r_[s[y == 0], s[m]]
            r["per_attack"][a] = {"n": int(m.sum()), "auc_vs_all_genuine": M.auc(ym, sm),
                                  "apcer_at_bpcer5": rate((s[m] < thr5).sum(), m.sum()),
                                  "apcer_at_bpcer1": rate((s[m] < thr1).sum(), m.sum()),
                                  "apcer_at_dev_threshold": rate((s[m] < thr_dev).sum(), m.sum()),
                                  "apcer_at_test_eer": rate((s[m] < t_eer).sum(), m.sum())}
        for sp in SPECIES:
            m = species_mask(d_test, sp)
            ym = np.r_[np.zeros((y == 0).sum(), int), np.ones(m.sum(), int)]
            sm = np.r_[s[y == 0], s[m]]
            r["per_species"][sp[0]] = {"name": sp[1], "attack": sp[2], "n": int(m.sum()),
                                       "datasets": sorted(set(ds[m])), "auc_vs_all_genuine": M.auc(ym, sm),
                                       "apcer_at_bpcer5": rate((s[m] < thr5).sum(), m.sum()),
                                       "apcer_at_dev_threshold": rate((s[m] < thr_dev).sum(), m.sum())}
        for dname in sorted(set(ds)):
            m = ds == dname
            yy, ss = y[m], s[m]
            blk = {"n_bonafide": int((yy == 0).sum()), "n_attack": int((yy == 1).sum()),
                   "apcer_at_dev_threshold": float((ss[yy == 1] < thr_dev).mean()) if (yy == 1).any() else None,
                   "bpcer_at_dev_threshold": float((ss[yy == 0] >= thr_dev).mean()) if (yy == 0).any() else None}
            if len(set(yy)) == 2:
                blk.update(auc=M.auc(yy, ss), eer=M.eer(yy, ss)[0])
            r["per_dataset"][dname] = blk
        for dom, members in (("seen", ce.SEEN), ("unseen_webcam_phone", ce.UNSEEN_NO_NUAA), ("unseen_all", ce.UNSEEN_ALL)):
            m = np.isin(ds, members)
            yy, ss = y[m], s[m]
            r["domains"][dom] = {"auc": M.auc(yy, ss), "eer": M.eer(yy, ss)[0],
                                 "apcer_at_dev_threshold": float((ss[yy == 1] < thr_dev).mean()),
                                 "bpcer_at_dev_threshold": float((ss[yy == 0] >= thr_dev).mean())}
        # real multi-frame videos, trimmed-mean pooling (as the SDK's predict_frames)
        pooled = vi.pool(s, "trimmed_mean")
        mv = vi.n >= 2
        yv, sv, av = vi.y[mv], pooled[mv], vi.attack[mv]
        tv5 = thr_at_bpcer(yv, sv, 0.05)
        r["video"] = {"n_videos": int(mv.sum()), "n_bonafide": int((yv == 0).sum()), "n_attack": int((yv == 1).sum()),
                      "auc": M.auc(yv, sv), "eer": M.eer(yv, sv)[0], "apcer_at_bpcer5": float((sv[yv == 1] < tv5).mean()),
                      "per_attack_apcer_at_bpcer5": {a: rate((sv[(yv == 1) & (av == a)] < tv5).sum(), ((yv == 1) & (av == a)).sum())
                                                     for a in ATTACKS if ((yv == 1) & (av == a)).any()}}
        r["curves"] = {}
        for cname, m in (("overall", np.ones(len(y), bool)), ("unseen", np.isin(ds, ce.UNSEEN_NO_NUAA))):
            _, ap, bp = M.roc_points(y[m], s[m])
            keep = np.unique(np.linspace(0, len(ap) - 1, 300).astype(int))
            r["curves"][cname] = {"apcer": np.asarray(ap)[keep].tolist(), "bpcer": np.asarray(bp)[keep].tolist()}
        R["models"][key] = r
        print(f"{name:34s} AUC={r['overall']['auc']:.4f} EER={100 * e:5.2f}% APCER@BPCER5={100 * r['overall']['apcer_at_bpcer5']:5.1f}%", flush=True)

    R["models"]["hybrid_ens"]["check_dev_threshold_matches_config"] = abs(R["models"]["hybrid_ens"]["dev_balanced_threshold"] - 0.3921) < 1e-4
    (REPORTS / "benchmark_compare.json").write_text(json.dumps(R, indent=1, default=float))
    figures(R)
    print(f"wrote reports/benchmark_compare.json + figures in {time.time() - t0:.0f}s")


def figures(R: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    keys = list(MODELS)
    FIG.mkdir(parents=True, exist_ok=True)
    # 1. heatmap: attack species x model, APCER @ BPCER 5 %
    sp = [s[0] for s in SPECIES]
    mat = np.array([[R["models"][k]["per_species"][s]["apcer_at_bpcer5"]["rate"] * 100 for k in keys] for s in sp])
    fig, ax = plt.subplots(figsize=(13.5, 8.6), dpi=130)
    im = ax.imshow(mat, cmap="RdYlGn_r", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(len(keys)), [SHORT[k] for k in keys], rotation=30, ha="right", fontsize=10)
    ax.set_yticks(range(len(sp)), [f"{R['models'][keys[0]]['per_species'][s]['name']} (n={R['models'][keys[0]]['per_species'][s]['n']})"
                                   for s in sp], fontsize=9.5)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{mat[i, j]:.1f}", ha="center", va="center", fontsize=9,
                    color="white" if mat[i, j] > 60 or mat[i, j] < 8 else "black", fontweight="bold" if keys[j] == "hybrid_ens" else None)
    ax.axvline(len(keys) - 1.5, color="black", lw=2)
    ax.axvline(4.5, color="black", lw=1, ls="--")
    fig.colorbar(im, ax=ax, fraction=0.025, label="Attacks accepted as live (%)")
    ax.set_title("Attacks accepted as live (APCER %) per attack species, every model at 5 % genuine rejection (BPCER = 5 %)\n"
                 "Same 16,914 untouched test frames for all models. Lower is better.", fontsize=11.5)
    fig.tight_layout()
    fig.savefig(FIG / "bench_species_heatmap.png", facecolor="white")
    plt.close(fig)

    # 2. grouped bars per attack type
    fig, ax = plt.subplots(figsize=(14, 5.6), dpi=130)
    sel = ["minifas_v2", "minifas_v1se", "mn3", "legacy_baseline_raw", "convnext_only", "dinov2_only", "hybrid_ens"]
    colors = ["#b0b0b0", "#8c8c8c", "#6b6b6b", "#c9a227", "#7fb3d5", "#5499c7", "#1e8449"]
    width = 0.8 / len(sel)
    for j, k in enumerate(sel):
        vals = [R["models"][k]["per_attack"][a]["apcer_at_bpcer5"]["rate"] * 100 for a in ATTACKS]
        bars = ax.bar(np.arange(len(ATTACKS)) + (j - len(sel) / 2 + 0.5) * width, vals, width, label=SHORT[k], color=colors[j],
                      edgecolor="black" if k == "hybrid_ens" else "none")
        if k == "hybrid_ens":
            for b_, v in zip(bars, vals):
                ax.text(b_.get_x() + b_.get_width() / 2, v + 1, f"{v:.1f}", ha="center", fontsize=8.5, fontweight="bold", color="#1e8449")
    ax.set_xticks(range(len(ATTACKS)), [f"{ATTACK_NAMES[a]}\n(n={R['models']['hybrid_ens']['per_attack'][a]['n']})" for a in ATTACKS], fontsize=9.5)
    ax.set_ylabel("Attacks accepted as live (%)")
    ax.set_title("APCER per attack type at BPCER = 5 % (test, frame level). Lower is better.", fontsize=11.5)
    ax.legend(ncol=4, fontsize=9, loc="upper left")
    ax.set_ylim(0, 100)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "bench_attack_bars.png", facecolor="white")
    plt.close(fig)

    # 3. DET-style trade-off curves (overall + unseen webcam/phone) from per-model APCER at several BPCERs
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=130)
    import pandas as _pd  # noqa: F401
    for ax, title, key in ((axes[0], "All test frames", "overall"), (axes[1], "Unseen webcam + phone cameras", "unseen")):
        for k, c in zip(sel, colors):
            curve = R["models"][k]["curves"][key]
            ax.plot(np.array(curve["bpcer"]) * 100, np.array(curve["apcer"]) * 100, label=SHORT[k], color=c,
                    lw=2.6 if k == "hybrid_ens" else 1.5)
        ax.set_xscale("log"), ax.set_yscale("log")
        ax.set_xlim(0.5, 100), ax.set_ylim(0.5, 100)
        ax.set_xlabel("Genuine users rejected, BPCER (%)"), ax.set_ylabel("Attacks accepted, APCER (%)")
        ax.set_title(title), ax.grid(alpha=0.3, which="both")
    axes[0].legend(fontsize=8.5)
    fig.suptitle("DET curves: every point is one threshold. Closer to the bottom-left is better.", fontsize=11.5)
    fig.tight_layout()
    fig.savefig(FIG / "bench_det_curves.png", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
