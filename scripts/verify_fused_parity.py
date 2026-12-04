"""Parity: single-file fas_hybrid*.onnx + sdk/python/fas_hybrid.py  vs  FASPipeline (split models, same precision).

Samples up to N dev images per dataset (full original images that exist locally and decode), runs both paths
end-to-end (YuNet -> crops -> score -> verdict) with and without the quality gate, plus one 8-frame video,
and writes reports/fused_parity.json.

    uv run python scripts/verify_fused_parity.py [--per-dataset 40]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "sdk" / "python"))

from fas_hybrid import FASHybrid  # noqa: E402
from fas_service.config import load_settings  # noqa: E402
from fas_service.pipeline import FASPipeline  # noqa: E402

SUFFIX = {"fp32": "", "fp16": "_fp16", "int8": "_int8"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-dataset", type=int, default=40)
    ap.add_argument("--out", default=str(ROOT / "reports" / "fused_parity.json"))
    a = ap.parse_args()

    d = pd.read_parquet(ROOT / "data/cache/index_all.parquet")
    d = d[(d.split == "dev") & (d.face == 1) & (d.media == "image")]
    d = d[d.src.map(lambda p: Path(p).exists())]
    pick = pd.concat([g.sample(min(len(g), a.per_dataset), random_state=0) for _, g in d.groupby("dataset")])
    imgs, names = [], []
    for ds, src in zip(pick.dataset, pick.src):
        im = cv2.imread(src, cv2.IMREAD_COLOR)
        if im is not None:
            imgs.append(im)
            names.append(ds)
    report = {"split": "dev", "n_images_decoded": len(imgs), "datasets": pd.Series(names).value_counts().to_dict(),
              "precisions": {}}
    for prec, suf in SUFFIX.items():
        fused = ROOT / "models" / f"fas_hybrid{suf}.onnx"
        if not fused.exists():
            continue
        s = load_settings(ROOT / "config.yaml")
        for m in s.pad_models:
            if m.name.startswith("fas_"):
                m.path = f"models/{m.name}{suf}.onnx"
        pipe = FASPipeline(s)
        fas = FASHybrid(fused, ROOT / "models/face_detection_yunet_2023mar.onnx", providers=["CPUExecutionProvider"])
        dp, da, mism, mism_q, n = [], [], 0, 0, 0
        for img in imgs:
            try:
                r0 = pipe.check(img, check_quality=False)
            except ValueError:
                continue
            r1 = fas.predict(img, check_quality=False)
            dp.append(abs(r0.spoof_probability - r1["spoof_prob"]))
            da.append(max(abs(r0.attack_probs[c] - r1["attack_probs"][c]) for c in r0.attack_probs))
            mism += r0.verdict.value != r1["verdict"]
            mism_q += pipe.check(img).verdict.value != fas.predict(img)["verdict"]
            n += 1
        v0 = pipe.check_frames(imgs[:8], check_quality=False)
        v1 = fas.predict_frames(imgs[:8], check_quality=False)
        report["precisions"][prec] = {
            "reference": f"FASPipeline with fas_convnext_tiny_s15{suf}.onnx + fas_dinov2_s_s25{suf}.onnx + MiniFASNet V1SE",
            "n_images_scored": n,
            "max_abs_spoof_prob_diff": float(max(dp)),
            "mean_abs_spoof_prob_diff": float(np.mean(dp)),
            "max_abs_attack_prob_diff": float(max(da)),
            "verdict_mismatch_no_quality_gate": int(mism),
            "verdict_mismatch_with_quality_gate": int(mism_q),
            "video_8_frames_abs_spoof_prob_diff": abs(v0.spoof_probability - v1["spoof_prob"]),
            "video_verdict_match": v0.verdict.value == v1["verdict"],
        }
        print(prec, report["precisions"][prec], flush=True)
    Path(a.out).write_text(json.dumps(report, indent=2))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
