"""Run the single-file FAS model on an image (or a few frames of one person) and save an annotated copy.

    python examples/quickstart.py selfie.jpg                     # one frame
    python examples/quickstart.py f1.jpg f2.jpg f3.jpg f4.jpg    # several frames of one person (video mode)
    python examples/quickstart.py selfie.jpg --model models/fas_hybrid_int8.onnx --mode strict_security

Prints the result as JSON and writes <image>_fas.jpg next to the first image.
Needs only numpy, opencv-python(-headless) and onnxruntime (plus sdk/python/fas_hybrid.py).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sdk" / "python"))

from fas_hybrid import FASHybrid  # noqa: E402

COLORS = {"LIVE": (60, 170, 60), "SPOOF": (40, 40, 220), "UNCERTAIN": (0, 170, 240)}  # BGR


def annotate(img_bgr: np.ndarray, result: dict) -> np.ndarray:
    """Draw the face box and the verdict on a copy of the frame."""
    out = img_bgr.copy()
    h, w = out.shape[:2]
    s = max(h, w) / 1000.0
    color = COLORS[result["verdict"]]
    if result["spoof_prob"] is not None:
        label = f"{result['verdict']}  p(spoof)={result['spoof_prob']:.3f}"
    else:
        label = f"{result['verdict']}  retry: {', '.join(result['reasons'])}"
    f = result.get("face")
    if f:
        x, y, bw, bh = (int(round(v)) for v in (f["x"], f["y"], f["w"], f["h"]))
        cv2.rectangle(out, (x, y), (x + bw, y + bh), color, max(2, int(4 * s)))
    scale, thick = max(0.5, 1.1 * s), max(1, int(2.5 * s))
    (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    pad = int(10 * s) + 4
    cv2.rectangle(out, (0, 0), (min(w, tw + 2 * pad), th + base + 2 * pad), color, -1)
    cv2.putText(out, label, (pad, th + pad), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thick, cv2.LINE_AA)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+", help="one image, or several frames of the same person")
    ap.add_argument("--model", default=str(ROOT / "models" / "fas_hybrid_fp16.onnx"))
    ap.add_argument("--detector", default=str(ROOT / "models" / "face_detection_yunet_2023mar.onnx"))
    ap.add_argument("--mode", default="balanced", choices=["strict_security", "balanced", "ekyc_convenience"])
    a = ap.parse_args()

    fas = FASHybrid(a.model, a.detector, mode=a.mode)
    frames = [cv2.imread(p, cv2.IMREAD_COLOR) for p in a.images]
    if any(f is None for f in frames):
        raise SystemExit("could not read one of the images")

    if len(frames) == 1:
        result = fas.predict(frames[0])
    else:
        result = fas.predict_frames(frames)
        first = next((fr for fr in result["frames"] if fr.get("spoof_prob") is not None), None)
        result["face"] = None if first is None else fas.predict(frames[first["index"]], check_quality=False)["face"]

    print(json.dumps(result, indent=2, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else str(o)))
    src = Path(a.images[0])
    dst = src.with_name(src.stem + "_fas.jpg")
    cv2.imwrite(str(dst), annotate(frames[0], result))
    print(f"annotated image: {dst}", file=sys.stderr)


if __name__ == "__main__":
    main()
