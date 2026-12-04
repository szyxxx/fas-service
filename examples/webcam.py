"""Live demo: webcam (or a video file) -> rolling 8-frame liveness check with an on-screen verdict.

    python examples/webcam.py                              # default camera
    python examples/webcam.py --source clip.mp4 --save out.mp4 --no-show

Every `--step` frames the last 8 frames are scored together with `predict_frames` (video thresholds).
Needs a GUI build of OpenCV (`pip install opencv-python`) for the window; `--no-show` works headless.
"""
from __future__ import annotations

import argparse
import collections
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sdk" / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fas_hybrid import FASHybrid  # noqa: E402
from quickstart import annotate  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="0", help="camera index or video file")
    ap.add_argument("--model", default=str(ROOT / "models" / "fas_hybrid_int8.onnx"), help="INT8 is fastest on CPU")
    ap.add_argument("--window", type=int, default=8, help="frames per decision")
    ap.add_argument("--step", type=int, default=4, help="re-score every N frames")
    ap.add_argument("--save", help="write the annotated stream to this .mp4")
    ap.add_argument("--no-show", action="store_true")
    a = ap.parse_args()

    fas = FASHybrid(a.model, ROOT / "models" / "face_detection_yunet_2023mar.onnx")
    cap = cv2.VideoCapture(int(a.source) if a.source.isdigit() else a.source)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {a.source}")
    buf: collections.deque = collections.deque(maxlen=a.window)
    result = {"verdict": "UNCERTAIN", "spoof_prob": None, "reasons": ["collecting_frames"], "face": None}
    writer, n = None, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        buf.append(frame)
        n += 1
        if len(buf) == a.window and n % a.step == 0:
            result = fas.predict_frames(list(buf))
            result["face"] = fas.predict(frame, check_quality=False)["face"]
        shown = annotate(frame, result)
        if a.save:
            if writer is None:
                h, w = shown.shape[:2]
                writer = cv2.VideoWriter(a.save, cv2.VideoWriter_fourcc(*"mp4v"), cap.get(cv2.CAP_PROP_FPS) or 25, (w, h))
            writer.write(shown)
        if not a.no_show:
            cv2.imshow("FAS hybrid (q to quit)", shown)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    cap.release()
    if writer is not None:
        writer.release()
    if not a.no_show:
        cv2.destroyAllWindows()
    print("last result:", {k: result.get(k) for k in ("verdict", "spoof_prob", "reasons")})


if __name__ == "__main__":
    main()
