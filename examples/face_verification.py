"""How to put the FAS model in front of 1:1 face verification (eKYC selfie check / face login).

    python examples/face_verification.py --selfie frame1.jpg frame2.jpg ... --reference id_photo.jpg

The face matcher is YOUR existing one: replace `match_faces()` below. The point of this file is the
decision logic around it:

  1. Liveness first, on the same full-resolution frames you will match on.
  2. SPOOF       -> reject (log it, it is an attack attempt).
     UNCERTAIN   -> ask the user to retry, with a message based on `reasons`.
     LIVE        -> only now run face matching.
  3. Accept only if LIVE and the face matches.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sdk" / "python"))

from fas_hybrid import FASHybrid  # noqa: E402

RETRY_MESSAGES = {
    "no_face": "We could not see your face. Look straight at the camera.",
    "face_too_small": "Move a little closer to the camera.",
    "too_blurry": "Hold the phone still.",
    "too_dark": "Find better lighting.",
    "too_bright": "Avoid strong light behind or on your face.",
    "excessive_roll": "Keep your head upright.",
    "excessive_yaw": "Look straight at the camera.",
    "multi_face": "Make sure only you are in the frame.",
    "insufficient_valid_frames": "Please try again and hold still for a second.",
}
MAX_ATTEMPTS = 3


def match_faces(selfie_bgr: np.ndarray, face_box: dict, reference_bgr: np.ndarray) -> tuple[bool, float]:
    """PLACEHOLDER: call your face-recognition model here (ArcFace, your vendor SDK, ...).

    Use `face_box` (x, y, w, h in selfie pixels) from the FAS result so both steps look at the same face.
    """
    raise NotImplementedError("plug in your face matcher")


def verify(fas: FASHybrid, selfie_frames: list[np.ndarray], reference_bgr: np.ndarray, attempt: int = 1) -> dict:
    live = fas.predict_frames(selfie_frames) if len(selfie_frames) > 1 else fas.predict(selfie_frames[0])

    if live["verdict"] == "SPOOF":
        return {"decision": "REJECT", "why": "presentation_attack", "spoof_prob": live["spoof_prob"]}

    if live["verdict"] == "UNCERTAIN":
        reason = (live["reasons"] or ["borderline_score"])[0]
        if attempt >= MAX_ATTEMPTS:
            return {"decision": "MANUAL_REVIEW", "why": reason, "spoof_prob": live["spoof_prob"]}
        return {"decision": "RETRY", "why": reason,
                "message": RETRY_MESSAGES.get(reason, "Please try again."), "spoof_prob": live["spoof_prob"]}

    # LIVE: match on a frame that passed liveness, using the same face box
    if "frames" in live:
        idx = next(f["index"] for f in live["frames"] if f.get("verdict") is not None)
        frame = selfie_frames[idx]
        face = fas.predict(frame, check_quality=False)["face"]
    else:
        frame, face = selfie_frames[0], live["face"]
    is_match, similarity = match_faces(frame, face, reference_bgr)
    return {"decision": "ACCEPT" if is_match else "REJECT", "why": "match" if is_match else "face_mismatch",
            "similarity": similarity, "spoof_prob": live["spoof_prob"]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selfie", nargs="+", required=True, help="1 frame, or 2-16 frames of the same capture")
    ap.add_argument("--reference", required=True, help="ID / enrolment photo")
    ap.add_argument("--model", default=str(ROOT / "models" / "fas_hybrid_fp16.onnx"))
    a = ap.parse_args()
    fas = FASHybrid(a.model, ROOT / "models" / "face_detection_yunet_2023mar.onnx")
    frames = [cv2.imread(p, cv2.IMREAD_COLOR) for p in a.selfie]
    print(verify(fas, frames, cv2.imread(a.reference, cv2.IMREAD_COLOR)))


if __name__ == "__main__":
    main()
