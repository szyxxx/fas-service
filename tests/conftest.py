"""Shared test fixtures for FAS Service."""
from pathlib import Path
import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
SAMPLE_FACE_PATH = ROOT / "data/cache/crops/uq_pair/real_0001e96803--62457bc94ff454214e8af551__f00112.jpg"


@pytest.fixture
def sample_face_image() -> np.ndarray:
    """Return a real image known to contain a detectable face."""
    if SAMPLE_FACE_PATH.exists():
        img = cv2.imread(str(SAMPLE_FACE_PATH))
        if img is not None:
            return img
    # Fallback: create a 300x300 image
    return np.zeros((300, 300, 3), dtype=np.uint8)


@pytest.fixture
def blank_image() -> np.ndarray:
    """Return a blank image containing no face."""
    return np.zeros((300, 300, 3), dtype=np.uint8)



@pytest.fixture(scope="session")
def pipeline():
    """Shared production pipeline (config.yaml). Tests must not mutate it without monkeypatch."""
    from fas_service.pipeline import FASPipeline

    return FASPipeline.from_config(ROOT / "config.yaml")


def _perturbed_frames(img: np.ndarray, n: int) -> list[np.ndarray]:
    """n slightly different copies of `img` (brightness offset + sub-pixel shift)."""
    frames = []
    for i in range(n):
        m = np.float32([[1, 0, (i % 3) - 1], [0, 1, ((i + 1) % 3) - 1]])
        shifted = cv2.warpAffine(img, m, (img.shape[1], img.shape[0]), borderMode=cv2.BORDER_REPLICATE)
        frames.append(cv2.convertScaleAbs(shifted, alpha=1.0, beta=(i % 3) * 4 - 4))
    return frames


@pytest.fixture
def perturbed_frames(sample_face_image):
    """Factory: perturbed_frames(n) -> list of n slightly varying copies of the sample face."""
    return lambda n=3: _perturbed_frames(sample_face_image, n)


@pytest.fixture
def video_bytes(sample_face_image, tmp_path) -> bytes:
    """Tiny 6-frame synthetic video built from the sample face (mp4v, falling back to MJPG AVI)."""
    frames = _perturbed_frames(sample_face_image, 6)
    h, w = frames[0].shape[:2]
    for ext, fourcc in ((".mp4", "mp4v"), (".avi", "MJPG")):
        path = tmp_path / f"synthetic{ext}"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*fourcc), 5.0, (w, h))
        if not writer.isOpened():
            continue
        for f in frames:
            writer.write(f)
        writer.release()
        data = path.read_bytes() if path.exists() else b""
        if len(data) > 1000:
            return data
    pytest.skip("No usable OpenCV video codec (mp4v / MJPG) available")
