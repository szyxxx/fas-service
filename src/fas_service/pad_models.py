"""Pembungkus model PAD berformat ONNX. Semua model mengembalikan p(spoof) dalam [0, 1]."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import onnxruntime as ort

from .face import MODEL_DIR, context_crop, crop_scaled, square_box

ATTACK_CLASSES = ["live", "replay", "print", "print_cut", "paper_mask", "mask3d"]


def _session(path: str | Path, threads: int = 0, device: str = "auto") -> ort.InferenceSession:
    so = ort.SessionOptions()
    if threads:
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
    providers = ["CPUExecutionProvider"]
    if device in ("auto", "cuda") and "CUDAExecutionProvider" in ort.get_available_providers():
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ort.InferenceSession(str(path), sess_options=so, providers=providers)


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def _logsumexp(z: np.ndarray, axis: int = -1) -> np.ndarray:
    m = z.max(axis=axis, keepdims=True)
    return (m + np.log(np.exp(z - m).sum(axis=axis, keepdims=True))).squeeze(axis)


def prob_to_logit(p: float | np.ndarray, eps: float = 1e-6):
    """logit(p) dengan p dijepit ke [eps, 1 - eps]."""
    p = np.clip(p, eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def sigmoid(x: float | np.ndarray):
    """Sigmoid stabil secara numerik."""
    x = np.asarray(x, dtype=np.float64)
    out = np.where(x >= 0, 1.0 / (1.0 + np.exp(-np.abs(x))), np.exp(-np.abs(x)) / (1.0 + np.exp(-np.abs(x))))
    return out if out.ndim else float(out)


class MiniFASNet:
    """MiniFASNet (Silent-Face-Anti-Spoofing). Keluaran 3 kelas; indeks 1 = wajah asli."""

    def __init__(
        self,
        path: str | Path,
        scale: float,
        threads: int = 0,
        div255: bool = False,
        temperature: float = 1.0,
        bias: float = 0.0,
        device: str = "auto",
    ):
        self.sess = _session(path, threads, device)
        self.inp = self.sess.get_inputs()[0].name
        self.scale = scale
        self.div255 = div255
        self.temperature = temperature
        self.bias = bias

    def prep(self, img_bgr: np.ndarray, bbox) -> np.ndarray:
        crop = crop_scaled(img_bgr, bbox, self.scale)
        crop = cv2.resize(crop, (80, 80), interpolation=cv2.INTER_LINEAR)
        x = crop.astype(np.float32).transpose(2, 0, 1)
        return x / 255.0 if self.div255 else x

    def _forward(self, img_bgr: np.ndarray, bbox) -> np.ndarray:
        return self.sess.run(None, {self.inp: self.prep(img_bgr, bbox)[None]})[0]

    def probs(self, img_bgr: np.ndarray, bbox) -> np.ndarray:
        return _softmax(self._forward(img_bgr, bbox))[0]

    @staticmethod
    def _raw_logit(out: np.ndarray) -> float:
        """log(p_spoof / p_live) = logsumexp(kelas selain 1) - z[1]."""
        z = out[0].astype(np.float64)
        return float(_logsumexp(np.delete(z, 1)) - z[1])

    def _is_identity(self) -> bool:
        return self.temperature == 1.0 and self.bias == 0.0

    def calibrated_logit(self, img_bgr: np.ndarray, bbox) -> float:
        return self._raw_logit(self._forward(img_bgr, bbox)) / self.temperature + self.bias

    def spoof_prob(self, img_bgr: np.ndarray, bbox) -> float:
        if self._is_identity():
            return float(1.0 - self.probs(img_bgr, bbox)[1])
        return float(sigmoid(self.calibrated_logit(img_bgr, bbox)))

    def predict_detail(self, img_bgr: np.ndarray, bbox) -> tuple[float, float, Optional[dict[str, float]]]:
        """(p_spoof, logit terkalibrasi, attack_probs=None) dari satu kali inferensi."""
        out = self._forward(img_bgr, bbox)
        logit = self._raw_logit(out) / self.temperature + self.bias
        prob = float(1.0 - _softmax(out)[0][1]) if self._is_identity() else float(sigmoid(logit))
        return prob, float(logit), None


class AntiSpoofMN3:
    """anti-spoof-mn3 (OpenVINO Training Extensions), dilatih pada CelebA-Spoof. Keluaran [asli, spoof]."""

    MEAN = np.array([0.5931, 0.4690, 0.4229], np.float32).reshape(3, 1, 1)
    STD = np.array([0.2471, 0.2214, 0.2157], np.float32).reshape(3, 1, 1)

    def __init__(
        self,
        path: str | Path,
        threads: int = 0,
        scale: float = 1.0,
        square: bool = False,
        temperature: float = 1.0,
        bias: float = 0.0,
        device: str = "auto",
    ):
        self.sess = _session(path, threads, device)
        self.inp = self.sess.get_inputs()[0].name
        self.scale, self.square = scale, square
        self.temperature = temperature
        self.bias = bias

    def prep(self, img_bgr: np.ndarray, bbox) -> np.ndarray:
        crop = crop_scaled(img_bgr, square_box(bbox) if self.square else bbox, self.scale)
        crop = cv2.resize(crop, (128, 128), interpolation=cv2.INTER_CUBIC)
        x = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32).transpose(2, 0, 1) / 255.0
        return (x - self.MEAN) / self.STD

    def _forward(self, img_bgr: np.ndarray, bbox) -> np.ndarray:
        return self.sess.run(None, {self.inp: self.prep(img_bgr, bbox)[None]})[0][0]

    @staticmethod
    def _is_prob(out: np.ndarray) -> bool:
        return abs(float(out.sum()) - 1.0) < 1e-3 and out.min() >= 0

    @classmethod
    def _p_spoof(cls, out: np.ndarray) -> float:
        p = out if cls._is_prob(out) else _softmax(out)
        return float(p[1])

    @classmethod
    def _raw_logit(cls, out: np.ndarray) -> float:
        if cls._is_prob(out):
            return float(prob_to_logit(float(out[1])))
        z = out.astype(np.float64)
        return float(z[1] - _logsumexp(np.delete(z, 1)))

    def _is_identity(self) -> bool:
        return self.temperature == 1.0 and self.bias == 0.0

    def calibrated_logit(self, img_bgr: np.ndarray, bbox) -> float:
        return self._raw_logit(self._forward(img_bgr, bbox)) / self.temperature + self.bias

    def spoof_prob(self, img_bgr: np.ndarray, bbox) -> float:
        if self._is_identity():
            return self._p_spoof(self._forward(img_bgr, bbox))
        return float(sigmoid(self.calibrated_logit(img_bgr, bbox)))

    def predict_detail(self, img_bgr: np.ndarray, bbox) -> tuple[float, float, Optional[dict[str, float]]]:
        """(p_spoof, logit terkalibrasi, attack_probs=None) dari satu kali inferensi."""
        out = self._forward(img_bgr, bbox)
        logit = self._raw_logit(out) / self.temperature + self.bias
        prob = self._p_spoof(out) if self._is_identity() else float(sigmoid(logit))
        return prob, float(logit), None


class TimmONNX:
    """Model timm hasil ekspor ONNX (batch dinamis).

    Bentuk keluaran yang didukung (tanpa softmax di dalam graf):
      * satu keluaran `[B]`/`[B,1]`  -> logit spoof;
      * `[B,2]`                      -> [live, spoof] -> logit = z1 - z0;
      * `[B,6]`                      -> ATTACK_CLASSES -> logit = logsumexp(z[1:]) - z0, plus attack_probs;
      * dua keluaran                 -> (logit spoof `[B]`/`[B,1]`, logit kelas serangan `[B,6]`).
    """

    def __init__(
        self,
        path: str | Path,
        scale: float = 1.5,
        input_size: int = 224,
        color_order: str = "RGB",
        crop_mode: str = "context",
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
        threads: int = 0,
        device: str = "auto",
        temperature: float = 1.0,
        bias: float = 0.0,
    ):
        self.sess = _session(path, threads, device)
        self.inp = self.sess.get_inputs()[0].name
        self.scale = scale
        self.input_size = input_size
        self.color_order = color_order
        self.crop_mode = crop_mode
        self.mean = np.asarray(mean, np.float32).reshape(3, 1, 1)
        self.std = np.asarray(std, np.float32).reshape(3, 1, 1)
        self.temperature = temperature
        self.bias = bias

    def prep(self, img_bgr: np.ndarray, bbox) -> np.ndarray:
        if self.crop_mode == "context":
            crop = context_crop(img_bgr, bbox, self.scale, self.input_size)
        elif self.crop_mode == "scaled_rect":
            crop = crop_scaled(img_bgr, bbox, self.scale, self.input_size)
        elif self.crop_mode == "scaled_square":
            crop = crop_scaled(img_bgr, square_box(bbox), self.scale, self.input_size)
        else:
            raise ValueError(f"Unknown crop_mode: {self.crop_mode}")
        if self.color_order == "RGB":
            crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        x = crop.astype(np.float32).transpose(2, 0, 1) / 255.0
        return ((x - self.mean) / self.std).astype(np.float32)

    def predict_batch(
        self, images_and_bboxes: list[tuple[np.ndarray, tuple]]
    ) -> tuple[np.ndarray, Optional[np.ndarray]]:
        """Forward satu batch. Mengembalikan (raw_spoof_logits [B], attack_probs [B, 6] | None)."""
        if not images_and_bboxes:
            return np.zeros((0,), np.float64), None
        batch = np.stack([self.prep(img, bbox) for img, bbox in images_and_bboxes]).astype(np.float32)
        outs = self.sess.run(None, {self.inp: batch})
        b = batch.shape[0]
        first = np.asarray(outs[0], np.float64)

        if len(outs) >= 2:
            attack_logits = np.asarray(outs[1], np.float64).reshape(b, -1)
            return first.reshape(b), _softmax(attack_logits)

        if first.ndim == 1 or (first.ndim == 2 and first.shape[1] == 1):
            return first.reshape(b), None
        if first.ndim == 2 and first.shape[1] == 2:
            return first[:, 1] - first[:, 0], None
        if first.ndim == 2 and first.shape[1] == len(ATTACK_CLASSES):
            logit = _logsumexp(first[:, 1:], axis=-1) - first[:, 0]
            return logit, _softmax(first)
        raise ValueError(f"Unsupported timm ONNX output shape: {first.shape}")

    def spoof_logit(self, img_bgr: np.ndarray, bbox) -> float:
        """Logit spoof mentah (sebelum temperature/bias)."""
        logits, _ = self.predict_batch([(img_bgr, bbox)])
        return float(logits[0])

    def calibrated(self, raw_logit: float | np.ndarray):
        return raw_logit / self.temperature + self.bias

    def calibrated_logit(self, img_bgr: np.ndarray, bbox) -> float:
        return float(self.calibrated(self.spoof_logit(img_bgr, bbox)))

    def spoof_prob(self, img_bgr: np.ndarray, bbox) -> float:
        return float(sigmoid(self.calibrated_logit(img_bgr, bbox)))

    def predict_detail(self, img_bgr: np.ndarray, bbox) -> tuple[float, float, Optional[dict[str, float]]]:
        """(p_spoof, logit terkalibrasi, attack_probs | None) dari satu kali inferensi."""
        logits, attack = self.predict_batch([(img_bgr, bbox)])
        logit = float(self.calibrated(logits[0]))
        attack_dict = (
            {c: float(v) for c, v in zip(ATTACK_CLASSES, attack[0])} if attack is not None else None
        )
        return float(sigmoid(logit)), logit, attack_dict


def load_baselines(threads: int = 0) -> dict:
    return {
        "minifas_v2": MiniFASNet(MODEL_DIR / "2.7_80x80_MiniFASNetV2.onnx", 2.7, threads),
        "minifas_v1se": MiniFASNet(MODEL_DIR / "4_0_0_80x80_MiniFASNetV1SE.onnx", 4.0, threads),
        "mn3": AntiSpoofMN3(MODEL_DIR / "anti-spoof-mn3.onnx", threads),
    }
