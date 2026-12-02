"""Ekspor checkpoint FASNet ke ONNX (batch dinamis) lalu verifikasi paritas + TimmONNX + latensi CPU.

Keluaran ONNX: `liveness_logit` [B,1] (logit p(spoof)) dan `attack_logits` [B,6] (ATTACK_CLASSES).
Contoh: uv run python scripts/export_onnx.py reports/runs/fas_convnext_tiny_s15/best.pt models/fas_convnext_tiny_s15.onnx
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import timm.layers
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

timm.layers.set_fused_attn(False)  # HARUS sebelum FASNet dibuat: ViT memakai attention standar yang bisa diekspor

from train import FASNet, LoRALinear  # noqa: E402


class ExportWrapper(nn.Module):
    def __init__(self, model: FASNet):
        super().__init__()
        self.m = model

    def forward(self, x: torch.Tensor):
        o = self.m(x)
        return o["live_logit"], o["attack_logits"]


def load_model(ckpt_path: str) -> tuple[FASNet, dict]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    a = ck["args"]
    model = FASNet(a["arch"], a["res"], 0.0, a.get("lora_rank", 0), a.get("lora_alpha", 16.0), a.get("unfreeze_last_blocks", 4), 0.0, pretrained=False)
    print("load_state_dict:", model.load_state_dict(ck["state"], strict=True))
    model.merge_lora()
    assert not any(isinstance(m, LoRALinear) for m in model.modules()), "LoRALinear masih ada setelah merge"
    return model.eval().cpu().float(), ck


def export(model: FASNet, out: Path, res: int, opset: int = 17) -> str:
    wrap = ExportWrapper(model).eval()
    dummy = torch.randn(2, 3, res, res)
    kw = dict(input_names=["input"], output_names=["liveness_logit", "attack_logits"], opset_version=opset,
              dynamic_axes={"input": {0: "batch"}, "liveness_logit": {0: "batch"}, "attack_logits": {0: "batch"}})
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        with torch.no_grad():
            torch.onnx.export(wrap, dummy, str(out), dynamo=False, **kw)
        mode = "torchscript (dynamo=False)"
    except Exception as e:  # noqa: BLE001
        print("ekspor dynamo=False gagal:", repr(e)[:300], "-> coba dynamo=True")
        with torch.no_grad():
            torch.onnx.export(wrap, (dummy,), str(out), dynamo=True, **{k: v for k, v in kw.items() if k != "dynamic_axes"},
                              dynamic_shapes={"x": {0: torch.export.Dim("batch")}})
        mode = "dynamo=True"
    # satukan data eksternal (bila ada) ke satu berkas agar `.onnx` mandiri
    m = onnx.load(str(out), load_external_data=True)
    onnx.save(m, str(out), save_as_external_data=False)
    for ext in out.parent.glob(out.name + ".data"):
        ext.unlink()
    onnx.checker.check_model(str(out))
    return mode


def parity(model: FASNet, onnx_path: Path, res: int) -> dict:
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    wrap = ExportWrapper(model).eval()
    res_d = {}
    for B in (1, 4):
        torch.manual_seed(B)
        x = torch.randn(B, 3, res, res)
        with torch.no_grad():
            t0, t1 = wrap(x)
        o0, o1 = sess.run(None, {"input": x.numpy()})
        d0 = float(np.abs(t0.numpy() - o0).max())
        d1 = float(np.abs(t1.numpy() - o1).max())
        print(f"  parity B={B}: liveness_logit max|diff|={d0:.3e}  attack_logits max|diff|={d1:.3e}  shapes {o0.shape} {o1.shape}")
        assert max(d0, d1) < 1e-3, f"paritas gagal B={B}: {max(d0, d1)}"
        res_d[B] = max(d0, d1)
    return res_d


def timm_onnx_check(onnx_path: Path, ck: dict) -> None:
    sys.path.insert(0, str(ROOT / "src"))
    import cv2
    from fas_service.pad_models import ATTACK_CLASSES, TimmONNX

    a = ck["args"]
    df = pd.read_parquet(ROOT / "data/cache/index_all.parquet")
    df = df[(df.face == 1) & (df.split == "dev")]
    pad = TimmONNX(onnx_path, scale=a["scale"], input_size=a["res"], mean=tuple(ck["mean"]), std=tuple(ck["std"]), threads=0, device="cpu")
    for lab, name in ((0, "live"), (1, "spoof")):
        r = df[df.label == lab].iloc[0]
        img = cv2.imread(str(ROOT / "data/cache/crops" / r.dataset / f"{r.uid}.jpg"))
        n = img.shape[0]  # crop cache = konteks 3,0x; wajah di tengah -> bbox sintetik yang membentuk ulang konteks yang sama
        face = n / 3.0
        bbox = (n / 2 - face / 2, n / 2 - face / 2, face, face)
        p, logit, att = pad.predict_detail(img, bbox)
        print(f"  TimmONNX {name} ({r.dataset}/{r.uid}): p_spoof={p:.4f} logit={logit:.3f} attack={ {k: round(v, 3) for k, v in att.items()} if att else None}")
        assert att is not None and list(att) == ATTACK_CLASSES


def latency(onnx_path: Path, res: int, n_iter: int = 20) -> dict:
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    out = {}
    for B in (1, 8):
        x = np.random.randn(B, 3, res, res).astype(np.float32)
        for _ in range(3):
            sess.run(None, {"input": x})
        ts = []
        for _ in range(n_iter):
            t = time.perf_counter()
            sess.run(None, {"input": x})
            ts.append((time.perf_counter() - t) * 1000)
        out[B] = (float(np.median(ts)), float(np.percentile(ts, 90)))
        print(f"  CPU latency B={B}: median {out[B][0]:.1f} ms  p90 {out[B][1]:.1f} ms  ({out[B][0] / B:.1f} ms/img)")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("out")
    ap.add_argument("--opset", type=int, default=17)
    a = ap.parse_args()
    out = Path(a.out)
    model, ck = load_model(a.ckpt)
    res = ck["args"]["res"]
    print(f"ckpt: {a.ckpt}  arch={ck['args']['arch']}  dev sel={ck['dev']['sel']:.4f}")
    mode = export(model, out, res, a.opset)
    print(f"exported -> {out}  [{mode}]  size {out.stat().st_size / 1e6:.2f} MB")
    parity(model, out, res)
    timm_onnx_check(out, ck)
    latency(out, res)


if __name__ == "__main__":
    main()
