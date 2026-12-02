"""Ekspor checkpoint FASNet ke ONNX (batch dinamis, FP32/FP16/INT8) lalu verifikasi paritas + TimmONNX + latensi CPU.

Keluaran ONNX: `liveness_logit` [B,1] (logit p(spoof)) dan `attack_logits` [B,6] (ATTACK_CLASSES).
Contoh:
  uv run python scripts/export_onnx.py reports/runs/fas_convnext_tiny_s15/best.pt models/fas_convnext_tiny_s15.onnx
  uv run python scripts/export_onnx.py reports/runs/fas_convnext_tiny_s15/best.pt models/fas_convnext_tiny_s15.onnx --precision all
"""
from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quant_pre_process, quantize_dynamic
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


def variant_path(base_onnx: Path, precision: str) -> Path:
    if precision == "fp32":
        return base_onnx
    return base_onnx.with_name(f"{base_onnx.stem}_{precision}{base_onnx.suffix}")


def _save_single_file(model_proto: onnx.ModelProto, dst_onnx: Path) -> None:
    dst_onnx.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model_proto, str(dst_onnx), save_as_external_data=False)
    for ext in dst_onnx.parent.glob(dst_onnx.name + ".data"):
        ext.unlink()
    onnx.checker.check_model(str(dst_onnx))


def convert_weights_fp16(src_onnx: Path, dst_onnx: Path, min_elements: int = 256) -> int:
    """Store >=2D FP32 initializers in IEEE FP16 and prepend Cast->FP32 nodes for universal EP compatibility."""
    m = onnx.load(str(src_onnx), load_external_data=True)
    cast_nodes: list[onnx.NodeProto] = []
    converted_names: set[str] = set()
    used_names = {i.name for i in m.graph.initializer} | {i.name for i in m.graph.input}
    for n in m.graph.node:
        used_names.update(n.input)
        used_names.update(n.output)

    f16_max = float(np.finfo(np.float16).max)
    new_inits: list[onnx.TensorProto] = []
    converted_count = 0
    for init in m.graph.initializer:
        if init.data_type == TensorProto.FLOAT:
            arr = numpy_helper.to_array(init)
            if arr.ndim >= 2 and arr.size >= min_elements and np.isfinite(arr).all():
                fp16_name = f"{init.name}__fp16"
                while fp16_name in used_names:
                    fp16_name += "_"
                used_names.add(fp16_name)
                arr16 = np.clip(arr, -f16_max, f16_max).astype(np.float16)
                new_inits.append(numpy_helper.from_array(arr16, name=fp16_name))
                cast_nodes.append(
                    helper.make_node(
                        "Cast",
                        inputs=[fp16_name],
                        outputs=[init.name],
                        to=TensorProto.FLOAT,
                        name=f"Cast_{init.name}__from_fp16",
                    )
                )
                converted_names.add(init.name)
                converted_count += 1
                continue
        new_inits.append(init)

    if converted_names:
        kept_inputs = [inp for inp in m.graph.input if inp.name not in converted_names]
        del m.graph.input[:]
        m.graph.input.extend(kept_inputs)

    del m.graph.initializer[:]
    m.graph.initializer.extend(new_inits)
    existing_nodes = list(m.graph.node)
    del m.graph.node[:]
    m.graph.node.extend(cast_nodes + existing_nodes)
    _save_single_file(m, dst_onnx)
    return converted_count


def convert_weights_int8(
    src_onnx: Path,
    dst_onnx: Path,
    op_types: list[str] | None = None,
    weight_type: QuantType = QuantType.QInt8,
) -> None:
    """Apply ORT shape pre-processing + per-channel dynamic INT8 quantization."""
    effective_ops = ["MatMul", "Gemm"] if op_types is None else op_types
    dst_onnx.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmpdir:
        pre_path = Path(tmpdir) / f"{src_onnx.stem}_pre.onnx"
        quant_pre_process(input_model=str(src_onnx), output_model_path=str(pre_path))
        quantize_dynamic(
            model_input=str(pre_path),
            model_output=str(dst_onnx),
            op_types_to_quantize=effective_ops,
            per_channel=True,
            weight_type=weight_type,
        )
    onnx.checker.check_model(str(dst_onnx))


def parity(model: FASNet, onnx_path: Path, res: int, tol: float | None = 1e-3) -> dict:
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    wrap = ExportWrapper(model).eval()
    res_d = {}
    for B in (1, 4):
        torch.manual_seed(B)
        x = torch.randn(B, 3, res, res)
        with torch.no_grad():
            t0, t1 = wrap(x)
        o0, o1 = sess.run(None, {"input": x.numpy()})
        assert np.isfinite(o0).all() and np.isfinite(o1).all(), f"non-finite output at B={B}"
        d0 = float(np.abs(t0.numpy() - o0).max())
        d1 = float(np.abs(t1.numpy() - o1).max())
        m0 = float(np.abs(t0.numpy() - o0).mean())
        print(
            f"  parity B={B}: liveness_logit max|diff|={d0:.3e} mean|diff|={m0:.3e}  "
            f"attack_logits max|diff|={d1:.3e}  shapes {o0.shape} {o1.shape}"
        )
        if tol is not None:
            assert max(d0, d1) < tol, f"paritas gagal B={B}: {max(d0, d1)} >= {tol}"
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


def _verify_variant(model: FASNet, ck: dict, path: Path, res: int, tol: float | None) -> None:
    parity(model, path, res, tol=tol)
    timm_onnx_check(path, ck)
    latency(path, res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("out")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--precision", choices=["fp32", "fp16", "int8", "all"], default="fp32")
    ap.add_argument("--overwrite-fp32", action="store_true", help="Re-export base FP32 ONNX even when it already exists")
    ap.add_argument(
        "--int8-op-types",
        nargs="+",
        default=None,
        help="Operator types for ORT dynamic INT8 quantization (default: MatMul Gemm, skipping slow ConvInteger depthwise kernels)",
    )
    ap.add_argument(
        "--int8-weight-type",
        choices=["qint8", "quint8"],
        default="qint8",
        help="Quantized weight data type for dynamic INT8 export (default: qint8)",
    )
    a = ap.parse_args()
    out = Path(a.out)
    model, ck = load_model(a.ckpt)
    res = ck["args"]["res"]
    print(f"ckpt: {a.ckpt}  arch={ck['args']['arch']}  dev sel={ck['dev']['sel']:.4f}")

    precisions = ["fp32", "fp16", "int8"] if a.precision == "all" else [a.precision]
    need_fp32_export = a.overwrite_fp32 or not out.exists() or (a.precision == "fp32")
    if need_fp32_export:
        mode = export(model, out, res, a.opset)
        print(f"exported -> {out}  [{mode}]  size {out.stat().st_size / 1e6:.2f} MB")
    else:
        print(f"using existing FP32 -> {out}  size {out.stat().st_size / 1e6:.2f} MB")

    if "fp32" in precisions:
        print("\n=== Verifying FP32 ===")
        _verify_variant(model, ck, out, res, tol=1e-3)

    if "fp16" in precisions:
        fp16_out = variant_path(out, "fp16")
        n_conv = convert_weights_fp16(out, fp16_out)
        print(f"\n=== Exported FP16 -> {fp16_out}  ({n_conv} weight tensors, size {fp16_out.stat().st_size / 1e6:.2f} MB) ===")
        _verify_variant(model, ck, fp16_out, res, tol=2e-2)

    if "int8" in precisions:
        int8_out = variant_path(out, "int8")
        wtype = QuantType.QInt8 if a.int8_weight_type == "qint8" else QuantType.QUInt8
        convert_weights_int8(out, int8_out, op_types=a.int8_op_types, weight_type=wtype)
        print(
            f"\n=== Exported INT8 -> {int8_out}  (weight={a.int8_weight_type}, ops={a.int8_op_types or ['MatMul', 'Gemm']}, "
            f"size {int8_out.stat().st_size / 1e6:.2f} MB) ==="
        )
        _verify_variant(model, ck, int8_out, res, tol=None)


if __name__ == "__main__":
    main()
