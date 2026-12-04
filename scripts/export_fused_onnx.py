"""Fuse the whole `hybrid_ens` PAD ensemble into ONE self-contained ONNX file.

    ConvNeXt-Tiny (1.5x) + DINOv2-Small (2.5x) + MiniFASNet V1SE (4.0x)
    + input normalisation + per-model Platt calibration + logit stacking + sigmoid
    + weighted attack-type head
    -> models/fas_hybrid[_fp16|_int8].onnx

Graph contract (see docs/MODEL_CARD.md):
  inputs  crop_s15 uint8 [N,224,224,3] RGB   context_crop(scale=1.5, 224)
          crop_s25 uint8 [N,224,224,3] RGB   context_crop(scale=2.5, 224)
          crop_s40 uint8 [N, 80, 80,3] RGB   Silent-Face crop_scaled(scale=4.0) -> 80x80
  outputs spoof_prob   float32 [N]    p(spoof) after calibration + stacking
          spoof_logit  float32 [N]    logit of spoof_prob
          model_logits float32 [N,3]  calibrated logits (convnext_s15, dinov2_s25, minifas_s40)
          attack_probs float32 [N,6]  live, replay, print, print_cut, paper_mask, mask3d

Calibration, stacking weights and operating points are read from config.yaml (single source of
truth) and also embedded in the ONNX metadata (`fas.spec`), so the file carries its own thresholds.

Examples:
  uv run python scripts/export_fused_onnx.py                      # fp32 + fp16 + int8
  uv run python scripts/export_fused_onnx.py --precision fp16
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, compose, helper, numpy_helper, version_converter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fas_service.config import load_settings  # noqa: E402
from fas_service.pad_models import ATTACK_CLASSES  # noqa: E402

SPEC_VERSION = "1.0.0"
OPSET = 17
IR_VERSION = 8  # opset 17 needs IR >= 8; keep it low for older runtimes
SUFFIX = {"fp32": "", "fp16": "_fp16", "int8": "_int8"}
MODEL_ORDER = ["fas_convnext_tiny_s15", "fas_dinov2_s_s25", "minifas_v1se"]
INPUTS = {  # graph input name -> (pad model name, H, W)
    "crop_s15": ("fas_convnext_tiny_s15", 224, 224),
    "crop_s25": ("fas_dinov2_s_s25", 224, 224),
    "crop_s40": ("minifas_v1se", 80, 80),
}


def variant(path: Path, precision: str) -> Path:
    return path.with_name(path.stem + SUFFIX[precision] + path.suffix)


def _main_opset(m: onnx.ModelProto) -> int:
    return next(o.version for o in m.opset_import if o.domain in ("", "ai.onnx"))


def load_timm(path: Path, prefix: str) -> onnx.ModelProto:
    m = onnx.load(str(path))
    if _main_opset(m) != OPSET:
        raise SystemExit(f"{path.name}: expected opset {OPSET}, got {_main_opset(m)}")
    return compose.add_prefix(m, prefix)


def load_minifas(path: Path, prefix: str) -> onnx.ModelProto:
    """MiniFASNet ships with batch=1 hard-coded (input dim + Reshape [1,-1]); make batch dynamic."""
    m = onnx.load(str(path))
    for node in m.graph.node:
        if node.op_type == "Constant":
            arr = numpy_helper.to_array(node.attribute[0].t)
            if arr.dtype == np.int64 and arr.tolist() == [1, -1]:
                node.attribute[0].t.CopyFrom(numpy_helper.from_array(np.array([0, -1], np.int64), node.output[0]))
    for v in list(m.graph.input) + list(m.graph.output):
        v.type.tensor_type.shape.dim[0].dim_param = "batch"
    del m.graph.value_info[:]
    if _main_opset(m) < OPSET:
        m = version_converter.convert_version(m, OPSET)
    return compose.add_prefix(m, prefix)


def build(settings, precision: str, out: Path) -> onnx.ModelProto:
    cfg = {m.name: m for m in settings.pad_models}
    missing = [n for n in MODEL_ORDER if n not in cfg or not cfg[n].enabled]
    if missing:
        raise SystemExit(f"config.yaml lacks enabled pad_models: {missing}")
    if settings.ensemble.strategy != "logit_stacking":
        raise SystemExit("export_fused_onnx expects ensemble.strategy == logit_stacking")

    def model_path(name: str) -> Path:
        p = Path(cfg[name].path)
        p = p if p.is_absolute() else ROOT / p
        # config.yaml may point at any precision; strip a known suffix and re-apply the requested one
        stem = p.stem.removesuffix("_fp16").removesuffix("_int8")
        base = p.with_name(stem + p.suffix)
        return variant(base, precision) if name != "minifas_v1se" else p  # MiniFAS (1.7 MB) stays FP32

    subs = {
        "fas_convnext_tiny_s15": load_timm(model_path("fas_convnext_tiny_s15"), "cnx/"),
        "fas_dinov2_s_s25": load_timm(model_path("fas_dinov2_s_s25"), "dino/"),
        "minifas_v1se": load_minifas(model_path("minifas_v1se"), "mfas/"),
    }

    nodes: list[onnx.NodeProto] = []
    inits: list[onnx.TensorProto] = []

    made: set[str] = set()

    def const(name: str, value, dtype=np.float32) -> str:
        if name not in made:
            made.add(name)
            inits.append(numpy_helper.from_array(np.asarray(value, dtype), name))
        return name

    def node(op: str, inputs: list[str], output: str, **attrs) -> str:
        nodes.append(helper.make_node(op, inputs, [output], name=output, **attrs))
        return output

    # ── preprocessing: uint8 NHWC RGB -> model input ──
    for inp, (name, _, _) in INPUTS.items():
        sub = subs[name]
        sub_in = sub.graph.input[0].name
        x = node("Cast", [inp], f"pre/{inp}/f32", to=TensorProto.FLOAT)
        if name == "minifas_v1se":  # MiniFASNet: BGR, raw 0..255, NCHW
            x = node("Gather", [x, const("pre/bgr_idx", [2, 1, 0], np.int64)], f"pre/{inp}/bgr", axis=3)
            node("Transpose", [x], sub_in, perm=[0, 3, 1, 2])
        else:  # timm: RGB, /255, ImageNet mean/std, NCHW (same op order as TimmONNX.prep)
            m = cfg[name]
            x = node("Transpose", [x], f"pre/{inp}/nchw", perm=[0, 3, 1, 2])
            x = node("Div", [x, const("pre/255", 255.0)], f"pre/{inp}/01")
            x = node("Sub", [x, const(f"pre/{inp}/mean", np.reshape(m.mean, (1, 3, 1, 1)))], f"pre/{inp}/centered")
            node("Div", [x, const(f"pre/{inp}/std", np.reshape(m.std, (1, 3, 1, 1)))], sub_in)

    # ── sub-models ──
    for sub in subs.values():
        nodes.extend(sub.graph.node)
        inits.extend(sub.graph.initializer)

    # ── raw spoof logits [N] ──
    out_of = {n: [o.name for o in subs[n].graph.output] for n in subs}
    axes1 = const("post/axes1", [1], np.int64)
    raw = {}
    for n in ("fas_convnext_tiny_s15", "fas_dinov2_s_s25"):
        raw[n] = node("Squeeze", [out_of[n][0], axes1], f"post/{n}/raw")  # liveness_logit [N,1] = spoof logit
    mf = out_of["minifas_v1se"][0]  # [N,3], index 1 = live; raw = logsumexp(z0, z2) - z1
    spoof_z = node("Gather", [mf, const("post/mfas/spoof_idx", [0, 2], np.int64)], "post/mfas/spoof_z", axis=1)
    lse = node("ReduceLogSumExp", [spoof_z], "post/mfas/lse", axes=[1], keepdims=0)
    live_z = node("Gather", [mf, const("post/mfas/live_idx", 1, np.int64)], "post/mfas/live_z", axis=1)
    raw["minifas_v1se"] = node("Sub", [lse, live_z], "post/minifas_v1se/raw")

    # ── Platt calibration: cal = raw / T + b ──
    cal = []
    for n in MODEL_ORDER:
        t = node("Div", [raw[n], const(f"post/{n}/T", cfg[n].temperature)], f"post/{n}/scaled")
        c = node("Add", [t, const(f"post/{n}/b", cfg[n].bias)], f"post/{n}/cal")
        cal.append(node("Unsqueeze", [c, axes1], f"post/{n}/cal2d"))
    model_logits = node("Concat", cal, "model_logits", axis=1)

    # ── logit stacking + sigmoid ──
    w = [cfg[n].weight for n in MODEL_ORDER]
    zw = node("MatMul", [model_logits, const("post/stack_w", w)], "post/stack_wz")
    z = node("Add", [zw, const("post/stack_b", settings.ensemble.stacking_bias)], "spoof_logit")
    node("Sigmoid", [z], "spoof_prob")

    # ── attack head: weight-normalised mean of the two timm softmaxes (as FASPipeline) ──
    wc, wd = cfg["fas_convnext_tiny_s15"].weight, cfg["fas_dinov2_s_s25"].weight
    acc = []
    for n, wt in (("fas_convnext_tiny_s15", wc / (wc + wd)), ("fas_dinov2_s_s25", wd / (wc + wd))):
        sm = node("Softmax", [out_of[n][1]], f"post/{n}/attack_sm", axis=-1)
        acc.append(node("Mul", [sm, const(f"post/{n}/attack_w", wt)], f"post/{n}/attack_w_sm"))
    node("Add", acc, "attack_probs")

    def tin(name, h, w):
        return helper.make_tensor_value_info(name, TensorProto.UINT8, ["N", h, w, 3])

    graph = helper.make_graph(
        nodes,
        "fas_hybrid",
        [tin(i, h, w) for i, (_, h, w) in INPUTS.items()],
        [
            helper.make_tensor_value_info("spoof_prob", TensorProto.FLOAT, ["N"]),
            helper.make_tensor_value_info("spoof_logit", TensorProto.FLOAT, ["N"]),
            helper.make_tensor_value_info("model_logits", TensorProto.FLOAT, ["N", 3]),
            helper.make_tensor_value_info("attack_probs", TensorProto.FLOAT, ["N", len(ATTACK_CLASSES)]),
        ],
        initializer=inits,
    )
    opsets: dict[str, int] = {"": OPSET}
    for sub in subs.values():
        for o in sub.opset_import:
            d = "" if o.domain == "ai.onnx" else o.domain
            opsets[d] = max(opsets.get(d, 0), o.version)
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid(d, v) for d, v in sorted(opsets.items())],
        producer_name="fas-service",
        producer_version=SPEC_VERSION,
        doc_string="FAS hybrid_ens: ConvNeXt-Tiny 1.5x + DINOv2-Small 2.5x + MiniFASNet V1SE 4.0x, "
        "Platt-calibrated logit stacking. Spec: docs/MODEL_CARD.md",
    )
    model.ir_version = IR_VERSION
    spec = make_spec(settings, cfg, precision)
    for k, v in {"fas.spec": json.dumps(spec, separators=(",", ":")), "fas.version": SPEC_VERSION,
                 "fas.precision": precision}.items():
        model.metadata_props.append(onnx.StringStringEntryProto(key=k, value=v))
    onnx.checker.check_model(model)
    out.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(out))
    return model


def make_spec(settings, cfg, precision: str) -> dict:
    e = settings.ensemble
    q = settings.quality_gate
    return {
        "name": "fas_hybrid",
        "version": SPEC_VERSION,
        "precision": precision,
        "inputs": {
            "crop_s15": {"shape": ["N", 224, 224, 3], "dtype": "uint8", "color": "RGB", "crop": "context", "scale": 1.5},
            "crop_s25": {"shape": ["N", 224, 224, 3], "dtype": "uint8", "color": "RGB", "crop": "context", "scale": 2.5},
            "crop_s40": {"shape": ["N", 80, 80, 3], "dtype": "uint8", "color": "RGB", "crop": "scaled_shift", "scale": 4.0},
        },
        "outputs": ["spoof_prob", "spoof_logit", "model_logits", "attack_probs"],
        "model_order": MODEL_ORDER,
        "attack_classes": ATTACK_CLASSES,
        "face_detector": {"model": "face_detection_yunet_2023mar.onnx", "score_threshold": settings.face_detection.score_threshold,
                          "max_side": settings.face_detection.max_side},
        "calibration": {n: {"temperature": cfg[n].temperature, "bias": cfg[n].bias, "weight": cfg[n].weight} for n in MODEL_ORDER},
        "stacking_bias": e.stacking_bias,
        "decision": "spoof_prob >= thr + margin -> SPOOF; <= thr - margin -> LIVE; else UNCERTAIN",
        "operating_points": {"frame": e.operating_points, "video_trimmed_mean": e.video_operating_points},
        "default_mode": "balanced",
        "video": {"pooling": e.video_pooling, "min_valid_frames": e.video_min_valid_frames},
        "quality_gate": q.model_dump() if hasattr(q, "model_dump") else dict(q),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    ap.add_argument("--precision", choices=["fp32", "fp16", "int8", "all"], default="all")
    ap.add_argument("--out", default=str(ROOT / "models" / "fas_hybrid.onnx"), help="FP32 path; other precisions get _fp16/_int8")
    a = ap.parse_args()
    settings = load_settings(a.config)
    for p in (["fp32", "fp16", "int8"] if a.precision == "all" else [a.precision]):
        out = variant(Path(a.out), p)
        build(settings, p, out)
        print(f"[{p}] {out}  {out.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
