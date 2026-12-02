"""Latih model PAD multi-tugas (liveness + jenis serangan + supervisi patch + SupCon domain-generalization).
Seleksi checkpoint HANYA memakai partisi dev (rata-rata EER video lima kelompok dev). Partisi test tidak pernah disentuh.

Konvensi label: label 1 = spoof, 0 = live. `live_head` mengeluarkan logit p(spoof) (sesuai TimmONNX / pipeline).

Contoh:
  uv run python scripts/train.py --name fas_convnext_tiny_s15 --arch convnext_tiny.in12k_ft_in1k --scale 1.5 --res 224 \
      --epochs 8 --epoch-size 24000 --bs 64 --lr 1.5e-4 --wd 0.05 --mixstyle-p 0.5 --seed 42
  uv run python scripts/train.py --name fas_dinov2_s_s25 --arch vit_small_patch14_dinov2.lvd142m --scale 2.5 --res 224 \
      --epochs 8 --epoch-size 20000 --bs 48 --lr 1.5e-4 --wd 0.05 --lora-rank 8 --unfreeze-last-blocks 4 --seed 42
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from fas_service import metrics as M

ROOT = Path(__file__).resolve().parents[1]
CTX_SCALE = 3.0
ATTACK_CLASSES = ["live", "replay", "print", "print_cut", "paper_mask", "mask3d"]
ATTACK_MAP = {c: i for i, c in enumerate(ATTACK_CLASSES)}  # "spoof" dan "replay_print" -> -1 (ignore)
DEV_GROUPS = ("celeba", "casia", "lcc", "secondlife", "ponsel")


# --------------------------------------------------------------------------------------------- model
class LoRALinear(nn.Module):
    """nn.Linear beku + adaptor low-rank trainable: y = Wx + b + (alpha/r) * B(A x)."""

    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = base
        self.r, self.alpha, self.scale = r, alpha, alpha / r
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, device=base.weight.device, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lo = F.linear(F.linear(x, self.lora_A.to(x.dtype)), self.lora_B.to(x.dtype))
        return self.base(x) + lo * self.scale

    @torch.no_grad()
    def merge_to_linear(self) -> nn.Linear:
        b = self.base
        lin = nn.Linear(b.in_features, b.out_features, bias=b.bias is not None, device=b.weight.device, dtype=b.weight.dtype)
        delta = (self.lora_B.float() @ self.lora_A.float()) * self.scale
        lin.weight.copy_((b.weight.float() + delta).to(b.weight.dtype))
        if b.bias is not None:
            lin.bias.copy_(b.bias)
        lin.weight.requires_grad_(False)
        if lin.bias is not None:
            lin.bias.requires_grad_(False)
        return lin


class MixStyle(nn.Module):
    """Campur statistik kanal (mean/std spasial) hanya antar pasangan berlabel biner SAMA (live tak pernah dicampur dengan spoof)."""

    def __init__(self, p: float = 0.5, alpha: float = 0.1, eps: float = 1e-6):
        super().__init__()
        self.p, self.alpha, self.eps = p, alpha, eps
        self.beta = torch.distributions.Beta(alpha, alpha)

    def forward(self, x: torch.Tensor, y: torch.Tensor | None) -> torch.Tensor:
        if not self.training or y is None or self.p <= 0 or random.random() > self.p:
            return x
        B = x.shape[0]
        dt = x.dtype
        xf = x.float()
        mu = xf.mean(dim=(2, 3), keepdim=True)
        sig = (xf.var(dim=(2, 3), keepdim=True, unbiased=False) + self.eps).sqrt()
        xn = (xf - mu) / sig
        perm = torch.arange(B, device=x.device)
        yb = (y.view(-1) > 0.5)
        for cls in (False, True):
            idx = torch.nonzero(yb == cls, as_tuple=False).view(-1)
            if len(idx) > 1:
                perm[idx] = idx[torch.randperm(len(idx), device=x.device)]
        lam = self.beta.sample((B, 1, 1, 1)).to(x.device)
        mu2, sig2 = mu[perm].detach(), sig[perm].detach()
        out = xn * (sig * lam + sig2 * (1 - lam)) + (mu * lam + mu2 * (1 - lam))
        return out.to(dt)


class FASNet(nn.Module):
    def __init__(self, arch: str, res: int = 224, drop_path: float = 0.1, lora_rank: int = 0, lora_alpha: float = 16.0,
                 unfreeze_last_blocks: int = 4, mixstyle_p: float = 0.0, pretrained: bool = True, proj_dim: int = 128):
        super().__init__()
        kw = {"img_size": res} if any(k in arch for k in ("vit", "eva", "dinov2")) else {}
        self.backbone = timm.create_model(arch, pretrained=pretrained, num_classes=0, drop_path_rate=drop_path, **kw)
        C = self.backbone.num_features
        self.feat_dim = C
        self.mixstyle = MixStyle(p=mixstyle_p, alpha=0.1)
        self.live_head = nn.Sequential(nn.LayerNorm(C), nn.Dropout(0.3), nn.Linear(C, 1))
        self.attack_head = nn.Sequential(nn.LayerNorm(C), nn.Dropout(0.2), nn.Linear(C, len(ATTACK_CLASSES)))
        self.patch_head = nn.Conv2d(C, 1, kernel_size=1)
        self.proj_head = nn.Linear(C, proj_dim)
        self.lora_rank = lora_rank
        if lora_rank > 0 and hasattr(self.backbone, "blocks"):
            for p in self.backbone.parameters():
                p.requires_grad_(False)
            for blk in self.backbone.blocks:
                blk.attn.qkv = LoRALinear(blk.attn.qkv, lora_rank, lora_alpha)
                blk.attn.proj = LoRALinear(blk.attn.proj, lora_rank, lora_alpha)
            nb = len(self.backbone.blocks)
            for blk in self.backbone.blocks[max(0, nb - unfreeze_last_blocks):]:
                for p in blk.parameters():
                    p.requires_grad_(True)
            for nm in ("norm", "fc_norm"):
                m = getattr(self.backbone, nm, None)
                if isinstance(m, nn.Module) and not isinstance(m, nn.Identity):
                    for p in m.parameters():
                        p.requires_grad_(True)

    def merge_lora(self) -> "FASNet":
        """Ganti semua LoRALinear dengan nn.Linear polos (bobot tergabung) agar ONNX hanya berisi Linear biasa."""
        for parent in list(self.modules()):
            for name, child in list(parent.named_children()):
                if isinstance(child, LoRALinear):
                    setattr(parent, name, child.merge_to_linear())
        self.lora_rank = 0
        return self

    def forward(self, x: torch.Tensor, y: torch.Tensor | None = None) -> dict:
        bb = self.backbone
        feat = bb.forward_features(x)
        if feat.ndim == 4:
            feat = self.mixstyle(feat, y)
            fmap = feat
        else:
            n_prefix = getattr(bb, "num_prefix_tokens", 1)
            prefix, patches = feat[:, :n_prefix, :], feat[:, n_prefix:, :]
            B, N, C = patches.shape
            g = int(math.isqrt(N))
            fmap = patches.transpose(1, 2).reshape(B, C, g, g)
            if self.training and self.mixstyle.p > 0:
                fmap = self.mixstyle(fmap, y)
                feat = torch.cat([prefix, fmap.flatten(2).transpose(1, 2)], dim=1)
        pooled = bb.forward_head(feat, pre_logits=True)
        return {
            "live_logit": self.live_head(pooled),
            "attack_logits": self.attack_head(pooled),
            "patch_map": self.patch_head(fmap),
            "emb": F.normalize(self.proj_head(pooled).float(), dim=-1),
        }


# --------------------------------------------------------------------------------------------- losses
def focal_smooth_bce(logit: torch.Tensor, y: torch.Tensor, smooth: float = 0.05, gamma: float = 1.5) -> torch.Tensor:
    """BCE dengan label smoothing, diberi bobot fokal (1-p_t)^gamma yang dihitung dari label keras."""
    logit = logit.float().view(-1)
    y = y.float().view(-1)
    ys = y * (1 - smooth) + 0.5 * smooth
    bce = F.binary_cross_entropy_with_logits(logit, ys, reduction="none")
    p = torch.sigmoid(logit)
    pt = p * y + (1 - p) * (1 - y)
    return (((1 - pt).clamp_min(1e-6)) ** gamma * bce).mean()


def ssdg_supcon_loss(emb: torch.Tensor, y: torch.Tensor, attack_id: torch.Tensor, ds_id: torch.Tensor, tau: float = 0.1) -> torch.Tensor:
    """SupCon sadar-domain. Positif: (live,live) | (spoof,spoof & jenis serangan sama & dikenal) | (spoof,spoof & jenis tak dikenal & dataset sama).
    Negatif: kelas biner berbeda | (spoof,spoof dengan jenis serangan dikenal yang berbeda). Pasangan lain diabaikan dari penyebut."""
    B = emb.shape[0]
    y = y.view(-1) > 0.5
    a, d = attack_id.view(-1), ds_id.view(-1)
    eye = torch.eye(B, dtype=torch.bool, device=emb.device)
    yi, yj = y[:, None], y[None, :]
    ai, aj, di, dj = a[:, None], a[None, :], d[:, None], d[None, :]
    both_live = (~yi) & (~yj)
    both_spoof = yi & yj
    pos = both_live | (both_spoof & (ai >= 0) & (ai == aj)) | (both_spoof & (ai < 0) & (aj < 0) & (di >= 0) & (di == dj))
    neg = (yi != yj) | (both_spoof & (ai >= 0) & (aj >= 0) & (ai != aj))
    pos, neg = pos & ~eye, neg & ~eye
    valid = pos | neg
    n_pos = pos.sum(1)
    anchors = n_pos > 0
    if not anchors.any():
        return emb.sum() * 0.0
    sim = (emb.float() @ emb.float().T) / tau
    sim = sim.masked_fill(~valid, -1e4)
    sim = sim - sim.max(dim=1, keepdim=True).values.detach()
    log_den = torch.logsumexp(sim, dim=1, keepdim=True)
    log_prob = sim - log_den
    loss_i = -(log_prob * pos).sum(1) / n_pos.clamp_min(1)
    return loss_i[anchors].mean()


def compute_loss(out: dict, y: torch.Tensor, attack_id: torch.Tensor, ds_id: torch.Tensor, smooth: float = 0.05) -> tuple[torch.Tensor, dict]:
    l_live = focal_smooth_bce(out["live_logit"], y, smooth=smooth, gamma=1.5)
    if (attack_id >= 0).any():
        l_att = F.cross_entropy(out["attack_logits"].float(), attack_id, ignore_index=-1, label_smoothing=0.05)
    else:
        l_att = out["attack_logits"].sum() * 0.0
    ys = y.float() * (1 - smooth) + 0.5 * smooth
    pm = out["patch_map"].float()
    l_patch = F.binary_cross_entropy_with_logits(pm, ys.view(-1, 1, 1, 1).expand_as(pm))
    l_con = ssdg_supcon_loss(out["emb"], y, attack_id, ds_id, tau=0.1)
    loss = l_live + 0.25 * l_att + 0.30 * l_patch + 0.15 * l_con
    return loss, {"live": l_live.item(), "att": l_att.item(), "patch": l_patch.item(), "con": l_con.item()}


# --------------------------------------------------------------------------------------------- data
def center_crop_scale(img: np.ndarray, scale: float, jitter: float = 0.0, shift: float = 0.0, rng=None) -> np.ndarray:
    """Dari crop konteks 3,0x ambil persegi `scale` x wajah di tengah (opsional dengan jitter skala/geser)."""
    n = img.shape[0]
    s = scale
    dx = dy = 0.0
    if rng is not None:
        s = scale * (1 + rng.uniform(-jitter, jitter))
        dx, dy = rng.uniform(-shift, shift), rng.uniform(-shift, shift)
    side = n * min(s, CTX_SCALE) / CTX_SCALE
    face = n / CTX_SCALE
    cx, cy = n / 2 + dx * face, n / 2 + dy * face
    x1 = int(round(min(max(cx - side / 2, 0), n - side)))
    y1 = int(round(min(max(cy - side / 2, 0), n - side)))
    side = int(round(side))
    return img[y1:y1 + side, x1:x1 + side]


@lru_cache(maxsize=32)
def _lens_grid(n: int) -> tuple[np.ndarray, np.ndarray]:
    c = (np.arange(n, dtype=np.float32) - (n - 1) / 2) / ((n - 1) / 2)
    xx, yy = np.meshgrid(c, c)
    return xx, yy


@lru_cache(maxsize=32)
def _pix_grid(n: int) -> tuple[np.ndarray, np.ndarray]:
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    return xx, yy


def _motion_kernel(k: int, angle: float) -> np.ndarray:
    ker = np.zeros((k, k), np.float32)
    c = (k - 1) / 2
    dx, dy = math.cos(math.radians(angle)) * c, math.sin(math.radians(angle)) * c
    cv2.line(ker, (int(round(c - dx)), int(round(c - dy))), (int(round(c + dx)), int(round(c + dy))), 1.0, 1)
    s = ker.sum()
    if s == 0:
        ker[k // 2, k // 2] = 1.0
        s = 1.0
    return ker / s


class CropDS(Dataset):
    def __init__(self, df: pd.DataFrame, scale: float, res: int, mean, std, train: bool, aug: str = "std"):
        self.paths = [str(ROOT / "data/cache/crops" / d / f"{u}.jpg") for d, u in zip(df.dataset, df.uid)]
        self.y = df.label.to_numpy().astype(np.float32)
        self.attack = df.attack.map(ATTACK_MAP).fillna(-1).astype(np.int64).to_numpy()
        codes = {d: i for i, d in enumerate(sorted(df.dataset.unique()))}
        self.ds = df.dataset.map(codes).astype(np.int64).to_numpy()
        self.scale, self.res, self.train, self.aug = scale, res, train, aug
        self.mean = np.array(mean, np.float32).reshape(1, 1, 3) * 255
        self.std = np.array(std, np.float32).reshape(1, 1, 3) * 255

    def __len__(self):
        return len(self.paths)

    def _augment(self, img: np.ndarray, rng: random.Random) -> np.ndarray:
        """Augmentasi label-preserving, dipakai SAMA untuk live dan spoof (tanpa bias jalan pintas sintetis)."""
        if rng.random() < 0.5:
            img = img[:, ::-1]
        img = np.ascontiguousarray(img)
        if self.aug == "none":
            return img
        h = img.shape[0]
        # --- geometri
        if rng.random() < 0.3:  # rotasi kecil
            m = cv2.getRotationMatrix2D((h / 2, h / 2), rng.uniform(-12, 12), 1.0)
            img = cv2.warpAffine(img, m, (h, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        if rng.random() < 0.20:  # distorsi lensa barrel/pincushion ringan
            k1 = rng.uniform(-0.22, 0.22)
            xx, yy = _lens_grid(h)
            f = 1 + k1 * (xx * xx + yy * yy)
            half = (h - 1) / 2
            img = cv2.remap(img, xx * f * half + half, yy * f * half + half, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        # --- fotometri
        if rng.random() < 0.5:  # gamma + white-balance gain per kanal
            g = rng.uniform(0.7, 1.4)
            gains = np.array([rng.uniform(0.85, 1.15) for _ in range(3)], np.float32)
            f = (img.astype(np.float32) / 255.0) ** g * gains * 255.0
            img = np.clip(f, 0, 255).astype(np.uint8)
        if rng.random() < 0.6:  # kecerahan/kontras/saturasi
            a, b = rng.uniform(0.75, 1.25), rng.uniform(-20, 20)
            f = np.clip(img.astype(np.float32) * a + b, 0, 255)
            if rng.random() < 0.5:
                gr = f.mean(axis=2, keepdims=True)
                f = np.clip(gr + (f - gr) * rng.uniform(0.7, 1.3), 0, 255)
            img = f.astype(np.uint8)
        if rng.random() < 0.20:  # gradien cahaya / silau spekular ringan
            f = img.astype(np.float32)
            xx, yy = _pix_grid(h)
            if rng.random() < 0.5:
                th = rng.uniform(0, 2 * math.pi)
                u = ((xx - h / 2) * math.cos(th) + (yy - h / 2) * math.sin(th)) / (h / 2)
                f *= (1 + rng.uniform(0.12, 0.35) * u)[..., None]
            else:
                cx, cy, sg = rng.uniform(0.15, 0.85) * h, rng.uniform(0.15, 0.85) * h, rng.uniform(0.10, 0.30) * h
                blob = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sg * sg)))
                f += (blob * rng.uniform(30, 90))[..., None] * np.array([1.0, 1.0, 1.0], np.float32)
            img = np.clip(f, 0, 255).astype(np.uint8)
        # --- degradasi sensor/kodek
        if rng.random() < 0.15:  # motion blur terarah
            img = cv2.filter2D(img, -1, _motion_kernel(rng.randrange(5, 12), rng.uniform(0, 180)), borderType=cv2.BORDER_REFLECT_101)
        if rng.random() < 0.12:
            img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.5, 1.5))
        if rng.random() < 0.25:  # turun-naik resolusi
            f = rng.uniform(0.30, 0.85)
            img = cv2.resize(cv2.resize(img, (max(8, int(h * f)),) * 2, interpolation=cv2.INTER_AREA), (h, h), interpolation=cv2.INTER_LINEAR)
        if rng.random() < 0.25:  # derau ISO
            sg = rng.uniform(2, 12)
            nz = np.random.default_rng(rng.randrange(2**31)).normal(0, sg, img.shape).astype(np.float32)
            img = np.clip(img.astype(np.float32) + nz, 0, 255).astype(np.uint8)
        if rng.random() < 0.35:  # kompresi JPEG
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(25, 92)])
            if ok:
                img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if rng.random() < 0.15:  # random erasing / coarse dropout 8-18%
            area = rng.uniform(0.08, 0.18) * h * h
            ar = math.exp(rng.uniform(math.log(0.5), math.log(2.0)))
            eh, ew = int(min(h - 1, math.sqrt(area / ar))), int(min(h - 1, math.sqrt(area * ar)))
            y0, x0 = rng.randint(0, h - eh), rng.randint(0, h - ew)
            img = img.copy()
            if rng.random() < 0.5:
                img[y0:y0 + eh, x0:x0 + ew] = [rng.randint(0, 255) for _ in range(3)]
            else:
                img[y0:y0 + eh, x0:x0 + ew] = np.random.default_rng(rng.randrange(2**31)).integers(0, 256, (eh, ew, 3), dtype=np.uint8)
        return img

    def __getitem__(self, i):
        img = cv2.imread(self.paths[i], cv2.IMREAD_COLOR)
        if self.train:
            rng = random.Random(torch.randint(0, 2**31, (1,)).item())
            img = center_crop_scale(img, self.scale, jitter=0.12, shift=0.08, rng=rng)
            img = self._augment(img, rng)
        else:
            img = center_crop_scale(img, self.scale)
        interp = cv2.INTER_AREA if img.shape[0] > self.res else cv2.INTER_LINEAR
        img = cv2.resize(img, (self.res, self.res), interpolation=interp)
        x = (cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) - self.mean) / self.std
        return torch.from_numpy(x.transpose(2, 0, 1).copy()), self.y[i], self.attack[i], self.ds[i], i


def build_weights(tr: pd.DataFrame, cap: float = 20.0) -> np.ndarray:
    """50% live / 50% spoof; di dalam kelas, sel (dataset, attack) berbobot sqrt(n)/n per sampel, dipotong di cap x median."""
    w = np.zeros(len(tr))
    cell = tr.dataset.astype(str) + "|" + tr.attack.astype(str)
    n_cell = cell.map(cell.value_counts()).to_numpy()
    base = np.sqrt(n_cell) / n_cell
    for lab in (0, 1):
        m = (tr.label == lab).to_numpy()
        if not m.any():
            continue
        wc = np.minimum(base[m], cap * np.median(base[m]))
        w[m] = wc / wc.sum() * 0.5
    return w


# --------------------------------------------------------------------------------------------- eval
@torch.no_grad()
def predict(model: nn.Module, dl: DataLoader, device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    n = len(dl.dataset)
    logit = np.zeros(n, np.float32)
    att = np.zeros((n, len(ATTACK_CLASSES)), np.float32)
    for x, _, _, _, idx in dl:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = model(x.to(device, non_blocking=True).contiguous(memory_format=torch.channels_last))
        logit[idx.numpy()] = o["live_logit"].float().squeeze(1).cpu().numpy()
        att[idx.numpy()] = o["attack_logits"].float().cpu().numpy()
    return logit, att


def dev_report(df: pd.DataFrame, logit: np.ndarray, att: np.ndarray | None = None) -> dict:
    """Metrik tingkat video per kelompok dev; `sel` = rata-rata EER lima kelompok (dipakai memilih checkpoint)."""
    d = df.assign(s=1 / (1 + np.exp(-logit)))
    d["grp"] = d.dataset.map(lambda x: x if x in ("celeba", "casia", "lcc", "secondlife") else "ponsel")
    rep = {}
    for g in DEV_GROUPS:
        dd = d[d.grp == g]
        v = dd.groupby("vid").agg(y=("label", "first"), s=("s", "mean"))
        if v.y.nunique() < 2:
            continue
        rep[g] = {"auc": M.auc(v.y, v.s), "eer": M.eer(v.y, v.s)[0], "bpcer_at_apcer5": M.bpcer_at_apcer(v.y, v.s, 0.05)[0],
                  "n": len(v), "frame_auc": M.auc(dd.label, dd.s)}
    rep["sel"] = float(np.mean([rep[g]["eer"] for g in rep]))
    rep["sel_auc"] = float(np.mean([rep[g]["auc"] for g in rep if g != "sel"]))
    if att is not None:
        k = d.attack.map(ATTACK_MAP).fillna(-1).to_numpy()
        m = k > 0
        rep["att_acc"] = float((att[m].argmax(1) == k[m]).mean()) if m.any() else float("nan")
    return rep


# --------------------------------------------------------------------------------------------- train
def same_class_mixup(x, y, attack_id, ds_id, p: float = 0.2, alpha: float = 0.4):
    """MixUp hanya antar pasangan berlabel biner sama; attack_id/ds_id menjadi -1 bila pasangan berbeda."""
    B = x.shape[0]
    sel = torch.rand(B, device=x.device) < p
    if not sel.any():
        return x, attack_id, ds_id
    perm = torch.arange(B, device=x.device)
    yb = y > 0.5
    for cls in (False, True):
        idx = torch.nonzero(yb == cls, as_tuple=False).view(-1)
        if len(idx) > 1:
            perm[idx] = idx[torch.randperm(len(idx), device=x.device)]
    sel &= perm != torch.arange(B, device=x.device)
    lam = torch.distributions.Beta(alpha, alpha).sample((B,)).to(x.device)
    lam = torch.where(sel, lam, torch.ones_like(lam))
    x = x * lam.view(-1, 1, 1, 1) + x[perm] * (1 - lam).view(-1, 1, 1, 1)
    attack_id = torch.where(sel & (attack_id != attack_id[perm]), torch.full_like(attack_id, -1), attack_id)
    ds_id = torch.where(sel & (ds_id != ds_id[perm]), torch.full_like(ds_id, -1), ds_id)
    return x, attack_id, ds_id


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--arch", default="convnext_tiny.in12k_ft_in1k")
    ap.add_argument("--scale", type=float, default=1.5)
    ap.add_argument("--res", type=int, default=224)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--epoch-size", type=int, default=24000)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--smooth", type=float, default=0.05)
    ap.add_argument("--aug", default="std")
    ap.add_argument("--drop-path", type=float, default=0.1)
    ap.add_argument("--mixstyle-p", type=float, default=0.0)
    ap.add_argument("--mixup-p", type=float, default=0.2)
    ap.add_argument("--lora-rank", type=int, default=0)
    ap.add_argument("--lora-alpha", type=float, default=16.0)
    ap.add_argument("--unfreeze-last-blocks", type=int, default=4)
    ap.add_argument("--backbone-lr-mult", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    random.seed(a.seed)
    out = ROOT / "reports" / "runs" / a.name
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(ROOT / "data/cache/index_all.parquet")
    df = df[df.face == 1].reset_index(drop=True)
    tr = df[df.split == "train"].reset_index(drop=True)   # test TIDAK PERNAH dipakai di sini
    dv = df[df.split == "dev"].reset_index(drop=True)
    sampler = WeightedRandomSampler(torch.as_tensor(build_weights(tr)), a.epoch_size, replacement=True)

    probe = timm.create_model(a.arch, pretrained=False, num_classes=0)
    cfg = probe.pretrained_cfg
    mean, std = list(cfg["mean"]), list(cfg["std"])
    del probe
    dl_tr = DataLoader(CropDS(tr, a.scale, a.res, mean, std, True, a.aug), batch_size=a.bs, sampler=sampler, num_workers=a.workers,
                       drop_last=True, pin_memory=True, persistent_workers=True, prefetch_factor=4)
    dl_dv = DataLoader(CropDS(dv, a.scale, a.res, mean, std, False), batch_size=128, num_workers=a.workers, pin_memory=True)

    dev = torch.device("cuda")
    model = FASNet(a.arch, a.res, a.drop_path, a.lora_rank, a.lora_alpha, a.unfreeze_last_blocks, a.mixstyle_p).to(dev).to(memory_format=torch.channels_last)
    ema = timm.utils.ModelEmaV3(model, decay=0.995, use_warmup=True)

    groups: dict[tuple[float, float], list] = {}
    n_train = 0
    for n_, p in model.named_parameters():
        if not p.requires_grad:
            continue
        n_train += p.numel()
        mult = a.backbone_lr_mult if (a.lora_rank > 0 and n_.startswith("backbone.") and "lora_" not in n_) else 1.0
        wd = 0.0 if (p.ndim <= 1 or n_.endswith(".bias") or "lora_" in n_) else a.wd
        groups.setdefault((mult, wd), []).append(p)
    opt = torch.optim.AdamW([{"params": ps, "lr": a.lr * m, "weight_decay": wd} for (m, wd), ps in groups.items()])
    print(f"parameter trainable: {n_train / 1e6:.2f}M dari {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M", flush=True)

    steps_per_epoch = len(dl_tr) // a.grad_accum
    steps = a.epochs * steps_per_epoch
    warm = max(1, steps_per_epoch // 2)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    params_all = [p for ps in groups.values() for p in ps]
    hist, best = [], 1e9
    t0 = time.time()
    gstep = 0
    for ep in range(a.epochs):
        model.train()
        tot, n = 0.0, 0
        comp = {"live": 0.0, "att": 0.0, "patch": 0.0, "con": 0.0}
        opt.zero_grad(set_to_none=True)
        for it, (x, y, att_id, ds_id, _) in enumerate(dl_tr):
            x = x.to(dev, non_blocking=True)
            y, att_id, ds_id = y.to(dev), att_id.to(dev), ds_id.to(dev)
            x, att_id, ds_id = same_class_mixup(x, y, att_id, ds_id, a.mixup_p, 0.4)
            x = x.contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = model(x, y)
            loss, parts = compute_loss(o, y, att_id, ds_id, a.smooth)
            (loss / a.grad_accum).backward()
            tot += loss.item() * len(x)
            n += len(x)
            for k in comp:
                comp[k] += parts[k] * len(x)
            if (it + 1) % a.grad_accum == 0:
                nn.utils.clip_grad_norm_(params_all, 2.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                sched.step()
                gstep += 1
                ema.update(model, step=gstep)
        logit, att = predict(ema.module, dl_dv, dev)
        rep = dev_report(dv, logit, att)
        rep.update(epoch=ep + 1, loss=tot / n, time=time.time() - t0, **{f"l_{k}": v / n for k, v in comp.items()})
        hist.append(rep)
        flat = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in rep.items() if k not in DEV_GROUPS}
        print(json.dumps(flat), flush=True)
        print("   " + " | ".join(f"{g}: eer={rep[g]['eer']:.4f} auc={rep[g]['auc']:.4f} bpcer@apcer5={rep[g]['bpcer_at_apcer5']:.4f} (n={rep[g]['n']})"
                                  for g in DEV_GROUPS if g in rep), flush=True)
        if rep["sel"] < best:
            best = rep["sel"]
            torch.save({"state": ema.module.state_dict(), "args": vars(a), "mean": mean, "std": std, "attack_classes": ATTACK_CLASSES, "dev": rep},
                       out / "best.pt")
            pd.DataFrame({"dataset": dv.dataset, "uid": dv.uid, "vid": dv.vid, "label": dv.label, "logit": logit}).to_parquet(out / "dev_pred.parquet")
    (out / "history.json").write_text(json.dumps({"args": vars(a), "history": hist, "best_sel": best}, indent=1))
    print("selesai", a.name, "sel terbaik", round(best, 4), "waktu", round(time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
