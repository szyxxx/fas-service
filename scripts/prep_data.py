"""Pass praproses: indeks dataset -> deteksi wajah -> cache crop konteks -> skor model baseline.

Keluaran per dataset:
  data/cache/index/<dataset>.parquet   satu baris per citra atau per frame video
  data/cache/crops/<dataset>/<uid>.jpg crop persegi 3,0x kotak wajah, wajah di tengah, tepi diisi hitam, 336 px

Pemakaian: uv run python scripts/prep_data.py <dataset> [<dataset> ...]
"""
from __future__ import annotations

import csv
import glob
import hashlib
import os
import re
import shutil
import sys
import tarfile
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from fas_service.face import context_crop

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
EXT = Path(os.environ.get("FAS_EXT_DATA", str(RAW / "ext_pad_hf")))
CACHE = ROOT / "data" / "cache"
CTX_SCALE = 3.0
CTX_SIZE = 336
FRAMES_PER_VIDEO = 12
VID_EXT = (".mp4", ".mov", ".avi", ".mkv", ".webm")


def split_by_hash(key: str, fracs=(0.4, 0.2, 0.4)) -> str:
    """Pembagian deterministik train/dev/test menurut kunci kelompok (subjek)."""
    v = int(hashlib.md5(key.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "train" if v < fracs[0] else ("dev" if v < fracs[0] + fracs[1] else "test")


# ---------------------------------------------------------------- pengindeks
# Tiap pengindeks menghasilkan dict: media(image|video|parquet), src, id, label(0 asli, 1 spoof),
# attack, group, split. Untuk parquet: src=berkas, id diisi di pekerja per baris.

def idx_celeba(skip_src_names: set[str] | None = None):
    for f in sorted(glob.glob(str(RAW / "celeba_train" / "data" / "*.parquet"))):
        name = Path(f).name
        if skip_src_names and name in skip_src_names:
            continue
        split = {"train": "train", "valid": "dev", "test": "test"}[name.split("-")[0]]
        yield dict(media="parquet", src=f, id=name.split(".")[0], label=-1, attack="", group="", split=split)


CASIA_ATTACK = {"1": "live", "2": "live", "HR_1": "live", "3": "print", "4": "print", "HR_2": "print",
                "5": "print_cut", "6": "print_cut", "HR_3": "print_cut", "7": "replay", "8": "replay", "HR_4": "replay"}


def idx_casia():
    for part in ("train", "test"):
        for f in sorted(glob.glob(str(RAW / "casia_fasd" / f"{part}_img" / f"{part}_img" / "color" / "*.jpg"))):
            m = re.match(r"(\d+)_(.+)\.avi_(\d+)_(real|fake)\.jpg", Path(f).name)
            if not m:
                continue
            subj, vid, fr, lab = m.groups()
            yield dict(media="image", src=f, id=f"{part}_{subj}_{vid}_{fr}", label=int(lab == "fake"),
                       attack=CASIA_ATTACK.get(vid, "spoof" if lab == "fake" else "live"),
                       group=f"{part}_{subj}", split=part, video=f"{part}_{subj}_{vid}")


def idx_lcc():
    """LCC-FASD: kelompok = subjek (`id\\d+`), agar orang yang sama tidak pernah lintas split."""
    for lab in ("live", "spoof"):
        for f in sorted(glob.glob(str(RAW / "lcc_fasd" / "largeCrowd-spoof" / lab / "*.png"))):
            stem = Path(f).stem
            m = re.search(r"_(id\d+)(?:_|$)", stem)
            group = f"lcc_{m.group(1)}" if m else f"lcc_{stem}"
            video = f"{lab}_{re.sub(r'_\d+$', '', stem)}"
            yield dict(media="image", src=f, id=f"{lab}_{stem}", label=int(lab == "spoof"),
                       attack="live" if lab == "live" else "replay_print", group=group, split="test", video=video)


def idx_uq_pair():
    """UniqueData anti-spoofing_Real + anti-spoofing_replay: 30 subjek, video asli dan tayang ulangnya."""
    real, rep = EXT / "_x" / "real", EXT / "_x" / "replay"
    for d in sorted(real.iterdir()):
        sp = split_by_hash("uq" + d.name)
        for f in sorted(d.iterdir()):
            if f.suffix.lower() in VID_EXT:
                yield dict(media="video", src=str(f), id=f"real_{d.name}", label=0, attack="live", group=d.name, split=sp)
            elif f.suffix.lower() in (".jpg", ".jpeg", ".png"):
                yield dict(media="image", src=str(f), id=f"selfie_{d.name}", label=0, attack="live", group=d.name, split=sp)
    with open(EXT / "UniqueData__anti-spoofing_replay" / "data" / "anti-spoofing_replay.csv") as fh:
        for r in csv.DictReader(fh, delimiter=";"):
            f = rep / r["link"]
            if f.exists():
                g = r["live_video_id"]
                yield dict(media="video", src=str(f), id=f"replay_{f.parent.name}", label=1, attack="replay", group=g, split=split_by_hash("uq" + g))


def idx_udp():
    """UniDataPro: 10 set asli (swafoto + video) dan 10 video tayang ulang di ponsel."""
    for d in sorted((EXT / "UniDataPro__face-anti-spoofing" / "files").iterdir()):
        g = f"udp_real_{d.name}"
        for f in sorted(d.iterdir()):
            kind = "video" if f.suffix.lower() in VID_EXT else "image"
            yield dict(media=kind, src=str(f), id=f"{g}_{kind}", label=0, attack="live", group=g, split=split_by_hash(g))
    for f in sorted((EXT / "UniDataPro__anti-spoofing-replay-phone-videos").iterdir()):
        if f.suffix.lower() in VID_EXT:
            g = f"udp_replay_{f.stem}"
            yield dict(media="video", src=str(f), id=g, label=1, attack="replay", group=g, split=split_by_hash(g))


def idx_axon_cut():
    base = EXT / "AxonData__Anti_Spoofing_Cut_print_attack"
    for f in sorted(list(base.glob("*.*")) + list((base / "Axon Labs Cutout Sample").glob("*.*"))):
        if f.suffix.lower() in VID_EXT:
            g = f"axoncut_{f.stem}"
            yield dict(media="video", src=str(f), id=g, label=1, attack="print_cut", group=g, split=split_by_hash(g))


def idx_uq_display():
    for f in sorted((RAW / "uq_display" / "files").glob("*.*")):
        if f.suffix.lower() in VID_EXT:
            g = f"uqdisp_{f.stem}"
            yield dict(media="video", src=str(f), id=g, label=1, attack="replay", group=g, split=split_by_hash(g))


def _idx_typed(name: str):
    amap = {"real": "live", "monitor": "replay", "print": "print", "print_cut": "print_cut", "mask": "paper_mask",
            "mask_cut": "paper_mask", "outline": "paper_mask", "silicone": "mask3d"}
    for f in sorted((RAW / name / "files").glob("*/*.*")):
        if f.suffix.lower() in VID_EXT:
            t = f.parent.name
            yield dict(media="video", src=str(f), id=f"{t}_{f.stem}", label=int(t != "real"), attack=amap.get(t, t),
                       group=f"{name}_{t}_{f.stem}", split="test", subtype=t)


def idx_uq_webcam():
    yield from _idx_typed("uq_webcam")


def idx_uq_ondevice():
    yield from _idx_typed("uq_ondevice")


def idx_axon_fas():
    base = RAW / "axon_fas"
    for f in sorted(base.rglob("*.*")):
        rel = f.relative_to(base)
        if any(part.startswith(".") for part in rel.parts) or not f.is_file():
            continue
        parents = [p.lower() for p in rel.parts[:-1]]
        parent_tag = "_".join(rel.parts[:-1]).replace(" ", "_")
        g = f"axonfas_{parent_tag}_{f.stem}"
        ext = f.suffix.lower()
        if any(p in ("selfies", "real") for p in parents) and ext in (".jpg", ".jpeg", ".png"):
            yield dict(media="image", src=str(f), id=g, label=0, attack="live", group=g, split=split_by_hash(g), subtype=parent_tag)
        elif any("replay" in p or p == "screen" for p in parents) and ext in VID_EXT:
            yield dict(media="video", src=str(f), id=g, label=1, attack="replay", group=g, split=split_by_hash(g), subtype=parent_tag)


NUAA_TMP = ROOT / "data" / "tmp" / "nuaa_extracted"


def idx_nuaa():
    """NUAA: parquet hanya memuat daftar nama berkas + label; citra diambil dari tar.gz, hanya berkas unik yang diperlukan."""
    base = RAW / "nuaa"
    df = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(base / "train" / "*.parquet")))
                    + sorted(glob.glob(str(base / "test" / "*.parquet")))], ignore_index=True)
    df = df.drop_duplicates(subset=["filename"], keep="first").reset_index(drop=True)
    need = set(df.filename)
    shutil.rmtree(NUAA_TMP, ignore_errors=True)
    NUAA_TMP.mkdir(parents=True, exist_ok=True)
    with tarfile.open(base / "nuaaaa.tar.gz", "r:gz") as tf:
        members = [m for m in tf.getmembers() if m.isfile() and m.name in need]
        tf.extractall(NUAA_TMP, members=members, filter="data")
    for row in df.itertuples():
        img_path = NUAA_TMP / row.filename
        if not img_path.exists():
            continue
        lab = int(row.label)  # 0 = ClientRaw (live), 1 = ImposterRaw (print)
        prefix = "imp" if lab == 1 else "cli"
        stem = img_path.stem
        parts = stem.split("_")
        subj = parts[0]
        vid = f"{prefix}_{'_'.join(parts[:4])}" if len(parts) >= 4 else f"{prefix}_{stem}"
        yield dict(media="image", src=str(img_path), id=f"{prefix}_{stem}", label=lab, attack="print" if lab else "live",
                   group=f"nuaa_{subj}", split="test", video=vid)


def idx_secondlife():
    amap = {"fake_mannequin": "mask3d", "fake_mask": "mask3d", "fake_printed": "print", "fake_screen": "replay",
            "fake_unknown": "spoof", "realperson": "live"}
    for d, a in amap.items():
        for f in sorted((RAW / "secondlife" / d).glob("*.*")):
            if f.suffix.lower() in (".jpg", ".jpeg", ".png"):
                g = f"sl_{d}_{f.stem}"
                yield dict(media="image", src=str(f), id=f"{d}_{f.stem}", label=int(a != "live"), attack=a, group=g, split="test", subtype=d)


INDEXERS = {"celeba": idx_celeba, "casia": idx_casia, "lcc": idx_lcc, "uq_pair": idx_uq_pair, "udp": idx_udp,
            "axon_cut": idx_axon_cut, "uq_display": idx_uq_display, "uq_webcam": idx_uq_webcam,
            "uq_ondevice": idx_uq_ondevice, "axon_fas": idx_axon_fas, "nuaa": idx_nuaa, "secondlife": idx_secondlife}

# ---------------------------------------------------------------- pekerja
_det = None
_base = None
_ds = None


def _init(ds: str):
    global _det, _base, _ds
    cv2.setNumThreads(1)
    from fas_service.face import FaceDetector
    from fas_service.pad_models import load_baselines
    _det, _base, _ds = FaceDetector(), load_baselines(threads=1), ds
    (CACHE / "crops" / ds).mkdir(parents=True, exist_ok=True)


def _process_frame(img: np.ndarray, rec: dict, uid: str) -> dict:
    out = dict(rec, uid=uid, img_w=img.shape[1], img_h=img.shape[0], face=0)
    faces = _det.detect(img)
    if not faces:
        return out
    f = faces[0]
    out.update(face=1, n_faces=len(faces), det=f.score, bx=f.x, by=f.y, bw=f.w, bh=f.h)
    p2 = _base["minifas_v2"].probs(img, f.bbox)
    p4 = _base["minifas_v1se"].probs(img, f.bbox)
    out.update(s_minifas_v2=1 - float(p2[1]), s_minifas_v1se=1 - float(p4[1]), s_minifas_ens=1 - float((p2[1] + p4[1]) / 2),
               s_mn3=_base["mn3"].spoof_prob(img, f.bbox))
    roi = img[max(int(f.y), 0):int(f.y + f.h), max(int(f.x), 0):int(f.x + f.w)]
    if roi.size:
        g = cv2.cvtColor(cv2.resize(roi, (128, 128)), cv2.COLOR_BGR2GRAY)
        out.update(sharp=float(cv2.Laplacian(g, cv2.CV_64F).var()), bright=float(g.mean()))
    cv2.imwrite(str(CACHE / "crops" / _ds / f"{uid}.jpg"), context_crop(img, f.bbox, scale=CTX_SCALE, out_size=CTX_SIZE),
                [cv2.IMWRITE_JPEG_QUALITY, 95])
    return out


def _rotations(img):
    yield 0, img
    yield 90, cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    yield 270, cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    yield 180, cv2.rotate(img, cv2.ROTATE_180)


def _rot(img, r):
    return img if r == 0 else cv2.rotate(img, {90: cv2.ROTATE_90_CLOCKWISE, 270: cv2.ROTATE_90_COUNTERCLOCKWISE, 180: cv2.ROTATE_180}[r])


def read_video_frames(path: str, k: int = FRAMES_PER_VIDEO):
    """Ambil k frame berjarak sama antara 5% dan 95% durasi, dibaca berurutan agar posisi tepat."""
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    frames = []
    if n <= 0:
        buf = []
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            buf.append(fr)
        n = len(buf)
        want = sorted(set(np.linspace(0.05 * (n - 1), 0.95 * (n - 1), min(k, n)).round().astype(int).tolist())) if n else []
        frames = [(i, buf[i]) for i in want]
    else:
        want = sorted(set(np.linspace(0.05 * (n - 1), 0.95 * (n - 1), min(k, n)).round().astype(int).tolist()))
        ws, i = set(want), 0
        while i <= want[-1]:
            if i in ws:
                ok, fr = cap.read()
                if not ok:
                    break
                frames.append((i, fr))
            elif not cap.grab():
                break
            i += 1
    cap.release()
    return frames, n, fps


def work(rec: dict) -> list[dict]:
    try:
        if rec["media"] == "image":
            img = cv2.imread(rec["src"], cv2.IMREAD_COLOR)
            if img is None:
                return [dict(rec, uid=rec["id"], face=-1)]
            r = dict(rec, video=rec.get("video", rec["id"]), frame=0)
            return [_process_frame(img, r, rec["id"])]
        if rec["media"] == "video":
            frames, n, fps = read_video_frames(rec["src"])
            if not frames:
                return [dict(rec, uid=rec["id"], face=-1)]
            rot, best = 0, -1.0
            for r, im in _rotations(frames[len(frames) // 2][1]):
                fa = _det.detect(im)
                if fa and fa[0].score > best + 0.05:
                    rot, best = r, fa[0].score
            out = []
            for i, fr in frames:
                uid = f"{rec['id']}__f{i:05d}"
                r = dict(rec, video=rec["id"], frame=i, n_frames=n, fps=fps, rot=rot)
                try:
                    out.append(_process_frame(_rot(fr, rot), r, uid))
                except Exception as e:  # noqa: BLE001
                    out.append(dict(r, uid=uid, face=-1, err=repr(e)[:200]))
            return out
        if rec["media"] == "parquet":
            import pyarrow.parquet as pq
            out = []
            pf = pq.ParquetFile(rec["src"])
            for b in pf.iter_batches(batch_size=256):
                for row in b.to_pylist():
                    stem = "?"
                    try:
                        stem = Path(row["Filepath"]["path"]).stem
                        img = cv2.imdecode(np.frombuffer(row["Filepath"]["bytes"], np.uint8), cv2.IMREAD_COLOR)
                        lab = int(row["Class"] == "spoof")
                        r = dict(media="image", src=rec["src"], id=stem, label=lab, attack="spoof" if lab else "live",
                                 group=f"celeba_{stem}", split=rec["split"], video=stem, frame=0)
                        if img is None:
                            out.append(dict(r, uid=stem, face=-1))
                            continue
                        o = _process_frame(img, r, stem)
                        gb = row["Bbox"]
                        o.update(gt_x1=gb[0], gt_y1=gb[1], gt_x2=gb[2], gt_y2=gb[3])
                        out.append(o)
                    except Exception as e:  # noqa: BLE001
                        out.append(dict(media="image", src=rec["src"], id=stem, uid=stem, label=-1, attack="", group=f"celeba_{stem}",
                                        split=rec["split"], video=stem, frame=0, face=-1, err=repr(e)[:200]))
            return out
    except Exception as e:  # noqa: BLE001
        return [dict(rec, uid=rec.get("id", "?"), face=-1, err=repr(e)[:200])]
    return []


def main():
    for ds in [a for a in sys.argv[1:] if not a.startswith("--")]:
        existing_df = None
        out_path = CACHE / "index" / f"{ds}.parquet"
        if ds == "celeba" and "--force" not in sys.argv and out_path.exists():
            existing_df = pd.read_parquet(out_path)
            skip = {Path(str(s)).name for s in existing_df["src"].dropna().unique()}
            recs = list(idx_celeba(skip_src_names=skip))
            print(ds, "incremental: existing rows", len(existing_df), "skipped shards", len(skip), flush=True)
        else:
            recs = list(INDEXERS[ds]())
        print(ds, "media:", len(recs), flush=True)
        if not recs:
            continue
        rows = []
        nproc = min(12, len(recs))
        with Pool(nproc, initializer=_init, initargs=(ds,)) as pool:
            for r in tqdm(pool.imap_unordered(work, recs, chunksize=1 if recs[0]["media"] != "image" else 16), total=len(recs), mininterval=5):
                rows.extend(r)
        df = pd.DataFrame(rows)
        df.insert(0, "dataset", ds)
        if existing_df is not None:
            df = pd.concat([existing_df, df], ignore_index=True).drop_duplicates(subset=["uid"], keep="first")
        (CACHE / "index").mkdir(parents=True, exist_ok=True)
        df.to_parquet(out_path)
        if ds == "nuaa":
            shutil.rmtree(NUAA_TMP, ignore_errors=True)
        print(ds, "rows", len(df), "face found", int((df.face == 1).sum()), "no face", int((df.face == 0).sum()), "error", int((df.face == -1).sum()))
        print(df.groupby(["split", "label"]).size().to_string(), flush=True)


if __name__ == "__main__":
    main()
