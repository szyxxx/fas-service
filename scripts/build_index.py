"""Gabungkan indeks per dataset dan tetapkan protokol pembagian train/dev/test tanpa kebocoran subjek/kelompok.

Aturan:
  UNSEEN (uq_webcam, uq_ondevice, nuaa) : seluruhnya test, tidak pernah dipakai melatih atau menala (domain tak terlihat)
  MOBILE (uq_pair, udp, axon_cut, uq_display, axon_fas) : 40/25/35 per subjek, terstratifikasi per label kelompok
  lcc        : 50/25/25 per subjek (`lcc_id*`), terstratifikasi per label kelompok
  secondlife : fake_unknown -> test; lima subtipe bersih (realperson, fake_mannequin, fake_mask, fake_printed, fake_screen)
               dibagi 50/20/30 per kelompok dalam tiap subtipe
  casia      : split resmi test -> test; split resmi train dibagi per kelompok 85/15 menjadi train/dev
  celeba     : mengikuti pembagian shard (train / valid -> dev / test)
Pernyataan akhir memastikan himpunan `group` saling lepas antar train/dev/test pada tiap dataset.
"""
import glob
import hashlib
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MOBILE = ["uq_pair", "udp", "axon_cut", "uq_display", "axon_fas"]
UNSEEN = ["uq_webcam", "uq_ondevice", "nuaa"]
SL_CLEAN = ["realperson", "fake_mannequin", "fake_mask", "fake_printed", "fake_screen"]


def h(s: str) -> str:
    return hashlib.md5(s.encode()).hexdigest()


def strat_split(groups: list[str], fracs) -> dict:
    """Pembagian deterministik (urut hash) atas kelompok; `fracs` = (train, dev, test-sisa)."""
    gs = sorted(groups, key=h)
    n = len(gs)
    a = round(n * fracs[0])
    b = a + round(n * fracs[1])
    return {g: ("train" if i < a else "dev" if i < b else "test") for i, g in enumerate(gs)}


def split_groups_by_label(df: pd.DataFrame, m, fracs) -> None:
    """Pisahkan per `group`, terstratifikasi menurut label maksimum kelompok; ubah df.split pada baris m."""
    key = df[m].groupby("group").label.max()
    mp = {}
    for lab in sorted(key.unique()):
        mp.update(strat_split(key[key == lab].index.tolist(), fracs))
    df.loc[m, "split"] = df.loc[m, "group"].map(mp)


def main():
    df = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(ROOT / "data/cache/index/*.parquet")))], ignore_index=True)
    df["video"] = df["video"].fillna(df["uid"])
    for ds in df.dataset.unique():
        m = df.dataset == ds
        if ds in UNSEEN:
            df.loc[m, "split"] = "test"
        elif ds in MOBILE:
            split_groups_by_label(df, m, (0.40, 0.25, 0.35))
        elif ds == "lcc":
            split_groups_by_label(df, m, (0.50, 0.25, 0.25))
        elif ds == "secondlife":
            df.loc[m & (df.subtype == "fake_unknown"), "split"] = "test"
            for st in SL_CLEAN:
                split_groups_by_label(df, m & (df.subtype == st), (0.50, 0.20, 0.30))
        elif ds == "casia":
            tr = m & (df.split == "train")
            keys = df.loc[tr, "group"].unique().tolist()
            mp = strat_split(keys, (0.85, 0.15, 0.0))
            df.loc[tr, "split"] = df.loc[tr, "group"].map(mp)
            df.loc[m & (df.split != "train") & (df.split != "dev"), "split"] = "test"
        # celeba: pembagian shard dipertahankan

    # ---- pernyataan tanpa kebocoran
    for ds, d in df.groupby("dataset"):
        assert d.split.isin(["train", "dev", "test"]).all(), f"{ds}: split tak valid {d.split.unique()}"
        gs = {s: set(d[d.split == s].group) for s in ("train", "dev", "test")}
        for a, b in (("train", "dev"), ("train", "test"), ("dev", "test")):
            inter = gs[a] & gs[b]
            assert not inter, f"{ds}: kebocoran group {a}/{b}: {sorted(inter)[:5]} (+{len(inter)})"
        if ds in UNSEEN:
            assert not gs["train"] and not gs["dev"], f"{ds}: domain tak terlihat berisi train/dev"
    print("LEAKAGE CHECK OK: group saling lepas antar train/dev/test pada semua dataset; UNSEEN 100% test")

    df["domain"] = df.dataset.map(lambda d: "tak_terlihat" if d in UNSEEN else "terlihat")
    df["vid"] = df.dataset + "/" + df.video.astype(str)
    df.to_parquet(ROOT / "data/cache/index_all.parquet")
    ok = df[df.face == 1]

    pd.set_option("display.width", 250)
    print("\n== 1. Dataset x split x label: frame / video (face==1) ==")
    t = ok.groupby(["dataset", "split", "label"]).agg(frame=("uid", "size"), video=("vid", "nunique")).reset_index()
    t["fr/vid"] = t.frame.astype(str) + "/" + t.video.astype(str)
    t = t.pivot(index="dataset", columns=["split", "label"], values="fr/vid").fillna("-")
    t = t.reindex(columns=[(s, l) for s in ("train", "dev", "test") for l in (0, 1) if (s, l) in t.columns])
    t.columns = [f"{s}/{'live' if l == 0 else 'spoof'}" for s, l in t.columns]
    print(t.to_string())

    print("\n== 2. Jumlah frame per attack per split (face==1) ==")
    at = ok.groupby(["attack", "split"]).size().unstack("split").reindex(columns=["train", "dev", "test"]).fillna(0).astype(int)
    print(at.to_string())

    print("\n== 3. FTA per dataset ==")
    fta = df.groupby("dataset").apply(
        lambda d: pd.Series({"total": len(d), "face==1": int((d.face == 1).sum()), "no_face/err": int((d.face != 1).sum()),
                             "fta_rate": round(float((d.face != 1).mean()), 4)}), include_groups=False)
    fta["total"] = fta["total"].astype(int)
    print(fta.to_string())
    print("TOTAL", len(df), "face==1", len(ok))


if __name__ == "__main__":
    main()
