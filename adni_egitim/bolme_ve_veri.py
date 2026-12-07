# -*- coding: utf-8 -*-
"""
bolme_ve_veri.py — Denek düzeyinde sızıntısız 80/20 + 5-kat bölme, RAM önbellekli 3B PyTorch Dataset.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

for _akis in (sys.stdout, sys.stderr):
    try:
        _akis.reconfigure(errors="replace")
    except Exception:
        pass

ETIKET_HARITASI_UC = {"CN": 0, "MCI": 1, "AD": 2}
ETIKET_HARITASI_IKILI = {"CN": 0, "AD": 1}

# Disk darboğazını önlemek için modül düzeyi RAM önbelleği (~240 hacim ≈ 480 MB)
_RAM_ONBELLEK: dict[str, np.ndarray] = {}


def ramden_yukle(veri_kok: Path, sid: str) -> np.ndarray:
    anahtar = f"{veri_kok}::{sid}"
    arr = _RAM_ONBELLEK.get(anahtar)
    if arr is None:
        arr = np.load(veri_kok / f"{sid}.npy").astype(np.float16)
        _RAM_ONBELLEK[anahtar] = arr
    return arr.astype(np.float32)


def gorev_etiket_haritasi(gorev: str) -> dict[str, int]:
    if gorev == "uc":
        return dict(ETIKET_HARITASI_UC)
    if gorev == "ikili":
        return dict(ETIKET_HARITASI_IKILI)
    raise ValueError(f"Desteklenmeyen görev: {gorev} (uc | ikili)")


def bolme_olustur(manifest_df: pd.DataFrame, tohum: int = 42) -> pd.DataFrame:
    """%20 kilitli test + %80 üzerinde 5-kat tabakalı bölme üretir ve sızıntısızlığı doğrular."""
    df = manifest_df.copy().reset_index(drop=True)
    if df["Subject ID"].duplicated().any():
        raise ValueError("Manifest içinde mükerrer Subject ID var!")

    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=tohum)
    cv_idx, test_idx = next(sss.split(df, df["label"]))

    df["bolum"] = "cv"
    df.loc[test_idx, "bolum"] = "test"
    df["val_kat"] = -1

    cv_df = df.iloc[cv_idx].copy().reset_index(drop=True)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=tohum)
    for kat_no, (_, val_pos) in enumerate(skf.split(cv_df, cv_df["label"])):
        val_sid = set(cv_df.iloc[val_pos]["Subject ID"])
        df.loc[df["Subject ID"].isin(val_sid), "val_kat"] = kat_no

    test_sid = set(df[df["bolum"] == "test"]["Subject ID"])
    cv_sid = set(df[df["bolum"] == "cv"]["Subject ID"])
    assert len(test_sid & cv_sid) == 0, "Test ve CV denek kümeleri kesişiyor!"

    for kat_no in range(5):
        tr_sid = set(df[(df["bolum"] == "cv") & (df["val_kat"] != kat_no)]["Subject ID"])
        va_sid = set(df[(df["bolum"] == "cv") & (df["val_kat"] == kat_no)]["Subject ID"])
        assert len(tr_sid & va_sid) == 0, f"Kat {kat_no}: train ve val kesişiyor!"
        assert len(tr_sid & test_sid) == 0, f"Kat {kat_no}: train ve test kesişiyor!"
        assert len(va_sid & test_sid) == 0, f"Kat {kat_no}: val ve test kesişiyor!"

    return df


def _uc_boyut_otele(x: torch.Tensor, max_kayma: int = 3, rng: np.random.Generator | None = None) -> torch.Tensor:
    """Sıfır dolgulu rastgele 3B öteleme (C, D, H, W)."""
    if rng is None:
        return x
    _, d, h, w = x.shape
    dz = int(rng.integers(-max_kayma, max_kayma + 1))
    dy = int(rng.integers(-max_kayma, max_kayma + 1))
    dx = int(rng.integers(-max_kayma, max_kayma + 1))
    if dz == 0 and dy == 0 and dx == 0:
        return x
    out = torch.zeros_like(x)

    def _aralik(shift: int, boyut: int):
        if shift >= 0:
            return slice(0, boyut - shift), slice(shift, boyut)
        return slice(-shift, boyut), slice(0, boyut + shift)

    sz_src, sz_dst = _aralik(dz, d)
    sy_src, sy_dst = _aralik(dy, h)
    sx_src, sx_dst = _aralik(dx, w)
    out[:, sz_dst, sy_dst, sx_dst] = x[:, sz_src, sy_src, sx_src]
    return out


def _uc_boyut_afin(x: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
    """3B rastgele aksiyel döndürme (±10°), ölçekleme ([0.90, 1.10]) ve öteleme (±6%)."""
    aci = float(rng.uniform(-10.0, 10.0)) * np.pi / 180.0
    olcek = float(rng.uniform(0.90, 1.10))
    tx = float(rng.uniform(-0.06, 0.06))
    ty = float(rng.uniform(-0.06, 0.06))
    tz = float(rng.uniform(-0.06, 0.06))
    c, s = np.cos(aci) / olcek, np.sin(aci) / olcek
    theta = torch.tensor(
        [[[1.0 / olcek, 0.0, 0.0, tz], [0.0, c, -s, ty], [0.0, s, c, tx]]],
        dtype=torch.float32,
    )
    grid = F.affine_grid(theta, size=(1, *x.shape), align_corners=False)
    out = F.grid_sample(x.unsqueeze(0), grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    return out.squeeze(0)


def _uc_boyut_cutout(x: torch.Tensor, rng: np.random.Generator, blok: tuple[int, int, int] = (10, 24, 24)) -> torch.Tensor:
    """Rastgele 3B bloğu sıfırlayarak tek bir bölgenin ezberlenmesini önler."""
    _, d, h, w = x.shape
    bd, bh, bw = min(blok[0], d), min(blok[1], h), min(blok[2], w)
    z0 = int(rng.integers(0, max(1, d - bd + 1)))
    y0 = int(rng.integers(0, max(1, h - bh + 1)))
    x0 = int(rng.integers(0, max(1, w - bw + 1)))
    out = x.clone()
    out[:, z0 : z0 + bd, y0 : y0 + bh, x0 : x0 + bw] = 0.0
    return out


class ADNI3DVeriSeti(Dataset):
    """RAM önbellekli (64, 128, 128) 3B MRI PyTorch Dataset sınıfı."""

    def __init__(
        self,
        df: pd.DataFrame,
        veri_kok: str | Path,
        gorev: str = "uc",
        egitim: bool = False,
        tohum: int = 42,
    ):
        harita = gorev_etiket_haritasi(gorev)
        alt = df[df["label"].isin(harita.keys())].copy().reset_index(drop=True)
        alt["etiket"] = alt["label"].map(harita).astype(int)
        self.df = alt
        self.kok = Path(veri_kok)
        self.egitim = egitim
        self.tohum = int(tohum)
        self._rng = None

    def _rng_al(self) -> np.random.Generator:
        if self._rng is None:
            self._rng = np.random.default_rng((torch.initial_seed() + self.tohum) % 2**32)
        return self._rng

    def __len__(self) -> int:
        return len(self.df)

    def etiketler(self) -> np.ndarray:
        return self.df["etiket"].to_numpy()

    def sinif_agirliklari(self) -> torch.Tensor:
        y = self.etiketler()
        n_sinif = int(y.max()) + 1
        say = np.bincount(y, minlength=n_sinif).astype(np.float32)
        w = say.sum() / (n_sinif * np.maximum(say, 1.0))
        return torch.tensor(w, dtype=torch.float32)

    def __getitem__(self, idx: int):
        satir = self.df.iloc[idx]
        sid = str(satir["Subject ID"])
        arr = ramden_yukle(self.kok, sid).copy()
        if self.egitim:
            rng = self._rng_al()
            if rng.random() < 0.5:
                arr = arr[:, :, ::-1].copy()
            olcek = float(rng.uniform(0.92, 1.08))
            kayma = float(rng.uniform(-0.06, 0.06))
            arr = arr * olcek + kayma
            if rng.random() < 0.4:
                arr = arr + rng.normal(0.0, 0.02, size=arr.shape).astype(np.float32)

        x = torch.from_numpy(arr).unsqueeze(0)  # (1, D, H, W)
        if self.egitim:
            rng = self._rng_al()
            if rng.random() < 0.7:
                x = _uc_boyut_otele(x, max_kayma=4, rng=rng)
            if rng.random() < 0.30:
                x = _uc_boyut_cutout(x, rng, blok=(8, 20, 20))
        return x.float(), int(satir["etiket"]), sid


def yukleyici_olustur(
    df: pd.DataFrame,
    veri_kok: str | Path,
    gorev: str,
    egitim: bool,
    batch: int = 4,
    isci: int = 0,
    tohum: int = 42,
) -> tuple[ADNI3DVeriSeti, DataLoader]:
    ds = ADNI3DVeriSeti(df=df, veri_kok=veri_kok, gorev=gorev, egitim=egitim, tohum=tohum)
    drop_last = bool(egitim and len(ds) > batch)
    dl = DataLoader(
        ds,
        batch_size=batch,
        shuffle=egitim,
        num_workers=isci,
        pin_memory=torch.cuda.is_available(),
        drop_last=drop_last,
    )
    return ds, dl


def main():
    p = argparse.ArgumentParser(description="ADNI 240 denek %20 test + 5-kat bölme oluşturucu")
    p.add_argument("--csv", default=r"c:\Users\ahmet\Desktop\tasarim-alzheimer\veri\adni_15t_240_dengeli.csv")
    p.add_argument("--cikti_tam", default=r"c:\Users\ahmet\Desktop\ADNI_Dataset\cache_240_15t\bolme_240_5kat.csv")
    p.add_argument("--cikti_harita", default=r"c:\Users\ahmet\Desktop\tasarim-alzheimer\adni_egitim\cikti\bolme_haritasi_240.csv")
    p.add_argument("--tohum", type=int, default=42)
    args = p.parse_args()

    manifest = pd.read_csv(args.csv, encoding="utf-8")
    bolme_df = bolme_olustur(manifest, tohum=args.tohum)

    tam_yol = Path(args.cikti_tam)
    tam_yol.parent.mkdir(parents=True, exist_ok=True)
    bolme_df.to_csv(tam_yol, index=False, encoding="utf-8")

    harita_yol = Path(args.cikti_harita)
    harita_yol.parent.mkdir(parents=True, exist_ok=True)
    bolme_df[["Subject ID", "bolum", "val_kat"]].to_csv(harita_yol, index=False, encoding="utf-8")

    test_say = bolme_df[bolme_df["bolum"] == "test"]["label"].value_counts().to_dict()
    cv_say = bolme_df[bolme_df["bolum"] == "cv"]["label"].value_counts().to_dict()
    print(f"Bolme hazir (0 kesisim dogrulandi): CV={len(bolme_df[bolme_df['bolum']=='cv'])} {cv_say} | Test={len(bolme_df[bolme_df['bolum']=='test'])} {test_say}")
    print(f"Tam bolme -> {tam_yol}")
    print(f"DUA-uyumlu harita -> {harita_yol}")


if __name__ == "__main__":
    main()
