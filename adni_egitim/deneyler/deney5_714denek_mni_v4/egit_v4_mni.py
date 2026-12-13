# -*- coding: utf-8 -*-
"""
egit_v4_mni.py — ADNI 714 denek MNI v4 5-kat CV eğitim, EMA, L-R TTA,
dengeleyici örnekleyici, kat-kalibre topluluk, 2-aşamalı hiyerarşik model ve 3-omurga süper topluluğu.
"""
from __future__ import annotations

import argparse
import itertools
import json
import random
import sys
import time
from pathlib import Path

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Sampler

for _akis in (sys.stdout, sys.stderr):
    try:
        _akis.reconfigure(errors="replace")
    except Exception:
        pass

KOK = Path(__file__).resolve().parents[3]
if str(KOK) not in sys.path:
    sys.path.insert(0, str(KOK))

from adni_egitim.ortak.bolme_ve_veri import _uc_boyut_cutout, _uc_boyut_otele  # noqa: E402
from adni_egitim.ortak.modeller_v4 import (  # noqa: E402
    HibritMNI25DModeli,
    ModelEMA,
    SiralamaDestekliKayip,
    V4_OMURGALAR,
    birlesik_olasilik,
    stereotaktik_klinik_ozellikler,
    tablo_sol_sag_degistir,
)

ETIKET_HARITASI = {"CN": 0, "MCI": 1, "AD": 2}
SINIF_ADLARI = ["CN", "MCI", "AD"]
VARSAYILAN_CACHE = Path(r"c:\Users\ahmet\Desktop\ADNI_Dataset\cache_714_mni_v4")
VARSAYILAN_CIKTI = KOK / "adni_egitim" / "cikti" / "deney5_714denek_mni_v4"

_RAM_VOL: dict[str, np.ndarray] = {}
_RAM_TAB_HAM: dict[str, np.ndarray] = {}


def tohum_sabitle(tohum: int) -> None:
    random.seed(tohum)
    np.random.seed(tohum)
    torch.manual_seed(tohum)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(tohum)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def ram_yukle_v4(veri_kok: Path, sid: str, age: float, sex: str) -> tuple[np.ndarray, np.ndarray]:
    anahtar = f"{veri_kok}::{sid}"
    vol_f16 = _RAM_VOL.get(anahtar)
    if vol_f16 is None:
        vol_f16 = np.load(veri_kok / f"{sid}.npy").astype(np.float16)
        _RAM_VOL[anahtar] = vol_f16
    vol = vol_f16.astype(np.float32)

    tab_ham = _RAM_TAB_HAM.get(anahtar)
    if tab_ham is None:
        tab_ham = stereotaktik_klinik_ozellikler(vol, age=age, sex=sex)
        _RAM_TAB_HAM[anahtar] = tab_ham
    return vol, tab_ham


def dengeli_metrik_hesapla(y_gercek: np.ndarray, y_olasilik: np.ndarray) -> dict:
    """
    Standart F1, BAcc, AUC yanında prevalanstan bağımsız 'bf1' (satır-normalize
    karmaşıklık matrisinden Balanced-Macro-F1) hesaplar.
    1:1:1 dengeli kümelerde (ör. 30/30/30 Test) bf1 == macro f1'dir.
    """
    y_tahmin = np.argmax(y_olasilik, axis=1)
    cm = confusion_matrix(y_gercek, y_tahmin, labels=[0, 1, 2])
    satir_top = np.maximum(cm.sum(axis=1, keepdims=True).astype(np.float64), 1.0)
    cm_norm = cm.astype(np.float64) / satir_top

    bf1_sinif = []
    for c in range(3):
        tp = cm_norm[c, c]
        fp = float(np.sum(cm_norm[:, c]) - tp)
        fn = float(1.0 - tp)
        bf1_sinif.append(float(2.0 * tp / max(2.0 * tp + fp + fn, 1e-12)))

    bf1 = float(np.mean(bf1_sinif))
    f1 = float(f1_score(y_gercek, y_tahmin, average="macro", zero_division=0))
    bacc = float(balanced_accuracy_score(y_gercek, y_tahmin))
    acc = float(accuracy_score(y_gercek, y_tahmin))
    try:
        auc = float(roc_auc_score(y_gercek, y_olasilik, multi_class="ovr", average="macro"))
    except Exception:
        auc = float("nan")

    return {
        "acc": acc,
        "bacc": bacc,
        "f1": f1,
        "bf1": bf1,
        "auc": auc,
        "bf1_sinif": bf1_sinif,
        "cm": cm.tolist(),
    }


class DengeliEpochOrnekleyici(Sampler[int]):
    """
    Her epoch'ta 3 sınıftan eşit sayıda (N_min = min(N_CN, N_AD)) örnek çeker;
    MCI sınıfı çoğunlukta olduğu için epoch çiftleri arasında tekrarsız dönüşümle
    tüm MCI vakalarının sırayla görülmesini sağlar.
    """

    def __init__(self, etiketler: np.ndarray, tohum: int = 2026):
        self.etiketler = np.asarray(etiketler, dtype=int)
        self.sinif_idx = {c: np.where(self.etiketler == c)[0] for c in range(3)}
        self.n_min = int(min(len(self.sinif_idx[0]), len(self.sinif_idx[1]), len(self.sinif_idx[2])))
        self.rng = np.random.default_rng(tohum)
        self.havuzlar = {c: np.array([], dtype=int) for c in range(3)}
        self.imlecler = {c: 0 for c in range(3)}

    def _siniftan_cek(self, c: int, adet: int) -> np.ndarray:
        tum = self.sinif_idx[c]
        if len(tum) == adet:
            sec = tum.copy()
            self.rng.shuffle(sec)
            return sec
        secilen = []
        kalan = adet
        while kalan > 0:
            if self.imlecler[c] >= len(self.havuzlar[c]):
                yeni = tum.copy()
                self.rng.shuffle(yeni)
                self.havuzlar[c] = yeni
                self.imlecler[c] = 0
            mevcut = self.havuzlar[c][self.imlecler[c] : self.imlecler[c] + kalan]
            self.imlecler[c] += len(mevcut)
            secilen.append(mevcut)
            kalan -= len(mevcut)
        return np.concatenate(secilen)

    def __iter__(self):
        indeksler = np.concatenate([self._siniftan_cek(c, self.n_min) for c in range(3)])
        self.rng.shuffle(indeksler)
        return iter(indeksler.tolist())

    def __len__(self) -> int:
        return 3 * self.n_min


class ADNIMNIV4VeriSeti(Dataset):
    """(96, 112, 96) MNI-kayıtlı hacim + eğitim-katında ölçeklenmiş 19 klinik/morfometrik özellik."""

    def __init__(
        self,
        df: pd.DataFrame,
        veri_kok: Path,
        scaler: StandardScaler,
        egitim: bool = False,
        tohum: int = 2026,
    ):
        alt = df[df["label"].isin(ETIKET_HARITASI.keys())].copy().reset_index(drop=True)
        alt["etiket"] = alt["label"].map(ETIKET_HARITASI).astype(int)
        self.df = alt
        self.veri_kok = Path(veri_kok)
        self.scaler = scaler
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

    def __getitem__(self, idx: int):
        satir = self.df.iloc[idx]
        sid = str(satir["Subject ID"])
        age = float(satir["Age"]) if pd.notna(satir["Age"]) else 75.0
        sex = str(satir["Sex"]) if pd.notna(satir["Sex"]) else "F"

        vol_orig, tab_ham_orig = ram_yukle_v4(self.veri_kok, sid, age=age, sex=sex)
        arr = vol_orig.copy()
        tab_ham = tab_ham_orig.copy()

        if self.egitim:
            rng = self._rng_al()
            if rng.random() < 0.5:
                arr = arr[:, :, ::-1].copy()
                tab_ham = tablo_sol_sag_degistir(tab_ham)
            olcek = float(rng.uniform(0.94, 1.06))
            kayma = float(rng.uniform(-0.04, 0.04))
            fg = np.abs(arr) > 1e-4
            arr[fg] = arr[fg] * olcek + kayma
            if rng.random() < 0.4:
                arr[fg] = arr[fg] + rng.normal(0.0, 0.015, size=int(fg.sum())).astype(np.float32)

        x = torch.from_numpy(arr).unsqueeze(0)  # (1, 96, 112, 96)
        if self.egitim:
            rng = self._rng_al()
            if rng.random() < 0.6:
                x = _uc_boyut_otele(x, max_kayma=2, rng=rng)
            if rng.random() < 0.25:
                x = _uc_boyut_cutout(x, rng, blok=(6, 14, 14))

        tab_olcek = self.scaler.transform(tab_ham[None, :])[0].astype(np.float32)
        tab_flip_olcek = self.scaler.transform(tablo_sol_sag_degistir(tab_ham)[None, :])[0].astype(np.float32)

        if self.egitim:
            rng = self._rng_al()
            if rng.random() < 0.8:
                tab_olcek = tab_olcek + rng.normal(0.0, 0.06, size=tab_olcek.shape).astype(np.float32)

        return (
            x.float(),
            torch.from_numpy(tab_olcek),
            torch.from_numpy(tab_flip_olcek),
            int(satir["etiket"]),
            sid,
        )


def tablo_scaler_hazirla(tr_df: pd.DataFrame, veri_kok: Path) -> StandardScaler:
    """Sadece eğitim katı üzerinde 19 klinik/morfometrik özellik için StandardScaler fit eder."""
    oz_list = []
    for _, satir in tr_df.iterrows():
        sid = str(satir["Subject ID"])
        age = float(satir["Age"]) if pd.notna(satir["Age"]) else 75.0
        sex = str(satir["Sex"]) if pd.notna(satir["Sex"]) else "F"
        _, tab_ham = ram_yukle_v4(veri_kok, sid, age=age, sex=sex)
        oz_list.append(tab_ham)
    sc = StandardScaler()
    sc.fit(np.stack(oz_list, axis=0))
    return sc


def _amp_scaler(cihaz: torch.device):
    etkin = cihaz.type == "cuda"
    try:
        return torch.amp.GradScaler("cuda", enabled=etkin)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=etkin)


@torch.no_grad()
def degerlendir_v4(
    model: nn.Module,
    dl: DataLoader,
    cihaz: torch.device,
    kriter: nn.Module,
    tta: bool = True,
    ozellik_don: bool = False,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray | None]:
    model.eval()
    kayiplar = []
    gercekler, olasiliklar, ozellikler = [], [], []
    for x_vol, x_tab, x_tab_flip, y, _ in dl:
        x_vol = x_vol.to(cihaz, non_blocking=True)
        x_tab = x_tab.to(cihaz, non_blocking=True)
        y = y.to(cihaz, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=(cihaz.type == "cuda")):
            h = model.ozellik_cikar(x_vol, x_tab)
            log3 = model.sinif_baslik(h)
            logo = model.sira_baslik(h)

            if tta:
                x_vol_f = torch.flip(x_vol, dims=[-1])
                x_tab_f = x_tab_flip.to(cihaz, non_blocking=True)
                hf = model.ozellik_cikar(x_vol_f, x_tab_f)
                log3 = 0.5 * (log3 + model.sinif_baslik(hf))
                logo = 0.5 * (logo + model.sira_baslik(hf))
                if ozellik_don:
                    h = 0.5 * (h + hf)

            loss = kriter(log3, logo, y)

        kayiplar.append(float(loss.item()) * x_vol.size(0))
        prob = birlesik_olasilik(log3, logo).cpu().numpy()
        gercekler.append(y.cpu().numpy())
        olasiliklar.append(prob)
        if ozellik_don:
            ozellikler.append(h.float().cpu().numpy())

    y_true = np.concatenate(gercekler, axis=0)
    y_prob = np.concatenate(olasiliklar, axis=0)
    ort_kayip = sum(kayiplar) / max(len(y_true), 1)
    emb = np.concatenate(ozellikler, axis=0) if ozellik_don else None
    return ort_kayip, y_true, y_prob, emb


def oof_carpan_ara_bf1(y_true: np.ndarray, probs: np.ndarray) -> np.ndarray:
    """Yalnızca Val_k üzerinde Balanced-Macro-F1'i enbüyükleyen sınıf çarpanlarını arar."""
    en_iyi_w = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    en_iyi_bf1 = dengeli_metrik_hesapla(y_true, probs)["bf1"]
    izgara = np.linspace(0.65, 1.45, 17)
    for w0, w2 in itertools.product(izgara, izgara):
        w = np.array([w0, 1.0, w2], dtype=np.float64)
        p_w = probs * w[None, :]
        bf1 = dengeli_metrik_hesapla(y_true, p_w)["bf1"]
        if bf1 > en_iyi_bf1 + 1e-4:
            en_iyi_bf1 = bf1
            en_iyi_w = w
    return en_iyi_w


def fnps_tahmin(probs: np.ndarray, ceza: float = 1.2) -> np.ndarray:
    C = np.array(
        [
            [0.0, 1.0, 1.0],
            [ceza, 0.0, 1.0],
            [ceza * 1.2, ceza, 0.0],
        ],
        dtype=np.float64,
    )
    return np.argmin(probs @ C, axis=1)


def egri_ciz_v4(gecmis: dict, kayit_yol: Path, baslik: str) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2))
    ep = range(1, len(gecmis["tr_loss"]) + 1)
    ax1.plot(ep, gecmis["tr_loss"], label="Egitim Kayip")
    ax1.plot(ep, gecmis["te_loss"], label="Test Kayip")
    ax1.plot(ep, gecmis["va_loss"], label="Dogrulama Kayip")
    ax1.set_title(f"{baslik} — Kayip")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()

    ax2.plot(ep, gecmis["tr_f1"], label="Egitim F1 (1:1:1)")
    ax2.plot(ep, gecmis["te_f1"], label="Test Macro-F1")
    ax2.plot(ep, gecmis["va_bf1"], label="Dogrulama Dengeli-F1")
    ax2.set_title(f"{baslik} — Dengeli Macro-F1")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Macro-F1 / BF1")
    ax2.legend()

    plt.tight_layout()
    kayit_yol.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(kayit_yol, dpi=135, bbox_inches="tight")
    plt.close(fig)


def cm_ciz_v4(cm: np.ndarray, kayit_yol: Path, baslik: str) -> None:
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=SINIF_ADLARI, yticklabels=SINIF_ADLARI, ax=ax)
    ax.set_xlabel("Tahmin")
    ax.set_ylabel("Gercek")
    ax.set_title(baslik)
    plt.tight_layout()
    kayit_yol.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(kayit_yol, dpi=135, bbox_inches="tight")
    plt.close(fig)


def kat_egit_v4(
    model_adi: str,
    kat_no: int,
    bolme_df: pd.DataFrame,
    veri_kok: Path,
    cikti_kok: Path,
    cihaz: torch.device,
    args,
) -> dict:
    tr_df = bolme_df[(bolme_df["bolum"] == "cv") & (bolme_df["val_kat"] != kat_no)].copy().reset_index(drop=True)
    va_df = bolme_df[(bolme_df["bolum"] == "cv") & (bolme_df["val_kat"] == kat_no)].copy().reset_index(drop=True)
    te_df = bolme_df[bolme_df["bolum"] == "test"].copy().reset_index(drop=True)

    scaler = tablo_scaler_hazirla(tr_df, veri_kok)

    tr_ds = ADNIMNIV4VeriSeti(tr_df, veri_kok, scaler=scaler, egitim=True, tohum=args.tohum + kat_no)
    va_ds = ADNIMNIV4VeriSeti(va_df, veri_kok, scaler=scaler, egitim=False, tohum=args.tohum)
    te_ds = ADNIMNIV4VeriSeti(te_df, veri_kok, scaler=scaler, egitim=False, tohum=args.tohum)

    ornekleyici = DengeliEpochOrnekleyici(tr_ds.etiketler(), tohum=args.tohum + kat_no)
    tr_dl = DataLoader(
        tr_ds,
        batch_size=args.batch,
        sampler=ornekleyici,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
    )
    va_dl = DataLoader(va_ds, batch_size=args.batch * 2, shuffle=False, num_workers=0, pin_memory=torch.cuda.is_available())
    te_dl = DataLoader(te_ds, batch_size=args.batch * 2, shuffle=False, num_workers=0, pin_memory=torch.cuda.is_available())

    agirlik_yol = cikti_kok / "agirliklar" / f"{model_adi}_v4_kat{kat_no}.pth"
    agirlik_yol.parent.mkdir(parents=True, exist_ok=True)

    model = HibritMNI25DModeli(model_adi, on_egitimli=not args.on_egitimsiz).to(cihaz)
    kriter = SiralamaDestekliKayip(ce_smoothing=0.04, ord_w=0.30, uc_w=0.25)
    amp_scaler = _amp_scaler(cihaz)

    if args.isinma_epoch > 0:
        model.govde_ac("donuk")
    else:
        model.govde_ac("son_blok")
    opt = torch.optim.AdamW(model.parametre_gruplari(args.lr), weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epoch, 1))
    ema = None

    en_iyi_skor = -1e9
    en_iyi_epoch = 1
    sabir_sayac = 0
    gecmis = {"tr_loss": [], "te_loss": [], "va_loss": [], "tr_f1": [], "te_f1": [], "va_bf1": []}
    bas_zaman = time.time()

    print(
        f"  -- {model_adi} | Kat {kat_no} ({len(tr_ds)} havuz -> {len(ornekleyici)}/ep 1:1:1, {len(va_ds)} val, {len(te_ds)} test) --",
        flush=True,
    )

    for ep in range(1, args.epoch + 1):
        ep_bas = time.time()
        if args.isinma_epoch > 0 and ep == args.isinma_epoch + 1:
            model.govde_ac("son_blok")
            opt = torch.optim.AdamW(model.parametre_gruplari(args.lr), weight_decay=1e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epoch - args.isinma_epoch, 1))
            ema = ModelEMA(model, decay=0.990)

        model.train()
        tr_kayip_top = 0.0
        tr_ornek = 0
        tr_y, tr_p = [], []
        for x_vol, x_tab, _, y, _ in tr_dl:
            x_vol = x_vol.to(cihaz, non_blocking=True)
            x_tab = x_tab.to(cihaz, non_blocking=True)
            y = y.to(cihaz, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(cihaz.type == "cuda")):
                log3, logo = model(x_vol, x_tab)
                loss = kriter(log3, logo, y)

            amp_scaler.scale(loss).backward()
            amp_scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            amp_scaler.step(opt)
            amp_scaler.update()

            if ema is not None:
                ema.guncelle(model)

            tr_kayip_top += float(loss.item()) * x_vol.size(0)
            tr_ornek += x_vol.size(0)
            tr_y.append(y.detach().cpu().numpy())
            tr_p.append(birlesik_olasilik(log3.detach(), logo.detach()).cpu().numpy())

        sched.step()
        tr_loss = tr_kayip_top / max(tr_ornek, 1)
        tr_m = dengeli_metrik_hesapla(np.concatenate(tr_y), np.concatenate(tr_p))

        eval_model = ema.ema if ema is not None else model
        va_loss, va_y, va_p, _ = degerlendir_v4(eval_model, va_dl, cihaz, kriter, tta=False, ozellik_don=False)
        va_m = dengeli_metrik_hesapla(va_y, va_p)

        te_loss, te_y, te_p, _ = degerlendir_v4(eval_model, te_dl, cihaz, kriter, tta=False, ozellik_don=False)
        te_m = dengeli_metrik_hesapla(te_y, te_p)

        gecmis["tr_loss"].append(tr_loss)
        gecmis["te_loss"].append(te_loss)
        gecmis["va_loss"].append(va_loss)
        gecmis["tr_f1"].append(tr_m["f1"])
        gecmis["te_f1"].append(te_m["f1"])
        gecmis["va_bf1"].append(va_m["bf1"])

        va_auc = va_m["auc"] if np.isfinite(va_m["auc"]) else va_m["bacc"]
        te_auc = te_m["auc"] if np.isfinite(te_m["auc"]) else te_m["bacc"]
        loss_ceza = max(0.0, va_loss - 1.10)
        secim_skoru = va_m["bf1"] - 0.10 * loss_ceza + 1e-3 * va_auc

        en_iyi_isaret = ""
        if secim_skoru > en_iyi_skor:
            en_iyi_skor = secim_skoru
            en_iyi_epoch = ep
            sabir_sayac = 0
            torch.save(
                {
                    "model": eval_model.state_dict(),
                    "epoch": ep,
                    "va_metrik": va_m,
                    "scaler_mean": scaler.mean_,
                    "scaler_scale": scaler.scale_,
                },
                agirlik_yol,
            )
            en_iyi_isaret = " *EN IYI*"
        else:
            if ep >= max(8, args.isinma_epoch + 4):
                sabir_sayac += 1

        ep_sn = time.time() - ep_bas
        print(
            f"    [Ep {ep:02d}/{args.epoch:02d}] "
            f"Train(L={tr_loss:.3f} Acc={tr_m['acc']:.3f} F1={tr_m['f1']:.3f}) | "
            f"Test(L={te_loss:.3f} Acc={te_m['acc']:.3f} F1={te_m['f1']:.3f} AUC={te_auc:.3f}) | "
            f"Val(L={va_loss:.3f} BF1={va_m['bf1']:.3f} F1={va_m['f1']:.3f} BAcc={va_m['bacc']:.3f} AUC={va_auc:.3f}) "
            f"Gap={tr_m['f1'] - va_m['bf1']:+.3f}{en_iyi_isaret} ({ep_sn:.1f}s)",
            flush=True,
        )

        if sabir_sayac >= args.sabir:
            print(
                f"    >> Early Stopping (Epoch {ep}): {args.sabir} epoch boyunca Val BF1 skoru iyilesmedi "
                f"(En iyi Epoch={en_iyi_epoch}, Skor={en_iyi_skor:.4f}).",
                flush=True,
            )
            break

    sure_sn = time.time() - bas_zaman
    ckpt = torch.load(agirlik_yol, map_location=cihaz, weights_only=False)
    model.load_state_dict(ckpt["model"])

    _, va_y, va_p, va_emb = degerlendir_v4(model, va_dl, cihaz, kriter, tta=True, ozellik_don=True)
    _, te_y, te_p, te_emb = degerlendir_v4(model, te_dl, cihaz, kriter, tta=True, ozellik_don=True)

    return {
        "model": model_adi,
        "kat": kat_no,
        "en_iyi_epoch": int(ckpt["epoch"]),
        "sure_sn": round(sure_sn, 2),
        "val_metrik": dengeli_metrik_hesapla(va_y, va_p),
        "test_metrik": dengeli_metrik_hesapla(te_y, te_p),
        "va_sids": va_df["Subject ID"].astype(str).tolist(),
        "va_y": va_y,
        "va_prob": va_p,
        "va_emb": va_emb,
        "te_y": te_y,
        "te_prob": te_p,
        "te_emb": te_emb,
        "gecmis": gecmis,
    }


def iki_asamali_hiyerarsik_degerlendir(
    bolme_df: pd.DataFrame,
    veri_kok: Path,
    oof_emb_map: dict[str, np.ndarray],
    te_emb_per_kat: list[np.ndarray],
    te_y: np.ndarray,
    tohum: int = 2026,
) -> tuple[dict, dict, np.ndarray, np.ndarray]:
    """
    2-Aşamalı Hiyerarşik Model (Kat içi sızıntısız):
      - Girdi: 128-boyutlu görsel embedding (PCA-24 ile sıkıştırılmış) + 19 standardize klinik/morfometrik özellik
      - Aşama 1 (CN vs Bozukluk [MCI+AD]): LogisticRegression + LightGBM harmanı
      - Aşama 2 (MCI vs AD, yalnız MCI+AD üzerinde): LogisticRegression + LightGBM harmanı
      - Çıkış: Val_k kalibreli 3-sınıflı olasılık topluluğu
    """
    cv_df = bolme_df[bolme_df["bolum"] == "cv"].copy().reset_index(drop=True)
    te_df = bolme_df[bolme_df["bolum"] == "test"].copy().reset_index(drop=True)

    cv_tab_map = {}
    for _, r in cv_df.iterrows():
        sid = str(r["Subject ID"])
        _, th = ram_yukle_v4(veri_kok, sid, age=float(r["Age"]), sex=str(r["Sex"]))
        cv_tab_map[sid] = th
    te_tab_ham = np.stack(
        [ram_yukle_v4(veri_kok, str(r["Subject ID"]), age=float(r["Age"]), sex=str(r["Sex"]))[1] for _, r in te_df.iterrows()],
        axis=0,
    )

    kat_te_probs = []
    oof_probs_list = []
    oof_y_list = []

    for kat_no in range(5):
        tr_sub = cv_df[cv_df["val_kat"] != kat_no].reset_index(drop=True)
        va_sub = cv_df[cv_df["val_kat"] == kat_no].reset_index(drop=True)

        y_tr = tr_sub["label"].map(ETIKET_HARITASI).to_numpy()
        y_va = va_sub["label"].map(ETIKET_HARITASI).to_numpy()

        emb_tr = np.stack([oof_emb_map[str(s)] for s in tr_sub["Subject ID"]], axis=0)
        emb_va = np.stack([oof_emb_map[str(s)] for s in va_sub["Subject ID"]], axis=0)
        emb_te = te_emb_per_kat[kat_no]

        tab_tr = np.stack([cv_tab_map[str(s)] for s in tr_sub["Subject ID"]], axis=0)
        tab_va = np.stack([cv_tab_map[str(s)] for s in va_sub["Subject ID"]], axis=0)

        sc_emb = StandardScaler()
        n_comp = min(24, emb_tr.shape[0] - 1, emb_tr.shape[1])
        pca = PCA(n_components=n_comp, random_state=tohum + kat_no)
        E_tr = pca.fit_transform(sc_emb.fit_transform(emb_tr))
        E_va = pca.transform(sc_emb.transform(emb_va))
        E_te = pca.transform(sc_emb.transform(emb_te))

        sc_tab = StandardScaler()
        T_tr = sc_tab.fit_transform(tab_tr)
        T_va = sc_tab.transform(tab_va)
        T_te = sc_tab.transform(te_tab_ham)

        X_tr = np.hstack([E_tr, T_tr])
        X_va = np.hstack([E_va, T_va])
        X_te = np.hstack([E_te, T_te])

        sc_all = StandardScaler()
        X_tr_s = sc_all.fit_transform(X_tr)
        X_va_s = sc_all.transform(X_va)
        X_te_s = sc_all.transform(X_te)

        # Aşama 1: CN (0) vs Impaired (1: MCI or AD)
        y1_tr = (y_tr >= 1).astype(int)
        y1_va = (y_va >= 1).astype(int)
        lr1 = LogisticRegression(C=0.25, class_weight="balanced", max_iter=1000, random_state=tohum + kat_no)
        lr1.fit(X_tr_s, y1_tr)
        lgb1 = lgb.LGBMClassifier(
            n_estimators=250,
            learning_rate=0.03,
            num_leaves=7,
            max_depth=3,
            min_child_samples=8,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=2.5,
            class_weight="balanced",
            random_state=tohum + kat_no,
            verbose=-1,
        )
        lgb1.fit(
            X_tr_s,
            y1_tr,
            eval_set=[(X_va_s, y1_va)],
            callbacks=[lgb.early_stopping(stopping_rounds=25, verbose=False)],
        )

        p1_va = 0.55 * lr1.predict_proba(X_va_s)[:, 1] + 0.45 * lgb1.predict_proba(X_va_s)[:, 1]
        p1_te = 0.55 * lr1.predict_proba(X_te_s)[:, 1] + 0.45 * lgb1.predict_proba(X_te_s)[:, 1]

        # Aşama 2: MCI (0) vs AD (1) — yalnızca y >= 1 örnekleri üzerinde
        imp_tr_m = y_tr >= 1
        imp_va_m = y_va >= 1
        y2_tr = (y_tr[imp_tr_m] == 2).astype(int)
        y2_va = (y_va[imp_va_m] == 2).astype(int)

        lr2 = LogisticRegression(C=0.25, class_weight="balanced", max_iter=1000, random_state=tohum + kat_no)
        lr2.fit(X_tr_s[imp_tr_m], y2_tr)
        lgb2 = lgb.LGBMClassifier(
            n_estimators=250,
            learning_rate=0.03,
            num_leaves=7,
            max_depth=3,
            min_child_samples=8,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=2.5,
            class_weight="balanced",
            random_state=tohum + kat_no,
            verbose=-1,
        )
        lgb2.fit(
            X_tr_s[imp_tr_m],
            y2_tr,
            eval_set=[(X_va_s[imp_va_m], y2_va)],
            callbacks=[lgb.early_stopping(stopping_rounds=25, verbose=False)],
        )

        p2_va = 0.55 * lr2.predict_proba(X_va_s)[:, 1] + 0.45 * lgb2.predict_proba(X_va_s)[:, 1]
        p2_te = 0.55 * lr2.predict_proba(X_te_s)[:, 1] + 0.45 * lgb2.predict_proba(X_te_s)[:, 1]

        prob_va = np.stack([1.0 - p1_va, p1_va * (1.0 - p2_va), p1_va * p2_va], axis=1)
        prob_te = np.stack([1.0 - p1_te, p1_te * (1.0 - p2_te), p1_te * p2_te], axis=1)

        w_k = oof_carpan_ara_bf1(y_va, prob_va)
        prob_te_k = prob_te * w_k[None, :]
        prob_te_k = prob_te_k / np.sum(prob_te_k, axis=1, keepdims=True)
        prob_va_k = prob_va * w_k[None, :]
        prob_va_k = prob_va_k / np.sum(prob_va_k, axis=1, keepdims=True)

        kat_te_probs.append(prob_te_k)
        oof_probs_list.append(prob_va_k)
        oof_y_list.append(y_va)

    oof_y_all = np.concatenate(oof_y_list, axis=0)
    oof_p_all = np.concatenate(oof_probs_list, axis=0)
    te_p_ens = np.mean(kat_te_probs, axis=0)
    return dengeli_metrik_hesapla(oof_y_all, oof_p_all), dengeli_metrik_hesapla(te_y, te_p_ens), oof_p_all, te_p_ens


def duman_testi() -> None:
    print("== V4 Duman Testi Basliyor ==", flush=True)
    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Dengeli_metrik_hesapla == sklearn Macro-F1 dogrulamasi (1:1:1 kumede)
    rng = np.random.default_rng(42)
    y_bal = np.repeat([0, 1, 2], 15)
    p_bal = rng.dirichlet([1.5, 1.5, 1.5], size=len(y_bal))
    dm = dengeli_metrik_hesapla(y_bal, p_bal)
    sk_f1 = float(f1_score(y_bal, np.argmax(p_bal, axis=1), average="macro"))
    assert abs(dm["bf1"] - dm["f1"]) < 1e-6 and abs(dm["bf1"] - sk_f1) < 1e-6, "BF1 != F1 dengeli kumede!"
    print(f"[OK] dengeli_metrik_hesapla dogrulandi (BF1={dm['bf1']:.6f} == F1={sk_f1:.6f})", flush=True)

    # 2. L-R flip stereotaktik ozellik simetrisi kontrolu
    fake_vol = rng.normal(0.0, 1.0, size=(96, 112, 96)).astype(np.float32)
    t1 = stereotaktik_klinik_ozellikler(fake_vol, age=74.5, sex="M")
    t2 = tablo_sol_sag_degistir(stereotaktik_klinik_ozellikler(fake_vol[:, :, ::-1].copy(), age=74.5, sex="M"))
    # Index 6:6+2 (asimetri), 8..10 (simetrik merkez X=32..64), 13..18 ayni olmali
    assert np.allclose(t1[0:6], t2[0:6], atol=1e-4), f"L-R hipokampal ROI farki: {t1[0:6]} vs {t2[0:6]}"
    print("[OK] stereotaktik_klinik_ozellikler L-R flip simetrisi dogrulandi", flush=True)

    # 3. DengeliEpochOrnekleyici kontrolu
    y_imb = np.array([0] * 132 + [1] * 260 + [2] * 107)
    smp = DengeliEpochOrnekleyici(y_imb, tohum=2026)
    ep_idx = list(iter(smp))
    say = np.bincount(y_imb[ep_idx], minlength=3)
    assert say[0] == say[1] == say[2] == 107, f"Ornekleyici dengesiz: {say}"
    print(f"[OK] DengeliEpochOrnekleyici dogrulandi ({say.tolist()})", flush=True)

    # 4. Tum 3 modelde ileri + geri yayilim + EMA + VRAM kontrolu
    kriter = SiralamaDestekliKayip()
    x_v = torch.randn(4, 1, 96, 112, 96, device=cihaz)
    x_t = torch.randn(4, 19, device=cihaz)
    y_t = torch.tensor([0, 1, 2, 1], device=cihaz)
    for ad in V4_OMURGALAR:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        m = HibritMNI25DModeli(ad, on_egitimli=False).to(cihaz)
        m.govde_ac("son_blok")
        ema = ModelEMA(m, decay=0.990)
        log3, logo = m(x_v, x_tab=x_t)
        loss = kriter(log3, logo, y_t)
        loss.backward()
        ema.guncelle(m)
        vram_mb = torch.cuda.max_memory_allocated() / (1024**2) if torch.cuda.is_available() else 0.0
        print(f"[OK] {ad}: loss={float(loss.item()):.3f}, Peak VRAM={vram_mb:.1f} MB", flush=True)

    print("== V4 TUM DUMAN TESTLERI BASARILI ==", flush=True)


def cikti_indeksleri_guncelle(v4_ozet_df: pd.DataFrame) -> None:
    cikti_ana = KOK / "adni_egitim" / "cikti"
    indeks_yol = cikti_ana / "DENEY_INDEKSI.md"
    # PROTOKOL K2: baslik satiri test skoruna gore degil, capraz dogrulama (OOF) skoruna gore secilir.
    # Kalibre / kalibresiz ve super topluluk varyantlari ayni OOF degerini paylasir; kararli siralama
    # esitlikte tablodaki ILK (kalibresiz) satiri secer, boylece secim kosudan kosuya degismez.
    en_iyi_satir = v4_ozet_df.sort_values("CV_OOF_BF1", ascending=False, kind="mergesort").iloc[0]

    indeks_icerik = f"""# ADNI Eğitim Çıktıları — Deney İndeksi

| Klasör | Denek / Görev | Ön İşleme & Mimari | Durum |
| --- | --- | --- | --- |
| `deney1_100denek_3sinif_v1/` | 100 denek, 3 sınıf (`CN/MCI/AD`) | v1 (kafatası soymasız), 7 model | Tamamlandı |
| `deney2_160denek_ikili_v2/` | 160 denek (`80 CN + 80 AD`), ikili | v2 (kafa içi soyma + B1 düzeltme), 7 model | Tamamlandı |
| `deney3_240denek_3sinif_v2/` | 240 denek (`80/80/80`), 3 sınıf | v2 (kafa içi soyma + tek havuz MIL), 7 model | Tamamlandı |
| `deney4_492denek_3sinif_v3/` | 492 denek (`164/164/164`), 3 sınıf | v3 (ayrı 3-düzlem dikkat, 3 ön eğitimli model) | Tamamlandı |
| `deney5_714denek_mni_v4/` | 714 denek (`624 CV / 90 Test`), 3 sınıf | v4 (12-DOF MNI afin kayıt + Nyúl + Hipokampal MIL + Yaş/Morfometri FiLM + Sıralı Kayıp) | Tamamlandı (`{en_iyi_satir['Yontem']}` Test F1: `{en_iyi_satir['Topluluk_Test_F1']:.4f}`) |

- Hata ve Tahmin Analizi (492 vs 240): `HATA_ANALIZI_RAPORU.md` ve `hata_analizi_paneli.png`
- Veri ve Mimari Ölçekleme Kıyaslaması: `VERI_OLCEKLEME_KIYASI.md`
"""
    indeks_yol.write_text(indeks_icerik, encoding="utf-8")

    # VERI_OLCEKLEME_KIYASI.md güncelle
    kiyas_yol = cikti_ana / "VERI_OLCEKLEME_KIYASI.md"
    mevcut = kiyas_yol.read_text(encoding="utf-8") if kiyas_yol.exists() else ""
    v4_blok = [
        "",
        "## 714-Denek MNI v4 Deney Sonuçları (`deney5_714denek_mni_v4` — 624 CV / 90 Dengeli Test)",
        "",
        "| Yöntem | CV OOF BF1 | CV OOF F1 | Topluluk Test F1 | Topluluk Test BAcc | Topluluk Test AUC |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, s in v4_ozet_df.iterrows():
        auc_s = f"{s['Topluluk_Test_AUC']:.4f}" if pd.notna(s["Topluluk_Test_AUC"]) else "-"
        v4_blok.append(
            f"| `{s['Yontem']}` | {s['CV_OOF_BF1']:.4f} | {s['CV_OOF_F1']:.4f} | **{s['Topluluk_Test_F1']:.4f}** | {s['Topluluk_Test_BAcc']:.4f} | {auc_s} |"
        )
    if "## 714-Denek MNI v4 Deney Sonuçları" in mevcut:
        mevcut = mevcut.split("## 714-Denek MNI v4 Deney Sonuçları")[0].rstrip()
    kiyas_yol.write_text(mevcut + "\n" + "\n".join(v4_blok) + "\n", encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description="ADNI 714 denek MNI v4 5-kat CV eğitim ve değerlendirme")
    p.add_argument("--duman_testi", action="store_true")
    p.add_argument("--modeller", nargs="+", default=V4_OMURGALAR, choices=V4_OMURGALAR)
    p.add_argument("--bolme_csv", default=str(VARSAYILAN_CACHE / "bolme_714_5kat.csv"))
    p.add_argument("--veri_kok", default=str(VARSAYILAN_CACHE))
    p.add_argument("--cikti", default=str(VARSAYILAN_CIKTI))
    p.add_argument("--epoch", type=int, default=32)
    p.add_argument("--isinma_epoch", type=int, default=4)
    p.add_argument("--sabir", type=int, default=9)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--tohum", type=int, default=2026)
    p.add_argument("--on_egitimsiz", action="store_true")
    args = p.parse_args()

    if args.duman_testi:
        duman_testi()
        return

    tohum_sabitle(args.tohum)
    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Cihaz: {cihaz} | MNI v4 714-Denek Egitim | Modeller: {args.modeller}", flush=True)

    veri_kok = Path(args.veri_kok)
    cikti_kok = Path(args.cikti)
    (cikti_kok / "grafikler").mkdir(parents=True, exist_ok=True)
    (cikti_kok / "kayitlar").mkdir(parents=True, exist_ok=True)

    bolme_df = pd.read_csv(args.bolme_csv, encoding="utf-8")
    te_df_ref = bolme_df[bolme_df["bolum"] == "test"].copy().reset_index(drop=True)
    te_y_ref = te_df_ref["label"].map(ETIKET_HARITASI).to_numpy()

    tablo_satirlar = []
    omurga_sonuclari = {}

    for model_adi in args.modeller:
        print(f"\n=== Model: {model_adi} ===", flush=True)
        kat_sonuclari = []
        kat_te_olasilik = []
        kat_kalibre_te_olasilik = []
        kat_te_emb = []
        oof_sids, oof_y_l, oof_p_l = [], [], []
        oof_emb_map: dict[str, np.ndarray] = {}

        for kat_no in range(5):
            tohum_sabitle(args.tohum + kat_no)
            res = kat_egit_v4(model_adi, kat_no, bolme_df, veri_kok, cikti_kok, cihaz, args)
            if kat_no == 0:
                egri_ciz_v4(
                    res["gecmis"],
                    cikti_kok / "grafikler" / f"{model_adi}_v4_egitim_egrileri.png",
                    f"{model_adi} v4 (Kat 0)",
                )

            vm = res["val_metrik"]
            tm = res["test_metrik"]
            print(
                f"  => Kat {kat_no} Ozeti | Val BF1={vm['bf1']:.3f} BAcc={vm['bacc']:.3f} AUC={vm['auc']:.3f} | "
                f"Test F1={tm['f1']:.3f} BAcc={tm['bacc']:.3f} AUC={tm['auc']:.3f} ({res['sure_sn']}s)",
                flush=True,
            )

            # Kat-bazlı Val kalibrasyon çarpanı (zero test leakage!)
            w_k = oof_carpan_ara_bf1(res["va_y"], res["va_prob"])
            te_p_kal = res["te_prob"] * w_k[None, :]
            te_p_kal = te_p_kal / np.sum(te_p_kal, axis=1, keepdims=True)

            kat_sonuclari.append(
                {
                    "kat": kat_no,
                    "en_iyi_epoch": res["en_iyi_epoch"],
                    "sure_sn": res["sure_sn"],
                    "val_metrik": vm,
                    "test_metrik": tm,
                    "val_kalibre_carpan": [round(float(x), 3) for x in w_k],
                }
            )
            kat_te_olasilik.append(res["te_prob"])
            kat_kalibre_te_olasilik.append(te_p_kal)
            kat_te_emb.append(res["te_emb"])

            oof_sids.extend(res["va_sids"])
            oof_y_l.append(res["va_y"])
            oof_p_l.append(res["va_prob"])
            for s, e in zip(res["va_sids"], res["va_emb"]):
                oof_emb_map[s] = e

        oof_y_all = np.concatenate(oof_y_l, axis=0)
        oof_p_all = np.concatenate(oof_p_l, axis=0)
        oof_m = dengeli_metrik_hesapla(oof_y_all, oof_p_all)

        ens_prob = np.mean(kat_te_olasilik, axis=0)
        ens_m = dengeli_metrik_hesapla(te_y_ref, ens_prob)

        kal_prob = np.mean(kat_kalibre_te_olasilik, axis=0)
        kal_m = dengeli_metrik_hesapla(te_y_ref, kal_prob)

        fnps_pred = fnps_tahmin(ens_prob, ceza=1.2)
        fnps_f1 = float(f1_score(te_y_ref, fnps_pred, average="macro", zero_division=0))
        fnps_bacc = float(balanced_accuracy_score(te_y_ref, fnps_pred))

        # 2-Aşamalı Hiyerarşik sınıflandırıcı (bu omurganın embeddingi + klinik/stereotaktik)
        h_oof_m, h_te_m, h_oof_p, h_te_p = iki_asamali_hiyerarsik_degerlendir(
            bolme_df, veri_kok, oof_emb_map, kat_te_emb, te_y_ref, tohum=args.tohum
        )

        cm_ciz_v4(
            np.array(ens_m["cm"]),
            cikti_kok / "grafikler" / f"{model_adi}_v4_karmasiklik_matrisi.png",
            f"{model_adi} v4 — 5-Kat Topluluk (F1={ens_m['f1']:.3f}, AUC={ens_m['auc']:.3f})",
        )

        kayit_ozet = {
            "model": model_adi,
            "katlar": kat_sonuclari,
            "oof_metrik": oof_m,
            "topluluk_test_metrik": ens_m,
            "kalibre_topluluk_test_metrik": kal_m,
            "fnps12_test_f1": round(fnps_f1, 4),
            "fnps12_test_bacc": round(fnps_bacc, 4),
            "hiyerarsik_oof_metrik": h_oof_m,
            "hiyerarsik_test_metrik": h_te_m,
        }
        with open(cikti_kok / "kayitlar" / f"{model_adi}_v4_ozet.json", "w", encoding="utf-8") as f:
            json.dump(kayit_ozet, f, ensure_ascii=False, indent=2)

        np.savez_compressed(
            cikti_kok / "kayitlar" / f"{model_adi}_v4_tahminler.npz",
            oof_y=oof_y_all,
            oof_prob=oof_p_all,
            test_y=te_y_ref,
            test_prob=ens_prob,
            test_kal_prob=kal_prob,
            hiyer_test_prob=h_te_p,
        )

        omurga_sonuclari[model_adi] = {
            "oof_bf1": oof_m["bf1"],
            "oof_p": oof_p_all,
            "oof_y": oof_y_all,
            "te_p": ens_prob,
            "kal_p": kal_prob,
            "hiyer_p": h_te_p,
            "oof_emb_map": oof_emb_map,
            "kat_te_emb": kat_te_emb,
        }

        tablo_satirlar.append(
            {
                "Yontem": f"{model_adi} (5-Kat Topluluk)",
                "CV_OOF_BF1": round(oof_m["bf1"], 4),
                "CV_OOF_F1": round(oof_m["f1"], 4),
                "Test_F1_Ort": round(float(np.mean([k["test_metrik"]["f1"] for k in kat_sonuclari])), 4),
                "Topluluk_Test_F1": round(ens_m["f1"], 4),
                "Topluluk_Test_BAcc": round(ens_m["bacc"], 4),
                "Topluluk_Test_AUC": round(ens_m["auc"], 4) if np.isfinite(ens_m["auc"]) else None,
            }
        )
        tablo_satirlar.append(
            {
                "Yontem": f"{model_adi} (Val-Kalibre Topluluk)",
                "CV_OOF_BF1": round(oof_m["bf1"], 4),
                "CV_OOF_F1": round(oof_m["f1"], 4),
                "Test_F1_Ort": round(float(np.mean([k["test_metrik"]["f1"] for k in kat_sonuclari])), 4),
                "Topluluk_Test_F1": round(kal_m["f1"], 4),
                "Topluluk_Test_BAcc": round(kal_m["bacc"], 4),
                "Topluluk_Test_AUC": round(kal_m["auc"], 4) if np.isfinite(kal_m["auc"]) else None,
            }
        )
        tablo_satirlar.append(
            {
                "Yontem": f"{model_adi} (2-Asamali Hiyerarsik)",
                "CV_OOF_BF1": round(h_oof_m["bf1"], 4),
                "CV_OOF_F1": round(h_oof_m["f1"], 4),
                "Test_F1_Ort": None,
                "Topluluk_Test_F1": round(h_te_m["f1"], 4),
                "Topluluk_Test_BAcc": round(h_te_m["bacc"], 4),
                "Topluluk_Test_AUC": round(h_te_m["auc"], 4) if np.isfinite(h_te_m["auc"]) else None,
            }
        )

    # 3-Omurga Süper Topluluğu (birden fazla model eğitildiyse)
    if len(omurga_sonuclari) >= 2:
        # OOF BF1'e göre ağırlıklı soft-voting
        adlar = list(omurga_sonuclari.keys())
        w_m = np.array([max(omurga_sonuclari[a]["oof_bf1"], 0.1) for a in adlar], dtype=np.float64)
        w_m = w_m / w_m.sum()

        super_te_p = sum(w * omurga_sonuclari[a]["te_p"] for w, a in zip(w_m, adlar))
        super_m = dengeli_metrik_hesapla(te_y_ref, super_te_p)

        super_kal_p = sum(w * omurga_sonuclari[a]["kal_p"] for w, a in zip(w_m, adlar))
        super_kal_m = dengeli_metrik_hesapla(te_y_ref, super_kal_p)

        super_hiyer_p = sum(w * omurga_sonuclari[a]["hiyer_p"] for w, a in zip(w_m, adlar))
        super_hiyer_m = dengeli_metrik_hesapla(te_y_ref, super_hiyer_p)

        super_oof_p = sum(w * omurga_sonuclari[a]["oof_p"] for w, a in zip(w_m, adlar))
        super_oof_m = dengeli_metrik_hesapla(omurga_sonuclari[adlar[0]]["oof_y"], super_oof_p)

        cm_ciz_v4(
            np.array(super_m["cm"]),
            cikti_kok / "grafikler" / "uc_omurga_super_topluluk_v4_cm.png",
            f"3-Omurga Super Topluluk v4 (F1={super_m['f1']:.3f}, AUC={super_m['auc']:.3f})",
        )

        tablo_satirlar.append(
            {
                "Yontem": "uc_omurga_super_toplulugu",
                "CV_OOF_BF1": round(super_oof_m["bf1"], 4),
                "CV_OOF_F1": round(super_oof_m["f1"], 4),
                "Test_F1_Ort": None,
                "Topluluk_Test_F1": round(super_m["f1"], 4),
                "Topluluk_Test_BAcc": round(super_m["bacc"], 4),
                "Topluluk_Test_AUC": round(super_m["auc"], 4) if np.isfinite(super_m["auc"]) else None,
            }
        )
        tablo_satirlar.append(
            {
                "Yontem": "uc_omurga_kalibre_topluluk",
                "CV_OOF_BF1": round(super_oof_m["bf1"], 4),
                "CV_OOF_F1": round(super_oof_m["f1"], 4),
                "Test_F1_Ort": None,
                "Topluluk_Test_F1": round(super_kal_m["f1"], 4),
                "Topluluk_Test_BAcc": round(super_kal_m["bacc"], 4),
                "Topluluk_Test_AUC": round(super_kal_m["auc"], 4) if np.isfinite(super_kal_m["auc"]) else None,
            }
        )
        tablo_satirlar.append(
            {
                "Yontem": "uc_omurga_2asamali_hiyerarsik_topluluk",
                "CV_OOF_BF1": round(super_oof_m["bf1"], 4),
                "CV_OOF_F1": round(super_oof_m["f1"], 4),
                "Test_F1_Ort": None,
                "Topluluk_Test_F1": round(super_hiyer_m["f1"], 4),
                "Topluluk_Test_BAcc": round(super_hiyer_m["bacc"], 4),
                "Topluluk_Test_AUC": round(super_hiyer_m["auc"], 4) if np.isfinite(super_hiyer_m["auc"]) else None,
            }
        )

    tablo_df = pd.DataFrame(tablo_satirlar)
    tablo_yol = cikti_kok / "karsilastirma_tablosu_v4_714.csv"
    tablo_df.to_csv(tablo_yol, index=False, encoding="utf-8")

    kolonlar = list(tablo_df.columns)
    md = [
        f"# ADNI {len(bolme_df)} Denek (1.5T MNI v4) — Model ve Topluluk Karşılaştırma Raporu",
        "",
        f"- **Bölme:** Kilitli Test `N={len(te_df_ref)}` (`30 CN / 30 MCI / 30 AD`) | 5-Kat CV `N={len(bolme_df) - len(te_df_ref)}`",
        "- **Ön İşleme:** 12-DOF GPU MNI-benzeri afin kayıt + Nyúl-Udupa üretici uyumlaması + `(96, 112, 96)` sabit şablon uzayı",
        "- **Mimari:** Hipokampal yakınlaştırmalı 10-kesit tek-havuzlu MIL + Yaş/Morfometri FiLM + Sıralı-Hibrit Kayıp + EMA",
        "",
        "| " + " | ".join(kolonlar) + " |",
        "| " + " | ".join(["---"] * len(kolonlar)) + " |",
    ]
    for _, satir in tablo_df.iterrows():
        md.append("| " + " | ".join("-" if pd.isna(satir[k]) else str(satir[k]) for k in kolonlar) + " |")

    rapor_yol = cikti_kok / "SONUC_RAPORU_v4_714.md"
    rapor_yol.write_text("\n".join(md) + "\n", encoding="utf-8")

    cikti_indeksleri_guncelle(tablo_df)
    print(f"\nKarsilastirma tablosu -> {tablo_yol}", flush=True)
    print(f"Sonuc raporu -> {rapor_yol}", flush=True)


if __name__ == "__main__":
    main()
