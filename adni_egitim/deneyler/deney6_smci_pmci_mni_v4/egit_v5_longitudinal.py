# -*- coding: utf-8 -*-
"""
egit_v5_longitudinal.py — Izole deney klasoru korumali, 3-fazli longitudinal
(sCN vs cAD -> sMCI vs pMCI) transfer ogrenme ve baz cizgi egitim hatti.
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import tempfile
import time
from datetime import datetime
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
    roc_curve,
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
from adni_egitim.deneyler.deney5_714denek_mni_v4.egit_v4_mni import _amp_scaler, ram_yukle_v4, tohum_sabitle  # noqa: E402
from adni_egitim.ortak.ortak_log import early_stop_yaz, epoch_satiri_yaz, kat_basligi_yaz  # noqa: E402
from adni_egitim.ortak.modeller_v4 import (  # noqa: E402
    HibritMNI25DModeli,
    ModelEMA,
    V4_OMURGALAR,
    tablo_sol_sag_degistir,
)

VARSAYILAN_CACHE = Path(r"c:\Users\ahmet\Desktop\ADNI_Dataset\cache_714_mni_v4")
VARSAYILAN_CIKTI = KOK / "adni_egitim" / "cikti" / "deney6_smci_pmci_mni_v4"


def cikti_klasoru_dogrula(cikti_kok: Path, uzerine_yaz: bool = False) -> None:
    """
    Zorunlu ayri klasor politikasi: eger hedef klasorde daha onceden baslamis
    veya tamamlanmis egitim ciktilari varsa (kayitlar/, agirliklar/,
    SONUC_RAPORU*.md, karsilastirma_tablosu*.csv) ve --uzerine_yaz verilmemisse
    egitimi baslatmaz.
    """
    if uzerine_yaz or not cikti_kok.exists():
        return
    cakisan = []
    for alt in ("kayitlar", "agirliklar"):
        p = cikti_kok / alt
        if p.exists() and any(p.iterdir()):
            cakisan.append(alt + "/")
    for desen in ("SONUC_RAPORU*.md", "karsilastirma_tablosu*.csv"):
        for f in cikti_kok.glob(desen):
            cakisan.append(f.name)
    if cakisan:
        raise RuntimeError(
            f"[KURAL IHLALI] '{cikti_kok}' klasorunde mevcut egitim ciktilari var ({', '.join(cakisan)}). "
            "Her yeni deney ayri bir klasore yazilmalidir (--cikti adni_egitim/cikti/deneyX_...) "
            "veya bilerek ezmek icin --uzerine_yaz kullanilmalidir."
        )


def _git_commit_al() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(KOK),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "bilinmiyor"


class HibritMNI25DIkili(HibritMNI25DModeli):
    """MNI v4 10-kesit hipokampal MIL + FiLM mimarisinin tek-logitli ikili surumu."""

    def __init__(
        self,
        omurga_adi: str,
        on_egitimli: bool = True,
        tab_boyut: int = 19,
        darbogaz: int = 192,
        giris_boyut: int = 160,
    ):
        super().__init__(
            omurga_adi=omurga_adi,
            on_egitimli=on_egitimli,
            tab_boyut=tab_boyut,
            darbogaz=darbogaz,
            giris_boyut=giris_boyut,
        )
        self.ikili_baslik = nn.Linear(128, 1)

    def parametre_gruplari(self, lr: float) -> list[dict]:
        gruplar = super().parametre_gruplari(lr)
        gruplar[0]["params"] = gruplar[0]["params"] + list(self.ikili_baslik.parameters())
        return gruplar

    def forward(self, x_vol: torch.Tensor, x_tab: torch.Tensor) -> torch.Tensor:
        h = self.ozellik_cikar(x_vol, x_tab)
        return self.ikili_baslik(h).squeeze(-1)


def agirlik_aktar(hedef_model: nn.Module, kaynak_sd: dict[str, torch.Tensor]) -> int:
    """Faz 1 (sCN vs cAD) agirliklarini Faz 2 (sMCI vs pMCI) modeline aktarir."""
    hedef_sd = hedef_model.state_dict()
    yuklenen = 0
    for k, v in kaynak_sd.items():
        if k in hedef_sd and hedef_sd[k].shape == v.shape:
            hedef_sd[k] = v.clone()
            yuklenen += 1
    hedef_model.load_state_dict(hedef_sd)
    return yuklenen


class IkiliYumusakKayip(nn.Module):
    """Label smoothing (eps=0.05) uygulanmis ikili BCEWithLogitsLoss."""

    def __init__(self, eps: float = 0.05):
        super().__init__()
        self.eps = float(eps)
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        y_f = y.float()
        y_smooth = y_f * (1.0 - self.eps) + 0.5 * self.eps
        return self.bce(logits.float(), y_smooth)


class DengeliIkiliOrnekleyici(Sampler[int]):
    """Her epoch'ta sinif 0 ve sinif 1'den esit sayida ornek ceker."""

    def __init__(self, etiketler: np.ndarray, tohum: int = 2026):
        self.etiketler = np.asarray(etiketler, dtype=int)
        self.idx0 = np.where(self.etiketler == 0)[0]
        self.idx1 = np.where(self.etiketler == 1)[0]
        n_min = min(len(self.idx0), len(self.idx1))
        n_max = max(len(self.idx0), len(self.idx1))
        self.sinif_basi = int(round(0.5 * (n_min + n_max)))
        self.rng = np.random.default_rng(tohum)
        self.havuzlar = {0: np.array([], dtype=int), 1: np.array([], dtype=int)}
        self.imlecler = {0: 0, 1: 0}

    def _cek(self, c: int, adet: int) -> np.ndarray:
        tum = self.idx0 if c == 0 else self.idx1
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
        idx = np.concatenate([self._cek(0, self.sinif_basi), self._cek(1, self.sinif_basi)])
        self.rng.shuffle(idx)
        return iter(idx.tolist())

    def __len__(self) -> int:
        return 2 * self.sinif_basi


class ADNIMNIV5IkiliVeriSeti(Dataset):
    """(96, 112, 96) MNI hacim + 19 klinik/stereotaktik ozellik (ikili gorev)."""

    def __init__(
        self,
        df: pd.DataFrame,
        veri_kok: Path,
        etiket_haritasi: dict[str, int],
        scaler: StandardScaler,
        egitim: bool = False,
        tohum: int = 2026,
    ):
        alt = df[df["label"].isin(etiket_haritasi.keys())].copy().reset_index(drop=True)
        alt["etiket"] = alt["label"].map(etiket_haritasi).astype(int)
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
            olcek = float(rng.uniform(0.92, 1.08))
            kayma = float(rng.uniform(-0.04, 0.04))
            fg = np.abs(arr) > 1e-4
            arr[fg] = arr[fg] * olcek + kayma
            if rng.random() < 0.45:
                arr[fg] = arr[fg] + rng.normal(0.0, 0.015, size=int(fg.sum())).astype(np.float32)

        x = torch.from_numpy(arr).unsqueeze(0)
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
                tab_olcek = tab_olcek + rng.normal(0.0, 0.08, size=tab_olcek.shape).astype(np.float32)

        return (
            x.float(),
            torch.from_numpy(tab_olcek),
            torch.from_numpy(tab_flip_olcek),
            int(satir["etiket"]),
            sid,
        )


def ikili_metrik_hesapla(y_true: np.ndarray, y_prob: np.ndarray, esik: float = 0.5) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    y_pred = (y_prob >= esik).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]
    sens = tp / max(tp + fn, 1)
    spec = tn / max(tn + fp, 1)
    bacc = float(balanced_accuracy_score(y_true, y_pred))
    f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    pos_f1 = float(f1_score(y_true, y_pred, pos_label=1, zero_division=0))
    acc = float(accuracy_score(y_true, y_pred))
    try:
        auc = float(roc_auc_score(y_true, y_prob))
    except Exception:
        auc = float("nan")
    return {
        "auc": auc,
        "bacc": bacc,
        "f1": f1,
        "pos_f1": pos_f1,
        "sens": float(sens),
        "spec": float(spec),
        "acc": acc,
        "esik": float(esik),
        "cm": cm.tolist(),
    }


def val_esik_bul(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Yalniz Val OOF uzerinde BAcc + 0.25 * MacroF1 enbuyukleyen esigi bulur."""
    en_iyi_e = 0.5
    en_iyi_skor = -1e9
    for e in np.linspace(0.25, 0.75, 51):
        m = ikili_metrik_hesapla(y_true, y_prob, esik=float(e))
        skor = m["bacc"] + 0.25 * m["f1"]
        if skor > en_iyi_skor + 1e-6:
            en_iyi_skor = skor
            en_iyi_e = float(e)
    return en_iyi_e


def _tablo_scaler_fit(tr_df: pd.DataFrame, veri_kok: Path) -> StandardScaler:
    oz = []
    for _, r in tr_df.iterrows():
        age = float(r["Age"]) if pd.notna(r["Age"]) else 75.0
        sex = str(r["Sex"]) if pd.notna(r["Sex"]) else "F"
        _, th = ram_yukle_v4(veri_kok, str(r["Subject ID"]), age=age, sex=sex)
        oz.append(th)
    sc = StandardScaler()
    sc.fit(np.stack(oz, axis=0))
    return sc


@torch.no_grad()
def degerlendir_ikili(
    model: nn.Module,
    dl: DataLoader,
    cihaz: torch.device,
    kriter: nn.Module,
    tta: bool = True,
    ozellik_don: bool = False,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray | None]:
    model.eval()
    kayiplar, gercekler, olasiliklar, ozellikler = [], [], [], []
    for x_vol, x_tab, x_tab_flip, y, _ in dl:
        x_vol = x_vol.to(cihaz, non_blocking=True)
        x_tab = x_tab.to(cihaz, non_blocking=True)
        y = y.to(cihaz, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=(cihaz.type == "cuda")):
            h = model.ozellik_cikar(x_vol, x_tab)
            logit = model.ikili_baslik(h).squeeze(-1)
            if tta:
                x_vol_f = torch.flip(x_vol, dims=[-1])
                x_tab_f = x_tab_flip.to(cihaz, non_blocking=True)
                hf = model.ozellik_cikar(x_vol_f, x_tab_f)
                logit = 0.5 * (logit + model.ikili_baslik(hf).squeeze(-1))
                if ozellik_don:
                    h = 0.5 * (h + hf)
            loss = kriter(logit, y)

        kayiplar.append(float(loss.item()) * x_vol.size(0))
        prob = torch.sigmoid(logit.float()).cpu().numpy()
        gercekler.append(y.cpu().numpy())
        olasiliklar.append(prob)
        if ozellik_don:
            ozellikler.append(h.float().cpu().numpy())

    y_true = np.concatenate(gercekler, axis=0)
    y_prob = np.concatenate(olasiliklar, axis=0)
    ort_loss = sum(kayiplar) / max(len(y_true), 1)
    emb = np.concatenate(ozellikler, axis=0) if ozellik_don else None
    return ort_loss, y_true, y_prob, emb


def _egri_ciz(gecmis: dict, kayit_yol: Path, baslik: str) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.0))
    ep = range(1, len(gecmis["tr_loss"]) + 1)
    ax1.plot(ep, gecmis["tr_loss"], label="Train Loss")
    ax1.plot(ep, gecmis["va_loss"], label="Val Loss")
    if "te_loss" in gecmis and gecmis["te_loss"]:
        ax1.plot(ep, gecmis["te_loss"], label="Test Loss")
    ax1.set_title(f"{baslik} - Kayip")
    ax1.set_xlabel("Epoch")
    ax1.legend()

    ax2.plot(ep, gecmis["tr_auc"], label="Train AUC")
    ax2.plot(ep, gecmis["va_auc"], label="Val AUC")
    if "te_auc" in gecmis and gecmis["te_auc"]:
        ax2.plot(ep, gecmis["te_auc"], label="Test AUC")
    ax2.set_title(f"{baslik} - ROC AUC")
    ax2.set_xlabel("Epoch")
    ax2.legend()

    plt.tight_layout()
    kayit_yol.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(kayit_yol, dpi=135, bbox_inches="tight")
    plt.close(fig)


def kat_egit_ikili(
    faz_adi: str,
    model_adi: str,
    kat_no: int,
    bolme_df: pd.DataFrame,
    veri_kok: Path,
    cikti_kok: Path,
    etiket_haritasi: dict[str, int],
    cihaz: torch.device,
    epoch: int,
    isinma_epoch: int,
    sabir: int,
    batch: int,
    lr: float,
    tohum: int,
    on_egitimli: bool = True,
    baslangic_ckpt: Path | None = None,
    te_df_harici: pd.DataFrame | None = None,
) -> dict:
    tr_df = bolme_df[(bolme_df["bolum"] == "cv") & (bolme_df["val_kat"] != kat_no)].copy().reset_index(drop=True)
    va_df = bolme_df[(bolme_df["bolum"] == "cv") & (bolme_df["val_kat"] == kat_no)].copy().reset_index(drop=True)
    if te_df_harici is not None:
        te_df = te_df_harici.copy().reset_index(drop=True)
    else:
        te_df = bolme_df[bolme_df["bolum"] == "test"].copy().reset_index(drop=True)

    scaler = _tablo_scaler_fit(tr_df, veri_kok)

    tr_ds = ADNIMNIV5IkiliVeriSeti(tr_df, veri_kok, etiket_haritasi, scaler, egitim=True, tohum=tohum + kat_no)
    va_ds = ADNIMNIV5IkiliVeriSeti(va_df, veri_kok, etiket_haritasi, scaler, egitim=False, tohum=tohum)
    te_ds = ADNIMNIV5IkiliVeriSeti(te_df, veri_kok, etiket_haritasi, scaler, egitim=False, tohum=tohum) if len(te_df) > 0 else None

    smp = DengeliIkiliOrnekleyici(tr_ds.etiketler(), tohum=tohum + kat_no)
    tr_dl = DataLoader(tr_ds, batch_size=batch, sampler=smp, num_workers=0, pin_memory=torch.cuda.is_available(), drop_last=True)
    va_dl = DataLoader(va_ds, batch_size=batch * 2, shuffle=False, num_workers=0, pin_memory=torch.cuda.is_available())
    te_dl = DataLoader(te_ds, batch_size=batch * 2, shuffle=False, num_workers=0, pin_memory=torch.cuda.is_available()) if te_ds is not None else None

    agirlik_yol = cikti_kok / "agirliklar" / f"{faz_adi}_{model_adi}_kat{kat_no}.pth"
    agirlik_yol.parent.mkdir(parents=True, exist_ok=True)

    model = HibritMNI25DIkili(model_adi, on_egitimli=on_egitimli).to(cihaz)
    if baslangic_ckpt is not None and baslangic_ckpt.exists():
        ck = torch.load(baslangic_ckpt, map_location=cihaz, weights_only=False)
        n_yuk = agirlik_aktar(model, ck["model"])
        if kat_no == 0:
            print(f"    [Transfer] {baslangic_ckpt.name} -> {n_yuk} katman aktarildi", flush=True)

    kriter = IkiliYumusakKayip(eps=0.05)
    amp_scaler = _amp_scaler(cihaz)

    if isinma_epoch > 0:
        model.govde_ac("donuk")
    else:
        model.govde_ac("son_blok")

    opt = torch.optim.AdamW(model.parametre_gruplari(lr), weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epoch, 1))
    ema = None

    en_iyi_skor = -1e9
    en_iyi_ep = 1
    sabir_sayac = 0
    gecmis = {"tr_loss": [], "va_loss": [], "te_loss": [], "tr_auc": [], "va_auc": [], "te_auc": []}
    bas = time.time()
    kat_basligi_yaz(model_adi, faz_adi, kat_no, len(tr_ds), len(va_ds), len(te_ds) if te_ds is not None else 0)

    for ep in range(1, epoch + 1):
        ep_bas = time.time()
        if isinma_epoch > 0 and ep == isinma_epoch + 1:
            model.govde_ac("son_blok")
            opt = torch.optim.AdamW(model.parametre_gruplari(lr), weight_decay=2e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epoch - isinma_epoch, 1))
            ema = ModelEMA(model, decay=0.990)

        model.train()
        tr_top, tr_n = 0.0, 0
        tr_y, tr_p = [], []
        for x_vol, x_tab, _, y, _ in tr_dl:
            x_vol = x_vol.to(cihaz, non_blocking=True)
            x_tab = x_tab.to(cihaz, non_blocking=True)
            y = y.to(cihaz, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(cihaz.type == "cuda")):
                logit = model(x_vol, x_tab)
                loss = kriter(logit, y)
            amp_scaler.scale(loss).backward()
            amp_scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            amp_scaler.step(opt)
            amp_scaler.update()

            if ema is not None:
                ema.guncelle(model)

            tr_top += float(loss.item()) * x_vol.size(0)
            tr_n += x_vol.size(0)
            tr_y.append(y.detach().cpu().numpy())
            tr_p.append(torch.sigmoid(logit.detach().float()).cpu().numpy())

        sched.step()
        tr_loss = tr_top / max(tr_n, 1)
        tr_m = ikili_metrik_hesapla(np.concatenate(tr_y), np.concatenate(tr_p))

        eval_model = ema.ema if ema is not None else model
        va_loss, va_y, va_p, _ = degerlendir_ikili(eval_model, va_dl, cihaz, kriter, tta=False, ozellik_don=False)
        va_m = ikili_metrik_hesapla(va_y, va_p)

        te_loss, te_m = None, None
        if te_dl is not None:
            te_loss, te_y, te_p, _ = degerlendir_ikili(eval_model, te_dl, cihaz, kriter, tta=False, ozellik_don=False)
            te_m = ikili_metrik_hesapla(te_y, te_p)
            gecmis["te_loss"].append(te_loss)
            gecmis["te_auc"].append(te_m["auc"])

        gecmis["tr_loss"].append(tr_loss)
        gecmis["va_loss"].append(va_loss)
        gecmis["tr_auc"].append(tr_m["auc"])
        gecmis["va_auc"].append(va_m["auc"])

        va_auc = va_m["auc"] if np.isfinite(va_m["auc"]) else va_m["bacc"]
        secim_skoru = 0.60 * va_auc + 0.40 * va_m["bacc"]
        en_iyi_mi = secim_skoru > en_iyi_skor
        if en_iyi_mi:
            en_iyi_skor = secim_skoru
            en_iyi_ep = ep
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
        else:
            if ep >= max(7, isinma_epoch + 3):
                sabir_sayac += 1

        epoch_satiri_yaz(
            ep, epoch, tr_loss, tr_m, va_loss, va_m,
            te_loss=te_loss, te_m=te_m, en_iyi=en_iyi_mi,
            sure_sn=time.time() - ep_bas, uc_sinif=False,
        )
        if sabir_sayac >= sabir:
            early_stop_yaz(ep, sabir, en_iyi_ep, en_iyi_skor)
            break

    ck = torch.load(agirlik_yol, map_location=cihaz, weights_only=False)
    model.load_state_dict(ck["model"])
    _, va_y, va_p, va_emb = degerlendir_ikili(model, va_dl, cihaz, kriter, tta=True, ozellik_don=True)
    te_y, te_p, te_emb = None, None, None
    if te_dl is not None:
        _, te_y, te_p, te_emb = degerlendir_ikili(model, te_dl, cihaz, kriter, tta=True, ozellik_don=True)

    return {
        "agirlik_yol": agirlik_yol,
        "en_iyi_epoch": int(ck["epoch"]),
        "sure_sn": round(time.time() - bas, 2),
        "va_sids": va_df["Subject ID"].astype(str).tolist(),
        "va_y": va_y,
        "va_prob": va_p,
        "va_emb": va_emb,
        "te_y": te_y,
        "te_prob": te_p,
        "te_emb": te_emb,
        "gecmis": gecmis,
    }


def _zero_shot_degerlendir(
    ckpt_list: list[Path],
    model_adi: str,
    smci_df: pd.DataFrame,
    veri_kok: Path,
    etiket_mci: dict[str, int],
    cihaz: torch.device,
    batch: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Faz 1 (sCN vs cAD) 5-kat toplulugu ile sMCI vs pMCI uzerinde zero-shot tahmin alir."""
    cv_df = smci_df[smci_df["bolum"] == "cv"].copy().reset_index(drop=True)
    te_df = smci_df[smci_df["bolum"] == "test"].copy().reset_index(drop=True)
    kriter = IkiliYumusakKayip(eps=0.05)

    cv_probs, te_probs = [], []
    cv_y_ref, te_y_ref = None, None

    for ck_yol in ckpt_list:
        ck = torch.load(ck_yol, map_location=cihaz, weights_only=False)
        sc = StandardScaler()
        sc.mean_ = ck["scaler_mean"]
        sc.scale_ = ck["scaler_scale"]
        sc.var_ = sc.scale_ ** 2
        sc.n_features_in_ = len(sc.mean_)

        model = HibritMNI25DIkili(model_adi, on_egitimli=False).to(cihaz)
        model.load_state_dict(ck["model"])

        cv_ds = ADNIMNIV5IkiliVeriSeti(cv_df, veri_kok, etiket_mci, sc, egitim=False)
        te_ds = ADNIMNIV5IkiliVeriSeti(te_df, veri_kok, etiket_mci, sc, egitim=False)
        cv_dl = DataLoader(cv_ds, batch_size=batch * 2, shuffle=False, num_workers=0)
        te_dl = DataLoader(te_ds, batch_size=batch * 2, shuffle=False, num_workers=0)

        _, cv_y, cv_p, _ = degerlendir_ikili(model, cv_dl, cihaz, kriter, tta=True, ozellik_don=False)
        _, te_y, te_p, _ = degerlendir_ikili(model, te_dl, cihaz, kriter, tta=True, ozellik_don=False)
        cv_probs.append(cv_p)
        te_probs.append(te_p)
        cv_y_ref, te_y_ref = cv_y, te_y

    return cv_y_ref, np.mean(cv_probs, axis=0), te_y_ref, np.mean(te_probs, axis=0)


def _hibrit_meta_degerlendir(
    smci_df: pd.DataFrame,
    veri_kok: Path,
    etiket_mci: dict[str, int],
    oof_emb_map: dict[str, np.ndarray],
    te_emb_list: list[np.ndarray],
    te_y_ref: np.ndarray,
    tohum: int = 2026,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Kat ici sizintisiz: PCA-16 embedding + 19 stereotaktik ozellik -> LR + LightGBM."""
    cv_df = smci_df[smci_df["bolum"] == "cv"].copy().reset_index(drop=True)
    te_df = smci_df[smci_df["bolum"] == "test"].copy().reset_index(drop=True)

    cv_tab = {
        str(r["Subject ID"]): ram_yukle_v4(veri_kok, str(r["Subject ID"]), float(r["Age"]), str(r["Sex"]))[1]
        for _, r in cv_df.iterrows()
    }
    te_tab = np.stack(
        [ram_yukle_v4(veri_kok, str(r["Subject ID"]), float(r["Age"]), str(r["Sex"]))[1] for _, r in te_df.iterrows()],
        axis=0,
    )

    oof_y_l, oof_p_l, kat_te_p = [], [], []
    for kat_no in range(5):
        tr_sub = cv_df[cv_df["val_kat"] != kat_no].reset_index(drop=True)
        va_sub = cv_df[cv_df["val_kat"] == kat_no].reset_index(drop=True)
        y_tr = tr_sub["label"].map(etiket_mci).to_numpy()
        y_va = va_sub["label"].map(etiket_mci).to_numpy()

        emb_tr = np.stack([oof_emb_map[str(s)] for s in tr_sub["Subject ID"]], axis=0)
        emb_va = np.stack([oof_emb_map[str(s)] for s in va_sub["Subject ID"]], axis=0)
        emb_te = te_emb_list[kat_no]

        tab_tr = np.stack([cv_tab[str(s)] for s in tr_sub["Subject ID"]], axis=0)
        tab_va = np.stack([cv_tab[str(s)] for s in va_sub["Subject ID"]], axis=0)

        sc_e = StandardScaler()
        n_comp = min(16, emb_tr.shape[0] - 1, emb_tr.shape[1])
        pca = PCA(n_components=n_comp, random_state=tohum + kat_no)
        E_tr = pca.fit_transform(sc_e.fit_transform(emb_tr))
        E_va = pca.transform(sc_e.transform(emb_va))
        E_te = pca.transform(sc_e.transform(emb_te))

        sc_t = StandardScaler()
        X_tr = np.hstack([E_tr, sc_t.fit_transform(tab_tr)])
        X_va = np.hstack([E_va, sc_t.transform(tab_va)])
        X_te = np.hstack([E_te, sc_t.transform(te_tab)])

        sc_all = StandardScaler()
        X_tr_s = sc_all.fit_transform(X_tr)
        X_va_s = sc_all.transform(X_va)
        X_te_s = sc_all.transform(X_te)

        lr_m = LogisticRegression(C=0.2, class_weight="balanced", max_iter=1000, random_state=tohum + kat_no)
        lr_m.fit(X_tr_s, y_tr)

        lgb_m = lgb.LGBMClassifier(
            n_estimators=200,
            learning_rate=0.03,
            num_leaves=6,
            max_depth=3,
            min_child_samples=8,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=3.0,
            class_weight="balanced",
            random_state=tohum + kat_no,
            verbose=-1,
        )
        lgb_m.fit(
            X_tr_s,
            y_tr,
            eval_set=[(X_va_s, y_va)],
            callbacks=[lgb.early_stopping(stopping_rounds=25, verbose=False)],
        )

        p_va = 0.55 * lr_m.predict_proba(X_va_s)[:, 1] + 0.45 * lgb_m.predict_proba(X_va_s)[:, 1]
        p_te = 0.55 * lr_m.predict_proba(X_te_s)[:, 1] + 0.45 * lgb_m.predict_proba(X_te_s)[:, 1]
        oof_y_l.append(y_va)
        oof_p_l.append(p_va)
        kat_te_p.append(p_te)

    return np.concatenate(oof_y_l), np.concatenate(oof_p_l), np.mean(kat_te_p, axis=0)


def deney_indeksine_ekle(cikti_kok: Path, en_iyi_satir: pd.Series) -> None:
    indeks_yol = KOK / "adni_egitim" / "cikti" / "DENEY_INDEKSI.md"
    klasor_adi = f"`{cikti_kok.name}/`"
    yeni_satir = (
        f"| {klasor_adi} | Longitudinal (DXSUM): Faz 1 `sCN/cAD` -> hedef `sMCI/pMCI` | "
        f"v4 MNI + sCN/cAD transfer (CV ile seçilen: `{en_iyi_satir['Yontem']}` "
        f"OOF AUC `{en_iyi_satir['OOF_AUC']:.4f}`, test AUC `{en_iyi_satir['Test_AUC']:.4f}`, "
        f"test F1 `{en_iyi_satir['Test_F1']:.4f}`) | Tamamlandı |"
    )
    if not indeks_yol.exists():
        indeks_yol.write_text(yeni_satir + "\n", encoding="utf-8")
        return

    satirlar = indeks_yol.read_text(encoding="utf-8").splitlines()
    guncel = []
    bulundu = False
    for s in satirlar:
        if s.startswith(f"| {klasor_adi}"):
            guncel.append(yeni_satir)
            bulundu = True
        else:
            guncel.append(s)
    if not bulundu:
        # Tablonun son satirindan (| ile baslayan son satir) hemen sonra ekle
        son_tablo = max((i for i, s in enumerate(guncel) if s.startswith("| ")), default=len(guncel) - 1)
        guncel.insert(son_tablo + 1, yeni_satir)
    indeks_yol.write_text("\n".join(guncel) + "\n", encoding="utf-8")


def duman_testi() -> None:
    print("== V5 Longitudinal Duman Testi Basliyor ==", flush=True)
    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Klasor ezme korumasi testi
    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        (td / "kayitlar").mkdir()
        (td / "kayitlar" / "dummy.json").write_text("{}", encoding="utf-8")
        engellendi = False
        try:
            cikti_klasoru_dogrula(td, uzerine_yaz=False)
        except RuntimeError:
            engellendi = True
        assert engellendi, "cikti_klasoru_dogrula dolu klasoru engellemedi!"
    print("[OK] Zorunlu ayri klasor ezme korumasi dogrulandi", flush=True)

    # 2. Ikili metrik + esik arama
    rng = np.random.default_rng(7)
    y_b = np.array([0] * 20 + [1] * 20)
    p_b = np.concatenate([rng.uniform(0.1, 0.55, 20), rng.uniform(0.45, 0.9, 20)])
    esik = val_esik_bul(y_b, p_b)
    m = ikili_metrik_hesapla(y_b, p_b, esik=esik)
    assert 0.25 <= esik <= 0.75 and np.isfinite(m["auc"]), "Ikili metrik/esik hatasi!"
    print(f"[OK] ikili_metrik_hesapla & val_esik_bul (AUC={m['auc']:.3f}, esik={esik:.2f})", flush=True)

    # 3. HibritMNI25DIkili ileri/geri + agirlik_aktar + VRAM
    kriter = IkiliYumusakKayip()
    x_v = torch.randn(4, 1, 96, 112, 96, device=cihaz)
    x_t = torch.randn(4, 19, device=cihaz)
    y_t = torch.tensor([0, 1, 0, 1], device=cihaz)
    for ad in V4_OMURGALAR:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        m1 = HibritMNI25DIkili(ad, on_egitimli=False).to(cihaz)
        m2 = HibritMNI25DIkili(ad, on_egitimli=False).to(cihaz)
        n_akt = agirlik_aktar(m2, m1.state_dict())
        assert n_akt > 50, f"Yetersiz aktarim: {n_akt}"
        m2.govde_ac("son_blok")
        out = m2(x_v, x_t)
        loss = kriter(out, y_t)
        loss.backward()
        vram = torch.cuda.max_memory_allocated() / (1024**2) if torch.cuda.is_available() else 0.0
        print(f"[OK] {ad}: aktarım={n_akt}, loss={float(loss.item()):.3f}, Peak VRAM={vram:.1f} MB", flush=True)

    print("== V5 LONGITUDINAL DUMAN TESTI BASARILI ==", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Longitudinal sCN/cAD -> sMCI/pMCI transfer egitim hatti")
    p.add_argument("--duman_testi", action="store_true")
    p.add_argument("--cikti", default=str(VARSAYILAN_CIKTI))
    p.add_argument("--uzerine_yaz", action="store_true")
    p.add_argument("--veri_kok", default=str(VARSAYILAN_CACHE))
    p.add_argument("--bolme_scn_cad", default=str(VARSAYILAN_CACHE / "bolme_scn_cad_5kat.csv"))
    p.add_argument("--bolme_smci_pmci", default=str(VARSAYILAN_CACHE / "bolme_smci_pmci_5kat.csv"))
    p.add_argument("--modeller", nargs="+", default=V4_OMURGALAR, choices=V4_OMURGALAR)
    p.add_argument("--epoch", type=int, default=24)
    p.add_argument("--isinma_epoch", type=int, default=4)
    p.add_argument("--sabir", type=int, default=8)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr_faz1", type=float, default=2e-4)
    p.add_argument("--lr_transfer", type=float, default=1.2e-4)
    p.add_argument("--lr_baz", type=float, default=2e-4)
    p.add_argument("--tohum", type=int, default=2026)
    p.add_argument("--on_egitimsiz", action="store_true")
    args = p.parse_args()

    if args.duman_testi:
        duman_testi()
        return

    cikti_kok = Path(args.cikti)
    cikti_klasoru_dogrula(cikti_kok, uzerine_yaz=args.uzerine_yaz)
    (cikti_kok / "grafikler").mkdir(parents=True, exist_ok=True)
    (cikti_kok / "kayitlar").mkdir(parents=True, exist_ok=True)
    (cikti_kok / "agirliklar").mkdir(parents=True, exist_ok=True)

    tohum_sabitle(args.tohum)
    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_ad = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

    yapilandirma = {
        "tarih": datetime.now().isoformat(timespec="seconds"),
        "git_commit": _git_commit_al(),
        "cihaz": str(cihaz),
        "gpu": gpu_ad,
        "argumanlar": vars(args),
    }
    (cikti_kok / "deney_yapilandirma.json").write_text(
        json.dumps(yapilandirma, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    veri_kok = Path(args.veri_kok)
    scn_df = pd.read_csv(args.bolme_scn_cad, encoding="utf-8")
    mci_df = pd.read_csv(args.bolme_smci_pmci, encoding="utf-8")

    # Sifir denek kesisimi guvencesi
    assert set(scn_df["Subject ID"]).isdisjoint(set(mci_df["Subject ID"])), (
        "sCN/cAD ile sMCI/pMCI arasinda denek sizintisi var!"
    )

    etiket_cn_ad = {"sCN": 0, "cAD": 1}
    etiket_mci = {"sMCI": 0, "pMCI": 1}

    te_mci_df = mci_df[mci_df["bolum"] == "test"].copy().reset_index(drop=True)
    te_y_ref = te_mci_df["label"].map(etiket_mci).to_numpy()
    cv_mci_df = mci_df[mci_df["bolum"] == "cv"].copy().reset_index(drop=True)

    print(
        f"Cihaz: {cihaz} ({gpu_ad}) | Cikti: {cikti_kok} | "
        f"sCN/cAD={len(scn_df)} | sMCI/pMCI CV={len(cv_mci_df)} Test={len(te_mci_df)}",
        flush=True,
    )

    tablo_satirlar = []
    omurga_havuz = {}
    roc_egri_verisi = {}

    for model_adi in args.modeller:
        print(f"\n==================== MODEL: {model_adi} ====================", flush=True)

        # --- FAZ 1: sCN vs cAD On-Egitim ---
        print(f"  [Faz 1] sCN vs cAD 5-Kat CV egitimi...", flush=True)
        f1_ckpts, f1_va_y, f1_va_p = [], [], []
        for kat in range(5):
            tohum_sabitle(args.tohum + kat)
            r1 = kat_egit_ikili(
                "faz1_scn_cad",
                model_adi,
                kat,
                scn_df,
                veri_kok,
                cikti_kok,
                etiket_cn_ad,
                cihaz,
                epoch=args.epoch,
                isinma_epoch=max(1, args.isinma_epoch - 1),
                sabir=max(5, args.sabir - 1),
                batch=args.batch,
                lr=args.lr_faz1,
                tohum=args.tohum,
                on_egitimli=not args.on_egitimsiz,
            )
            f1_ckpts.append(r1["agirlik_yol"])
            f1_va_y.append(r1["va_y"])
            f1_va_p.append(r1["va_prob"])

        f1_oof_y = np.concatenate(f1_va_y)
        f1_oof_p = np.concatenate(f1_va_p)
        f1_esik = val_esik_bul(f1_oof_y, f1_oof_p)
        f1_m = ikili_metrik_hesapla(f1_oof_y, f1_oof_p, esik=f1_esik)
        print(f"  => Faz 1 (sCN vs cAD) OOF AUC={f1_m['auc']:.4f} BAcc={f1_m['bacc']:.4f} F1={f1_m['f1']:.4f}", flush=True)

        # --- Zero-Shot Transfer: Faz 1 -> sMCI vs pMCI ---
        zs_cv_y, zs_cv_p, zs_te_y, zs_te_p = _zero_shot_degerlendir(
            f1_ckpts, model_adi, mci_df, veri_kok, etiket_mci, cihaz, args.batch
        )
        zs_esik = val_esik_bul(zs_cv_y, zs_cv_p)
        zs_cv_m = ikili_metrik_hesapla(zs_cv_y, zs_cv_p, esik=zs_esik)
        zs_te_m = ikili_metrik_hesapla(zs_te_y, zs_te_p, esik=zs_esik)
        print(
            f"  => Zero-Shot (sCN/cAD -> sMCI/pMCI) | CV AUC={zs_cv_m['auc']:.4f} | "
            f"Test AUC={zs_te_m['auc']:.4f} BAcc={zs_te_m['bacc']:.4f} F1={zs_te_m['f1']:.4f}",
            flush=True,
        )

        # --- FAZ 2: Transfer Fine-Tuning (Faz 1 -> sMCI vs pMCI) ---
        print(f"  [Faz 2] sCN/cAD -> sMCI/pMCI Transfer Fine-Tuning...", flush=True)
        tr_oof_y_l, tr_oof_p_l, tr_oof_sids, tr_te_p_l, tr_te_emb_l = [], [], [], [], []
        tr_oof_emb_map: dict[str, np.ndarray] = {}
        for kat in range(5):
            tohum_sabitle(args.tohum + 100 + kat)
            r2 = kat_egit_ikili(
                "faz2_transfer",
                model_adi,
                kat,
                mci_df,
                veri_kok,
                cikti_kok,
                etiket_mci,
                cihaz,
                epoch=args.epoch,
                isinma_epoch=args.isinma_epoch,
                sabir=args.sabir,
                batch=args.batch,
                lr=args.lr_transfer,
                tohum=args.tohum + 100,
                on_egitimli=not args.on_egitimsiz,
                baslangic_ckpt=f1_ckpts[kat],
            )
            if kat == 0:
                _egri_ciz(
                    r2["gecmis"],
                    cikti_kok / "grafikler" / f"{model_adi}_transfer_egrileri.png",
                    f"{model_adi} Transfer (Kat 0)",
                )
            tr_oof_y_l.append(r2["va_y"])
            tr_oof_p_l.append(r2["va_prob"])
            tr_oof_sids.extend(r2["va_sids"])
            tr_te_p_l.append(r2["te_prob"])
            tr_te_emb_l.append(r2["te_emb"])
            for s, e in zip(r2["va_sids"], r2["va_emb"]):
                tr_oof_emb_map[s] = e

        tr_oof_y = np.concatenate(tr_oof_y_l)
        tr_oof_p = np.concatenate(tr_oof_p_l)
        tr_te_p = np.mean(tr_te_p_l, axis=0)

        # Zero-shot CV tahminleri CV tablosunun satir sirasinda, transfer OOF'u ise kat sirasinda
        # birlesir. Ikisi toplanmadan once denek kimligiyle hizalanir (Deney 7'deki duzeltmenin aynisi;
        # hizasiz toplama Harman satirlarinin OOF metrigini ve esigini bozuyordu).
        _cv_konum = {s: i for i, s in enumerate(mci_df.loc[mci_df["bolum"] == "cv", "Subject ID"].astype(str))}
        assert len(set(tr_oof_sids)) == len(tr_oof_sids) == len(_cv_konum), "CV'de yinelenen ya da eksik denek kimligi!"
        kat_sirasi = np.array([_cv_konum[s] for s in tr_oof_sids], dtype=int)
        assert np.array_equal(np.asarray(zs_cv_y, dtype=int)[kat_sirasi], np.asarray(tr_oof_y, dtype=int)), (
            "Zero-shot / transfer OOF hizalama hatasi!"
        )
        zs_cv_p_kat = np.asarray(zs_cv_p)[kat_sirasi]

        tr_esik = val_esik_bul(tr_oof_y, tr_oof_p)
        tr_oof_m = ikili_metrik_hesapla(tr_oof_y, tr_oof_p, esik=tr_esik)
        tr_te_m = ikili_metrik_hesapla(te_y_ref, tr_te_p, esik=tr_esik)
        print(
            f"  => Transfer Fine-Tune | OOF AUC={tr_oof_m['auc']:.4f} | "
            f"Test AUC={tr_te_m['auc']:.4f} BAcc={tr_te_m['bacc']:.4f} F1={tr_te_m['f1']:.4f}",
            flush=True,
        )

        # --- FAZ 3: Dogrudan ImageNet -> sMCI vs pMCI Baz Cizgi ---
        print(f"  [Faz 3] Dogrudan ImageNet -> sMCI/pMCI Baz Cizgi...", flush=True)
        bz_oof_y_l, bz_oof_p_l, bz_te_p_l = [], [], []
        for kat in range(5):
            tohum_sabitle(args.tohum + 200 + kat)
            r3 = kat_egit_ikili(
                "faz3_dogrudan",
                model_adi,
                kat,
                mci_df,
                veri_kok,
                cikti_kok,
                etiket_mci,
                cihaz,
                epoch=args.epoch,
                isinma_epoch=args.isinma_epoch,
                sabir=args.sabir,
                batch=args.batch,
                lr=args.lr_baz,
                tohum=args.tohum + 200,
                on_egitimli=not args.on_egitimsiz,
                baslangic_ckpt=None,
            )
            bz_oof_y_l.append(r3["va_y"])
            bz_oof_p_l.append(r3["va_prob"])
            bz_te_p_l.append(r3["te_prob"])

        bz_oof_y = np.concatenate(bz_oof_y_l)
        bz_oof_p = np.concatenate(bz_oof_p_l)
        bz_te_p = np.mean(bz_te_p_l, axis=0)
        bz_esik = val_esik_bul(bz_oof_y, bz_oof_p)
        bz_oof_m = ikili_metrik_hesapla(bz_oof_y, bz_oof_p, esik=bz_esik)
        bz_te_m = ikili_metrik_hesapla(te_y_ref, bz_te_p, esik=bz_esik)
        print(
            f"  => Dogrudan Baz | OOF AUC={bz_oof_m['auc']:.4f} | "
            f"Test AUC={bz_te_m['auc']:.4f} BAcc={bz_te_m['bacc']:.4f} F1={bz_te_m['f1']:.4f}",
            flush=True,
        )

        # --- FAZ 4: Hibrit Tablo + Embedding Meta-Siniflandirici ---
        meta_oof_y, meta_oof_p, meta_te_p = _hibrit_meta_degerlendir(
            mci_df, veri_kok, etiket_mci, tr_oof_emb_map, tr_te_emb_l, te_y_ref, tohum=args.tohum
        )
        meta_esik = val_esik_bul(meta_oof_y, meta_oof_p)
        meta_oof_m = ikili_metrik_hesapla(meta_oof_y, meta_oof_p, esik=meta_esik)
        meta_te_m = ikili_metrik_hesapla(te_y_ref, meta_te_p, esik=meta_esik)

        # Transfer + ZeroShot Harmani
        harman_te_p = 0.65 * tr_te_p + 0.35 * zs_te_p
        harman_oof_p = 0.65 * tr_oof_p + 0.35 * zs_cv_p_kat
        harman_esik = val_esik_bul(tr_oof_y, harman_oof_p)
        harman_oof_m = ikili_metrik_hesapla(tr_oof_y, harman_oof_p, esik=harman_esik)
        harman_te_m = ikili_metrik_hesapla(te_y_ref, harman_te_p, esik=harman_esik)

        ozet = {
            "model": model_adi,
            "faz1_scn_cad_oof": f1_m,
            "zero_shot_cv": zs_cv_m,
            "zero_shot_test": zs_te_m,
            "transfer_oof": tr_oof_m,
            "transfer_test": tr_te_m,
            "dogrudan_oof": bz_oof_m,
            "dogrudan_test": bz_te_m,
            "hibrit_meta_oof": meta_oof_m,
            "hibrit_meta_test": meta_te_m,
            "transfer_zeroshot_harman_test": harman_te_m,
        }
        (cikti_kok / "kayitlar" / f"{model_adi}_deney6_ozet.json").write_text(
            json.dumps(ozet, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        np.savez_compressed(
            cikti_kok / "kayitlar" / f"{model_adi}_deney6_tahminler.npz",
            test_y=te_y_ref,
            zs_cv_p=zs_cv_p,
            zs_te_p=zs_te_p,
            tr_oof_y=tr_oof_y,
            tr_oof_p=tr_oof_p,
            tr_te_p=tr_te_p,
            bz_oof_p=bz_oof_p,
            bz_te_p=bz_te_p,
            meta_te_p=meta_te_p,
            harman_te_p=harman_te_p,
        )

        omurga_havuz[model_adi] = {
            "zs_oof_auc": zs_cv_m["auc"],
            "zs_cv_p": zs_cv_p,
            "zs_cv_p_kat": zs_cv_p_kat,
            "zs_te_p": zs_te_p,
            "tr_oof_auc": tr_oof_m["auc"],
            "tr_oof_y": tr_oof_y,
            "tr_oof_p": tr_oof_p,
            "tr_te_p": tr_te_p,
            "bz_oof_auc": bz_oof_m["auc"],
            "bz_oof_p": bz_oof_p,
            "bz_te_p": bz_te_p,
            "meta_oof_auc": meta_oof_m["auc"],
            "meta_oof_p": meta_oof_p,
            "meta_te_p": meta_te_p,
        }
        roc_egri_verisi[f"{model_adi} (Dogrudan)"] = bz_te_p
        roc_egri_verisi[f"{model_adi} (Zero-Shot)"] = zs_te_p
        roc_egri_verisi[f"{model_adi} (Transfer)"] = tr_te_p

        for etiket_ad, oof_m, te_m in [
            (f"{model_adi} (sCN/cAD Zero-Shot)", zs_cv_m, zs_te_m),
            (f"{model_adi} (Dogrudan sMCI/pMCI)", bz_oof_m, bz_te_m),
            (f"{model_adi} (Transfer sCN/cAD -> sMCI/pMCI)", tr_oof_m, tr_te_m),
            (f"{model_adi} (Hibrit Meta LR+LGBM)", meta_oof_m, meta_te_m),
            (f"{model_adi} (Transfer+ZeroShot Harman)", harman_oof_m, harman_te_m),
        ]:
            tablo_satirlar.append(
                {
                    "Yontem": etiket_ad,
                    "OOF_AUC": round(oof_m["auc"], 4),
                    "OOF_BAcc": round(oof_m["bacc"], 4),
                    "Test_AUC": round(te_m["auc"], 4),
                    "Test_BAcc": round(te_m["bacc"], 4),
                    "Test_F1": round(te_m["f1"], 4),
                    "Test_Sens_pMCI": round(te_m["sens"], 4),
                    "Test_Spec_sMCI": round(te_m["spec"], 4),
                    "Esik": round(te_m["esik"], 3),
                }
            )

    # 3-Omurga Super Topluluklari
    if len(omurga_havuz) >= 2:
        adlar = list(omurga_havuz.keys())
        for baslik, oof_k, te_k, auc_k in [
            ("uc_omurga_zero_shot_topluluk", "zs_cv_p", "zs_te_p", "zs_oof_auc"),
            ("uc_omurga_dogrudan_topluluk", "bz_oof_p", "bz_te_p", "bz_oof_auc"),
            ("uc_omurga_transfer_topluluk", "tr_oof_p", "tr_te_p", "tr_oof_auc"),
            ("uc_omurga_hibrit_meta_topluluk", "meta_oof_p", "meta_te_p", "meta_oof_auc"),
        ]:
            w = np.array([max(omurga_havuz[a][auc_k], 0.5) for a in adlar], dtype=np.float64)
            w = w / w.sum()
            oof_y_ref = zs_cv_y if "zs" in oof_k else omurga_havuz[adlar[0]]["tr_oof_y"]
            oof_ens = sum(wi * omurga_havuz[a][oof_k] for wi, a in zip(w, adlar))
            te_ens = sum(wi * omurga_havuz[a][te_k] for wi, a in zip(w, adlar))
            esik = val_esik_bul(oof_y_ref, oof_ens)
            oof_m = ikili_metrik_hesapla(oof_y_ref, oof_ens, esik=esik)
            te_m = ikili_metrik_hesapla(te_y_ref, te_ens, esik=esik)
            tablo_satirlar.append(
                {
                    "Yontem": baslik,
                    "OOF_AUC": round(oof_m["auc"], 4),
                    "OOF_BAcc": round(oof_m["bacc"], 4),
                    "Test_AUC": round(te_m["auc"], 4),
                    "Test_BAcc": round(te_m["bacc"], 4),
                    "Test_F1": round(te_m["f1"], 4),
                    "Test_Sens_pMCI": round(te_m["sens"], 4),
                    "Test_Spec_sMCI": round(te_m["spec"], 4),
                    "Esik": round(te_m["esik"], 3),
                }
            )
            if baslik == "uc_omurga_transfer_topluluk":
                roc_egri_verisi["3-Omurga Transfer Toplulugu"] = te_ens
                en_iyi_cm_prob = (te_ens, esik, te_m)

        # Transfer + ZeroShot Super Harmani
        w_tr = np.array([max(omurga_havuz[a]["tr_oof_auc"], 0.5) for a in adlar], dtype=np.float64)
        w_tr /= w_tr.sum()
        oof_tr_ens = sum(wi * omurga_havuz[a]["tr_oof_p"] for wi, a in zip(w_tr, adlar))
        te_tr_ens = sum(wi * omurga_havuz[a]["tr_te_p"] for wi, a in zip(w_tr, adlar))
        te_zs_ens = np.mean([omurga_havuz[a]["zs_te_p"] for a in adlar], axis=0)
        oof_zs_ens = np.mean([omurga_havuz[a]["zs_cv_p_kat"] for a in adlar], axis=0)  # kat sirasina hizali
        oof_h = 0.65 * oof_tr_ens + 0.35 * oof_zs_ens
        te_h = 0.65 * te_tr_ens + 0.35 * te_zs_ens
        esik_h = val_esik_bul(omurga_havuz[adlar[0]]["tr_oof_y"], oof_h)
        oof_hm = ikili_metrik_hesapla(omurga_havuz[adlar[0]]["tr_oof_y"], oof_h, esik=esik_h)
        te_hm = ikili_metrik_hesapla(te_y_ref, te_h, esik=esik_h)
        roc_egri_verisi["3-Omurga Transfer+ZeroShot Harman"] = te_h
        tablo_satirlar.append(
            {
                "Yontem": "uc_omurga_transfer_zeroshot_harman",
                "OOF_AUC": round(oof_hm["auc"], 4),
                "OOF_BAcc": round(oof_hm["bacc"], 4),
                "Test_AUC": round(te_hm["auc"], 4),
                "Test_BAcc": round(te_hm["bacc"], 4),
                "Test_F1": round(te_hm["f1"], 4),
                "Test_Sens_pMCI": round(te_hm["sens"], 4),
                "Test_Spec_sMCI": round(te_hm["spec"], 4),
                "Esik": round(te_hm["esik"], 3),
            }
        )

    # ROC karsilastirma grafigi
    fig, ax = plt.subplots(figsize=(7.5, 6.0))
    for ad, prob in roc_egri_verisi.items():
        if "Toplulu" in ad or "Harman" in ad or ad.endswith("(Transfer)") or ad.endswith("(Dogrudan)"):
            fpr, tpr, _ = roc_curve(te_y_ref, prob)
            auc_v = roc_auc_score(te_y_ref, prob)
            ax.plot(fpr, tpr, lw=2.0 if "Toplulu" in ad or "Harman" in ad else 1.2, label=f"{ad} (AUC={auc_v:.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax.set_xlabel("Yanlis Pozitif Orani (1 - Specificity)")
    ax.set_ylabel("Dogru Pozitif Orani (Sensitivity)")
    ax.set_title("Deney 6: sMCI vs pMCI Kilitli Test ROC Egrileri")
    ax.legend(fontsize=8, loc="lower right")
    plt.tight_layout()
    plt.savefig(cikti_kok / "grafikler" / "deney6_roc_karsilastirma.png", dpi=140)
    plt.close(fig)

    tablo_df = pd.DataFrame(tablo_satirlar)
    tablo_yol = cikti_kok / "karsilastirma_tablosu_deney6_smci_pmci.csv"
    tablo_df.to_csv(tablo_yol, index=False, encoding="utf-8")

    # PROTOKOL K2: baslik satiri test skoruna gore degil, capraz dogrulama (OOF) skoruna gore secilir.
    en_iyi = tablo_df.sort_values(["OOF_AUC", "OOF_BAcc"], ascending=False).iloc[0]

    # En iyi yontem CM grafigi
    en_iyi_ad = str(en_iyi["Yontem"])
    if len(omurga_havuz) >= 2 and "en_iyi_cm_prob" in locals():
        p_cm, e_cm, m_cm = en_iyi_cm_prob
    else:
        p_cm, e_cm, m_cm = tr_te_p, tr_esik, tr_te_m
    fig, ax = plt.subplots(figsize=(5.0, 4.2))
    sns.heatmap(
        np.array(m_cm["cm"]),
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["sMCI", "pMCI"],
        yticklabels=["sMCI", "pMCI"],
        ax=ax,
    )
    ax.set_xlabel("Tahmin")
    ax.set_ylabel("Gercek")
    ax.set_title(f"sMCI vs pMCI Test CM (AUC={m_cm['auc']:.3f}, F1={m_cm['f1']:.3f})")
    plt.tight_layout()
    plt.savefig(cikti_kok / "grafikler" / "deney6_en_iyi_cm.png", dpi=135)
    plt.close(fig)

    kolonlar = list(tablo_df.columns)
    md = [
        "# Deney 6 — Longitudinal `sMCI vs pMCI` ve `sCN vs cAD` Transfer Öğrenme Raporu",
        "",
        f"- **Tarih / Commit:** `{yapilandirma['tarih']}` | `{yapilandirma['git_commit']}` | `{gpu_ad}`",
        f"- **Faz 1 (Ön-Eğitim):** `sCN` vs `cAD` (`N={len(scn_df)}`, 5-Kat CV, `sMCI/pMCI` ile 0 denek kesişimi)",
        f"- **Faz 2 & 3 (Hedef Görev):** `sMCI` (>=22 ay stabil) vs `pMCI` (AD'ye dönüşen) — CV `N={len(cv_mci_df)}` | Kilitli Test `N={len(te_mci_df)}` (`20 sMCI + 20 pMCI`)",
        f"- **Çapraz Doğrulamayla Seçilen Yöntem:** `{en_iyi_ad}` — OOF AUC=`{en_iyi['OOF_AUC']:.4f}`, Test AUC=`{en_iyi['Test_AUC']:.4f}`, Test BAcc=`{en_iyi['Test_BAcc']:.4f}`, Test Macro-F1=`{en_iyi['Test_F1']:.4f}`",
        "",
        "| " + " | ".join(kolonlar) + " |",
        "| " + " | ".join(["---"] * len(kolonlar)) + " |",
    ]
    for _, s in tablo_df.iterrows():
        md.append("| " + " | ".join(str(s[k]) for k in kolonlar) + " |")

    rapor_yol = cikti_kok / "SONUC_RAPORU_deney6_smci_pmci.md"
    rapor_yol.write_text("\n".join(md) + "\n", encoding="utf-8")

    deney_indeksine_ekle(cikti_kok, en_iyi)
    print(f"\n[TAMAMLANDI] Tablo -> {tablo_yol}", flush=True)
    print(f"[TAMAMLANDI] Rapor -> {rapor_yol}", flush=True)


if __name__ == "__main__":
    main()
