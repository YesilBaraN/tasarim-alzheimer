# -*- coding: utf-8 -*-
"""
tahmin_analizi.py — 492-denek (v3) ve 240-denek (v2) modellerinin kilitli test ve OOF
doğrulama tahminleri üzerinde hata topolojisi, demografik/tarayıcı yanlılığı, anatomik
MCI ayrışması, FNPS maliyet matrisi, OOF eşik kalibrasyonu ve Yaş+MRI füzyon analizi.

Not: ADNI DUA gereği hiçbir raporda tekil Subject ID basılmaz; yalnızca toplu istatistikler yazılır.
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.nn.functional as F

for _akis in (sys.stdout, sys.stderr):
    try:
        _akis.reconfigure(errors="replace")
    except Exception:
        pass

KOK = Path(__file__).resolve().parents[3]
if str(KOK) not in sys.path:
    sys.path.insert(0, str(KOK))

from adni_egitim.ortak.bolme_ve_veri import (  # noqa: E402
    bolme_olustur,
    gorev_etiket_haritasi,
    ramden_yukle,
    yukleyici_olustur,
)
from adni_egitim.ortak.modeller import (  # noqa: E402
    DilimDikkat25DModeli,
    SiniflandirmaBasligi,
    bolgesel_ozellik_cikar,
    model_olustur,
)

SINIFLAR_UC = ["CN", "MCI", "AD"]
CIKTI_KOK = KOK / "adni_egitim" / "cikti"


class DilimDikkat25DV2(nn.Module):
    """240-denek v2 deneyi ağırlıklarını yüklemek için tek-havuzlu Tri-Planar 2.5D MIL sınıfı."""

    def __init__(
        self,
        omurga_adi: str,
        sinif_sayisi: int = 3,
        dilim_sayisi: int = 12,
        giris_boyut: int = 192,
    ):
        super().__init__()
        self.omurga_adi = omurga_adi
        self.k_duzlem = max(1, dilim_sayisi // 3)
        self.giris_boyut = giris_boyut
        self.govde, ozellik_boyut = DilimDikkat25DModeli._omurga_yukle(omurga_adi, on_egitimli=False)

        self.att_V = nn.Sequential(nn.Linear(ozellik_boyut, 128), nn.Tanh())
        self.att_U = nn.Sequential(nn.Linear(ozellik_boyut, 128), nn.Sigmoid())
        self.att_w = nn.Linear(128, 1)
        self.baslik = SiniflandirmaBasligi(ozellik_boyut, sinif_sayisi, ara_boyut=256, dropout=0.4)

        self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def _indeksler(self, bas: float, bit: float, boyut: int, k: int, cihaz: torch.device) -> torch.Tensor:
        idx = torch.linspace(int(boyut * bas), int(boyut * bit), steps=k, device=cihaz).round().long()
        return idx.clamp(1, boyut - 2)

    def _triplanar_dilimler(self, x: torch.Tensor) -> torch.Tensor:
        b, _, d, h, w = x.shape
        k = self.k_duzlem
        parcalar = []
        for z in self._indeksler(0.30, 0.70, d, k, x.device):
            sl = x[:, 0, z - 1 : z + 2, :, :]
            parcalar.append(F.interpolate(sl, size=(self.giris_boyut, self.giris_boyut), mode="bilinear", align_corners=False))
        for y in self._indeksler(0.34, 0.66, h, k, x.device):
            sl = x[:, 0, :, y - 1 : y + 2, :].permute(0, 2, 1, 3)
            parcalar.append(F.interpolate(sl, size=(self.giris_boyut, self.giris_boyut), mode="bilinear", align_corners=False))
        for xi in self._indeksler(0.30, 0.70, w, k, x.device):
            sl = x[:, 0, :, :, xi - 1 : xi + 2].permute(0, 3, 1, 2)
            parcalar.append(F.interpolate(sl, size=(self.giris_boyut, self.giris_boyut), mode="bilinear", align_corners=False))
        yigin = torch.stack(parcalar, dim=1)
        son_k = yigin.size(1)
        yigin = yigin.view(b * son_k, 3, self.giris_boyut, self.giris_boyut)
        yigin = torch.clamp((yigin + 2.5) / 5.5, 0.0, 1.0)
        return (yigin - self.img_mean) / self.img_std

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.size(0)
        dilimler = self._triplanar_dilimler(x)
        f = self.govde(dilimler).view(b, self.k_duzlem * 3, -1)
        a = torch.softmax(self.att_w(self.att_V(f) * self.att_U(f)), dim=1)
        return self.baslik(torch.sum(a * f, dim=1))


def bolme_yukle_ve_dogrula(manifest_csv: Path, bolme_cache_csv: Path, yedek_harita_csv: Path | None) -> pd.DataFrame:
    if bolme_cache_csv.exists():
        df = pd.read_csv(bolme_cache_csv, encoding="utf-8")
    else:
        manifest = pd.read_csv(manifest_csv, encoding="utf-8")
        df = bolme_olustur(manifest, tohum=42)
    if yedek_harita_csv is not None and yedek_harita_csv.exists():
        har = pd.read_csv(yedek_harita_csv, encoding="utf-8")
        m = df[["Subject ID", "bolum", "val_kat"]].merge(har, on="Subject ID", suffixes=("_a", "_b"))
        assert len(m) == len(df), "Bolme haritasi satir sayisi uyusmuyor!"
        assert (m["bolum_a"] == m["bolum_b"]).all(), "Bolum uyusmazligi!"
        assert (m["val_kat_a"] == m["val_kat_b"]).all(), "Val kat uyusmazligi!"
    return df


@torch.no_grad()
def olasilik_tahmin_et(model: nn.Module, dl, cihaz: torch.device, tta: bool = True) -> tuple[list[str], np.ndarray, np.ndarray]:
    model.eval()
    sidler, gercekler, olasiliklar = [], [], []
    for x, y, batch_sid in dl:
        x = x.to(cihaz, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(cihaz.type == "cuda")):
            logits = model(x)
            if tta:
                logits = 0.5 * (logits + model(torch.flip(x, dims=[-1])))
        prob = torch.softmax(logits.float(), dim=1).cpu().numpy()
        sidler.extend(list(batch_sid))
        gercekler.append(y.numpy())
        olasiliklar.append(prob)
    return sidler, np.concatenate(gercekler), np.concatenate(olasiliklar, axis=0)


def metrik_ozet(y_true: np.ndarray, y_prob: np.ndarray, sinif_sayisi: int = 3) -> dict:
    y_pred = np.argmax(y_prob, axis=1)
    f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    bacc = float(balanced_accuracy_score(y_true, y_pred))
    acc = float(accuracy_score(y_true, y_pred))
    per_f1 = f1_score(y_true, y_pred, labels=list(range(sinif_sayisi)), average=None, zero_division=0)
    per_rec = recall_score(y_true, y_pred, labels=list(range(sinif_sayisi)), average=None, zero_division=0)
    try:
        auc = float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro"))
    except Exception:
        auc = float("nan")
    cm = confusion_matrix(y_true, y_pred, labels=list(range(sinif_sayisi)))
    return {
        "f1": f1,
        "bacc": bacc,
        "acc": acc,
        "auc": auc,
        "per_f1": [float(v) for v in per_f1],
        "per_rec": [float(v) for v in per_rec],
        "cm": cm.tolist(),
    }


def metrik_tahminden(y_true: np.ndarray, y_pred: np.ndarray, sinif_sayisi: int = 3) -> dict:
    per_f1 = f1_score(y_true, y_pred, labels=list(range(sinif_sayisi)), average=None, zero_division=0)
    per_rec = recall_score(y_true, y_pred, labels=list(range(sinif_sayisi)), average=None, zero_division=0)
    return {
        "f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "bacc": float(balanced_accuracy_score(y_true, y_pred)),
        "acc": float(accuracy_score(y_true, y_pred)),
        "per_f1": [float(v) for v in per_f1],
        "per_rec": [float(v) for v in per_rec],
        "cm": confusion_matrix(y_true, y_pred, labels=list(range(sinif_sayisi))).tolist(),
    }


def deney_olasiliklari_topla(
    ad: str,
    bolme_df: pd.DataFrame,
    veri_kok: Path,
    agirlik_dizini: Path,
    sablon: str,
    v2_mi: bool,
    cihaz: torch.device,
) -> dict:
    gorev = "uc"
    harita = gorev_etiket_haritasi(gorev)
    te_df = bolme_df[bolme_df["bolum"] == "test"].copy().reset_index(drop=True)
    _, te_dl = yukleyici_olustur(te_df, veri_kok, gorev, egitim=False, batch=8, isci=0, tohum=42)

    oof_kayitlar = []
    kat_test_olasilik = []
    kat_tahmin_sayim = []
    te_sidler_ref = None
    te_y_ref = None

    for kat_no in range(5):
        ckpt_yol = agirlik_dizini / sablon.format(kat=kat_no)
        if v2_mi:
            model = DilimDikkat25DV2("resnet50", sinif_sayisi=3).to(cihaz)
        else:
            model = model_olustur("resnet50", sinif_sayisi=3, on_egitimli=False).to(cihaz)
        ckpt = torch.load(ckpt_yol, map_location=cihaz, weights_only=False)
        model.load_state_dict(ckpt["model"])

        va_df = bolme_df[(bolme_df["bolum"] == "cv") & (bolme_df["val_kat"] == kat_no)].copy().reset_index(drop=True)
        _, va_dl = yukleyici_olustur(va_df, veri_kok, gorev, egitim=False, batch=8, isci=0, tohum=42)

        va_sids, va_y, va_prob = olasilik_tahmin_et(model, va_dl, cihaz, tta=True)
        te_sids, te_y, te_prob = olasilik_tahmin_et(model, te_dl, cihaz, tta=True)

        if te_sidler_ref is None:
            te_sidler_ref = te_sids
            te_y_ref = te_y

        kat_test_olasilik.append(te_prob)
        te_pred = np.argmax(te_prob, axis=1)
        sayim = np.bincount(te_pred, minlength=3).tolist()
        m_kat = metrik_ozet(te_y, te_prob)
        kat_tahmin_sayim.append(
            {
                "kat": kat_no,
                "en_iyi_epoch": int(ckpt.get("epoch", -1)),
                "test_f1": round(m_kat["f1"], 4),
                "test_bacc": round(m_kat["bacc"], 4),
                "tahmin_CN": sayim[0],
                "tahmin_MCI": sayim[1],
                "tahmin_AD": sayim[2],
            }
        )

        for sid, yt, pr in zip(va_sids, va_y, va_prob):
            oof_kayitlar.append(
                {
                    "Subject ID": sid,
                    "val_kat": kat_no,
                    "y_true": int(yt),
                    "p_CN": float(pr[0]),
                    "p_MCI": float(pr[1]),
                    "p_AD": float(pr[2]),
                    "y_pred": int(np.argmax(pr)),
                }
            )

    oof_df = pd.DataFrame(oof_kayitlar).merge(
        bolme_df[["Subject ID", "Age", "Sex", "vendor", "label"]], on="Subject ID", how="left"
    )
    ens_prob = np.mean(kat_test_olasilik, axis=0)
    ens_pred = np.argmax(ens_prob, axis=1)
    test_df = pd.DataFrame(
        {
            "Subject ID": te_sidler_ref,
            "y_true": te_y_ref.astype(int),
            "p_CN": ens_prob[:, 0],
            "p_MCI": ens_prob[:, 1],
            "p_AD": ens_prob[:, 2],
            "y_pred": ens_pred.astype(int),
        }
    ).merge(bolme_df[["Subject ID", "Age", "Sex", "vendor", "label"]], on="Subject ID", how="left")

    return {
        "ad": ad,
        "harita": harita,
        "oof_df": oof_df,
        "test_df": test_df,
        "kat_test_olasilik": kat_test_olasilik,
        "kat_tahmin_sayim": kat_tahmin_sayim,
        "oof_metrik": metrik_ozet(oof_df["y_true"].to_numpy(), oof_df[["p_CN", "p_MCI", "p_AD"]].to_numpy()),
        "test_metrik": metrik_ozet(test_df["y_true"].to_numpy(), test_df[["p_CN", "p_MCI", "p_AD"]].to_numpy()),
    }


def anatomik_ozellik_tablosu(veri_kok: Path, sidler: list[str]) -> pd.DataFrame:
    satirlar = []
    for sid in sidler:
        vol = ramden_yukle(veri_kok, sid)
        oz = bolgesel_ozellik_cikar(vol)
        # Global: ilk 4 özellik (bos_csf, gri_gm, beyaz_wm, ort)
        # 3x3x3 bloklarda merkez-temporal/alt-orta bloklar yüksek indeksli BOS/atrofi farkı taşır
        alt_blok_csf = oz[4::4]
        ort_merkez_csf = float(np.mean(alt_blok_csf[[10, 12, 13, 14, 16]]))  # orta derinlik/hipokampal bölge çevresi
        satirlar.append(
            {
                "Subject ID": sid,
                "global_bos": float(oz[0]),
                "global_gm": float(oz[1]),
                "global_wm": float(oz[2]),
                "merkez_bos": ort_merkez_csf,
                "max_bolge_bos": float(np.max(alt_blok_csf)),
            }
        )
    return pd.DataFrame(satirlar)


def fnps_tahmin(probs: np.ndarray, ceza: float) -> np.ndarray:
    """
    False Negative Penalty Score (FNPS) karar matrisi:
    Gerçek hastayı (AD veya MCI) CN olarak kaçırmaya 'ceza' çarpanı uygular.
    Beklenen risk R(tahmin=j | x) = sum_i P(i|x) * C[i, j], argmin_j seçilir.
    """
    C = np.array(
        [
            [0.0, 1.0, 1.0],          # Gerçek CN
            [ceza, 0.0, 1.0],         # Gerçek MCI -> CN kaçırma cezalı
            [ceza * 1.25, ceza, 0.0], # Gerçek AD  -> CN veya MCI düşürme cezalı
        ],
        dtype=np.float64,
    )
    risk = probs @ C
    return np.argmin(risk, axis=1)


def oof_carpan_ara(y_true: np.ndarray, probs: np.ndarray) -> np.ndarray:
    """Yalnızca CV OOF olasılıkları üstünde Macro-F1'i enbüyükleyen sınıf çarpanları [w0, w1, w2] arar."""
    en_iyi_w = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    en_iyi_f1 = -1.0
    izgara = np.linspace(0.55, 1.55, 21)
    for w0, w2 in itertools.product(izgara, izgara):
        w = np.array([w0, 1.0, w2], dtype=np.float64)
        pred = np.argmax(probs * w[None, :], axis=1)
        f1 = f1_score(y_true, pred, average="macro", zero_division=0)
        if f1 > en_iyi_f1:
            en_iyi_f1 = f1
            en_iyi_w = w
    return en_iyi_w


def klinik_ve_mri_fuzyon(oof_df: pd.DataFrame, test_df: pd.DataFrame, veri_kok: Path) -> dict:
    tum_sids = list(oof_df["Subject ID"]) + list(test_df["Subject ID"])
    anat_df = anatomik_ozellik_tablosu(veri_kok, tum_sids)
    anat_full = {
        sid: bolgesel_ozellik_cikar(ramden_yukle(veri_kok, sid))
        for sid in tum_sids
    }

    oof_m = oof_df.merge(anat_df, on="Subject ID", how="left")
    test_m = test_df.merge(anat_df, on="Subject ID", how="left")

    for d in (oof_m, test_m):
        d["sex_m"] = (d["Sex"] == "M").astype(np.float32)

    y_oof = oof_m["y_true"].to_numpy()
    y_test = test_m["y_true"].to_numpy()
    katlar = oof_m["val_kat"].to_numpy()

    X_mri_oof = oof_m[["p_CN", "p_MCI", "p_AD"]].to_numpy()
    X_mri_te = test_m[["p_CN", "p_MCI", "p_AD"]].to_numpy()

    X_klinik_oof = oof_m[["Age", "sex_m", "global_bos", "global_gm", "merkez_bos"]].to_numpy()
    X_klinik_te = test_m[["Age", "sex_m", "global_bos", "global_gm", "merkez_bos"]].to_numpy()

    X_anat_oof = np.stack([anat_full[s] for s in oof_m["Subject ID"]], axis=0)
    X_anat_te = np.stack([anat_full[s] for s in test_m["Subject ID"]], axis=0)

    X_yasmri_oof = np.hstack([X_mri_oof, oof_m[["Age", "sex_m"]].to_numpy()])
    X_yasmri_te = np.hstack([X_mri_te, test_m[["Age", "sex_m"]].to_numpy()])

    X_tam_oof = np.hstack([X_mri_oof, X_klinik_oof])
    X_tam_te = np.hstack([X_mri_te, X_klinik_te])

    def _fit_eval(X_tr, X_te, ad: str, C_val: float = 0.5) -> dict:
        # İç içe 5-kat OOF skoru (gerçek dışa genelleme tahmini)
        ic_oof_prob = np.zeros((len(y_oof), 3), dtype=np.float64)
        for k in range(5):
            tr_m = katlar != k
            va_m = katlar == k
            sc = StandardScaler()
            clf = LogisticRegression(C=C_val, max_iter=1000, random_state=42)
            clf.fit(sc.fit_transform(X_tr[tr_m]), y_oof[tr_m])
            ic_oof_prob[va_m] = clf.predict_proba(sc.transform(X_tr[va_m]))

        # Tüm OOF üzerinde eğitip kilitli Test'e tek atış uygulama
        sc_tam = StandardScaler()
        clf_tam = LogisticRegression(C=C_val, max_iter=1000, random_state=42)
        clf_tam.fit(sc_tam.fit_transform(X_tr), y_oof)
        te_prob = clf_tam.predict_proba(sc_tam.transform(X_te))
        return {
            "ad": ad,
            "ic_oof": metrik_ozet(y_oof, ic_oof_prob),
            "test": metrik_ozet(y_test, te_prob),
            "test_prob": te_prob,
        }

    return {
        "oof_m": oof_m,
        "test_m": test_m,
        "yas_sadece": _fit_eval(oof_m[["Age", "sex_m"]].to_numpy(), test_m[["Age", "sex_m"]].to_numpy(), "Yalnız Yaş + Cinsiyet", C_val=1.0),
        "anat_sadece": _fit_eval(np.hstack([oof_m[["Age", "sex_m"]].to_numpy(), X_anat_oof]), np.hstack([test_m[["Age", "sex_m"]].to_numpy(), X_anat_te]), "Yaş + Cinsiyet + 112 Anatomik Bölge", C_val=0.1),
        "mri_yas": _fit_eval(X_yasmri_oof, X_yasmri_te, "MRI (Olasılık) + Yaş + Cinsiyet", C_val=0.5),
        "mri_tam": _fit_eval(X_tam_oof, X_tam_te, "MRI (Olasılık) + Yaş + Cinsiyet + Atrofi", C_val=0.5),
    }


def yas_ve_tarayici_tablolar(df: pd.DataFrame) -> tuple[list[dict], list[dict]]:
    d = df.copy()
    d["dogru"] = (d["y_true"] == d["y_pred"]).astype(int)
    d["yas_grubu"] = pd.cut(d["Age"], bins=[0, 73, 79, 120], labels=["<73", "73-79", ">79"])

    yas_satirlar = []
    for grp in ["<73", "73-79", ">79"]:
        alt = d[d["yas_grubu"] == grp]
        if len(alt) == 0:
            continue
        cn = alt[alt["y_true"] == 0]
        ad = alt[alt["y_true"] == 2]
        cn_yanlis_poz = float((cn["y_pred"] > 0).mean()) if len(cn) else float("nan")
        ad_kacirma = float((ad["y_pred"] < 2).mean()) if len(ad) else float("nan")
        yas_satirlar.append(
            {
                "Grup": grp,
                "N": int(len(alt)),
                "Acc": round(float(alt["dogru"].mean()), 3),
                "MacroF1": round(float(f1_score(alt["y_true"], alt["y_pred"], average="macro", zero_division=0)), 3),
                "CN_to_MCI_or_AD": f"{cn_yanlis_poz:.1%}" if np.isfinite(cn_yanlis_poz) else "-",
                "AD_to_CN_or_MCI": f"{ad_kacirma:.1%}" if np.isfinite(ad_kacirma) else "-",
                "Tahmin_CN_pct": f"{(alt['y_pred']==0).mean():.1%}",
                "Tahmin_MCI_pct": f"{(alt['y_pred']==1).mean():.1%}",
                "Tahmin_AD_pct": f"{(alt['y_pred']==2).mean():.1%}",
            }
        )

    tarayici_satirlar = []
    for v_ad, alt in d.groupby("vendor"):
        if len(alt) < 5:
            continue
        tarayici_satirlar.append(
            {
                "Tarayici": str(v_ad),
                "N": int(len(alt)),
                "Acc": round(float(alt["dogru"].mean()), 3),
                "MacroF1": round(float(f1_score(alt["y_true"], alt["y_pred"], average="macro", zero_division=0)), 3),
                "BAcc": round(float(balanced_accuracy_score(alt["y_true"], alt["y_pred"])), 3),
                "Tahmin_CN_pct": f"{(alt['y_pred']==0).mean():.1%}",
                "Tahmin_MCI_pct": f"{(alt['y_pred']==1).mean():.1%}",
                "Tahmin_AD_pct": f"{(alt['y_pred']==2).mean():.1%}",
            }
        )
    return yas_satirlar, tarayici_satirlar


def mci_imza_tablosu(m_df: pd.DataFrame) -> list[dict]:
    gruplar = [
        ("Gercek CN (Tum)", m_df[m_df["y_true"] == 0]),
        ("Gercek MCI -> Tahmin CN", m_df[(m_df["y_true"] == 1) & (m_df["y_pred"] == 0)]),
        ("Gercek MCI -> Tahmin MCI", m_df[(m_df["y_true"] == 1) & (m_df["y_pred"] == 1)]),
        ("Gercek MCI -> Tahmin AD", m_df[(m_df["y_true"] == 1) & (m_df["y_pred"] == 2)]),
        ("Gercek AD (Tum)", m_df[m_df["y_true"] == 2]),
    ]
    satirlar = []
    for ad, alt in gruplar:
        if len(alt) == 0:
            continue
        satirlar.append(
            {
                "Alt_Grup": ad,
                "N": int(len(alt)),
                "Ort_Yas": round(float(alt["Age"].mean()), 1),
                "Global_BOS_Orani": round(float(alt["global_bos"].mean()), 4),
                "Merkez_BOS_Orani": round(float(alt["merkez_bos"].mean()), 4),
                "Global_GriCevher": round(float(alt["global_gm"].mean()), 4),
            }
        )
    return satirlar


def md_tablo(satirlar: list[dict]) -> str:
    if not satirlar:
        return "_Veri yok._\n"
    kolonlar = list(satirlar[0].keys())
    out = [
        "| " + " | ".join(kolonlar) + " |",
        "| " + " | ".join(["---"] * len(kolonlar)) + " |",
    ]
    for s in satirlar:
        out.append("| " + " | ".join(str(s[k]) for k in kolonlar) + " |")
    return "\n".join(out) + "\n"


def panel_ciz(
    r492: dict,
    m_oof492: pd.DataFrame,
    yas_satirlar: list[dict],
    strateji_satirlar: list[dict],
    kayit_yol: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))

    # 1. Kat bazli tahmin dagilimi vs Topluluk (492 Kilitli Test, N=99)
    ax = axes[0, 0]
    kat_df = pd.DataFrame(r492["kat_tahmin_sayim"])
    topluluk_sayim = np.bincount(r492["test_df"]["y_pred"].to_numpy(), minlength=3)
    etiketler = [f"Kat {k}" for k in kat_df["kat"]] + ["Topluluk"]
    cn_vals = list(kat_df["tahmin_CN"]) + [int(topluluk_sayim[0])]
    mci_vals = list(kat_df["tahmin_MCI"]) + [int(topluluk_sayim[1])]
    ad_vals = list(kat_df["tahmin_AD"]) + [int(topluluk_sayim[2])]
    x = np.arange(len(etiketler))
    ax.bar(x, cn_vals, label="Tahmin CN", color="#4C78A8")
    ax.bar(x, mci_vals, bottom=cn_vals, label="Tahmin MCI", color="#F58518")
    ax.bar(x, ad_vals, bottom=np.array(cn_vals) + np.array(mci_vals), label="Tahmin AD", color="#E45756")
    ax.axhline(33, color="black", linestyle="--", linewidth=1, alpha=0.6, label="Dengeli Hedef (33)")
    ax.set_xticks(x)
    ax.set_xticklabels(etiketler)
    ax.set_ylabel("Denek Sayisi (N=99)")
    ax.set_title("492-Denek ResNet50: Katlara Gore Tahmin Kaymasi ve MCI Cekimi")
    ax.legend(fontsize=8, loc="upper right")

    # 2. Yasa gore CN yanlis pozitif & Macro-F1
    ax = axes[0, 1]
    y_lbls = [s["Grup"] for s in yas_satirlar]
    cn_fp = [float(s["CN_to_MCI_or_AD"].rstrip("%")) for s in yas_satirlar]
    ad_fn = [float(s["AD_to_CN_or_MCI"].rstrip("%")) for s in yas_satirlar]
    mf1 = [s["MacroF1"] * 100.0 for s in yas_satirlar]
    xi = np.arange(len(y_lbls))
    w = 0.26
    ax.bar(xi - w, cn_fp, width=w, label="Gercek CN -> MCI/AD (%)", color="#E45756")
    ax.bar(xi, ad_fn, width=w, label="Gercek AD -> CN/MCI (%)", color="#F58518")
    ax.bar(xi + w, mf1, width=w, label="Macro-F1 (%)", color="#54A24B")
    ax.set_xticks(xi)
    ax.set_xticklabels(y_lbls)
    ax.set_ylabel("Yuzde (%)")
    ax.set_title("Yas Gruplarina Gore Hata Yonu (OOF 393 Denek)")
    ax.legend(fontsize=8)

    # 3. MCI Alt-Gruplarinda Global & Merkez BOS Orani
    ax = axes[1, 0]
    mci_s = mci_imza_tablosu(m_oof492)
    adlar = [s["Alt_Grup"].replace("Gercek ", "").replace("Tahmin ", "T:") for s in mci_s]
    gbos = [s["Global_BOS_Orani"] for s in mci_s]
    mbos = [s["Merkez_BOS_Orani"] for s in mci_s]
    xi = np.arange(len(adlar))
    ax.plot(xi, gbos, marker="o", linewidth=2, label="Global BOS/Atrofi Orani")
    ax.plot(xi, mbos, marker="s", linewidth=2, label="Merkez-Temporal BOS Orani")
    ax.set_xticks(xi)
    ax.set_xticklabels(adlar, rotation=15, ha="right", fontsize=8.5)
    ax.set_ylabel("Kafa Ici Atrofi / BOS Orani")
    ax.set_title("MCI Alt-Tiplerinin Anatomik Spektrumu (sMCI -> pMCI)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # 4. Strateji Kiyaslamasi (492 Kilitli Test Macro-F1 & AUC)
    ax = axes[1, 1]
    s_adlar = [s["Yontem"] for s in strateji_satirlar]
    s_f1 = [s["Test_MacroF1"] for s in strateji_satirlar]
    xi = np.arange(len(s_adlar))
    renkler = ["#72B7B2" if v < 0.46 else "#54A24B" for v in s_f1]
    bars = ax.barh(xi, s_f1, color=renkler)
    ax.set_yticks(xi)
    ax.set_yticklabels(s_adlar, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("Kilitli Test Macro-F1 (N=99)")
    ax.set_title("FNPS, OOF Kalibrasyon ve Yas+MRI Fuzyon Etkisi")
    ax.set_xlim(0.25, max(s_f1) + 0.10)
    for b, val in zip(bars, s_f1):
        ax.text(val + 0.008, b.get_y() + b.get_height() / 2, f"{val:.3f}", va="center", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(kayit_yol, dpi=140, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Tahmin analizi cihaz: {cihaz}", flush=True)

    # 1. 492-denek ResNet50 (v3)
    df492 = bolme_yukle_ve_dogrula(
        KOK / "veri" / "adni_15t_492_dengeli.csv",
        Path(r"c:\Users\ahmet\Desktop\ADNI_Dataset\cache_492_15t\bolme_492_5kat.csv"),
        CIKTI_KOK / "bolme_haritasi_492.csv",
    )
    a492 = CIKTI_KOK / "agirliklar"
    if not (a492 / "resnet50_uc_492_kat0.pth").exists():
        a492 = CIKTI_KOK / "deney4_492denek_3sinif_v3" / "agirliklar"

    r492 = deney_olasiliklari_topla(
        "492-Denek v3 ResNet50",
        df492,
        Path(r"c:\Users\ahmet\Desktop\ADNI_Dataset\cache_492_15t"),
        a492,
        "resnet50_uc_492_kat{kat}.pth",
        v2_mi=False,
        cihaz=cihaz,
    )

    # 2. 240-denek ResNet50 (v2)
    df240 = bolme_yukle_ve_dogrula(
        KOK / "veri" / "adni_15t_240_dengeli.csv",
        Path(r"c:\Users\ahmet\Desktop\ADNI_Dataset\cache_240_15t\bolme_240_5kat.csv"),
        CIKTI_KOK / "deney3_240denek_3sinif_v2" / "bolme_haritasi_240.csv",
    )
    r240 = deney_olasiliklari_topla(
        "240-Denek v2 ResNet50",
        df240,
        Path(r"c:\Users\ahmet\Desktop\ADNI_Dataset\cache_240_15t"),
        CIKTI_KOK / "deney3_240denek_3sinif_v2" / "agirliklar",
        "resnet50_uc_kat{kat}.pth",
        v2_mi=True,
        cihaz=cihaz,
    )

    # 3. 492 OOF & Test hata topolojisi + sinir vs uc hatalar
    def _hata_topoloji(df: pd.DataFrame, etiket: str) -> dict:
        cm = confusion_matrix(df["y_true"], df["y_pred"], labels=[0, 1, 2])
        toplam_hata = int(cm.sum() - np.trace(cm))
        sinir_hata = int(cm[0, 1] + cm[1, 0] + cm[1, 2] + cm[2, 1])
        uc_hata = int(cm[0, 2] + cm[2, 0])
        probs = df[["p_CN", "p_MCI", "p_AD"]].to_numpy()
        max_p = np.max(probs, axis=1)
        ent = -np.sum(probs * np.log(np.clip(probs, 1e-8, 1.0)), axis=1)
        dogru_m = (df["y_true"] == df["y_pred"]).to_numpy()
        return {
            "Kum": etiket,
            "N": int(len(df)),
            "Toplam_Hata": toplam_hata,
            "Sinir_Hata_CN_MCI_AD": f"{sinir_hata} ({sinir_hata / max(toplam_hata,1):.1%})",
            "Uc_Hata_CN_vs_AD": f"{uc_hata} ({uc_hata / max(toplam_hata,1):.1%})",
            "Dogru_MaxProb": round(float(max_p[dogru_m].mean()), 3),
            "Yanlis_MaxProb": round(float(max_p[~dogru_m].mean()), 3),
            "Dogru_Entropi": round(float(ent[dogru_m].mean()), 3),
            "Yanlis_Entropi": round(float(ent[~dogru_m].mean()), 3),
        }

    topoloji_satirlar = [
        _hata_topoloji(r240["oof_df"], "240-Denek OOF (v2)"),
        _hata_topoloji(r240["test_df"], "240-Denek Test (v2)"),
        _hata_topoloji(r492["oof_df"], "492-Denek OOF (v3)"),
        _hata_topoloji(r492["test_df"], "492-Denek Test (v3)"),
    ]

    # 4. Yas & Tarayici analizi (492 OOF uzerinde yuksek N ile, ayrica Test kontrolu)
    yas_oof_tab, tarayici_oof_tab = yas_ve_tarayici_tablolar(r492["oof_df"])
    yas_test_tab, tarayici_test_tab = yas_ve_tarayici_tablolar(r492["test_df"])

    # 5. Klinik + Anatomik + MRI fuzyon ve FNPS / OOF kalibrasyon testleri
    fuzyon = klinik_ve_mri_fuzyon(
        r492["oof_df"], r492["test_df"], Path(r"c:\Users\ahmet\Desktop\ADNI_Dataset\cache_492_15t")
    )
    mci_imza = mci_imza_tablosu(fuzyon["oof_m"])

    # FNPS & OOF esik testleri (492)
    y_oof = r492["oof_df"]["y_true"].to_numpy()
    p_oof = r492["oof_df"][["p_CN", "p_MCI", "p_AD"]].to_numpy()
    y_te = r492["test_df"]["y_true"].to_numpy()
    p_te = r492["test_df"][["p_CN", "p_MCI", "p_AD"]].to_numpy()

    w_oof = oof_carpan_ara(y_oof, p_oof)
    # Kat-ici kalibrasyon: her kat modelinin olasiliklarini kendi val_kat OOF carpanina bol/carp
    kat_kalibre_te_probs = []
    for k in range(5):
        va_alt = r492["oof_df"][r492["oof_df"]["val_kat"] == k]
        w_k = oof_carpan_ara(va_alt["y_true"].to_numpy(), va_alt[["p_CN", "p_MCI", "p_AD"]].to_numpy())
        p_k_te = r492["kat_test_olasilik"][k] * w_k[None, :]
        p_k_te = p_k_te / np.sum(p_k_te, axis=1, keepdims=True)
        kat_kalibre_te_probs.append(p_k_te)
    p_te_katkal = np.mean(kat_kalibre_te_probs, axis=0)

    def _strateji_satir(ad: str, y_pred_te: np.ndarray, not_txt: str = "") -> dict:
        m = metrik_tahminden(y_te, y_pred_te)
        return {
            "Yontem": ad,
            "Test_MacroF1": round(m["f1"], 4),
            "Test_BAcc": round(m["bacc"], 4),
            "CN_F1": round(m["per_f1"][0], 3),
            "MCI_F1": round(m["per_f1"][1], 3),
            "AD_F1": round(m["per_f1"][2], 3),
            "AD_Recall": round(m["per_rec"][2], 3),
            "Not": not_txt,
        }

    stratejiler = [
        _strateji_satir("Standart Argmax (Mevcut)", np.argmax(p_te, axis=1), "Taban cizgisi"),
        _strateji_satir("FNPS (Kacirma Cezasi 1.3x)", fnps_tahmin(p_te, 1.3), "AD Recall +, CN/MCI Prec -"),
        _strateji_satir("FNPS (Kacirma Cezasi 1.6x)", fnps_tahmin(p_te, 1.6), "Sert tarama yanliligi"),
        _strateji_satir("OOF Eşik Carpan Kalibrasyonu", np.argmax(p_te * w_oof[None, :], axis=1), f"w={[round(float(x),2) for x in w_oof]}"),
        _strateji_satir("Kat-Bazi Kalibre Topluluk", np.argmax(p_te_katkal, axis=1), "Her katin val sapmasi dengelendi"),
        _strateji_satir(
            "Yalniz Yas + Cinsiyet",
            np.argmax(fuzyon["yas_sadece"]["test_prob"], axis=1),
            f"Goruntu olmadan (Ic OOF F1={fuzyon['yas_sadece']['ic_oof']['f1']:.3f})",
        ),
        _strateji_satir(
            "Yas + Cinsiyet + 112 Anatomik",
            np.argmax(fuzyon["anat_sadece"]["test_prob"], axis=1),
            f"CNN olmadan (Ic OOF F1={fuzyon['anat_sadece']['ic_oof']['f1']:.3f})",
        ),
        _strateji_satir(
            "MRI + Yas + Cinsiyet Fuzyon",
            np.argmax(fuzyon["mri_yas"]["test_prob"], axis=1),
            f"AUC={fuzyon['mri_yas']['test']['auc']:.3f}, Ic OOF F1={fuzyon['mri_yas']['ic_oof']['f1']:.3f}",
        ),
        _strateji_satir(
            "MRI + Yas + Atrofi Tam Fuzyon",
            np.argmax(fuzyon["mri_tam"]["test_prob"], axis=1),
            f"AUC={fuzyon['mri_tam']['test']['auc']:.3f}, Ic OOF F1={fuzyon['mri_tam']['ic_oof']['f1']:.3f}",
        ),
    ]

    # 240 uzerinde de Yas+MRI fuzyonunu kiyaslamak icin
    fuzyon240 = klinik_ve_mri_fuzyon(
        r240["oof_df"], r240["test_df"], Path(r"c:\Users\ahmet\Desktop\ADNI_Dataset\cache_240_15t")
    )

    # Panel gorseli olustur
    panel_yol = CIKTI_KOK / "hata_analizi_paneli.png"
    panel_ciz(r492, fuzyon["oof_m"], yas_oof_tab, stratejiler, panel_yol)

    # Rapor yaz
    rapor_satirlar = [
        "# ADNI 3-Sınıflı (CN / MCI / AD) Derinlemesine Tahmin & Hata Analizi Raporu",
        "",
        "## 1. Hata Topolojisi: Sorun CN↔AD Ayrımı mı, Yoksa MCI Sınır Örtüşmesi mi?",
        md_tablo(topoloji_satirlar),
        f"- **492-Denek Kilitli Test (`N=99`) Karmaşıklık Matrisi:** `{r492['test_metrik']['cm']}` (F1=`{r492['test_metrik']['f1']:.4f}`, AUC=`{r492['test_metrik']['auc']:.4f}`)",
        f"- **240-Denek v2 Kilitli Test (`N=48`) Karmaşıklık Matrisi:** `{r240['test_metrik']['cm']}` (F1=`{r240['test_metrik']['f1']:.4f}`, AUC=`{r240['test_metrik']['auc']:.4f}`)",
        "",
        "## 2. Katlara Göre Tahmin Kayması ve Topluluk 'MCI Çekim Etkisi'",
        md_tablo(r492["kat_tahmin_sayim"]),
        "",
        "## 3. Yaşın (Normal Yaşlanma Atrofisi) Tahminlere Etkisi (492 OOF, N=393)",
        md_tablo(yas_oof_tab),
        "### Kilitli Test Yaş Kırılımı (N=99)",
        md_tablo(yas_test_tab),
        "",
        "## 4. Tarayıcı Üreticisi (Vendor) Alan Kayması Analizi (492 OOF, N=393)",
        md_tablo(tarayici_oof_tab),
        "### Kilitli Test Tarayıcı Kırılımı (N=99)",
        md_tablo(tarayici_test_tab),
        "",
        "## 5. MCI Alt-Yapısı: Anatomik BOS/Atrofi Spektrumu (492 OOF, N=393)",
        md_tablo(mci_imza),
        "",
        "## 6. Sızıntısız Müdahale Deneyleri (CV OOF Üstünde Ayarlandı → Kilitli Testte Ölçüldü)",
        md_tablo(stratejiler),
        "### Karşılaştırma: 240-Denek v2 Setinde Yaş + MRI Füzyonu (Test N=48)",
        f"- Sadece MRI Topluluğu Test: `F1={r240['test_metrik']['f1']:.4f}`, `AUC={r240['test_metrik']['auc']:.4f}`",
        f"- MRI + Yaş + Cinsiyet Test: `F1={fuzyon240['mri_yas']['test']['f1']:.4f}`, `AUC={fuzyon240['mri_yas']['test']['auc']:.4f}` (İç OOF F1=`{fuzyon240['mri_yas']['ic_oof']['f1']:.4f}`)",
        f"- MRI + Yaş + Atrofi Tam Füzyon Test: `F1={fuzyon240['mri_tam']['test']['f1']:.4f}`, `AUC={fuzyon240['mri_tam']['test']['auc']:.4f}` (İç OOF F1=`{fuzyon240['mri_tam']['ic_oof']['f1']:.4f}`)",
    ]
    rapor_yol = CIKTI_KOK / "HATA_ANALIZI_RAPORU.md"
    rapor_yol.write_text("\n".join(rapor_satirlar) + "\n", encoding="utf-8")

    # Konsola da özet bas
    print("\n=== OZET: STRATEJILER (492 KILITLI TEST, N=99) ===", flush=True)
    print(md_tablo(stratejiler), flush=True)
    print("=== YAS ETKISI (492 OOF, N=393) ===", flush=True)
    print(md_tablo(yas_oof_tab), flush=True)
    print("=== MCI ANATOMIK IMZA ===", flush=True)
    print(md_tablo(mci_imza), flush=True)
    print(f"Rapor -> {rapor_yol}", flush=True)
    print(f"Panel -> {panel_yol}", flush=True)


if __name__ == "__main__":
    main()
