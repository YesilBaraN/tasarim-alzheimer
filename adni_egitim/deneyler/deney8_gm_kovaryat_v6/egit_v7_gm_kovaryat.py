# -*- coding: utf-8 -*-
"""
egit_v7_gm_kovaryat.py — Deney 8: Yalniz-MR Gri Madde (GM) Segmentasyonu +
P08 CN Kovaryat Artik (Residual) Egitim Hatti.
  - Bolum 1: P03 VBM Dogrusal SVM + LogReg + 36 Stereotaktik ROI Harmani
  - Bolum 2: Gercek 3B GM+CSF Artik CNN (GMResAtt3D, 3B SE + Uzamsal Dikkat)
  - Bolum 3: 3-Kanalli [GM_res, CSF_res, T1] Hipokampal 2.5D MIL (resnet50)
             + Yalniz-MR Super Toplulugu (Deney 5/6 ham-T1 ile birlesik)
"""
from __future__ import annotations

import argparse
import json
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
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import models

for _akis in (sys.stdout, sys.stderr):
    try:
        _akis.reconfigure(errors="replace")
    except Exception:
        pass

KOK = Path(__file__).resolve().parents[3]
if str(KOK) not in sys.path:
    sys.path.insert(0, str(KOK))

from adni_egitim.ortak.bolme_ve_veri import _uc_boyut_cutout, _uc_boyut_otele  # noqa: E402
from adni_egitim.deneyler.deney5_714denek_mni_v4.egit_v4_mni import (  # noqa: E402
    DengeliEpochOrnekleyici,
    ETIKET_HARITASI as ETIKET_3SINIF,
    _amp_scaler,
    dengeli_metrik_hesapla,
    oof_carpan_ara_bf1,
    tohum_sabitle,
)
from adni_egitim.deneyler.deney6_smci_pmci_mni_v4.egit_v5_longitudinal import (  # noqa: E402
    DengeliIkiliOrnekleyici,
    IkiliYumusakKayip,
    _git_commit_al,
    agirlik_aktar,
    cikti_klasoru_dogrula,
    ikili_metrik_hesapla,
    val_esik_bul,
)
from adni_egitim.ortak.modeller_v4 import (  # noqa: E402
    ModelEMA,
    SiralamaDestekliKayip,
    V4_OMURGALAR,
    birlesik_olasilik,
)
from adni_egitim.ortak.ortak_log import (  # noqa: E402
    early_stop_yaz,
    epoch_satiri_yaz,
    kat_basligi_yaz,
    kat_ozeti_yaz,
)

VARSAYILAN_T1_CACHE = Path(r"c:\Users\ahmet\Desktop\ADNI_Dataset\cache_714_mni_v4")
VARSAYILAN_GM_CACHE = Path(r"c:\Users\ahmet\Desktop\ADNI_Dataset\cache_714_gm_v6")
VARSAYILAN_CIKTI = KOK / "adni_egitim" / "cikti" / "deney8_gm_kovaryat_v6"
DENEY5_KAYIT = KOK / "adni_egitim" / "cikti" / "deney5_714denek_mni_v4" / "kayitlar"
DENEY6_KAYIT = KOK / "adni_egitim" / "cikti" / "deney6_smci_pmci_mni_v4" / "kayitlar"

_RAM_GM_CACHE: dict[str, dict] = {}


def _uretici_kod(vendor: str) -> tuple[float, float]:
    v = str(vendor).upper()
    return (1.0 if "GE" in v else 0.0, 1.0 if "PHILIPS" in v else 0.0)


def _roi_36_cikar(gm: np.ndarray, csf: np.ndarray) -> np.ndarray:
    """
    (96, 112, 96) GM ve CSF haritalarindan 36 stereotaktik anatomik ozellik cikarir:
      - 7 cift (Sol/Sag) veya merkezi bolge x [gm_ort, csf_ort] + asimetri
    """
    bolgeler = [
        gm[24:48, 40:70, 52:76],   # Sol Hipokampus
        csf[24:48, 40:70, 52:76],
        gm[24:48, 40:70, 20:44],   # Sag Hipokampus
        csf[24:48, 40:70, 20:44],
        gm[16:38, 46:74, 54:74],   # Sol Entorhinal / Parahipokampal
        csf[16:38, 46:74, 54:74],
        gm[16:38, 46:74, 22:42],   # Sag Entorhinal / Parahipokampal
        csf[16:38, 46:74, 22:42],
        gm[28:46, 54:72, 50:66],   # Sol Amigdala
        csf[28:46, 54:72, 50:66],
        gm[28:46, 54:72, 30:46],   # Sag Amigdala
        csf[28:46, 54:72, 30:46],
        gm[22:54, 34:76, 62:86],   # Sol Temporal Lob
        csf[22:54, 34:76, 62:86],
        gm[22:54, 34:76, 10:34],   # Sag Temporal Lob
        csf[22:54, 34:76, 10:34],
        gm[40:64, 38:76, 32:64],   # Merkezi Ventrikul
        csf[40:64, 38:76, 32:64],
        gm[50:76, 58:88, 34:62],   # Prekuneus / Post. Singulat
        csf[50:76, 58:88, 34:62],
        gm[44:76, 66:96, 28:68],   # Frontal Korteks
        csf[44:76, 66:96, 28:68],
        gm[56:84, 20:54, 26:70],   # Parietal Korteks
        csf[56:84, 20:54, 26:70],
    ]
    oz = [float(b.mean()) for b in bolgeler]
    # L-R asimetri: Hipokampus, Entorhinal, Amigdala, Temporal (GM ve CSF) -> 8 ozellik
    for i in (0, 4, 8, 12):
        oz.append(abs(oz[i] - oz[i + 2]))
        oz.append(abs(oz[i + 1] - oz[i + 3]))
    # Global GM, CSF, GM/CSF orani, maske hacmi -> 4 ozellik
    g_m = float(gm.mean())
    c_m = float(csf.mean())
    oz.extend([g_m, c_m, g_m / max(c_m, 1e-4), float((gm + csf > 0.05).mean())])
    return np.array(oz, dtype=np.float32)  # 24 + 8 + 4 = 36


def ram_yukle_gm_v6(t1_cache: Path, gm_cache: Path, sid: str) -> dict:
    veri = _RAM_GM_CACHE.get(sid)
    if veri is not None:
        return veri
    t1 = np.load(t1_cache / f"{sid}.npy").astype(np.float16)
    g = np.load(gm_cache / f"{sid}_gm_csf.npz")
    gm = g["gm"].astype(np.float16)
    csf = g["csf"].astype(np.float16)
    tiv_proxy = float(g["tiv_proxy"])

    # 2x2x2 avg pool -> (2, 48, 56, 48) float16
    gm_f = gm.astype(np.float32)
    csf_f = csf.astype(np.float32)
    gm_ds = gm_f.reshape(48, 2, 56, 2, 48, 2).mean(axis=(1, 3, 5)).astype(np.float16)
    csf_ds = csf_f.reshape(48, 2, 56, 2, 48, 2).mean(axis=(1, 3, 5)).astype(np.float16)
    roi36 = _roi_36_cikar(gm_f, csf_f)

    veri = {
        "t1": t1,
        "gm": gm,
        "csf": csf,
        "vol_ds": np.stack([gm_ds, csf_ds], axis=0),  # (2, 48, 56, 48)
        "roi36": roi36,
        "tiv_proxy": tiv_proxy,
    }
    _RAM_GM_CACHE[sid] = veri
    return veri


class KovaryatArtikModeli:
    """
    P08 (Dyrba 2021) CN Kovaryat Artik (Residual) Motoru:
    Yalniz CN denekleri uzerinde Z = [1, Age, Sex, TIV, GE, Philips] etkisini
    Ridge-OLS ile fit eder ve tum deneklerden cikarir.
    """

    def __init__(self, lam: float = 1.0, yalniz_sabit: bool = False):
        self.lam = float(lam)
        # yalniz_sabit=True: ablasyon kolu. Tasarim matrisi yalniz sabit terimdir; "artik" o zaman
        # hacimden CN ortalamasini cikarmaktan ibarettir (yas/cinsiyet/TIV/uretici duzeltmesi YOK).
        self.yalniz_sabit = bool(yalniz_sabit)
        self.tiv_mean = 0.38
        self.tiv_std = 0.03
        self.B: np.ndarray | None = None

    def tasarim_matrisi(self, df: pd.DataFrame, tiv_arr: np.ndarray, fit_tiv: bool = False) -> np.ndarray:
        if fit_tiv:
            self.tiv_mean = float(np.mean(tiv_arr))
            self.tiv_std = max(float(np.std(tiv_arr)), 1e-4)
        if self.yalniz_sabit:
            return np.ones((len(df), 1), dtype=np.float64)
        age = (pd.to_numeric(df["Age"], errors="coerce").fillna(75.0).to_numpy(dtype=np.float64) - 75.0) / 10.0
        sex = np.array([1.0 if str(s).strip().upper().startswith("M") else 0.0 for s in df["Sex"]], dtype=np.float64)
        tiv = (tiv_arr.astype(np.float64) - self.tiv_mean) / self.tiv_std
        ge = np.array([_uretici_kod(v)[0] for v in df["vendor"]], dtype=np.float64)
        ph = np.array([_uretici_kod(v)[1] for v in df["vendor"]], dtype=np.float64)
        return np.column_stack([np.ones(len(df)), age, sex, tiv, ge, ph])

    def fit(self, Y_cn: np.ndarray, df_cn: pd.DataFrame, tiv_cn: np.ndarray) -> None:
        Z = self.tasarim_matrisi(df_cn, tiv_cn, fit_tiv=True)
        reg = np.eye(Z.shape[1], dtype=np.float64) * self.lam
        reg[0, 0] = 0.0  # Intercept duzenlenmez
        self.B = np.linalg.solve(Z.T @ Z + reg, Z.T @ Y_cn.astype(np.float64))

    def transform(self, Y: np.ndarray, df: pd.DataFrame, tiv_arr: np.ndarray) -> np.ndarray:
        assert self.B is not None, "Once fit() cagrilmalidir!"
        Z = self.tasarim_matrisi(df, tiv_arr, fit_tiv=False)
        return (Y.astype(np.float64) - Z @ self.B).astype(np.float32)


def _kat_kovaryat_hazirla(
    tr_df: pd.DataFrame,
    va_df: pd.DataFrame,
    te_df: pd.DataFrame,
    cn_ref_df: pd.DataFrame | None,
    t1_cache: Path,
    gm_cache: Path,
    kovaryat: bool = True,
) -> tuple[dict, dict, dict]:
    """
    Kat ici sizintisiz CN kovaryat artigi uretir:
      - cn_ref_df None ise tr_df icindeki CN denekleriyle fit edilir.
      - cn_ref_df verilmisse (ornegin sMCI/pMCI icin bagimsiz sCN) onunla fit edilir.
      - kovaryat=False (ablasyon): yas/cinsiyet/TIV/uretici duzeltmesi yapilmaz, yalniz CN ortalamasi
        cikarilir. Varsayilan (True) onceki davranisla birebir aynidir.
    Not: `raw_vol` ham hacim degil, z-olceklenmemis ARTIK hacimdir.
    """
    def _topla(df_in: pd.DataFrame):
        vols = np.stack([ram_yukle_gm_v6(t1_cache, gm_cache, str(s))["vol_ds"].astype(np.float32) for s in df_in["Subject ID"]], axis=0)
        rois = np.stack([ram_yukle_gm_v6(t1_cache, gm_cache, str(s))["roi36"] for s in df_in["Subject ID"]], axis=0)
        tivs = np.array([ram_yukle_gm_v6(t1_cache, gm_cache, str(s))["tiv_proxy"] for s in df_in["Subject ID"]], dtype=np.float32)
        return vols, rois, tivs

    tr_v, tr_r, tr_t = _topla(tr_df)
    va_v, va_r, va_t = _topla(va_df)
    te_v, te_r, te_t = _topla(te_df) if len(te_df) > 0 else (None, None, None)

    if cn_ref_df is not None:
        cn_v, cn_r, cn_t = _topla(cn_ref_df)
        cn_df_fit = cn_ref_df
    else:
        cn_mask = tr_df["label"].isin(["CN", "sCN"]).to_numpy()
        cn_v, cn_r, cn_t = tr_v[cn_mask], tr_r[cn_mask], tr_t[cn_mask]
        cn_df_fit = tr_df.loc[cn_mask].reset_index(drop=True)

    km_vol = KovaryatArtikModeli(lam=2.0, yalniz_sabit=not kovaryat)
    km_vol.fit(cn_v.reshape(len(cn_v), -1), cn_df_fit, cn_t)
    km_roi = KovaryatArtikModeli(lam=2.0, yalniz_sabit=not kovaryat)
    km_roi.fit(cn_r, cn_df_fit, cn_t)

    tr_v_res = km_vol.transform(tr_v.reshape(len(tr_v), -1), tr_df, tr_t).reshape(tr_v.shape)
    va_v_res = km_vol.transform(va_v.reshape(len(va_v), -1), va_df, va_t).reshape(va_v.shape)
    tr_r_res = km_roi.transform(tr_r, tr_df, tr_t)
    va_r_res = km_roi.transform(va_r, va_df, va_t)

    # Kanal bazli z-normalizasyon (sadece tr_v_res uzerinden)
    kanal_mean = tr_v_res.mean(axis=(0, 2, 3, 4), keepdims=True)
    kanal_std = np.maximum(tr_v_res.std(axis=(0, 2, 3, 4), keepdims=True), 1e-4)

    out_tr = {"vol": (tr_v_res - kanal_mean) / kanal_std, "roi": tr_r_res, "raw_vol": tr_v_res}
    out_va = {"vol": (va_v_res - kanal_mean) / kanal_std, "roi": va_r_res, "raw_vol": va_v_res}
    out_te = {}
    if te_v is not None:
        te_v_res = km_vol.transform(te_v.reshape(len(te_v), -1), te_df, te_t).reshape(te_v.shape)
        te_r_res = km_roi.transform(te_r, te_df, te_t)
        out_te = {"vol": (te_v_res - kanal_mean) / kanal_std, "roi": te_r_res, "raw_vol": te_v_res}
    return out_tr, out_va, out_te


# ================= BOLUM 1: VBM DOGURUSAL SVM + ROI HARMANI =================
def bolum1_vbm_svm_calistir(
    scn_df: pd.DataFrame,
    mci_df: pd.DataFrame,
    uc_df: pd.DataFrame,
    t1_cache: Path,
    gm_cache: Path,
    tohum: int = 2026,
) -> dict:
    print("\n=== BOLUM 1: P03 VBM Dogrusal SVM + 36 ROI (GM+CSF Kovaryat Artik) ===", flush=True)
    scn_etiket = {"sCN": 0, "cAD": 1}
    mci_etiket = {"sMCI": 0, "pMCI": 1}
    scn_only_df = scn_df[scn_df["label"] == "sCN"].copy().reset_index(drop=True)

    # 1.1 sCN vs cAD (5-Kat CV) + sMCI/pMCI Zero-Shot
    te_mci_df = mci_df[mci_df["bolum"] == "test"].copy().reset_index(drop=True)
    cv_mci_df = pd.concat([mci_df[(mci_df["bolum"] == "cv") & (mci_df["val_kat"] == k)] for k in range(5)], axis=0).reset_index(drop=True)
    y_mci_cv = cv_mci_df["label"].map(mci_etiket).to_numpy()
    y_mci_te = te_mci_df["label"].map(mci_etiket).to_numpy()

    f1_oof_y, f1_oof_p = [], []
    zs_cv_probs, zs_te_probs = [], []
    for kat in range(5):
        tr_df = scn_df[(scn_df["bolum"] == "cv") & (scn_df["val_kat"] != kat)].reset_index(drop=True)
        va_df = scn_df[(scn_df["bolum"] == "cv") & (scn_df["val_kat"] == kat)].reset_index(drop=True)
        y_tr = tr_df["label"].map(scn_etiket).to_numpy()
        y_va = va_df["label"].map(scn_etiket).to_numpy()

        o_tr, o_va, _ = _kat_kovaryat_hazirla(tr_df, va_df, pd.DataFrame(), None, t1_cache, gm_cache)
        # Zero-shot icin ayni kat CN kovaryat modeliyle MCI donusumu
        _, o_mci_cv, o_mci_te = _kat_kovaryat_hazirla(
            tr_df, cv_mci_df, te_mci_df, tr_df[tr_df["label"] == "sCN"].reset_index(drop=True), t1_cache, gm_cache
        )

        # Aktif vokseller
        mask_v = (np.abs(o_tr["raw_vol"]).mean(axis=0) > 0.012).ravel()
        X_tr_v = o_tr["vol"].reshape(len(tr_df), -1)[:, mask_v]
        X_va_v = o_va["vol"].reshape(len(va_df), -1)[:, mask_v]
        X_mc_v = o_mci_cv["vol"].reshape(len(cv_mci_df), -1)[:, mask_v]
        X_mt_v = o_mci_te["vol"].reshape(len(te_mci_df), -1)[:, mask_v]

        pca = PCA(n_components=min(100, len(tr_df) - 1), random_state=tohum + kat)
        sc_v = StandardScaler()
        Z_tr = sc_v.fit_transform(pca.fit_transform(X_tr_v))
        Z_va = sc_v.transform(pca.transform(X_va_v))
        Z_mc = sc_v.transform(pca.transform(X_mc_v))
        Z_mt = sc_v.transform(pca.transform(X_mt_v))

        sc_r = StandardScaler()
        R_tr = sc_r.fit_transform(o_tr["roi"])
        R_va = sc_r.transform(o_va["roi"])
        R_mc = sc_r.transform(o_mci_cv["roi"])
        R_mt = sc_r.transform(o_mci_te["roi"])

        svm = SVC(kernel="linear", C=0.04, probability=True, class_weight="balanced", random_state=tohum + kat)
        svm.fit(Z_tr, y_tr)
        lr_r = LogisticRegression(C=0.2, class_weight="balanced", max_iter=1000, random_state=tohum + kat)
        lr_r.fit(R_tr, y_tr)

        p_va = 0.6 * svm.predict_proba(Z_va)[:, 1] + 0.4 * lr_r.predict_proba(R_va)[:, 1]
        p_mc = 0.6 * svm.predict_proba(Z_mc)[:, 1] + 0.4 * lr_r.predict_proba(R_mc)[:, 1]
        p_mt = 0.6 * svm.predict_proba(Z_mt)[:, 1] + 0.4 * lr_r.predict_proba(R_mt)[:, 1]

        f1_oof_y.append(y_va)
        f1_oof_p.append(p_va)
        zs_cv_probs.append(p_mc)
        zs_te_probs.append(p_mt)

    scn_oof_y = np.concatenate(f1_oof_y)
    scn_oof_p = np.concatenate(f1_oof_p)
    scn_m = ikili_metrik_hesapla(scn_oof_y, scn_oof_p, esik=val_esik_bul(scn_oof_y, scn_oof_p))
    zs_cv_p = np.mean(zs_cv_probs, axis=0)
    zs_te_p = np.mean(zs_te_probs, axis=0)
    zs_esik = val_esik_bul(y_mci_cv, zs_cv_p)
    zs_cv_m = ikili_metrik_hesapla(y_mci_cv, zs_cv_p, esik=zs_esik)
    zs_te_m = ikili_metrik_hesapla(y_mci_te, zs_te_p, esik=zs_esik)
    print(f"  [VBM-SVM sCN/cAD] OOF AUC={scn_m['auc']:.4f} BAcc={scn_m['bacc']:.4f}", flush=True)
    print(f"  [VBM-SVM sMCI/pMCI ZeroShot] OOF AUC={zs_cv_m['auc']:.4f} | Test AUC={zs_te_m['auc']:.4f} F1={zs_te_m['f1']:.4f}", flush=True)

    # 1.2 Dogrudan sMCI vs pMCI (sCN referansli kovaryat artigi)
    mci_oof_p_l, mci_te_p_l = [], []
    for kat in range(5):
        tr_df = cv_mci_df[cv_mci_df["val_kat"] != kat].reset_index(drop=True)
        va_df = cv_mci_df[cv_mci_df["val_kat"] == kat].reset_index(drop=True)
        y_tr = tr_df["label"].map(mci_etiket).to_numpy()
        y_va = va_df["label"].map(mci_etiket).to_numpy()

        o_tr, o_va, o_te = _kat_kovaryat_hazirla(tr_df, va_df, te_mci_df, scn_only_df, t1_cache, gm_cache)
        mask_v = (np.abs(o_tr["raw_vol"]).mean(axis=0) > 0.012).ravel()

        pca = PCA(n_components=min(90, len(tr_df) - 1), random_state=tohum + kat)
        sc_v = StandardScaler()
        Z_tr = sc_v.fit_transform(pca.fit_transform(o_tr["vol"].reshape(len(tr_df), -1)[:, mask_v]))
        Z_va = sc_v.transform(pca.transform(o_va["vol"].reshape(len(va_df), -1)[:, mask_v]))
        Z_te = sc_v.transform(pca.transform(o_te["vol"].reshape(len(te_mci_df), -1)[:, mask_v]))

        sc_r = StandardScaler()
        R_tr = sc_r.fit_transform(o_tr["roi"])
        R_va = sc_r.transform(o_va["roi"])
        R_te = sc_r.transform(o_te["roi"])

        svm = SVC(kernel="linear", C=0.03, probability=True, class_weight="balanced", random_state=tohum + kat)
        svm.fit(Z_tr, y_tr)
        lr_r = LogisticRegression(C=0.15, class_weight="balanced", max_iter=1000, random_state=tohum + kat)
        lr_r.fit(R_tr, y_tr)

        mci_oof_p_l.append(0.55 * svm.predict_proba(Z_va)[:, 1] + 0.45 * lr_r.predict_proba(R_va)[:, 1])
        mci_te_p_l.append(0.55 * svm.predict_proba(Z_te)[:, 1] + 0.45 * lr_r.predict_proba(R_te)[:, 1])

    dir_cv_p = np.concatenate(mci_oof_p_l)
    dir_te_p = np.mean(mci_te_p_l, axis=0)
    dir_esik = val_esik_bul(y_mci_cv, dir_cv_p)
    dir_cv_m = ikili_metrik_hesapla(y_mci_cv, dir_cv_p, esik=dir_esik)
    dir_te_m = ikili_metrik_hesapla(y_mci_te, dir_te_p, esik=dir_esik)

    har_cv_p = 0.5 * dir_cv_p + 0.5 * zs_cv_p
    har_te_p = 0.5 * dir_te_p + 0.5 * zs_te_p
    har_esik = val_esik_bul(y_mci_cv, har_cv_p)
    har_cv_m = ikili_metrik_hesapla(y_mci_cv, har_cv_p, esik=har_esik)
    har_te_m = ikili_metrik_hesapla(y_mci_te, har_te_p, esik=har_esik)
    print(f"  [VBM-SVM sMCI/pMCI Dogrudan] OOF AUC={dir_cv_m['auc']:.4f} | Test AUC={dir_te_m['auc']:.4f} F1={dir_te_m['f1']:.4f}", flush=True)
    print(f"  [VBM-SVM sMCI/pMCI Harman]   OOF AUC={har_cv_m['auc']:.4f} | Test AUC={har_te_m['auc']:.4f} F1={har_te_m['f1']:.4f}", flush=True)

    # 1.3 3-Sinifli CN / MCI / AD (624 CV / 90 Test)
    cv_uc = pd.concat([uc_df[(uc_df["bolum"] == "cv") & (uc_df["val_kat"] == k)] for k in range(5)], axis=0).reset_index(drop=True)
    te_uc = uc_df[uc_df["bolum"] == "test"].copy().reset_index(drop=True)
    y_uc_cv = cv_uc["label"].map(ETIKET_3SINIF).to_numpy()
    y_uc_te = te_uc["label"].map(ETIKET_3SINIF).to_numpy()

    uc_oof_p_l, uc_te_p_l = [], []
    for kat in range(5):
        tr_df = cv_uc[cv_uc["val_kat"] != kat].reset_index(drop=True)
        va_df = cv_uc[cv_uc["val_kat"] == kat].reset_index(drop=True)
        y_tr = tr_df["label"].map(ETIKET_3SINIF).to_numpy()
        y_va = va_df["label"].map(ETIKET_3SINIF).to_numpy()

        o_tr, o_va, o_te = _kat_kovaryat_hazirla(tr_df, va_df, te_uc, None, t1_cache, gm_cache)
        mask_v = (np.abs(o_tr["raw_vol"]).mean(axis=0) > 0.012).ravel()

        pca = PCA(n_components=min(120, len(tr_df) - 1), random_state=tohum + kat)
        sc_v = StandardScaler()
        Z_tr = sc_v.fit_transform(pca.fit_transform(o_tr["vol"].reshape(len(tr_df), -1)[:, mask_v]))
        Z_va = sc_v.transform(pca.transform(o_va["vol"].reshape(len(va_df), -1)[:, mask_v]))
        Z_te = sc_v.transform(pca.transform(o_te["vol"].reshape(len(te_uc), -1)[:, mask_v]))

        sc_r = StandardScaler()
        R_tr = sc_r.fit_transform(o_tr["roi"])
        R_va = sc_r.transform(o_va["roi"])
        R_te = sc_r.transform(o_te["roi"])

        X_tr_a = np.hstack([Z_tr, R_tr])
        X_va_a = np.hstack([Z_va, R_va])
        X_te_a = np.hstack([Z_te, R_te])

        svm = SVC(kernel="linear", C=0.03, probability=True, class_weight="balanced", random_state=tohum + kat)
        svm.fit(Z_tr, y_tr)
        lr = LogisticRegression(C=0.1, class_weight="balanced", max_iter=1500, random_state=tohum + kat)
        lr.fit(X_tr_a, y_tr)
        lgb_m = lgb.LGBMClassifier(
            n_estimators=200, learning_rate=0.03, num_leaves=8, max_depth=3,
            min_child_samples=8, subsample=0.8, colsample_bytree=0.8, reg_lambda=3.0,
            class_weight="balanced", random_state=tohum + kat, verbose=-1,
        )
        lgb_m.fit(R_tr, y_tr, eval_set=[(R_va, y_va)], callbacks=[lgb.early_stopping(25, verbose=False)])

        p_va = 0.4 * svm.predict_proba(Z_va) + 0.35 * lr.predict_proba(X_va_a) + 0.25 * lgb_m.predict_proba(R_va)
        p_te = 0.4 * svm.predict_proba(Z_te) + 0.35 * lr.predict_proba(X_te_a) + 0.25 * lgb_m.predict_proba(R_te)
        w_k = oof_carpan_ara_bf1(y_va, p_va)
        p_te = (p_te * w_k[None, :])
        p_te /= p_te.sum(axis=1, keepdims=True)
        uc_oof_p_l.append(p_va)
        uc_te_p_l.append(p_te)

    uc_oof_p = np.concatenate(uc_oof_p_l, axis=0)
    uc_te_p = np.mean(uc_te_p_l, axis=0)
    uc_oof_m = dengeli_metrik_hesapla(y_uc_cv, uc_oof_p)
    uc_te_m = dengeli_metrik_hesapla(y_uc_te, uc_te_p)
    print(f"  [VBM-SVM 3-Sinif] OOF BF1={uc_oof_m['bf1']:.4f} AUC={uc_oof_m['auc']:.4f} | Test F1={uc_te_m['f1']:.4f} BAcc={uc_te_m['bacc']:.4f} AUC={uc_te_m['auc']:.4f}", flush=True)

    return {
        "scn_m": scn_m,
        "zs": {"oof_m": zs_cv_m, "te_m": zs_te_m, "oof_p": zs_cv_p, "te_p": zs_te_p},
        "dir": {"oof_m": dir_cv_m, "te_m": dir_te_m, "oof_p": dir_cv_p, "te_p": dir_te_p},
        "har": {"oof_m": har_cv_m, "te_m": har_te_m, "oof_p": har_cv_p, "te_p": har_te_p},
        "uc": {"oof_m": uc_oof_m, "te_m": uc_te_m, "oof_p": uc_oof_p, "te_p": uc_te_p},
    }


# ================= BOLUM 2: GERCEK 3B GM+CSF ARTIK CNN (GMResAtt3D) =================
class SE3D(nn.Module):
    def __init__(self, c: int, r: int = 4):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Flatten(1),
            nn.Linear(c, max(c // r, 4)),
            nn.GELU(),
            nn.Linear(max(c // r, 4), c),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x).view(x.size(0), x.size(1), 1, 1, 1)


class ResBlok3D(nn.Module):
    def __init__(self, in_c: int, out_c: int, drop: float = 0.15):
        super().__init__()
        self.conv1 = nn.Conv3d(in_c, out_c, 3, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(4, out_c)
        self.conv2 = nn.Conv3d(out_c, out_c, 3, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(4, out_c)
        self.se = SE3D(out_c)
        self.drop = nn.Dropout3d(drop)
        self.skip = nn.Conv3d(in_c, out_c, 1, bias=False) if in_c != out_c else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.gn1(self.conv1(x)))
        h = self.drop(h)
        h = self.se(self.gn2(self.conv2(h)))
        return F.gelu(h + self.skip(x))


class GMResAtt3D(nn.Module):
    """(B, 2, 48, 56, 48) GM+CSF kovaryat artigi icin hafif 3B ResNet + 3B Uzamsal Dikkat."""

    def __init__(self, uc_sinif: bool = False):
        super().__init__()
        self.uc_sinif = uc_sinif
        self.kok = nn.Sequential(nn.Conv3d(2, 24, 3, padding=1, bias=False), nn.GroupNorm(4, 24), nn.GELU())
        self.b1 = ResBlok3D(24, 32, drop=0.10)
        self.b2 = ResBlok3D(32, 64, drop=0.12)
        self.b3 = ResBlok3D(64, 96, drop=0.15)
        self.b4 = ResBlok3D(96, 128, drop=0.15)
        self.att_map = nn.Sequential(nn.Conv3d(128, 1, 1), nn.Sigmoid())
        self.kafa = nn.Sequential(
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.35),
        )
        if uc_sinif:
            self.sinif_baslik = nn.Linear(128, 3)
            self.sira_baslik = nn.Linear(128, 2)
        else:
            self.ikili_baslik = nn.Linear(128, 1)

    def forward(self, x: torch.Tensor):
        h = self.kok(x)
        h = F.max_pool3d(self.b1(h), 2)
        h = F.max_pool3d(self.b2(h), 2)
        h = F.max_pool3d(self.b3(h), 2)
        h = self.b4(h)
        a = self.att_map(h)
        h_att = (h * (1.0 + a)).mean(dim=(2, 3, 4))
        h_max = h.amax(dim=(2, 3, 4))
        oz = self.kafa(torch.cat([h_att, h_max], dim=1))
        if self.uc_sinif:
            return self.sinif_baslik(oz), self.sira_baslik(oz)
        return self.ikili_baslik(oz).squeeze(-1)


class GM3BVeriSeti(Dataset):
    def __init__(self, vols: np.ndarray, y: np.ndarray, egitim: bool = False, tohum: int = 2026):
        self.vols = vols.astype(np.float32)
        self.y = y.astype(np.int64)
        self.egitim = egitim
        self.tohum = tohum
        self._rng = None

    def _rng_al(self):
        if self._rng is None:
            self._rng = np.random.default_rng((torch.initial_seed() + self.tohum) % 2**32)
        return self._rng

    def __len__(self) -> int:
        return len(self.y)

    def etiketler(self) -> np.ndarray:
        return self.y

    def __getitem__(self, idx: int):
        arr = self.vols[idx].copy()
        if self.egitim:
            rng = self._rng_al()
            if rng.random() < 0.5:
                arr = arr[:, :, :, ::-1].copy()
            if rng.random() < 0.45:
                arr = arr + rng.normal(0.0, 0.05, size=arr.shape).astype(np.float32)
        x = torch.from_numpy(arr)
        if self.egitim:
            rng = self._rng_al()
            if rng.random() < 0.5:
                x = _uc_boyut_otele(x, max_kayma=2, rng=rng)
            if rng.random() < 0.25:
                x = _uc_boyut_cutout(x, rng, blok=(4, 8, 8))
        return x, int(self.y[idx])


def _tta_flip(x: torch.Tensor) -> torch.Tensor:
    if x.ndim == 5 and x.shape[1] == 10:
        xf = torch.flip(x, dims=[-1]).clone()
        xf[:, [7, 8, 9]] = xf[:, [9, 8, 7]]
        return xf
    return torch.flip(x, dims=[-1])


@torch.no_grad()
def _eval_3d(
    model: nn.Module,
    dl: DataLoader,
    cihaz: torch.device,
    uc_sinif: bool,
    kriter: nn.Module | None = None,
    tta: bool = True,
) -> tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    ys, ps, kayiplar = [], [], []
    for x, y in dl:
        x = x.to(cihaz, non_blocking=True)
        y_dev = y.to(cihaz, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(cihaz.type == "cuda")):
            if uc_sinif:
                l3, lo = model(x)
                if tta:
                    l3f, lof = model(_tta_flip(x))
                    l3, lo = 0.5 * (l3 + l3f), 0.5 * (lo + lof)
                if kriter is not None:
                    kayiplar.append(float(kriter(l3, lo, y_dev).item()) * x.size(0))
                p = birlesik_olasilik(l3, lo).cpu().numpy()
            else:
                lg = model(x)
                if tta:
                    lg = 0.5 * (lg + model(_tta_flip(x)))
                if kriter is not None:
                    kayiplar.append(float(kriter(lg, y_dev).item()) * x.size(0))
                p = torch.sigmoid(lg.float()).cpu().numpy()
        ys.append(y.numpy())
        ps.append(p)
    y_true = np.concatenate(ys)
    y_prob = np.concatenate(ps)
    ort_loss = sum(kayiplar) / max(len(y_true), 1) if kayiplar else 0.0
    return ort_loss, y_true, y_prob


def _egit_3d_kat(
    tr_v: np.ndarray,
    tr_y: np.ndarray,
    va_v: np.ndarray,
    va_y: np.ndarray,
    te_v: np.ndarray | None,
    te_y: np.ndarray | None,
    uc_sinif: bool,
    cihaz: torch.device,
    ckpt_yol: Path,
    epoch: int = 24,
    sabir: int = 7,
    batch: int = 16,
    lr: float = 5e-4,
    tohum: int = 2026,
    baslangic_ckpt: Path | None = None,
    faz_adi: str = "GM3D",
    kat_no: int = 0,
) -> tuple[np.ndarray, np.ndarray | None]:
    tr_ds = GM3BVeriSeti(tr_v, tr_y, egitim=True, tohum=tohum)
    va_ds = GM3BVeriSeti(va_v, va_y, egitim=False, tohum=tohum)
    smp = DengeliEpochOrnekleyici(tr_y, tohum=tohum) if uc_sinif else DengeliIkiliOrnekleyici(tr_y, tohum=tohum)
    tr_dl = DataLoader(tr_ds, batch_size=batch, sampler=smp, num_workers=0, pin_memory=torch.cuda.is_available(), drop_last=True)
    va_dl = DataLoader(va_ds, batch_size=batch * 2, shuffle=False, num_workers=0)
    te_dl = DataLoader(GM3BVeriSeti(te_v, te_y, egitim=False), batch_size=batch * 2, shuffle=False) if te_v is not None else None

    model = GMResAtt3D(uc_sinif=uc_sinif).to(cihaz)
    if baslangic_ckpt is not None and baslangic_ckpt.exists():
        ck = torch.load(baslangic_ckpt, map_location=cihaz, weights_only=False)
        agirlik_aktar(model, ck["model"])

    kriter = SiralamaDestekliKayip() if uc_sinif else IkiliYumusakKayip(eps=0.05)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=3e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epoch, 1))
    amp = _amp_scaler(cihaz)
    ema = ModelEMA(model, decay=0.990)

    en_iyi, en_iyi_ep, sayac = -1e9, 1, 0
    ckpt_yol.parent.mkdir(parents=True, exist_ok=True)
    kat_basligi_yaz("GMResAtt3D", faz_adi, kat_no, len(tr_ds), len(va_ds), len(te_v) if te_v is not None else 0)
    t_kat = time.time()

    for ep in range(1, epoch + 1):
        ep_bas = time.time()
        model.train()
        tr_top, tr_n = 0.0, 0
        tr_ys, tr_ps = [], []
        for x, y in tr_dl:
            x, y = x.to(cihaz, non_blocking=True), y.to(cihaz, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(cihaz.type == "cuda")):
                out = model(x)
                loss = kriter(out[0], out[1], y) if uc_sinif else kriter(out, y)
            amp.scale(loss).backward()
            amp.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            amp.step(opt)
            amp.update()
            ema.guncelle(model)
            tr_top += float(loss.item()) * x.size(0)
            tr_n += x.size(0)
            tr_ys.append(y.detach().cpu().numpy())
            tr_ps.append(birlesik_olasilik(out[0].detach(), out[1].detach()).cpu().numpy() if uc_sinif else torch.sigmoid(out.detach().float()).cpu().numpy())
        sched.step()

        tr_loss = tr_top / max(tr_n, 1)
        tr_m = dengeli_metrik_hesapla(np.concatenate(tr_ys), np.concatenate(tr_ps)) if uc_sinif else ikili_metrik_hesapla(np.concatenate(tr_ys), np.concatenate(tr_ps))
        va_loss, vy, vp = _eval_3d(ema.ema, va_dl, cihaz, uc_sinif, kriter=kriter, tta=False)
        va_m = dengeli_metrik_hesapla(vy, vp) if uc_sinif else ikili_metrik_hesapla(vy, vp)
        te_loss, te_m = None, None
        if te_dl is not None:
            te_loss, ty, tp = _eval_3d(ema.ema, te_dl, cihaz, uc_sinif, kriter=kriter, tta=False)
            te_m = dengeli_metrik_hesapla(ty, tp) if uc_sinif else ikili_metrik_hesapla(ty, tp)

        if uc_sinif:
            skor = va_m["bf1"] + 1e-3 * (va_m["auc"] if np.isfinite(va_m["auc"]) else va_m["bacc"])
        else:
            skor = 0.6 * (va_m["auc"] if np.isfinite(va_m["auc"]) else va_m["bacc"]) + 0.4 * va_m["bacc"]
        en_iyi_mi = skor > en_iyi
        if en_iyi_mi:
            en_iyi, en_iyi_ep, sayac = skor, ep, 0
            torch.save({"model": ema.ema.state_dict(), "epoch": ep}, ckpt_yol)
        elif ep >= 7:
            sayac += 1

        epoch_satiri_yaz(ep, epoch, tr_loss, tr_m, va_loss, va_m, te_loss=te_loss, te_m=te_m, en_iyi=en_iyi_mi, sure_sn=time.time() - ep_bas, uc_sinif=uc_sinif)
        if sayac >= sabir:
            early_stop_yaz(ep, sabir, en_iyi_ep, en_iyi)
            break

    ck = torch.load(ckpt_yol, map_location=cihaz, weights_only=False)
    model.load_state_dict(ck["model"])
    _, vy_f, va_p = _eval_3d(model, va_dl, cihaz, uc_sinif, kriter=kriter, tta=True)
    va_m_f = dengeli_metrik_hesapla(vy_f, va_p) if uc_sinif else ikili_metrik_hesapla(vy_f, va_p)
    te_p, te_m_f = None, None
    if te_dl is not None:
        _, ty_f, te_p = _eval_3d(model, te_dl, cihaz, uc_sinif, kriter=kriter, tta=True)
        te_m_f = dengeli_metrik_hesapla(ty_f, te_p) if uc_sinif else ikili_metrik_hesapla(ty_f, te_p)
    kat_ozeti_yaz("GMResAtt3D", faz_adi, kat_no, int(ck["epoch"]), va_m_f, te_m_f, time.time() - t_kat, uc_sinif=uc_sinif)
    return va_p, te_p


def bolum2_3d_cnn_calistir(
    scn_df: pd.DataFrame,
    mci_df: pd.DataFrame,
    uc_df: pd.DataFrame,
    t1_cache: Path,
    gm_cache: Path,
    cikti_kok: Path,
    cihaz: torch.device,
    tohum: int = 2026,
) -> dict:
    print("\n=== BOLUM 2: Gercek 3B GM+CSF Artik CNN (GMResAtt3D) ===", flush=True)
    scn_etiket = {"sCN": 0, "cAD": 1}
    mci_etiket = {"sMCI": 0, "pMCI": 1}
    scn_only_df = scn_df[scn_df["label"] == "sCN"].copy().reset_index(drop=True)

    cv_mci = pd.concat([mci_df[(mci_df["bolum"] == "cv") & (mci_df["val_kat"] == k)] for k in range(5)], axis=0).reset_index(drop=True)
    te_mci = mci_df[mci_df["bolum"] == "test"].copy().reset_index(drop=True)
    y_mci_cv = cv_mci["label"].map(mci_etiket).to_numpy()
    y_mci_te = te_mci["label"].map(mci_etiket).to_numpy()

    # 2.1 sCN vs cAD + sMCI/pMCI Zero-Shot
    f1_ckpts, f1_y, f1_p, zs_cv_l, zs_te_l = [], [], [], [], []
    for kat in range(5):
        tohum_sabitle(tohum + kat)
        tr_df = scn_df[(scn_df["bolum"] == "cv") & (scn_df["val_kat"] != kat)].reset_index(drop=True)
        va_df = scn_df[(scn_df["bolum"] == "cv") & (scn_df["val_kat"] == kat)].reset_index(drop=True)
        y_tr = tr_df["label"].map(scn_etiket).to_numpy()
        y_va = va_df["label"].map(scn_etiket).to_numpy()
        o_tr, o_va, _ = _kat_kovaryat_hazirla(tr_df, va_df, pd.DataFrame(), None, t1_cache, gm_cache)
        _, o_mc, o_mt = _kat_kovaryat_hazirla(
            tr_df, cv_mci, te_mci, tr_df[tr_df["label"] == "sCN"].reset_index(drop=True), t1_cache, gm_cache
        )
        ck = cikti_kok / "agirliklar" / f"gm3d_faz1_kat{kat}.pth"
        va_p, _ = _egit_3d_kat(o_tr["vol"], y_tr, o_va["vol"], y_va, None, None, False, cihaz, ck, epoch=24, sabir=7, lr=5e-4, tohum=tohum + kat, faz_adi="sCN_cAD", kat_no=kat)
        f1_ckpts.append(ck)
        f1_y.append(y_va)
        f1_p.append(va_p)

        m = GMResAtt3D(uc_sinif=False).to(cihaz)
        m.load_state_dict(torch.load(ck, map_location=cihaz, weights_only=False)["model"])
        zs_cv_l.append(_eval_3d(m, DataLoader(GM3BVeriSeti(o_mc["vol"], y_mci_cv, False), batch_size=32), cihaz, False, None, True)[2])
        zs_te_l.append(_eval_3d(m, DataLoader(GM3BVeriSeti(o_mt["vol"], y_mci_te, False), batch_size=32), cihaz, False, None, True)[2])

    scn_oof_y = np.concatenate(f1_y)
    scn_oof_p = np.concatenate(f1_p)
    scn_m = ikili_metrik_hesapla(scn_oof_y, scn_oof_p, esik=val_esik_bul(scn_oof_y, scn_oof_p))
    zs_cv_p = np.mean(zs_cv_l, axis=0)
    zs_te_p = np.mean(zs_te_l, axis=0)
    zs_esik = val_esik_bul(y_mci_cv, zs_cv_p)
    zs_cv_m = ikili_metrik_hesapla(y_mci_cv, zs_cv_p, esik=zs_esik)
    zs_te_m = ikili_metrik_hesapla(y_mci_te, zs_te_p, esik=zs_esik)
    print(f"  [GMResAtt3D sCN/cAD] OOF AUC={scn_m['auc']:.4f} BAcc={scn_m['bacc']:.4f}", flush=True)
    print(f"  [GMResAtt3D sMCI/pMCI ZeroShot] OOF AUC={zs_cv_m['auc']:.4f} | Test AUC={zs_te_m['auc']:.4f} F1={zs_te_m['f1']:.4f}", flush=True)

    # 2.2 Transfer sMCI vs pMCI
    tr_oof_p_l, tr_te_p_l = [], []
    for kat in range(5):
        tohum_sabitle(tohum + 100 + kat)
        tr_df = cv_mci[cv_mci["val_kat"] != kat].reset_index(drop=True)
        va_df = cv_mci[cv_mci["val_kat"] == kat].reset_index(drop=True)
        y_tr = tr_df["label"].map(mci_etiket).to_numpy()
        y_va = va_df["label"].map(mci_etiket).to_numpy()
        o_tr, o_va, o_te = _kat_kovaryat_hazirla(tr_df, va_df, te_mci, scn_only_df, t1_cache, gm_cache)
        ck = cikti_kok / "agirliklar" / f"gm3d_transfer_kat{kat}.pth"
        va_p, te_p = _egit_3d_kat(
            o_tr["vol"], y_tr, o_va["vol"], y_va, o_te["vol"], y_mci_te,
            False, cihaz, ck, epoch=24, sabir=7, lr=2e-4, tohum=tohum + 100 + kat, baslangic_ckpt=f1_ckpts[kat], faz_adi="sMCI_pMCI_Transfer", kat_no=kat
        )
        tr_oof_p_l.append(va_p)
        tr_te_p_l.append(te_p)

    tr_cv_p = np.concatenate(tr_oof_p_l)
    tr_te_p = np.mean(tr_te_p_l, axis=0)
    tr_esik = val_esik_bul(y_mci_cv, tr_cv_p)
    tr_cv_m = ikili_metrik_hesapla(y_mci_cv, tr_cv_p, esik=tr_esik)
    tr_te_m = ikili_metrik_hesapla(y_mci_te, tr_te_p, esik=tr_esik)
    print(f"  [GMResAtt3D sMCI/pMCI Transfer] OOF AUC={tr_cv_m['auc']:.4f} | Test AUC={tr_te_m['auc']:.4f} F1={tr_te_m['f1']:.4f}", flush=True)

    # 2.3 3-Sinifli CN / MCI / AD
    cv_uc = pd.concat([uc_df[(uc_df["bolum"] == "cv") & (uc_df["val_kat"] == k)] for k in range(5)], axis=0).reset_index(drop=True)
    te_uc = uc_df[uc_df["bolum"] == "test"].copy().reset_index(drop=True)
    y_uc_cv = cv_uc["label"].map(ETIKET_3SINIF).to_numpy()
    y_uc_te = te_uc["label"].map(ETIKET_3SINIF).to_numpy()

    uc_oof_p_l, uc_te_p_l = [], []
    for kat in range(5):
        tohum_sabitle(tohum + 200 + kat)
        tr_df = cv_uc[cv_uc["val_kat"] != kat].reset_index(drop=True)
        va_df = cv_uc[cv_uc["val_kat"] == kat].reset_index(drop=True)
        y_tr = tr_df["label"].map(ETIKET_3SINIF).to_numpy()
        y_va = va_df["label"].map(ETIKET_3SINIF).to_numpy()
        o_tr, o_va, o_te = _kat_kovaryat_hazirla(tr_df, va_df, te_uc, None, t1_cache, gm_cache)
        ck = cikti_kok / "agirliklar" / f"gm3d_3sinif_kat{kat}.pth"
        va_p, te_p = _egit_3d_kat(
            o_tr["vol"], y_tr, o_va["vol"], y_va, o_te["vol"], y_uc_te,
            True, cihaz, ck, epoch=24, sabir=7, lr=4e-4, tohum=tohum + 200 + kat, faz_adi="3Sinif", kat_no=kat
        )
        w_k = oof_carpan_ara_bf1(y_va, va_p)
        te_p_k = te_p * w_k[None, :]
        te_p_k /= te_p_k.sum(axis=1, keepdims=True)
        uc_oof_p_l.append(va_p)
        uc_te_p_l.append(te_p_k)

    uc_oof_p = np.concatenate(uc_oof_p_l, axis=0)
    uc_te_p = np.mean(uc_te_p_l, axis=0)
    uc_oof_m = dengeli_metrik_hesapla(y_uc_cv, uc_oof_p)
    uc_te_m = dengeli_metrik_hesapla(y_uc_te, uc_te_p)
    print(f"  [GMResAtt3D 3-Sinif] OOF BF1={uc_oof_m['bf1']:.4f} AUC={uc_oof_m['auc']:.4f} | Test F1={uc_te_m['f1']:.4f} BAcc={uc_te_m['bacc']:.4f} AUC={uc_te_m['auc']:.4f}", flush=True)

    return {
        "scn_m": scn_m,
        "zs": {"oof_m": zs_cv_m, "te_m": zs_te_m, "oof_p": zs_cv_p, "te_p": zs_te_p},
        "tr": {"oof_m": tr_cv_m, "te_m": tr_te_m, "oof_p": tr_cv_p, "te_p": tr_te_p},
        "uc": {"oof_m": uc_oof_m, "te_m": uc_te_m, "oof_p": uc_oof_p, "te_p": uc_te_p},
    }


# ================= BOLUM 3: 3-KANALLI [GM_res, CSF_res, T1] MIL =================
class DokuArtikMILModeli(nn.Module):
    """10 hipokampal/triplanar kesitte 3 kanal [GM_res, CSF_res, T1] besleyen ResNet50 MIL."""

    def __init__(self, uc_sinif: bool = False, on_egitimli: bool = True):
        super().__init__()
        self.uc_sinif = uc_sinif
        w = models.ResNet50_Weights.DEFAULT if on_egitimli else None
        net = models.resnet50(weights=w)
        oz = net.fc.in_features
        net.fc = nn.Identity()
        self.govde = net
        self.kesit_proj = nn.Sequential(nn.Linear(oz, 192), nn.LayerNorm(192), nn.GELU(), nn.Dropout(0.15))
        self.konum_emb = nn.Parameter(torch.zeros(1, 10, 192))
        nn.init.trunc_normal_(self.konum_emb, std=0.02)
        self.att_V = nn.Sequential(nn.Linear(192, 64), nn.Tanh())
        self.att_U = nn.Sequential(nn.Linear(192, 64), nn.Sigmoid())
        self.att_w = nn.Linear(64, 1)
        self.kafa = nn.Sequential(nn.Linear(192, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.30))
        if uc_sinif:
            self.sinif_baslik = nn.Linear(128, 3)
            self.sira_baslik = nn.Linear(128, 2)
        else:
            self.ikili_baslik = nn.Linear(128, 1)
        self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def govde_ac(self, seviye: str = "son_blok") -> None:
        for p in self.govde.parameters():
            p.requires_grad = False
        if seviye == "son_blok":
            for p in self.govde.layer4.parameters():
                p.requires_grad = True

    def _kesitler(self, x_vol3: torch.Tensor) -> torch.Tensor:
        # x_vol3: (B, 3, 96, 112, 96) -> 10 kesit (B*10, 3, 160, 160)
        b, _, d, h, w = x_vol3.shape
        parcalar = []
        for r in [0.38, 0.45, 0.52, 0.59]:
            y = round(r * (h - 1))
            sl = x_vol3[:, :, 14:78, y, 12:84]
            parcalar.append(F.interpolate(sl, size=(160, 160), mode="bilinear", align_corners=False))
        for r in [0.32, 0.45, 0.58]:
            z = round(r * (d - 1))
            parcalar.append(F.interpolate(x_vol3[:, :, z, :, :], size=(160, 160), mode="bilinear", align_corners=False))
        for r in [0.32, 0.50, 0.68]:
            xi = round(r * (w - 1))
            parcalar.append(F.interpolate(x_vol3[:, :, :, :, xi], size=(160, 160), mode="bilinear", align_corners=False))
        yigin = torch.stack(parcalar, dim=1).view(b * 10, 3, 160, 160)
        yigin = torch.clamp((yigin + 2.5) / 5.0, 0.0, 1.0)
        return (yigin - self.img_mean) / self.img_std

    def forward(self, x_in: torch.Tensor):
        b = x_in.size(0)
        if x_in.ndim == 5 and x_in.shape[1] == 10:
            yigin = x_in.reshape(b * 10, 3, 160, 160).float()
            yigin = torch.clamp((yigin + 2.5) / 5.0, 0.0, 1.0)
            yigin = (yigin - self.img_mean) / self.img_std
        else:
            yigin = self._kesitler(x_in)
        f = self.kesit_proj(self.govde(yigin).view(b, 10, -1)) + self.konum_emb
        att = torch.softmax(self.att_w(self.att_V(f) * self.att_U(f)).squeeze(-1).float(), dim=1).to(f.dtype).unsqueeze(-1)
        oz = self.kafa(torch.sum(att * f, dim=1))
        if self.uc_sinif:
            return self.sinif_baslik(oz), self.sira_baslik(oz)
        return self.ikili_baslik(oz).squeeze(-1)


def _hacimden_10_kesit(x_vol3: torch.Tensor) -> torch.Tensor:
    """(N, 3, 96, 112, 96) hacimden (N, 10, 3, 160, 160) float16 kesit yigini uretir."""
    _, _, d, h, w = x_vol3.shape
    parcalar = []
    for r in [0.38, 0.45, 0.52, 0.59]:
        y = round(r * (h - 1))
        sl = x_vol3[:, :, 14:78, y, 12:84]
        parcalar.append(F.interpolate(sl, size=(160, 160), mode="bilinear", align_corners=False))
    for r in [0.32, 0.45, 0.58]:
        z = round(r * (d - 1))
        parcalar.append(F.interpolate(x_vol3[:, :, z, :, :], size=(160, 160), mode="bilinear", align_corners=False))
    for r in [0.32, 0.50, 0.68]:
        xi = round(r * (w - 1))
        parcalar.append(F.interpolate(x_vol3[:, :, :, :, xi], size=(160, 160), mode="bilinear", align_corners=False))
    return torch.stack(parcalar, dim=1).to(torch.float16)


class Doku3KanalVeriSeti(Dataset):
    """On-hesaplamali 10 kesitli (N, 10, 3, 160, 160) RAM veri seti (20x hizli)."""

    def __init__(self, df: pd.DataFrame, y: np.ndarray, t1_cache: Path, gm_cache: Path,
                 km_gm: KovaryatArtikModeli, km_csf: KovaryatArtikModeli,
                 stats: tuple[float, float, float, float], egitim: bool = False, tohum: int = 2026):
        self.df = df.reset_index(drop=True)
        self.y = y.astype(np.int64)
        self.egitim = egitim
        self.tohum = tohum
        self._rng = None

        tivs = np.array([ram_yukle_gm_v6(t1_cache, gm_cache, str(s))["tiv_proxy"] for s in self.df["Subject ID"]], dtype=np.float32)
        Z_g = km_gm.tasarim_matrisi(self.df, tivs, fit_tiv=False)
        Z_c = km_csf.tasarim_matrisi(self.df, tivs, fit_tiv=False)
        gm_preds = (Z_g @ km_gm.B).reshape(len(self.df), 48, 56, 48).astype(np.float32)
        csf_preds = (Z_c @ km_csf.B).reshape(len(self.df), 48, 56, 48).astype(np.float32)

        kesit_list = []
        for i, s in enumerate(self.df["Subject ID"].astype(str)):
            v = ram_yukle_gm_v6(t1_cache, gm_cache, s)
            gp_up = F.interpolate(torch.from_numpy(gm_preds[i])[None, None], size=(96, 112, 96), mode="trilinear", align_corners=False)[0, 0].numpy()
            cp_up = F.interpolate(torch.from_numpy(csf_preds[i])[None, None], size=(96, 112, 96), mode="trilinear", align_corners=False)[0, 0].numpy()
            gm_res = (v["gm"].astype(np.float32) - gp_up - stats[0]) / stats[1]
            csf_res = (v["csf"].astype(np.float32) - cp_up - stats[2]) / stats[3]
            vol3 = torch.from_numpy(np.stack([gm_res, csf_res, v["t1"].astype(np.float32)], axis=0))[None]
            kesit_list.append(_hacimden_10_kesit(vol3)[0])
        self.kesitler = torch.stack(kesit_list, dim=0)  # (N, 10, 3, 160, 160) float16

    def _rng_al(self):
        if self._rng is None:
            self._rng = np.random.default_rng((torch.initial_seed() + self.tohum) % 2**32)
        return self._rng

    def __len__(self) -> int:
        return len(self.df)

    def etiketler(self) -> np.ndarray:
        return self.y

    def __getitem__(self, idx: int):
        x = self.kesitler[idx].float()
        if self.egitim:
            rng = self._rng_al()
            if rng.random() < 0.5:
                x = torch.flip(x, dims=[-1]).clone()
                x[[7, 8, 9]] = x[[9, 8, 7]]
            if rng.random() < 0.4:
                x = x + torch.randn_like(x) * 0.03
        return x, int(self.y[idx])


def _mil_fit_km(cn_df: pd.DataFrame, t1_cache: Path, gm_cache: Path) -> tuple[KovaryatArtikModeli, KovaryatArtikModeli, tuple[float, float, float, float]]:
    vols = np.stack([ram_yukle_gm_v6(t1_cache, gm_cache, str(s))["vol_ds"].astype(np.float32) for s in cn_df["Subject ID"]], axis=0)
    tivs = np.array([ram_yukle_gm_v6(t1_cache, gm_cache, str(s))["tiv_proxy"] for s in cn_df["Subject ID"]], dtype=np.float32)
    km_g = KovaryatArtikModeli(lam=2.0)
    km_g.fit(vols[:, 0].reshape(len(cn_df), -1), cn_df, tivs)
    km_c = KovaryatArtikModeli(lam=2.0)
    km_c.fit(vols[:, 1].reshape(len(cn_df), -1), cn_df, tivs)
    g_res = km_g.transform(vols[:, 0].reshape(len(cn_df), -1), cn_df, tivs)
    c_res = km_c.transform(vols[:, 1].reshape(len(cn_df), -1), cn_df, tivs)
    return km_g, km_c, (float(g_res.mean()), max(float(g_res.std()), 1e-4), float(c_res.mean()), max(float(c_res.std()), 1e-4))


def _egit_mil_kat(
    tr_df: pd.DataFrame, tr_y: np.ndarray,
    va_df: pd.DataFrame, va_y: np.ndarray,
    te_df: pd.DataFrame | None, te_y: np.ndarray | None,
    cn_ref_df: pd.DataFrame,
    t1_cache: Path, gm_cache: Path,
    uc_sinif: bool, cihaz: torch.device, ckpt_yol: Path,
    epoch: int = 20, isinma: int = 4, sabir: int = 6, batch: int = 8, lr: float = 1.5e-4,
    tohum: int = 2026, baslangic_ckpt: Path | None = None,
    faz_adi: str = "MIL3ch", kat_no: int = 0,
) -> tuple[np.ndarray, np.ndarray | None]:
    km_g, km_c, stats = _mil_fit_km(cn_ref_df, t1_cache, gm_cache)
    tr_ds = Doku3KanalVeriSeti(tr_df, tr_y, t1_cache, gm_cache, km_g, km_c, stats, True, tohum)
    va_ds = Doku3KanalVeriSeti(va_df, va_y, t1_cache, gm_cache, km_g, km_c, stats, False, tohum)
    smp = DengeliEpochOrnekleyici(tr_y, tohum=tohum) if uc_sinif else DengeliIkiliOrnekleyici(tr_y, tohum=tohum)
    tr_dl = DataLoader(tr_ds, batch_size=batch, sampler=smp, num_workers=0, pin_memory=torch.cuda.is_available(), drop_last=True)
    va_dl = DataLoader(va_ds, batch_size=batch * 2, shuffle=False, num_workers=0)
    te_dl = DataLoader(Doku3KanalVeriSeti(te_df, te_y, t1_cache, gm_cache, km_g, km_c, stats, False), batch_size=batch * 2, shuffle=False) if te_df is not None else None

    model = DokuArtikMILModeli(uc_sinif=uc_sinif, on_egitimli=True).to(cihaz)
    if baslangic_ckpt is not None and baslangic_ckpt.exists():
        agirlik_aktar(model, torch.load(baslangic_ckpt, map_location=cihaz, weights_only=False)["model"])

    kriter = SiralamaDestekliKayip() if uc_sinif else IkiliYumusakKayip(eps=0.05)
    model.govde_ac("donuk" if isinma > 0 else "son_blok")
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epoch, 1))
    amp = _amp_scaler(cihaz)
    ema = None

    en_iyi, en_iyi_ep, sayac = -1e9, 1, 0
    ckpt_yol.parent.mkdir(parents=True, exist_ok=True)
    kat_basligi_yaz("MIL_3ch_ResNet50", faz_adi, kat_no, len(tr_ds), len(va_ds), len(te_df) if te_df is not None else 0)
    t_kat = time.time()

    for ep in range(1, epoch + 1):
        ep_bas = time.time()
        if isinma > 0 and ep == isinma + 1:
            model.govde_ac("son_blok")
            opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr * 0.5, weight_decay=2e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epoch - isinma, 1))
            ema = ModelEMA(model, decay=0.990)

        model.train()
        tr_top, tr_n = 0.0, 0
        tr_ys, tr_ps = [], []
        for x, y in tr_dl:
            x, y = x.to(cihaz, non_blocking=True), y.to(cihaz, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(cihaz.type == "cuda")):
                out = model(x)
                loss = kriter(out[0], out[1], y) if uc_sinif else kriter(out, y)
            amp.scale(loss).backward()
            amp.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            amp.step(opt)
            amp.update()
            if ema is not None:
                ema.guncelle(model)
            tr_top += float(loss.item()) * x.size(0)
            tr_n += x.size(0)
            tr_ys.append(y.detach().cpu().numpy())
            tr_ps.append(birlesik_olasilik(out[0].detach(), out[1].detach()).cpu().numpy() if uc_sinif else torch.sigmoid(out.detach().float()).cpu().numpy())
        sched.step()

        tr_loss = tr_top / max(tr_n, 1)
        tr_m = dengeli_metrik_hesapla(np.concatenate(tr_ys), np.concatenate(tr_ps)) if uc_sinif else ikili_metrik_hesapla(np.concatenate(tr_ys), np.concatenate(tr_ps))
        em = ema.ema if ema is not None else model
        va_loss, vy, vp = _eval_3d(em, va_dl, cihaz, uc_sinif, kriter=kriter, tta=False)
        va_m = dengeli_metrik_hesapla(vy, vp) if uc_sinif else ikili_metrik_hesapla(vy, vp)
        te_loss, te_m = None, None
        if te_dl is not None:
            te_loss, ty, tp = _eval_3d(em, te_dl, cihaz, uc_sinif, kriter=kriter, tta=False)
            te_m = dengeli_metrik_hesapla(ty, tp) if uc_sinif else ikili_metrik_hesapla(ty, tp)

        if uc_sinif:
            skor = va_m["bf1"] + 1e-3 * (va_m["auc"] if np.isfinite(va_m["auc"]) else va_m["bacc"])
        else:
            skor = 0.6 * (va_m["auc"] if np.isfinite(va_m["auc"]) else va_m["bacc"]) + 0.4 * va_m["bacc"]
        en_iyi_mi = skor > en_iyi
        if en_iyi_mi:
            en_iyi, en_iyi_ep, sayac = skor, ep, 0
            torch.save({"model": em.state_dict(), "epoch": ep}, ckpt_yol)
        elif ep >= max(7, isinma + 3):
            sayac += 1

        epoch_satiri_yaz(ep, epoch, tr_loss, tr_m, va_loss, va_m, te_loss=te_loss, te_m=te_m, en_iyi=en_iyi_mi, sure_sn=time.time() - ep_bas, uc_sinif=uc_sinif)
        if sayac >= sabir:
            early_stop_yaz(ep, sabir, en_iyi_ep, en_iyi)
            break

    ck = torch.load(ckpt_yol, map_location=cihaz, weights_only=False)
    model.load_state_dict(ck["model"])
    _, vy_f, va_p = _eval_3d(model, va_dl, cihaz, uc_sinif, kriter=kriter, tta=True)
    va_m_f = dengeli_metrik_hesapla(vy_f, va_p) if uc_sinif else ikili_metrik_hesapla(vy_f, va_p)
    te_p, te_m_f = None, None
    if te_dl is not None:
        _, ty_f, te_p = _eval_3d(model, te_dl, cihaz, uc_sinif, kriter=kriter, tta=True)
        te_m_f = dengeli_metrik_hesapla(ty_f, te_p) if uc_sinif else ikili_metrik_hesapla(ty_f, te_p)
    kat_ozeti_yaz("MIL_3ch_ResNet50", faz_adi, kat_no, int(ck["epoch"]), va_m_f, te_m_f, time.time() - t_kat, uc_sinif=uc_sinif)
    return va_p, te_p


def bolum3_mil_calistir(
    scn_df: pd.DataFrame, mci_df: pd.DataFrame, uc_df: pd.DataFrame,
    t1_cache: Path, gm_cache: Path, cikti_kok: Path, cihaz: torch.device, tohum: int = 2026,
) -> dict:
    print("\n=== BOLUM 3: 3-Kanalli [GM_res, CSF_res, T1] Hipokampal MIL (resnet50) ===", flush=True)
    scn_etiket = {"sCN": 0, "cAD": 1}
    mci_etiket = {"sMCI": 0, "pMCI": 1}
    scn_only_df = scn_df[scn_df["label"] == "sCN"].copy().reset_index(drop=True)
    cv_mci = pd.concat([mci_df[(mci_df["bolum"] == "cv") & (mci_df["val_kat"] == k)] for k in range(5)], axis=0).reset_index(drop=True)
    te_mci = mci_df[mci_df["bolum"] == "test"].copy().reset_index(drop=True)
    y_mci_cv, y_mci_te = cv_mci["label"].map(mci_etiket).to_numpy(), te_mci["label"].map(mci_etiket).to_numpy()

    f1_ckpts, f1_y, f1_p, zs_cv_l, zs_te_l = [], [], [], [], []
    for kat in range(5):
        tohum_sabitle(tohum + kat)
        tr_df = scn_df[(scn_df["bolum"] == "cv") & (scn_df["val_kat"] != kat)].reset_index(drop=True)
        va_df = scn_df[(scn_df["bolum"] == "cv") & (scn_df["val_kat"] == kat)].reset_index(drop=True)
        y_tr, y_va = tr_df["label"].map(scn_etiket).to_numpy(), va_df["label"].map(scn_etiket).to_numpy()
        cn_k = tr_df[tr_df["label"] == "sCN"].reset_index(drop=True)
        ck = cikti_kok / "agirliklar" / f"mil3ch_faz1_kat{kat}.pth"
        va_p, _ = _egit_mil_kat(tr_df, y_tr, va_df, y_va, None, None, cn_k, t1_cache, gm_cache, False, cihaz, ck, epoch=20, isinma=3, sabir=6, tohum=tohum + kat, faz_adi="sCN_cAD", kat_no=kat)
        f1_ckpts.append(ck)
        f1_y.append(y_va)
        f1_p.append(va_p)

        km_g, km_c, stats = _mil_fit_km(cn_k, t1_cache, gm_cache)
        m = DokuArtikMILModeli(uc_sinif=False, on_egitimli=False).to(cihaz)
        m.load_state_dict(torch.load(ck, map_location=cihaz, weights_only=False)["model"])
        zs_cv_l.append(_eval_3d(m, DataLoader(Doku3KanalVeriSeti(cv_mci, y_mci_cv, t1_cache, gm_cache, km_g, km_c, stats, False), batch_size=16), cihaz, False, None, True)[2])
        zs_te_l.append(_eval_3d(m, DataLoader(Doku3KanalVeriSeti(te_mci, y_mci_te, t1_cache, gm_cache, km_g, km_c, stats, False), batch_size=16), cihaz, False, None, True)[2])

    scn_oof_y, scn_oof_p = np.concatenate(f1_y), np.concatenate(f1_p)
    scn_m = ikili_metrik_hesapla(scn_oof_y, scn_oof_p, esik=val_esik_bul(scn_oof_y, scn_oof_p))
    zs_cv_p, zs_te_p = np.mean(zs_cv_l, axis=0), np.mean(zs_te_l, axis=0)
    zs_esik = val_esik_bul(y_mci_cv, zs_cv_p)
    zs_cv_m, zs_te_m = ikili_metrik_hesapla(y_mci_cv, zs_cv_p, zs_esik), ikili_metrik_hesapla(y_mci_te, zs_te_p, zs_esik)
    print(f"  [MIL-3ch sCN/cAD] OOF AUC={scn_m['auc']:.4f} BAcc={scn_m['bacc']:.4f}", flush=True)
    print(f"  [MIL-3ch sMCI/pMCI ZeroShot] OOF AUC={zs_cv_m['auc']:.4f} | Test AUC={zs_te_m['auc']:.4f} F1={zs_te_m['f1']:.4f}", flush=True)

    tr_oof_l, tr_te_l = [], []
    for kat in range(5):
        tohum_sabitle(tohum + 100 + kat)
        tr_df = cv_mci[cv_mci["val_kat"] != kat].reset_index(drop=True)
        va_df = cv_mci[cv_mci["val_kat"] == kat].reset_index(drop=True)
        y_tr, y_va = tr_df["label"].map(mci_etiket).to_numpy(), va_df["label"].map(mci_etiket).to_numpy()
        ck = cikti_kok / "agirliklar" / f"mil3ch_transfer_kat{kat}.pth"
        va_p, te_p = _egit_mil_kat(tr_df, y_tr, va_df, y_va, te_mci, y_mci_te, scn_only_df, t1_cache, gm_cache, False, cihaz, ck, epoch=20, isinma=4, sabir=6, lr=1.2e-4, tohum=tohum + 100 + kat, baslangic_ckpt=f1_ckpts[kat], faz_adi="sMCI_pMCI_Transfer", kat_no=kat)
        tr_oof_l.append(va_p)
        tr_te_l.append(te_p)

    tr_cv_p, tr_te_p = np.concatenate(tr_oof_l), np.mean(tr_te_l, axis=0)
    tr_esik = val_esik_bul(y_mci_cv, tr_cv_p)
    tr_cv_m, tr_te_m = ikili_metrik_hesapla(y_mci_cv, tr_cv_p, tr_esik), ikili_metrik_hesapla(y_mci_te, tr_te_p, tr_esik)
    print(f"  [MIL-3ch sMCI/pMCI Transfer] OOF AUC={tr_cv_m['auc']:.4f} | Test AUC={tr_te_m['auc']:.4f} F1={tr_te_m['f1']:.4f}", flush=True)

    # 3-Sinifli
    cv_uc = pd.concat([uc_df[(uc_df["bolum"] == "cv") & (uc_df["val_kat"] == k)] for k in range(5)], axis=0).reset_index(drop=True)
    te_uc = uc_df[uc_df["bolum"] == "test"].copy().reset_index(drop=True)
    y_uc_cv, y_uc_te = cv_uc["label"].map(ETIKET_3SINIF).to_numpy(), te_uc["label"].map(ETIKET_3SINIF).to_numpy()

    uc_oof_l, uc_te_l = [], []
    for kat in range(5):
        tohum_sabitle(tohum + 200 + kat)
        tr_df = cv_uc[cv_uc["val_kat"] != kat].reset_index(drop=True)
        va_df = cv_uc[cv_uc["val_kat"] == kat].reset_index(drop=True)
        y_tr, y_va = tr_df["label"].map(ETIKET_3SINIF).to_numpy(), va_df["label"].map(ETIKET_3SINIF).to_numpy()
        cn_k = tr_df[tr_df["label"] == "CN"].reset_index(drop=True)
        ck = cikti_kok / "agirliklar" / f"mil3ch_3sinif_kat{kat}.pth"
        va_p, te_p = _egit_mil_kat(tr_df, y_tr, va_df, y_va, te_uc, y_uc_te, cn_k, t1_cache, gm_cache, True, cihaz, ck, epoch=20, isinma=4, sabir=6, tohum=tohum + 200 + kat, faz_adi="3Sinif", kat_no=kat)
        w_k = oof_carpan_ara_bf1(y_va, va_p)
        te_p_k = te_p * w_k[None, :]
        te_p_k /= te_p_k.sum(axis=1, keepdims=True)
        uc_oof_l.append(va_p)
        uc_te_l.append(te_p_k)

    uc_oof_p, uc_te_p = np.concatenate(uc_oof_l, axis=0), np.mean(uc_te_l, axis=0)
    uc_oof_m, uc_te_m = dengeli_metrik_hesapla(y_uc_cv, uc_oof_p), dengeli_metrik_hesapla(y_uc_te, uc_te_p)
    print(f"  [MIL-3ch 3-Sinif] OOF BF1={uc_oof_m['bf1']:.4f} AUC={uc_oof_m['auc']:.4f} | Test F1={uc_te_m['f1']:.4f} BAcc={uc_te_m['bacc']:.4f} AUC={uc_te_m['auc']:.4f}", flush=True)

    return {
        "scn_m": scn_m,
        "zs": {"oof_m": zs_cv_m, "te_m": zs_te_m, "oof_p": zs_cv_p, "te_p": zs_te_p},
        "tr": {"oof_m": tr_cv_m, "te_m": tr_te_m, "oof_p": tr_cv_p, "te_p": tr_te_p},
        "uc": {"oof_m": uc_oof_m, "te_m": uc_te_m, "oof_p": uc_oof_p, "te_p": uc_te_p},
    }


def deney_indeksine_ekle(cikti_kok: Path, en_iyi_mci: pd.Series, en_iyi_3s: pd.Series) -> None:
    indeks_yol = KOK / "adni_egitim" / "cikti" / "DENEY_INDEKSI.md"
    klasor_adi = f"`{cikti_kok.name}/`"
    yeni_satir = (
        f"| {klasor_adi} | Yalniz-MR GM+Kovaryat (`sCN/cAD`, `sMCI/pMCI`, `CN/MCI/AD`) | "
        f"Bayesyen GMM-MRF + CN kovaryat artigi + VBM-SVM + GMResAtt3D + MIL-3ch "
        f"(`sMCI/pMCI`: CV ile secilen `{en_iyi_mci['Yontem']}` OOF AUC `{en_iyi_mci['OOF_AUC']:.4f}`, test AUC `{en_iyi_mci['Test_AUC']:.4f}`, "
        f"`3-sinif`: `{en_iyi_3s['Yontem']}` F1 `{en_iyi_3s['Test_F1']:.4f}`) | Tamamlandı |"
    )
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
        son_tablo = max((i for i, s in enumerate(guncel) if s.startswith("| ")), default=len(guncel) - 1)
        guncel.insert(son_tablo + 1, yeni_satir)
    indeks_yol.write_text("\n".join(guncel) + "\n", encoding="utf-8")


def duman_testi() -> None:
    print("== Deney 8 GM+Kovaryat Duman Testi Basliyor ==", flush=True)
    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        (td / "kayitlar").mkdir()
        (td / "kayitlar" / "d.json").write_text("{}", encoding="utf-8")
        eng = False
        try:
            cikti_klasoru_dogrula(td, uzerine_yaz=False)
        except RuntimeError:
            eng = True
        assert eng, "Klasor ezme korumasi calismadi!"
    print("[OK] Izole klasor ezme korumasi dogrulandi", flush=True)

    # KovaryatArtikModeli sifir ortalama CN artigi
    rng = np.random.default_rng(11)
    df_cn = pd.DataFrame({"Age": rng.uniform(65, 85, 30), "Sex": ["M", "F"] * 15, "vendor": ["GE", "SIEMENS", "Philips"] * 10})
    tiv_cn = rng.uniform(0.35, 0.42, 30)
    Y_cn = rng.normal(0.4, 0.05, size=(30, 36)).astype(np.float32)
    km = KovaryatArtikModeli(lam=1e-4)
    km.fit(Y_cn, df_cn, tiv_cn)
    res_cn = km.transform(Y_cn, df_cn, tiv_cn)
    assert np.allclose(res_cn.mean(axis=0), 0.0, atol=1e-4), "CN artik ortalamasi 0 degil!"
    print("[OK] KovaryatArtikModeli sifir-ortalama CN artigi dogrulandi", flush=True)

    # GMResAtt3D ileri/geri
    x3d = torch.randn(4, 2, 48, 56, 48, device=cihaz)
    for uc in (False, True):
        m3d = GMResAtt3D(uc_sinif=uc).to(cihaz)
        y = torch.tensor([0, 1, 2, 1] if uc else [0, 1, 0, 1], device=cihaz)
        if uc:
            l3, lo = m3d(x3d)
            loss = SiralamaDestekliKayip()(l3, lo, y)
        else:
            loss = IkiliYumusakKayip()(m3d(x3d), y)
        loss.backward()
    print("[OK] GMResAtt3D (ikili & 3-sinifli) ileri/geri dogrulandi", flush=True)

    # DokuArtikMILModeli
    x_mil = torch.randn(2, 3, 96, 112, 96, device=cihaz)
    m_mil = DokuArtikMILModeli(uc_sinif=False, on_egitimli=False).to(cihaz)
    loss_m = IkiliYumusakKayip()(m_mil(x_mil), torch.tensor([0, 1], device=cihaz))
    loss_m.backward()
    vram = torch.cuda.max_memory_allocated() / (1024**2) if torch.cuda.is_available() else 0.0
    print(f"[OK] DokuArtikMILModeli 3-kanalli ileri/geri dogrulandi (Peak VRAM={vram:.1f} MB)", flush=True)
    print("== DENEY 8 DUMAN TESTI BASARILI ==", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Deney 8: Yalniz-MR GM Segmentasyonu + Kovaryat Artik Egitimi")
    p.add_argument("--duman_testi", action="store_true")
    p.add_argument("--t1_cache", default=str(VARSAYILAN_T1_CACHE))
    p.add_argument("--gm_cache", default=str(VARSAYILAN_GM_CACHE))
    p.add_argument("--cikti", default=str(VARSAYILAN_CIKTI))
    p.add_argument("--uzerine_yaz", action="store_true")
    p.add_argument("--tohum", type=int, default=2026)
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
    t1_cache, gm_cache = Path(args.t1_cache), Path(args.gm_cache)

    yapilandirma = {
        "tarih": datetime.now().isoformat(timespec="seconds"),
        "git_commit": _git_commit_al(),
        "cihaz": str(cihaz),
        "gpu": gpu_ad,
        "argumanlar": vars(args),
    }
    (cikti_kok / "deney_yapilandirma.json").write_text(json.dumps(yapilandirma, ensure_ascii=False, indent=2), encoding="utf-8")

    scn_df = pd.read_csv(t1_cache / "bolme_scn_cad_5kat.csv", encoding="utf-8")
    mci_df = pd.read_csv(t1_cache / "bolme_smci_pmci_5kat.csv", encoding="utf-8")
    uc_df = pd.read_csv(t1_cache / "bolme_714_5kat.csv", encoding="utf-8")

    b1 = bolum1_vbm_svm_calistir(scn_df, mci_df, uc_df, t1_cache, gm_cache, tohum=args.tohum)
    b2 = bolum2_3d_cnn_calistir(scn_df, mci_df, uc_df, t1_cache, gm_cache, cikti_kok, cihaz, tohum=args.tohum)
    b3 = bolum3_mil_calistir(scn_df, mci_df, uc_df, t1_cache, gm_cache, cikti_kok, cihaz, tohum=args.tohum)

    # Hizalama & Super Topluluk (Deney 5 ve Deney 6 ham-T1 ile birlesik Yalniz-MR)
    cv_mci = pd.concat([mci_df[(mci_df["bolum"] == "cv") & (mci_df["val_kat"] == k)] for k in range(5)], axis=0).reset_index(drop=True)
    te_mci = mci_df[mci_df["bolum"] == "test"].copy().reset_index(drop=True)
    y_mci_cv = cv_mci["label"].map({"sMCI": 0, "pMCI": 1}).to_numpy()
    y_mci_te = te_mci["label"].map({"sMCI": 0, "pMCI": 1}).to_numpy()

    cv_uc = pd.concat([uc_df[(uc_df["bolum"] == "cv") & (uc_df["val_kat"] == k)] for k in range(5)], axis=0).reset_index(drop=True)
    te_uc = uc_df[uc_df["bolum"] == "test"].copy().reset_index(drop=True)
    y_uc_cv = cv_uc["label"].map(ETIKET_3SINIF).to_numpy()
    y_uc_te = te_uc["label"].map(ETIKET_3SINIF).to_numpy()

    # Deney 6 3-omurga transfer toplulugu
    d6_oof_l, d6_te_l = [], []
    for om in V4_OMURGALAR:
        npz6 = np.load(DENEY6_KAYIT / f"{om}_deney6_tahminler.npz")
        assert np.array_equal(npz6["tr_oof_y"].astype(int), y_mci_cv)
        assert np.array_equal(npz6["test_y"].astype(int), y_mci_te)
        d6_oof_l.append(npz6["tr_oof_p"])
        d6_te_l.append(npz6["tr_te_p"])
    d6_oof, d6_te = np.mean(d6_oof_l, axis=0), np.mean(d6_te_l, axis=0)

    # Deney 5 3-omurga toplulugu
    d5_oof_l, d5_te_l = [], []
    for om in V4_OMURGALAR:
        npz5 = np.load(DENEY5_KAYIT / f"{om}_v4_tahminler.npz")
        assert np.array_equal(npz5["oof_y"].astype(int), y_uc_cv)
        assert np.array_equal(npz5["test_y"].astype(int), y_uc_te)
        d5_oof_l.append(npz5["oof_prob"])
        d5_te_l.append(npz5["test_prob"])
    d5_oof, d5_te = np.mean(d5_oof_l, axis=0), np.mean(d5_te_l, axis=0)

    # GM+Kovaryat 3-Model Toplulugu (sMCI/pMCI) & Yalniz-MR Super Topluluk
    gm_mci_oof = (b1["har"]["oof_p"] + b2["tr"]["oof_p"] + b3["tr"]["oof_p"]) / 3.0
    gm_mci_te = (b1["har"]["te_p"] + b2["tr"]["te_p"] + b3["tr"]["te_p"]) / 3.0
    gm_mci_esik = val_esik_bul(y_mci_cv, gm_mci_oof)
    gm_mci_oof_m = ikili_metrik_hesapla(y_mci_cv, gm_mci_oof, gm_mci_esik)
    gm_mci_te_m = ikili_metrik_hesapla(y_mci_te, gm_mci_te, gm_mci_esik)

    sup_mci_oof = 0.65 * gm_mci_oof + 0.35 * d6_oof
    sup_mci_te = 0.65 * gm_mci_te + 0.35 * d6_te
    sup_mci_esik = val_esik_bul(y_mci_cv, sup_mci_oof)
    sup_mci_oof_m = ikili_metrik_hesapla(y_mci_cv, sup_mci_oof, sup_mci_esik)
    sup_mci_te_m = ikili_metrik_hesapla(y_mci_te, sup_mci_te, sup_mci_esik)

    # GM+Kovaryat 3-Model Toplulugu (3-Sinif) & Yalniz-MR Super Topluluk
    gm_uc_oof = (b1["uc"]["oof_p"] + b2["uc"]["oof_p"] + b3["uc"]["oof_p"]) / 3.0
    gm_uc_te = (b1["uc"]["te_p"] + b2["uc"]["te_p"] + b3["uc"]["te_p"]) / 3.0
    gm_uc_oof_m, gm_uc_te_m = dengeli_metrik_hesapla(y_uc_cv, gm_uc_oof), dengeli_metrik_hesapla(y_uc_te, gm_uc_te)

    sup_uc_oof = 0.6 * gm_uc_oof + 0.4 * d5_oof
    sup_uc_te = 0.6 * gm_uc_te + 0.4 * d5_te
    sup_uc_oof_m, sup_uc_te_m = dengeli_metrik_hesapla(y_uc_cv, sup_uc_oof), dengeli_metrik_hesapla(y_uc_te, sup_uc_te)

    # Tablolar
    scn_df_tab = pd.DataFrame([
        {"Yontem": "VBM_GM_Artik_SVM", "OOF_AUC": round(b1["scn_m"]["auc"], 4), "OOF_BAcc": round(b1["scn_m"]["bacc"], 4), "OOF_F1": round(b1["scn_m"]["f1"], 4)},
        {"Yontem": "GMResAtt3D_CNN", "OOF_AUC": round(b2["scn_m"]["auc"], 4), "OOF_BAcc": round(b2["scn_m"]["bacc"], 4), "OOF_F1": round(b2["scn_m"]["f1"], 4)},
        {"Yontem": "MIL_3Kanal_ResNet50", "OOF_AUC": round(b3["scn_m"]["auc"], 4), "OOF_BAcc": round(b3["scn_m"]["bacc"], 4), "OOF_F1": round(b3["scn_m"]["f1"], 4)},
    ])

    mci_rows = []
    for ad, om, tm in [
        ("VBM_GM_Artik_SVM_ZeroShot", b1["zs"]["oof_m"], b1["zs"]["te_m"]),
        ("VBM_GM_Artik_SVM_Dogrudan", b1["dir"]["oof_m"], b1["dir"]["te_m"]),
        ("VBM_GM_Artik_SVM_Harman", b1["har"]["oof_m"], b1["har"]["te_m"]),
        ("GMResAtt3D_ZeroShot", b2["zs"]["oof_m"], b2["zs"]["te_m"]),
        ("GMResAtt3D_Transfer", b2["tr"]["oof_m"], b2["tr"]["te_m"]),
        ("MIL_3Kanal_ZeroShot", b3["zs"]["oof_m"], b3["zs"]["te_m"]),
        ("MIL_3Kanal_Transfer", b3["tr"]["oof_m"], b3["tr"]["te_m"]),
        ("GM_Kovaryat_3Model_Topluluk", gm_mci_oof_m, gm_mci_te_m),
        ("Yalniz_MR_Super_Topluluk_GM_plus_T1", sup_mci_oof_m, sup_mci_te_m),
    ]:
        mci_rows.append({
            "Yontem": ad, "OOF_AUC": round(om["auc"], 4), "OOF_BAcc": round(om["bacc"], 4),
            "Test_AUC": round(tm["auc"], 4), "Test_BAcc": round(tm["bacc"], 4), "Test_F1": round(tm["f1"], 4),
            "Test_Sens_pMCI": round(tm["sens"], 4), "Test_Spec_sMCI": round(tm["spec"], 4),
        })
    mci_df_tab = pd.DataFrame(mci_rows)

    uc_rows = []
    for ad, om, tm in [
        ("VBM_GM_Artik_SVM", b1["uc"]["oof_m"], b1["uc"]["te_m"]),
        ("GMResAtt3D_CNN", b2["uc"]["oof_m"], b2["uc"]["te_m"]),
        ("MIL_3Kanal_ResNet50", b3["uc"]["oof_m"], b3["uc"]["te_m"]),
        ("GM_Kovaryat_3Model_Topluluk", gm_uc_oof_m, gm_uc_te_m),
        ("Yalniz_MR_Super_Topluluk_GM_plus_T1", sup_uc_oof_m, sup_uc_te_m),
    ]:
        uc_rows.append({
            "Yontem": ad, "OOF_BF1": round(om["bf1"], 4), "OOF_AUC": round(om["auc"], 4),
            "Test_F1": round(tm["f1"], 4), "Test_BAcc": round(tm["bacc"], 4), "Test_AUC": round(tm["auc"], 4),
        })
    uc_df_tab = pd.DataFrame(uc_rows)

    # Grafikler
    fig, ax = plt.subplots(figsize=(7.2, 5.8))
    for ad, p_te in [
        ("Deney 6 Ham-T1 3-Omurga", d6_te),
        ("VBM GM+Kovaryat SVM Harman", b1["har"]["te_p"]),
        ("3B GMResAtt3D Transfer", b2["tr"]["te_p"]),
        ("MIL 3-Kanal Transfer", b3["tr"]["te_p"]),
        ("Yalniz-MR Super Topluluk", sup_mci_te),
    ]:
        fpr, tpr, _ = roc_curve(y_mci_te, p_te)
        ax.plot(fpr, tpr, lw=1.8, label=f"{ad} (AUC={roc_auc_score(y_mci_te, p_te):.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax.set_xlabel("1 - Specificity")
    ax.set_ylabel("Sensitivity")
    ax.set_title("Deney 8 (Yalniz-MR): sMCI vs pMCI Test ROC (N=40)")
    ax.legend(fontsize=8, loc="lower right")
    plt.tight_layout()
    plt.savefig(cikti_kok / "grafikler" / "deney8_smci_pmci_roc.png", dpi=135)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    sns.heatmap(np.array(sup_uc_te_m["cm"]), annot=True, fmt="d", cmap="Blues", xticklabels=["CN", "MCI", "AD"], yticklabels=["CN", "MCI", "AD"], ax=ax)
    ax.set_title(f"Deney 8 Yalniz-MR Super Topluluk CM (F1={sup_uc_te_m['f1']:.3f}, AUC={sup_uc_te_m['auc']:.3f})")
    ax.set_xlabel("Tahmin")
    ax.set_ylabel("Gercek")
    plt.tight_layout()
    plt.savefig(cikti_kok / "grafikler" / "deney8_3sinif_cm.png", dpi=135)
    plt.close(fig)

    # Kayit
    scn_df_tab.to_csv(cikti_kok / "karsilastirma_tablosu_deney8_scn_cad.csv", index=False, encoding="utf-8")
    mci_df_tab.to_csv(cikti_kok / "karsilastirma_tablosu_deney8_smci_pmci.csv", index=False, encoding="utf-8")
    uc_df_tab.to_csv(cikti_kok / "karsilastirma_tablosu_deney8_3sinif.csv", index=False, encoding="utf-8")
    (cikti_kok / "kayitlar" / "deney8_tum_sonuclar.json").write_text(
        json.dumps({"scn_cad": scn_df_tab.to_dict("records"), "smci_pmci": mci_df_tab.to_dict("records"), "uc_sinif": uc_df_tab.to_dict("records")}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    def _md_tab(d: pd.DataFrame) -> list[str]:
        cols = list(d.columns)
        return ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"] + [
            "| " + " | ".join(str(r[c]) for c in cols) + " |" for _, r in d.iterrows()
        ]

    # PROTOKOL K2: baslik satiri test skoruna gore degil, capraz dogrulama (OOF) skoruna gore secilir.
    en_iyi_mci = mci_df_tab.sort_values(["OOF_AUC", "OOF_BAcc"], ascending=False).iloc[0]
    en_iyi_3s = uc_df_tab.sort_values(["OOF_BF1", "OOF_AUC"], ascending=False).iloc[0]
    md = [
        "# Deney 8 — Yalnız-MR Gri Madde (GM) Segmentasyonu ve Kovaryat Artık Raporu",
        "",
        f"- **Tarih / Commit:** `{yapilandirma['tarih']}` | `{yapilandirma['git_commit']}` | `{gpu_ad}`",
        "- **Ön İşleme:** Sızıntısız CV-CN TPM + GPU Bayesyen GMM-MRF (`GM`, `CSF`) + Kat-içi P08 CN Kovaryat Artığı (`Yaş, Cinsiyet, TIV, Tarayıcı`).",
        "- **Karşılaştırma Bazları (Yalnız-MR Ham T1):** Deney 5 (3-sınıf `Test F1=0.5123`, `AUC=0.7061`), Deney 6 (`sMCI/pMCI OOF AUC=0.6795`, `Test AUC=0.6650`).",
        "",
        "## 1. `sCN` vs `cAD` (5-Kat CV, N=287)",
        "",
        *_md_tab(scn_df_tab),
        "",
        "## 2. `sMCI` vs `pMCI` (242 CV / 40 Kilitli Test)",
        "",
        *_md_tab(mci_df_tab),
        "",
        "## 3. `CN / MCI / AD` 3-Sınıflı (624 CV / 90 Kilitli Test)",
        "",
        *_md_tab(uc_df_tab),
    ]
    rapor_yol = cikti_kok / "SONUC_RAPORU_deney8_gm_kovaryat.md"
    rapor_yol.write_text("\n".join(md) + "\n", encoding="utf-8")
    deney_indeksine_ekle(cikti_kok, en_iyi_mci, en_iyi_3s)
    print(f"\n[TAMAMLANDI] Deney 8 Rapor -> {rapor_yol}", flush=True)


if __name__ == "__main__":
    main()
