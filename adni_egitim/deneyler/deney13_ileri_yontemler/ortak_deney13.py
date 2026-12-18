# -*- coding: utf-8 -*-
"""
ortak_deney13.py — Deney 13 tum alt-deneyleri icin ortak bolme yukleyici ve etiket yardimcisi.
Kalan ADNI verileri indikten sonra sadece --bolme-dizini / --cache-diffeo parametreleri
guncellenerek tum Deney 13 betikleri yeni tam veriyle (2712) yeniden calistirilabilir.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

KOK = Path(__file__).resolve().parents[3]
ADNI_ROOT = Path(r"c:\Users\ahmet\Desktop\ADNI_Dataset")
VARSAYILAN_T1_714 = ADNI_ROOT / "cache_714_mni_v4"
VARSAYILAN_GM_714 = ADNI_ROOT / "cache_714_gm_v6"
VARSAYILAN_T1_3T = ADNI_ROOT / "cache_3t_mni_v4"
VARSAYILAN_GM_3T = ADNI_ROOT / "cache_3t_gm_v6"
VARSAYILAN_DIFFEO = ADNI_ROOT / "cache_diffeo_jac_v1"
VARSAYILAN_PRETRAINED = ADNI_ROOT / "pretrained"
VARSAYILAN_CIKTI = KOK / "adni_egitim" / "cikti" / "deney13_ileri_yontemler"

BOLME_DOSYALARI = {
    "uc_sinif": "bolme_tam_3sinif_5kat.csv",
    "smci_pmci": "bolme_tam_smci_pmci_5kat.csv",
    "scn_cad": "bolme_tam_scn_cad_5kat.csv",
}

ETIKET_HARITALARI = {
    "uc_sinif": {"CN": 0, "MCI": 1, "AD": 2},
    "smci_pmci": {"sMCI": 0, "pMCI": 1},
    "scn_cad": {"sCN": 0, "cAD": 1},
}


def bolme_yukle(gorev: str, bolme_dizini: Path = VARSAYILAN_T1_3T) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, int]:
    """
    Goreve ait (cv_df, test_df, y_cv, y_te, n_sinif) dondurur.
    scn_cad icin test_df bos olabilir (len == 0).
    """
    yol = bolme_dizini / BOLME_DOSYALARI[gorev]
    df = pd.read_csv(yol)
    harita = ETIKET_HARITALARI[gorev]
    n_sinif = len(harita)

    cv_df = df[df["bolum"] == "cv"].reset_index(drop=True)
    test_df = df[df["bolum"] == "test"].reset_index(drop=True)

    y_cv = cv_df["label"].map(harita).to_numpy(dtype=np.int64)
    y_te = test_df["label"].map(harita).to_numpy(dtype=np.int64) if len(test_df) > 0 else np.zeros(0, dtype=np.int64)
    return cv_df, test_df, y_cv, y_te, n_sinif


def t1_gm_csf_yukle(sid: str, t1_714: Path = VARSAYILAN_T1_714, gm_714: Path = VARSAYILAN_GM_714,
                    t1_3t: Path = VARSAYILAN_T1_3T, gm_3t: Path = VARSAYILAN_GM_3T) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bir subject_id icin (t1_mni, gm, csf) float32 (96,112,96) dizilerini yukler."""
    p_npz = gm_714 / f"{sid}_gm_csf.npz"
    if p_npz.exists():
        p_t1 = t1_714 / f"{sid}.npy"
    else:
        p_npz = gm_3t / f"{sid}_gm_csf.npz"
        p_t1 = t1_3t / f"{sid}.npy"
    t1 = np.load(p_t1).astype(np.float32)
    d = np.load(p_npz)
    gm = d["gm"].astype(np.float32)
    csf = d["csf"].astype(np.float32)
    return t1, gm, csf


def ram_3ch_yukle(sids: list[str], boyut: tuple[int, int, int] = (64, 72, 64),
                  t1_714: Path = VARSAYILAN_T1_714, gm_714: Path = VARSAYILAN_GM_714,
                  t1_3t: Path = VARSAYILAN_T1_3T, gm_3t: Path = VARSAYILAN_GM_3T) -> np.ndarray:
    """
    Tum denekleri tek seferde RAM'e float16 (N, 3, D, H, W) [GM, CSF, T1_MNI] olarak yukler.
    Egitim sirasinda disk I/O ve zlib acma maliyetini sifira indirir (~10x hizlanma).
    """
    import torch
    import torch.nn.functional as F

    D, H, W = boyut
    arr = np.empty((len(sids), 3, D, H, W), dtype=np.float16)
    for i, sid in enumerate(sids):
        t1_a, gm_a, csf_a = t1_gm_csf_yukle(str(sid), t1_714, gm_714, t1_3t, gm_3t)
        vol = np.stack(
            [
                np.clip(gm_a, 0.0, 1.0),
                np.clip(csf_a, 0.0, 1.0),
                np.clip(t1_a, -2.5, 3.5) / 3.0,
            ],
            axis=0,
        )
        t = torch.from_numpy(vol).unsqueeze(0)
        t_ds = F.interpolate(t, size=boyut, mode="trilinear", align_corners=False).squeeze(0)
        arr[i] = t_ds.numpy().astype(np.float16)
    return arr


def olasilik_satir_metrik(gorev: str, model_adi: str, y_cv: np.ndarray, p_oof: np.ndarray,
                          y_te: np.ndarray, p_te: np.ndarray | None, n_sinif: int) -> dict:
    """Hem 3-sinif hem ikili gorevler icin tek standart OOF + Test metrik sozlugu."""
    from adni_egitim.deneyler.deney5_714denek_mni_v4.egit_v4_mni import (
        dengeli_metrik_hesapla,
        oof_carpan_ara_bf1,
    )
    from adni_egitim.deneyler.deney6_smci_pmci_mni_v4.egit_v5_longitudinal import (
        ikili_metrik_hesapla,
        val_esik_bul,
    )

    has_test = p_te is not None and len(y_te) > 0
    if n_sinif == 3:
        w = oof_carpan_ara_bf1(y_cv, p_oof)
        p_oof_w = p_oof * w[None, :]
        p_oof_w = p_oof_w / np.maximum(p_oof_w.sum(axis=1, keepdims=True), 1e-8)
        m_oof = dengeli_metrik_hesapla(y_cv, p_oof_w)
        if has_test:
            p_te_w = p_te * w[None, :]
            p_te_w = p_te_w / np.maximum(p_te_w.sum(axis=1, keepdims=True), 1e-8)
            m_te = dengeli_metrik_hesapla(y_te, p_te_w)
        else:
            m_te = None
        return {
            "gorev": gorev,
            "model": model_adi,
            "oof_f1": round(float(m_oof["bf1"]), 4),
            "oof_auc": round(float(m_oof["auc"]), 4),
            "oof_bacc": round(float(m_oof["bacc"]), 4),
            "test_f1": round(float(m_te["f1"]), 4) if m_te else np.nan,
            "test_auc": round(float(m_te["auc"]), 4) if m_te else np.nan,
            "test_bacc": round(float(m_te["bacc"]), 4) if m_te else np.nan,
        }
    esik = val_esik_bul(y_cv, p_oof[:, 1])
    m_oof = ikili_metrik_hesapla(y_cv, p_oof[:, 1], esik)
    m_te = ikili_metrik_hesapla(y_te, p_te[:, 1], esik) if has_test else None
    return {
        "gorev": gorev,
        "model": model_adi,
        "oof_f1": round(float(m_oof["f1"]), 4),
        "oof_auc": round(float(m_oof["auc"]), 4),
        "oof_bacc": round(float(m_oof["bacc"]), 4),
        "test_f1": round(float(m_te["f1"]), 4) if m_te else np.nan,
        "test_auc": round(float(m_te["auc"]), 4) if m_te else np.nan,
        "test_bacc": round(float(m_te["bacc"]), 4) if m_te else np.nan,
    }
