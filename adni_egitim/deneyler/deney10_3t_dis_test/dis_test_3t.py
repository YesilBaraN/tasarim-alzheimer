# -*- coding: utf-8 -*-
"""
dis_test_3t.py — Deney 10: Bagimsiz ADNI 3.0T Sifir-Atis Dis Testi.
Deney 8'de (1.5T, N=714) egitilmis Yalniz-MR (GM+Kovaryat) modellerini
HIC YENIDEN EGITMEDEN bagimsiz 3.0T (N>=1448 CN/MCI/AD, N>=347 sMCI/pMCI)
kumesi uzerinde iki protokolle degerlendirir:
  - Protokol A (Kati Sifir-Atis / Strict Zero-Shot): 1.5T CN kovaryat & kanal istatistikleri aynen uygulanir.
  - Protokol B (Etiketsiz Alan-Uyumlu / Unsupervised Domain-Aligned): Etiket kullanmadan 3.0T kanal
    ve ozellik dagilimi 1.5T egitim ort/ss'ine hizalanir (tarayici/alan kaymasi olcumu).
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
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
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import torch
from torch.utils.data import DataLoader, TensorDataset

for _akis in (sys.stdout, sys.stderr):
    try:
        _akis.reconfigure(errors="replace")
    except Exception:
        pass

KOK = Path(__file__).resolve().parents[3]
if str(KOK) not in sys.path:
    sys.path.insert(0, str(KOK))

from adni_egitim.deneyler.deney5_714denek_mni_v4.egit_v4_mni import (  # noqa: E402
    ETIKET_HARITASI as ETIKET_3SINIF,
    dengeli_metrik_hesapla,
    oof_carpan_ara_bf1,
    tohum_sabitle,
)
from adni_egitim.deneyler.deney6_smci_pmci_mni_v4.egit_v5_longitudinal import (  # noqa: E402
    _git_commit_al,
    cikti_klasoru_dogrula,
    ikili_metrik_hesapla,
    val_esik_bul,
)
from adni_egitim.deneyler.deney8_gm_kovaryat_v6.egit_v7_gm_kovaryat import (  # noqa: E402
    DokuArtikMILModeli,
    GMResAtt3D,
    KovaryatArtikModeli,
    _eval_3d,
    _hacimden_10_kesit,
    _roi_36_cikar,
)
from adni_egitim.ortak.modeller_v4 import birlesik_olasilik  # noqa: E402

ADNI_ROOT = Path(r"c:\Users\ahmet\Desktop\ADNI_Dataset")
VARSAYILAN_T1_714 = ADNI_ROOT / "cache_714_mni_v4"
VARSAYILAN_GM_714 = ADNI_ROOT / "cache_714_gm_v6"
VARSAYILAN_T1_3T = ADNI_ROOT / "cache_3t_mni_v4"
VARSAYILAN_GM_3T = ADNI_ROOT / "cache_3t_gm_v6"
VARSAYILAN_D8_AGIRLIK = KOK / "adni_egitim" / "cikti" / "deney8_gm_kovaryat_v6" / "agirliklar"
VARSAYILAN_D8_KAYIT = KOK / "adni_egitim" / "cikti" / "deney8_gm_kovaryat_v6" / "kayitlar"
VARSAYILAN_CIKTI = KOK / "adni_egitim" / "cikti" / "deney10_3t_dis_test"

_HAFIF_CACHE: dict[str, dict] = {}


def _uretici_grubu(vendor: str) -> str:
    v = str(vendor).upper()
    if "GE" in v:
        return "GE"
    if "SIEMENS" in v:
        return "SIEMENS"
    if "PHILIPS" in v:
        return "PHILIPS"
    return "OTHER"


def _dosya_yollari_bul(sid: str, t1_714: Path, gm_714: Path, t1_3t: Path, gm_3t: Path) -> tuple[Path, Path]:
    if (t1_714 / f"{sid}.npy").exists() and (gm_714 / f"{sid}_gm_csf.npz").exists():
        return t1_714 / f"{sid}.npy", gm_714 / f"{sid}_gm_csf.npz"
    if (t1_3t / f"{sid}.npy").exists() and (gm_3t / f"{sid}_gm_csf.npz").exists():
        return t1_3t / f"{sid}.npy", gm_3t / f"{sid}_gm_csf.npz"
    raise FileNotFoundError(f"Cache bulunamadi: {sid}")


def hafif_yukle(sid: str, t1_714: Path, gm_714: Path, t1_3t: Path, gm_3t: Path) -> dict:
    """Tam 3D hacimleri RAM'de tutmadan sadece vol_ds (2,48,56,48), roi36 ve tiv_proxy yukler."""
    v = _HAFIF_CACHE.get(sid)
    if v is not None:
        return v
    _, gm_yol = _dosya_yollari_bul(sid, t1_714, gm_714, t1_3t, gm_3t)
    g = np.load(gm_yol)
    gm_f = g["gm"].astype(np.float32)
    csf_f = g["csf"].astype(np.float32)
    tiv_proxy = float(g["tiv_proxy"])
    gm_ds = gm_f.reshape(48, 2, 56, 2, 48, 2).mean(axis=(1, 3, 5)).astype(np.float16)
    csf_ds = csf_f.reshape(48, 2, 56, 2, 48, 2).mean(axis=(1, 3, 5)).astype(np.float16)
    roi36 = _roi_36_cikar(gm_f, csf_f)
    veri = {"vol_ds": np.stack([gm_ds, csf_ds], axis=0), "roi36": roi36, "tiv_proxy": tiv_proxy}
    _HAFIF_CACHE[sid] = veri
    return veri


def _topla_ds(df_in: pd.DataFrame, t1_714: Path, gm_714: Path, t1_3t: Path, gm_3t: Path):
    vols = np.stack([hafif_yukle(str(s), t1_714, gm_714, t1_3t, gm_3t)["vol_ds"].astype(np.float32) for s in df_in["Subject ID"]], axis=0)
    rois = np.stack([hafif_yukle(str(s), t1_714, gm_714, t1_3t, gm_3t)["roi36"] for s in df_in["Subject ID"]], axis=0)
    tivs = np.array([hafif_yukle(str(s), t1_714, gm_714, t1_3t, gm_3t)["tiv_proxy"] for s in df_in["Subject ID"]], dtype=np.float32)
    return vols, rois, tivs


def _t1_10kesit_tek_kanal(
    df_in: pd.DataFrame, t1_714: Path, gm_714: Path, t1_3t: Path, gm_3t: Path
) -> torch.Tensor:
    """Her denek icin T1 10-kesitini (N, 10, 160, 160) float16 olarak yalnizca 1 kez cikarir."""
    parcalar = []
    for sid in df_in["Subject ID"].astype(str):
        t1_yol, _ = _dosya_yollari_bul(sid, t1_714, gm_714, t1_3t, gm_3t)
        t1 = torch.from_numpy(np.load(t1_yol).astype(np.float32))[None, None]  # (1, 1, 96, 112, 96)
        _, _, d, h, w = t1.shape
        sl = []
        for r in [0.38, 0.45, 0.52, 0.59]:
            y = round(r * (h - 1))
            sl.append(torch.nn.functional.interpolate(t1[:, :, 14:78, y, 12:84], size=(160, 160), mode="bilinear", align_corners=False))
        for r in [0.32, 0.45, 0.58]:
            z = round(r * (d - 1))
            sl.append(torch.nn.functional.interpolate(t1[:, :, z, :, :], size=(160, 160), mode="bilinear", align_corners=False))
        for r in [0.32, 0.50, 0.68]:
            xi = round(r * (w - 1))
            sl.append(torch.nn.functional.interpolate(t1[:, :, :, :, xi], size=(160, 160), mode="bilinear", align_corners=False))
        parcalar.append(torch.cat(sl, dim=1)[0].to(torch.float16))  # (10, 160, 160)
    return torch.stack(parcalar, dim=0)


def _vol_ds_kanal_10kesit(arr_ds: np.ndarray, chunk: int = 128) -> torch.Tensor:
    """(N, 48, 56, 48) tek kanali batch halinde (N, 10, 160, 160) float16 kesitlere cevirir."""
    out = []
    for bas in range(0, len(arr_ds), chunk):
        bit = min(bas + chunk, len(arr_ds))
        t_up = torch.nn.functional.interpolate(
            torch.from_numpy(arr_ds[bas:bit].astype(np.float32)).unsqueeze(1),
            size=(96, 112, 96), mode="trilinear", align_corners=False,
        )  # (B, 1, 96, 112, 96)
        _, _, d, h, w = t_up.shape
        sl = []
        for r in [0.38, 0.45, 0.52, 0.59]:
            y = round(r * (h - 1))
            sl.append(torch.nn.functional.interpolate(t_up[:, :, 14:78, y, 12:84], size=(160, 160), mode="bilinear", align_corners=False))
        for r in [0.32, 0.45, 0.58]:
            z = round(r * (d - 1))
            sl.append(torch.nn.functional.interpolate(t_up[:, :, z, :, :], size=(160, 160), mode="bilinear", align_corners=False))
        for r in [0.32, 0.50, 0.68]:
            xi = round(r * (w - 1))
            sl.append(torch.nn.functional.interpolate(t_up[:, :, :, :, xi], size=(160, 160), mode="bilinear", align_corners=False))
        out.append(torch.cat(sl, dim=1).to(torch.float16))
    return torch.cat(out, dim=0)


def _mil_10kesit_hizli(
    df_in: pd.DataFrame,
    vol_ds: np.ndarray,
    tivs: np.ndarray,
    t1_10: torch.Tensor,
    km_g: KovaryatArtikModeli,
    km_c: KovaryatArtikModeli,
    stats: tuple[float, float, float, float],
    alan_uyumlu: bool = False,
) -> torch.Tensor:
    g_res = _km_transform_f32(km_g, vol_ds[:, 0].reshape(len(df_in), -1), df_in, tivs).reshape(len(df_in), 48, 56, 48)
    c_res = _km_transform_f32(km_c, vol_ds[:, 1].reshape(len(df_in), -1), df_in, tivs).reshape(len(df_in), 48, 56, 48)
    if alan_uyumlu:
        gm_n = (g_res - g_res.mean()) / max(float(g_res.std()), 1e-4)
        csf_n = (c_res - c_res.mean()) / max(float(c_res.std()), 1e-4)
    else:
        g_m, g_s, c_m, c_s = stats
        gm_n = (g_res - g_m) / g_s
        csf_n = (c_res - c_m) / c_s
    g10 = _vol_ds_kanal_10kesit(gm_n)
    c10 = _vol_ds_kanal_10kesit(csf_n)
    return torch.stack([g10, c10, t1_10], dim=2)  # (N, 10, 3, 160, 160) float16


def _mil_10kesit_hazirla(
    df_in: pd.DataFrame,
    km_g: KovaryatArtikModeli,
    km_c: KovaryatArtikModeli,
    stats: tuple[float, float, float, float],
    t1_714: Path,
    gm_714: Path,
    t1_3t: Path,
    gm_3t: Path,
    alan_uyumlu_stats: tuple[float, float, float, float] | None = None,
) -> torch.Tensor:
    """
    Diskten tek geciste 10 kesit (N, 10, 3, 160, 160) float16 cikarir.
    alan_uyumlu_stats verilirse (3T etiketsiz z-match icin) 3T kovaryat artigi
    once 3T dagilimina normalize edilip 1.5T istatistiklerine eslenmez; dogrudan
    3T dagilimi N(0, 1) olceklenir (cunku 1.5T de (x - g_m)/g_s ile N(0, 1)'e gider).
    """
    _, _, tivs = _topla_ds(df_in, t1_714, gm_714, t1_3t, gm_3t)
    g_m, g_s, c_m, c_s = stats
    parcalar = []
    for i, sid in enumerate(df_in["Subject ID"].astype(str)):
        t1_yol, gm_yol = _dosya_yollari_bul(sid, t1_714, gm_714, t1_3t, gm_3t)
        t1 = np.load(t1_yol).astype(np.float32)
        g = np.load(gm_yol)
        gm_f = g["gm"].astype(np.float32)
        csf_f = g["csf"].astype(np.float32)
        gm_ds = gm_f.reshape(48, 2, 56, 2, 48, 2).mean(axis=(1, 3, 5))
        csf_ds = csf_f.reshape(48, 2, 56, 2, 48, 2).mean(axis=(1, 3, 5))
        satir_df = df_in.iloc[[i]]
        tiv_i = np.array([tivs[i]], dtype=np.float32)

        gm_r = km_g.transform(gm_ds.reshape(1, -1), satir_df, tiv_i).reshape(1, 1, 48, 56, 48)
        csf_r = km_c.transform(csf_ds.reshape(1, -1), satir_df, tiv_i).reshape(1, 1, 48, 56, 48)
        gm_up = torch.nn.functional.interpolate(torch.from_numpy(gm_r), size=(96, 112, 96), mode="trilinear", align_corners=False)[0, 0].numpy()
        csf_up = torch.nn.functional.interpolate(torch.from_numpy(csf_r), size=(96, 112, 96), mode="trilinear", align_corners=False)[0, 0].numpy()

        if alan_uyumlu_stats is not None:
            ag_m, ag_s, ac_m, ac_s = alan_uyumlu_stats
            gm_n = (gm_up - ag_m) / ag_s
            csf_n = (csf_up - ac_m) / ac_s
        else:
            gm_n = (gm_up - g_m) / g_s
            csf_n = (csf_up - c_m) / c_s
        vol3 = torch.from_numpy(np.stack([gm_n, csf_n, t1], axis=0))[None]
        parcalar.append(_hacimden_10_kesit(vol3)[0])
    return torch.stack(parcalar, dim=0)


def _eval_3d_tensor(model: torch.nn.Module, x_t: torch.Tensor, y_np: np.ndarray, cihaz: torch.device, uc_sinif: bool, batch: int = 24) -> np.ndarray:
    dl = DataLoader(TensorDataset(x_t, torch.from_numpy(y_np.astype(np.int64))), batch_size=batch, shuffle=False)
    _, _, probs = _eval_3d(model, dl, cihaz, uc_sinif, kriter=None, tta=True)
    return probs


def _km_transform_f32(km: KovaryatArtikModeli, Y: np.ndarray, df: pd.DataFrame, tiv_arr: np.ndarray, chunk: int = 256) -> np.ndarray:
    """KovaryatArtikModeli.transform icin bellek-dostu float32 parcali hesaplama (1.44 GiB float64 pikini onler)."""
    assert km.B is not None
    Z = km.tasarim_matrisi(df, tiv_arr, fit_tiv=False).astype(np.float32)
    B = km.B.astype(np.float32)
    out = np.empty(Y.shape, dtype=np.float32)
    for bas in range(0, len(Y), chunk):
        bit = min(bas + chunk, len(Y))
        out[bas:bit] = Y[bas:bit].astype(np.float32) - Z[bas:bit] @ B
    return out


def _alan_uyumu_vol(te_v_res: np.ndarray, tr_mean: np.ndarray, tr_std: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Protokol A (strict): (te_v_res - tr_mean) / tr_std
    Protokol B (domain-aligned, etiketsiz): 3T'nin kendi ort/ss'i ile normalize et (N(0,1)).
    """
    strict = (te_v_res - tr_mean) / tr_std
    te_m = te_v_res.mean(axis=(0, 2, 3, 4), keepdims=True)
    te_s = np.maximum(te_v_res.std(axis=(0, 2, 3, 4), keepdims=True), 1e-4)
    aligned = (te_v_res - te_m) / te_s
    return strict, aligned


def main() -> None:
    p = argparse.ArgumentParser(description="Deney 10: Bagimsiz ADNI 3.0T Sifir-Atis Dis Testi")
    p.add_argument("--t1_714", default=str(VARSAYILAN_T1_714))
    p.add_argument("--gm_714", default=str(VARSAYILAN_GM_714))
    p.add_argument("--t1_3t", default=str(VARSAYILAN_T1_3T))
    p.add_argument("--gm_3t", default=str(VARSAYILAN_GM_3T))
    p.add_argument("--d8_agirlik", default=str(VARSAYILAN_D8_AGIRLIK))
    p.add_argument("--d8_kayit", default=str(VARSAYILAN_D8_KAYIT))
    p.add_argument("--cikti", default=str(VARSAYILAN_CIKTI))
    p.add_argument("--uzerine_yaz", action="store_true")
    p.add_argument("--tohum", type=int, default=2026)
    args = p.parse_args()

    t0 = time.time()
    cikti_kok = Path(args.cikti)
    # veri_envanter_ozeti.json ve qc gorselleri Adim 1'den burada olabilir; sadece tablo/rapor kontrolu yap
    if (cikti_kok / "SONUC_RAPORU_deney10_3t_dis_test.md").exists() and not args.uzerine_yaz:
        raise RuntimeError(f"Deney 10 raporu zaten mevcut: {cikti_kok} (--uzerine_yaz verilmedi)")
    (cikti_kok / "grafikler").mkdir(parents=True, exist_ok=True)
    (cikti_kok / "kayitlar").mkdir(parents=True, exist_ok=True)

    tohum_sabitle(args.tohum)
    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t1_714, gm_714 = Path(args.t1_714), Path(args.gm_714)
    t1_3t, gm_3t = Path(args.t1_3t), Path(args.gm_3t)
    d8_ag = Path(args.d8_agirlik)

    # 1.5T egitim bolmeleri & 3.0T bagimsiz dis test kumeleri
    uc_15_df = pd.read_csv(t1_714 / "bolme_714_5kat.csv", encoding="utf-8")
    mci_15_df = pd.read_csv(t1_714 / "bolme_smci_pmci_5kat.csv", encoding="utf-8")
    scn_15_df = pd.read_csv(t1_714 / "bolme_scn_cad_5kat.csv", encoding="utf-8")

    uc_3t_df = pd.read_csv(t1_3t / "manifest_3t_bagimsiz.csv", encoding="utf-8")
    mci_3t_df = pd.read_csv(t1_3t / "etiket_3t_smci_pmci.csv", encoding="utf-8")

    # 0 kesisim dogrulamasi
    assert len(set(uc_15_df["Subject ID"]) & set(uc_3t_df["Subject ID"])) == 0, "1.5T ve 3T kesisiyor!"

    y_3t_uc = uc_3t_df["label"].map(ETIKET_3SINIF).to_numpy()
    y_3t_mci = mci_3t_df["label"].map({"sMCI": 0, "pMCI": 1}).to_numpy()
    uc_3t_df = uc_3t_df.copy()
    uc_3t_df["vendor_grp"] = uc_3t_df["vendor"].map(_uretici_grubu)

    print(f"=== DENEY 10: 3.0T DIS TESTI (CN/MCI/AD N={len(uc_3t_df)}, sMCI/pMCI N={len(mci_3t_df)}) ===", flush=True)

    # ================= GOREV 1: 3-SINIFLI CN/MCI/AD =================
    cv_15_uc = pd.concat([uc_15_df[(uc_15_df["bolum"] == "cv") & (uc_15_df["val_kat"] == k)] for k in range(5)], axis=0).reset_index(drop=True)
    te_15_uc = uc_15_df[uc_15_df["bolum"] == "test"].copy().reset_index(drop=True)
    y_15_uc_te = te_15_uc["label"].map(ETIKET_3SINIF).to_numpy()

    v3t_all, r3t_all, t3t_all = _topla_ds(uc_3t_df, t1_714, gm_714, t1_3t, gm_3t)
    v15t_all, r15t_all, t15t_all = _topla_ds(te_15_uc, t1_714, gm_714, t1_3t, gm_3t)
    t1_10_3t_uc = _t1_10kesit_tek_kanal(uc_3t_df, t1_714, gm_714, t1_3t, gm_3t)

    vbm_uc_15te_l = []
    vbm_uc_strict_l, vbm_uc_align_l = [], []
    g3d_uc_strict_l, g3d_uc_align_l = [], []
    mil_uc_strict_l, mil_uc_align_l = [], []

    print("\n--- Gorev 1: 3-Sinifli CN / MCI / AD (5-Kat Topluluk Degerlendirmesi) ---", flush=True)
    for kat in range(5):
        tr_df = cv_15_uc[cv_15_uc["val_kat"] != kat].reset_index(drop=True)
        va_df = cv_15_uc[cv_15_uc["val_kat"] == kat].reset_index(drop=True)
        y_tr = tr_df["label"].map(ETIKET_3SINIF).to_numpy()
        y_va = va_df["label"].map(ETIKET_3SINIF).to_numpy()

        tr_v, tr_r, tr_t = _topla_ds(tr_df, t1_714, gm_714, t1_3t, gm_3t)
        va_v, va_r, va_t = _topla_ds(va_df, t1_714, gm_714, t1_3t, gm_3t)

        cn_mask = tr_df["label"].isin(["CN", "sCN"]).to_numpy()
        km_vol = KovaryatArtikModeli(lam=2.0)
        km_vol.fit(tr_v[cn_mask].reshape(int(cn_mask.sum()), -1), tr_df.loc[cn_mask].reset_index(drop=True), tr_t[cn_mask])
        km_roi = KovaryatArtikModeli(lam=2.0)
        km_roi.fit(tr_r[cn_mask], tr_df.loc[cn_mask].reset_index(drop=True), tr_t[cn_mask])

        tr_v_res = _km_transform_f32(km_vol, tr_v.reshape(len(tr_df), -1), tr_df, tr_t).reshape(tr_v.shape)
        va_v_res = _km_transform_f32(km_vol, va_v.reshape(len(va_df), -1), va_df, va_t).reshape(va_v.shape)
        t15_v_res = _km_transform_f32(km_vol, v15t_all.reshape(len(te_15_uc), -1), te_15_uc, t15t_all).reshape(v15t_all.shape)
        v3t_res = _km_transform_f32(km_vol, v3t_all.reshape(len(uc_3t_df), -1), uc_3t_df, t3t_all).reshape(v3t_all.shape)

        k_mean = tr_v_res.mean(axis=(0, 2, 3, 4), keepdims=True)
        k_std = np.maximum(tr_v_res.std(axis=(0, 2, 3, 4), keepdims=True), 1e-4)

        X_tr_v = (tr_v_res - k_mean) / k_std
        X_va_v = (va_v_res - k_mean) / k_std
        X_15t_v = (t15_v_res - k_mean) / k_std
        X_3t_strict, X_3t_align = _alan_uyumu_vol(v3t_res, k_mean, k_std)

        R_tr_res = km_roi.transform(tr_r, tr_df, tr_t)
        R_va_res = km_roi.transform(va_r, va_df, va_t)
        R_15t_res = km_roi.transform(r15t_all, te_15_uc, t15t_all)
        R_3t_res = km_roi.transform(r3t_all, uc_3t_df, t3t_all)
        R_3t_res_align = (R_3t_res - R_3t_res.mean(axis=0, keepdims=True)) / np.maximum(R_3t_res.std(axis=0, keepdims=True), 1e-4) * np.maximum(R_tr_res.std(axis=0, keepdims=True), 1e-4) + R_tr_res.mean(axis=0, keepdims=True)

        # 1) VBM-SVM + ROI
        mask_v = (np.abs(tr_v_res).mean(axis=0) > 0.012).ravel()
        pca = PCA(n_components=min(120, len(tr_df) - 1), random_state=args.tohum + kat)
        sc_v = StandardScaler()
        Z_tr = sc_v.fit_transform(pca.fit_transform(X_tr_v.reshape(len(tr_df), -1)[:, mask_v]))
        Z_va = sc_v.transform(pca.transform(X_va_v.reshape(len(va_df), -1)[:, mask_v]))
        Z_15t = sc_v.transform(pca.transform(X_15t_v.reshape(len(te_15_uc), -1)[:, mask_v]))
        Z_3t_s = sc_v.transform(pca.transform(X_3t_strict.reshape(len(uc_3t_df), -1)[:, mask_v]))
        Z_3t_a = sc_v.transform(pca.transform(X_3t_align.reshape(len(uc_3t_df), -1)[:, mask_v]))

        sc_r = StandardScaler()
        R_tr_s = sc_r.fit_transform(R_tr_res)
        R_va_s = sc_r.transform(R_va_res)
        R_15t_s = sc_r.transform(R_15t_res)
        R_3t_s = sc_r.transform(R_3t_res)
        R_3t_a = sc_r.transform(R_3t_res_align)

        svm = SVC(kernel="linear", C=0.03, probability=True, class_weight="balanced", random_state=args.tohum + kat)
        svm.fit(Z_tr, y_tr)
        lr = LogisticRegression(C=0.1, class_weight="balanced", max_iter=1500, random_state=args.tohum + kat)
        lr.fit(np.hstack([Z_tr, R_tr_s]), y_tr)
        lgb_m = lgb.LGBMClassifier(
            n_estimators=200, learning_rate=0.03, num_leaves=8, max_depth=3,
            min_child_samples=8, subsample=0.8, colsample_bytree=0.8, reg_lambda=3.0,
            class_weight="balanced", random_state=args.tohum + kat, verbose=-1,
        )
        lgb_m.fit(R_tr_s, y_tr, eval_set=[(R_va_s, y_va)], callbacks=[lgb.early_stopping(25, verbose=False)])

        p_va_vbm = 0.4 * svm.predict_proba(Z_va) + 0.35 * lr.predict_proba(np.hstack([Z_va, R_va_s])) + 0.25 * lgb_m.predict_proba(R_va_s)
        w_vbm = oof_carpan_ara_bf1(y_va, p_va_vbm)

        def _cal_vbm(Z_x, R_x):
            p = 0.4 * svm.predict_proba(Z_x) + 0.35 * lr.predict_proba(np.hstack([Z_x, R_x])) + 0.25 * lgb_m.predict_proba(R_x)
            p = p * w_vbm[None, :]
            return p / p.sum(axis=1, keepdims=True)

        vbm_uc_15te_l.append(_cal_vbm(Z_15t, R_15t_s))
        vbm_uc_strict_l.append(_cal_vbm(Z_3t_s, R_3t_s))
        vbm_uc_align_l.append(_cal_vbm(Z_3t_a, R_3t_a))

        # 2) GMResAtt3D
        m3d = GMResAtt3D(uc_sinif=True).to(cihaz)
        m3d.load_state_dict(torch.load(d8_ag / f"gm3d_3sinif_kat{kat}.pth", map_location=cihaz, weights_only=False)["model"])
        p_va_3d = _eval_3d_tensor(m3d, torch.from_numpy(X_va_v), y_va, cihaz, True)
        w_3d = oof_carpan_ara_bf1(y_va, p_va_3d)
        for dst, arr in [(g3d_uc_strict_l, X_3t_strict), (g3d_uc_align_l, X_3t_align)]:
            p_x = _eval_3d_tensor(m3d, torch.from_numpy(arr), y_3t_uc, cihaz, True) * w_3d[None, :]
            dst.append(p_x / p_x.sum(axis=1, keepdims=True))

        # 3) MIL 3-Kanal ResNet50
        cn_k = tr_df[tr_df["label"] == "CN"].reset_index(drop=True)
        cn_v, _, cn_t = _topla_ds(cn_k, t1_714, gm_714, t1_3t, gm_3t)
        km_g = KovaryatArtikModeli(lam=2.0)
        km_g.fit(cn_v[:, 0].reshape(len(cn_k), -1), cn_k, cn_t)
        km_c = KovaryatArtikModeli(lam=2.0)
        km_c.fit(cn_v[:, 1].reshape(len(cn_k), -1), cn_k, cn_t)
        g_res_cn = km_g.transform(cn_v[:, 0].reshape(len(cn_k), -1), cn_k, cn_t)
        c_res_cn = km_c.transform(cn_v[:, 1].reshape(len(cn_k), -1), cn_k, cn_t)
        stats_15 = (float(g_res_cn.mean()), max(float(g_res_cn.std()), 1e-4), float(c_res_cn.mean()), max(float(c_res_cn.std()), 1e-4))

        # 3T alan-uyumlu stats (etiketsiz) - artik _mil_10kesit_hizli icinde hesaplanacak
        del tr_v_res, va_v_res, t15_v_res, v3t_res, X_3t_strict, X_3t_align
        gc.collect()

        m_mil = DokuArtikMILModeli(uc_sinif=True, on_egitimli=False).to(cihaz)
        m_mil.load_state_dict(torch.load(d8_ag / f"mil3ch_3sinif_kat{kat}.pth", map_location=cihaz, weights_only=False)["model"])
        t1_10_va = _t1_10kesit_tek_kanal(va_df, t1_714, gm_714, t1_3t, gm_3t)
        x_va_mil = _mil_10kesit_hizli(va_df, va_v, va_t, t1_10_va, km_g, km_c, stats_15, alan_uyumlu=False)
        p_va_mil = _eval_3d_tensor(m_mil, x_va_mil, y_va, cihaz, True, batch=16)
        w_mil = oof_carpan_ara_bf1(y_va, p_va_mil)

        x_3t_mil_s = _mil_10kesit_hizli(uc_3t_df, v3t_all, t3t_all, t1_10_3t_uc, km_g, km_c, stats_15, alan_uyumlu=False)
        p_3t_mil_s = _eval_3d_tensor(m_mil, x_3t_mil_s, y_3t_uc, cihaz, True, batch=16) * w_mil[None, :]
        mil_uc_strict_l.append(p_3t_mil_s / p_3t_mil_s.sum(axis=1, keepdims=True))

        x_3t_mil_a = _mil_10kesit_hizli(uc_3t_df, v3t_all, t3t_all, t1_10_3t_uc, km_g, km_c, stats_15, alan_uyumlu=True)
        p_3t_mil_a = _eval_3d_tensor(m_mil, x_3t_mil_a, y_3t_uc, cihaz, True, batch=16) * w_mil[None, :]
        mil_uc_align_l.append(p_3t_mil_a / p_3t_mil_a.sum(axis=1, keepdims=True))
        del t1_10_va, x_va_mil, x_3t_mil_s, x_3t_mil_a
        gc.collect()
        print(f"  Kat {kat}/4 tamamlandi.", flush=True)

    del t1_10_3t_uc, v3t_all, r3t_all, t3t_all
    gc.collect()

    p_15_vbm = np.mean(vbm_uc_15te_l, axis=0)
    m_15_vbm_check = dengeli_metrik_hesapla(y_15_uc_te, p_15_vbm)
    print(f"  [Dogrulama 1.5T Kilitli Test VBM-SVM] F1={m_15_vbm_check['f1']:.4f} (Deney 8 referans=0.5002)", flush=True)

    p3t_vbm_s, p3t_vbm_a = np.mean(vbm_uc_strict_l, axis=0), np.mean(vbm_uc_align_l, axis=0)
    p3t_3d_s, p3t_3d_a = np.mean(g3d_uc_strict_l, axis=0), np.mean(g3d_uc_align_l, axis=0)
    p3t_mil_s, p3t_mil_a = np.mean(mil_uc_strict_l, axis=0), np.mean(mil_uc_align_l, axis=0)
    p3t_ens_s = (p3t_vbm_s + p3t_3d_s + p3t_mil_s) / 3.0
    p3t_ens_a = (p3t_vbm_a + p3t_3d_a + p3t_mil_a) / 3.0

    # Deney 8 1.5T ic test sonuclari (referans tablosundan)
    d8_uc_ref = pd.read_csv(KOK / "adni_egitim" / "cikti" / "deney8_gm_kovaryat_v6" / "karsilastirma_tablosu_deney8_3sinif.csv")
    ref_uc_map = {r["Yontem"]: r for _, r in d8_uc_ref.iterrows()}

    uc_rows = []
    for ad, ps, pa in [
        ("VBM_GM_Artik_SVM", p3t_vbm_s, p3t_vbm_a),
        ("GMResAtt3D_CNN", p3t_3d_s, p3t_3d_a),
        ("MIL_3Kanal_ResNet50", p3t_mil_s, p3t_mil_a),
        ("GM_Kovaryat_3Model_Topluluk", p3t_ens_s, p3t_ens_a),
    ]:
        ms = dengeli_metrik_hesapla(y_3t_uc, ps)
        ma = dengeli_metrik_hesapla(y_3t_uc, pa)
        r15 = ref_uc_map.get(ad, {})
        uc_rows.append({
            "Yontem": ad,
            "IcTest_15T_F1": round(float(r15.get("Test_F1", np.nan)), 4),
            "IcTest_15T_AUC": round(float(r15.get("Test_AUC", np.nan)), 4),
            "DisTest_3T_Strict_F1": round(ms["f1"], 4),
            "DisTest_3T_Strict_BAcc": round(ms["bacc"], 4),
            "DisTest_3T_Strict_AUC": round(ms["auc"], 4),
            "DisTest_3T_Aligned_F1": round(ma["f1"], 4),
            "DisTest_3T_Aligned_BAcc": round(ma["bacc"], 4),
            "DisTest_3T_Aligned_AUC": round(ma["auc"], 4),
        })
        print(f"  [3T 3-Sinif {ad}] Strict F1={ms['f1']:.4f} AUC={ms['auc']:.4f} | Aligned F1={ma['f1']:.4f} AUC={ma['auc']:.4f}", flush=True)

    uc_tab_df = pd.DataFrame(uc_rows)
    uc_tab_df.to_csv(cikti_kok / "karsilastirma_tablosu_deney10_3sinif.csv", index=False)

    # Uretici kirilimi (3T Topluluk Strict & Aligned)
    vend_rows = []
    for vg in ["SIEMENS", "PHILIPS", "GE"]:
        mask = (uc_3t_df["vendor_grp"] == vg).to_numpy()
        if int(mask.sum()) < 10:
            continue
        ys_v = y_3t_uc[mask]
        if len(np.unique(ys_v)) < 2:
            continue
        ms = dengeli_metrik_hesapla(ys_v, p3t_ens_s[mask])
        ma = dengeli_metrik_hesapla(ys_v, p3t_ens_a[mask])
        vend_rows.append({
            "Uretici": vg, "N": int(mask.sum()),
            "Strict_F1": round(ms["f1"], 4), "Strict_BAcc": round(ms["bacc"], 4), "Strict_AUC": round(ms["auc"], 4),
            "Aligned_F1": round(ma["f1"], 4), "Aligned_BAcc": round(ma["bacc"], 4), "Aligned_AUC": round(ma["auc"], 4),
        })
    pd.DataFrame(vend_rows).to_csv(cikti_kok / "uretici_kirilim_3t.csv", index=False)

    # ================= GOREV 2: sMCI vs pMCI =================
    print("\n--- Gorev 2: sMCI vs pMCI Bagimsiz 3.0T Dis Testi ---", flush=True)
    scn_only_15 = scn_15_df[scn_15_df["label"] == "sCN"].copy().reset_index(drop=True)
    cv_15_mci = pd.concat([mci_15_df[(mci_15_df["bolum"] == "cv") & (mci_15_df["val_kat"] == k)] for k in range(5)], axis=0).reset_index(drop=True)
    y_15_mci_cv = cv_15_mci["label"].map({"sMCI": 0, "pMCI": 1}).to_numpy()

    vm3_all, rm3_all, tm3_all = _topla_ds(mci_3t_df, t1_714, gm_714, t1_3t, gm_3t)
    vm15_all, rm15_all, tm15_all = _topla_ds(cv_15_mci, t1_714, gm_714, t1_3t, gm_3t)
    t1_10_m3 = _t1_10kesit_tek_kanal(mci_3t_df, t1_714, gm_714, t1_3t, gm_3t)
    t1_10_m15 = _t1_10kesit_tek_kanal(cv_15_mci, t1_714, gm_714, t1_3t, gm_3t)

    vbm_zs_oof_l, vbm_dir_oof_l = [], []
    g3d_zs_oof_l, g3d_tr_oof_l = [], []
    mil_zs_oof_l, mil_tr_oof_l = [], []

    vbm_zs_s_l, vbm_zs_a_l = [], []
    vbm_dir_s_l, vbm_dir_a_l = [], []
    g3d_zs_s_l, g3d_zs_a_l = [], []
    g3d_tr_s_l, g3d_tr_a_l = [], []
    mil_zs_s_l, mil_zs_a_l = [], []
    mil_tr_s_l, mil_tr_a_l = [], []

    # sCN referansli hazirlik (Direct & Transfer icin)
    scn_v, scn_r, scn_t = _topla_ds(scn_only_15, t1_714, gm_714, t1_3t, gm_3t)
    km_vol_scn = KovaryatArtikModeli(lam=2.0)
    km_vol_scn.fit(scn_v.reshape(len(scn_only_15), -1), scn_only_15, scn_t)
    km_roi_scn = KovaryatArtikModeli(lam=2.0)
    km_roi_scn.fit(scn_r, scn_only_15, scn_t)
    km_g_scn = KovaryatArtikModeli(lam=2.0)
    km_g_scn.fit(scn_v[:, 0].reshape(len(scn_only_15), -1), scn_only_15, scn_t)
    km_c_scn = KovaryatArtikModeli(lam=2.0)
    km_c_scn.fit(scn_v[:, 1].reshape(len(scn_only_15), -1), scn_only_15, scn_t)
    g_r_s = km_g_scn.transform(scn_v[:, 0].reshape(len(scn_only_15), -1), scn_only_15, scn_t)
    c_r_s = km_c_scn.transform(scn_v[:, 1].reshape(len(scn_only_15), -1), scn_only_15, scn_t)
    stats_scn_15 = (float(g_r_s.mean()), max(float(g_r_s.std()), 1e-4), float(c_r_s.mean()), max(float(c_r_s.std()), 1e-4))
    g_r_m3 = km_g_scn.transform(vm3_all[:, 0].reshape(len(mci_3t_df), -1), mci_3t_df, tm3_all)
    c_r_m3 = km_c_scn.transform(vm3_all[:, 1].reshape(len(mci_3t_df), -1), mci_3t_df, tm3_all)
    stats_m3_scn = (float(g_r_m3.mean()), max(float(g_r_m3.std()), 1e-4), float(c_r_m3.mean()), max(float(c_r_m3.std()), 1e-4))

    for kat in range(5):
        # --- Faz 1 (sCN/cAD) -> ZeroShot ---
        tr_scn = scn_15_df[(scn_15_df["bolum"] == "cv") & (scn_15_df["val_kat"] != kat)].reset_index(drop=True)
        y_tr_scn = tr_scn["label"].map({"sCN": 0, "cAD": 1}).to_numpy()
        tv_s, tr_s, tt_s = _topla_ds(tr_scn, t1_714, gm_714, t1_3t, gm_3t)
        cn_m_s = tr_scn["label"] == "sCN"
        km_v1 = KovaryatArtikModeli(lam=2.0)
        km_v1.fit(tv_s[cn_m_s].reshape(int(cn_m_s.sum()), -1), tr_scn.loc[cn_m_s].reset_index(drop=True), tt_s[cn_m_s])
        km_r1 = KovaryatArtikModeli(lam=2.0)
        km_r1.fit(tr_s[cn_m_s], tr_scn.loc[cn_m_s].reset_index(drop=True), tt_s[cn_m_s])

        tv_s_res = km_v1.transform(tv_s.reshape(len(tr_scn), -1), tr_scn, tt_s).reshape(tv_s.shape)
        m15_s_res = km_v1.transform(vm15_all.reshape(len(cv_15_mci), -1), cv_15_mci, tm15_all).reshape(vm15_all.shape)
        m3_s_res = km_v1.transform(vm3_all.reshape(len(mci_3t_df), -1), mci_3t_df, tm3_all).reshape(vm3_all.shape)
        k_m1 = tv_s_res.mean(axis=(0, 2, 3, 4), keepdims=True)
        k_s1 = np.maximum(tv_s_res.std(axis=(0, 2, 3, 4), keepdims=True), 1e-4)
        X_tr1 = (tv_s_res - k_m1) / k_s1
        X_m15_zs = (m15_s_res - k_m1) / k_s1
        X_m3_zs_s, X_m3_zs_a = _alan_uyumu_vol(m3_s_res, k_m1, k_s1)

        mask_v1 = (np.abs(tv_s_res).mean(axis=0) > 0.012).ravel()
        pca1 = PCA(n_components=min(100, len(tr_scn) - 1), random_state=args.tohum + kat)
        sc_v1 = StandardScaler()
        Z_tr1 = sc_v1.fit_transform(pca1.fit_transform(X_tr1.reshape(len(tr_scn), -1)[:, mask_v1]))
        Z_m15_zs = sc_v1.transform(pca1.transform(X_m15_zs.reshape(len(cv_15_mci), -1)[:, mask_v1]))
        Z_m3_zs_s = sc_v1.transform(pca1.transform(X_m3_zs_s.reshape(len(mci_3t_df), -1)[:, mask_v1]))
        Z_m3_zs_a = sc_v1.transform(pca1.transform(X_m3_zs_a.reshape(len(mci_3t_df), -1)[:, mask_v1]))

        R_tr1_raw = km_r1.transform(tr_s, tr_scn, tt_s)
        R_m15_raw = km_r1.transform(rm15_all, cv_15_mci, tm15_all)
        R_m3_raw = km_r1.transform(rm3_all, mci_3t_df, tm3_all)
        R_m3_raw_a = (R_m3_raw - R_m3_raw.mean(axis=0, keepdims=True)) / np.maximum(R_m3_raw.std(axis=0, keepdims=True), 1e-4) * np.maximum(R_tr1_raw.std(axis=0, keepdims=True), 1e-4) + R_tr1_raw.mean(axis=0, keepdims=True)
        sc_r1 = StandardScaler()
        R_tr1 = sc_r1.fit_transform(R_tr1_raw)
        R_m15_1 = sc_r1.transform(R_m15_raw)
        R_m3_s = sc_r1.transform(R_m3_raw)
        R_m3_a = sc_r1.transform(R_m3_raw_a)

        svm1 = SVC(kernel="linear", C=0.04, probability=True, class_weight="balanced", random_state=args.tohum + kat).fit(Z_tr1, y_tr_scn)
        lr1 = LogisticRegression(C=0.2, class_weight="balanced", max_iter=1000, random_state=args.tohum + kat).fit(R_tr1, y_tr_scn)
        vbm_zs_oof_l.append(0.6 * svm1.predict_proba(Z_m15_zs)[:, 1] + 0.4 * lr1.predict_proba(R_m15_1)[:, 1])
        vbm_zs_s_l.append(0.6 * svm1.predict_proba(Z_m3_zs_s)[:, 1] + 0.4 * lr1.predict_proba(R_m3_s)[:, 1])
        vbm_zs_a_l.append(0.6 * svm1.predict_proba(Z_m3_zs_a)[:, 1] + 0.4 * lr1.predict_proba(R_m3_a)[:, 1])

        m3d_f1 = GMResAtt3D(uc_sinif=False).to(cihaz)
        m3d_f1.load_state_dict(torch.load(d8_ag / f"gm3d_faz1_kat{kat}.pth", map_location=cihaz, weights_only=False)["model"])
        g3d_zs_oof_l.append(_eval_3d_tensor(m3d_f1, torch.from_numpy(X_m15_zs), y_15_mci_cv, cihaz, False))
        g3d_zs_s_l.append(_eval_3d_tensor(m3d_f1, torch.from_numpy(X_m3_zs_s), y_3t_mci, cihaz, False))
        g3d_zs_a_l.append(_eval_3d_tensor(m3d_f1, torch.from_numpy(X_m3_zs_a), y_3t_mci, cihaz, False))

        scn_f1 = tr_scn[cn_m_s].reset_index(drop=True)
        v_f1, _, t_f1 = _topla_ds(scn_f1, t1_714, gm_714, t1_3t, gm_3t)
        kmg1 = KovaryatArtikModeli(lam=2.0); kmg1.fit(v_f1[:, 0].reshape(len(scn_f1), -1), scn_f1, t_f1)
        kmc1 = KovaryatArtikModeli(lam=2.0); kmc1.fit(v_f1[:, 1].reshape(len(scn_f1), -1), scn_f1, t_f1)
        gr1 = kmg1.transform(v_f1[:, 0].reshape(len(scn_f1), -1), scn_f1, t_f1)
        cr1 = kmc1.transform(v_f1[:, 1].reshape(len(scn_f1), -1), scn_f1, t_f1)
        st1 = (float(gr1.mean()), max(float(gr1.std()), 1e-4), float(cr1.mean()), max(float(cr1.std()), 1e-4))
        gr1_m = kmg1.transform(vm3_all[:, 0].reshape(len(mci_3t_df), -1), mci_3t_df, tm3_all)
        cr1_m = kmc1.transform(vm3_all[:, 1].reshape(len(mci_3t_df), -1), mci_3t_df, tm3_all)
        st1_m = (float(gr1_m.mean()), max(float(gr1_m.std()), 1e-4), float(cr1_m.mean()), max(float(cr1_m.std()), 1e-4))

        m_mil_f1 = DokuArtikMILModeli(uc_sinif=False, on_egitimli=False).to(cihaz)
        m_mil_f1.load_state_dict(torch.load(d8_ag / f"mil3ch_faz1_kat{kat}.pth", map_location=cihaz, weights_only=False)["model"])
        xm_15_zs = _mil_10kesit_hizli(cv_15_mci, vm15_all, tm15_all, t1_10_m15, kmg1, kmc1, st1, alan_uyumlu=False)
        xm_s = _mil_10kesit_hizli(mci_3t_df, vm3_all, tm3_all, t1_10_m3, kmg1, kmc1, st1, alan_uyumlu=False)
        xm_a = _mil_10kesit_hizli(mci_3t_df, vm3_all, tm3_all, t1_10_m3, kmg1, kmc1, st1, alan_uyumlu=True)
        mil_zs_oof_l.append(_eval_3d_tensor(m_mil_f1, xm_15_zs, y_15_mci_cv, cihaz, False, batch=16))
        mil_zs_s_l.append(_eval_3d_tensor(m_mil_f1, xm_s, y_3t_mci, cihaz, False, batch=16))
        mil_zs_a_l.append(_eval_3d_tensor(m_mil_f1, xm_a, y_3t_mci, cihaz, False, batch=16))
        del xm_15_zs, xm_s, xm_a

        # --- Dogrudan / Transfer (sMCI/pMCI) ---
        tr_mci = cv_15_mci[cv_15_mci["val_kat"] != kat].reset_index(drop=True)
        va_mci = cv_15_mci[cv_15_mci["val_kat"] == kat].reset_index(drop=True)
        y_tr_mci = tr_mci["label"].map({"sMCI": 0, "pMCI": 1}).to_numpy()
        y_va_mci = va_mci["label"].map({"sMCI": 0, "pMCI": 1}).to_numpy()
        tv_m, tr_m, tt_m = _topla_ds(tr_mci, t1_714, gm_714, t1_3t, gm_3t)
        vv_m, vr_m, vt_m = _topla_ds(va_mci, t1_714, gm_714, t1_3t, gm_3t)

        tv_m_res = km_vol_scn.transform(tv_m.reshape(len(tr_mci), -1), tr_mci, tt_m).reshape(tv_m.shape)
        vv_m_res = km_vol_scn.transform(vv_m.reshape(len(va_mci), -1), va_mci, vt_m).reshape(vv_m.shape)
        m3_m_res = km_vol_scn.transform(vm3_all.reshape(len(mci_3t_df), -1), mci_3t_df, tm3_all).reshape(vm3_all.shape)
        k_mm = tv_m_res.mean(axis=(0, 2, 3, 4), keepdims=True)
        k_sm = np.maximum(tv_m_res.std(axis=(0, 2, 3, 4), keepdims=True), 1e-4)
        X_trm = (tv_m_res - k_mm) / k_sm
        X_vam = (vv_m_res - k_mm) / k_sm
        X_m3_tr_s, X_m3_tr_a = _alan_uyumu_vol(m3_m_res, k_mm, k_sm)

        mask_vm = (np.abs(tv_m_res).mean(axis=0) > 0.012).ravel()
        pcam = PCA(n_components=min(90, len(tr_mci) - 1), random_state=args.tohum + kat)
        sc_vm = StandardScaler()
        Z_trm = sc_vm.fit_transform(pcam.fit_transform(X_trm.reshape(len(tr_mci), -1)[:, mask_vm]))
        Z_vam = sc_vm.transform(pcam.transform(X_vam.reshape(len(va_mci), -1)[:, mask_vm]))
        Z_m3_tr_s = sc_vm.transform(pcam.transform(X_m3_tr_s.reshape(len(mci_3t_df), -1)[:, mask_vm]))
        Z_m3_tr_a = sc_vm.transform(pcam.transform(X_m3_tr_a.reshape(len(mci_3t_df), -1)[:, mask_vm]))

        R_trm_raw = km_roi_scn.transform(tr_m, tr_mci, tt_m)
        R_vam_raw = km_roi_scn.transform(vr_m, va_mci, vt_m)
        R_m3m_raw = km_roi_scn.transform(rm3_all, mci_3t_df, tm3_all)
        R_m3m_raw_a = (R_m3m_raw - R_m3m_raw.mean(axis=0, keepdims=True)) / np.maximum(R_m3m_raw.std(axis=0, keepdims=True), 1e-4) * np.maximum(R_trm_raw.std(axis=0, keepdims=True), 1e-4) + R_trm_raw.mean(axis=0, keepdims=True)
        sc_rm = StandardScaler()
        R_trm = sc_rm.fit_transform(R_trm_raw)
        R_vam = sc_rm.transform(R_vam_raw)
        R_m3m_s = sc_rm.transform(R_m3m_raw)
        R_m3m_a = sc_rm.transform(R_m3m_raw_a)

        svmm = SVC(kernel="linear", C=0.03, probability=True, class_weight="balanced", random_state=args.tohum + kat).fit(Z_trm, y_tr_mci)
        lrm = LogisticRegression(C=0.15, class_weight="balanced", max_iter=1000, random_state=args.tohum + kat).fit(R_trm, y_tr_mci)
        vbm_dir_oof_l.append(0.55 * svmm.predict_proba(Z_vam)[:, 1] + 0.45 * lrm.predict_proba(R_vam)[:, 1])
        vbm_dir_s_l.append(0.55 * svmm.predict_proba(Z_m3_tr_s)[:, 1] + 0.45 * lrm.predict_proba(R_m3m_s)[:, 1])
        vbm_dir_a_l.append(0.55 * svmm.predict_proba(Z_m3_tr_a)[:, 1] + 0.45 * lrm.predict_proba(R_m3m_a)[:, 1])

        m3d_tr = GMResAtt3D(uc_sinif=False).to(cihaz)
        m3d_tr.load_state_dict(torch.load(d8_ag / f"gm3d_transfer_kat{kat}.pth", map_location=cihaz, weights_only=False)["model"])
        g3d_tr_oof_l.append(_eval_3d_tensor(m3d_tr, torch.from_numpy(X_vam), y_va_mci, cihaz, False))
        g3d_tr_s_l.append(_eval_3d_tensor(m3d_tr, torch.from_numpy(X_m3_tr_s), y_3t_mci, cihaz, False))
        g3d_tr_a_l.append(_eval_3d_tensor(m3d_tr, torch.from_numpy(X_m3_tr_a), y_3t_mci, cihaz, False))

        m_mil_tr = DokuArtikMILModeli(uc_sinif=False, on_egitimli=False).to(cihaz)
        m_mil_tr.load_state_dict(torch.load(d8_ag / f"mil3ch_transfer_kat{kat}.pth", map_location=cihaz, weights_only=False)["model"])
        t1_10_va_m = _t1_10kesit_tek_kanal(va_mci, t1_714, gm_714, t1_3t, gm_3t)
        xm_va_tr = _mil_10kesit_hizli(va_mci, vv_m, vt_m, t1_10_va_m, km_g_scn, km_c_scn, stats_scn_15, alan_uyumlu=False)
        xm_tr_s = _mil_10kesit_hizli(mci_3t_df, vm3_all, tm3_all, t1_10_m3, km_g_scn, km_c_scn, stats_scn_15, alan_uyumlu=False)
        xm_tr_a = _mil_10kesit_hizli(mci_3t_df, vm3_all, tm3_all, t1_10_m3, km_g_scn, km_c_scn, stats_scn_15, alan_uyumlu=True)
        mil_tr_oof_l.append(_eval_3d_tensor(m_mil_tr, xm_va_tr, y_va_mci, cihaz, False, batch=16))
        mil_tr_s_l.append(_eval_3d_tensor(m_mil_tr, xm_tr_s, y_3t_mci, cihaz, False, batch=16))
        mil_tr_a_l.append(_eval_3d_tensor(m_mil_tr, xm_tr_a, y_3t_mci, cihaz, False, batch=16))
        del t1_10_va_m, xm_va_tr, xm_tr_s, xm_tr_a
        gc.collect()

    oof_vbm_zs = np.mean(vbm_zs_oof_l, axis=0)
    oof_vbm_har = 0.5 * np.concatenate(vbm_dir_oof_l) + 0.5 * oof_vbm_zs
    oof_3d_zs = np.mean(g3d_zs_oof_l, axis=0)
    oof_3d_tr = np.concatenate(g3d_tr_oof_l)
    oof_mil_zs = np.mean(mil_zs_oof_l, axis=0)
    oof_mil_tr = np.concatenate(mil_tr_oof_l)
    oof_ens = (oof_vbm_har + oof_3d_tr + oof_mil_tr) / 3.0

    esik_vbm_zs = val_esik_bul(y_15_mci_cv, oof_vbm_zs)
    esik_vbm_har = val_esik_bul(y_15_mci_cv, oof_vbm_har)
    esik_3d_zs = val_esik_bul(y_15_mci_cv, oof_3d_zs)
    esik_3d_tr = val_esik_bul(y_15_mci_cv, oof_3d_tr)
    esik_mil_zs = val_esik_bul(y_15_mci_cv, oof_mil_zs)
    esik_mil_tr = val_esik_bul(y_15_mci_cv, oof_mil_tr)
    esik_ens = val_esik_bul(y_15_mci_cv, oof_ens)

    pm_vbm_zs_s, pm_vbm_zs_a = np.mean(vbm_zs_s_l, axis=0), np.mean(vbm_zs_a_l, axis=0)
    pm_vbm_har_s = 0.5 * np.mean(vbm_dir_s_l, axis=0) + 0.5 * pm_vbm_zs_s
    pm_vbm_har_a = 0.5 * np.mean(vbm_dir_a_l, axis=0) + 0.5 * pm_vbm_zs_a
    pm_3d_zs_s, pm_3d_zs_a = np.mean(g3d_zs_s_l, axis=0), np.mean(g3d_zs_a_l, axis=0)
    pm_3d_tr_s, pm_3d_tr_a = np.mean(g3d_tr_s_l, axis=0), np.mean(g3d_tr_a_l, axis=0)
    pm_mil_zs_s, pm_mil_zs_a = np.mean(mil_zs_s_l, axis=0), np.mean(mil_zs_a_l, axis=0)
    pm_mil_tr_s, pm_mil_tr_a = np.mean(mil_tr_s_l, axis=0), np.mean(mil_tr_a_l, axis=0)

    pm_ens_s = (pm_vbm_har_s + pm_3d_tr_s + pm_mil_tr_s) / 3.0
    pm_ens_a = (pm_vbm_har_a + pm_3d_tr_a + pm_mil_tr_a) / 3.0

    d8_mci_ref = pd.read_csv(KOK / "adni_egitim" / "cikti" / "deney8_gm_kovaryat_v6" / "karsilastirma_tablosu_deney8_smci_pmci.csv")
    ref_mci_map = {r["Yontem"]: r for _, r in d8_mci_ref.iterrows()}

    mci_rows = []
    for ad, ps, pa, es in [
        ("VBM_GM_Artik_SVM_ZeroShot", pm_vbm_zs_s, pm_vbm_zs_a, esik_vbm_zs),
        ("VBM_GM_Artik_SVM_Harman", pm_vbm_har_s, pm_vbm_har_a, esik_vbm_har),
        ("GMResAtt3D_ZeroShot", pm_3d_zs_s, pm_3d_zs_a, esik_3d_zs),
        ("GMResAtt3D_Transfer", pm_3d_tr_s, pm_3d_tr_a, esik_3d_tr),
        ("MIL_3Kanal_ZeroShot", pm_mil_zs_s, pm_mil_zs_a, esik_mil_zs),
        ("MIL_3Kanal_Transfer", pm_mil_tr_s, pm_mil_tr_a, esik_mil_tr),
        ("GM_Kovaryat_3Model_Topluluk", pm_ens_s, pm_ens_a, esik_ens),
    ]:
        ms = ikili_metrik_hesapla(y_3t_mci, ps, esik=es)
        ma = ikili_metrik_hesapla(y_3t_mci, pa, esik=es)
        r15 = ref_mci_map.get(ad, {})
        mci_rows.append({
            "Yontem": ad,
            "IcTest_15T_AUC": round(float(r15.get("Test_AUC", np.nan)), 4),
            "IcTest_15T_F1": round(float(r15.get("Test_F1", np.nan)), 4),
            "DisTest_3T_Strict_AUC": round(ms["auc"], 4),
            "DisTest_3T_Strict_BAcc": round(ms["bacc"], 4),
            "DisTest_3T_Strict_F1": round(ms["f1"], 4),
            "DisTest_3T_Aligned_AUC": round(ma["auc"], 4),
            "DisTest_3T_Aligned_BAcc": round(ma["bacc"], 4),
            "DisTest_3T_Aligned_F1": round(ma["f1"], 4),
        })
        print(f"  [3T sMCI/pMCI {ad}] Strict AUC={ms['auc']:.4f} F1={ms['f1']:.4f} | Aligned AUC={ma['auc']:.4f} F1={ma['f1']:.4f}", flush=True)

    mci_tab_df = pd.DataFrame(mci_rows)
    mci_tab_df.to_csv(cikti_kok / "karsilastirma_tablosu_deney10_smci_pmci.csv", index=False)

    # Grafikler
    # 1. 3-Sinif Karisiklik Matrisi (Topluluk Strict vs Aligned)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8))
    for ax, probs, baslik in [
        (ax1, p3t_ens_s, f"3T Kati Sifir-Atis (F1={uc_rows[-1]['DisTest_3T_Strict_F1']:.3f})"),
        (ax2, p3t_ens_a, f"3T Alan-Uyumlu (F1={uc_rows[-1]['DisTest_3T_Aligned_F1']:.3f})"),
    ]:
        cm = confusion_matrix(y_3t_uc, np.argmax(probs, axis=1))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["CN", "MCI", "AD"], yticklabels=["CN", "MCI", "AD"], ax=ax)
        ax.set_title(baslik, fontsize=10)
        ax.set_xlabel("Tahmin"); ax.set_ylabel("Gercek")
    plt.tight_layout()
    plt.savefig(cikti_kok / "grafikler" / "deney10_3sinif_cm.png", dpi=150)
    plt.close(fig)

    # 2. sMCI/pMCI ROC (3T Dis Testi)
    fig, ax = plt.subplots(figsize=(7.0, 5.5))
    for ad, p_te in [
        ("VBM-SVM ZeroShot (Strict)", pm_vbm_zs_s),
        ("VBM-SVM Harman (Aligned)", pm_vbm_har_a),
        ("GMResAtt3D Transfer (Aligned)", pm_3d_tr_a),
        ("MIL-3ch Transfer (Aligned)", pm_mil_tr_a),
        ("3-Model Topluluk (Aligned)", pm_ens_a),
    ]:
        fpr, tpr, _ = roc_curve(y_3t_mci, p_te)
        ax.plot(fpr, tpr, lw=1.8, label=f"{ad} (AUC={roc_auc_score(y_3t_mci, p_te):.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax.set_xlabel("1 - Specificity"); ax.set_ylabel("Sensitivity (pMCI)")
    ax.set_title(f"Deney 10 — Bagimsiz 3.0T Dis Testi (N={len(y_3t_mci)}) sMCI vs pMCI ROC")
    ax.legend(loc="lower right", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(cikti_kok / "grafikler" / "deney10_smci_pmci_roc.png", dpi=150)
    plt.close(fig)

    # 3. 1.5T Ic Test vs 3.0T Dis Test Bar Grafigi
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.8))
    x = np.arange(len(uc_tab_df))
    w = 0.26
    ax1.bar(x - w, uc_tab_df["IcTest_15T_AUC"], width=w, label="1.5T Ic Test (N=90)")
    ax1.bar(x, uc_tab_df["DisTest_3T_Strict_AUC"], width=w, label=f"3.0T Strict (N={len(y_3t_uc)})")
    ax1.bar(x + w, uc_tab_df["DisTest_3T_Aligned_AUC"], width=w, label=f"3.0T Aligned (N={len(y_3t_uc)})")
    ax1.set_xticks(x); ax1.set_xticklabels(uc_tab_df["Yontem"], rotation=20, ha="right", fontsize=8)
    ax1.set_ylim(0.45, 0.90); ax1.set_ylabel("Macro AUC"); ax1.set_title("CN / MCI / AD: 1.5T vs 3.0T Genelleme")
    ax1.legend(fontsize=8)

    sel_mci = mci_tab_df[mci_tab_df["Yontem"].isin(["VBM_GM_Artik_SVM_ZeroShot", "GMResAtt3D_Transfer", "MIL_3Kanal_Transfer", "GM_Kovaryat_3Model_Topluluk"])]
    x2 = np.arange(len(sel_mci))
    ax2.bar(x2 - w, sel_mci["IcTest_15T_AUC"], width=w, label="1.5T Ic Test (N=40)")
    ax2.bar(x2, sel_mci["DisTest_3T_Strict_AUC"], width=w, label=f"3.0T Strict (N={len(y_3t_mci)})")
    ax2.bar(x2 + w, sel_mci["DisTest_3T_Aligned_AUC"], width=w, label=f"3.0T Aligned (N={len(y_3t_mci)})")
    ax2.set_xticks(x2); ax2.set_xticklabels(sel_mci["Yontem"], rotation=20, ha="right", fontsize=8)
    ax2.set_ylim(0.45, 0.85); ax2.set_ylabel("ROC AUC"); ax2.set_title("sMCI vs pMCI: 1.5T vs 3.0T Genelleme")
    ax2.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(cikti_kok / "grafikler" / "deney10_15t_vs_3t_genelleme.png", dpi=150)
    plt.close(fig)

    # Olasilik kayitlari
    np.savez_compressed(
        cikti_kok / "kayitlar" / "deney10_3t_tahminler.npz",
        y_3t_uc=y_3t_uc, p3t_ens_s=p3t_ens_s, p3t_ens_a=p3t_ens_a,
        y_3t_mci=y_3t_mci, pm_ens_s=pm_ens_s, pm_ens_a=pm_ens_a,
    )

    rapor = [
        "# Deney 10 — Bağımsız ADNI 3.0T Sıfır-Atış Dış Test Raporu",
        "",
        f"- **Tarih / Commit:** `{datetime.now().isoformat(timespec='seconds')}` | `{_git_commit_al()}`",
        f"- **Değerlendirilen Bağımsız 3.0T Kümesi:** `CN/MCI/AD` `N={len(y_3t_uc)}` (1.5T 714 kümesiyle **0 kesişim**); `sMCI/pMCI` `N={len(y_3t_mci)}`.",
        "- **Model Ağırlıkları:** Deney 8'de (`1.5T`) eğitilen modeller **hiç yeniden eğitilmeden** dondurularak kullanıldı.",
        "",
        "## 1. `CN / MCI / AD` 3-Sınıflı Genelleme (1.5T İç Test vs 3.0T Dış Test)",
        "",
        uc_tab_df.to_markdown(index=False),
        "",
        "## 2. `sMCI` vs `pMCI` Genelleme (1.5T İç Test vs 3.0T Dış Test)",
        "",
        mci_tab_df.to_markdown(index=False),
        "",
        "## 3. 3.0T Tarayıcı Üreticisi Alt-Grup Kırılımı (3-Model Topluluk)",
        "",
        pd.DataFrame(vend_rows).to_markdown(index=False),
        "",
    ]
    (cikti_kok / "SONUC_RAPORU_deney10_3t_dis_test.md").write_text("\n".join(rapor), encoding="utf-8")
    print(f"\nDeney 10 tamamlandi ({time.time() - t0:.1f}s) -> {cikti_kok}", flush=True)


if __name__ == "__main__":
    main()
