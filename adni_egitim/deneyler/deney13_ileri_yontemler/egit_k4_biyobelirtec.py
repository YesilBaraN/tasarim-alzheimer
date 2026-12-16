# -*- coding: utf-8 -*-
"""
egit_k4_biyobelirtec.py — Deney 13 (Bolum 5):
AT(N) Biyobelirtec Katmani (K4):
  - CSF (UPENNBIOMK_ROCHE_ELECSYS): ABETA42, TAU, PTAU, PTAU/ABETA42, TAU/ABETA42
  - Amyloid PET (ADSP_PHC_PET_Amyloid_Simple): PHC_CENTILOIDS, PHC_AMYLOID_STATUS
  - Tau PET (ADSP_PHC_PET_Tau_Simple): PHC_B12pos..B6pos, PHC_HIBRAAKpos
  - Plazma (UPENN_PLASMA_FUJIREBIO_QUANTERIX): pT217_F, AB42_AB40_F, pT217_AB42_F, NfL_Q, GFAP_Q
  - Sizintisiz baseline secimi: yalnizca baseline/en erken vizit (<= +180 gun veya bl/sc).
  - Deney 11 + Deney 13 en iyi Yalniz-MR OOF/Test olasiliklari ile K0..K3 ve K4 kiyaslamasi.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyreadr
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

for _akis in (sys.stdout, sys.stderr):
    try:
        _akis.reconfigure(errors="replace")
    except Exception:
        pass

KOK = Path(__file__).resolve().parents[3]
if str(KOK) not in sys.path:
    sys.path.insert(0, str(KOK))

from adni_egitim.deneyler.deney5_714denek_mni_v4.egit_v4_mni import (  # noqa: E402
    dengeli_metrik_hesapla,
    oof_carpan_ara_bf1,
)
from adni_egitim.deneyler.deney6_smci_pmci_mni_v4.egit_v5_longitudinal import (  # noqa: E402
    ikili_metrik_hesapla,
    val_esik_bul,
)
from adni_egitim.deneyler.deney13_ileri_yontemler.ortak_deney13 import (  # noqa: E402
    VARSAYILAN_CIKTI,
    VARSAYILAN_T1_3T,
    bolme_yukle,
    olasilik_satir_metrik,
)

ADNIMERGE_DATA = KOK / "veri" / "ADNIMERGE2" / "data"


def _en_erken_baseline(df: pd.DataFrame, id_col: str, date_col: str | None,
                       mr_dates: dict[str, pd.Timestamp]) -> pd.DataFrame:
    """Her PTID icin baseline MR tarihine en yakin (tercihen <= +180 gun) veya en erken viziti secer."""
    d = df.copy()
    d["_ptid"] = d[id_col].astype(str)
    d = d[d["_ptid"].isin(mr_dates)].copy()
    if len(d) == 0:
        return d.set_index("_ptid")

    if date_col and date_col in d.columns:
        d["_dt"] = pd.to_datetime(d[date_col], errors="coerce")
        d["_mr_dt"] = d["_ptid"].map(mr_dates)
        d["_diff"] = (d["_dt"] - d["_mr_dt"]).dt.days
        # Gelecekteki (>180 gun) olcumleri ele (longitudinal sizintiyi engelle!)
        d = d[d["_diff"].isna() | (d["_diff"] <= 180)].copy()
        d["_abs_diff"] = d["_diff"].abs().fillna(99999)
        d = d.sort_values(["_ptid", "_abs_diff"])
    elif "VISCODE2" in d.columns:
        vc_rank = {"bl": 0, "sc": 1, "init": 2, "m03": 3, "m06": 4}
        d["_vr"] = d["VISCODE2"].astype(str).str.lower().map(lambda x: vc_rank.get(x, 99))
        d = d[d["_vr"] <= 4].sort_values(["_ptid", "_vr"])
    return d.drop_duplicates(subset=["_ptid"], keep="first").set_index("_ptid")


def atn_tablosu_olustur(manifest_df: pd.DataFrame) -> pd.DataFrame:
    mr_dates = dict(
        zip(
            manifest_df["Subject ID"].astype(str),
            pd.to_datetime(manifest_df["Study Date"], errors="coerce"),
        )
    )
    out = pd.DataFrame(index=manifest_df["Subject ID"].astype(str).unique())
    out.index.name = "Subject ID"

    # 1) CSF (Roche Elecsys)
    csf_p = ADNIMERGE_DATA / "UPENNBIOMK_ROCHE_ELECSYS.rda"
    if csf_p.exists():
        df = list(pyreadr.read_r(str(csf_p)).values())[0]
        bl = _en_erken_baseline(df, "PTID", "EXAMDATE", mr_dates)
        for c in ["ABETA42", "TAU", "PTAU"]:
            if c in bl.columns:
                out[f"csf_{c}"] = pd.to_numeric(bl[c], errors="coerce")
        out["csf_ptau_ab42"] = out["csf_PTAU"] / out["csf_ABETA42"].replace(0, np.nan)
        out["csf_tau_ab42"] = out["csf_TAU"] / out["csf_ABETA42"].replace(0, np.nan)

    # 2) Amyloid PET
    amy_p = ADNIMERGE_DATA / "ADSP_PHC_PET_Amyloid_Simple.rda"
    if amy_p.exists():
        df = list(pyreadr.read_r(str(amy_p)).values())[0]
        bl = _en_erken_baseline(df, "PTID", "PHC_SCANDATE", mr_dates)
        for c in ["PHC_CENTILOIDS", "PHC_AMYLOID_STATUS"]:
            if c in bl.columns:
                out[f"pet_{c}"] = pd.to_numeric(bl[c], errors="coerce")

    # 3) Tau PET
    tau_p = ADNIMERGE_DATA / "ADSP_PHC_PET_Tau_Simple.rda"
    if tau_p.exists():
        df = list(pyreadr.read_r(str(tau_p)).values())[0]
        bl = _en_erken_baseline(df, "PTID", "PHC_SCANDATE", mr_dates)
        for c in ["PHC_B12pos", "PHC_B3pos", "PHC_B4pos", "PHC_B5pos", "PHC_B6pos", "PHC_HIBRAAKpos"]:
            if c in bl.columns:
                out[f"tau_{c}"] = pd.to_numeric(bl[c], errors="coerce")

    # 4) Plazma (Fujirebio/Quanterix p-Tau217, Abeta42/40, NfL, GFAP)
    pls_p = ADNIMERGE_DATA / "UPENN_PLASMA_FUJIREBIO_QUANTERIX.rda"
    if pls_p.exists():
        df = list(pyreadr.read_r(str(pls_p)).values())[0]
        bl = _en_erken_baseline(df, "PTID", "EXAMDATE", mr_dates)
        for c in ["pT217_F", "AB42_AB40_F", "pT217_AB42_F", "NfL_Q", "GFAP_Q"]:
            if c in bl.columns:
                out[f"pls_{c}"] = pd.to_numeric(bl[c], errors="coerce")

    # Kapsam ozeti
    print("[K4 AT(N) Baseline Kapsami (<= +180 gun)]:", flush=True)
    for grp, pref in [("CSF", "csf_"), ("Amyloid_PET", "pet_"), ("Tau_PET", "tau_"), ("Plazma", "pls_")]:
        cols = [c for c in out.columns if c.startswith(pref)]
        if cols:
            n_var = int(out[cols].notna().any(axis=1).sum())
            print(f"  {grp:12s}: {n_var:4d}/{len(out)} ({100*n_var/len(out):.1f}%) | kolonlar={cols}", flush=True)
    n_any = int(out.notna().any(axis=1).sum())
    print(f"  EN AZ 1 AT(N): {n_any:4d}/{len(out)} ({100*n_any/len(out):.1f}%)", flush=True)
    return out


def _mr_olasiliklari_topla(gorev: str, cikti_dizini: Path, n_cv: int, n_te: int) -> tuple[np.ndarray, np.ndarray | None, list[str]]:
    """Deney 13 + Deney 11'de uretilen tum Yalniz-MR OOF/Test olasiliklarini birlestirir."""
    adaylar = [
        ("ComBat_VBM", cikti_dizini / f"oof_combat_{gorev}_KovaryatArtikV2_plus_ComBatCV.npy", cikti_dizini / f"test_combat_{gorev}_KovaryatArtikV2_plus_ComBatCV.npy"),
        ("Diffeo_VBM", cikti_dizini / f"oof_diffeo_{gorev}_Diffeo_ModGM_Jac_ComBatCV.npy", cikti_dizini / f"test_diffeo_{gorev}_Diffeo_ModGM_Jac_ComBatCV.npy"),
        ("Cube3D_MIL", cikti_dizini / f"oof_kup_{gorev}_Cube3D_GatedMIL.npy", cikti_dizini / f"test_kup_{gorev}_Cube3D_GatedMIL.npy"),
        ("Cube3D_Tr", cikti_dizini / f"oof_kup_{gorev}_Cube3D_PatchTransformer.npy", cikti_dizini / f"test_kup_{gorev}_Cube3D_PatchTransformer.npy"),
        ("MedNet3D", cikti_dizini / f"oof_mednet_{gorev}.npy", cikti_dizini / f"test_mednet_{gorev}.npy"),
    ]
    oof_list, te_list, adlar = [], [], []
    for ad, po, pt in adaylar:
        if po.exists():
            a = np.load(po)
            if len(a) == n_cv:
                oof_list.append(a)
                adlar.append(ad)
                if n_te > 0 and pt.exists():
                    te_list.append(np.load(pt))
    if not oof_list:
        return np.zeros((n_cv, 0), dtype=np.float32), (np.zeros((n_te, 0), dtype=np.float32) if n_te > 0 else None), []
    X_oof = np.hstack(oof_list).astype(np.float32)
    X_te = np.hstack(te_list).astype(np.float32) if (n_te > 0 and len(te_list) == len(oof_list)) else None
    return X_oof, X_te, adlar


def _tablo_siniflandir(X_cv: np.ndarray, X_te: np.ndarray | None, y_cv: np.ndarray,
                       val_kat: np.ndarray, n_sinif: int, tohum: int = 42) -> tuple[np.ndarray, np.ndarray | None]:
    oof = np.zeros((len(y_cv), n_sinif), dtype=np.float32)
    has_test = X_te is not None and len(X_te) > 0
    te_p = np.zeros((len(X_te), n_sinif), dtype=np.float32) if has_test else None
    katlar = sorted(np.unique(val_kat))
    for kat in katlar:
        tr_m = (val_kat != kat)
        va_m = (val_kat == kat)

        # LightGBM (NaN dogal destekli — biyobelirtec eksikligi icin ideal)
        if n_sinif == 2:
            clf = lgb.LGBMClassifier(
                n_estimators=220, learning_rate=0.03, num_leaves=15, min_child_samples=15,
                subsample=0.8, colsample_bytree=0.75, class_weight="balanced",
                n_jobs=4, random_state=tohum + int(kat), verbose=-1,
            )
        else:
            clf = lgb.LGBMClassifier(
                objective="multiclass", num_class=3, n_estimators=220, learning_rate=0.03,
                num_leaves=15, min_child_samples=15, subsample=0.8, colsample_bytree=0.75,
                class_weight="balanced", n_jobs=4, random_state=tohum + int(kat), verbose=-1,
            )
        clf.fit(X_cv[tr_m], y_cv[tr_m])
        p_va_lgb = clf.predict_proba(X_cv[va_m])
        p_te_lgb = clf.predict_proba(X_te) if has_test else None

        # L2 LogReg (median impute + scale)
        imp = SimpleImputer(strategy="median")
        scl = StandardScaler()
        Xtr_s = scl.fit_transform(imp.fit_transform(X_cv[tr_m]))
        Xva_s = scl.transform(imp.transform(X_cv[va_m]))
        Xte_s = scl.transform(imp.transform(X_te)) if has_test else None
        lr = LogisticRegression(C=0.25, class_weight="balanced", max_iter=1000, random_state=tohum + int(kat))
        lr.fit(Xtr_s, y_cv[tr_m])
        p_va_lr = lr.predict_proba(Xva_s)
        p_te_lr = lr.predict_proba(Xte_s) if has_test else None

        oof[va_m] = 0.65 * p_va_lgb + 0.35 * p_va_lr
        if has_test:
            te_p += (0.65 * p_te_lgb + 0.35 * p_te_lr) / len(katlar)
    return oof, te_p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bolme-dizini", type=Path, default=VARSAYILAN_T1_3T)
    ap.add_argument("--cikti-dizini", type=Path, default=VARSAYILAN_CIKTI)
    ap.add_argument("--tohum", type=int, default=42)
    args = ap.parse_args()

    args.cikti_dizini.mkdir(parents=True, exist_ok=True)
    mf = pd.read_csv(args.bolme_dizini / "manifest_tam_15t_3t.csv")
    klinik_df = pd.read_csv(args.bolme_dizini / "adnimerge_tam_klinik.csv").set_index("Subject ID")
    atn_df = atn_tablosu_olustur(mf)

    # Katman kolonlari (Deney 11 ile uyumlu)
    k0_cols = [c for c in ["Age", "Sex_M", "PTEDUCAT", "EDU"] if c in klinik_df.columns]
    k1_cols = k0_cols + [c for c in ["APOE4"] if c in klinik_df.columns]
    # K2: MMSE ve CDRSB haric bilissel skorlar
    haric_k2 = {"MMSCORE", "MMSE", "CDRSB", "DX", "DIAGNOSIS", "label"}
    tum_num = [c for c in klinik_df.columns if pd.api.types.is_numeric_dtype(klinik_df[c])]
    k2_cols = [c for c in tum_num if c not in haric_k2]
    k3_cols = tum_num
    atn_cols = list(atn_df.columns)
    print(f"  Klinik kolon sayilari: K2={len(k2_cols)}, K3={len(k3_cols)}, K4_ATN={len(atn_cols)}", flush=True)

    tum = []
    for gorev in ["smci_pmci", "uc_sinif"]:
        print(f"\n{'='*72}\n  DENEY 13.5 (K4 AT(N) Biyobelirtec Multimodal): {gorev}\n{'='*72}", flush=True)
        cv_df, test_df, y_cv, y_te, n_sinif = bolme_yukle(gorev, args.bolme_dizini)
        has_test = len(test_df) > 0
        val_kat = cv_df["val_kat"].values

        mr_oof, mr_te, mr_adlar = _mr_olasiliklari_topla(gorev, args.cikti_dizini, len(cv_df), len(test_df))
        print(f"  Dahil edilen Yalniz-MR modelleri ({len(mr_adlar)}): {mr_adlar}", flush=True)

        cv_sids = cv_df["Subject ID"].astype(str)
        te_sids = test_df["Subject ID"].astype(str)

        X_k2_cv = klinik_df.reindex(cv_sids)[k2_cols].to_numpy(dtype=np.float32)
        X_k2_te = klinik_df.reindex(te_sids)[k2_cols].to_numpy(dtype=np.float32)
        X_k3_cv = klinik_df.reindex(cv_sids)[k3_cols].to_numpy(dtype=np.float32)
        X_k3_te = klinik_df.reindex(te_sids)[k3_cols].to_numpy(dtype=np.float32)
        X_atn_cv = atn_df.reindex(cv_sids)[atn_cols].to_numpy(dtype=np.float32)
        X_atn_te = atn_df.reindex(te_sids)[atn_cols].to_numpy(dtype=np.float32)

        senaryolar = [
            ("Yalniz_MR_Deney13_Topluluk", mr_oof, mr_te),
            ("Yalniz_ATN_Biyobelirtec", X_atn_cv, X_atn_te),
            ("MR_Deney13_plus_ATN", np.hstack([mr_oof, X_atn_cv]), np.hstack([mr_te, X_atn_te])),
            ("K2_MMSE_CDRSB_Haric_MR", np.hstack([mr_oof, X_k2_cv]), np.hstack([mr_te, X_k2_te])),
            ("K2_plus_ATN_MMSE_CDRSB_Haric", np.hstack([mr_oof, X_k2_cv, X_atn_cv]), np.hstack([mr_te, X_k2_te, X_atn_te])),
            ("K3_Tam_Klinik_MR", np.hstack([mr_oof, X_k3_cv]), np.hstack([mr_te, X_k3_te])),
            ("K4_Tam_Multimodal_MR_Klinik_ATN", np.hstack([mr_oof, X_k3_cv, X_atn_cv]), np.hstack([mr_te, X_k3_te, X_atn_te])),
        ]

        for ad, Xc, Xt in senaryolar:
            if Xc.shape[1] == 0:
                continue
            oof, te_p = _tablo_siniflandir(Xc, Xt, y_cv, val_kat, n_sinif, tohum=args.tohum)
            np.save(args.cikti_dizini / f"oof_k4_{gorev}_{ad}.npy", oof)
            np.save(args.cikti_dizini / f"test_k4_{gorev}_{ad}.npy", te_p)

            satir = olasilik_satir_metrik(gorev, ad, y_cv, oof, y_te, te_p, n_sinif)
            tum.append(satir)
            print(f"  >> {ad:34s} | OOF F1={satir['oof_f1']:.4f} AUC={satir['oof_auc']:.4f} | Test F1={satir['test_f1']:.4f} AUC={satir['test_auc']:.4f}", flush=True)

    df_out = pd.DataFrame(tum)
    out_csv = args.cikti_dizini / "sonuc_5_k4_atn_biyobelirtec.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"\n[TAMAM] K4 AT(N) sonuclari kaydedildi: {out_csv}", flush=True)
    print(df_out.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
