# -*- coding: utf-8 -*-
r"""
egit_hibrit_catboost_k4.py — Deney 14 (Yontem 3 & 4):
  - Yontem 3 (Teknofest Rapor 1 & 2 ilhamli):
      MedicalNet3D-Sym4Ch (128-d) + ConvNeXt-Tiny 2.5D MIL (128-d) = 256-d derin MR gommesi
      -> Sizintisiz CV-ici mRMR (Minimum Redundancy Maximum Relevance, K=40)
      -> CatBoost + LightGBM + LogReg hibrit siniflandirici
      -> K0..K3 klinik ve K4 AT(N) biyobelirtec (CSF + Amyloid/Tau PET + Plazma p-Tau217) fuzyonu.
  - Yontem 4:
      Cok-merkezli genelleme kirilimi: 1.5T vs 3.0T ve SIEMENS vs GE vs PHILIPS alt-grup analizi.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

from catboost import CatBoostClassifier
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.feature_selection import f_classif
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
from adni_egitim.deneyler.deney13_ileri_yontemler.egit_k4_biyobelirtec import atn_tablosu_olustur  # noqa: E402
from adni_egitim.deneyler.deney13_ileri_yontemler.ortak_deney13 import (  # noqa: E402
    ADNI_ROOT,
    bolme_yukle,
    olasilik_satir_metrik,
)

VARSAYILAN_BOLME_V2 = ADNI_ROOT / "cache_tam_v2"
VARSAYILAN_CIKTI_D14 = KOK / "adni_egitim" / "cikti" / "deney14_tam_kohort_ve_teknofest"


def mrmr_sec(X_tr: np.ndarray, y_tr: np.ndarray, k: int = 40) -> np.ndarray:
    """
    Hizli sizintisiz FCQ-mRMR (F-test Relevance / Mean Abs Correlation Redundancy).
    Yalnizca egitim katinda (X_tr, y_tr) calisir; secilen k sutun indeksini dondurur.
    """
    n_feat = X_tr.shape[1]
    k = min(k, n_feat)
    if k == n_feat:
        return np.arange(n_feat)

    # NaN/sabit sutun guvenligi
    X_clean = np.nan_to_num(X_tr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float64)
    stds = X_clean.std(axis=0)
    valid = stds > 1e-8
    f_vals = np.zeros(n_feat, dtype=np.float64)
    if valid.any():
        fv, _ = f_classif(X_clean[:, valid], y_tr)
        f_vals[valid] = np.nan_to_num(fv, nan=0.0, posinf=0.0, neginf=0.0)

    # Standartlastirilmis matris -> hizli korelasyon
    Z = np.zeros_like(X_clean)
    Z[:, valid] = (X_clean[:, valid] - X_clean[:, valid].mean(axis=0)) / stds[valid]

    secilen = [int(np.argmax(f_vals))]
    aday = set(range(n_feat)) - set(secilen)
    corr_sum = np.zeros(n_feat, dtype=np.float64)
    N = float(len(X_clean))

    for step in range(1, k):
        son = secilen[-1]
        c_yeni = np.abs((Z.T @ Z[:, son]) / max(N, 1.0))
        corr_sum += c_yeni
        mean_corr = corr_sum / float(step)
        en_iyi_i, en_iyi_sk = -1, -1e18
        for i in aday:
            sk = f_vals[i] / (mean_corr[i] + 1e-3)
            if sk > en_iyi_sk:
                en_iyi_sk = sk
                en_iyi_i = i
        secilen.append(en_iyi_i)
        aday.remove(en_iyi_i)

    return np.array(secilen, dtype=np.int64)


def _hibrit_catboost_cv(X_cv: np.ndarray, X_te: np.ndarray | None, y_cv: np.ndarray,
                        val_kat: np.ndarray, n_sinif: int,
                        mrmr_k: int | None = None, mrmr_bitis: int | None = None,
                        tohum: int = 42) -> tuple[np.ndarray, np.ndarray | None]:
    """
    CatBoost + LightGBM + LogReg hibrit siniflandirici.
    mrmr_k ve mrmr_bitis verilirse ilk [0:mrmr_bitis] derin gomme sutunlarinda CV-ici mRMR uygular,
    kalan klinik/AT(N) sutunlarini eksiksiz korur!
    """
    oof = np.zeros((len(y_cv), n_sinif), dtype=np.float32)
    has_test = X_te is not None and len(X_te) > 0
    te_p = np.zeros((len(X_te), n_sinif), dtype=np.float32) if has_test else None
    katlar = sorted(np.unique(val_kat))

    for kat in katlar:
        tr_m = (val_kat != kat)
        va_m = (val_kat == kat)

        Xtr, Xva = X_cv[tr_m], X_cv[va_m]
        Xte = X_te if has_test else None

        if mrmr_k is not None and mrmr_bitis is not None and mrmr_bitis > mrmr_k:
            sec = mrmr_sec(Xtr[:, :mrmr_bitis], y_cv[tr_m], k=mrmr_k)
            kalan = np.arange(mrmr_bitis, Xtr.shape[1])
            idx = np.concatenate([sec, kalan])
            Xtr = Xtr[:, idx]
            Xva = Xva[:, idx]
            if has_test:
                Xte = Xte[:, idx]

        # 1) CatBoost (NaN dogal destekli, dengeli agirlikli, 4 thread)
        cb = CatBoostClassifier(
            iterations=350,
            learning_rate=0.035,
            depth=5,
            l2_leaf_reg=5.0,
            auto_class_weights="Balanced",
            loss_function="MultiClass" if n_sinif == 3 else "Logloss",
            random_seed=tohum + int(kat),
            thread_count=2,
            verbose=0,
        )
        cb.fit(Xtr, y_cv[tr_m])
        p_va_cb = cb.predict_proba(Xva)
        p_te_cb = cb.predict_proba(Xte) if has_test else None

        # 2) LightGBM (4 thread)
        if n_sinif == 2:
            clf = lgb.LGBMClassifier(
                n_estimators=240, learning_rate=0.03, num_leaves=15, min_child_samples=15,
                subsample=0.8, colsample_bytree=0.75, class_weight="balanced",
                n_jobs=2, random_state=tohum + int(kat), verbose=-1,
            )
        else:
            clf = lgb.LGBMClassifier(
                objective="multiclass", num_class=3, n_estimators=240, learning_rate=0.03,
                num_leaves=15, min_child_samples=15, subsample=0.8, colsample_bytree=0.75,
                class_weight="balanced", n_jobs=2, random_state=tohum + int(kat), verbose=-1,
            )
        clf.fit(Xtr, y_cv[tr_m])
        p_va_lgb = clf.predict_proba(Xva)
        p_te_lgb = clf.predict_proba(Xte) if has_test else None

        # 3) L2 LogReg
        imp = SimpleImputer(strategy="median")
        scl = StandardScaler()
        Xtr_s = scl.fit_transform(imp.fit_transform(Xtr))
        Xva_s = scl.transform(imp.transform(Xva))
        Xte_s = scl.transform(imp.transform(Xte)) if has_test else None
        lr = LogisticRegression(C=0.2, class_weight="balanced", max_iter=1000, random_state=tohum + int(kat))
        lr.fit(Xtr_s, y_cv[tr_m])
        p_va_lr = lr.predict_proba(Xva_s)
        p_te_lr = lr.predict_proba(Xte_s) if has_test else None

        oof[va_m] = 0.45 * p_va_cb + 0.35 * p_va_lgb + 0.20 * p_va_lr
        if has_test:
            te_p += (0.45 * p_te_cb + 0.35 * p_te_lgb + 0.20 * p_te_lr) / len(katlar)

    return oof, te_p


def _altgrup_kirilimi(test_df: pd.DataFrame, y_te: np.ndarray, p_te: np.ndarray,
                      y_cv: np.ndarray, p_oof: np.ndarray, n_sinif: int,
                      gorev: str, model_adi: str) -> list[dict]:
    """Yontem 4: 1.5T vs 3.0T ve SIEMENS vs GE vs PHILIPS alt-grup genelleme analizi."""
    satirlar = []
    if n_sinif == 3:
        w = oof_carpan_ara_bf1(y_cv, p_oof)
        p_te_w = p_te * w[None, :]
        p_te_w = p_te_w / np.maximum(p_te_w.sum(axis=1, keepdims=True), 1e-8)
    else:
        esik = val_esik_bul(y_cv, p_oof[:, 1])

    def _vendor_norm(v):
        s = str(v).upper()
        if "SIEMENS" in s:
            return "SIEMENS"
        if "GE" in s:
            return "GE"
        if "PHILIPS" in s:
            return "PHILIPS"
        return "OTHER"

    df_t = test_df.copy()
    df_t["_field"] = df_t["field"].astype(str).map(lambda x: "3.0T" if "3" in x else "1.5T")
    df_t["_vendor"] = df_t["vendor"].map(_vendor_norm)

    for kol, ad_pref in [("_field", "Alan"), ("_vendor", "Uretici")]:
        for grp in sorted(df_t[kol].unique()):
            m = (df_t[kol].values == grp)
            if int(m.sum()) < 10 or len(np.unique(y_te[m])) < n_sinif:
                continue
            if n_sinif == 3:
                met = dengeli_metrik_hesapla(y_te[m], p_te_w[m])
                f1_v, auc_v, bacc_v = met["f1"], met["auc"], met["bacc"]
            else:
                met = ikili_metrik_hesapla(y_te[m], p_te[m, 1], esik)
                f1_v, auc_v, bacc_v = met["f1"], met["auc"], met["bacc"]
            satirlar.append({
                "gorev": gorev,
                "model": model_adi,
                "kirilim": f"{ad_pref}:{grp}",
                "n": int(m.sum()),
                "test_f1": round(float(f1_v), 4),
                "test_auc": round(float(auc_v), 4),
                "test_bacc": round(float(bacc_v), 4),
            })
    return satirlar


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bolme-dizini", type=Path, default=VARSAYILAN_BOLME_V2)
    ap.add_argument("--cikti-dizini", type=Path, default=VARSAYILAN_CIKTI_D14)
    ap.add_argument("--mrmr-k", type=int, default=40)
    ap.add_argument("--tohum", type=int, default=42)
    args = ap.parse_args()

    cdir = args.cikti_dizini
    mf = pd.read_csv(args.bolme_dizini / "manifest_tam_15t_3t.csv")
    klinik_df = pd.read_csv(args.bolme_dizini / "adnimerge_tam_klinik.csv").set_index("Subject ID")
    atn_df = atn_tablosu_olustur(mf)

    haric_k2 = {"MMSCORE", "MMSE", "CDRSB", "DX", "DIAGNOSIS", "label"}
    tum_num = [c for c in klinik_df.columns if pd.api.types.is_numeric_dtype(klinik_df[c])]
    k2_cols = [c for c in tum_num if c not in haric_k2]
    k3_cols = tum_num
    atn_cols = list(atn_df.columns)

    tum_sonuc = []
    tum_kirilim = []

    for gorev in ["smci_pmci", "uc_sinif"]:
        print(f"\n{'='*72}\n  DENEY 14.5 (mRMR Derin Gomme + CatBoost + K4 AT(N)): {gorev}\n{'='*72}", flush=True)
        cv_df, test_df, y_cv, y_te, n_sinif = bolme_yukle(gorev, args.bolme_dizini)
        val_kat = cv_df["val_kat"].values

        # 1) Olasiliklar (MedNet3D-Sym + ConvNeXt-MIL + VBM-ComBat)
        prob_oof_l, prob_te_l, p_ad = [], [], []
        for ad, po, pt in [
            ("MedNet3D_Sym", cdir / f"oof_mednet_sym_{gorev}.npy", cdir / f"test_mednet_sym_{gorev}.npy"),
            ("ConvNeXt_MIL", cdir / f"oof_convnext_{gorev}.npy", cdir / f"test_convnext_{gorev}.npy"),
            ("VBM_Kov", cdir / f"oof_combat_{gorev}_Baseline_KovaryatArtikV2.npy", cdir / f"test_combat_{gorev}_Baseline_KovaryatArtikV2.npy"),
            ("VBM_ComBat", cdir / f"oof_combat_{gorev}_KovaryatArtikV2_plus_ComBatCV.npy", cdir / f"test_combat_{gorev}_KovaryatArtikV2_plus_ComBatCV.npy"),
        ]:
            if po.exists() and pt.exists():
                prob_oof_l.append(np.load(po))
                prob_te_l.append(np.load(pt))
                p_ad.append(ad)
        P_oof = np.hstack(prob_oof_l).astype(np.float32)
        P_te = np.hstack(prob_te_l).astype(np.float32)

        # 2) Derin Gomme Vektorleri (128 + 128 = 256)
        emb_oof_l, emb_te_l, e_ad = [], [], []
        for ad, eo, et in [
            ("MedNet3D_Sym_Emb", cdir / f"oof_emb_mednet_sym_{gorev}.npy", cdir / f"test_emb_mednet_sym_{gorev}.npy"),
            ("ConvNeXt_MIL_Emb", cdir / f"oof_emb_convnext_{gorev}.npy", cdir / f"test_emb_convnext_{gorev}.npy"),
        ]:
            if eo.exists() and et.exists():
                emb_oof_l.append(np.load(eo))
                emb_te_l.append(np.load(et))
                e_ad.append(ad)
        E_oof = np.hstack(emb_oof_l).astype(np.float32) if emb_oof_l else np.zeros((len(cv_df), 0), dtype=np.float32)
        E_te = np.hstack(emb_te_l).astype(np.float32) if emb_te_l else np.zeros((len(test_df), 0), dtype=np.float32)
        n_emb = E_oof.shape[1]
        print(f"  Olasilik kaynaklari ({len(p_ad)}): {p_ad} | Derin gomme boyutu={n_emb} ({e_ad})", flush=True)

        cv_sids = cv_df["Subject ID"].astype(str)
        te_sids = test_df["Subject ID"].astype(str)
        X_k2_cv = klinik_df.reindex(cv_sids)[k2_cols].to_numpy(dtype=np.float32)
        X_k2_te = klinik_df.reindex(te_sids)[k2_cols].to_numpy(dtype=np.float32)
        X_k3_cv = klinik_df.reindex(cv_sids)[k3_cols].to_numpy(dtype=np.float32)
        X_k3_te = klinik_df.reindex(te_sids)[k3_cols].to_numpy(dtype=np.float32)
        X_atn_cv = atn_df.reindex(cv_sids)[atn_cols].to_numpy(dtype=np.float32)
        X_atn_te = atn_df.reindex(te_sids)[atn_cols].to_numpy(dtype=np.float32)

        senaryolar = [
            ("Yalniz_MR_Olasilik_CatBoost", P_oof, P_te, None, None),
            ("Yalniz_MR_DerinGomme_mRMR_CatBoost", np.hstack([E_oof, P_oof]), np.hstack([E_te, P_te]), args.mrmr_k, n_emb),
            ("MR_DerinGomme_mRMR_plus_ATN", np.hstack([E_oof, P_oof, X_atn_cv]), np.hstack([E_te, P_te, X_atn_te]), args.mrmr_k, n_emb),
            ("K2_MMSE_CDRSB_Haric_DerinGomme", np.hstack([E_oof, P_oof, X_k2_cv]), np.hstack([E_te, P_te, X_k2_te]), args.mrmr_k, n_emb),
            ("K2_plus_ATN_DerinGomme_CatBoost", np.hstack([E_oof, P_oof, X_k2_cv, X_atn_cv]), np.hstack([E_te, P_te, X_k2_te, X_atn_te]), args.mrmr_k, n_emb),
            ("K3_Tam_Klinik_DerinGomme", np.hstack([E_oof, P_oof, X_k3_cv]), np.hstack([E_te, P_te, X_k3_te]), args.mrmr_k, n_emb),
            ("K4_Tam_Multimodal_mRMR_CatBoost", np.hstack([E_oof, P_oof, X_k3_cv, X_atn_cv]), np.hstack([E_te, P_te, X_k3_te, X_atn_te]), args.mrmr_k, n_emb),
        ]

        for ad, Xc, Xt, mk, mb in senaryolar:
            oof, te_p = _hibrit_catboost_cv(Xc, Xt, y_cv, val_kat, n_sinif, mrmr_k=mk, mrmr_bitis=mb, tohum=args.tohum)
            np.save(cdir / f"oof_d14_{gorev}_{ad}.npy", oof)
            np.save(cdir / f"test_d14_{gorev}_{ad}.npy", te_p)
            satir = olasilik_satir_metrik(gorev, ad, y_cv, oof, y_te, te_p, n_sinif)
            tum_sonuc.append(satir)
            print(f"  >> {ad:36s} | OOF F1={satir['oof_f1']:.4f} AUC={satir['oof_auc']:.4f} | Test F1={satir['test_f1']:.4f} AUC={satir['test_auc']:.4f}", flush=True)

            if ad in ("Yalniz_MR_DerinGomme_mRMR_CatBoost", "MR_DerinGomme_mRMR_plus_ATN", "K4_Tam_Multimodal_mRMR_CatBoost"):
                tum_kirilim.extend(_altgrup_kirilimi(test_df, y_te, te_p, y_cv, oof, n_sinif, gorev, ad))

    df_s = pd.DataFrame(tum_sonuc)
    df_k = pd.DataFrame(tum_kirilim)
    df_s.to_csv(cdir / "sonuc_4_hibrit_mrmr_catboost_k4.csv", index=False)
    df_k.to_csv(cdir / "alan_ve_uretici_kirilimi_deney14.csv", index=False)
    print("\n[TAMAM] Hibrit mRMR+CatBoost+K4 sonuclari kaydedildi.", flush=True)
    print(df_s.to_string(index=False), flush=True)
    print("\n[KIRILIM] 1.5T vs 3.0T & Uretici Genelleme:", flush=True)
    print(df_k.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
