# -*- coding: utf-8 -*-
"""
combat_harmonize_ve_vbm.py — Deney 13 (Bolum 1):
Sizintisiz CV-ici Ampirik Bayesyen ComBat Harmonizasyonu (Johnson et al. 2007 / Fortin et al. 2018):
  - Batch degiskeni: field_strength x vendor (orn. 1.5T_SIEMENS, 3.0T_GE, 3.0T_PHILIPS, ...)
  - Korunan biyolojik kovaryatlar: Age, Sex, TIV (tani etiketi kesinlikle kullanilmaz -> 0 sizinti)
  - Train fold uzerinde fit (gamma*, delta*), Val ve Test fold uzerinde out-of-sample transform.
  - Kiyaslamanin yapildigi iki senaryo:
      1) Deney 11 Birlesik Veri (N=2215): VBM-SVM (KovaryatArtikV2 vs ComBatCV vs Kovaryat+ComBat)
         gorevler: sCN/cAD, sMCI/pMCI, CN/MCI/AD
      2) Sifir-Atis 1.5T -> 3.0T Dis Testi: 1.5T'de egitilen VBM-SVM'in 3T uzerinde
         Ham/Artik vs ComBat-Aligned (etiketsiz 3T batch istatistigiyle) performansi.
"""
from __future__ import annotations

import argparse
import gc
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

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
)
from adni_egitim.deneyler.deney6_smci_pmci_mni_v4.egit_v5_longitudinal import (  # noqa: E402
    ikili_metrik_hesapla,
    val_esik_bul,
)
from adni_egitim.deneyler.deney11_tam_veri_15t_3t.egit_v9_tam_yalniz_mr import (  # noqa: E402
    KovaryatArtikModeliV2,
    VARSAYILAN_GM_3T,
    VARSAYILAN_GM_714,
    VARSAYILAN_T1_3T,
    VARSAYILAN_T1_714,
    _topla,
)

from adni_egitim.deneyler.deney13_ileri_yontemler.ortak_deney13 import (  # noqa: E402
    VARSAYILAN_CIKTI,
    VARSAYILAN_GM_3T,
    VARSAYILAN_GM_714,
    VARSAYILAN_T1_3T,
    VARSAYILAN_T1_714,
    bolme_yukle,
    olasilik_satir_metrik,
)

VARSAYILAN_BOLME = VARSAYILAN_T1_3T


def _batch_etiketleri(df: pd.DataFrame) -> np.ndarray:
    field = df["field"].astype(str).str.strip().values if "field" in df.columns else np.full(len(df), "3.0T")
    vendor = df["vendor"].astype(str).str.upper().str.strip().values if "vendor" in df.columns else np.full(len(df), "SIEMENS")
    out = []
    for f, v in zip(field, vendor):
        if "GE" in v:
            vn = "GE"
        elif "PHILIPS" in v:
            vn = "PHILIPS"
        elif "SIEMENS" in v:
            vn = "SIEMENS"
        else:
            vn = "OTHER"
        fn = "3T" if "3" in f else "1.5T"
        out.append(f"{fn}_{vn}")
    return np.array(out, dtype=object)


def _biyolojik_matris(df: pd.DataFrame, tiv_arr: np.ndarray) -> np.ndarray:
    """ComBat'in koruyacagi biyolojik kovaryatlar (Age, Sex, TIV) — tani etiketi YOK."""
    age = pd.to_numeric(df["Age"], errors="coerce").fillna(73.0).values.astype(np.float64)
    sex = (df["Sex"].astype(str).str.upper().str.startswith("M")).astype(np.float64).values
    tiv = np.asarray(tiv_arr, dtype=np.float64)
    return np.column_stack([age, sex, tiv])


class ComBatCV:
    """
    Sizintisiz Out-of-Sample Ampirik Bayesyen ComBat (Fortin et al., NeuroImage 2018).
    """

    def __init__(self, min_batch_size: int = 8, eps: float = 1e-6):
        self.min_batch_size = min_batch_size
        self.eps = eps
        self.bio_mean_: np.ndarray | None = None
        self.bio_std_: np.ndarray | None = None
        self.grand_mean_: np.ndarray | None = None
        self.beta_bio_: np.ndarray | None = None
        self.var_pooled_: np.ndarray | None = None
        self.gamma_star_: dict[str, np.ndarray] = {}
        self.delta_star_: dict[str, np.ndarray] = {}
        self.batch_map_: dict[str, str] = {}

    def _stand_bio(self, bio: np.ndarray, fit: bool = False) -> np.ndarray:
        if fit:
            self.bio_mean_ = bio.mean(axis=0)
            self.bio_std_ = np.where(bio.std(axis=0) > 1e-8, bio.std(axis=0), 1.0)
        return (bio - self.bio_mean_) / self.bio_std_

    @staticmethod
    def _it_sol(sdat: np.ndarray, g_hat: np.ndarray, d_hat: np.ndarray,
                g_bar: float, t2: float, a_prior: float, b_prior: float,
                conv: float = 1e-4, max_iter: int = 50) -> tuple[np.ndarray, np.ndarray]:
        n = sdat.shape[0]
        g_old = g_hat.copy()
        d_old = d_hat.copy()
        for _ in range(max_iter):
            g_new = (t2 * n * g_hat + d_old * g_bar) / np.maximum(t2 * n + d_old, 1e-8)
            sum2 = np.sum((sdat - g_new[None, :]) ** 2, axis=0)
            d_new = (0.5 * sum2 + b_prior) / max(0.5 * n + a_prior - 1.0, 1.0)
            d_new = np.clip(d_new, 0.05, 20.0)
            chg = max(
                float(np.max(np.abs(g_new - g_old) / np.maximum(np.abs(g_old), 1e-6))),
                float(np.max(np.abs(d_new - d_old) / np.maximum(np.abs(d_old), 1e-6))),
            )
            g_old, d_old = g_new, d_new
            if chg < conv:
                break
        return g_old, d_old

    def fit(self, X: np.ndarray, batch: np.ndarray, bio: np.ndarray) -> "ComBatCV":
        X = np.asarray(X, dtype=np.float64)
        N, P = X.shape
        bio_s = self._stand_bio(bio, fit=True)

        uniq, cnts = np.unique(batch, return_counts=True)
        valid_batches = [str(u) for u, c in zip(uniq, cnts) if c >= self.min_batch_size]
        if len(valid_batches) < 2:
            valid_batches = [str(u) for u in uniq]
        self.batch_map_ = {}
        b_clean = np.empty(N, dtype=object)
        for i, b in enumerate(batch):
            bs = str(b)
            if bs in valid_batches:
                b_clean[i] = bs
                self.batch_map_[bs] = bs
            else:
                pref = bs.split("_")[0]
                cands = [vb for vb in valid_batches if vb.startswith(pref)]
                tgt = cands[0] if cands else valid_batches[0]
                b_clean[i] = tgt
                self.batch_map_[bs] = tgt

        batches = sorted(set(b_clean.tolist()))
        B = len(batches)
        batch_design = np.zeros((N, B), dtype=np.float64)
        for j, b in enumerate(batches):
            batch_design[b_clean == b, j] = 1.0

        design = np.hstack([batch_design, bio_s])
        reg = 1e-4 * np.eye(design.shape[1])
        B_hat = np.linalg.solve(design.T @ design + reg, design.T @ X)

        n_b = batch_design.sum(axis=0)
        self.grand_mean_ = (n_b / N) @ B_hat[:B, :]
        self.beta_bio_ = B_hat[B:, :]

        resid = X - design @ B_hat
        self.var_pooled_ = np.mean(resid ** 2, axis=0) + self.eps
        sd_pooled = np.sqrt(self.var_pooled_)

        stand_mean = self.grand_mean_[None, :] + bio_s @ self.beta_bio_
        s_data = (X - stand_mean) / sd_pooled[None, :]

        self.gamma_star_ = {}
        self.delta_star_ = {}
        for b in batches:
            idx = (b_clean == b)
            sdat_b = s_data[idx]
            g_hat = sdat_b.mean(axis=0)
            d_hat = sdat_b.var(axis=0, ddof=1) + self.eps
            g_bar = float(np.mean(g_hat))
            t2 = float(np.var(g_hat, ddof=1) + self.eps)
            m_d = float(np.mean(d_hat))
            s2_d = float(np.var(d_hat, ddof=1) + self.eps)
            a_prior = (2.0 * s2_d + m_d ** 2) / max(s2_d, 1e-6)
            b_prior = (m_d * s2_d + m_d ** 3) / max(s2_d, 1e-6)
            g_s, d_s = self._it_sol(sdat_b, g_hat, d_hat, g_bar, t2, a_prior, b_prior)
            self.gamma_star_[b] = g_s
            self.delta_star_[b] = d_s

        return self

    def transform(self, X: np.ndarray, batch: np.ndarray, bio: np.ndarray,
                  adapt_unseen_batches: bool = False) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        bio_s = self._stand_bio(bio, fit=False)
        sd_pooled = np.sqrt(self.var_pooled_)
        stand_mean = self.grand_mean_[None, :] + bio_s @ self.beta_bio_
        s_data = (X - stand_mean) / sd_pooled[None, :]

        out = np.empty_like(X, dtype=np.float64)
        b_arr = np.array([str(b) for b in batch], dtype=object)

        for b_raw in sorted(set(b_arr.tolist())):
            idx = (b_arr == b_raw)
            mapped = self.batch_map_.get(b_raw, None)
            if mapped is not None and mapped in self.gamma_star_:
                g_s = self.gamma_star_[mapped]
                d_s = self.delta_star_[mapped]
            elif adapt_unseen_batches and int(idx.sum()) >= self.min_batch_size:
                sdat_b = s_data[idx]
                g_hat = sdat_b.mean(axis=0)
                d_hat = sdat_b.var(axis=0, ddof=1) + self.eps
                g_bar = float(np.mean(g_hat))
                t2 = float(np.var(g_hat, ddof=1) + self.eps)
                m_d = float(np.mean(d_hat))
                s2_d = float(np.var(d_hat, ddof=1) + self.eps)
                a_prior = (2.0 * s2_d + m_d ** 2) / max(s2_d, 1e-6)
                b_prior = (m_d * s2_d + m_d ** 3) / max(s2_d, 1e-6)
                g_s, d_s = self._it_sol(sdat_b, g_hat, d_hat, g_bar, t2, a_prior, b_prior)
            else:
                g_s = np.zeros(X.shape[1], dtype=np.float64)
                d_s = np.ones(X.shape[1], dtype=np.float64)

            adj = (s_data[idx] - g_s[None, :]) / np.sqrt(np.maximum(d_s, 0.05))[None, :]
            out[idx] = adj * sd_pooled[None, :] + stand_mean[idx]
        return out.astype(np.float32)


def _vbm_svm_degerlendir(V_tr: np.ndarray, R_tr: np.ndarray,
                         V_va: np.ndarray, R_va: np.ndarray,
                         V_te: np.ndarray | None, R_te: np.ndarray | None,
                         y_tr: np.ndarray, n_sinif: int,
                         pca_bilesen: int = 160, tohum: int = 42) -> tuple[np.ndarray, np.ndarray | None]:
    """VBM (3D GM/CSF PCA + Linear/RBF SVM + LogReg + 36 ROI LGBM)."""
    n_pca = min(pca_bilesen, V_tr.shape[0] - 2, V_tr.shape[1] - 1)
    olcek_v = StandardScaler()
    V_tr_s = olcek_v.fit_transform(V_tr)
    V_va_s = olcek_v.transform(V_va)
    V_te_s = olcek_v.transform(V_te) if V_te is not None else None

    pca = PCA(n_components=n_pca, svd_solver="randomized", random_state=tohum)
    Z_tr = pca.fit_transform(V_tr_s)
    Z_va = pca.transform(V_va_s)
    Z_te = pca.transform(V_te_s) if V_te_s is not None else None

    olcek_r = StandardScaler()
    R_tr_s = olcek_r.fit_transform(R_tr)
    R_va_s = olcek_r.transform(R_va)
    R_te_s = olcek_r.transform(R_te) if R_te is not None else None

    X_tr_lin = np.hstack([Z_tr, R_tr_s])
    X_va_lin = np.hstack([Z_va, R_va_s])
    X_te_lin = np.hstack([Z_te, R_te_s]) if Z_te is not None else None

    svm = SVC(kernel="rbf", C=1.5, class_weight="balanced", probability=True, random_state=tohum)
    svm.fit(X_tr_lin, y_tr)
    p_va_svm = svm.predict_proba(X_va_lin)
    p_te_svm = svm.predict_proba(X_te_lin) if X_te_lin is not None else None

    lr = LogisticRegression(C=0.25, class_weight="balanced", max_iter=1000, random_state=tohum)
    lr.fit(X_tr_lin, y_tr)
    p_va_lr = lr.predict_proba(X_va_lin)
    p_te_lr = lr.predict_proba(X_te_lin) if X_te_lin is not None else None

    X_tr_lgb = np.hstack([R_tr_s, Z_tr[:, :32]])
    X_va_lgb = np.hstack([R_va_s, Z_va[:, :32]])
    X_te_lgb = np.hstack([R_te_s, Z_te[:, :32]]) if Z_te is not None else None
    if n_sinif == 2:
        clf = lgb.LGBMClassifier(
            n_estimators=220, learning_rate=0.03, num_leaves=15,
            subsample=0.8, colsample_bytree=0.7, class_weight="balanced",
            n_jobs=4, random_state=tohum, verbose=-1,
        )
    else:
        clf = lgb.LGBMClassifier(
            objective="multiclass", num_class=3, n_estimators=220,
            learning_rate=0.03, num_leaves=15, subsample=0.8,
            colsample_bytree=0.7, class_weight="balanced",
            n_jobs=4, random_state=tohum, verbose=-1,
        )
    clf.fit(X_tr_lgb, y_tr)
    p_va_lgb = clf.predict_proba(X_va_lgb)
    p_te_lgb = clf.predict_proba(X_te_lgb) if X_te_lgb is not None else None

    p_va = (0.45 * p_va_svm + 0.30 * p_va_lr + 0.25 * p_va_lgb).astype(np.float32)
    p_te = (0.45 * p_te_svm + 0.30 * p_te_lr + 0.25 * p_te_lgb).astype(np.float32) if p_te_svm is not None else None
    return p_va, p_te


def gorev_calistir(gorev: str, bolme_dizini: Path, cikti_dizini: Path,
                   t1_714: Path, gm_714: Path, t1_3t: Path, gm_3t: Path,
                   tohum: int = 42) -> list[dict]:
    print(f"\n{'='*72}\n  DENEY 13.1 (ComBatCV): {gorev}\n{'='*72}", flush=True)
    cv_df, test_df, y_cv, y_te, n_sinif = bolme_yukle(gorev, bolme_dizini)
    has_test = len(test_df) > 0

    t0 = time.time()
    vol_cv, roi_cv, tiv_cv = _topla(cv_df, t1_714, gm_714, t1_3t, gm_3t)
    if has_test:
        vol_te, roi_te, tiv_te = _topla(test_df, t1_714, gm_714, t1_3t, gm_3t)
    else:
        vol_te, roi_te, tiv_te = None, None, None

    V_cv_all = vol_cv.reshape(len(cv_df), -1)
    aktif_mask = (np.var(V_cv_all, axis=0) > 1e-6)
    V_cv_ham = V_cv_all[:, aktif_mask]
    V_te_ham = vol_te.reshape(len(test_df), -1)[:, aktif_mask] if has_test else None
    del vol_cv, vol_te, V_cv_all
    gc.collect()

    batch_cv = _batch_etiketleri(cv_df)
    batch_te = _batch_etiketleri(test_df) if has_test else None
    bio_cv = _biyolojik_matris(cv_df, tiv_cv)
    bio_te = _biyolojik_matris(test_df, tiv_te) if has_test else None
    print(f"  Veri hazir ({time.time()-t0:.1f}s): CV={len(cv_df)}, Test={len(test_df)}, aktif_voksel={V_cv_ham.shape[1]}, roi={roi_cv.shape[1]}", flush=True)
    print(f"  Batchler: {sorted(set(batch_cv.tolist()))}", flush=True)

    cn_ref_df_global = None
    if gorev == "smci_pmci":
        uc_cv, _, _, _, _ = bolme_yukle("uc_sinif", bolme_dizini)
        cn_ref_df_global = uc_cv[uc_cv["label"] == "CN"].reset_index(drop=True)
        cn_v_all, cn_r_all, cn_t_all = _topla(cn_ref_df_global, t1_714, gm_714, t1_3t, gm_3t)
        cn_v_ham = cn_v_all.reshape(len(cn_ref_df_global), -1)[:, aktif_mask]
        del cn_v_all
        gc.collect()

    yontemler = ["Baseline_KovaryatArtikV2", "ComBatCV_VBM", "KovaryatArtikV2_plus_ComBatCV"]
    hepsi_var = all(
        (cikti_dizini / f"oof_combat_{gorev}_{m}.npy").exists()
        and (not has_test or (cikti_dizini / f"test_combat_{gorev}_{m}.npy").exists())
        for m in yontemler
    )
    if hepsi_var:
        print(f"  [ATLA] {gorev} ComBatCV ciktilari zaten mevcut, diskten okunuyor.", flush=True)
        oof_dict = {m: np.load(cikti_dizini / f"oof_combat_{gorev}_{m}.npy") for m in yontemler}
        te_dict = {m: (np.load(cikti_dizini / f"test_combat_{gorev}_{m}.npy") if has_test else None) for m in yontemler}
    else:
        oof_dict = {m: np.zeros((len(cv_df), n_sinif), dtype=np.float32) for m in yontemler}
        te_dict = {m: (np.zeros((len(test_df), n_sinif), dtype=np.float32) if has_test else None) for m in yontemler}
        katlar = sorted(cv_df["val_kat"].unique())
        for kat in katlar:
            tr_mask = (cv_df["val_kat"].values != kat)
            va_mask = (cv_df["val_kat"].values == kat)
            df_tr = cv_df.iloc[tr_mask].reset_index(drop=True)
            df_va = cv_df.iloc[va_mask].reset_index(drop=True)

            if gorev == "smci_pmci":
                va_sids = set(df_va["Subject ID"].astype(str))
                te_sids = set(test_df["Subject ID"].astype(str)) if has_test else set()
                ok_cn = ~cn_ref_df_global["Subject ID"].astype(str).isin(va_sids | te_sids)
                cn_df_k = cn_ref_df_global.loc[ok_cn].reset_index(drop=True)
                cn_v_k = cn_v_ham[ok_cn.values]
                cn_r_k = cn_r_all[ok_cn.values]
                cn_t_k = cn_t_all[ok_cn.values]
            else:
                cn_m = (y_cv[tr_mask] == 0)
                cn_df_k = df_tr.loc[cn_m].reset_index(drop=True)
                cn_v_k = V_cv_ham[tr_mask][cn_m]
                cn_r_k = roi_cv[tr_mask][cn_m]
                cn_t_k = tiv_cv[tr_mask][cn_m]

            km_v = KovaryatArtikModeliV2(lam=2.0)
            km_v.fit(cn_v_k, cn_df_k, cn_t_k)
            km_r = KovaryatArtikModeliV2(lam=2.0)
            km_r.fit(cn_r_k, cn_df_k, cn_t_k)

            V_tr_art = km_v.transform(V_cv_ham[tr_mask], df_tr, tiv_cv[tr_mask])
            V_va_art = km_v.transform(V_cv_ham[va_mask], df_va, tiv_cv[va_mask])
            V_te_art = km_v.transform(V_te_ham, test_df, tiv_te) if has_test else None
            R_tr_art = km_r.transform(roi_cv[tr_mask], df_tr, tiv_cv[tr_mask])
            R_va_art = km_r.transform(roi_cv[va_mask], df_va, tiv_cv[va_mask])
            R_te_art = km_r.transform(roi_te, test_df, tiv_te) if has_test else None

            p_va1, p_te1 = _vbm_svm_degerlendir(
                V_tr_art, R_tr_art, V_va_art, R_va_art, V_te_art, R_te_art,
                y_cv[tr_mask], n_sinif, tohum=tohum + int(kat),
            )
            oof_dict["Baseline_KovaryatArtikV2"][va_mask] = p_va1
            if has_test:
                te_dict["Baseline_KovaryatArtikV2"] += p_te1 / len(katlar)

            cb_v = ComBatCV(min_batch_size=8).fit(V_cv_ham[tr_mask], batch_cv[tr_mask], bio_cv[tr_mask])
            cb_r = ComBatCV(min_batch_size=8).fit(roi_cv[tr_mask], batch_cv[tr_mask], bio_cv[tr_mask])
            V_tr_cb = cb_v.transform(V_cv_ham[tr_mask], batch_cv[tr_mask], bio_cv[tr_mask])
            V_va_cb = cb_v.transform(V_cv_ham[va_mask], batch_cv[va_mask], bio_cv[va_mask])
            V_te_cb = cb_v.transform(V_te_ham, batch_te, bio_te) if has_test else None
            R_tr_cb = cb_r.transform(roi_cv[tr_mask], batch_cv[tr_mask], bio_cv[tr_mask])
            R_va_cb = cb_r.transform(roi_cv[va_mask], batch_cv[va_mask], bio_cv[va_mask])
            R_te_cb = cb_r.transform(roi_te, batch_te, bio_te) if has_test else None

            p_va2, p_te2 = _vbm_svm_degerlendir(
                V_tr_cb, R_tr_cb, V_va_cb, R_va_cb, V_te_cb, R_te_cb,
                y_cv[tr_mask], n_sinif, tohum=tohum + int(kat),
            )
            oof_dict["ComBatCV_VBM"][va_mask] = p_va2
            if has_test:
                te_dict["ComBatCV_VBM"] += p_te2 / len(katlar)

            cb_vh = ComBatCV(min_batch_size=8).fit(V_tr_art, batch_cv[tr_mask], bio_cv[tr_mask])
            cb_rh = ComBatCV(min_batch_size=8).fit(R_tr_art, batch_cv[tr_mask], bio_cv[tr_mask])
            V_tr_hb = cb_vh.transform(V_tr_art, batch_cv[tr_mask], bio_cv[tr_mask])
            V_va_hb = cb_vh.transform(V_va_art, batch_cv[va_mask], bio_cv[va_mask])
            V_te_hb = cb_vh.transform(V_te_art, batch_te, bio_te) if has_test else None
            R_tr_hb = cb_rh.transform(R_tr_art, batch_cv[tr_mask], bio_cv[tr_mask])
            R_va_hb = cb_rh.transform(R_va_art, batch_cv[va_mask], bio_cv[va_mask])
            R_te_hb = cb_rh.transform(R_te_art, batch_te, bio_te) if has_test else None

            p_va3, p_te3 = _vbm_svm_degerlendir(
                V_tr_hb, R_tr_hb, V_va_hb, R_va_hb, V_te_hb, R_te_hb,
                y_cv[tr_mask], n_sinif, tohum=tohum + int(kat),
            )
            oof_dict["KovaryatArtikV2_plus_ComBatCV"][va_mask] = p_va3
            if has_test:
                te_dict["KovaryatArtikV2_plus_ComBatCV"] += p_te3 / len(katlar)

            print(f"  [Kat {kat}] tamamlandi.", flush=True)

    satirlar = []
    for m in yontemler:
        p_oof = oof_dict[m]
        p_te = te_dict[m]
        np.save(cikti_dizini / f"oof_combat_{gorev}_{m}.npy", p_oof)
        if has_test:
            np.save(cikti_dizini / f"test_combat_{gorev}_{m}.npy", p_te)
        satir = olasilik_satir_metrik(gorev, m, y_cv, p_oof, y_te, p_te, n_sinif)
        satirlar.append(satir)
        te_str = f"Test F1={satir['test_f1']:.4f} AUC={satir['test_auc']:.4f}" if has_test else "Test=N/A"
        print(f"  >> {m:32s} | OOF F1={satir['oof_f1']:.4f} AUC={satir['oof_auc']:.4f} | {te_str}", flush=True)

    return satirlar


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bolme-dizini", type=Path, default=VARSAYILAN_BOLME)
    ap.add_argument("--cikti-dizini", type=Path, default=VARSAYILAN_CIKTI)
    ap.add_argument("--t1-714", type=Path, default=VARSAYILAN_T1_714)
    ap.add_argument("--gm-714", type=Path, default=VARSAYILAN_GM_714)
    ap.add_argument("--t1-3t", type=Path, default=VARSAYILAN_T1_3T)
    ap.add_argument("--gm-3t", type=Path, default=VARSAYILAN_GM_3T)
    ap.add_argument("--tohum", type=int, default=42)
    args = ap.parse_args()

    args.cikti_dizini.mkdir(parents=True, exist_ok=True)
    tum = []
    for gorev in ["scn_cad", "smci_pmci", "uc_sinif"]:
        tum.extend(gorev_calistir(gorev, args.bolme_dizini, args.cikti_dizini,
                                  args.t1_714, args.gm_714, args.t1_3t, args.gm_3t, args.tohum))

    df_out = pd.DataFrame(tum)
    out_csv = args.cikti_dizini / "sonuc_1_combat_vbm.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"\n[TAMAM] ComBatCV sonuclari kaydedildi: {out_csv}", flush=True)
    print(df_out.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
