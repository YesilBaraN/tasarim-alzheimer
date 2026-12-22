# -*- coding: utf-8 -*-
r"""
adim1_vbm_roi_brainage.py — Deney 15 (Adim 1):
Tam Kohort (N=2692) uzerinde:
  1. 60-ozellikli hizali anatomik + L-R asimetri ROI cikartimi + 3x3x3 VBM GM/CSF ozeti (tek geciste onbelleklenir)
  2. Kuadratik CN-Yalniz Kovaryat Artigi (KovaryatArtikModeliV3: Age + Age^2 + Sex + TIV + Vendor + Field)
  3. Yalniz-MR VBM+ROI60 Akisi (Stream 3): PCA-LogReg + PCA-LinearSVC + ROI60-CatBoost + ROI60-LightGBM
     - Ayrica sMCI/pMCI icin denek-ayrik sCN/cAD sifir-atis AD-benzerlik skoru (0 sizinti!)
  4. Yalniz-MR Brain-Age Gap Tahmincisi (CN-yalniz RidgeCV + lineer yas-yanliligi duzeltmesi)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

from catboost import CatBoostClassifier
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

for _akis in (sys.stdout, sys.stderr):
    try:
        _akis.reconfigure(errors="replace")
    except Exception:
        pass

KOK = Path(__file__).resolve().parents[3]
if str(KOK) not in sys.path:
    sys.path.insert(0, str(KOK))

from adni_egitim.deneyler.deney15_yuksek_etki_iyilestirmeler.ortak_d15 import (  # noqa: E402
    KovaryatArtikModeliV3,
    VARSAYILAN_BOLME_V2,
    VARSAYILAN_CIKTI_D15,
    VARSAYILAN_GM_3T,
    VARSAYILAN_GM_714,
    bolme_yukle,
    gm_csf_yol_bul,
    olasilik_satir_metrik,
    roi_60_cikar,
)


def _vol_ve_roi_onbellek(
    sids: list[str],
    cache_yol: Path,
    gm_714: Path = VARSAYILAN_GM_714,
    gm_3t: Path = VARSAYILAN_GM_3T,
) -> dict[str, np.ndarray]:
    """
    Tum benzersiz denekler icin GM/CSF 3x3x3 blok ortalamali (2,32,37,32) VBM hacmi,
    60-boyutlu hizali anatomik ROI ve tiv_proxy degerlerini tek seferde cikarip saklar.
    """
    if cache_yol.exists():
        d = np.load(cache_yol, allow_pickle=False)
        cached_sids = list(d["sids"].astype(str))
        if set(sids).issubset(set(cached_sids)):
            print(f"[CACHE] Hazir VBM+ROI60 onbellegi yuklendi: {cache_yol} (N={len(cached_sids)})", flush=True)
            idx_map = {s: i for i, s in enumerate(cached_sids)}
            return {
                "idx_map": idx_map,
                "vols": d["vols"],      # (N, 2*32*37*32) float16
                "rois": d["rois"],      # (N, 60) float32
                "tivs": d["tivs"],      # (N,) float32
            }

    t0 = time.time()
    uniq = sorted(set(str(s) for s in sids))
    N = len(uniq)
    feat_dim = 2 * 32 * 37 * 32
    vols = np.empty((N, feat_dim), dtype=np.float16)
    rois = np.empty((N, 60), dtype=np.float32)
    tivs = np.empty(N, dtype=np.float32)

    print(f"[CACHE] {N} denek icin GM/CSF VBM (32x37x32) + ROI60 cikariliyor...", flush=True)
    for i, sid in enumerate(uniq):
        p = gm_csf_yol_bul(sid, gm_714, gm_3t)
        g = np.load(p)
        gm = g["gm"].astype(np.float32)
        csf = g["csf"].astype(np.float32)
        tivs[i] = float(g["tiv_proxy"])
        rois[i] = roi_60_cikar(gm, csf)
        # 96x112x96 -> 96x111x96 -> (32, 3, 37, 3, 32, 3) blok ortalamasi
        gm_ds = gm[:, :111, :].reshape(32, 3, 37, 3, 32, 3).mean(axis=(1, 3, 5))
        csf_ds = csf[:, :111, :].reshape(32, 3, 37, 3, 32, 3).mean(axis=(1, 3, 5))
        vols[i] = np.concatenate([gm_ds.ravel(), csf_ds.ravel()]).astype(np.float16)
        if (i + 1) % 500 == 0 or (i + 1) == N:
            print(f"  {i+1:4d}/{N} tamam ({time.time()-t0:.1f}s)", flush=True)

    cache_yol.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_yol, sids=np.array(uniq), vols=vols, rois=rois, tivs=tivs)
    print(f"[CACHE] Kaydedildi: {cache_yol} ({time.time()-t0:.1f}s)", flush=True)
    return {
        "idx_map": {s: i for i, s in enumerate(uniq)},
        "vols": vols,
        "rois": rois,
        "tivs": tivs,
    }


def _topla(df: pd.DataFrame, cache: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    idx = [cache["idx_map"][str(s)] for s in df["Subject ID"]]
    return (
        cache["vols"][idx].astype(np.float32),
        cache["rois"][idx].astype(np.float32),
        cache["tivs"][idx].astype(np.float32),
    )


def _vbm_roi_egit_tahmin(
    V_tr: np.ndarray,
    R_tr: np.ndarray,
    V_va: np.ndarray,
    R_va: np.ndarray,
    V_te: np.ndarray | None,
    R_te: np.ndarray | None,
    y_tr: np.ndarray,
    n_sinif: int,
    tohum: int = 42,
) -> tuple[np.ndarray, np.ndarray | None]:
    """
    4-model dengeli VBM+ROI60 toplulugu (tamamen egitim katinda fit edilir):
      0.35 PCA(180)+L2-LogReg + 0.25 PCA(180)+Calibrated LinearSVC +
      0.20 ROI60-CatBoost + 0.20 ROI60-LightGBM
    """
    has_te = V_te is not None and len(V_te) > 0
    n_comp = int(min(180, len(V_tr) - 2, V_tr.shape[1]))

    # 1) Voksel standartlastirma + PCA
    sc_v = StandardScaler()
    Vtr_s = sc_v.fit_transform(V_tr)
    Vva_s = sc_v.transform(V_va)
    Vte_s = sc_v.transform(V_te) if has_te else None

    pca = PCA(n_components=n_comp, svd_solver="randomized", random_state=tohum)
    Ztr = pca.fit_transform(Vtr_s)
    Zva = pca.transform(Vva_s)
    Zte = pca.transform(Vte_s) if has_te else None

    sc_r = StandardScaler()
    Rtr_s = sc_r.fit_transform(R_tr)
    Rva_s = sc_r.transform(R_va)
    Rte_s = sc_r.transform(R_te) if has_te else None

    # PCA + ROI birlesik dogrusal temsil
    Xtr_lin = np.hstack([Ztr, Rtr_s])
    Xva_lin = np.hstack([Zva, Rva_s])
    Xte_lin = np.hstack([Zte, Rte_s]) if has_te else None
    sc_l = StandardScaler()
    Xtr_lin = sc_l.fit_transform(Xtr_lin)
    Xva_lin = sc_l.transform(Xva_lin)
    if has_te:
        Xte_lin = sc_l.transform(Xte_lin)

    # Model 1: L2 LogisticRegression
    lr = LogisticRegression(
        C=0.05 if n_sinif == 3 else 0.08,
        class_weight="balanced",
        max_iter=1500,
        random_state=tohum,
    )
    lr.fit(Xtr_lin, y_tr)
    pva_lr = lr.predict_proba(Xva_lin)
    pte_lr = lr.predict_proba(Xte_lin) if has_te else None

    # Model 2: Calibrated LinearSVC
    base_svc = LinearSVC(
        C=0.015, class_weight="balanced", max_iter=3000, random_state=tohum
    )
    svc = CalibratedClassifierCV(base_svc, method="sigmoid", cv=3)
    svc.fit(Xtr_lin, y_tr)
    pva_svc = svc.predict_proba(Xva_lin)
    pte_svc = svc.predict_proba(Xte_lin) if has_te else None

    # Model 3: ROI60 + ilk 24 PCA uzerinde CatBoost
    Xtr_tab = np.hstack([R_tr, Ztr[:, :24]])
    Xva_tab = np.hstack([R_va, Zva[:, :24]])
    Xte_tab = np.hstack([R_te, Zte[:, :24]]) if has_te else None

    cb = CatBoostClassifier(
        iterations=320,
        learning_rate=0.035,
        depth=4,
        l2_leaf_reg=8.0,
        auto_class_weights="Balanced",
        loss_function="MultiClass" if n_sinif == 3 else "Logloss",
        random_seed=tohum,
        thread_count=4,
        verbose=0,
    )
    cb.fit(Xtr_tab, y_tr)
    pva_cb = cb.predict_proba(Xva_tab)
    pte_cb = cb.predict_proba(Xte_tab) if has_te else None

    # Model 4: LightGBM
    if n_sinif == 2:
        gbm = lgb.LGBMClassifier(
            n_estimators=220,
            learning_rate=0.03,
            num_leaves=12,
            min_child_samples=18,
            subsample=0.8,
            colsample_bytree=0.7,
            reg_lambda=5.0,
            class_weight="balanced",
            n_jobs=4,
            random_state=tohum,
            verbose=-1,
        )
    else:
        gbm = lgb.LGBMClassifier(
            objective="multiclass",
            num_class=3,
            n_estimators=220,
            learning_rate=0.03,
            num_leaves=12,
            min_child_samples=18,
            subsample=0.8,
            colsample_bytree=0.7,
            reg_lambda=5.0,
            class_weight="balanced",
            n_jobs=4,
            random_state=tohum,
            verbose=-1,
        )
    gbm.fit(Xtr_tab, y_tr)
    pva_gbm = gbm.predict_proba(Xva_tab)
    pte_gbm = gbm.predict_proba(Xte_tab) if has_te else None

    p_va = 0.35 * pva_lr + 0.25 * pva_svc + 0.20 * pva_cb + 0.20 * pva_gbm
    p_te = (
        0.35 * pte_lr + 0.25 * pte_svc + 0.20 * pte_cb + 0.20 * pte_gbm
        if has_te
        else None
    )
    return p_va.astype(np.float32), (p_te.astype(np.float32) if has_te else None)


def _brain_age_egit_tahmin(
    V_cn: np.ndarray,
    R_cn: np.ndarray,
    age_cn: np.ndarray,
    V_eval: np.ndarray,
    R_eval: np.ndarray,
    age_eval: np.ndarray,
    V_te: np.ndarray | None,
    R_te: np.ndarray | None,
    age_te: np.ndarray | None,
    tohum: int = 42,
) -> tuple[np.ndarray, np.ndarray | None]:
    """
    Yalnizca CN egitim denekleri uzerinde MR -> Kronolojik Yas modeli (RidgeCV)
    ve Beheshti/de Lange lineer yas-yanliligi duzeltmesi ile Brain-Age Gap uretir.
    Pozitif BrainAge_Gap = beyin kronolojik yasindan daha yasli (hizlanmis atrofi).
    """
    has_te = V_te is not None and len(V_te) > 0
    n_comp = int(min(120, len(V_cn) - 2, V_cn.shape[1]))

    sc_v = StandardScaler()
    Vcn_s = sc_v.fit_transform(V_cn)
    pca = PCA(n_components=n_comp, svd_solver="randomized", random_state=tohum)
    Zcn = pca.fit_transform(Vcn_s)
    Zev = pca.transform(sc_v.transform(V_eval))
    Zte = pca.transform(sc_v.transform(V_te)) if has_te else None

    sc_r = StandardScaler()
    Rcn_s = sc_r.fit_transform(R_cn)
    Rev_s = sc_r.transform(R_eval)
    Rte_s = sc_r.transform(R_te) if has_te else None

    Xcn = np.hstack([Zcn, Rcn_s])
    Xev = np.hstack([Zev, Rev_s])
    Xte = np.hstack([Zte, Rte_s]) if has_te else None

    # Ic 5-katli RidgeCV ile asiri uyumu onle
    alphas = np.logspace(1.0, 4.5, 20)
    ridge = RidgeCV(alphas=alphas)
    ridge.fit(Xcn, age_cn)

    pred_cn = ridge.predict(Xcn)
    # Lineer yas-yanliligi duzeltmesi (yalnizca CN egitim deneklerinde fit!)
    # pred_cn ~ a * age_cn + b  =>  corrected_gap = (pred - (a * age + b))
    slope, intercept = np.polyfit(age_cn, pred_cn, 1)

    gap_ev = ridge.predict(Xev) - (slope * age_eval + intercept)
    gap_te = (
        ridge.predict(Xte) - (slope * age_te + intercept)
        if has_te and age_te is not None
        else None
    )
    return gap_ev.astype(np.float32), (gap_te.astype(np.float32) if has_te else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bolme-dizini", type=Path, default=VARSAYILAN_BOLME_V2)
    ap.add_argument("--cikti-dizini", type=Path, default=VARSAYILAN_CIKTI_D15)
    ap.add_argument("--tohum", type=int, default=42)
    args = ap.parse_args()

    cdir = args.cikti_dizini
    cdir.mkdir(parents=True, exist_ok=True)

    # Tum gorevlerin denek listesini topla
    bolmeler = {}
    tum_sids: list[str] = []
    for gorev in ["uc_sinif", "scn_cad", "smci_pmci"]:
        cv_df, test_df, y_cv, y_te, n_sinif = bolme_yukle(gorev, args.bolme_dizini)
        bolmeler[gorev] = (cv_df, test_df, y_cv, y_te, n_sinif)
        tum_sids.extend(cv_df["Subject ID"].astype(str).tolist())
        if len(test_df) > 0:
            tum_sids.extend(test_df["Subject ID"].astype(str).tolist())

    cache = _vol_ve_roi_onbellek(tum_sids, cdir / "cache_d15_vbm_roi60.npz")

    # CN referans havuzu (uc_sinif CV icindeki CN denekleri — smci_pmci ile 0 kesisim!)
    uc_cv_df = bolmeler["uc_sinif"][0]
    cn_global_df = uc_cv_df[uc_cv_df["label"] == "CN"].reset_index(drop=True)
    smci_all_sids = set(bolmeler["smci_pmci"][0]["Subject ID"].astype(str)) | set(
        bolmeler["smci_pmci"][1]["Subject ID"].astype(str)
    )
    assert set(cn_global_df["Subject ID"].astype(str)).isdisjoint(
        smci_all_sids
    ), "HATA: CN referansi ile sMCI/pMCI arasinda denek kesisimi var!"

    scn_all_sids = set(bolmeler["scn_cad"][0]["Subject ID"].astype(str))
    assert scn_all_sids.isdisjoint(
        smci_all_sids
    ), "HATA: sCN/cAD ile sMCI/pMCI arasinda denek kesisimi var!"
    print(
        f"[DOGRULAMA] Denek-ayriklik temiz: CN_ref={len(cn_global_df)}, sCN_cAD={len(scn_all_sids)}, "
        f"sMCI_pMCI={len(smci_all_sids)} (0 kesisim).",
        flush=True,
    )

    sonuclar = []
    brain_age_ozet = {}

    # 1) Her gorev icin 5-kat CV VBM+ROI60 + BrainAge Gap
    for gorev in ["scn_cad", "uc_sinif", "smci_pmci"]:
        t_g = time.time()
        cv_df, test_df, y_cv, y_te, n_sinif = bolmeler[gorev]
        has_test = len(test_df) > 0
        val_kat = cv_df["val_kat"].values
        katlar = sorted(np.unique(val_kat))

        V_cv, R_cv, tiv_cv = _topla(cv_df, cache)
        V_te, R_te, tiv_te = _topla(test_df, cache) if has_test else (None, None, None)
        age_cv = pd.to_numeric(cv_df["Age"], errors="coerce").fillna(75.0).to_numpy(dtype=np.float64)
        age_te = (
            pd.to_numeric(test_df["Age"], errors="coerce").fillna(75.0).to_numpy(dtype=np.float64)
            if has_test
            else None
        )

        # CN havuzunu hazirla (smci_pmci icin dis CN_ref)
        if gorev == "smci_pmci":
            V_cn_ref, R_cn_ref, tiv_cn_ref = _topla(cn_global_df, cache)
            age_cn_ref = (
                pd.to_numeric(cn_global_df["Age"], errors="coerce")
                .fillna(75.0)
                .to_numpy(dtype=np.float64)
            )

        p_oof = np.zeros((len(cv_df), n_sinif), dtype=np.float32)
        p_te = np.zeros((len(test_df), n_sinif), dtype=np.float32) if has_test else None
        roi_res_oof = np.zeros((len(cv_df), 60), dtype=np.float32)
        roi_res_te = np.zeros((len(test_df), 60), dtype=np.float32) if has_test else None
        bag_oof = np.zeros(len(cv_df), dtype=np.float32)
        bag_te = np.zeros(len(test_df), dtype=np.float32) if has_test else None

        print(f"\n{'='*72}\n[ADIM 1] VBM-V3 + ROI60 + BrainAge: {gorev} (CV={len(cv_df)}, Test={len(test_df)})\n{'='*72}", flush=True)
        for kat in katlar:
            tr_m = val_kat != kat
            va_m = val_kat == kat
            df_tr = cv_df.loc[tr_m].reset_index(drop=True)
            df_va = cv_df.loc[va_m].reset_index(drop=True)

            if gorev == "smci_pmci":
                cn_v, cn_r, cn_t, cn_df_k, cn_age = (
                    V_cn_ref,
                    R_cn_ref,
                    tiv_cn_ref,
                    cn_global_df,
                    age_cn_ref,
                )
            else:
                cn_m = df_tr["label"].isin(["CN", "sCN"]).to_numpy()
                cn_v = V_cv[tr_m][cn_m]
                cn_r = R_cv[tr_m][cn_m]
                cn_t = tiv_cv[tr_m][cn_m]
                cn_df_k = df_tr.loc[cn_m].reset_index(drop=True)
                cn_age = age_cv[tr_m][cn_m]

            # Kuadratik CN kovaryat artigi (yalnizca egitim katindaki CN'de fit!)
            km_v = KovaryatArtikModeliV3(lam=3.0).fit(cn_v, cn_df_k, cn_t)
            km_r = KovaryatArtikModeliV3(lam=3.0).fit(cn_r, cn_df_k, cn_t)

            V_tr_art = km_v.transform(V_cv[tr_m], df_tr, tiv_cv[tr_m])
            V_va_art = km_v.transform(V_cv[va_m], df_va, tiv_cv[va_m])
            V_te_art = km_v.transform(V_te, test_df, tiv_te) if has_test else None

            R_tr_art = km_r.transform(R_cv[tr_m], df_tr, tiv_cv[tr_m])
            R_va_art = km_r.transform(R_cv[va_m], df_va, tiv_cv[va_m])
            R_te_art = km_r.transform(R_te, test_df, tiv_te) if has_test else None

            roi_res_oof[va_m] = R_va_art
            if has_test:
                roi_res_te += R_te_art / len(katlar)

            p_va_k, p_te_k = _vbm_roi_egit_tahmin(
                V_tr_art, R_tr_art, V_va_art, R_va_art, V_te_art, R_te_art,
                y_cv[tr_m], n_sinif, tohum=args.tohum + int(kat),
            )
            p_oof[va_m] = p_va_k
            if has_test:
                p_te += p_te_k / len(katlar)

            # Brain-Age Gap (ham MR'dan CN egitimiyle)
            g_va, g_te = _brain_age_egit_tahmin(
                cn_v, cn_r, cn_age,
                V_cv[va_m], R_cv[va_m], age_cv[va_m],
                V_te, R_te, age_te,
                tohum=args.tohum + int(kat),
            )
            bag_oof[va_m] = g_va
            if has_test:
                bag_te += g_te / len(katlar)

            print(f"  [Kat {kat}] bitti.", flush=True)

        np.save(cdir / f"oof_vbm_v3_{gorev}.npy", p_oof)
        np.save(cdir / f"roi60_res_oof_{gorev}.npy", roi_res_oof)
        np.save(cdir / f"brainage_gap_oof_{gorev}.npy", bag_oof)
        if has_test:
            np.save(cdir / f"test_vbm_v3_{gorev}.npy", p_te)
            np.save(cdir / f"roi60_res_test_{gorev}.npy", roi_res_te)
            np.save(cdir / f"brainage_gap_test_{gorev}.npy", bag_te)

        satir = olasilik_satir_metrik(gorev, "VBM_V3_KovArtik_ROI60", y_cv, p_oof, y_te, p_te, n_sinif)
        sonuclar.append(satir)

        # Brain-Age Gap sinif bazli biyolojik dogrulama
        bag_stat = {}
        for lbl_name, lbl_id in sorted(
            {"CN": 0, "MCI": 1, "AD": 2}.items()
            if gorev == "uc_sinif"
            else ({"sMCI": 0, "pMCI": 1}.items() if gorev == "smci_pmci" else {"sCN": 0, "cAD": 1}.items()),
            key=lambda x: x[1],
        ):
            m = y_cv == lbl_id
            bag_stat[f"OOF_{lbl_name}_ort_yil"] = round(float(bag_oof[m].mean()), 2)
            if has_test:
                mt = y_te == lbl_id
                bag_stat[f"Test_{lbl_name}_ort_yil"] = round(float(bag_te[mt].mean()), 2)
        brain_age_ozet[gorev] = bag_stat

        te_str = f"Test F1={satir['test_f1']:.4f} AUC={satir['test_auc']:.4f} BAcc={satir['test_bacc']:.4f}" if has_test else "Test=N/A"
        print(
            f"  >> {gorev:10s} VBM_V3 | OOF F1={satir['oof_f1']:.4f} AUC={satir['oof_auc']:.4f} | {te_str} ({time.time()-t_g:.1f}s)",
            flush=True,
        )
        print(f"  >> Brain-Age Gap (yil): {bag_stat}", flush=True)

    # 2) Denek-ayrik sCN/cAD -> sMCI/pMCI sifir-atis VBM transferi (0 sizinti!)
    print(f"\n{'='*72}\n[ADIM 1B] Denek-Ayrik sCN/cAD -> sMCI/pMCI Sifir-Atis VBM Transferi\n{'='*72}", flush=True)
    scn_cv_df, _, y_scn, _, _ = bolmeler["scn_cad"]
    smci_cv_df, smci_te_df, y_smci_cv, y_smci_te, _ = bolmeler["smci_pmci"]

    V_scn, R_scn, tiv_scn = _topla(scn_cv_df, cache)
    V_sm_cv, R_sm_cv, tiv_sm_cv = _topla(smci_cv_df, cache)
    V_sm_te, R_sm_te, tiv_sm_te = _topla(smci_te_df, cache)

    cn_m_scn = scn_cv_df["label"].isin(["CN", "sCN"]).to_numpy()
    km_v_zs = KovaryatArtikModeliV3(lam=3.0).fit(V_scn[cn_m_scn], scn_cv_df.loc[cn_m_scn].reset_index(drop=True), tiv_scn[cn_m_scn])
    km_r_zs = KovaryatArtikModeliV3(lam=3.0).fit(R_scn[cn_m_scn], scn_cv_df.loc[cn_m_scn].reset_index(drop=True), tiv_scn[cn_m_scn])

    V_scn_art = km_v_zs.transform(V_scn, scn_cv_df, tiv_scn)
    R_scn_art = km_r_zs.transform(R_scn, scn_cv_df, tiv_scn)
    V_sm_cv_art = km_v_zs.transform(V_sm_cv, smci_cv_df, tiv_sm_cv)
    R_sm_cv_art = km_r_zs.transform(R_sm_cv, smci_cv_df, tiv_sm_cv)
    V_sm_te_art = km_v_zs.transform(V_sm_te, smci_te_df, tiv_sm_te)
    R_sm_te_art = km_r_zs.transform(R_sm_te, smci_te_df, tiv_sm_te)

    p_zs_cv, p_zs_te = _vbm_roi_egit_tahmin(
        V_scn_art, R_scn_art, V_sm_cv_art, R_sm_cv_art, V_sm_te_art, R_sm_te_art,
        y_scn, n_sinif=2, tohum=args.tohum + 100,
    )
    np.save(cdir / "oof_vbm_v3_zeroshot_smci_pmci.npy", p_zs_cv)
    np.save(cdir / "test_vbm_v3_zeroshot_smci_pmci.npy", p_zs_te)
    satir_zs = olasilik_satir_metrik("smci_pmci", "VBM_V3_ZeroShot_sCN_cAD", y_smci_cv, p_zs_cv, y_smci_te, p_zs_te, 2)
    sonuclar.append(satir_zs)
    print(
        f"  >> smci_pmci ZeroShot | OOF F1={satir_zs['oof_f1']:.4f} AUC={satir_zs['oof_auc']:.4f} | "
        f"Test F1={satir_zs['test_f1']:.4f} AUC={satir_zs['test_auc']:.4f} BAcc={satir_zs['test_bacc']:.4f}",
        flush=True,
    )

    df_s = pd.DataFrame(sonuclar)
    df_s.to_csv(cdir / "sonuc_adim1_vbm_v3.csv", index=False)
    (cdir / "brain_age_ozeti.json").write_text(json.dumps(brain_age_ozet, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n[TAMAM] Adim 1 sonuclari kaydedildi:", cdir / "sonuc_adim1_vbm_v3.csv", flush=True)
    print(df_s.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
