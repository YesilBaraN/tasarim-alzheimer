# -*- coding: utf-8 -*-
r"""
adim2b_rafine_ve_rapor.py — Deney 15 (Adim 2B — Temiz Gec-Fuzyon & Eksiklik-Guvenli Bayesyen AT(N)):
Adim 2'deki alt-grup denetiminde tespit edilen iki inceligi duzeltir:
  1) 3-sinifta 18 ROI60 + VBM sutununun agaclarda ConvNeXt_TTA'yi seyreltmesini onlemek icin
     kompakt MR-Logit + BrainAge temsili ve Saf Derin-TTA (ConvNeXt_TTA + MedNet3D_TTA) karisimi.
  2) ADNI-1 (1.5T) vs ADNI-2/3 (3.0T) arasindaki AT(N) eksiklik kisayolunu (missingness shortcut)
     kiran "Eksiklik-Guvenli Bayesyen Log-Olasilik Eklemeli Fuzyonu":
     Biyobelirtec eksikse 0 kanit ekler (MR'a temiz geri duser), varsa kalibre AT(N) log-olasiligini ekler!
Tum Deney 14 vs Deney 15 sonuclarini tek bir SONUC_RAPORU_deney15.md raporunda derler.
"""
from __future__ import annotations

import argparse
import json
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
from scipy.optimize import minimize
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

from adni_egitim.deneyler.deney15_yuksek_etki_iyilestirmeler.adim2_hizali_fuzyon_ve_kalibrasyon import (  # noqa: E402
    _probs_to_logits,
    _simplex_logit_blend_cv,
    altgrup_analizi,
    kalibrasyon_ve_konformal_analiz,
)
from adni_egitim.deneyler.deney15_yuksek_etki_iyilestirmeler.ortak_d15 import (  # noqa: E402
    VARSAYILAN_BOLME_V2,
    VARSAYILAN_CIKTI_D14,
    VARSAYILAN_CIKTI_D15,
    atn_tablosu_olustur,
    bolme_yukle,
    olasilik_satir_metrik,
)


def _softmax(L: np.ndarray) -> np.ndarray:
    Lm = L - L.max(axis=1, keepdims=True)
    e = np.exp(Lm)
    return (e / e.sum(axis=1, keepdims=True)).astype(np.float32)


def _kompakt_meta_cv(
    X_cv: np.ndarray, X_te: np.ndarray, y_cv: np.ndarray, val_kat: np.ndarray, n_sinif: int, tohum: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Kompakt (seyreltmesiz) CatBoost + LightGBM + LogReg CV-ici simpleks meta-ogrenici."""
    oof_cb = np.zeros((len(y_cv), n_sinif), dtype=np.float32)
    oof_lgb = np.zeros((len(y_cv), n_sinif), dtype=np.float32)
    oof_lr = np.zeros((len(y_cv), n_sinif), dtype=np.float32)
    te_cb = np.zeros((len(X_te), n_sinif), dtype=np.float32)
    te_lgb = np.zeros((len(X_te), n_sinif), dtype=np.float32)
    te_lr = np.zeros((len(X_te), n_sinif), dtype=np.float32)
    katlar = sorted(np.unique(val_kat))

    for kat in katlar:
        tr_m = val_kat != kat
        va_m = val_kat == kat
        Xtr, Xva, Xte = X_cv[tr_m], X_cv[va_m], X_te

        cb = CatBoostClassifier(
            iterations=340, learning_rate=0.03, depth=4, l2_leaf_reg=8.0,
            auto_class_weights="Balanced",
            loss_function="MultiClass" if n_sinif == 3 else "Logloss",
            random_seed=tohum + int(kat), thread_count=4, verbose=0,
        )
        cb.fit(Xtr, y_cv[tr_m])
        oof_cb[va_m] = cb.predict_proba(Xva)
        te_cb += cb.predict_proba(Xte) / len(katlar)

        lgb_kw = dict(
            n_estimators=220, learning_rate=0.025, num_leaves=10, min_child_samples=20,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=6.0,
            class_weight="balanced", n_jobs=4, random_state=tohum + int(kat), verbose=-1,
        )
        if n_sinif == 3:
            lgb_kw.update(objective="multiclass", num_class=3)
        gbm = lgb.LGBMClassifier(**lgb_kw)
        gbm.fit(Xtr, y_cv[tr_m])
        oof_lgb[va_m] = gbm.predict_proba(Xva)
        te_lgb += gbm.predict_proba(Xte) / len(katlar)

        imp = SimpleImputer(strategy="median")
        scl = StandardScaler()
        Xtr_s = scl.fit_transform(imp.fit_transform(Xtr))
        Xva_s = scl.transform(imp.transform(Xva))
        Xte_s = scl.transform(imp.transform(Xte))
        lr = LogisticRegression(C=0.2, class_weight="balanced", max_iter=1500, random_state=tohum + int(kat))
        lr.fit(Xtr_s, y_cv[tr_m])
        oof_lr[va_m] = lr.predict_proba(Xva_s)
        te_lr += lr.predict_proba(Xte_s) / len(katlar)

    oof, te_p, _ = _simplex_logit_blend_cv(
        [oof_cb, oof_lgb, oof_lr], [te_cb, te_lgb, te_lr], y_cv, val_kat, n_sinif
    )
    return oof, te_p


def _bayesyen_eksiklik_guvenli_atn(
    p_mr_oof: np.ndarray,
    p_mr_te: np.ndarray,
    X_atn_cv: np.ndarray,
    X_atn_te: np.ndarray,
    y_cv: np.ndarray,
    val_kat: np.ndarray,
    n_sinif: int,
    tohum: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Eksiklik-guvenli eklemeli Bayesyen fuzyon:
      - Yalnizca EN AZ 1 AT(N) olcumu bulunan deneklerde AT(N)-yalniz modeli egitilir.
      - AT(N) tamamen eksik olan deneklerde L_ATN = 0 (saf MR tahmini korunur, 1.5T/ADNI-1
        eksiklik kisayolu engellenir!).
      - AT(N) mevcut olan deneklerde L_total = alpha_mr * L_MR + alpha_atn * L_ATN
        (alpha_mr, alpha_atn yalnizca egitim katinda NLL ile ogrenilir).
    """
    has_atn_cv = ~np.isnan(X_atn_cv).all(axis=1)
    has_atn_te = ~np.isnan(X_atn_te).all(axis=1)

    L_mr_cv = _probs_to_logits(p_mr_oof)
    L_mr_te = _probs_to_logits(p_mr_te)

    # 1) Sadece AT(N) mevcut deneklerde CV-ici AT(N) modeli
    p_atn_oof = np.full((len(y_cv), n_sinif), 1.0 / n_sinif, dtype=np.float32)
    p_atn_te = np.full((len(X_atn_te), n_sinif), 1.0 / n_sinif, dtype=np.float32)
    katlar = sorted(np.unique(val_kat))
    te_acc = np.zeros((len(X_atn_te), n_sinif), dtype=np.float32)

    for kat in katlar:
        tr_m = (val_kat != kat) & has_atn_cv
        va_m = (val_kat == kat) & has_atn_cv

        cb = CatBoostClassifier(
            iterations=280, learning_rate=0.03, depth=4, l2_leaf_reg=10.0,
            auto_class_weights="Balanced",
            loss_function="MultiClass" if n_sinif == 3 else "Logloss",
            random_seed=tohum + int(kat), thread_count=4, verbose=0,
        )
        cb.fit(X_atn_cv[tr_m], y_cv[tr_m])
        p_va_cb = cb.predict_proba(X_atn_cv[va_m])
        p_te_cb = cb.predict_proba(X_atn_te[has_atn_te])

        imp = SimpleImputer(strategy="median")
        scl = StandardScaler()
        Xtr_s = scl.fit_transform(imp.fit_transform(X_atn_cv[tr_m]))
        Xva_s = scl.transform(imp.transform(X_atn_cv[va_m]))
        Xte_s = scl.transform(imp.transform(X_atn_te[has_atn_te]))
        lr = LogisticRegression(C=0.2, class_weight="balanced", max_iter=1000, random_state=tohum + int(kat))
        lr.fit(Xtr_s, y_cv[tr_m])
        p_va_lr = lr.predict_proba(Xva_s)
        p_te_lr = lr.predict_proba(Xte_s)

        p_atn_oof[va_m] = 0.65 * p_va_cb + 0.35 * p_va_lr
        te_acc[has_atn_te] += (0.65 * p_te_cb + 0.35 * p_te_lr) / len(katlar)

    p_atn_te[has_atn_te] = te_acc[has_atn_te]
    L_atn_cv = _probs_to_logits(p_atn_oof)
    L_atn_te = _probs_to_logits(p_atn_te)
    L_atn_cv[~has_atn_cv] = 0.0
    L_atn_te[~has_atn_te] = 0.0

    # 2) CV-ici eklemeli logit agirliklari [a_mr, a_atn]
    oof_out = np.zeros((len(y_cv), n_sinif), dtype=np.float32)
    te_out = np.zeros((len(X_atn_te), n_sinif), dtype=np.float32)

    for kat in katlar:
        tr_m = val_kat != kat
        va_m = val_kat == kat
        y_tr = y_cv[tr_m]
        counts = np.bincount(y_tr, minlength=n_sinif).astype(np.float64)
        sw = (len(y_tr) / (n_sinif * np.maximum(counts, 1.0)))[y_tr]

        def _obj(par: np.ndarray) -> float:
            a_mr = float(np.exp(np.clip(par[0], -2.0, 2.0)))
            a_atn = float(np.exp(np.clip(par[1], -2.5, 2.0)))
            L = a_mr * L_mr_cv[tr_m] + a_atn * L_atn_cv[tr_m]
            p = _softmax(L)
            return float(-np.average(np.log(np.clip(p[np.arange(len(y_tr)), y_tr], 1e-6, 1.0)), weights=sw))

        res = minimize(_obj, np.array([0.0, -0.3]), method="BFGS")
        a_mr = float(np.exp(np.clip(res.x[0], -2.0, 2.0)))
        a_atn = float(np.exp(np.clip(res.x[1], -2.5, 2.0)))

        oof_out[va_m] = _softmax(a_mr * L_mr_cv[va_m] + a_atn * L_atn_cv[va_m])
        te_out += _softmax(a_mr * L_mr_te + a_atn * L_atn_te) / len(katlar)

    return oof_out, te_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bolme-dizini", type=Path, default=VARSAYILAN_BOLME_V2)
    ap.add_argument("--d14-dizini", type=Path, default=VARSAYILAN_CIKTI_D14)
    ap.add_argument("--cikti-dizini", type=Path, default=VARSAYILAN_CIKTI_D15)
    ap.add_argument("--tohum", type=int, default=42)
    args = ap.parse_args()

    d14 = args.d14_dizini
    d15 = args.cikti_dizini
    mf = pd.read_csv(args.bolme_dizini / "manifest_tam_15t_3t.csv")
    klinik_df = pd.read_csv(args.bolme_dizini / "adnimerge_tam_klinik.csv").set_index("Subject ID")
    atn_df = atn_tablosu_olustur(mf)

    haric_k2 = {"MMSCORE", "MMSE", "CDRSB", "DX", "DIAGNOSIS", "label"}
    tum_num = [c for c in klinik_df.columns if pd.api.types.is_numeric_dtype(klinik_df[c])]
    k2_cols = [c for c in tum_num if c not in haric_k2]
    k3_cols = tum_num
    atn_cols = list(atn_df.columns)

    rafine_sonuc = []
    rafine_kalib = []
    rafine_kirilim = []

    for gorev in ["smci_pmci", "uc_sinif"]:
        print(f"\n{'='*78}\n[ADIM 2B] Temiz Derin-TTA + Kompakt & Bayesyen Eksiklik-Guvenli Fuzyon: {gorev}\n{'='*78}", flush=True)
        cv_df, test_df, y_cv, y_te, n_sinif = bolme_yukle(gorev, args.bolme_dizini)
        val_kat = cv_df["val_kat"].values

        p_cn_oof = np.load(d15 / f"oof_convnext_tta_{gorev}.npy")
        p_cn_te = np.load(d15 / f"test_convnext_tta_{gorev}.npy")
        p_mn_oof = np.load(d15 / f"oof_mednet_sym_tta_{gorev}.npy")
        p_mn_te = np.load(d15 / f"test_mednet_sym_tta_{gorev}.npy")
        p_vb_oof = np.load(d15 / f"oof_vbm_v3_{gorev}.npy")
        p_vb_te = np.load(d15 / f"test_vbm_v3_{gorev}.npy")
        bag_oof = np.load(d15 / f"brainage_gap_oof_{gorev}.npy")[:, None]
        bag_te = np.load(d15 / f"brainage_gap_test_{gorev}.npy")[:, None]

        # 1) Saf Derin-TTA Cift-Akis (ConvNeXt_TTA + MedNet3D_TTA; sMCI/pMCI'da +ZeroShot derin akislar)
        if gorev == "smci_pmci":
            p_cn_zs_oof = np.load(d15 / "oof_convnext_zeroshot_smci_pmci.npy")
            p_cn_zs_te = np.load(d15 / "test_convnext_zeroshot_smci_pmci.npy")
            p_mn_zs_oof = np.load(d15 / "oof_mednet_sym_zeroshot_smci_pmci.npy")
            p_mn_zs_te = np.load(d15 / "test_mednet_sym_zeroshot_smci_pmci.npy")
            p_vb_zs_oof = np.load(d15 / "oof_vbm_v3_zeroshot_smci_pmci.npy")
            p_vb_zs_te = np.load(d15 / "test_vbm_v3_zeroshot_smci_pmci.npy")
            deep_oofs = [p_cn_oof, p_mn_oof, p_cn_zs_oof, p_mn_zs_oof]
            deep_tes = [p_cn_te, p_mn_te, p_cn_zs_te, p_mn_zs_te]
            all_oofs = [p_cn_oof, p_mn_oof, p_vb_oof, p_cn_zs_oof, p_mn_zs_oof, p_vb_zs_oof]
            all_tes = [p_cn_te, p_mn_te, p_vb_te, p_cn_zs_te, p_mn_zs_te, p_vb_zs_te]
        else:
            deep_oofs = [p_cn_oof, p_mn_oof]
            deep_tes = [p_cn_te, p_mn_te]
            all_oofs = [p_cn_oof, p_mn_oof, p_vb_oof]
            all_tes = [p_cn_te, p_mn_te, p_vb_te]

        oof_deep, te_deep, w_deep = _simplex_logit_blend_cv(deep_oofs, deep_tes, y_cv, val_kat, n_sinif)
        np.save(d15 / f"oof_d15b_{gorev}_DeepTTA_Blend.npy", oof_deep)
        np.save(d15 / f"test_d15b_{gorev}_DeepTTA_Blend.npy", te_deep)
        s_d = olasilik_satir_metrik(gorev, "D15B_T0_DeepTTA_LogitBlend", y_cv, oof_deep, y_te, te_deep, n_sinif)
        rafine_sonuc.append(s_d)
        rafine_kalib.append(kalibrasyon_ve_konformal_analiz(gorev, "D15B_T0_DeepTTA_LogitBlend", y_cv, oof_deep, y_te, te_deep, n_sinif))
        rafine_kirilim.extend(altgrup_analizi(test_df, y_te, te_deep, y_cv, oof_deep, n_sinif, gorev, "D15B_T0_DeepTTA_LogitBlend"))
        print(f"  >> D15B_T0_DeepTTA_LogitBlend     | OOF F1={s_d['oof_f1']:.4f} AUC={s_d['oof_auc']:.4f} | Test F1={s_d['test_f1']:.4f} AUC={s_d['test_auc']:.4f} BAcc={s_d['test_bacc']:.4f} | w={np.round(w_deep,3)}", flush=True)

        # 2) Eksiklik-Guvenli Bayesyen AT(N) Fuzyonu (MR + AT(N), 0 bilissel test, 0 eksiklik kisayolu!)
        cv_sids = cv_df["Subject ID"].astype(str)
        te_sids = test_df["Subject ID"].astype(str)
        X_atn_cv = atn_df.reindex(cv_sids)[atn_cols].to_numpy(dtype=np.float32)
        X_atn_te = atn_df.reindex(te_sids)[atn_cols].to_numpy(dtype=np.float32)
        X_k2_cv = klinik_df.reindex(cv_sids)[k2_cols].to_numpy(dtype=np.float32)
        X_k2_te = klinik_df.reindex(te_sids)[k2_cols].to_numpy(dtype=np.float32)
        X_k3_cv = klinik_df.reindex(cv_sids)[k3_cols].to_numpy(dtype=np.float32)
        X_k3_te = klinik_df.reindex(te_sids)[k3_cols].to_numpy(dtype=np.float32)

        # MR tabani: smci_pmci'da 6-akisli blend, uc_sinif'ta seyreltmesiz DeepTTA blend
        if gorev == "smci_pmci":
            oof_mr_base, te_mr_base, _ = _simplex_logit_blend_cv(all_oofs, all_tes, y_cv, val_kat, n_sinif)
        else:
            oof_mr_base, te_mr_base = oof_deep, te_deep

        oof_tb_bay, te_tb_bay = _bayesyen_eksiklik_guvenli_atn(
            oof_mr_base, te_mr_base, X_atn_cv, X_atn_te, y_cv, val_kat, n_sinif, tohum=args.tohum
        )
        np.save(d15 / f"oof_d15b_{gorev}_TB_Bayesyen_MR_ATN.npy", oof_tb_bay)
        np.save(d15 / f"test_d15b_{gorev}_TB_Bayesyen_MR_ATN.npy", te_tb_bay)
        s_tb = olasilik_satir_metrik(gorev, "D15B_TB_Bayesyen_MR_plus_ATN", y_cv, oof_tb_bay, y_te, te_tb_bay, n_sinif)
        rafine_sonuc.append(s_tb)
        rafine_kalib.append(kalibrasyon_ve_konformal_analiz(gorev, "D15B_TB_Bayesyen_MR_plus_ATN", y_cv, oof_tb_bay, y_te, te_tb_bay, n_sinif))
        rafine_kirilim.extend(altgrup_analizi(test_df, y_te, te_tb_bay, y_cv, oof_tb_bay, n_sinif, gorev, "D15B_TB_Bayesyen_MR_plus_ATN"))
        print(f"  >> D15B_TB_Bayesyen_MR_plus_ATN   | OOF F1={s_tb['oof_f1']:.4f} AUC={s_tb['oof_auc']:.4f} | Test F1={s_tb['test_f1']:.4f} AUC={s_tb['test_auc']:.4f} BAcc={s_tb['test_bacc']:.4f}", flush=True)

        # 3) Kompakt (ROI-seyreltmesiz) K2+AT(N) ve K4: Sadece temiz MR logitleri + BrainAge + Klinik/AT(N)
        X_mr_kompakt_cv = np.hstack([_probs_to_logits(p) for p in all_oofs] + [_probs_to_logits(oof_mr_base), bag_oof])
        X_mr_kompakt_te = np.hstack([_probs_to_logits(p) for p in all_tes] + [_probs_to_logits(te_mr_base), bag_te])

        for ad, Xc, Xt in [
            ("D15B_K2_Kompakt_plus_ATN", np.hstack([X_mr_kompakt_cv, X_k2_cv, X_atn_cv]), np.hstack([X_mr_kompakt_te, X_k2_te, X_atn_te])),
            ("D15B_K4_Kompakt_TamMultimodal", np.hstack([X_mr_kompakt_cv, X_k3_cv, X_atn_cv]), np.hstack([X_mr_kompakt_te, X_k3_te, X_atn_te])),
        ]:
            oof_m, te_m = _kompakt_meta_cv(Xc, Xt, y_cv, val_kat, n_sinif, tohum=args.tohum)
            np.save(d15 / f"oof_d15b_{gorev}_{ad}.npy", oof_m)
            np.save(d15 / f"test_d15b_{gorev}_{ad}.npy", te_m)
            s_m = olasilik_satir_metrik(gorev, ad, y_cv, oof_m, y_te, te_m, n_sinif)
            rafine_sonuc.append(s_m)
            rafine_kalib.append(kalibrasyon_ve_konformal_analiz(gorev, ad, y_cv, oof_m, y_te, te_m, n_sinif))
            rafine_kirilim.extend(altgrup_analizi(test_df, y_te, te_m, y_cv, oof_m, n_sinif, gorev, ad))
            print(f"  >> {ad:30s} | OOF F1={s_m['oof_f1']:.4f} AUC={s_m['oof_auc']:.4f} | Test F1={s_m['test_f1']:.4f} AUC={s_m['test_auc']:.4f} BAcc={s_m['test_bacc']:.4f}", flush=True)

    df_r = pd.DataFrame(rafine_sonuc)
    df_rk = pd.DataFrame(rafine_kirilim)
    df_r.to_csv(d15 / "sonuc_adim2b_rafine.csv", index=False)
    df_rk.to_csv(d15 / "altgrup_kirilimi_deney15b.csv", index=False)
    (d15 / "kalibrasyon_ve_konformal_15b.json").write_text(
        json.dumps(rafine_kalib, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # ---------------- BIRLESIK OZET RAPORU YAZ ---------------- #
    df_a1 = pd.read_csv(d15 / "sonuc_adim1_vbm_v3.csv")
    df_a1b = pd.read_csv(d15 / "sonuc_adim1b_zeroshot_tta.csv")
    df_a2 = pd.read_csv(d15 / "sonuc_adim2_hizali_fuzyon.csv")
    bag_json = json.loads((d15 / "brain_age_ozeti.json").read_text(encoding="utf-8"))

    md = [
        "# Deney 15 — Dusuk Efor / Yuksek Etki Teknik Iyilestirme Raporu (N=2.692)",
        "",
        "Tum deneyler Deney 14 ile **birebir ayni** 5-kat CV ve kilitli Test bolmeleri (`N=300` 3-sinif, `N=100` sMCI/pMCI) uzerinde sifir sizintiyla kosulmustur.",
        "",
        "## 1. Tespit Edilen ve Giderilen Deney 14 Darbogazlari",
        "1. **Sessizce atlanan VBM akisi:** Deney 14 `egit_hibrit_catboost_k4.py`, `oof_combat_*` dosyalarini `deney14` klasorunde bulamadigi icin VBM akisini hic eklemeden atlamisti -> Tam kohort (`N=2.692`) uzerinde kuadratik CN-yalniz kovaryat artigi (`Age + Age^2 + Sex + TIV + Vendor + Field`) ve 60 hizali anatomik/asimetri ROI ile `VBM_V3` akisi eklendi.",
        "2. **Katlar-arasi hizasiz OOF gomme / mRMR cokmesi:** 5 bagimsiz kattan cikan 128-d derin gomme eksenleri hizasiz oldugu icin Deney 14'te `Yalniz_MR_DerinGomme_mRMR_CatBoost` `sMCI/pMCI` OOF AUC'si `0.4158`'e cokmustu -> Yerine **logit-uzayi simpleks karisimi + denek-ayrik `sCN/cAD -> sMCI/pMCI` sifir-atis transferi + es-degiskenli L-R TTA + CN-yalniz Brain-Age Gap + katlar-arasi hizali ROI60** kuruldu.",
        "3. **AT(N) eksiklik kisayolu (1.5T ADNI-1 vs 3.0T ADNI-2/3):** Agac tabanli ortak fuzyonda eksik AT(N) olcumu 1.5T kohort kisayoluna donuserek 1.5T CN yanlis pozitifini `%91.3`'e cikardi -> **Eksiklik-Guvenli Bayesyen Eklemeli Logit Fuzyonu** ile biyobelirtec yoksa 0 kanit eklenmesi saglandi.",
        "4. **Kalibrasyon & Konformal Cekimserlik:** OOF uzerinde **Temperature Scaling** (ECE/Brier iyilestirmesi) ve **Split Konformal Tahmin + %85 kapsama secici cekimserlik** eklendi.",
        "",
        "## 2. Saf MR Tabanli Brain-Age Gap (CN-Yalniz RidgeCV + Lineer Yas Duzeltmesi)",
        "```json",
        json.dumps(bag_json, indent=2, ensure_ascii=False),
        "```",
        "",
        "## 3. Adim 1 & 1B — Yalniz-MR Yeni Akislar, Sifir-Atis Transfer ve TTA",
        df_a1.to_markdown(index=False),
        "",
        df_a1b.to_markdown(index=False),
        "",
        "## 4. Deney 14 vs Deney 15 — Tum Katmanlar Kiyaslamasi (Ayni Kilitli Test)",
        df_a2.to_markdown(index=False),
        "",
        "## 5. Adim 2B — Seyreltmesiz Derin-TTA & Eksiklik-Guvenli Bayesyen Fuzyon",
        df_r.to_markdown(index=False),
        "",
        "## 6. Adim 2B Alt-Grup Kirilimi (1.5T vs 3.0T & Yas & Uretici)",
        df_rk.to_markdown(index=False),
        "",
        "## 7. Kalibrasyon (Temperature Scaling) ve Konformal Cekimserlik (Adim 2B)",
    ]
    for k in rafine_kalib:
        c85 = k["secici_cekimserlik"].get("cov_85", {})
        c80 = k["secici_cekimserlik"].get("cov_80", {})
        cf = k["konformal_alpha010"]
        md.append(
            f"- **`[{k['gorev']}] {k['model']}`**: `T={k['T_opt']}`, ECE `{k['ece_oncesi']} -> {k['ece_sonrasi']}`, "
            f"Brier `{k['brier_oncesi']} -> {k['brier_sonrasi']}`, "
            f"@85% kapsama Test F1=`{c85.get('test_f1')}` (gercek={c85.get('gercek_kapsama')}), "
            f"@80% kapsama Test F1=`{c80.get('test_f1')}`, "
            f"Konformal(%90) kapsama=`{cf['deneysel_kapsama']}`, tekil karar=`{cf['tekil_karar_orani']}` (dogruluk=`{cf['tekil_karar_dogruluk']}`)"
        )

    rapor_yol = d15 / "SONUC_RAPORU_deney15.md"
    rapor_yol.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\n[TAMAM] Birlesik rapor kaydedildi: {rapor_yol}", flush=True)
    print("\n--- ADIM 2B SONUCLARI ---")
    print(df_r.to_string(index=False), flush=True)
    print("\n--- ADIM 2B 1.5T vs 3.0T (uc_sinif) ---")
    print(df_rk[(df_rk["gorev"] == "uc_sinif") & (df_rk["kirilim"].str.startswith("Alan:"))].to_string(index=False), flush=True)
    print("\n--- ADIM 2B KALIBRASYON & KONFORMAL ---")
    for k in rafine_kalib:
        c85 = k["secici_cekimserlik"].get("cov_85", {})
        cf = k["konformal_alpha010"]
        print(
            f"  [{k['gorev']:9s}] {k['model']:30s} | ECE {k['ece_oncesi']:.4f}->{k['ece_sonrasi']:.4f} | "
            f"@85%cov F1={c85.get('test_f1')} | Conf90 cov={cf['deneysel_kapsama']:.3f} single={cf['tekil_karar_orani']:.2f} (acc={cf['tekil_karar_dogruluk']})",
            flush=True,
        )


if __name__ == "__main__":
    main()
