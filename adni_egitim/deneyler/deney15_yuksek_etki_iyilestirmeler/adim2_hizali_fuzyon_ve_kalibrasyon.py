# -*- coding: utf-8 -*-
r"""
adim2_hizali_fuzyon_ve_kalibrasyon.py — Deney 15 (Adim 2 & 3):
  1. Deney 14'teki hizasiz 256-d OOF gomme / mRMR cokmesini (0.4158 AUC) gideren
     Hizali Cok-Akisli Fuzyon (ConvNeXt-TTA + MedNet3D-TTA + VBM-V3 + Sifir-Atis Transfer
     + BrainAge Gap + Katlar-Arasi Hizali ROI60-mRMR)
  2. Tum Klinik Katmanlar (T0 Yalniz-MR, T0b MR+Yas/TIV, TB MR+AT(N), K2, K2+AT(N), K3, K4)
     uzerinde Deney 14 ile birebir kilitli Test (N=300 3-sinif, N=100 sMCI/pMCI) kiyaslamasi
  3. Temperature Scaling Kalibrasyonu (ECE, Brier, NLL oncesi/sonrasi)
  4. Konformal Tahmin ve Secici Cekimserlik (Abstention: "Kararsiz / Ek Tetkik Onerilir")
  5. Yas (<73, 73-79, >79), Alan Gucu (1.5T vs 3.0T) ve Uretici (GE/PHILIPS/SIEMENS) kirilimi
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
from sklearn.feature_selection import f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.preprocessing import StandardScaler

for _akis in (sys.stdout, sys.stderr):
    try:
        _akis.reconfigure(errors="replace")
    except Exception:
        pass

KOK = Path(__file__).resolve().parents[3]
if str(KOK) not in sys.path:
    sys.path.insert(0, str(KOK))

from adni_egitim.deneyler.deney15_yuksek_etki_iyilestirmeler.ortak_d15 import (  # noqa: E402
    VARSAYILAN_BOLME_V2,
    VARSAYILAN_CIKTI_D14,
    VARSAYILAN_CIKTI_D15,
    atn_tablosu_olustur,
    bolme_yukle,
    dengeli_metrik_hesapla,
    ikili_metrik_hesapla,
    olasilik_satir_metrik,
    oof_carpan_ara_bf1,
    uretici_kod,
    uretici_norm,
    val_esik_bul,
)


# ---------------- YARDIMCI FONKSIYONLAR ---------------- #


def _probs_to_logits(p: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    pc = np.clip(p.astype(np.float64), eps, 1.0 - eps)
    pc = pc / pc.sum(axis=1, keepdims=True)
    lp = np.log(pc)
    return (lp - lp.mean(axis=1, keepdims=True)).astype(np.float32)


def _entropy(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    pc = np.clip(p.astype(np.float64), eps, 1.0)
    pc = pc / pc.sum(axis=1, keepdims=True)
    return (-np.sum(pc * np.log(pc), axis=1, keepdims=True)).astype(np.float32)


def _stream_feature_block(probs_list: list[np.ndarray]) -> np.ndarray:
    """
    Her akis icin: merkezlenmis log-olasiliklar + entropi;
    akislar-arasi: ortalama logit, akislar-arasi standart sapma (uyumsuzluk) ve maks-min fark.
    """
    logits_list = [_probs_to_logits(p) for p in probs_list]
    ents = [_entropy(p) for p in probs_list]
    L_stack = np.stack(logits_list, axis=0)  # (S, N, C)
    mean_L = L_stack.mean(axis=0)
    std_L = L_stack.std(axis=0)
    spread_L = L_stack.max(axis=0) - L_stack.min(axis=0)
    feats = logits_list + ents + [mean_L, std_L, spread_L]
    return np.hstack(feats).astype(np.float32)


def _demo_features(df: pd.DataFrame) -> np.ndarray:
    age = pd.to_numeric(df["Age"], errors="coerce").fillna(75.0).to_numpy(dtype=np.float32)
    sex = np.array([1.0 if str(s).strip().upper().startswith("M") else 0.0 for s in df["Sex"]], dtype=np.float32)
    ge = np.array([uretici_kod(v)[0] for v in df["vendor"]], dtype=np.float32)
    ph = np.array([uretici_kod(v)[1] for v in df["vendor"]], dtype=np.float32)
    is3t = np.array([1.0 if "3" in str(f) else 0.0 for f in df["field"]], dtype=np.float32)
    return np.column_stack([age, (age - 75.0) ** 2, sex, ge, ph, is3t]).astype(np.float32)


def mrmr_sec(X_tr: np.ndarray, y_tr: np.ndarray, k: int = 18) -> np.ndarray:
    n_feat = X_tr.shape[1]
    k = min(k, n_feat)
    if k == n_feat:
        return np.arange(n_feat)
    X_clean = np.nan_to_num(X_tr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float64)
    stds = X_clean.std(axis=0)
    valid = stds > 1e-8
    f_vals = np.zeros(n_feat, dtype=np.float64)
    if valid.any():
        fv, _ = f_classif(X_clean[:, valid], y_tr)
        f_vals[valid] = np.nan_to_num(fv, nan=0.0, posinf=0.0, neginf=0.0)
    Z = np.zeros_like(X_clean)
    Z[:, valid] = (X_clean[:, valid] - X_clean[:, valid].mean(axis=0)) / stds[valid]
    secilen = [int(np.argmax(f_vals))]
    aday = set(range(n_feat)) - set(secilen)
    corr_sum = np.zeros(n_feat, dtype=np.float64)
    N = float(len(X_clean))
    for step in range(1, k):
        son = secilen[-1]
        corr_sum += np.abs((Z.T @ Z[:, son]) / max(N, 1.0))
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


# ---------------- SIMPLEX LOGIT BLEND (0 OVERFIT YALNIZ-MR) ---------------- #


def _simplex_logit_blend_cv(
    prob_oof_list: list[np.ndarray],
    prob_te_list: list[np.ndarray],
    y_cv: np.ndarray,
    val_kat: np.ndarray,
    n_sinif: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Sifir-sizintili CV-ici simpleks logit karisimi:
    Her katta yalnizca egitim katlari (val_kat != kat) uzerinde NLL'i en kucukleyen
    akis agirliklari w >= 0 (sum w = 1) ve sicaklik T > 0 optimize edilir.
    """
    S = len(prob_oof_list)
    L_cv = [_probs_to_logits(p) for p in prob_oof_list]
    L_te = [_probs_to_logits(p) for p in prob_te_list]

    oof = np.zeros((len(y_cv), n_sinif), dtype=np.float32)
    te_p = np.zeros((len(prob_te_list[0]), n_sinif), dtype=np.float32)
    katlar = sorted(np.unique(val_kat))
    w_hist = []

    def _softmax(L: np.ndarray) -> np.ndarray:
        Lm = L - L.max(axis=1, keepdims=True)
        e = np.exp(Lm)
        return e / e.sum(axis=1, keepdims=True)

    for kat in katlar:
        tr_m = val_kat != kat
        va_m = val_kat == kat
        y_tr = y_cv[tr_m]
        # Sinif-dengeli ornek agirliklari (CN/MCI/AD dengesizligini korur)
        counts = np.bincount(y_tr, minlength=n_sinif).astype(np.float64)
        sw = (len(y_tr) / (n_sinif * np.maximum(counts, 1.0)))[y_tr]

        def _obj(params: np.ndarray) -> float:
            raw_w = params[:S]
            w = np.exp(raw_w - raw_w.max())
            w = w / w.sum()
            inv_t = np.exp(np.clip(params[S], -2.0, 2.0))
            L_mix = sum(w[s] * L_cv[s][tr_m] for s in range(S)) * inv_t
            p = _softmax(L_mix)
            # NLL + hafif entropi/uniform duzenlilestirmesi
            nll = -np.average(np.log(np.clip(p[np.arange(len(y_tr)), y_tr], 1e-6, 1.0)), weights=sw)
            reg = 0.005 * float(np.sum((w - 1.0 / S) ** 2))
            return float(nll + reg)

        res = minimize(_obj, np.zeros(S + 1, dtype=np.float64), method="BFGS")
        raw_w = res.x[:S]
        w = np.exp(raw_w - raw_w.max())
        w = w / w.sum()
        inv_t = float(np.exp(np.clip(res.x[S], -2.0, 2.0)))
        w_hist.append(w)

        oof[va_m] = _softmax(sum(w[s] * L_cv[s][va_m] for s in range(S)) * inv_t).astype(np.float32)
        te_p += _softmax(sum(w[s] * L_te[s] for s in range(S)) * inv_t).astype(np.float32) / len(katlar)

    return oof, te_p, np.mean(w_hist, axis=0)


# ---------------- HIZALI HIBRIT META-OGRENICI ---------------- #


def _hizali_meta_cv(
    X_cv: np.ndarray,
    X_te: np.ndarray,
    y_cv: np.ndarray,
    val_kat: np.ndarray,
    n_sinif: int,
    roi_bas: int | None = None,
    roi_bit: int | None = None,
    roi_k: int = 18,
    tohum: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """
    CatBoost + LightGBM + L2-LogReg hibrit meta-ogrenici.
    roi_bas..roi_bit araligi verilirse yalnizca bu katlar-arasi hizali anatomik ROI
    blokunda CV-ici FCQ-mRMR uygular; olasilik/logit, BrainAge ve klinik/AT(N)
    sutunlarini eksiksiz korur.
    """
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

        if roi_bas is not None and roi_bit is not None and (roi_bit - roi_bas) > roi_k:
            sec_local = mrmr_sec(Xtr[:, roi_bas:roi_bit], y_cv[tr_m], k=roi_k)
            sec_global = roi_bas + sec_local
            idx = np.concatenate([
                np.arange(0, roi_bas),
                sec_global,
                np.arange(roi_bit, Xtr.shape[1]),
            ])
            Xtr = Xtr[:, idx]
            Xva = Xva[:, idx]
            Xte = Xte[:, idx]

        # 1) CatBoost (duzenlilestirilmis, NaN-dogal)
        cb = CatBoostClassifier(
            iterations=360,
            learning_rate=0.03,
            depth=4,
            l2_leaf_reg=8.0,
            auto_class_weights="Balanced",
            loss_function="MultiClass" if n_sinif == 3 else "Logloss",
            random_seed=tohum + int(kat),
            thread_count=4,
            verbose=0,
        )
        cb.fit(Xtr, y_cv[tr_m])
        oof_cb[va_m] = cb.predict_proba(Xva)
        te_cb += cb.predict_proba(Xte) / len(katlar)

        # 2) LightGBM (duzenlilestirilmis, NaN-dogal)
        lgb_kw = dict(
            n_estimators=220,
            learning_rate=0.025,
            num_leaves=10,
            min_child_samples=20,
            subsample=0.8,
            colsample_bytree=0.75,
            reg_lambda=6.0,
            class_weight="balanced",
            n_jobs=4,
            random_state=tohum + int(kat),
            verbose=-1,
        )
        if n_sinif == 3:
            lgb_kw.update(objective="multiclass", num_class=3)
        gbm = lgb.LGBMClassifier(**lgb_kw)
        gbm.fit(Xtr, y_cv[tr_m])
        oof_lgb[va_m] = gbm.predict_proba(Xva)
        te_lgb += gbm.predict_proba(Xte) / len(katlar)

        # 3) L2 LogReg (eksik deger medyan + olcekleme; sadece egitim katinda fit!)
        imp = SimpleImputer(strategy="median")
        scl = StandardScaler()
        Xtr_s = scl.fit_transform(imp.fit_transform(Xtr))
        Xva_s = scl.transform(imp.transform(Xva))
        Xte_s = scl.transform(imp.transform(Xte))
        lr = LogisticRegression(
            C=0.15, class_weight="balanced", max_iter=1500, random_state=tohum + int(kat)
        )
        lr.fit(Xtr_s, y_cv[tr_m])
        oof_lr[va_m] = lr.predict_proba(Xva_s)
        te_lr += lr.predict_proba(Xte_s) / len(katlar)

    # CV-ici simpleks agirliklandirma (CatBoost + LightGBM + LogReg)
    oof, te_p, _ = _simplex_logit_blend_cv(
        [oof_cb, oof_lgb, oof_lr], [te_cb, te_lgb, te_lr], y_cv, val_kat, n_sinif
    )
    return oof, te_p


# ---------------- KALIBRASYON & KONFORMAL CEKIMSERLIK ---------------- #


def temperature_scale_fit(y_oof: np.ndarray, p_oof: np.ndarray) -> float:
    """Yalnizca OOF uzerinde NLL'i en kucukleyen sicaklik T > 0 bulur."""
    L = _probs_to_logits(p_oof).astype(np.float64)

    def _nll(log_t: np.ndarray) -> float:
        t = float(np.exp(np.clip(log_t[0], -2.5, 2.5)))
        Lt = L / t
        Lt = Lt - Lt.max(axis=1, keepdims=True)
        e = np.exp(Lt)
        p = e / e.sum(axis=1, keepdims=True)
        return float(-np.mean(np.log(np.clip(p[np.arange(len(y_oof)), y_oof], 1e-7, 1.0))))

    res = minimize(_nll, np.array([0.0]), method="BFGS")
    return float(np.exp(np.clip(res.x[0], -2.5, 2.5)))


def temperature_scale_apply(p: np.ndarray, T: float) -> np.ndarray:
    L = _probs_to_logits(p).astype(np.float64) / float(T)
    L = L - L.max(axis=1, keepdims=True)
    e = np.exp(L)
    return (e / e.sum(axis=1, keepdims=True)).astype(np.float32)


def ece_hesapla(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    acc = (pred == y_true).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    N = float(len(y_true))
    for i in range(n_bins):
        m = (conf > bins[i]) & (conf <= bins[i + 1]) if i > 0 else (conf >= bins[i]) & (conf <= bins[i + 1])
        if m.any():
            ece += (m.sum() / N) * abs(float(acc[m].mean()) - float(conf[m].mean()))
    return float(ece)


def brier_multiclass(y_true: np.ndarray, probs: np.ndarray, n_sinif: int) -> float:
    onehot = np.eye(n_sinif, dtype=np.float64)[y_true]
    return float(np.mean(np.sum((probs.astype(np.float64) - onehot) ** 2, axis=1)))


def kalibrasyon_ve_konformal_analiz(
    gorev: str,
    model_adi: str,
    y_cv: np.ndarray,
    p_oof: np.ndarray,
    y_te: np.ndarray,
    p_te: np.ndarray,
    n_sinif: int,
) -> dict:
    """
    1) Temperature Scaling (OOF'ta fit -> Test'te ECE/Brier/NLL kiyasi)
    2) Secici Cekimserlik (Selective Abstention: %90, %85, %80 kapsama oranlarinda
       OOF'tan belirlenen guven esigiyle Test dogruluk/Macro-F1 artisi)
    3) Split Konformal Tahmin (LAC skoru, alpha=0.10 -> %90 kapsam garantisi, tekil set orani)
    """
    T = temperature_scale_fit(y_cv, p_oof)
    p_oof_cal = temperature_scale_apply(p_oof, T)
    p_te_cal = temperature_scale_apply(p_te, T)

    ece_before = ece_hesapla(y_te, p_te)
    ece_after = ece_hesapla(y_te, p_te_cal)
    brier_before = brier_multiclass(y_te, p_te, n_sinif)
    brier_after = brier_multiclass(y_te, p_te_cal, n_sinif)
    nll_before = float(log_loss(y_te, np.clip(p_te, 1e-6, 1.0), labels=list(range(n_sinif))))
    nll_after = float(log_loss(y_te, np.clip(p_te_cal, 1e-6, 1.0), labels=list(range(n_sinif))))

    # Secici cekimserlik (OOF guven kantiline gore)
    conf_oof = p_oof_cal.max(axis=1)
    conf_te = p_te_cal.max(axis=1)
    pred_te = p_te_cal.argmax(axis=1)

    # Dogru vs yanlis guven ayirimi
    ok_te = pred_te == y_te
    guven_dogru = float(conf_te[ok_te].mean()) if ok_te.any() else np.nan
    guven_yanlis = float(conf_te[~ok_te].mean()) if (~ok_te).any() else np.nan

    secici = {}
    for target_cov in [1.00, 0.90, 0.85, 0.80, 0.75]:
        if target_cov >= 0.999:
            mask = np.ones(len(y_te), dtype=bool)
            tau = 0.0
        else:
            tau = float(np.quantile(conf_oof, 1.0 - target_cov))
            mask = conf_te >= tau
        cov = float(mask.mean())
        if mask.sum() >= 10:
            if n_sinif == 3:
                m = dengeli_metrik_hesapla(y_te[mask], p_te_cal[mask])
                secici[f"cov_{int(target_cov*100)}"] = {
                    "esik": round(tau, 4),
                    "gercek_kapsama": round(cov, 4),
                    "test_f1": round(m["f1"], 4),
                    "test_bacc": round(m["bacc"], 4),
                    "test_acc": round(m["acc"], 4),
                }
            else:
                esik = val_esik_bul(y_cv, p_oof_cal[:, 1])
                m = ikili_metrik_hesapla(y_te[mask], p_te_cal[mask, 1], esik)
                secici[f"cov_{int(target_cov*100)}"] = {
                    "esik": round(tau, 4),
                    "gercek_kapsama": round(cov, 4),
                    "test_f1": round(m["f1"], 4),
                    "test_bacc": round(m["bacc"], 4),
                    "test_acc": round(m["acc"], 4),
                }

    # Split Conformal Prediction (LAC: s_i = 1 - p_cal(y_i | x_i), alpha = 0.10)
    alpha = 0.10
    n_cal = len(y_cv)
    scores_oof = 1.0 - p_oof_cal[np.arange(n_cal), y_cv]
    q_level = min(np.ceil((n_cal + 1) * (1.0 - alpha)) / n_cal, 1.0)
    q_hat = float(np.quantile(scores_oof, q_level, method="higher"))

    pred_sets = (1.0 - p_te_cal) <= q_hat
    # Bos set kalirsa argmax ekle
    bos = pred_sets.sum(axis=1) == 0
    if bos.any():
        pred_sets[bos, p_te_cal[bos].argmax(axis=1)] = True

    emp_cov = float(pred_sets[np.arange(len(y_te)), y_te].mean())
    avg_set_size = float(pred_sets.sum(axis=1).mean())
    singleton_m = pred_sets.sum(axis=1) == 1
    singleton_rate = float(singleton_m.mean())
    singleton_acc = float((p_te_cal[singleton_m].argmax(axis=1) == y_te[singleton_m]).mean()) if singleton_m.any() else np.nan

    return {
        "gorev": gorev,
        "model": model_adi,
        "T_opt": round(T, 4),
        "ece_oncesi": round(ece_before, 4),
        "ece_sonrasi": round(ece_after, 4),
        "brier_oncesi": round(brier_before, 4),
        "brier_sonrasi": round(brier_after, 4),
        "nll_oncesi": round(nll_before, 4),
        "nll_sonrasi": round(nll_after, 4),
        "guven_dogru": round(guven_dogru, 4),
        "guven_yanlis": round(guven_yanlis, 4),
        "konformal_alpha010": {
            "q_hat": round(q_hat, 4),
            "deneysel_kapsama": round(emp_cov, 4),
            "ort_set_boyutu": round(avg_set_size, 3),
            "tekil_karar_orani": round(singleton_rate, 4),
            "tekil_karar_dogruluk": round(singleton_acc, 4) if not np.isnan(singleton_acc) else None,
        },
        "secici_cekimserlik": secici,
    }


# ---------------- ALT-GRUP KIRILIMI (YAS + ALAN + URETICI) ---------------- #


def altgrup_analizi(
    test_df: pd.DataFrame,
    y_te: np.ndarray,
    p_te: np.ndarray,
    y_cv: np.ndarray,
    p_oof: np.ndarray,
    n_sinif: int,
    gorev: str,
    model_adi: str,
) -> list[dict]:
    satirlar = []
    if n_sinif == 3:
        w = oof_carpan_ara_bf1(y_cv, p_oof)
        p_te_w = p_te * w[None, :]
        p_te_w = p_te_w / np.maximum(p_te_w.sum(axis=1, keepdims=True), 1e-8)
        y_pred = p_te_w.argmax(axis=1)
    else:
        esik = val_esik_bul(y_cv, p_oof[:, 1])
        y_pred = (p_te[:, 1] >= esik).astype(int)

    df_t = test_df.copy()
    df_t["_field"] = df_t["field"].astype(str).map(lambda x: "3.0T" if "3" in x else "1.5T")
    df_t["_vendor"] = df_t["vendor"].map(uretici_norm)
    ages = pd.to_numeric(df_t["Age"], errors="coerce").fillna(75.0)
    df_t["_agegrp"] = pd.cut(ages, bins=[-1, 72.999, 79.0, 200], labels=["<73", "73-79", ">79"]).astype(str)

    for kol, pref in [("_field", "Alan"), ("_vendor", "Uretici"), ("_agegrp", "Yas")]:
        for grp in sorted(df_t[kol].unique()):
            m = df_t[kol].values == grp
            if int(m.sum()) < 10 or len(np.unique(y_te[m])) < n_sinif:
                continue
            if n_sinif == 3:
                met = dengeli_metrik_hesapla(y_te[m], p_te_w[m])
                cn_m = m & (y_te == 0)
                cn_fp = float((y_pred[cn_m] > 0).mean()) if cn_m.any() else np.nan
            else:
                met = ikili_metrik_hesapla(y_te[m], p_te[m, 1], esik)
                cn_fp = np.nan
            satirlar.append({
                "gorev": gorev,
                "model": model_adi,
                "kirilim": f"{pref}:{grp}",
                "n": int(m.sum()),
                "test_f1": round(float(met["f1"]), 4),
                "test_auc": round(float(met["auc"]), 4),
                "test_bacc": round(float(met["bacc"]), 4),
                "cn_to_mci_ad_fp": round(cn_fp, 4) if not np.isnan(cn_fp) else np.nan,
            })
    return satirlar


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bolme-dizini", type=Path, default=VARSAYILAN_BOLME_V2)
    ap.add_argument("--d14-dizini", type=Path, default=VARSAYILAN_CIKTI_D14)
    ap.add_argument("--cikti-dizini", type=Path, default=VARSAYILAN_CIKTI_D15)
    ap.add_argument("--roi-k", type=int, default=18)
    ap.add_argument("--tohum", type=int, default=42)
    args = ap.parse_args()

    d14 = args.d14_dizini
    d15 = args.cikti_dizini
    d15.mkdir(parents=True, exist_ok=True)

    mf = pd.read_csv(args.bolme_dizini / "manifest_tam_15t_3t.csv")
    klinik_df = pd.read_csv(args.bolme_dizini / "adnimerge_tam_klinik.csv").set_index("Subject ID")
    atn_df = atn_tablosu_olustur(mf)

    haric_k2 = {"MMSCORE", "MMSE", "CDRSB", "DX", "DIAGNOSIS", "label"}
    tum_num = [c for c in klinik_df.columns if pd.api.types.is_numeric_dtype(klinik_df[c])]
    k2_cols = [c for c in tum_num if c not in haric_k2]
    k3_cols = tum_num
    atn_cols = list(atn_df.columns)

    tum_sonuc = []
    tum_kalib = []
    tum_kirilim = []
    blend_agirliklari = {}

    for gorev in ["smci_pmci", "uc_sinif"]:
        print(f"\n{'='*78}\n[ADIM 2] Hizali Cok-Akisli Fuzyon & Kalibrasyon: {gorev}\n{'='*78}", flush=True)
        cv_df, test_df, y_cv, y_te, n_sinif = bolme_yukle(gorev, args.bolme_dizini)
        val_kat = cv_df["val_kat"].values

        # 1) Deney 14 referanslari (ayni kilitli Test uzerinde elma-elma kiyas)
        for ref_ad, po, pt in [
            ("D14_Ref_ConvNeXt_MIL", d14 / f"oof_convnext_{gorev}.npy", d14 / f"test_convnext_{gorev}.npy"),
            ("D14_Ref_MedNet3D_Sym", d14 / f"oof_mednet_sym_{gorev}.npy", d14 / f"test_mednet_sym_{gorev}.npy"),
            ("D14_Ref_YalnizMR_mRMR_Hizasiz", d14 / f"oof_d14_{gorev}_Yalniz_MR_DerinGomme_mRMR_CatBoost.npy", d14 / f"test_d14_{gorev}_Yalniz_MR_DerinGomme_mRMR_CatBoost.npy"),
            ("D14_Ref_MR_plus_ATN", d14 / f"oof_d14_{gorev}_MR_DerinGomme_mRMR_plus_ATN.npy", d14 / f"test_d14_{gorev}_MR_DerinGomme_mRMR_plus_ATN.npy"),
            ("D14_Ref_K2_plus_ATN", d14 / f"oof_d14_{gorev}_K2_plus_ATN_DerinGomme_CatBoost.npy", d14 / f"test_d14_{gorev}_K2_plus_ATN_DerinGomme_CatBoost.npy"),
            ("D14_Ref_K4_TamMultimodal", d14 / f"oof_d14_{gorev}_K4_Tam_Multimodal_mRMR_CatBoost.npy", d14 / f"test_d14_{gorev}_K4_Tam_Multimodal_mRMR_CatBoost.npy"),
        ]:
            if po.exists() and pt.exists():
                r_oof, r_te = np.load(po), np.load(pt)
                tum_sonuc.append(olasilik_satir_metrik(gorev, ref_ad, y_cv, r_oof, y_te, r_te, n_sinif))
                if ref_ad in ("D14_Ref_ConvNeXt_MIL", "D14_Ref_K4_TamMultimodal"):
                    tum_kirilim.extend(altgrup_analizi(test_df, y_te, r_te, y_cv, r_oof, n_sinif, gorev, ref_ad))

        # 2) Deney 15 MR akislarini topla (TTA varsa TTA, yoksa D14 orijinal + VBM_V3 + ZeroShot)
        stream_specs = [
            ("ConvNeXt_TTA", d15 / f"oof_convnext_tta_{gorev}.npy", d15 / f"test_convnext_tta_{gorev}.npy",
             d14 / f"oof_convnext_{gorev}.npy", d14 / f"test_convnext_{gorev}.npy"),
            ("MedNet3D_TTA", d15 / f"oof_mednet_sym_tta_{gorev}.npy", d15 / f"test_mednet_sym_tta_{gorev}.npy",
             d14 / f"oof_mednet_sym_{gorev}.npy", d14 / f"test_mednet_sym_{gorev}.npy"),
            ("VBM_V3", d15 / f"oof_vbm_v3_{gorev}.npy", d15 / f"test_vbm_v3_{gorev}.npy", None, None),
        ]
        if gorev == "smci_pmci":
            stream_specs.extend([
                ("ConvNeXt_ZS", d15 / "oof_convnext_zeroshot_smci_pmci.npy", d15 / "test_convnext_zeroshot_smci_pmci.npy", None, None),
                ("MedNet3D_ZS", d15 / "oof_mednet_sym_zeroshot_smci_pmci.npy", d15 / "test_mednet_sym_zeroshot_smci_pmci.npy", None, None),
                ("VBM_V3_ZS", d15 / "oof_vbm_v3_zeroshot_smci_pmci.npy", d15 / "test_vbm_v3_zeroshot_smci_pmci.npy", None, None),
            ])

        p_oof_list, p_te_list, p_names = [], [], []
        for ad, po1, pt1, po2, pt2 in stream_specs:
            if po1.exists() and pt1.exists():
                p_oof_list.append(np.load(po1))
                p_te_list.append(np.load(pt1))
                p_names.append(ad)
            elif po2 is not None and po2.exists() and pt2.exists():
                p_oof_list.append(np.load(po2))
                p_te_list.append(np.load(pt2))
                p_names.append(ad + "_raw")
        print(f"  Aktif MR akislari ({len(p_names)}): {p_names}", flush=True)

        # 3) Simplex Logit Blend (Saf Yalniz-MR, 0 asiri uyum)
        oof_blend, te_blend, w_mean = _simplex_logit_blend_cv(p_oof_list, p_te_list, y_cv, val_kat, n_sinif)
        blend_agirliklari[gorev] = {n: round(float(w), 4) for n, w in zip(p_names, w_mean)}
        print(f"  Simplex Logit Agirliklari: {blend_agirliklari[gorev]}", flush=True)
        np.save(d15 / f"oof_d15_{gorev}_T0_LogitBlend_YalnizMR.npy", oof_blend)
        np.save(d15 / f"test_d15_{gorev}_T0_LogitBlend_YalnizMR.npy", te_blend)
        s_bl = olasilik_satir_metrik(gorev, "D15_T0_LogitBlend_YalnizMR", y_cv, oof_blend, y_te, te_blend, n_sinif)
        tum_sonuc.append(s_bl)
        print(f"  >> D15_T0_LogitBlend_YalnizMR       | OOF F1={s_bl['oof_f1']:.4f} AUC={s_bl['oof_auc']:.4f} | Test F1={s_bl['test_f1']:.4f} AUC={s_bl['test_auc']:.4f} BAcc={s_bl['test_bacc']:.4f}", flush=True)
        tum_kalib.append(kalibrasyon_ve_konformal_analiz(gorev, "D15_T0_LogitBlend_YalnizMR", y_cv, oof_blend, y_te, te_blend, n_sinif))
        tum_kirilim.extend(altgrup_analizi(test_df, y_te, te_blend, y_cv, oof_blend, n_sinif, gorev, "D15_T0_LogitBlend_YalnizMR"))

        # 4) Hizali Ozellik Bloklari (Logitler + Entropi + Uyumsuzluk + BrainAge + ROI60)
        X_prob_cv = np.hstack([_stream_feature_block(p_oof_list), _probs_to_logits(oof_blend)])
        X_prob_te = np.hstack([_stream_feature_block(p_te_list), _probs_to_logits(te_blend)])
        bag_cv = np.load(d15 / f"brainage_gap_oof_{gorev}.npy")[:, None]
        bag_te = np.load(d15 / f"brainage_gap_test_{gorev}.npy")[:, None]
        roi_cv = np.load(d15 / f"roi60_res_oof_{gorev}.npy")
        roi_te = np.load(d15 / f"roi60_res_test_{gorev}.npy")
        demo_cv = _demo_features(cv_df)
        demo_te = _demo_features(test_df)

        cv_sids = cv_df["Subject ID"].astype(str)
        te_sids = test_df["Subject ID"].astype(str)
        X_k2_cv = klinik_df.reindex(cv_sids)[k2_cols].to_numpy(dtype=np.float32)
        X_k2_te = klinik_df.reindex(te_sids)[k2_cols].to_numpy(dtype=np.float32)
        X_k3_cv = klinik_df.reindex(cv_sids)[k3_cols].to_numpy(dtype=np.float32)
        X_k3_te = klinik_df.reindex(te_sids)[k3_cols].to_numpy(dtype=np.float32)
        X_atn_cv = atn_df.reindex(cv_sids)[atn_cols].to_numpy(dtype=np.float32)
        X_atn_te = atn_df.reindex(te_sids)[atn_cols].to_numpy(dtype=np.float32)

        # Sabit indeks: [X_prob, BrainAge, ROI60, (...ek modaliteler)]
        roi_bas = X_prob_cv.shape[1] + 1
        roi_bit = roi_bas + roi_cv.shape[1]

        X_mr_base_cv = np.hstack([X_prob_cv, bag_cv, roi_cv])
        X_mr_base_te = np.hstack([X_prob_te, bag_te, roi_te])

        senaryolar = [
            ("D15_T0_Hizali_YalnizMR_Meta", X_mr_base_cv, X_mr_base_te),
            ("D15_T0b_MR_plus_YasCinsTarayici", np.hstack([X_mr_base_cv, demo_cv]), np.hstack([X_mr_base_te, demo_te])),
            ("D15_TB_Hizali_MR_plus_ATN", np.hstack([X_mr_base_cv, X_atn_cv]), np.hstack([X_mr_base_te, X_atn_te])),
            ("D15_K2_MMSE_CDRSB_Haric", np.hstack([X_mr_base_cv, X_k2_cv]), np.hstack([X_mr_base_te, X_k2_te])),
            ("D15_K2_plus_ATN_Daireselliksiz", np.hstack([X_mr_base_cv, X_k2_cv, X_atn_cv]), np.hstack([X_mr_base_te, X_k2_te, X_atn_te])),
            ("D15_K3_Tam_Klinik", np.hstack([X_mr_base_cv, X_k3_cv]), np.hstack([X_mr_base_te, X_k3_te])),
            ("D15_K4_Tam_Multimodal", np.hstack([X_mr_base_cv, X_k3_cv, X_atn_cv]), np.hstack([X_mr_base_te, X_k3_te, X_atn_te])),
        ]

        for ad, Xc, Xt in senaryolar:
            oof_m, te_m = _hizali_meta_cv(
                Xc, Xt, y_cv, val_kat, n_sinif,
                roi_bas=roi_bas, roi_bit=roi_bit, roi_k=args.roi_k, tohum=args.tohum,
            )
            np.save(d15 / f"oof_d15_{gorev}_{ad}.npy", oof_m)
            np.save(d15 / f"test_d15_{gorev}_{ad}.npy", te_m)
            satir = olasilik_satir_metrik(gorev, ad, y_cv, oof_m, y_te, te_m, n_sinif)
            tum_sonuc.append(satir)
            print(
                f"  >> {ad:34s} | OOF F1={satir['oof_f1']:.4f} AUC={satir['oof_auc']:.4f} | "
                f"Test F1={satir['test_f1']:.4f} AUC={satir['test_auc']:.4f} BAcc={satir['test_bacc']:.4f}",
                flush=True,
            )
            if ad in (
                "D15_T0_Hizali_YalnizMR_Meta",
                "D15_T0b_MR_plus_YasCinsTarayici",
                "D15_TB_Hizali_MR_plus_ATN",
                "D15_K2_plus_ATN_Daireselliksiz",
                "D15_K4_Tam_Multimodal",
            ):
                tum_kalib.append(kalibrasyon_ve_konformal_analiz(gorev, ad, y_cv, oof_m, y_te, te_m, n_sinif))
                tum_kirilim.extend(altgrup_analizi(test_df, y_te, te_m, y_cv, oof_m, n_sinif, gorev, ad))

    df_s = pd.DataFrame(tum_sonuc)
    df_k = pd.DataFrame(tum_kirilim)
    df_s.to_csv(d15 / "sonuc_adim2_hizali_fuzyon.csv", index=False)
    df_k.to_csv(d15 / "altgrup_kirilimi_deney15.csv", index=False)
    (d15 / "kalibrasyon_ve_konformal.json").write_text(
        json.dumps(tum_kalib, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (d15 / "simplex_agirliklari.json").write_text(
        json.dumps(blend_agirliklari, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("\n" + "=" * 78)
    print("[OZET TABLO] DENEY 14 vs DENEY 15 (AYNI KILITLI TEST)")
    print("=" * 78)
    print(df_s.to_string(index=False), flush=True)

    print("\n[KALIBRASYON & KONFORMAL CEKIMSERLIK OZETI]")
    for k in tum_kalib:
        c85 = k["secici_cekimserlik"].get("cov_85", {})
        cf = k["konformal_alpha010"]
        print(
            f"  [{k['gorev']:9s}] {k['model']:32s} | T={k['T_opt']:.2f} | "
            f"ECE {k['ece_oncesi']:.4f}->{k['ece_sonrasi']:.4f} | Brier {k['brier_oncesi']:.4f}->{k['brier_sonrasi']:.4f} | "
            f"@85%cov F1={c85.get('test_f1')} | Conf90 cov={cf['deneysel_kapsama']:.3f} single={cf['tekil_karar_orani']:.2f} (acc={cf['tekil_karar_dogruluk']})",
            flush=True,
        )


if __name__ == "__main__":
    main()
