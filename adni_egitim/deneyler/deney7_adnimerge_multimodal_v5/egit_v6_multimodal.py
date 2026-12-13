# -*- coding: utf-8 -*-
"""
egit_v6_multimodal.py — Deney 7: ADNIMERGE2 Multimodal Fuzyon & End-to-End FiLM Hatti.
  - Bolum A: sMCI vs pMCI ve CN/MCI/AD icin 4-katmanli seffaf ablasyon
             (Yalniz MRI -> +Demo/APOE4 -> +NoroPsik -> +Tam Klinik & Yalniz Klinik)
  - Bolum B: sMCI vs pMCI icin Uctan Uca Multimodal FiLM CNN (tab_boyut=38,
             Faz 1 sCN/cAD gorsel transferli efficientnet_b0 + resnet50)
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

from catboost import CatBoostClassifier
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import logit
import seaborn as sns
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

for _akis in (sys.stdout, sys.stderr):
    try:
        _akis.reconfigure(errors="replace")
    except Exception:
        pass

KOK = Path(__file__).resolve().parents[3]
if str(KOK) not in sys.path:
    sys.path.insert(0, str(KOK))

from adni_egitim.deneyler.deney7_adnimerge_multimodal_v5.adnimerge_hazirla import (  # noqa: E402
    KATMAN1_KOLONLAR,
    KATMAN2_KOLONLAR,
    KATMAN3_KOLONLAR,
    TUM_KLINIK_KOLONLAR,
)
from adni_egitim.ortak.bolme_ve_veri import _uc_boyut_cutout, _uc_boyut_otele  # noqa: E402
from adni_egitim.deneyler.deney5_714denek_mni_v4.egit_v4_mni import (  # noqa: E402
    ETIKET_HARITASI as ETIKET_3SINIF,
    _amp_scaler,
    dengeli_metrik_hesapla,
    ram_yukle_v4,
    tohum_sabitle,
)
from adni_egitim.deneyler.deney6_smci_pmci_mni_v4.egit_v5_longitudinal import (  # noqa: E402
    DengeliIkiliOrnekleyici,
    HibritMNI25DIkili,
    IkiliYumusakKayip,
    _git_commit_al,
    agirlik_aktar,
    cikti_klasoru_dogrula,
    degerlendir_ikili,
    ikili_metrik_hesapla,
    val_esik_bul,
)
from adni_egitim.ortak.modeller_v4 import (  # noqa: E402
    ModelEMA,
    V4_OMURGALAR,
    tablo_sol_sag_degistir,
)
from adni_egitim.ortak.ortak_log import early_stop_yaz, epoch_satiri_yaz, kat_basligi_yaz  # noqa: E402

VARSAYILAN_CACHE = Path(r"c:\Users\ahmet\Desktop\ADNI_Dataset\cache_714_mni_v4")
VARSAYILAN_CIKTI = KOK / "adni_egitim" / "cikti" / "deney7_adnimerge_multimodal_v5"
DENEY5_KAYIT = KOK / "adni_egitim" / "cikti" / "deney5_714denek_mni_v4" / "kayitlar"
DENEY6_CIKTI = KOK / "adni_egitim" / "cikti" / "deney6_smci_pmci_mni_v4"


def _guvenli_logit(p: np.ndarray) -> np.ndarray:
    return logit(np.clip(np.asarray(p, dtype=np.float64), 1e-4, 1.0 - 1e-4))


def _tablo_ve_klinik_yukle(
    df: pd.DataFrame,
    veri_kok: Path,
    klinik_df: pd.DataFrame,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Her denek icin 19 stereotaktik/yas/cinsiyet ozelligini ve ADNIMERGE2 klinik kolonlarini dondurur."""
    stereo = np.stack(
        [
            ram_yukle_v4(
                veri_kok,
                str(r["Subject ID"]),
                age=float(r["Age"]) if pd.notna(r["Age"]) else 75.0,
                sex=str(r["Sex"]) if pd.notna(r["Sex"]) else "F",
            )[1]
            for _, r in df.iterrows()
        ],
        axis=0,
    )
    k_birl = df[["Subject ID"]].merge(
        klinik_df[["Subject ID"] + TUM_KLINIK_KOLONLAR], on="Subject ID", how="left"
    )
    return stereo.astype(np.float64), k_birl[TUM_KLINIK_KOLONLAR].copy()


def _kat_tablo_egit_degerlendir(
    X_tum: np.ndarray,
    y_cv: np.ndarray,
    val_kat_arr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    sinif_sayisi: int,
    tohum: int = 2026,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """
    Her katta yalniz egitim kati uzerinde SimpleImputer + StandardScaler fit eder,
    LogisticRegression + LightGBM + CatBoost harmanlar.
    """
    oof_p = np.zeros((len(y_cv), sinif_sayisi), dtype=np.float64) if sinif_sayisi > 2 else np.zeros(len(y_cv), dtype=np.float64)
    te_probs = []
    ozellik_onemleri = np.zeros(X_tum.shape[1], dtype=np.float64)

    for kat in range(5):
        tr_m = val_kat_arr != kat
        va_m = val_kat_arr == kat

        imp = SimpleImputer(strategy="median")
        sc = StandardScaler()
        X_tr = sc.fit_transform(imp.fit_transform(X_tum[tr_m]))
        X_va = sc.transform(imp.transform(X_tum[va_m]))
        X_te_s = sc.transform(imp.transform(X_te))
        y_tr, y_va = y_cv[tr_m], y_cv[va_m]

        lr = LogisticRegression(C=0.25, class_weight="balanced", max_iter=1500, random_state=tohum + kat)
        lr.fit(X_tr, y_tr)

        lgb_m = lgb.LGBMClassifier(
            n_estimators=220,
            learning_rate=0.03,
            num_leaves=7 if sinif_sayisi == 2 else 8,
            max_depth=3,
            min_child_samples=8,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=3.0,
            class_weight="balanced",
            random_state=tohum + kat,
            verbose=-1,
        )
        lgb_m.fit(
            X_tr,
            y_tr,
            eval_set=[(X_va, y_va)],
            callbacks=[lgb.early_stopping(stopping_rounds=25, verbose=False)],
        )
        ozellik_onemleri += lgb_m.feature_importances_ / 5.0

        cb_m = CatBoostClassifier(
            iterations=300,
            learning_rate=0.035,
            depth=4,
            l2_leaf_reg=5.0,
            auto_class_weights="Balanced",
            random_seed=tohum + kat,
            verbose=0,
        )
        cb_m.fit(X_tr, y_tr, eval_set=(X_va, y_va), early_stopping_rounds=30, verbose=False)

        if sinif_sayisi == 2:
            p_va = (
                0.35 * lr.predict_proba(X_va)[:, 1]
                + 0.35 * lgb_m.predict_proba(X_va)[:, 1]
                + 0.30 * cb_m.predict_proba(X_va)[:, 1]
            )
            p_te = (
                0.35 * lr.predict_proba(X_te_s)[:, 1]
                + 0.35 * lgb_m.predict_proba(X_te_s)[:, 1]
                + 0.30 * cb_m.predict_proba(X_te_s)[:, 1]
            )
        else:
            p_va = (
                0.30 * lr.predict_proba(X_va)
                + 0.35 * lgb_m.predict_proba(X_va)
                + 0.35 * cb_m.predict_proba(X_va)
            )
            p_te = (
                0.30 * lr.predict_proba(X_te_s)
                + 0.35 * lgb_m.predict_proba(X_te_s)
                + 0.35 * cb_m.predict_proba(X_te_s)
            )

        oof_p[va_m] = p_va
        te_probs.append(p_te)

    return oof_p, np.mean(te_probs, axis=0), ozellik_onemleri


def bolum_a_smci_pmci_ablasyon(
    veri_kok: Path,
    klinik_df: pd.DataFrame,
    cikti_kok: Path,
    tohum: int = 2026,
) -> tuple[pd.DataFrame, dict]:
    mci_df = pd.read_csv(veri_kok / "bolme_smci_pmci_5kat.csv", encoding="utf-8")
    etiket = {"sMCI": 0, "pMCI": 1}

    cv_orig = mci_df[mci_df["bolum"] == "cv"].copy().reset_index(drop=True)
    te_df = mci_df[mci_df["bolum"] == "test"].copy().reset_index(drop=True)

    # Kat sirasina gore duzenle (Deney 6 tr_oof_p sirasiyla birebir hizali)
    kat_parcalar = [cv_orig[cv_orig["val_kat"] == k].copy() for k in range(5)]
    cv_kat_sirali = pd.concat(kat_parcalar, axis=0)
    kat_indeks_sirasi = cv_kat_sirali.index.to_numpy()  # cv_orig icindeki orijinal indeksler
    cv_df = cv_kat_sirali.reset_index(drop=True)

    y_cv = cv_df["label"].map(etiket).to_numpy()
    y_te = te_df["label"].map(etiket).to_numpy()
    val_kat_arr = cv_df["val_kat"].to_numpy()

    # Deney 6 MRI tahminlerini yukle ve hizalamayi assert ile dogrula
    mri_cv_cols, mri_te_cols, mri_adlar = [], [], []
    for omurga in V4_OMURGALAR:
        npz = np.load(DENEY6_CIKTI / "kayitlar" / f"{omurga}_deney6_tahminler.npz")
        assert np.array_equal(npz["tr_oof_y"].astype(int), y_cv), f"{omurga} OOF y hizalama hatasi!"
        assert np.array_equal(npz["test_y"].astype(int), y_te), f"{omurga} Test y hizalama hatasi!"

        tr_cv_logit = _guvenli_logit(npz["tr_oof_p"])
        zs_cv_hizali = _guvenli_logit(npz["zs_cv_p"][kat_indeks_sirasi])
        tr_te_logit = _guvenli_logit(npz["tr_te_p"])
        zs_te_logit = _guvenli_logit(npz["zs_te_p"])

        mri_cv_cols.extend([tr_cv_logit, zs_cv_hizali])
        mri_te_cols.extend([tr_te_logit, zs_te_logit])
        mri_adlar.extend([f"{omurga}_tr_logit", f"{omurga}_zs_logit"])

    mri_cv_mat = np.column_stack(mri_cv_cols)
    mri_te_mat = np.column_stack(mri_te_cols)

    stereo_cv, k_cv_df = _tablo_ve_klinik_yukle(cv_df, veri_kok, klinik_df)
    stereo_te, k_te_df = _tablo_ve_klinik_yukle(te_df, veri_kok, klinik_df)

    mri_tum_cv = np.hstack([mri_cv_mat, stereo_cv])
    mri_tum_te = np.hstack([mri_te_mat, stereo_te])
    stereo_adlar = [f"stereo_{i}" for i in range(stereo_cv.shape[1])]

    k1_cv = k_cv_df[KATMAN1_KOLONLAR].to_numpy(dtype=np.float64)
    k1_te = k_te_df[KATMAN1_KOLONLAR].to_numpy(dtype=np.float64)
    k2_cv = k_cv_df[KATMAN1_KOLONLAR + KATMAN2_KOLONLAR].to_numpy(dtype=np.float64)
    k2_te = k_te_df[KATMAN1_KOLONLAR + KATMAN2_KOLONLAR].to_numpy(dtype=np.float64)
    k3_cv = k_cv_df[TUM_KLINIK_KOLONLAR].to_numpy(dtype=np.float64)
    k3_te = k_te_df[TUM_KLINIK_KOLONLAR].to_numpy(dtype=np.float64)

    kumeler = [
        ("K0_Yalniz_MRI", mri_tum_cv, mri_tum_te, mri_adlar + stereo_adlar),
        ("K1_MRI_Demo_APOE4", np.hstack([mri_tum_cv, k1_cv]), np.hstack([mri_tum_te, k1_te]), mri_adlar + stereo_adlar + KATMAN1_KOLONLAR),
        ("K2_MRI_Demo_APOE4_NoroPsik", np.hstack([mri_tum_cv, k2_cv]), np.hstack([mri_tum_te, k2_te]), mri_adlar + stereo_adlar + KATMAN1_KOLONLAR + KATMAN2_KOLONLAR),
        ("K3_Tam_Multimodal", np.hstack([mri_tum_cv, k3_cv]), np.hstack([mri_tum_te, k3_te]), mri_adlar + stereo_adlar + TUM_KLINIK_KOLONLAR),
        ("Yalniz_Klinik_K2", k2_cv, k2_te, KATMAN1_KOLONLAR + KATMAN2_KOLONLAR),
        ("Yalniz_Klinik_K3", k3_cv, k3_te, TUM_KLINIK_KOLONLAR),
    ]

    satirlar = []
    tahmin_sakla = {"y_cv": y_cv, "y_te": y_te}
    for ad, X_cv, X_te, col_names in kumeler:
        oof_p, te_p, imp_arr = _kat_tablo_egit_degerlendir(X_cv, y_cv, val_kat_arr, X_te, y_te, 2, tohum=tohum)
        esik = val_esik_bul(y_cv, oof_p)
        oof_m = ikili_metrik_hesapla(y_cv, oof_p, esik=esik)
        te_m = ikili_metrik_hesapla(y_te, te_p, esik=esik)
        satirlar.append(
            {
                "Yontem": ad,
                "OOF_AUC": round(oof_m["auc"], 4),
                "OOF_BAcc": round(oof_m["bacc"], 4),
                "OOF_F1": round(oof_m["f1"], 4),
                "Test_AUC": round(te_m["auc"], 4),
                "Test_BAcc": round(te_m["bacc"], 4),
                "Test_F1": round(te_m["f1"], 4),
                "Test_Sens_pMCI": round(te_m["sens"], 4),
                "Test_Spec_sMCI": round(te_m["spec"], 4),
                "Esik": round(esik, 3),
            }
        )
        tahmin_sakla[ad] = {"oof_p": oof_p, "te_p": te_p, "te_m": te_m, "imp": imp_arr, "cols": col_names}
        print(
            f"  [sMCI/pMCI {ad}] OOF AUC={oof_m['auc']:.4f} | Test AUC={te_m['auc']:.4f} "
            f"BAcc={te_m['bacc']:.4f} F1={te_m['f1']:.4f}",
            flush=True,
        )

    # K3 ozellik onemi grafigi
    k3_info = tahmin_sakla["K3_Tam_Multimodal"]
    imp_df = pd.DataFrame({"ozellik": k3_info["cols"], "onem": k3_info["imp"]}).sort_values("onem", ascending=False).head(15)
    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    sns.barplot(data=imp_df, x="onem", y="ozellik", color="#2b6cb0", ax=ax)
    ax.set_title("Deney 7 (sMCI vs pMCI K3) — LightGBM Ilk 15 Ozellik Onemi")
    ax.set_xlabel("Ortalama Onem (5-Kat)")
    ax.set_ylabel("")
    plt.tight_layout()
    plt.savefig(cikti_kok / "grafikler" / "deney7_ozellik_onemi_smci_pmci.png", dpi=135)
    plt.close(fig)

    return pd.DataFrame(satirlar), tahmin_sakla


def bolum_a_3sinif_ablasyon(
    veri_kok: Path,
    klinik_df: pd.DataFrame,
    cikti_kok: Path,
    tohum: int = 2026,
) -> tuple[pd.DataFrame, dict]:
    b_df = pd.read_csv(veri_kok / "bolme_714_5kat.csv", encoding="utf-8")
    cv_orig = b_df[b_df["bolum"] == "cv"].copy().reset_index(drop=True)
    te_df = b_df[b_df["bolum"] == "test"].copy().reset_index(drop=True)

    cv_df = pd.concat([cv_orig[cv_orig["val_kat"] == k].copy() for k in range(5)], axis=0).reset_index(drop=True)
    y_cv = cv_df["label"].map(ETIKET_3SINIF).to_numpy()
    y_te = te_df["label"].map(ETIKET_3SINIF).to_numpy()
    val_kat_arr = cv_df["val_kat"].to_numpy()

    mri_cv_cols, mri_te_cols = [], []
    for omurga in V4_OMURGALAR:
        npz = np.load(DENEY5_KAYIT / f"{omurga}_v4_tahminler.npz")
        assert np.array_equal(npz["oof_y"].astype(int), y_cv), f"3-sinif {omurga} OOF y hizalama hatasi!"
        assert np.array_equal(npz["test_y"].astype(int), y_te), f"3-sinif {omurga} Test y hizalama hatasi!"
        mri_cv_cols.append(_guvenli_logit(npz["oof_prob"]))
        mri_te_cols.append(_guvenli_logit(npz["test_prob"]))

    mri_cv_mat = np.hstack(mri_cv_cols)
    mri_te_mat = np.hstack(mri_te_cols)

    stereo_cv, k_cv_df = _tablo_ve_klinik_yukle(cv_df, veri_kok, klinik_df)
    stereo_te, k_te_df = _tablo_ve_klinik_yukle(te_df, veri_kok, klinik_df)

    mri_tum_cv = np.hstack([mri_cv_mat, stereo_cv])
    mri_tum_te = np.hstack([mri_te_mat, stereo_te])

    k1_cv = k_cv_df[KATMAN1_KOLONLAR].to_numpy(dtype=np.float64)
    k1_te = k_te_df[KATMAN1_KOLONLAR].to_numpy(dtype=np.float64)
    k2_cv = k_cv_df[KATMAN1_KOLONLAR + KATMAN2_KOLONLAR].to_numpy(dtype=np.float64)
    k2_te = k_te_df[KATMAN1_KOLONLAR + KATMAN2_KOLONLAR].to_numpy(dtype=np.float64)
    k3_cv = k_cv_df[TUM_KLINIK_KOLONLAR].to_numpy(dtype=np.float64)
    k3_te = k_te_df[TUM_KLINIK_KOLONLAR].to_numpy(dtype=np.float64)

    kumeler = [
        ("K0_Yalniz_MRI", mri_tum_cv, mri_tum_te),
        ("K1_MRI_Demo_APOE4", np.hstack([mri_tum_cv, k1_cv]), np.hstack([mri_tum_te, k1_te])),
        ("K2_MRI_Demo_APOE4_NoroPsik", np.hstack([mri_tum_cv, k2_cv]), np.hstack([mri_tum_te, k2_te])),
        ("K3_Tam_Multimodal", np.hstack([mri_tum_cv, k3_cv]), np.hstack([mri_tum_te, k3_te])),
        ("Yalniz_Klinik_K2", k2_cv, k2_te),
        ("Yalniz_Klinik_K3", k3_cv, k3_te),
    ]

    satirlar = []
    sakla = {}
    for ad, X_cv, X_te in kumeler:
        oof_p, te_p, _ = _kat_tablo_egit_degerlendir(X_cv, y_cv, val_kat_arr, X_te, y_te, 3, tohum=tohum)
        oof_m = dengeli_metrik_hesapla(y_cv, oof_p)
        te_m = dengeli_metrik_hesapla(y_te, te_p)
        satirlar.append(
            {
                "Yontem": ad,
                "OOF_BF1": round(oof_m["bf1"], 4),
                "OOF_F1": round(oof_m["f1"], 4),
                "OOF_AUC": round(oof_m["auc"], 4),
                "Test_F1": round(te_m["f1"], 4),
                "Test_BAcc": round(te_m["bacc"], 4),
                "Test_AUC": round(te_m["auc"], 4),
            }
        )
        sakla[ad] = {"te_m": te_m, "oof_m": oof_m}
        print(
            f"  [3-Sinif {ad}] OOF BF1={oof_m['bf1']:.4f} AUC={oof_m['auc']:.4f} | "
            f"Test F1={te_m['f1']:.4f} BAcc={te_m['bacc']:.4f} AUC={te_m['auc']:.4f}",
            flush=True,
        )

    # K2 karmasiklik matrisi
    cm_k2 = np.array(sakla["K2_MRI_Demo_APOE4_NoroPsik"]["te_m"]["cm"])
    m_k2 = sakla["K2_MRI_Demo_APOE4_NoroPsik"]["te_m"]
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    sns.heatmap(cm_k2, annot=True, fmt="d", cmap="Blues", xticklabels=["CN", "MCI", "AD"], yticklabels=["CN", "MCI", "AD"], ax=ax)
    ax.set_xlabel("Tahmin")
    ax.set_ylabel("Gercek")
    ax.set_title(f"3-Sinif K2 Multimodal Test CM (F1={m_k2['f1']:.3f}, AUC={m_k2['auc']:.3f})")
    plt.tight_layout()
    plt.savefig(cikti_kok / "grafikler" / "deney7_en_iyi_cm_3sinif_k2.png", dpi=135)
    plt.close(fig)

    return pd.DataFrame(satirlar), sakla


def _flip_38(tab38: np.ndarray) -> np.ndarray:
    """Ilk 19 stereotaktik ozellikte L-R flip uygular; 19..37 klinik kolonlari sabit tutar."""
    out = tab38.copy()
    out[..., :19] = tablo_sol_sag_degistir(out[..., :19])
    return out


class ADNIMNIV6MultimodalVeriSeti(Dataset):
    """(96, 112, 96) hacim + 19 stereotaktik + 19 ADNIMERGE2 klinik (toplam 38 ozellik)."""

    def __init__(
        self,
        df: pd.DataFrame,
        veri_kok: Path,
        klinik_map: dict[str, np.ndarray],
        etiket_haritasi: dict[str, int],
        imputer: SimpleImputer,
        scaler: StandardScaler,
        egitim: bool = False,
        tohum: int = 2026,
    ):
        alt = df[df["label"].isin(etiket_haritasi.keys())].copy().reset_index(drop=True)
        alt["etiket"] = alt["label"].map(etiket_haritasi).astype(int)
        self.df = alt
        self.veri_kok = Path(veri_kok)
        self.klinik_map = klinik_map
        self.imputer = imputer
        self.scaler = scaler
        self.egitim = egitim
        self.tohum = int(tohum)
        self._rng = None

    def _rng_al(self) -> np.random.Generator:
        if self._rng is None:
            self._rng = np.random.default_rng((torch.initial_seed() + self.tohum) % 2**32)
        return self._rng

    def __len__(self) -> int:
        return len(self.df)

    def etiketler(self) -> np.ndarray:
        return self.df["etiket"].to_numpy()

    def __getitem__(self, idx: int):
        satir = self.df.iloc[idx]
        sid = str(satir["Subject ID"])
        age = float(satir["Age"]) if pd.notna(satir["Age"]) else 75.0
        sex = str(satir["Sex"]) if pd.notna(satir["Sex"]) else "F"

        vol_orig, tab_stereo = ram_yukle_v4(self.veri_kok, sid, age=age, sex=sex)
        klinik_ham = self.klinik_map[sid]
        tab38_ham = np.concatenate([tab_stereo, klinik_ham]).astype(np.float32)

        arr = vol_orig.copy()
        if self.egitim:
            rng = self._rng_al()
            if rng.random() < 0.5:
                arr = arr[:, :, ::-1].copy()
                tab38_ham = _flip_38(tab38_ham)
            olcek = float(rng.uniform(0.92, 1.08))
            kayma = float(rng.uniform(-0.04, 0.04))
            fg = np.abs(arr) > 1e-4
            arr[fg] = arr[fg] * olcek + kayma
            if rng.random() < 0.45:
                arr[fg] = arr[fg] + rng.normal(0.0, 0.015, size=int(fg.sum())).astype(np.float32)

        x = torch.from_numpy(arr).unsqueeze(0)
        if self.egitim:
            rng = self._rng_al()
            if rng.random() < 0.6:
                x = _uc_boyut_otele(x, max_kayma=2, rng=rng)
            if rng.random() < 0.25:
                x = _uc_boyut_cutout(x, rng, blok=(6, 14, 14))

        tab_olcek = self.scaler.transform(self.imputer.transform(tab38_ham[None, :]))[0].astype(np.float32)
        tab_flip_olcek = self.scaler.transform(self.imputer.transform(_flip_38(tab38_ham)[None, :]))[0].astype(np.float32)

        if self.egitim:
            rng = self._rng_al()
            if rng.random() < 0.8:
                tab_olcek = tab_olcek + rng.normal(0.0, 0.07, size=tab_olcek.shape).astype(np.float32)

        return (
            x.float(),
            torch.from_numpy(tab_olcek),
            torch.from_numpy(tab_flip_olcek),
            int(satir["etiket"]),
            sid,
        )


def _e2e_kat_egit(
    model_adi: str,
    kat_no: int,
    mci_df: pd.DataFrame,
    veri_kok: Path,
    cikti_kok: Path,
    klinik_map: dict[str, np.ndarray],
    etiket: dict[str, int],
    cihaz: torch.device,
    args,
) -> dict:
    tr_df = mci_df[(mci_df["bolum"] == "cv") & (mci_df["val_kat"] != kat_no)].copy().reset_index(drop=True)
    va_df = mci_df[(mci_df["bolum"] == "cv") & (mci_df["val_kat"] == kat_no)].copy().reset_index(drop=True)
    te_df = mci_df[mci_df["bolum"] == "test"].copy().reset_index(drop=True)

    tr_tab38 = np.stack(
        [
            np.concatenate(
                [
                    ram_yukle_v4(veri_kok, str(r["Subject ID"]), float(r["Age"]), str(r["Sex"]))[1],
                    klinik_map[str(r["Subject ID"])],
                ]
            )
            for _, r in tr_df.iterrows()
        ],
        axis=0,
    )
    imp = SimpleImputer(strategy="median")
    sc = StandardScaler()
    sc.fit(imp.fit_transform(tr_tab38))

    tr_ds = ADNIMNIV6MultimodalVeriSeti(tr_df, veri_kok, klinik_map, etiket, imp, sc, egitim=True, tohum=args.tohum + kat_no)
    va_ds = ADNIMNIV6MultimodalVeriSeti(va_df, veri_kok, klinik_map, etiket, imp, sc, egitim=False, tohum=args.tohum)
    te_ds = ADNIMNIV6MultimodalVeriSeti(te_df, veri_kok, klinik_map, etiket, imp, sc, egitim=False, tohum=args.tohum)

    smp = DengeliIkiliOrnekleyici(tr_ds.etiketler(), tohum=args.tohum + kat_no)
    tr_dl = DataLoader(tr_ds, batch_size=args.batch, sampler=smp, num_workers=0, pin_memory=torch.cuda.is_available(), drop_last=True)
    va_dl = DataLoader(va_ds, batch_size=args.batch * 2, shuffle=False, num_workers=0, pin_memory=torch.cuda.is_available())
    te_dl = DataLoader(te_ds, batch_size=args.batch * 2, shuffle=False, num_workers=0, pin_memory=torch.cuda.is_available())

    agirlik_yol = cikti_kok / "agirliklar" / f"e2e_multimodal_{model_adi}_kat{kat_no}.pth"
    agirlik_yol.parent.mkdir(parents=True, exist_ok=True)

    model = HibritMNI25DIkili(model_adi, on_egitimli=not args.on_egitimsiz, tab_boyut=38).to(cihaz)
    faz1_ckpt = DENEY6_CIKTI / "agirliklar" / f"faz1_scn_cad_{model_adi}_kat{kat_no}.pth"
    if faz1_ckpt.exists():
        ck = torch.load(faz1_ckpt, map_location=cihaz, weights_only=False)
        n_yuk = agirlik_aktar(model, ck["model"])
        if kat_no == 0:
            print(f"    [E2E Transfer] {faz1_ckpt.name} -> {n_yuk} katman aktarildi (tab_boyut=38)", flush=True)

    kriter = IkiliYumusakKayip(eps=0.05)
    amp_scaler = _amp_scaler(cihaz)
    model.govde_ac("donuk" if args.isinma_epoch > 0 else "son_blok")
    opt = torch.optim.AdamW(model.parametre_gruplari(args.lr), weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epoch, 1))
    ema = None

    en_iyi_skor, en_iyi_ep, sabir = -1e9, 1, 0
    kat_basligi_yaz(model_adi, "E2E_Multimodal", kat_no, len(tr_ds), len(va_ds), len(te_ds))
    for ep in range(1, args.epoch + 1):
        ep_bas = time.time()
        if args.isinma_epoch > 0 and ep == args.isinma_epoch + 1:
            model.govde_ac("son_blok")
            opt = torch.optim.AdamW(model.parametre_gruplari(args.lr), weight_decay=2e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epoch - args.isinma_epoch, 1))
            ema = ModelEMA(model, decay=0.990)

        model.train()
        tr_top, tr_n = 0.0, 0
        tr_y, tr_p = [], []
        for x_vol, x_tab, _, y, _ in tr_dl:
            x_vol = x_vol.to(cihaz, non_blocking=True)
            x_tab = x_tab.to(cihaz, non_blocking=True)
            y = y.to(cihaz, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(cihaz.type == "cuda")):
                logit_v = model(x_vol, x_tab)
                loss = kriter(logit_v, y)
            amp_scaler.scale(loss).backward()
            amp_scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            amp_scaler.step(opt)
            amp_scaler.update()
            if ema is not None:
                ema.guncelle(model)

            tr_top += float(loss.item()) * x_vol.size(0)
            tr_n += x_vol.size(0)
            tr_y.append(y.detach().cpu().numpy())
            tr_p.append(torch.sigmoid(logit_v.detach().float()).cpu().numpy())

        sched.step()
        tr_loss = tr_top / max(tr_n, 1)
        tr_m = ikili_metrik_hesapla(np.concatenate(tr_y), np.concatenate(tr_p))
        eval_m = ema.ema if ema is not None else model
        va_loss, va_y, va_p, _ = degerlendir_ikili(eval_m, va_dl, cihaz, kriter, tta=False, ozellik_don=False)
        va_m = ikili_metrik_hesapla(va_y, va_p)
        te_loss, te_y, te_p, _ = degerlendir_ikili(eval_m, te_dl, cihaz, kriter, tta=False, ozellik_don=False)
        te_m = ikili_metrik_hesapla(te_y, te_p)
        va_auc = va_m["auc"] if np.isfinite(va_m["auc"]) else va_m["bacc"]
        skor = 0.60 * va_auc + 0.40 * va_m["bacc"]

        en_iyi_mi = skor > en_iyi_skor
        if en_iyi_mi:
            en_iyi_skor = skor
            en_iyi_ep = ep
            sabir = 0
            torch.save({"model": eval_m.state_dict(), "epoch": ep, "va_metrik": va_m}, agirlik_yol)
        else:
            if ep >= max(7, args.isinma_epoch + 3):
                sabir += 1

        epoch_satiri_yaz(
            ep, args.epoch, tr_loss, tr_m, va_loss, va_m,
            te_loss=te_loss, te_m=te_m, en_iyi=en_iyi_mi,
            sure_sn=time.time() - ep_bas, uc_sinif=False,
        )
        if sabir >= args.sabir:
            early_stop_yaz(ep, sabir, en_iyi_ep, en_iyi_skor)
            break

    ck = torch.load(agirlik_yol, map_location=cihaz, weights_only=False)
    model.load_state_dict(ck["model"])
    _, va_y, va_p, _ = degerlendir_ikili(model, va_dl, cihaz, kriter, tta=True, ozellik_don=False)
    _, te_y, te_p, _ = degerlendir_ikili(model, te_dl, cihaz, kriter, tta=True, ozellik_don=False)
    return {"en_iyi_epoch": en_iyi_ep, "va_y": va_y, "va_prob": va_p, "te_y": te_y, "te_prob": te_p}


def deney_indeksine_ekle(cikti_kok: Path, en_iyi_mci: pd.Series, en_iyi_3s_k2: pd.Series) -> None:
    indeks_yol = KOK / "adni_egitim" / "cikti" / "DENEY_INDEKSI.md"
    klasor_adi = f"`{cikti_kok.name}/`"
    yeni_satir = (
        f"| {klasor_adi} | `ADNIMERGE2` Multimodal (`sMCI/pMCI` + `CN/MCI/AD`) | "
        f"4-katmanli ablasyon + E2E FiLM (`tab=38`) (`sMCI/pMCI`: CV ile secilen `{en_iyi_mci['Yontem']}` OOF AUC `{en_iyi_mci['OOF_AUC']:.4f}`, test AUC `{en_iyi_mci['Test_AUC']:.4f}`, "
        f"`3-sinif K2`: F1 `{en_iyi_3s_k2['Test_F1']:.4f}`) | Tamamlandı |"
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
    print("== Deney 7 Multimodal Duman Testi Basliyor ==", flush=True)
    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        (td / "kayitlar").mkdir()
        (td / "kayitlar" / "d.json").write_text("{}", encoding="utf-8")
        engellendi = False
        try:
            cikti_klasoru_dogrula(td, uzerine_yaz=False)
        except RuntimeError:
            engellendi = True
        assert engellendi, "Klasor ezme korumasi calismadi!"
    print("[OK] Izole klasor ezme korumasi dogrulandi", flush=True)

    # L-R flip klinik korunum testi
    t38 = np.arange(38, dtype=np.float32)
    t38_f = _flip_38(t38)
    assert np.allclose(t38[19:], t38_f[19:]) and np.allclose(t38_f[0:3], t38[3:6]), "L-R flip 38 hatasi!"
    print("[OK] 38-ozellikli L-R flip (klinik kolon korunumu) dogrulandi", flush=True)

    kriter = IkiliYumusakKayip()
    x_v = torch.randn(4, 1, 96, 112, 96, device=cihaz)
    x_t = torch.randn(4, 38, device=cihaz)
    y_t = torch.tensor([0, 1, 0, 1], device=cihaz)
    for ad in ("efficientnet_b0", "resnet50"):
        m_eski = HibritMNI25DIkili(ad, on_egitimli=False, tab_boyut=19).to(cihaz)
        m_yeni = HibritMNI25DIkili(ad, on_egitimli=False, tab_boyut=38).to(cihaz)
        n_akt = agirlik_aktar(m_yeni, m_eski.state_dict())
        assert n_akt > 50, f"Kismi aktarim yetersiz: {n_akt}"
        m_yeni.govde_ac("son_blok")
        out = m_yeni(x_v, x_t)
        loss = kriter(out, y_t)
        loss.backward()
        print(f"[OK] {ad} (tab_boyut=38): kismi aktarim={n_akt}, loss={float(loss.item()):.3f}", flush=True)

    print("== DENEY 7 DUMAN TESTI BASARILI ==", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Deney 7: ADNIMERGE2 Multimodal Fuzyon & E2E FiLM")
    p.add_argument("--duman_testi", action="store_true")
    p.add_argument("--cikti", default=str(VARSAYILAN_CIKTI))
    p.add_argument("--uzerine_yaz", action="store_true")
    p.add_argument("--veri_kok", default=str(VARSAYILAN_CACHE))
    p.add_argument("--klinik_csv", default=str(VARSAYILAN_CACHE / "adnimerge_klinik_714.csv"))
    p.add_argument("--e2e_modeller", nargs="+", default=["efficientnet_b0", "resnet50"], choices=V4_OMURGALAR)
    p.add_argument("--epoch", type=int, default=20)
    p.add_argument("--isinma_epoch", type=int, default=4)
    p.add_argument("--sabir", type=int, default=6)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--tohum", type=int, default=2026)
    p.add_argument("--on_egitimsiz", action="store_true")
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

    yapilandirma = {
        "tarih": datetime.now().isoformat(timespec="seconds"),
        "git_commit": _git_commit_al(),
        "cihaz": str(cihaz),
        "gpu": gpu_ad,
        "argumanlar": vars(args),
    }
    (cikti_kok / "deney_yapilandirma.json").write_text(
        json.dumps(yapilandirma, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    veri_kok = Path(args.veri_kok)
    klinik_df = pd.read_csv(args.klinik_csv, encoding="utf-8")
    klinik_df["Subject ID"] = klinik_df["Subject ID"].astype(str).str.strip()

    print("=== BOLUM A.1: sMCI vs pMCI 4-Katmanli Multimodal Ablasyon ===", flush=True)
    mci_tablo_df, mci_sakla = bolum_a_smci_pmci_ablasyon(veri_kok, klinik_df, cikti_kok, tohum=args.tohum)

    print("\n=== BOLUM A.2: CN / MCI / AD (714 Denek) 4-Katmanli Multimodal Ablasyon ===", flush=True)
    uc_tablo_df, _ = bolum_a_3sinif_ablasyon(veri_kok, klinik_df, cikti_kok, tohum=args.tohum)

    print("\n=== BOLUM B: sMCI vs pMCI End-to-End Multimodal FiLM (tab_boyut=38) ===", flush=True)
    mci_df = pd.read_csv(veri_kok / "bolme_smci_pmci_5kat.csv", encoding="utf-8")
    etiket_mci = {"sMCI": 0, "pMCI": 1}
    te_y_ref = mci_sakla["y_te"]
    oof_y_ref = mci_sakla["y_cv"]

    klinik_map = {
        str(r["Subject ID"]): r[TUM_KLINIK_KOLONLAR].to_numpy(dtype=np.float32)
        for _, r in klinik_df.iterrows()
    }

    e2e_sonuclar = {}
    e2e_satirlar = []
    for model_adi in args.e2e_modeller:
        oof_y_l, oof_p_l, te_p_l = [], [], []
        for kat in range(5):
            tohum_sabitle(args.tohum + 500 + kat)
            rk = _e2e_kat_egit(model_adi, kat, mci_df, veri_kok, cikti_kok, klinik_map, etiket_mci, cihaz, args)
            oof_y_l.append(rk["va_y"])
            oof_p_l.append(rk["va_prob"])
            te_p_l.append(rk["te_prob"])

        oof_y = np.concatenate(oof_y_l)
        oof_p = np.concatenate(oof_p_l)
        te_p = np.mean(te_p_l, axis=0)
        assert np.array_equal(oof_y, oof_y_ref), "E2E OOF y hizalama hatasi!"

        esik = val_esik_bul(oof_y, oof_p)
        oof_m = ikili_metrik_hesapla(oof_y, oof_p, esik=esik)
        te_m = ikili_metrik_hesapla(te_y_ref, te_p, esik=esik)
        e2e_sonuclar[model_adi] = {"oof_p": oof_p, "te_p": te_p, "oof_auc": oof_m["auc"]}
        e2e_satirlar.append(
            {
                "Yontem": f"E2E_Multimodal_FiLM_{model_adi}",
                "OOF_AUC": round(oof_m["auc"], 4),
                "OOF_BAcc": round(oof_m["bacc"], 4),
                "OOF_F1": round(oof_m["f1"], 4),
                "Test_AUC": round(te_m["auc"], 4),
                "Test_BAcc": round(te_m["bacc"], 4),
                "Test_F1": round(te_m["f1"], 4),
                "Test_Sens_pMCI": round(te_m["sens"], 4),
                "Test_Spec_sMCI": round(te_m["spec"], 4),
                "Esik": round(esik, 3),
            }
        )
        print(
            f"  [E2E {model_adi}] OOF AUC={oof_m['auc']:.4f} | Test AUC={te_m['auc']:.4f} "
            f"BAcc={te_m['bacc']:.4f} F1={te_m['f1']:.4f}",
            flush=True,
        )

    # 2-Omurga E2E FiLM Toplulugu + Super Hibrit (E2E + Late K3)
    if len(e2e_sonuclar) >= 2:
        adlar = list(e2e_sonuclar.keys())
        w = np.array([max(e2e_sonuclar[a]["oof_auc"], 0.5) for a in adlar], dtype=np.float64)
        w /= w.sum()
        e2e_oof_ens = sum(wi * e2e_sonuclar[a]["oof_p"] for wi, a in zip(w, adlar))
        e2e_te_ens = sum(wi * e2e_sonuclar[a]["te_p"] for wi, a in zip(w, adlar))
        e2e_esik = val_esik_bul(oof_y_ref, e2e_oof_ens)
        e2e_oof_m = ikili_metrik_hesapla(oof_y_ref, e2e_oof_ens, esik=e2e_esik)
        e2e_te_m = ikili_metrik_hesapla(te_y_ref, e2e_te_ens, esik=e2e_esik)
        e2e_satirlar.append(
            {
                "Yontem": "E2E_Multimodal_FiLM_Topluluk",
                "OOF_AUC": round(e2e_oof_m["auc"], 4),
                "OOF_BAcc": round(e2e_oof_m["bacc"], 4),
                "OOF_F1": round(e2e_oof_m["f1"], 4),
                "Test_AUC": round(e2e_te_m["auc"], 4),
                "Test_BAcc": round(e2e_te_m["bacc"], 4),
                "Test_F1": round(e2e_te_m["f1"], 4),
                "Test_Sens_pMCI": round(e2e_te_m["sens"], 4),
                "Test_Spec_sMCI": round(e2e_te_m["spec"], 4),
                "Esik": round(e2e_esik, 3),
            }
        )

        # Super Hibrit: 0.5 * E2E Topluluk + 0.5 * Late K3 Tam Multimodal
        k3_oof = mci_sakla["K3_Tam_Multimodal"]["oof_p"]
        k3_te = mci_sakla["K3_Tam_Multimodal"]["te_p"]
        sup_oof = 0.5 * e2e_oof_ens + 0.5 * k3_oof
        sup_te = 0.5 * e2e_te_ens + 0.5 * k3_te
        sup_esik = val_esik_bul(oof_y_ref, sup_oof)
        sup_oof_m = ikili_metrik_hesapla(oof_y_ref, sup_oof, esik=sup_esik)
        sup_te_m = ikili_metrik_hesapla(te_y_ref, sup_te, esik=sup_esik)
        e2e_satirlar.append(
            {
                "Yontem": "Super_Hibrit_E2E_plus_Late_K3",
                "OOF_AUC": round(sup_oof_m["auc"], 4),
                "OOF_BAcc": round(sup_oof_m["bacc"], 4),
                "OOF_F1": round(sup_oof_m["f1"], 4),
                "Test_AUC": round(sup_te_m["auc"], 4),
                "Test_BAcc": round(sup_te_m["bacc"], 4),
                "Test_F1": round(sup_te_m["f1"], 4),
                "Test_Sens_pMCI": round(sup_te_m["sens"], 4),
                "Test_Spec_sMCI": round(sup_te_m["spec"], 4),
                "Esik": round(sup_esik, 3),
            }
        )
        mci_sakla["E2E_Multimodal_FiLM_Topluluk"] = {"te_p": e2e_te_ens, "te_m": e2e_te_m}
        mci_sakla["Super_Hibrit_E2E_plus_Late_K3"] = {"te_p": sup_te, "te_m": sup_te_m}

    tum_mci_df = pd.concat([mci_tablo_df, pd.DataFrame(e2e_satirlar)], ignore_index=True)

    # ROC ablasyon grafigi (sMCI vs pMCI)
    fig, ax = plt.subplots(figsize=(7.2, 5.8))
    roc_keys = [
        "K0_Yalniz_MRI",
        "K1_MRI_Demo_APOE4",
        "K2_MRI_Demo_APOE4_NoroPsik",
        "K3_Tam_Multimodal",
        "E2E_Multimodal_FiLM_Topluluk",
        "Super_Hibrit_E2E_plus_Late_K3",
    ]
    for k in roc_keys:
        if k in mci_sakla:
            fpr, tpr, _ = roc_curve(te_y_ref, mci_sakla[k]["te_p"])
            auc_v = roc_auc_score(te_y_ref, mci_sakla[k]["te_p"])
            ax.plot(fpr, tpr, lw=1.8, label=f"{k} (AUC={auc_v:.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax.set_xlabel("Yanlis Pozitif Orani (1 - Specificity)")
    ax.set_ylabel("Dogru Pozitif Orani (Sensitivity)")
    ax.set_title("Deney 7: sMCI vs pMCI Multimodal Ablasyon ROC Egrileri (Test N=40)")
    ax.legend(fontsize=8, loc="lower right")
    plt.tight_layout()
    plt.savefig(cikti_kok / "grafikler" / "deney7_smci_pmci_ablasyon_roc.png", dpi=140)
    plt.close(fig)

    # En iyi sMCI vs pMCI CM
    # PROTOKOL K2: baslik satiri test skoruna gore degil, capraz dogrulama (OOF) skoruna gore secilir.
    en_iyi_mci = tum_mci_df.sort_values(["OOF_AUC", "OOF_BAcc"], ascending=False).iloc[0]
    cm_mci_info = mci_sakla.get(str(en_iyi_mci["Yontem"]), mci_sakla["K3_Tam_Multimodal"])
    fig, ax = plt.subplots(figsize=(5.0, 4.2))
    sns.heatmap(
        np.array(cm_mci_info["te_m"]["cm"]),
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["sMCI", "pMCI"],
        yticklabels=["sMCI", "pMCI"],
        ax=ax,
    )
    ax.set_xlabel("Tahmin")
    ax.set_ylabel("Gercek")
    ax.set_title(f"{en_iyi_mci['Yontem']} (AUC={en_iyi_mci['Test_AUC']:.3f}, F1={en_iyi_mci['Test_F1']:.3f})")
    plt.tight_layout()
    plt.savefig(cikti_kok / "grafikler" / "deney7_en_iyi_cm_smci_pmci.png", dpi=135)
    plt.close(fig)

    # CSV & JSON kaydet
    mci_csv = cikti_kok / "karsilastirma_tablosu_deney7_smci_pmci.csv"
    uc_csv = cikti_kok / "karsilastirma_tablosu_deney7_3sinif.csv"
    tum_mci_df.to_csv(mci_csv, index=False, encoding="utf-8")
    uc_tablo_df.to_csv(uc_csv, index=False, encoding="utf-8")

    (cikti_kok / "kayitlar" / "deney7_tum_sonuclar.json").write_text(
        json.dumps(
            {
                "smci_pmci": tum_mci_df.to_dict(orient="records"),
                "uc_sinif": uc_tablo_df.to_dict(orient="records"),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    en_iyi_3s_k2 = uc_tablo_df[uc_tablo_df["Yontem"] == "K2_MRI_Demo_APOE4_NoroPsik"].iloc[0]

    def _df_to_md(df_in: pd.DataFrame) -> list[str]:
        cols = list(df_in.columns)
        lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
        for _, r in df_in.iterrows():
            lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
        return lines

    md = [
        "# Deney 7 — `ADNIMERGE2` Multimodal Füzyon ve End-to-End FiLM Raporu",
        "",
        f"- **Tarih / Commit:** `{yapilandirma['tarih']}` | `{yapilandirma['git_commit']}` | `{gpu_ad}`",
        "- **Klinik Veri:** `ADNIMERGE2` (`ADSL.rda` + `APOERES.rda`) — 714 denekten `694` (%97.2), `sMCI/pMCI` kümesinden `282/282` (%100) eşleşme.",
        "- **Bilimsel Şeffaflık Notu:** `sMCI vs pMCI` görevinde tüm baseline klinik testler **%100 sızıntısızdır** (gelecekteki dönüşümü tahmin eder). 3-sınıflı `CN / MCI / AD` görevinde ise `MMSCORE` ve `CDRSB` (Katman 3) ADNI tanı kriteriyle örtüştüğü için bağımsız nöropsikoloji katmanı (**Katman 2**) ayrıca vurgulanmıştır.",
        "",
        "## 1. Görev A: `sMCI` (>=22 ay stabil) vs `pMCI` (AD'ye dönüşen) — `242 CV / 40 Test`",
        "",
        *_df_to_md(tum_mci_df),
        "",
        "## 2. Görev B: `CN / MCI / AD` 3-Sınıflı — `624 CV / 90 Test`",
        "",
        *_df_to_md(uc_tablo_df),
    ]
    rapor_yol = cikti_kok / "SONUC_RAPORU_deney7_multimodal.md"
    rapor_yol.write_text("\n".join(md) + "\n", encoding="utf-8")

    deney_indeksine_ekle(cikti_kok, en_iyi_mci, en_iyi_3s_k2)
    print(f"\n[TAMAMLANDI] Deney 7 Rapor -> {rapor_yol}", flush=True)


if __name__ == "__main__":
    main()
