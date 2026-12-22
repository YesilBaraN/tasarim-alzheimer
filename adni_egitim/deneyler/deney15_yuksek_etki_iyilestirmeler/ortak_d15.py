# -*- coding: utf-8 -*-
r"""
ortak_d15.py — Deney 15 (Yuksek Etki / Dusuk Efor Iyilestirmeler) ortak yardimcilari.
Tamamen bagimsiz (main dalinda calisabilir), Deney 14 ile birebir ayni bolme ve
metrik fonksiyonlarini kullanir.
"""
from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd
import pyreadr
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)

KOK = Path(__file__).resolve().parents[3]
ADNI_ROOT = Path(r"c:\Users\ahmet\Desktop\ADNI_Dataset")
VARSAYILAN_T1_714 = ADNI_ROOT / "cache_714_mni_v4"
VARSAYILAN_GM_714 = ADNI_ROOT / "cache_714_gm_v6"
VARSAYILAN_T1_3T = ADNI_ROOT / "cache_3t_mni_v4"
VARSAYILAN_GM_3T = ADNI_ROOT / "cache_3t_gm_v6"
VARSAYILAN_BOLME_V2 = ADNI_ROOT / "cache_tam_v2"
VARSAYILAN_CIKTI_D14 = KOK / "adni_egitim" / "cikti" / "deney14_tam_kohort_ve_teknofest"
VARSAYILAN_CIKTI_D15 = KOK / "adni_egitim" / "cikti" / "deney15_yuksek_etki_iyilestirmeler"
ADNIMERGE_DATA = KOK / "veri" / "ADNIMERGE2" / "data"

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


def bolme_yukle(
    gorev: str, bolme_dizini: Path = VARSAYILAN_BOLME_V2
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, int]:
    yol = bolme_dizini / BOLME_DOSYALARI[gorev]
    df = pd.read_csv(yol)
    harita = ETIKET_HARITALARI[gorev]
    n_sinif = len(harita)

    cv_df = df[df["bolum"] == "cv"].reset_index(drop=True)
    test_df = df[df["bolum"] == "test"].reset_index(drop=True)
    y_cv = cv_df["label"].map(harita).to_numpy(dtype=np.int64)
    y_te = (
        test_df["label"].map(harita).to_numpy(dtype=np.int64)
        if len(test_df) > 0
        else np.zeros(0, dtype=np.int64)
    )
    return cv_df, test_df, y_cv, y_te, n_sinif


def uretici_norm(v: str) -> str:
    s = str(v).upper()
    if "SIEMENS" in s:
        return "SIEMENS"
    if "GE" in s:
        return "GE"
    if "PHILIPS" in s:
        return "PHILIPS"
    return "OTHER"


def uretici_kod(v: str) -> tuple[float, float]:
    s = str(v).upper()
    return (1.0 if "GE" in s else 0.0, 1.0 if "PHILIPS" in s else 0.0)


def gm_csf_yol_bul(
    sid: str,
    gm_714: Path = VARSAYILAN_GM_714,
    gm_3t: Path = VARSAYILAN_GM_3T,
) -> Path:
    p1 = gm_714 / f"{sid}_gm_csf.npz"
    if p1.exists():
        return p1
    p2 = gm_3t / f"{sid}_gm_csf.npz"
    if p2.exists():
        return p2
    raise FileNotFoundError(f"GM/CSF cache bulunamadi: {sid}")


def roi_60_cikar(gm: np.ndarray, csf: np.ndarray) -> np.ndarray:
    """
    (96, 112, 96) MNI GM ve CSF haritalarindan 60 hizali anatomik + asimetri ozelligi:
      - 12 ana stereotaktik bolge (Sol/Sag Hipokampus, Entorhinal, Amigdala, Temporal,
        Merkezi Ventrikul, Prekuneus/PCC, Frontal, Parietal) x [GM_ort, CSF_ort] = 24
      - 4 ek ince MTL / Alt-bolge (Sol/Sag Anterior Hipokampus, Posterior Hipokampus,
        Sol/Sag Insula/Medial Temporal, Inferior Lateral Ventrikul) x [GM, CSF] = 16
      - 6 bolge icin isaretli (L-R) + mutlak |L-R| GM ve CSF asimetrisi = 16
      - 4 global & oran indeksi (Global GM, Global CSF, GM/CSF, Maske hacmi) = 4
      Toplam = 60 deterministik, katlar-arasi birebir hizali anatomik ozellik.
    """
    ana_bolgeler = [
        (gm[24:48, 40:70, 52:76], csf[24:48, 40:70, 52:76]),  # 0: Sol Hipokampus
        (gm[24:48, 40:70, 20:44], csf[24:48, 40:70, 20:44]),  # 1: Sag Hipokampus
        (gm[16:38, 46:74, 54:74], csf[16:38, 46:74, 54:74]),  # 2: Sol Entorhinal
        (gm[16:38, 46:74, 22:42], csf[16:38, 46:74, 22:42]),  # 3: Sag Entorhinal
        (gm[28:46, 54:72, 50:66], csf[28:46, 54:72, 50:66]),  # 4: Sol Amigdala
        (gm[28:46, 54:72, 30:46], csf[28:46, 54:72, 30:46]),  # 5: Sag Amigdala
        (gm[22:54, 34:76, 62:86], csf[22:54, 34:76, 62:86]),  # 6: Sol Temporal
        (gm[22:54, 34:76, 10:34], csf[22:54, 34:76, 10:34]),  # 7: Sag Temporal
        (gm[40:64, 38:76, 32:64], csf[40:64, 38:76, 32:64]),  # 8: Merkezi Ventrikul
        (gm[50:76, 58:88, 34:62], csf[50:76, 58:88, 34:62]),  # 9: Prekuneus/PCC
        (gm[44:76, 66:96, 28:68], csf[44:76, 66:96, 28:68]),  # 10: Frontal
        (gm[56:84, 20:54, 26:70], csf[56:84, 20:54, 26:70]),  # 11: Parietal
    ]
    ek_bolgeler = [
        (gm[24:44, 55:70, 52:72], csf[24:44, 55:70, 52:72]),  # 12: Sol Ant. Hipokampus
        (gm[24:44, 55:70, 24:44], csf[24:44, 55:70, 24:44]),  # 13: Sag Ant. Hipokampus
        (gm[28:48, 40:55, 52:72], csf[28:48, 40:55, 52:72]),  # 14: Sol Post. Hipokampus
        (gm[28:48, 40:55, 24:44], csf[28:48, 40:55, 24:44]),  # 15: Sag Post. Hipokampus
        (gm[34:54, 48:74, 58:78], csf[34:54, 48:74, 58:78]),  # 16: Sol Insula/STG
        (gm[34:54, 48:74, 18:38], csf[34:54, 48:74, 18:38]),  # 17: Sag Insula/STG
        (gm[28:48, 42:66, 48:64], csf[28:48, 42:66, 48:64]),  # 18: Sol Inf. Lat. Ventrikul
        (gm[28:48, 42:66, 32:48], csf[28:48, 42:66, 32:48]),  # 19: Sag Inf. Lat. Ventrikul
    ]

    oz: list[float] = []
    for g_b, c_b in ana_bolgeler + ek_bolgeler:
        oz.append(float(g_b.mean()))
        oz.append(float(c_b.mean()))
    # 40 ozellik buraya kadar (20 bolge x 2)

    # Ciftler: (0,1) Hipp, (2,3) Ent, (4,5) Amyg, (6,7) Temp, (12,13) AntHipp, (14,15) PostHipp, (18,19) InfVent
    # Mutlak |L-R| ve isaretli (L-R) GM/CSF asimetrisi (16 ozellik)
    for b_l, b_r in [(0, 1), (2, 3), (4, 5), (6, 7)]:
        gl, cl = oz[2 * b_l], oz[2 * b_l + 1]
        gr, cr = oz[2 * b_r], oz[2 * b_r + 1]
        oz.extend([abs(gl - gr), gl - gr, abs(cl - cr), cl - cr])

    # Global GM, CSF, GM/CSF, maske (4 ozellik)
    g_m = float(gm.mean())
    c_m = float(csf.mean())
    oz.extend([g_m, c_m, g_m / max(c_m, 1e-4), float((gm + csf > 0.05).mean())])
    return np.array(oz, dtype=np.float32)  # 40 + 16 + 4 = 60


class KovaryatArtikModeliV3:
    """
    Deney 15 gelistirilmis CN-yalniz kovaryat artigi:
    Z = [1, age, age^2, Sex_M, TIV, is_GE, is_Philips, is_3T]
    Kuadratik yas (age^2) normal yaslanmanin 75+ dogrusal olmayan atrofi ivmesini yakalar.
    Yalnizca egitim katindaki CN denekleri uzerinde fit edilir -> 0 sizinti.
    """

    def __init__(self, lam: float = 3.0):
        self.lam = float(lam)
        self.tiv_mean = 0.38
        self.tiv_std = 0.03
        self.B: np.ndarray | None = None

    def tasarim_matrisi(
        self, df: pd.DataFrame, tiv_arr: np.ndarray, fit_tiv: bool = False
    ) -> np.ndarray:
        if fit_tiv:
            self.tiv_mean = float(np.mean(tiv_arr))
            self.tiv_std = max(float(np.std(tiv_arr)), 1e-4)
        age = (
            pd.to_numeric(df["Age"], errors="coerce")
            .fillna(75.0)
            .to_numpy(dtype=np.float64)
            - 75.0
        ) / 10.0
        age2 = age * age
        sex = np.array(
            [1.0 if str(s).strip().upper().startswith("M") else 0.0 for s in df["Sex"]],
            dtype=np.float64,
        )
        tiv = (np.asarray(tiv_arr, dtype=np.float64) - self.tiv_mean) / self.tiv_std
        ge = np.array([uretici_kod(v)[0] for v in df["vendor"]], dtype=np.float64)
        ph = np.array([uretici_kod(v)[1] for v in df["vendor"]], dtype=np.float64)
        is_3t = np.array(
            [1.0 if "3" in str(f) else 0.0 for f in df["field"]], dtype=np.float64
        )
        return np.column_stack([np.ones(len(df)), age, age2, sex, tiv, ge, ph, is_3t])

    def fit(self, Y_cn: np.ndarray, df_cn: pd.DataFrame, tiv_cn: np.ndarray) -> KovaryatArtikModeliV3:
        Z = self.tasarim_matrisi(df_cn, tiv_cn, fit_tiv=True)
        reg = np.eye(Z.shape[1], dtype=np.float64) * self.lam
        reg[0, 0] = 0.0
        self.B = np.linalg.solve(Z.T @ Z + reg, Z.T @ Y_cn.astype(np.float64))
        return self

    def transform(
        self, Y: np.ndarray, df: pd.DataFrame, tiv_arr: np.ndarray, chunk: int = 256
    ) -> np.ndarray:
        assert self.B is not None
        Z = self.tasarim_matrisi(df, tiv_arr, fit_tiv=False).astype(np.float32)
        B = self.B.astype(np.float32)
        out = np.empty(Y.shape, dtype=np.float32)
        for bas in range(0, len(Y), chunk):
            bit = min(bas + chunk, len(Y))
            out[bas:bit] = Y[bas:bit].astype(np.float32) - Z[bas:bit] @ B
        return out


# ---------------- METRIKLER (Deney 14 ile birebir ayni) ---------------- #


def dengeli_metrik_hesapla(y_gercek: np.ndarray, y_olasilik: np.ndarray) -> dict:
    y_tahmin = np.argmax(y_olasilik, axis=1)
    cm = confusion_matrix(y_gercek, y_tahmin, labels=[0, 1, 2])
    satir_top = np.maximum(cm.sum(axis=1, keepdims=True).astype(np.float64), 1.0)
    cm_norm = cm.astype(np.float64) / satir_top

    bf1_sinif = []
    for c in range(3):
        tp = cm_norm[c, c]
        fp = float(np.sum(cm_norm[:, c]) - tp)
        fn = float(1.0 - tp)
        bf1_sinif.append(float(2.0 * tp / max(2.0 * tp + fp + fn, 1e-12)))

    bf1 = float(np.mean(bf1_sinif))
    f1 = float(f1_score(y_gercek, y_tahmin, average="macro", zero_division=0))
    bacc = float(balanced_accuracy_score(y_gercek, y_tahmin))
    acc = float(accuracy_score(y_gercek, y_tahmin))
    try:
        auc = float(roc_auc_score(y_gercek, y_olasilik, multi_class="ovr", average="macro"))
    except Exception:
        auc = float("nan")
    return {
        "acc": acc,
        "bacc": bacc,
        "f1": f1,
        "bf1": bf1,
        "auc": auc,
        "bf1_sinif": bf1_sinif,
        "cm": cm.tolist(),
    }


def oof_carpan_ara_bf1(y_true: np.ndarray, probs: np.ndarray) -> np.ndarray:
    en_iyi_w = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    en_iyi_bf1 = dengeli_metrik_hesapla(y_true, probs)["bf1"]
    izgara = np.linspace(0.65, 1.45, 17)
    for w0, w2 in itertools.product(izgara, izgara):
        w = np.array([w0, 1.0, w2], dtype=np.float64)
        p_w = probs * w[None, :]
        bf1 = dengeli_metrik_hesapla(y_true, p_w)["bf1"]
        if bf1 > en_iyi_bf1 + 1e-4:
            en_iyi_bf1 = bf1
            en_iyi_w = w
    return en_iyi_w


def ikili_metrik_hesapla(y_true: np.ndarray, y_prob: np.ndarray, esik: float = 0.5) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    y_pred = (y_prob >= esik).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]
    sens = tp / max(tp + fn, 1)
    spec = tn / max(tn + fp, 1)
    bacc = float(balanced_accuracy_score(y_true, y_pred))
    f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    pos_f1 = float(f1_score(y_true, y_pred, pos_label=1, zero_division=0))
    acc = float(accuracy_score(y_true, y_pred))
    try:
        auc = float(roc_auc_score(y_true, y_prob))
    except Exception:
        auc = float("nan")
    return {
        "auc": auc,
        "bacc": bacc,
        "f1": f1,
        "pos_f1": pos_f1,
        "sens": float(sens),
        "spec": float(spec),
        "acc": acc,
        "esik": float(esik),
        "cm": cm.tolist(),
    }


def val_esik_bul(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    en_iyi_e = 0.5
    en_iyi_skor = -1e9
    for e in np.linspace(0.25, 0.75, 51):
        m = ikili_metrik_hesapla(y_true, y_prob, esik=float(e))
        skor = m["bacc"] + 0.25 * m["f1"]
        if skor > en_iyi_skor + 1e-6:
            en_iyi_skor = skor
            en_iyi_e = float(e)
    return en_iyi_e


def olasilik_satir_metrik(
    gorev: str,
    model_adi: str,
    y_cv: np.ndarray,
    p_oof: np.ndarray,
    y_te: np.ndarray,
    p_te: np.ndarray | None,
    n_sinif: int,
) -> dict:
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


# ---------------- AT(N) TABLOSU (Deney 13/14 ile birebir ayni) ---------------- #


def _en_erken_baseline(
    df: pd.DataFrame, id_col: str, date_col: str | None, mr_dates: dict[str, pd.Timestamp]
) -> pd.DataFrame:
    d = df.copy()
    d["_ptid"] = d[id_col].astype(str)
    d = d[d["_ptid"].isin(mr_dates)].copy()
    if len(d) == 0:
        return d.set_index("_ptid")

    if date_col and date_col in d.columns:
        d["_dt"] = pd.to_datetime(d[date_col], errors="coerce")
        d["_mr_dt"] = d["_ptid"].map(mr_dates)
        d["_diff"] = (d["_dt"] - d["_mr_dt"]).dt.days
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

    csf_p = ADNIMERGE_DATA / "UPENNBIOMK_ROCHE_ELECSYS.rda"
    if csf_p.exists():
        df = list(pyreadr.read_r(str(csf_p)).values())[0]
        bl = _en_erken_baseline(df, "PTID", "EXAMDATE", mr_dates)
        for c in ["ABETA42", "TAU", "PTAU"]:
            if c in bl.columns:
                out[f"csf_{c}"] = pd.to_numeric(bl[c], errors="coerce")
        out["csf_ptau_ab42"] = out["csf_PTAU"] / out["csf_ABETA42"].replace(0, np.nan)
        out["csf_tau_ab42"] = out["csf_TAU"] / out["csf_ABETA42"].replace(0, np.nan)

    amy_p = ADNIMERGE_DATA / "ADSP_PHC_PET_Amyloid_Simple.rda"
    if amy_p.exists():
        df = list(pyreadr.read_r(str(amy_p)).values())[0]
        bl = _en_erken_baseline(df, "PTID", "PHC_SCANDATE", mr_dates)
        for c in ["PHC_CENTILOIDS", "PHC_AMYLOID_STATUS"]:
            if c in bl.columns:
                out[f"pet_{c}"] = pd.to_numeric(bl[c], errors="coerce")

    tau_p = ADNIMERGE_DATA / "ADSP_PHC_PET_Tau_Simple.rda"
    if tau_p.exists():
        df = list(pyreadr.read_r(str(tau_p)).values())[0]
        bl = _en_erken_baseline(df, "PTID", "PHC_SCANDATE", mr_dates)
        for c in [
            "PHC_B12pos",
            "PHC_B3pos",
            "PHC_B4pos",
            "PHC_B5pos",
            "PHC_B6pos",
            "PHC_HIBRAAKpos",
        ]:
            if c in bl.columns:
                out[f"tau_{c}"] = pd.to_numeric(bl[c], errors="coerce")

    pls_p = ADNIMERGE_DATA / "UPENN_PLASMA_FUJIREBIO_QUANTERIX.rda"
    if pls_p.exists():
        df = list(pyreadr.read_r(str(pls_p)).values())[0]
        bl = _en_erken_baseline(df, "PTID", "EXAMDATE", mr_dates)
        for c in ["pT217_F", "AB42_AB40_F", "pT217_AB42_F", "NfL_Q", "GFAP_Q"]:
            if c in bl.columns:
                out[f"pls_{c}"] = pd.to_numeric(bl[c], errors="coerce")

    return out
