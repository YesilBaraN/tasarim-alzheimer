# -*- coding: utf-8 -*-
"""
bolme_olustur_tam.py — Adım 3a:
Birlesik 1.5T + 3.0T (N>=2162) kumesi icin 0-sizintili bolmeler olusturur:
  1) bolme_tam_3sinif_5kat.csv     : 300 Kilitli Test (100/100/100) + 5-kat CV
  2) bolme_tam_smci_pmci_5kat.csv  : 100 Kilitli Test (50/50) + 5-kat CV
  3) bolme_tam_scn_cad_5kat.csv    : sCN vs cAD 5-kat CV (mci test ile 0 kesisim)

ADNI DUA kurali geregi tam bolme CSV'leri depo disindaki ADNI_Dataset/cache_3t_mni_v4/
dizinine yazilir; depo icine yalnizca kimliksiz ozet JSON yazilir.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

for _akis in (sys.stdout, sys.stderr):
    try:
        _akis.reconfigure(errors="replace")
    except Exception:
        pass

KOK = Path(__file__).resolve().parents[3]
ADNI_ROOT = Path(r"c:\Users\ahmet\Desktop\ADNI_Dataset")
VARSAYILAN_CACHE_3T = ADNI_ROOT / "cache_3t_mni_v4"
VARSAYILAN_CIKTI = KOK / "adni_egitim" / "cikti" / "deney11_tam_veri_15t_3t"


def _uretici_grubu(vendor: str) -> str:
    v = str(vendor).upper()
    if "GE" in v:
        return "GE"
    if "SIEMENS" in v:
        return "SIEMENS"
    if "PHILIPS" in v:
        return "PHILIPS"
    return "OTHER"


def _tabaka(df: pd.DataFrame, min_sayi: int = 5) -> pd.Series:
    v = df["vendor"].map(_uretici_grubu) if "vendor" in df.columns else pd.Series("OTHER", index=df.index)
    f = df["field"].astype(str).str.strip() if "field" in df.columns else pd.Series("1.5", index=df.index)
    lbl = df["label"].astype(str).str.strip()
    t1 = lbl + "_" + f + "_" + v
    if t1.value_counts().min() >= min_sayi:
        return t1
    t2 = lbl + "_" + f
    if t2.value_counts().min() >= min_sayi:
        return t2
    return lbl


def _dengeli_test_ve_cv_bol(
    df_in: pd.DataFrame,
    siniflar: tuple[str, ...],
    sinif_basi_test: int,
    tohum: int = 2026,
) -> pd.DataFrame:
    df = df_in[df_in["label"].isin(siniflar)].drop_duplicates("Subject ID").copy().reset_index(drop=True)
    df["_tab"] = _tabaka(df, min_sayi=2)

    test_idx = []
    for s in siniflar:
        alt_idx = df.index[df["label"] == s].to_numpy()
        alt_tab = df.loc[alt_idx, "_tab"]
        cnt = alt_tab.value_counts()
        alt_tab = alt_tab.where(alt_tab.map(cnt) >= 2, df.loc[alt_idx, "field"].astype(str))
        if (alt_tab.value_counts() < 2).any():
            alt_tab = pd.Series([s] * len(alt_idx), index=alt_idx)
        sss = StratifiedShuffleSplit(n_splits=1, test_size=sinif_basi_test, random_state=tohum)
        _, pos = next(sss.split(alt_idx, alt_tab))
        test_idx.extend(alt_idx[pos].tolist())

    df["bolum"] = "cv"
    df.loc[test_idx, "bolum"] = "test"
    df["val_kat"] = -1

    cv_df = df[df["bolum"] == "cv"].copy().reset_index(drop=True)
    cv_tab = _tabaka(cv_df, min_sayi=5)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=tohum)
    for k, (_, v_pos) in enumerate(skf.split(cv_df, cv_tab)):
        v_sids = set(cv_df.iloc[v_pos]["Subject ID"])
        df.loc[df["Subject ID"].isin(v_sids), "val_kat"] = k

    df = df.drop(columns=["_tab"])
    te_sids = set(df[df["bolum"] == "test"]["Subject ID"])
    cv_sids = set(df[df["bolum"] == "cv"]["Subject ID"])
    assert len(te_sids & cv_sids) == 0, "Test ve CV kesisiyor!"
    return df


def main() -> None:
    p = argparse.ArgumentParser(description="Deney 11 Tam Veri (1.5T+3.0T) Bolme Olusturma")
    p.add_argument("--cache_3t", default=str(VARSAYILAN_CACHE_3T))
    p.add_argument("--cikti", default=str(VARSAYILAN_CIKTI))
    p.add_argument("--tohum", type=int, default=2026)
    args = p.parse_args()

    cache_3t = Path(args.cache_3t)
    cikti_kok = Path(args.cikti)
    cikti_kok.mkdir(parents=True, exist_ok=True)

    man_df = pd.read_csv(cache_3t / "manifest_tam_15t_3t.csv", encoding="utf-8")
    mci_df = pd.read_csv(cache_3t / "etiket_tam_smci_pmci.csv", encoding="utf-8")
    scn_df = pd.read_csv(cache_3t / "etiket_tam_scn_cad.csv", encoding="utf-8")

    # 1. 3-Sinif (CN/MCI/AD): 300 Test (100/100/100) + 5-kat CV
    b_uc = _dengeli_test_ve_cv_bol(man_df, ("CN", "MCI", "AD"), sinif_basi_test=100, tohum=args.tohum)
    b_uc.to_csv(cache_3t / "bolme_tam_3sinif_5kat.csv", index=False, encoding="utf-8")

    # 2. sMCI vs pMCI: 100 Test (50/50) + 5-kat CV
    b_mci = _dengeli_test_ve_cv_bol(mci_df, ("sMCI", "pMCI"), sinif_basi_test=50, tohum=args.tohum)
    b_mci.to_csv(cache_3t / "bolme_tam_smci_pmci_5kat.csv", index=False, encoding="utf-8")

    # 3. sCN vs cAD: 5-kat CV (mci test ile 0 kesisim)
    mci_test_sids = set(b_mci[b_mci["bolum"] == "test"]["Subject ID"])
    scn_temiz = scn_df[~scn_df["Subject ID"].isin(mci_test_sids)].drop_duplicates("Subject ID").copy().reset_index(drop=True)
    scn_temiz["bolum"] = "cv"
    scn_temiz["val_kat"] = -1
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.tohum)
    scn_tab = _tabaka(scn_temiz, min_sayi=5)
    for k, (_, v_pos) in enumerate(skf.split(scn_temiz, scn_tab)):
        scn_temiz.loc[v_pos, "val_kat"] = k
    assert len(set(scn_temiz["Subject ID"]) & mci_test_sids) == 0
    scn_temiz.to_csv(cache_3t / "bolme_tam_scn_cad_5kat.csv", index=False, encoding="utf-8")

    ozet = {
        "uc_sinif": {
            "toplam": int(len(b_uc)),
            "cv": b_uc[b_uc["bolum"] == "cv"]["label"].value_counts().to_dict(),
            "test": b_uc[b_uc["bolum"] == "test"]["label"].value_counts().to_dict(),
            "test_field": b_uc[b_uc["bolum"] == "test"]["field"].astype(str).value_counts().to_dict(),
        },
        "smci_pmci": {
            "toplam": int(len(b_mci)),
            "cv": b_mci[b_mci["bolum"] == "cv"]["label"].value_counts().to_dict(),
            "test": b_mci[b_mci["bolum"] == "test"]["label"].value_counts().to_dict(),
            "test_field": b_mci[b_mci["bolum"] == "test"]["field"].astype(str).value_counts().to_dict(),
        },
        "scn_cad": {
            "toplam": int(len(scn_temiz)),
            "cv": scn_temiz["label"].value_counts().to_dict(),
        },
    }
    (cikti_kok / "bolme_tam_ozeti.json").write_text(json.dumps(ozet, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[OK] Tam veri bolmeleri olusturuldu:", json.dumps(ozet, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
