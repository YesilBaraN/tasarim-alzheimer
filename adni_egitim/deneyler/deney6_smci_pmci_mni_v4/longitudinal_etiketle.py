# -*- coding: utf-8 -*-
"""
longitudinal_etiketle.py — DXSUM_07Dec2026.csv takip verisiyle ADNI 714 MNI v4
deneklerini longitudinal olarak etiketler ve sızıntısız 2 bölme CSV'si üretir:
  1) bolme_smci_pmci_5kat.csv : sMCI (takip >= 22 ay, stabil) vs pMCI (AD'ye donusen)
  2) bolme_scn_cad_5kat.csv   : sCN (stabil CN) vs cAD (onayli AD)

ADNI DUA kurali geregi denek kimligi + klinik sutun iceren bolme CSV'leri
depo disindaki cache klasorune (VARSAYILAN_CACHE) yazilir.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

for _akis in (sys.stdout, sys.stderr):
    try:
        _akis.reconfigure(errors="replace")
    except Exception:
        pass

KOK = Path(__file__).resolve().parents[3]
VARSAYILAN_MANIFEST = KOK / "veri" / "adni_15t_714_tum.csv"
VARSAYILAN_DXSUM = KOK / "veri" / "DXSUM_07Dec2026.csv"
VARSAYILAN_CACHE = Path(r"c:\Users\ahmet\Desktop\ADNI_Dataset\cache_714_mni_v4")


def _uretici_grubu(vendor: str) -> str:
    v = str(vendor).upper()
    if "GE" in v:
        return "GE"
    if "SIEMENS" in v:
        return "SIEMENS"
    if "PHILIPS" in v:
        return "PHILIPS"
    return "OTHER"


def _tabaka_kolonu(df: pd.DataFrame, hedef_min: int = 5) -> pd.Series:
    """label x vendor x yas_grubu tabakasi olusturur; nadir gruplarda sadeleştirir."""
    v = df["vendor"].map(_uretici_grubu) if "vendor" in df.columns else pd.Series("OTHER", index=df.index)
    yas = pd.to_numeric(df["Age"], errors="coerce").fillna(75.0)
    yas_grp = pd.cut(yas, bins=[0, 72.0, 79.0, 120.0], labels=["G1", "G2", "G3"]).astype(str)

    tab1 = df["label"].astype(str) + "_" + v + "_" + yas_grp
    if tab1.value_counts().min() >= hedef_min:
        return tab1
    tab2 = df["label"].astype(str) + "_" + v
    if tab2.value_counts().min() >= hedef_min:
        return tab2
    tab3 = df["label"].astype(str) + "_" + yas_grp
    if tab3.value_counts().min() >= hedef_min:
        return tab3
    return df["label"].astype(str)


def longitudinal_siniflandir(
    manifest_df: pd.DataFrame,
    dx_df: pd.DataFrame,
    min_smci_ay: float = 22.0,
) -> tuple[pd.DataFrame, dict]:
    """
    Her denege longitudinal tanı grubu atar:
      - pMCI: baseline MCI, takipte AD (3) gorulmus ve son tani 3
      - sMCI: baseline MCI, takipte AD (3) veya CN (1) yok, takip >= min_smci_ay
      - sCN : baseline CN, takipte MCI (2) veya AD (3) yok
      - cAD : baseline AD, son tani AD (3)
    """
    dx = dx_df.copy()
    dx["EXAMDATE"] = pd.to_datetime(dx["EXAMDATE"], errors="coerce")
    dx["DIAGNOSIS"] = pd.to_numeric(dx["DIAGNOSIS"], errors="coerce")
    dx = dx.dropna(subset=["DIAGNOSIS"]).copy()
    dx["DIAGNOSIS"] = dx["DIAGNOSIS"].astype(int)
    dx = dx.sort_values(["PTID", "EXAMDATE"])

    df = manifest_df.copy()
    df["study_dt"] = pd.to_datetime(df["date"], errors="coerce")

    dislanan_sayilar: dict[str, int] = {}
    satirlar = []

    for _, r in df.iterrows():
        sid = str(r["Subject ID"]).strip()
        base_lbl = str(r["label"]).strip()
        dt0 = r["study_dt"]

        sub = dx[dx["PTID"] == sid].sort_values("EXAMDATE")
        if len(sub) == 0:
            dislanan_sayilar["no_dx"] = dislanan_sayilar.get("no_dx", 0) + 1
            continue

        dts = sub["EXAMDATE"].dropna()
        span_mo = float((dts.max() - dt0).days / 30.44) if (len(dts) > 0 and pd.notna(dt0)) else float("nan")
        after = sub[sub["EXAMDATE"] >= (dt0 - pd.Timedelta(days=180))] if pd.notna(dt0) else sub
        if len(after) == 0:
            after = sub

        vals = after["DIAGNOSIS"].tolist()
        last_dx = int(vals[-1])
        has_ad = 3 in vals
        has_mci = 2 in vals
        has_cn = 1 in vals

        ad_rows = after[after["DIAGNOSIS"] == 3]
        conv_mo = (
            float((ad_rows["EXAMDATE"].iloc[0] - dt0).days / 30.44)
            if (len(ad_rows) > 0 and pd.notna(dt0) and pd.notna(ad_rows["EXAMDATE"].iloc[0]))
            else float("nan")
        )

        long_lbl = None
        pmci_36m = False
        if base_lbl == "MCI":
            if has_ad and last_dx == 3:
                long_lbl = "pMCI"
                pmci_36m = bool(np.isfinite(conv_mo) and conv_mo <= 39.0)
            elif (not has_ad) and (not has_cn) and np.isfinite(span_mo) and span_mo >= min_smci_ay:
                long_lbl = "sMCI"
            elif (not has_ad) and (not has_cn):
                dislanan_sayilar["sMCI_short"] = dislanan_sayilar.get("sMCI_short", 0) + 1
            elif has_cn and (not has_ad):
                dislanan_sayilar["MCI_revert_CN"] = dislanan_sayilar.get("MCI_revert_CN", 0) + 1
            else:
                dislanan_sayilar["MCI_other"] = dislanan_sayilar.get("MCI_other", 0) + 1
        elif base_lbl == "CN":
            if (not has_mci) and (not has_ad):
                long_lbl = "sCN"
            else:
                dislanan_sayilar["CN_converter"] = dislanan_sayilar.get("CN_converter", 0) + 1
        elif base_lbl == "AD":
            if last_dx == 3:
                long_lbl = "cAD"
            else:
                dislanan_sayilar["AD_revert"] = dislanan_sayilar.get("AD_revert", 0) + 1

        if long_lbl is not None:
            kopya = r.copy()
            kopya["baseline_label"] = base_lbl
            kopya["label"] = long_lbl
            kopya["span_mo"] = round(span_mo, 2) if np.isfinite(span_mo) else np.nan
            kopya["conv_mo"] = round(conv_mo, 2) if np.isfinite(conv_mo) else np.nan
            kopya["pmci_36m"] = pmci_36m
            kopya["n_vizit"] = int(len(after))
            satirlar.append(kopya)

    out_df = pd.DataFrame(satirlar).reset_index(drop=True)
    if "study_dt" in out_df.columns:
        out_df = out_df.drop(columns=["study_dt"])
    return out_df, dislanan_sayilar


def _bolme_uret(
    alt_df: pd.DataFrame,
    test_sinif_basi: int,
    tohum: int = 2026,
) -> pd.DataFrame:
    df = alt_df.copy().reset_index(drop=True)
    assert not df["Subject ID"].duplicated().any(), "Mukerrer Subject ID!"

    if test_sinif_basi > 0:
        tab_test = _tabaka_kolonu(df, hedef_min=2)
        sinif_say = df["label"].value_counts()
        test_toplam = test_sinif_basi * len(sinif_say)
        # Her siniftan tam esit sayida test ornegi cek
        test_idx_list = []
        for lbl, grp in df.groupby("label"):
            grp_tab = _tabaka_kolonu(grp, hedef_min=2)
            sss = StratifiedShuffleSplit(n_splits=1, test_size=test_sinif_basi, random_state=tohum)
            _, te_rel = next(sss.split(grp, grp_tab))
            test_idx_list.extend(grp.iloc[te_rel].index.tolist())
        test_idx = np.array(sorted(test_idx_list), dtype=int)
        assert len(test_idx) == test_toplam

        df["bolum"] = "cv"
        df.loc[test_idx, "bolum"] = "test"
        df["val_kat"] = -1

        cv_idx = df.index[df["bolum"] == "cv"].to_numpy()
        cv_df = df.loc[cv_idx].copy()
        tab_cv = _tabaka_kolonu(cv_df, hedef_min=5)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=tohum)
        for kat, (_, va_rel) in enumerate(skf.split(cv_df, tab_cv)):
            df.loc[cv_idx[va_rel], "val_kat"] = int(kat)
    else:
        df["bolum"] = "cv"
        df["val_kat"] = -1
        tab_cv = _tabaka_kolonu(df, hedef_min=5)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=tohum)
        for kat, (_, va_rel) in enumerate(skf.split(df, tab_cv)):
            df.loc[va_rel, "val_kat"] = int(kat)

    te_ids = set(df[df["bolum"] == "test"]["Subject ID"])
    cv_ids = set(df[df["bolum"] == "cv"]["Subject ID"])
    assert te_ids.isdisjoint(cv_ids), "Test ve CV arasinda denek sizintisi!"
    return df


def main() -> None:
    p = argparse.ArgumentParser(description="DXSUM longitudinal sMCI/pMCI ve sCN/cAD bolme uretici")
    p.add_argument("--manifest", default=str(VARSAYILAN_MANIFEST))
    p.add_argument("--dxsum", default=str(VARSAYILAN_DXSUM))
    p.add_argument("--cache_kok", default=str(VARSAYILAN_CACHE))
    p.add_argument("--min_smci_ay", type=float, default=22.0)
    p.add_argument("--test_sinif_basi", type=int, default=20)
    p.add_argument("--tohum", type=int, default=2026)
    p.add_argument("--ozet_json", default="")
    args = p.parse_args()

    manifest_df = pd.read_csv(args.manifest, encoding="utf-8")
    dx_df = pd.read_csv(args.dxsum, low_memory=False)
    cache_kok = Path(args.cache_kok)

    long_df, dislanan = longitudinal_siniflandir(manifest_df, dx_df, min_smci_ay=args.min_smci_ay)

    # .npy varligini dogrula
    eksik_npy = [
        sid for sid in long_df["Subject ID"].astype(str) if not (cache_kok / f"{sid}.npy").exists()
    ]
    assert not eksik_npy, f"Cache icinde eksik .npy dosyasi var ({len(eksik_npy)}): {eksik_npy[:5]}"

    smci_pmci = long_df[long_df["label"].isin(["sMCI", "pMCI"])].copy().reset_index(drop=True)
    scn_cad = long_df[long_df["label"].isin(["sCN", "cAD"])].copy().reset_index(drop=True)

    assert set(smci_pmci["Subject ID"]).isdisjoint(set(scn_cad["Subject ID"])), (
        "sMCI/pMCI ile sCN/cAD arasinda denek kesisimi tespit edildi!"
    )

    bolme_mci = _bolme_uret(smci_pmci, test_sinif_basi=args.test_sinif_basi, tohum=args.tohum)
    bolme_cn_ad = _bolme_uret(scn_cad, test_sinif_basi=0, tohum=args.tohum)

    cache_kok.mkdir(parents=True, exist_ok=True)
    yol_mci = cache_kok / "bolme_smci_pmci_5kat.csv"
    yol_cn_ad = cache_kok / "bolme_scn_cad_5kat.csv"
    bolme_mci.to_csv(yol_mci, index=False, encoding="utf-8")
    bolme_cn_ad.to_csv(yol_cn_ad, index=False, encoding="utf-8")

    # Kimliksiz toplu ozet
    ozet = {
        "kaynak_manifest_sayisi": int(len(manifest_df)),
        "min_smci_ay": float(args.min_smci_ay),
        "dislanan_gruplar": dislanan,
        "scn_cad_toplam": int(len(bolme_cn_ad)),
        "scn_cad_siniflar": bolme_cn_ad["label"].value_counts().to_dict(),
        "smci_pmci_toplam": int(len(bolme_mci)),
        "smci_pmci_siniflar": bolme_mci["label"].value_counts().to_dict(),
        "smci_pmci_test_siniflar": bolme_mci[bolme_mci["bolum"] == "test"]["label"].value_counts().to_dict(),
        "smci_pmci_cv_siniflar": bolme_mci[bolme_mci["bolum"] == "cv"]["label"].value_counts().to_dict(),
        "pmci_36m_ici": int(bolme_mci[bolme_mci["label"] == "pMCI"]["pmci_36m"].sum()),
        "yas_ortalamalari": {
            lbl: round(float(pd.to_numeric(grp["Age"], errors="coerce").mean()), 2)
            for lbl, grp in long_df.groupby("label")
        },
        "uretici_dagilimi": {
            lbl: grp["vendor"].map(_uretici_grubu).value_counts().to_dict()
            for lbl, grp in long_df.groupby("label")
        },
        "kesisim_dogrulama": "OK (0 kesisim)",
    }

    if args.ozet_json:
        ozet_yol = Path(args.ozet_json)
        ozet_yol.parent.mkdir(parents=True, exist_ok=True)
        ozet_yol.write_text(json.dumps(ozet, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Kimliksiz kohort ozeti -> {ozet_yol}", flush=True)

    print(f"[OK] sCN/cAD bolmesi -> {yol_cn_ad} ({ozet['scn_cad_siniflar']})", flush=True)
    print(
        f"[OK] sMCI/pMCI bolmesi -> {yol_mci} (Toplam={ozet['smci_pmci_siniflar']}, "
        f"Test={ozet['smci_pmci_test_siniflar']}, CV={ozet['smci_pmci_cv_siniflar']})",
        flush=True,
    )
    print(f"[OK] Dislananlar: {dislanan}", flush=True)


if __name__ == "__main__":
    main()
