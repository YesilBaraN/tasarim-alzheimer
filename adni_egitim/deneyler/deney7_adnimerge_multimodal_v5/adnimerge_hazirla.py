# -*- coding: utf-8 -*-
"""
adnimerge_hazirla.py — veri/ADNIMERGE2/data/ADSL.rda ve APOERES.rda tablolarindan
714 ADNI deneginin baseline demografi, genetik (APOE4) ve bilissel/fonksiyonel
skorlarini cikarir.

ADNI DUA guvenligi geregi hasta kimligi iceren birlestirilmis CSV depo disindaki
VARSAYILAN_CACHE klasorune yazilir; depo ici deney7 klasorune yalnizca kimliksiz
ozet JSON yazilir.
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyreadr

for _akis in (sys.stdout, sys.stderr):
    try:
        _akis.reconfigure(errors="replace")
    except Exception:
        pass

KOK = Path(__file__).resolve().parents[3]
VARSAYILAN_MANIFEST = KOK / "veri" / "adni_15t_714_tum.csv"
VARSAYILAN_ADNIMERGE = KOK / "veri" / "ADNIMERGE2" / "data"
VARSAYILAN_CACHE = Path(r"c:\Users\ahmet\Desktop\ADNI_Dataset\cache_714_mni_v4")
VARSAYILAN_OZET = KOK / "adni_egitim" / "cikti" / "deney7_adnimerge_multimodal_v5" / "veri_kapsam_ozeti.json"

KATMAN1_KOLONLAR = ["EDUC", "BMI", "APOE4_COUNT"]
KATMAN2_KOLONLAR = [
    "ADASTT11",
    "ADASTT13",
    "FAQTOTAL",
    "LDELTOTL",
    "LIMMTOTL",
    "RAVLTIMM",
    "RAVLTLRN",
    "RAVLTFG",
    "RAVLTFGP",
    "TRABSCOR",
    "DIGITSCR",
    "GDTOTAL",
]
KATMAN3_KOLONLAR = ["MMSCORE", "CDRSB", "MPACCDIGIT", "MPACCTRAILSB"]
TUM_KLINIK_KOLONLAR = KATMAN1_KOLONLAR + KATMAN2_KOLONLAR + KATMAN3_KOLONLAR


def _apoe4_say(val) -> float:
    if pd.isna(val):
        return float("nan")
    s = str(val).strip()
    if not s or s.lower() in ("nan", "none", ""):
        return float("nan")
    return float(s.count("4"))


def hazirla(
    manifest_yol: Path,
    adnimerge_veri_kok: Path,
    cikti_csv: Path,
    ozet_json: Path,
    bolme_smci_pmci: Path | None = None,
) -> pd.DataFrame:
    warnings.filterwarnings("ignore")

    manifest_df = pd.read_csv(manifest_yol, encoding="utf-8")
    manifest_df["Subject ID"] = manifest_df["Subject ID"].astype(str).str.strip()
    manifest_df["RID_INT"] = manifest_df["Subject ID"].str.split("_").str[-1].astype(int)

    adsl = list(pyreadr.read_r(str(adnimerge_veri_kok / "ADSL.rda")).values())[0]
    apoe_df = list(pyreadr.read_r(str(adnimerge_veri_kok / "APOERES.rda")).values())[0]

    adsl = adsl.copy()
    adsl["RID_INT"] = pd.to_numeric(adsl["SUBJID"], errors="coerce")
    adsl = adsl.dropna(subset=["RID_INT"]).copy()
    adsl["RID_INT"] = adsl["RID_INT"].astype(int)
    adsl = adsl.drop_duplicates(subset=["RID_INT"]).reset_index(drop=True)

    # APOERES fallback haritasi (PTID -> GENOTYPE)
    apoe_map: dict[str, float] = {}
    if "PTID" in apoe_df.columns and "GENOTYPE" in apoe_df.columns:
        for _, r in apoe_df.iterrows():
            ptid = str(r["PTID"]).strip()
            c4 = _apoe4_say(r["GENOTYPE"])
            if ptid not in apoe_map and np.isfinite(c4):
                apoe_map[ptid] = c4

    adsl["APOE4_COUNT"] = adsl["APOE"].map(_apoe4_say) if "APOE" in adsl.columns else float("nan")

    sayisal_ham = [
        "EDUC",
        "BMI",
        "ADASTT11",
        "ADASTT13",
        "FAQTOTAL",
        "LDELTOTL",
        "LIMMTOTL",
        "RAVLTIMM",
        "RAVLTLRN",
        "RAVLTFG",
        "RAVLTFGP",
        "TRABSCOR",
        "DIGITSCR",
        "GDTOTAL",
        "MMSCORE",
        "CDRSB",
        "MPACCDIGIT",
        "MPACCTRAILSB",
    ]
    sec_kolonlar = ["RID_INT", "APOE4_COUNT"] + [c for c in sayisal_ham if c in adsl.columns]
    adsl_alt = adsl[sec_kolonlar].copy()
    for c in sayisal_ham:
        if c in adsl_alt.columns:
            adsl_alt[c] = pd.to_numeric(adsl_alt[c], errors="coerce")

    if "BMI" in adsl_alt.columns:
        adsl_alt.loc[(adsl_alt["BMI"] < 12.0) | (adsl_alt["BMI"] > 65.0), "BMI"] = np.nan

    birlesik = manifest_df[["Subject ID", "RID_INT", "label", "Age", "Sex", "vendor"]].merge(
        adsl_alt, on="RID_INT", how="left"
    )

    # APOE eksikse APOERES'ten doldur
    eksik_apoe = birlesik["APOE4_COUNT"].isna()
    if eksik_apoe.any():
        birlesik.loc[eksik_apoe, "APOE4_COUNT"] = birlesik.loc[eksik_apoe, "Subject ID"].map(apoe_map)

    eslesen_714 = int(birlesik["EDUC"].notna().sum())

    cikti_csv.parent.mkdir(parents=True, exist_ok=True)
    yaz_kolonlar = ["Subject ID", "label", "Age", "Sex", "vendor"] + TUM_KLINIK_KOLONLAR
    birlesik[yaz_kolonlar].to_csv(cikti_csv, index=False, encoding="utf-8")

    # Kimliksiz kapsam ozeti
    doluluk_714 = {
        c: round(float(birlesik[c].notna().mean() * 100.0), 2) for c in TUM_KLINIK_KOLONLAR
    }
    sinif_ort_714 = {
        lbl: {
            c: round(float(grp[c].mean()), 3) if grp[c].notna().any() else None
            for c in ["EDUC", "BMI", "APOE4_COUNT", "ADASTT13", "FAQTOTAL", "LDELTOTL", "MMSCORE", "CDRSB"]
        }
        for lbl, grp in birlesik.groupby("label")
    }

    mci_ozet = {}
    if bolme_smci_pmci is not None and bolme_smci_pmci.exists():
        mci_df = pd.read_csv(bolme_smci_pmci, encoding="utf-8")[["Subject ID", "label", "bolum"]]
        mci_b = mci_df.merge(birlesik[["Subject ID"] + TUM_KLINIK_KOLONLAR], on="Subject ID", how="left")
        mci_ozet = {
            "toplam": int(len(mci_b)),
            "eslesen": int(mci_b["EDUC"].notna().sum()),
            "doluluk_yuzde": {c: round(float(mci_b[c].notna().mean() * 100.0), 2) for c in TUM_KLINIK_KOLONLAR},
            "sinif_ortalamalari": {
                lbl: {
                    c: round(float(grp[c].mean()), 3) if grp[c].notna().any() else None
                    for c in ["EDUC", "BMI", "APOE4_COUNT", "ADASTT13", "FAQTOTAL", "LDELTOTL", "MMSCORE", "CDRSB"]
                }
                for lbl, grp in mci_b.groupby("label")
            },
        }

    ozet = {
        "toplam_denek": int(len(birlesik)),
        "adsl_eslesen": eslesen_714,
        "eslesme_orani_yuzde": round(100.0 * eslesen_714 / max(len(birlesik), 1), 2),
        "doluluk_yuzde_714": doluluk_714,
        "sinif_ortalamalari_714": sinif_ort_714,
        "smci_pmci_ozet": mci_ozet,
    }
    ozet_json.parent.mkdir(parents=True, exist_ok=True)
    ozet_json.write_text(json.dumps(ozet, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        f"[OK] ADNIMERGE2 eslesme: {eslesen_714}/{len(birlesik)} ({ozet['eslesme_orani_yuzde']:.1f}%) -> {cikti_csv}",
        flush=True,
    )
    print(f"[OK] Kimliksiz ozet -> {ozet_json}", flush=True)
    return birlesik


def main() -> None:
    p = argparse.ArgumentParser(description="ADNIMERGE2 klinik ozellik cikarici")
    p.add_argument("--manifest", default=str(VARSAYILAN_MANIFEST))
    p.add_argument("--adnimerge_kok", default=str(VARSAYILAN_ADNIMERGE))
    p.add_argument("--cikti_csv", default=str(VARSAYILAN_CACHE / "adnimerge_klinik_714.csv"))
    p.add_argument("--ozet_json", default=str(VARSAYILAN_OZET))
    p.add_argument("--bolme_smci_pmci", default=str(VARSAYILAN_CACHE / "bolme_smci_pmci_5kat.csv"))
    args = p.parse_args()

    hazirla(
        manifest_yol=Path(args.manifest),
        adnimerge_veri_kok=Path(args.adnimerge_kok),
        cikti_csv=Path(args.cikti_csv),
        ozet_json=Path(args.ozet_json),
        bolme_smci_pmci=Path(args.bolme_smci_pmci),
    )


if __name__ == "__main__":
    main()
