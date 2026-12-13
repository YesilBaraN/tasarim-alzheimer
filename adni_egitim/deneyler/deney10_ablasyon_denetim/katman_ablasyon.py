# -*- coding: utf-8 -*-
r"""
katman_ablasyon.py — Deney 10 / Adim 4: Deney 7 katmanlarinin iki sorusunu kapatan ablasyon.
GPU ve ag egitimi gerekmez; yalniz kayitli tahminler + tablo modelleri (LR + LightGBM + CatBoost).

Soru A (sMCI/pMCI) — "Yalniz MRI" gercekten yalniz MRI mi?
  Deney 7'nin K0 katmani = 6 ag skoru + 19 "stereotaktik" ozellik; bu 19'un son ikisi YAS ve CINSIYET.
  Ayrica "Yalniz_Klinik" kollarinda yas ve cinsiyet YOK. Bu yuzden "MRI'in klinik veriye katkisi"
  karsilastirmasi temiz degil. Burada katman parcalarina ayrilir:
    K0a yalniz ag skorlari | K0b yalniz 17 morfometri | K0c yalniz yas+cinsiyet | K0d ag + morfometri
    Klinik_K2 + yas/cinsiyet  ve  onun ustune ag skorlari  (MRI'in gercek ek katkisi)

Soru B (CN/MCI/AD) — K2'deki F1 ~0,80 dongusel mi?
  ADNI'de grup atamasi MMSE, CDR ve Logical Memory II gecikmeli hatirlama esiklerine dayanir
  (Petersen vd. 2010). MMSE ve CDR-SB K3'te; ama LDELTOTL (gecikmeli hatirlama) K2'de.
  Burada K2, LDELTOTL'siz ve (daha temkinli) LDELTOTL + LIMMTOTL + FAQTOTAL'siz yeniden olculur.

Deney 7 ile ayni adi tasiyan kollar (K0_Yalniz_MRI, Yalniz_Klinik_K2, K2_MRI_Demo_APOE4_NoroPsik)
Deney 7'nin yayimlanmis degerlerini yeniden uretmelidir; betik bunu depodaki tablolarla karsilastirir.

Ciktilar (denek kimligi icermez):
  <cikti>/katman_ablasyon_smci_pmci.csv, katman_ablasyon_3sinif.csv, KATMAN_ABLASYON.md,
  <cikti>/tahminler_katman_ablasyon.npz   (esli_test.py icin)

Kullanim (kendi bilgisayarinizda):
  python adni_egitim\deneyler\deney10_ablasyon_denetim\katman_ablasyon.py --duman_testi
  python adni_egitim\deneyler\deney10_ablasyon_denetim\katman_ablasyon.py --veri_kok <cache_714_mni_v4>
"""
from __future__ import annotations

import argparse
import csv
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

for _akis in (sys.stdout, sys.stderr):
    try:
        _akis.reconfigure(errors="replace")
    except Exception:
        pass

KOK = Path(__file__).resolve().parents[3]
if str(KOK) not in sys.path:
    sys.path.insert(0, str(KOK))

from adni_egitim.deneyler.deney7_adnimerge_multimodal_v5 import egit_v6_multimodal as d7  # noqa: E402
from adni_egitim.deneyler.deney7_adnimerge_multimodal_v5.adnimerge_hazirla import (  # noqa: E402
    KATMAN1_KOLONLAR,
    KATMAN2_KOLONLAR,
    TUM_KLINIK_KOLONLAR,
)
from adni_egitim.deneyler.deney5_714denek_mni_v4.egit_v4_mni import (  # noqa: E402
    ETIKET_HARITASI as ETIKET_3SINIF,
    dengeli_metrik_hesapla,
)
from adni_egitim.deneyler.deney6_smci_pmci_mni_v4.egit_v5_longitudinal import (  # noqa: E402
    ikili_metrik_hesapla,
    val_esik_bul,
)
from adni_egitim.ortak.modeller_v4 import V4_OMURGALAR  # noqa: E402

VARSAYILAN_CIKTI = KOK / "adni_egitim" / "cikti" / "deney10_ablasyon_denetim"
DENEY7_CIKTI = KOK / "adni_egitim" / "cikti" / "deney7_adnimerge_multimodal_v5"

# ortak/modeller_v4.stereotaktik_klinik_ozellikler: 0..16 morfometri, 17 = yas, 18 = cinsiyet (erkek=1)
MORFO_IDX = list(range(17))
YAS_CINSIYET_IDX = [17, 18]
KLINIK_K2 = KATMAN1_KOLONLAR + KATMAN2_KOLONLAR
DONGUSEL_KATI = ["LDELTOTL"]                         # ADNI grup atama olcutunun kendisi
DONGUSEL_GENIS = ["LDELTOTL", "LIMMTOTL", "FAQTOTAL"]  # + ayni testin anlik hatirlamasi ve islevsellik olcegi
MCI_ETIKET = {"sMCI": 0, "pMCI": 1}


def _kat_sirali(b_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Deney 7 ile ayni: CV satirlarini kat sirasina dizer; (cv_df, te_df, tablo->kat indeksi) dondurur."""
    cv_orig = b_df[b_df["bolum"] == "cv"].copy().reset_index(drop=True)
    te_df = b_df[b_df["bolum"] == "test"].copy().reset_index(drop=True)
    cv_kat_sirali = pd.concat([cv_orig[cv_orig["val_kat"] == k].copy() for k in range(5)], axis=0)
    return cv_kat_sirali.reset_index(drop=True), te_df, cv_kat_sirali.index.to_numpy()


def _klinik(k_df: pd.DataFrame, kolonlar: list[str]) -> np.ndarray:
    return k_df[kolonlar].to_numpy(dtype=np.float64)


# ---------------------------------------------------------------- Soru A: sMCI / pMCI
def mci_kollari(veri_kok: Path, klinik_df: pd.DataFrame, deney6_kayit: Path, tohum: int) -> tuple[list[dict], dict]:
    mci_df = pd.read_csv(veri_kok / "bolme_smci_pmci_5kat.csv", encoding="utf-8")
    cv_df, te_df, kat_indeks_sirasi = _kat_sirali(mci_df)
    y_cv = cv_df["label"].map(MCI_ETIKET).to_numpy()
    y_te = te_df["label"].map(MCI_ETIKET).to_numpy()
    val_kat_arr = cv_df["val_kat"].to_numpy()

    # Deney 6 ag skorlari: transfer OOF (kat sirasinda) + zero-shot (tablo sirasinda -> kat sirasina cevrilir)
    ag_cv, ag_te = [], []
    for omurga in V4_OMURGALAR:
        npz = np.load(deney6_kayit / f"{omurga}_deney6_tahminler.npz")
        assert np.array_equal(npz["tr_oof_y"].astype(int), y_cv), f"{omurga} OOF y hizalama hatasi!"
        assert np.array_equal(npz["test_y"].astype(int), y_te), f"{omurga} Test y hizalama hatasi!"
        ag_cv += [d7._guvenli_logit(npz["tr_oof_p"]), d7._guvenli_logit(npz["zs_cv_p"][kat_indeks_sirasi])]
        ag_te += [d7._guvenli_logit(npz["tr_te_p"]), d7._guvenli_logit(npz["zs_te_p"])]
    ag_cv, ag_te = np.column_stack(ag_cv), np.column_stack(ag_te)

    st_cv, k_cv = d7._tablo_ve_klinik_yukle(cv_df, veri_kok, klinik_df)
    st_te, k_te = d7._tablo_ve_klinik_yukle(te_df, veri_kok, klinik_df)
    assert st_cv.shape[1] == 19, f"19 stereotaktik ozellik bekleniyordu, {st_cv.shape[1]} geldi"
    k2_cv, k2_te = _klinik(k_cv, KLINIK_K2), _klinik(k_te, KLINIK_K2)
    mo_cv, mo_te = st_cv[:, MORFO_IDX], st_te[:, MORFO_IDX]
    yc_cv, yc_te = st_cv[:, YAS_CINSIYET_IDX], st_te[:, YAS_CINSIYET_IDX]

    # (ad, CV ozellikleri, test ozellikleri). Deney 7 ile ayni adli kollarda sutun sirasi da aynidir.
    kollar = [
        ("K0_Yalniz_MRI", [ag_cv, st_cv], [ag_te, st_te]),
        ("K0a_Yalniz_Ag_Skorlari", [ag_cv], [ag_te]),
        ("K0b_Yalniz_17_Morfometri", [mo_cv], [mo_te]),
        ("K0c_Yalniz_Yas_Cinsiyet", [yc_cv], [yc_te]),
        ("K0d_Ag_Skorlari_arti_Morfometri", [ag_cv, mo_cv], [ag_te, mo_te]),
        ("Yalniz_Klinik_K2", [k2_cv], [k2_te]),
        ("Klinik_K2_arti_Yas_Cinsiyet", [k2_cv, yc_cv], [k2_te, yc_te]),
        ("Klinik_K2_Yas_Cinsiyet_arti_Ag_Skorlari", [k2_cv, yc_cv, ag_cv], [k2_te, yc_te, ag_te]),
        ("K2_MRI_Demo_APOE4_NoroPsik", [ag_cv, st_cv, k2_cv], [ag_te, st_te, k2_te]),
    ]
    satirlar, tahmin = [], {"y_mci_cv": y_cv, "y_mci_te": y_te}
    for ad, cv_parca, te_parca in kollar:
        X_cv, X_te = np.hstack(cv_parca), np.hstack(te_parca)
        oof_p, te_p, _ = d7._kat_tablo_egit_degerlendir(X_cv, y_cv, val_kat_arr, X_te, y_te, 2, tohum=tohum)
        esik = val_esik_bul(y_cv, oof_p)
        oof_m = ikili_metrik_hesapla(y_cv, oof_p, esik=esik)
        te_m = ikili_metrik_hesapla(y_te, te_p, esik=esik)
        satirlar.append({
            "Yontem": ad, "Ozellik_Sayisi": X_cv.shape[1],
            "OOF_AUC": round(oof_m["auc"], 4), "OOF_BAcc": round(oof_m["bacc"], 4),
            "Test_AUC": round(te_m["auc"], 4), "Test_BAcc": round(te_m["bacc"], 4), "Test_F1": round(te_m["f1"], 4),
        })
        tahmin[f"mci__{ad}__cv"], tahmin[f"mci__{ad}__te"] = oof_p, te_p
        print(f"  [sMCI/pMCI {ad}] OOF AUC={oof_m['auc']:.4f} | Test AUC={te_m['auc']:.4f}", flush=True)
    return satirlar, tahmin


# ---------------------------------------------------------------- Soru B: CN / MCI / AD
def uc_sinif_kollari(veri_kok: Path, klinik_df: pd.DataFrame, deney5_kayit: Path, tohum: int) -> tuple[list[dict], dict]:
    b_df = pd.read_csv(veri_kok / "bolme_714_5kat.csv", encoding="utf-8")
    cv_df, te_df, _ = _kat_sirali(b_df)
    y_cv = cv_df["label"].map(ETIKET_3SINIF).to_numpy()
    y_te = te_df["label"].map(ETIKET_3SINIF).to_numpy()
    val_kat_arr = cv_df["val_kat"].to_numpy()

    mri_cv, mri_te = [], []
    for omurga in V4_OMURGALAR:
        npz = np.load(deney5_kayit / f"{omurga}_v4_tahminler.npz")
        assert np.array_equal(npz["oof_y"].astype(int), y_cv), f"3-sinif {omurga} OOF y hizalama hatasi!"
        assert np.array_equal(npz["test_y"].astype(int), y_te), f"3-sinif {omurga} Test y hizalama hatasi!"
        mri_cv.append(d7._guvenli_logit(npz["oof_prob"]))
        mri_te.append(d7._guvenli_logit(npz["test_prob"]))
    st_cv, k_cv = d7._tablo_ve_klinik_yukle(cv_df, veri_kok, klinik_df)
    st_te, k_te = d7._tablo_ve_klinik_yukle(te_df, veri_kok, klinik_df)
    mri_tum_cv, mri_tum_te = np.hstack(mri_cv + [st_cv]), np.hstack(mri_te + [st_te])

    k2_kati = [c for c in KLINIK_K2 if c not in DONGUSEL_KATI]
    k2_genis = [c for c in KLINIK_K2 if c not in DONGUSEL_GENIS]
    assert len(k2_kati) == len(KLINIK_K2) - 1 and len(k2_genis) == len(KLINIK_K2) - 3, "Beklenen klinik sutunlar yok"

    kollar = [
        ("K0_Yalniz_MRI", [mri_tum_cv], [mri_tum_te]),
        ("Yalniz_Klinik_K2", [_klinik(k_cv, KLINIK_K2)], [_klinik(k_te, KLINIK_K2)]),
        ("Yalniz_Klinik_K2_LDELTOTLsiz", [_klinik(k_cv, k2_kati)], [_klinik(k_te, k2_kati)]),
        ("Yalniz_Klinik_K2_LM_FAQsiz", [_klinik(k_cv, k2_genis)], [_klinik(k_te, k2_genis)]),
        ("K2_MRI_Demo_APOE4_NoroPsik", [mri_tum_cv, _klinik(k_cv, KLINIK_K2)], [mri_tum_te, _klinik(k_te, KLINIK_K2)]),
        ("K2_MRI_LM_FAQsiz", [mri_tum_cv, _klinik(k_cv, k2_genis)], [mri_tum_te, _klinik(k_te, k2_genis)]),
    ]
    satirlar, tahmin = [], {"y_uc_cv": y_cv, "y_uc_te": y_te}
    for ad, cv_parca, te_parca in kollar:
        X_cv, X_te = np.hstack(cv_parca), np.hstack(te_parca)
        oof_p, te_p, _ = d7._kat_tablo_egit_degerlendir(X_cv, y_cv, val_kat_arr, X_te, y_te, 3, tohum=tohum)
        oof_m, te_m = dengeli_metrik_hesapla(y_cv, oof_p), dengeli_metrik_hesapla(y_te, te_p)
        satirlar.append({
            "Yontem": ad, "Ozellik_Sayisi": X_cv.shape[1],
            "OOF_BF1": round(oof_m["bf1"], 4), "OOF_AUC": round(oof_m["auc"], 4),
            "Test_F1": round(te_m["f1"], 4), "Test_BAcc": round(te_m["bacc"], 4), "Test_AUC": round(te_m["auc"], 4),
        })
        tahmin[f"uc__{ad}__cv"], tahmin[f"uc__{ad}__te"] = oof_p, te_p
        print(f"  [3-Sinif {ad}] OOF BF1={oof_m['bf1']:.4f} | Test F1={te_m['f1']:.4f}", flush=True)
    return satirlar, tahmin


# ---------------------------------------------------------------- raporlama
def _bul(satirlar: list[dict], ad: str) -> dict:
    return next(s for s in satirlar if s["Yontem"] == ad)


def yeniden_uretim_denetle(satirlar: list[dict], tablo: Path, cv_sutun: str, te_sutun: str) -> list[str]:
    if not tablo.exists():
        return [f"- {tablo.name} bulunamadi; yeniden uretim denetlenemedi."]
    with open(tablo, encoding="utf-8", newline="") as f:
        eski = {s["Yontem"]: s for s in csv.DictReader(f)}
    notlar = []
    for s in satirlar:
        e = eski.get(s["Yontem"])
        if e is None:
            continue
        d_cv, d_te = abs(float(e[cv_sutun]) - s[cv_sutun]), abs(float(e[te_sutun]) - s[te_sutun])
        durum = "tutuyor" if max(d_cv, d_te) <= 1e-3 else "TUTMUYOR"
        notlar.append(
            f"- `{s['Yontem']}`: Deney 7 {cv_sutun} {float(e[cv_sutun]):.4f} / {te_sutun} {float(e[te_sutun]):.4f}; "
            f"bu kosu {s[cv_sutun]:.4f} / {s[te_sutun]:.4f} -> {durum}"
        )
    return notlar or ["- Deney 7 tablosunda ortak adli satir bulunamadi."]


def _md_tablo(satirlar: list[dict]) -> list[str]:
    kol = list(satirlar[0].keys())
    return ["| " + " | ".join(kol) + " |", "| " + " | ".join(["---"] * len(kol)) + " |"] + [
        "| " + " | ".join(str(s[c]) for c in kol) + " |" for s in satirlar
    ]


def rapor_yaz(mci: list[dict], uc: list[dict], not_mci: list[str], not_uc: list[str]) -> list[str]:
    def f(a: str, b: str, satirlar: list[dict], sutun: str) -> str:
        return f"{_bul(satirlar, a)[sutun] - _bul(satirlar, b)[sutun]:+.4f}"

    return [
        "# Deney 10 — Katman ablasyonu: \"yalniz MRI\" ayrimi ve dongusel klinik sutunlar",
        "",
        "Tum kollar ayni denekler, ayni katlar ve ayni tablo modeliyle (LR + LightGBM + CatBoost) kosuldu.",
        "",
        "## A. sMCI vs pMCI",
        "",
        *_md_tablo(mci),
        "",
        "Ayristirilmis farklar (OOF AUC; test farklari 40 denekle yorumlanmaz):",
        f"- Yas + cinsiyetin \"yalniz MRI\" icindeki payi (K0 - K0d): {f('K0_Yalniz_MRI', 'K0d_Ag_Skorlari_arti_Morfometri', mci, 'OOF_AUC')}",
        f"- Yas + cinsiyetin tek basina gucu (K0c): OOF AUC {_bul(mci, 'K0c_Yalniz_Yas_Cinsiyet')['OOF_AUC']:.4f}",
        f"- Morfometrinin ag skorlarina katkisi (K0d - K0a): {f('K0d_Ag_Skorlari_arti_Morfometri', 'K0a_Yalniz_Ag_Skorlari', mci, 'OOF_AUC')}",
        f"- Klinik modele yas + cinsiyet eklemek: {f('Klinik_K2_arti_Yas_Cinsiyet', 'Yalniz_Klinik_K2', mci, 'OOF_AUC')}",
        f"- **Ag skorlarinin klinik (+ yas/cinsiyet) modele katkisi:** {f('Klinik_K2_Yas_Cinsiyet_arti_Ag_Skorlari', 'Klinik_K2_arti_Yas_Cinsiyet', mci, 'OOF_AUC')}",
        "",
        "## B. CN / MCI / AD",
        "",
        *_md_tablo(uc),
        "",
        "Ayristirilmis farklar (OOF dengeli F1):",
        f"- Gecikmeli hatirlama (LDELTOTL) cikarilinca: {f('Yalniz_Klinik_K2_LDELTOTLsiz', 'Yalniz_Klinik_K2', uc, 'OOF_BF1')}",
        f"- LDELTOTL + LIMMTOTL + FAQTOTAL cikarilinca: {f('Yalniz_Klinik_K2_LM_FAQsiz', 'Yalniz_Klinik_K2', uc, 'OOF_BF1')}",
        f"- Bu uc sutun cikarildiktan sonra MRI'in katkisi: {f('K2_MRI_LM_FAQsiz', 'Yalniz_Klinik_K2_LM_FAQsiz', uc, 'OOF_BF1')}",
        "",
        "Farklarin anlamliligi icin `esli_test.py` ile `tahminler_katman_ablasyon.npz` uzerinde eslenik test kosulmalidir.",
        "",
        "## Yeniden uretim denetimi (Deney 7 ile ayni adli kollar)",
        "",
        "sMCI/pMCI:", *not_mci, "", "3 sinif:", *not_uc,
    ]


def calistir(veri_kok: Path, klinik_df: pd.DataFrame, deney6_kayit: Path, deney5_kayit: Path, tohum: int):
    print("=== A. sMCI vs pMCI katman kollari ===", flush=True)
    mci, t_mci = mci_kollari(veri_kok, klinik_df, deney6_kayit, tohum)
    print("=== B. CN / MCI / AD katman kollari ===", flush=True)
    uc, t_uc = uc_sinif_kollari(veri_kok, klinik_df, deney5_kayit, tohum)
    return mci, uc, {**t_mci, **t_uc}


# ---------------------------------------------------------------- duman testi (sentetik; cache gerekmez)
def duman_testi(tohum: int = 2026) -> int:
    """Sentetik kohortla iki bolumu de kosar. Deney 7'nin ram_yukle_v4'u gecici olarak degistirilir."""
    rng = np.random.default_rng(tohum)
    tablo19: dict[str, np.ndarray] = {}
    sig = lambda v: 1.0 / (1.0 + np.exp(-v))

    def kohort(on_ek: str, n_cv: int, n_te: int, siniflar: list[str]) -> pd.DataFrame:
        satir = []
        for i in range(n_cv + n_te):
            sinif = i % len(siniflar)
            yas = float(rng.normal(72 + 3 * sinif, 5))
            ozet = rng.normal(0, 1, size=19).astype(np.float32)
            ozet[1] -= 0.6 * sinif                      # morfometri sinyali
            ozet[17], ozet[18] = yas, float(i % 3 == 0)
            sid = f"{on_ek}{i:04d}"
            tablo19[sid] = ozet
            bolum, kat = ("test", -1) if i >= n_cv else ("cv", int(rng.integers(0, 5)))  # katlar SIRASIZ
            satir.append({"Subject ID": sid, "label": siniflar[sinif], "bolum": bolum, "val_kat": kat,
                          "Age": yas, "Sex": "M" if i % 3 == 0 else "F"})
        return pd.DataFrame(satir)

    mci_df = kohort("M", 160, 30, ["sMCI", "pMCI"])
    uc_df = kohort("U", 210, 45, ["CN", "MCI", "AD"])

    klinik = []
    for df, harita in ((mci_df, MCI_ETIKET), (uc_df, ETIKET_3SINIF)):
        for _, r in df.iterrows():
            s = harita[r["label"]]
            satir = {"Subject ID": r["Subject ID"]}
            for c in TUM_KLINIK_KOLONLAR:
                satir[c] = float(rng.normal(0, 1) + (1.2 * s if c in DONGUSEL_GENIS else 0.3 * s))
            klinik.append(satir)
    klinik_df = pd.DataFrame(klinik)
    klinik_df.loc[klinik_df.index[::17], "BMI"] = np.nan  # eksik deger doldurma yolunu da sina

    asil = d7.ram_yukle_v4
    d7.ram_yukle_v4 = lambda veri_kok, sid, age, sex: (None, tablo19[str(sid)])
    try:
        with tempfile.TemporaryDirectory() as gecici:
            g = Path(gecici)
            mci_df.to_csv(g / "bolme_smci_pmci_5kat.csv", index=False, encoding="utf-8")
            uc_df.to_csv(g / "bolme_714_5kat.csv", index=False, encoding="utf-8")
            (g / "d6").mkdir()
            (g / "d5").mkdir()
            cv_m, te_m, sira_m = _kat_sirali(mci_df)
            y_cv_m, y_te_m = cv_m["label"].map(MCI_ETIKET).to_numpy(), te_m["label"].map(MCI_ETIKET).to_numpy()
            cv_u, te_u, _ = _kat_sirali(uc_df)
            y_cv_u, y_te_u = cv_u["label"].map(ETIKET_3SINIF).to_numpy(), te_u["label"].map(ETIKET_3SINIF).to_numpy()
            for sira_no, omurga in enumerate(V4_OMURGALAR):
                if sira_no == 0:
                    # Hizalama sinavi: ilk omurganin zero-shot skoru (kat sirasinda) neredeyse kusursuz.
                    # Betik bu diziyi kat sirasina cevirmeyi unutursa K0a AUC'si asagidaki esigi gecemez.
                    zs_kat = np.where(y_cv_m == 1, 0.9, 0.1) + rng.normal(0, 0.02, size=len(y_cv_m))
                else:
                    zs_kat = sig(0.8 * (y_cv_m - 0.5) + rng.normal(0, 1, size=len(y_cv_m)))
                zs_tablo = np.empty_like(zs_kat)
                zs_tablo[sira_m] = zs_kat                  # Deney 6 gibi: zero-shot TABLO sirasinda saklanir
                np.savez_compressed(
                    g / "d6" / f"{omurga}_deney6_tahminler.npz",
                    test_y=y_te_m, tr_oof_y=y_cv_m, zs_cv_p=zs_tablo,
                    tr_oof_p=sig(0.8 * (y_cv_m - 0.5) + rng.normal(0, 1, size=len(y_cv_m))),
                    tr_te_p=sig(0.8 * (y_te_m - 0.5) + rng.normal(0, 1, size=len(y_te_m))),
                    zs_te_p=sig(0.8 * (y_te_m - 0.5) + rng.normal(0, 1, size=len(y_te_m))),
                )

                def olasilik(y):
                    ham = rng.normal(0, 1, size=(len(y), 3))
                    ham[np.arange(len(y)), y] += 0.8
                    e = np.exp(ham)
                    return e / e.sum(axis=1, keepdims=True)

                np.savez_compressed(g / "d5" / f"{omurga}_v4_tahminler.npz",
                                    oof_y=y_cv_u, oof_prob=olasilik(y_cv_u), test_y=y_te_u, test_prob=olasilik(y_te_u))
            mci, uc, tahmin = calistir(g, klinik_df, g / "d6", g / "d5", tohum)
    finally:
        d7.ram_yukle_v4 = asil

    assert len(mci) == 9 and len(uc) == 6, "kol sayisi beklenenden farkli"
    assert tahmin["mci__K0_Yalniz_MRI__cv"].shape == tahmin["y_mci_cv"].shape
    assert tahmin["uc__Yalniz_Klinik_K2__cv"].shape == (len(tahmin["y_uc_cv"]), 3)
    assert _bul(mci, "K0_Yalniz_MRI")["Ozellik_Sayisi"] == 2 * len(V4_OMURGALAR) + 19
    assert _bul(mci, "K0c_Yalniz_Yas_Cinsiyet")["Ozellik_Sayisi"] == 2
    assert not np.array_equal(sira_m, np.arange(len(sira_m))), "sentetik bolme kat sirasinda; hizalama sinanamaz"
    assert _bul(mci, "K0a_Yalniz_Ag_Skorlari")["OOF_AUC"] > 0.95, "zero-shot skorlari kat sirasina hizalanmamis"
    assert _bul(uc, "Yalniz_Klinik_K2")["Ozellik_Sayisi"] - _bul(uc, "Yalniz_Klinik_K2_LM_FAQsiz")["Ozellik_Sayisi"] == 3
    # Sentetik veride dongusel sutunlar en guclu sinyali tasiyor: cikarilinca skor dusmeli.
    assert _bul(uc, "Yalniz_Klinik_K2")["OOF_BF1"] > _bul(uc, "Yalniz_Klinik_K2_LM_FAQsiz")["OOF_BF1"]
    print("\n".join(rapor_yaz(mci, uc, ["- (duman testi)"], ["- (duman testi)"])))
    print("\n[OK] duman testi gecti: 9 + 6 kol, hizali tahminler, dongusel sutun ablasyonu etkili.")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description="Deney 10: katman ablasyonu (yalniz MRI ayrimi + dongusel sutunlar)")
    p.add_argument("--duman_testi", action="store_true", help="Sentetik veriyle tum akisi sinar (cache gerekmez)")
    p.add_argument("--veri_kok", default=str(d7.VARSAYILAN_CACHE))
    p.add_argument("--klinik_csv", default=None, help="Varsayilan: <veri_kok>/adnimerge_klinik_714.csv")
    p.add_argument("--deney6_kayit", default=str(d7.DENEY6_CIKTI / "kayitlar"))
    p.add_argument("--deney5_kayit", default=str(d7.DENEY5_KAYIT))
    p.add_argument("--cikti", default=str(VARSAYILAN_CIKTI))
    p.add_argument("--tohum", type=int, default=2026)
    a = p.parse_args()

    if a.duman_testi:
        return duman_testi(a.tohum)

    veri_kok, cikti = Path(a.veri_kok), Path(a.cikti)
    hedefler = [cikti / "katman_ablasyon_smci_pmci.csv", cikti / "katman_ablasyon_3sinif.csv",
                cikti / "KATMAN_ABLASYON.md", cikti / "tahminler_katman_ablasyon.npz"]
    var_olan = [h for h in hedefler if h.exists()]
    if var_olan:
        print("HATA: su dosyalar zaten var, uzerine yazilmadi: " + ", ".join(h.name for h in var_olan), file=sys.stderr)
        return 2
    klinik_yol = Path(a.klinik_csv) if a.klinik_csv else veri_kok / "adnimerge_klinik_714.csv"
    klinik_df = pd.read_csv(klinik_yol, encoding="utf-8")
    # Deney 7 main ile ayni normallestirme; yoksa merge NaN uretir ve yeniden uretim sessizce bozulur.
    klinik_df["Subject ID"] = klinik_df["Subject ID"].astype(str).str.strip()

    mci, uc, tahmin = calistir(veri_kok, klinik_df, Path(a.deney6_kayit), Path(a.deney5_kayit), a.tohum)
    not_mci = yeniden_uretim_denetle(mci, DENEY7_CIKTI / "karsilastirma_tablosu_deney7_smci_pmci.csv", "OOF_AUC", "Test_AUC")
    not_uc = yeniden_uretim_denetle(uc, DENEY7_CIKTI / "karsilastirma_tablosu_deney7_3sinif.csv", "OOF_BF1", "Test_F1")
    md = rapor_yaz(mci, uc, not_mci, not_uc)

    cikti.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(mci).to_csv(hedefler[0], index=False, encoding="utf-8")
    pd.DataFrame(uc).to_csv(hedefler[1], index=False, encoding="utf-8")
    hedefler[2].write_text("\n".join(md) + "\n", encoding="utf-8")
    np.savez_compressed(hedefler[3], **tahmin)
    print("\n".join(md))
    print(f"\n[OK] yazildi: {cikti}")
    if any("TUTMUYOR" in n for n in not_mci + not_uc):
        print("UYARI: Deney 7 degerleri yeniden uretilemedi; farklari raporlamadan once nedenini bulun.", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
