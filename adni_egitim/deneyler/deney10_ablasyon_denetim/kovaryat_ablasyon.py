# -*- coding: utf-8 -*-
r"""
kovaryat_ablasyon.py — Deney 10 / Adim 3: "P08 kovaryat artigi + P03 dogrusal SVM" birlesiminin
kazancini AYRISTIRAN ablasyon. GPU ve yeniden egitim gerekmez (PCA + SVM + lojistik regresyon, CPU).

Soru: Deney 8'in en iyi yalniz-MR sonucu (sCN/cAD OOF AUC 0,84) nereden geliyor?
  (a) Dyrba 2021'in (P08) kovaryat duzeltmesinden mi  -> kovaryat ACIK / KAPALI
  (b) Wen 2020'nin (P03) dogrusal SVM'inden mi        -> yalniz SVM
  (c) sonradan eklenen 36 bolge ozelliginden mi       -> yalniz bolge LR / SVM + bolge harmani

Tasarim (2 x 3 = 6 kol; hepsi AYNI denekler, AYNI katlar, AYNI tohum):
  kovaryat ACIK   : Deney 8'deki gibi; CN'de [sabit, yas, cinsiyet, TIV vekili, GE, Philips] Ridge regresyonu
  kovaryat KAPALI : yalniz CN ortalamasi cikarilir (tasarim matrisi yalniz sabit terim)
  siniflayici     : "svm+bolge" (Deney 8 harmani), "yalniz_svm", "yalniz_bolge"
Gorevler: sCN/cAD (5-kat CV), sMCI/pMCI zero-shot (AD-CN modeli aynen uygulanir), sMCI/pMCI dogrudan.

"ACIK + svm+bolge" kolu Deney 8'in yayimlanmis degerlerini yeniden uretmelidir; betik bunu depodaki
tablolarla karsilastirir. Tutmuyorsa ablasyon sonuclarina guvenmeyin.

Ciktilar (denek kimligi icermez):
  <cikti>/kovaryat_ablasyon.csv, KOVARYAT_ABLASYON.md,
  <cikti>/tahminler_kovaryat_ablasyon.npz   (esli_test.py icin; tum kollar ayni denek sirasinda)

Kullanim (kendi bilgisayarinizda):
  python adni_egitim\deneyler\deney10_ablasyon_denetim\kovaryat_ablasyon.py --duman_testi
  python adni_egitim\deneyler\deney10_ablasyon_denetim\kovaryat_ablasyon.py ^
      --t1_cache <cache_714_mni_v4> --gm_cache <cache_714_gm_v6>
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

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

from adni_egitim.deneyler.deney8_gm_kovaryat_v6 import egit_v7_gm_kovaryat as d8  # noqa: E402
from adni_egitim.deneyler.deney6_smci_pmci_mni_v4.egit_v5_longitudinal import (  # noqa: E402
    ikili_metrik_hesapla,
    val_esik_bul,
)

VARSAYILAN_CIKTI = KOK / "adni_egitim" / "cikti" / "deney10_ablasyon_denetim"
DENEY8_CIKTI = KOK / "adni_egitim" / "cikti" / "deney8_gm_kovaryat_v6"

SCN_ETIKET = {"sCN": 0, "cAD": 1}
MCI_ETIKET = {"sMCI": 0, "pMCI": 1}
SINIFLAYICILAR = ("svm+bolge", "yalniz_svm", "yalniz_bolge")
# Deney 8 Bolum 1 ile ayni sabitler (egit_v7_gm_kovaryat.py): degistirmeyin, yoksa yeniden uretim tutmaz.
AYAR_SCN = {"pca": 100, "svm_c": 0.04, "lr_c": 0.2, "w_svm": 0.6, "w_lr": 0.4}
AYAR_DOGRUDAN = {"pca": 90, "svm_c": 0.03, "lr_c": 0.15, "w_svm": 0.55, "w_lr": 0.45}
VOKSEL_ESIGI = 0.012


def _kat_ozellikleri(o_tr: dict, digerleri: list[dict], n_bilesen: int, tohum: int) -> tuple[list, list]:
    """Egitim katinda maske + PCA + olcekleyici kurar; egitim ve diger kumeleri donusturur."""
    mask_v = (np.abs(o_tr["raw_vol"]).mean(axis=0) > VOKSEL_ESIGI).ravel()
    n_tr = o_tr["vol"].shape[0]
    pca = PCA(n_components=min(n_bilesen, n_tr - 1), random_state=tohum)
    sc_v = StandardScaler()
    Z = [sc_v.fit_transform(pca.fit_transform(o_tr["vol"].reshape(n_tr, -1)[:, mask_v]))]
    sc_r = StandardScaler()
    R = [sc_r.fit_transform(o_tr["roi"])]
    for o in digerleri:
        n = o["vol"].shape[0]
        Z.append(sc_v.transform(pca.transform(o["vol"].reshape(n, -1)[:, mask_v])))
        R.append(sc_r.transform(o["roi"]))
    return Z, R


def _iki_model(Z_tr, R_tr, y_tr, ayar: dict, tohum: int):
    svm = SVC(kernel="linear", C=ayar["svm_c"], probability=True, class_weight="balanced", random_state=tohum)
    svm.fit(Z_tr, y_tr)
    lr_r = LogisticRegression(C=ayar["lr_c"], class_weight="balanced", max_iter=1000, random_state=tohum)
    lr_r.fit(R_tr, y_tr)
    return svm, lr_r


def kol_calistir(scn_df: pd.DataFrame, mci_df: pd.DataFrame, t1_cache: Path, gm_cache: Path,
                 kovaryat: bool, tohum: int) -> dict:
    """
    Bir kovaryat ayari icin SVM ve bolge-LR olasiliklarini AYRI AYRI uretir (harman sonradan kurulur).
    Akis, egit_v7_gm_kovaryat.bolum1_vbm_svm_calistir'in 1.1 ve 1.2 bolumleriyle aynidir.
    """
    te_mci_df = mci_df[mci_df["bolum"] == "test"].copy().reset_index(drop=True)
    cv_mci_df = pd.concat(
        [mci_df[(mci_df["bolum"] == "cv") & (mci_df["val_kat"] == k)] for k in range(5)], axis=0
    ).reset_index(drop=True)
    scn_only_df = scn_df[scn_df["label"] == "sCN"].copy().reset_index(drop=True)
    y_mci_cv = cv_mci_df["label"].map(MCI_ETIKET).to_numpy()
    y_mci_te = te_mci_df["label"].map(MCI_ETIKET).to_numpy()

    # 1.1 sCN vs cAD (5-kat CV) + sMCI/pMCI zero-shot
    scn_y, scn_svm, scn_lr = [], [], []
    zs = {"cv_svm": [], "cv_lr": [], "te_svm": [], "te_lr": []}
    for kat in range(5):
        tr_df = scn_df[(scn_df["bolum"] == "cv") & (scn_df["val_kat"] != kat)].reset_index(drop=True)
        va_df = scn_df[(scn_df["bolum"] == "cv") & (scn_df["val_kat"] == kat)].reset_index(drop=True)
        y_tr = tr_df["label"].map(SCN_ETIKET).to_numpy()
        o_tr, o_va, _ = d8._kat_kovaryat_hazirla(tr_df, va_df, pd.DataFrame(), None, t1_cache, gm_cache, kovaryat=kovaryat)
        _, o_mc, o_mt = d8._kat_kovaryat_hazirla(
            tr_df, cv_mci_df, te_mci_df, tr_df[tr_df["label"] == "sCN"].reset_index(drop=True),
            t1_cache, gm_cache, kovaryat=kovaryat,
        )
        (Z_tr, Z_va, Z_mc, Z_mt), (R_tr, R_va, R_mc, R_mt) = _kat_ozellikleri(
            o_tr, [o_va, o_mc, o_mt], AYAR_SCN["pca"], tohum + kat
        )
        svm, lr_r = _iki_model(Z_tr, R_tr, y_tr, AYAR_SCN, tohum + kat)
        scn_y.append(va_df["label"].map(SCN_ETIKET).to_numpy())
        scn_svm.append(svm.predict_proba(Z_va)[:, 1])
        scn_lr.append(lr_r.predict_proba(R_va)[:, 1])
        zs["cv_svm"].append(svm.predict_proba(Z_mc)[:, 1])
        zs["cv_lr"].append(lr_r.predict_proba(R_mc)[:, 1])
        zs["te_svm"].append(svm.predict_proba(Z_mt)[:, 1])
        zs["te_lr"].append(lr_r.predict_proba(R_mt)[:, 1])

    # 1.2 Dogrudan sMCI vs pMCI (sCN referansli kovaryat artigi)
    dr = {"cv_svm": [], "cv_lr": [], "te_svm": [], "te_lr": []}
    for kat in range(5):
        tr_df = cv_mci_df[cv_mci_df["val_kat"] != kat].reset_index(drop=True)
        va_df = cv_mci_df[cv_mci_df["val_kat"] == kat].reset_index(drop=True)
        y_tr = tr_df["label"].map(MCI_ETIKET).to_numpy()
        o_tr, o_va, o_te = d8._kat_kovaryat_hazirla(tr_df, va_df, te_mci_df, scn_only_df, t1_cache, gm_cache, kovaryat=kovaryat)
        (Z_tr, Z_va, Z_te), (R_tr, R_va, R_te) = _kat_ozellikleri(o_tr, [o_va, o_te], AYAR_DOGRUDAN["pca"], tohum + kat)
        svm, lr_r = _iki_model(Z_tr, R_tr, y_tr, AYAR_DOGRUDAN, tohum + kat)
        dr["cv_svm"].append(svm.predict_proba(Z_va)[:, 1])
        dr["cv_lr"].append(lr_r.predict_proba(R_va)[:, 1])
        dr["te_svm"].append(svm.predict_proba(Z_te)[:, 1])
        dr["te_lr"].append(lr_r.predict_proba(R_te)[:, 1])

    return {
        "scn_y": np.concatenate(scn_y),
        "scn_svm": np.concatenate(scn_svm),
        "scn_lr": np.concatenate(scn_lr),
        # zero-shot: 5 AD-CN kat modelinin ortalamasi (cv_mci_df sirasinda)
        "zs_cv_svm": np.mean(zs["cv_svm"], axis=0), "zs_cv_lr": np.mean(zs["cv_lr"], axis=0),
        "zs_te_svm": np.mean(zs["te_svm"], axis=0), "zs_te_lr": np.mean(zs["te_lr"], axis=0),
        # dogrudan: OOF kat sirasiyla birlesir (cv_mci_df zaten kat sirasinda), test 5 katin ortalamasi
        "dr_cv_svm": np.concatenate(dr["cv_svm"]), "dr_cv_lr": np.concatenate(dr["cv_lr"]),
        "dr_te_svm": np.mean(dr["te_svm"], axis=0), "dr_te_lr": np.mean(dr["te_lr"], axis=0),
        "y_mci_cv": y_mci_cv,
        "y_mci_te": y_mci_te,
    }


def harmanla(svm_p: np.ndarray, lr_p: np.ndarray, siniflayici: str, ayar: dict) -> np.ndarray:
    if siniflayici == "yalniz_svm":
        return np.asarray(svm_p)
    if siniflayici == "yalniz_bolge":
        return np.asarray(lr_p)
    return ayar["w_svm"] * np.asarray(svm_p) + ayar["w_lr"] * np.asarray(lr_p)


def kollari_degerlendir(kol: dict) -> tuple[list[dict], dict]:
    """Iki kovaryat ayari x uc siniflayici icin metrik satirlari ve kaydedilecek tahminleri uretir."""
    satirlar, tahmin = [], {}
    for kov_ad, k in kol.items():
        for sn in SINIFLAYICILAR:
            scn_p = harmanla(k["scn_svm"], k["scn_lr"], sn, AYAR_SCN)
            zs_cv = harmanla(k["zs_cv_svm"], k["zs_cv_lr"], sn, AYAR_SCN)
            zs_te = harmanla(k["zs_te_svm"], k["zs_te_lr"], sn, AYAR_SCN)
            dr_cv = harmanla(k["dr_cv_svm"], k["dr_cv_lr"], sn, AYAR_DOGRUDAN)
            dr_te = harmanla(k["dr_te_svm"], k["dr_te_lr"], sn, AYAR_DOGRUDAN)

            scn_m = ikili_metrik_hesapla(k["scn_y"], scn_p, esik=val_esik_bul(k["scn_y"], scn_p))
            zs_e = val_esik_bul(k["y_mci_cv"], zs_cv)
            zs_cv_m = ikili_metrik_hesapla(k["y_mci_cv"], zs_cv, esik=zs_e)
            zs_te_m = ikili_metrik_hesapla(k["y_mci_te"], zs_te, esik=zs_e)
            dr_e = val_esik_bul(k["y_mci_cv"], dr_cv)
            dr_cv_m = ikili_metrik_hesapla(k["y_mci_cv"], dr_cv, esik=dr_e)
            dr_te_m = ikili_metrik_hesapla(k["y_mci_te"], dr_te, esik=dr_e)
            satirlar.append({
                "Kovaryat": kov_ad, "Siniflayici": sn,
                "sCN_cAD_OOF_AUC": round(scn_m["auc"], 4), "sCN_cAD_OOF_BAcc": round(scn_m["bacc"], 4),
                "ZeroShot_OOF_AUC": round(zs_cv_m["auc"], 4), "ZeroShot_Test_AUC": round(zs_te_m["auc"], 4),
                "ZeroShot_Test_BAcc": round(zs_te_m["bacc"], 4),
                "Dogrudan_OOF_AUC": round(dr_cv_m["auc"], 4), "Dogrudan_Test_AUC": round(dr_te_m["auc"], 4),
                "Dogrudan_Test_BAcc": round(dr_te_m["bacc"], 4),
            })
            on_ek = f"{kov_ad}__{sn.replace('+', '_')}"
            tahmin[f"{on_ek}__scn"] = scn_p
            tahmin[f"{on_ek}__zs_cv"] = zs_cv
            tahmin[f"{on_ek}__zs_te"] = zs_te
            tahmin[f"{on_ek}__dr_cv"] = dr_cv
            tahmin[f"{on_ek}__dr_te"] = dr_te
    ilk = next(iter(kol.values()))
    tahmin["y_scn"] = ilk["scn_y"]
    tahmin["y_mci_cv"] = ilk["y_mci_cv"]
    tahmin["y_mci_te"] = ilk["y_mci_te"]
    return satirlar, tahmin


def _satir_bul(satirlar: list[dict], kov: str, sn: str) -> dict:
    return next(s for s in satirlar if s["Kovaryat"] == kov and s["Siniflayici"] == sn)


def yeniden_uretim_denetle(satirlar: list[dict]) -> list[str]:
    """ACIK + svm+bolge kolu Deney 8'in depodaki tablolariyla tutuyor mu?"""
    ref = _satir_bul(satirlar, "acik", "svm+bolge")
    notlar = []
    beklenen = []
    scn_csv = DENEY8_CIKTI / "karsilastirma_tablosu_deney8_scn_cad.csv"
    mci_csv = DENEY8_CIKTI / "karsilastirma_tablosu_deney8_smci_pmci.csv"
    if scn_csv.exists():
        with open(scn_csv, encoding="utf-8", newline="") as f:
            for s in csv.DictReader(f):
                if s["Yontem"] == "VBM_GM_Artik_SVM":
                    beklenen.append(("sCN/cAD OOF AUC", float(s["OOF_AUC"]), ref["sCN_cAD_OOF_AUC"]))
    if mci_csv.exists():
        with open(mci_csv, encoding="utf-8", newline="") as f:
            for s in csv.DictReader(f):
                if s["Yontem"] == "VBM_GM_Artik_SVM_ZeroShot":
                    beklenen.append(("zero-shot OOF AUC", float(s["OOF_AUC"]), ref["ZeroShot_OOF_AUC"]))
                    beklenen.append(("zero-shot test AUC", float(s["Test_AUC"]), ref["ZeroShot_Test_AUC"]))
                if s["Yontem"] == "VBM_GM_Artik_SVM_Dogrudan":
                    beklenen.append(("dogrudan OOF AUC", float(s["OOF_AUC"]), ref["Dogrudan_OOF_AUC"]))
                    beklenen.append(("dogrudan test AUC", float(s["Test_AUC"]), ref["Dogrudan_Test_AUC"]))
    if not beklenen:
        return ["- Deney 8 tablolari bulunamadi; yeniden uretim denetlenemedi."]
    for ad, eski, yeni in beklenen:
        durum = "tutuyor" if abs(eski - yeni) <= 1e-3 else "TUTMUYOR"
        notlar.append(f"- {ad}: Deney 8 tablosu {eski:.4f}, bu kosu {yeni:.4f} -> {durum}")
    return notlar


def rapor_yaz(satirlar: list[dict], notlar: list[str], n_scn: int, n_cv: int, n_te: int) -> list[str]:
    kolonlar = list(satirlar[0].keys())
    md = [
        "# Deney 10 — Kovaryat artigi ve gri madde SVM ablasyonu",
        "",
        f"- **Denekler:** sCN/cAD `N={n_scn}` (5-kat CV) | sMCI/pMCI `{n_cv} CV / {n_te} test`",
        "- **Kovaryat acik:** CN'de [sabit, yas, cinsiyet, TIV vekili, uretici] Ridge regresyonu (Deney 8). "
        "**Kapali:** yalniz CN ortalamasi cikarilir.",
        "- Tum kollar ayni denekler, ayni katlar ve ayni tohumla kosuldu; yalniz belirtilen bilesen degisti.",
        "",
        "| " + " | ".join(kolonlar) + " |",
        "| " + " | ".join(["---"] * len(kolonlar)) + " |",
    ]
    md += ["| " + " | ".join(str(s[c]) for c in kolonlar) + " |" for s in satirlar]

    def fark(a: dict, b: dict, sutun: str) -> str:
        return f"{a[sutun] - b[sutun]:+.4f}"

    md += ["", "## Ayristirilmis katkilar (OOF AUC farki; test farklari 40 denekle yorumlanmaz)", ""]
    for sn in SINIFLAYICILAR:
        a, k = _satir_bul(satirlar, "acik", sn), _satir_bul(satirlar, "kapali", sn)
        md.append(
            f"- Kovaryat duzeltmesinin katkisi ({sn}): sCN/cAD {fark(a, k, 'sCN_cAD_OOF_AUC')}, "
            f"zero-shot {fark(a, k, 'ZeroShot_OOF_AUC')}, dogrudan {fark(a, k, 'Dogrudan_OOF_AUC')}"
        )
    for kov in ("acik", "kapali"):
        h, s = _satir_bul(satirlar, kov, "svm+bolge"), _satir_bul(satirlar, kov, "yalniz_svm")
        md.append(
            f"- Bolge harmaninin katkisi (kovaryat {kov}): sCN/cAD {fark(h, s, 'sCN_cAD_OOF_AUC')}, "
            f"zero-shot {fark(h, s, 'ZeroShot_OOF_AUC')}, dogrudan {fark(h, s, 'Dogrudan_OOF_AUC')}"
        )
    md += [
        "",
        "Bu farklarin anlamliligi icin `esli_test.py` ile `tahminler_kovaryat_ablasyon.npz` uzerinde eslenik "
        "test (DeLong) kosulmalidir; tek basina fark kazanc sayilmaz.",
        "",
        "## Yeniden uretim denetimi (kovaryat acik + svm+bolge = Deney 8)",
        "",
        *notlar,
    ]
    return md


def calistir(scn_df: pd.DataFrame, mci_df: pd.DataFrame, t1_cache: Path, gm_cache: Path, tohum: int):
    kol = {}
    for kov_ad, kovaryat in (("acik", True), ("kapali", False)):
        print(f"=== Kovaryat {kov_ad.upper()} kolu kosuyor (5 + 5 kat) ===", flush=True)
        kol[kov_ad] = kol_calistir(scn_df, mci_df, t1_cache, gm_cache, kovaryat, tohum)
    for anahtar in ("scn_y", "y_mci_cv", "y_mci_te"):
        assert np.array_equal(kol["acik"][anahtar], kol["kapali"][anahtar]), f"Kollar arasi {anahtar} hizasiz!"
    return kollari_degerlendir(kol)


# ---------------------------------------------------------------- duman testi (sentetik; cache gerekmez)
def duman_testi(tohum: int = 2026) -> int:
    """
    Sentetik kohortla tum akisi kosar. Sinyal bilerek soyle kurulur: gri madde hem TANIYA hem YASA
    bagli; AD grubu daha yasli. Kovaryat duzeltmesi yas etkisini CN'den ogrenip cikarmalidir.
    Deney 8 modulundeki ram_yukle_gm_v6 gecici olarak sentetik uretecle degistirilir.
    """
    rng = np.random.default_rng(tohum)
    sekil = (2, 8, 9, 8)
    kayit: dict[str, dict] = {}

    def kohort(on_ek: str, n: int, etiketler: tuple[str, str], bolum_fn) -> pd.DataFrame:
        satir = []
        for i in range(n):
            hasta = i % 2
            yas = float(rng.normal(78 if hasta else 72, 5))
            sid = f"{on_ek}{i:04d}"
            vol = rng.normal(0.45, 0.05, size=sekil).astype(np.float32)
            vol[0] -= 0.004 * (yas - 75)            # yas etkisi (tum GM)
            vol[0, :4] -= 0.05 * hasta              # tani etkisi (GM'nin bir bolgesi)
            roi = rng.normal(0.4, 0.05, size=36).astype(np.float32)
            roi[:6] -= 0.04 * hasta
            kayit[sid] = {"vol_ds": vol, "roi36": roi, "tiv_proxy": float(rng.uniform(0.35, 0.42))}
            bolum, kat = bolum_fn(i)
            satir.append({"Subject ID": sid, "label": etiketler[hasta], "bolum": bolum, "val_kat": kat,
                          "Age": yas, "Sex": "M" if i % 3 == 0 else "F", "vendor": ("GE", "SIEMENS", "Philips")[i % 3]})
        return pd.DataFrame(satir)

    scn_df = kohort("A", 140, ("sCN", "cAD"), lambda i: ("cv", (i // 2) % 5))
    mci_df = kohort("M", 150, ("sMCI", "pMCI"), lambda i: ("test", -1) if i >= 130 else ("cv", (i // 2) % 5))

    asil = d8.ram_yukle_gm_v6
    d8.ram_yukle_gm_v6 = lambda t1_cache, gm_cache, sid: kayit[str(sid)]
    try:
        satirlar, tahmin = calistir(scn_df, mci_df, Path("."), Path("."), tohum)
    finally:
        d8.ram_yukle_gm_v6 = asil

    assert len(satirlar) == 6, "2 kovaryat x 3 siniflayici = 6 satir bekleniyordu"
    for s in satirlar:
        for anahtar, deger in s.items():
            if anahtar.endswith("_AUC"):
                assert 0.0 <= deger <= 1.0, f"{anahtar} aralik disi: {deger}"
    acik, kapali = _satir_bul(satirlar, "acik", "yalniz_svm"), _satir_bul(satirlar, "kapali", "yalniz_svm")
    assert acik["sCN_cAD_OOF_AUC"] > 0.7, "sentetik tani sinyali ogrenilemedi"
    assert any(acik[k] != kapali[k] for k in acik if k.endswith("_AUC")), "kovaryat anahtari hicbir metrigi degistirmedi"
    assert len(tahmin["acik__svm_bolge__scn"]) == len(tahmin["y_scn"]) == 140
    assert len(tahmin["kapali__yalniz_svm__dr_cv"]) == len(tahmin["y_mci_cv"]) == 130
    assert len(tahmin["acik__yalniz_bolge__zs_te"]) == len(tahmin["y_mci_te"]) == 20
    print("\n".join(rapor_yaz(satirlar, ["- (duman testi: Deney 8 karsilastirmasi yapilmaz)"], 140, 130, 20)))
    print("\n[OK] duman testi gecti: 6 kol, hizali tahminler, kovaryat anahtari etkili.")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description="Deney 10: kovaryat artigi + gri madde SVM ablasyonu (CPU, egitim yok)")
    p.add_argument("--duman_testi", action="store_true", help="Sentetik veriyle tum akisi sinar (cache gerekmez)")
    p.add_argument("--t1_cache", default=str(d8.VARSAYILAN_T1_CACHE))
    p.add_argument("--gm_cache", default=str(d8.VARSAYILAN_GM_CACHE))
    p.add_argument("--cikti", default=str(VARSAYILAN_CIKTI))
    p.add_argument("--tohum", type=int, default=2026)
    a = p.parse_args()

    if a.duman_testi:
        return duman_testi(a.tohum)

    t1_cache, gm_cache, cikti = Path(a.t1_cache), Path(a.gm_cache), Path(a.cikti)
    hedefler = [cikti / "kovaryat_ablasyon.csv", cikti / "KOVARYAT_ABLASYON.md", cikti / "tahminler_kovaryat_ablasyon.npz"]
    var_olan = [h for h in hedefler if h.exists()]
    if var_olan:
        print("HATA: su dosyalar zaten var, uzerine yazilmadi: " + ", ".join(h.name for h in var_olan), file=sys.stderr)
        return 2
    scn_df = pd.read_csv(t1_cache / "bolme_scn_cad_5kat.csv", encoding="utf-8")
    mci_df = pd.read_csv(t1_cache / "bolme_smci_pmci_5kat.csv", encoding="utf-8")

    satirlar, tahmin = calistir(scn_df, mci_df, t1_cache, gm_cache, a.tohum)
    notlar = yeniden_uretim_denetle(satirlar)
    md = rapor_yaz(satirlar, notlar, len(tahmin["y_scn"]), len(tahmin["y_mci_cv"]), len(tahmin["y_mci_te"]))

    cikti.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(satirlar).to_csv(hedefler[0], index=False, encoding="utf-8")
    hedefler[1].write_text("\n".join(md) + "\n", encoding="utf-8")
    np.savez_compressed(hedefler[2], **tahmin)
    print("\n".join(md))
    print(f"\n[OK] yazildi: {cikti}")
    if any("TUTMUYOR" in n for n in notlar):
        print("UYARI: Deney 8 degerleri yeniden uretilemedi; ablasyon farklarini raporlamadan once nedenini bulun.", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
