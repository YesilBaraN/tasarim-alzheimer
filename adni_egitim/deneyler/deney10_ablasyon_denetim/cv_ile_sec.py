# -*- coding: utf-8 -*-
r"""
cv_ile_sec.py — Deney 10 / Adim 1: baslik sonucunu TEST yerine CAPRAZ DOGRULAMA ile secmek.

Neden: Deney 5-9 betikleri "en iyi yontem" satirini test metrigine gore siraliyor
(ornek: `sort_values(["Test_AUC", ...])`). Ayni 40 / 90 deneklik test kumesinde
10-20 yontem arasindan en yuksek test skorunu secmek iyimser bir baslik sayisi uretir
ve PROTOKOL K2 ("kilitli test bir kez acilir, secim yalniz CV katlarinda") ile celisir.

Bu betik yeni egitim YAPMAZ. Yalnizca `adni_egitim/cikti/deney*/karsilastirma_tablosu_*.csv`
dosyalarini okur ve her tablo icin iki satiri yan yana verir:
  - testle secilen  : betiklerin bugun yaptigi secim (test metrigi en yuksek satir)
  - CV ile secilen  : OOF metrigi en yuksek satir ve o satirin test skoru

OOF'u guvenilmez ya da dongusel olan satirlar CV seciminden cikarilir ve isaretlenir:
  - HIZASIZ  : Deney 6 "Harman" satirlari (zero-shot ve transfer OOF dizileri farkli sirada
               toplanmis; bkz. harman_duzelt.py)
  - DONGUSEL : 3 sinifli tablolarda K3 / Tam_Multimodal satirlari (MMSE ve CDR-SB, ADNI'de
               tani olcutunun parcasi)

Bagimlilik: yalniz Python standart kutuphanesi (csv). Veri, GPU, internet gerekmez.

Kullanim:
  python adni_egitim\deneyler\deney10_ablasyon_denetim\cv_ile_sec.py
  python adni_egitim\deneyler\deney10_ablasyon_denetim\cv_ile_sec.py --md adni_egitim\cikti\deney10_ablasyon_denetim\BASLIK_SECIMI.md
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

for _akis in (sys.stdout, sys.stderr):
    try:
        _akis.reconfigure(errors="replace")
    except Exception:
        pass

KOK = Path(__file__).resolve().parents[3]
VARSAYILAN_CIKTI_KOK = KOK / "adni_egitim" / "cikti"

# (OOF metrigi, test metrigi) ciftleri; ilk uyan kullanilir.
METRIK_CIFTLERI = [("OOF_BF1", "Test_F1"), ("OOF_AUC", "Test_AUC")]


def _sayi(deger: str) -> float:
    try:
        return float(deger)
    except (TypeError, ValueError):
        return float("nan")


def satir_isaretleri(tablo_adi: str, yontem: str, uc_sinif: bool) -> list[str]:
    """Bir satirin OOF'unu secimde kullanilmaz kilan nedenleri dondurur (bos liste = temiz)."""
    isaretler = []
    if "deney6" in tablo_adi and "harman" in yontem.lower():
        isaretler.append("HIZASIZ")
    if uc_sinif and ("K3" in yontem or "Tam_Multimodal" in yontem):
        isaretler.append("DONGUSEL")
    return isaretler


def tablo_oku(yol: Path) -> tuple[list[dict], str, str] | None:
    """CSV'yi okur; (satirlar, oof_metrik, test_metrik) dondurur. Test sutunu yoksa None."""
    with open(yol, encoding="utf-8", newline="") as f:
        satirlar = list(csv.DictReader(f))
    if not satirlar:
        return None
    sutunlar = set(satirlar[0].keys())
    for oof_m, test_m in METRIK_CIFTLERI:
        if oof_m in sutunlar and test_m in sutunlar:
            return satirlar, oof_m, test_m
    return None  # yalniz CV iceren tablo (ornegin sCN/cAD): secim sorunu yok


def sec(satirlar: list[dict], tablo_adi: str, oof_m: str, test_m: str) -> dict:
    uc_sinif = oof_m == "OOF_BF1"
    zengin = []
    for s in satirlar:
        zengin.append(
            {
                "yontem": s["Yontem"],
                "oof": _sayi(s[oof_m]),
                "test": _sayi(s[test_m]),
                "isaret": satir_isaretleri(tablo_adi, s["Yontem"], uc_sinif),
            }
        )
    # Bugunku uygulama: test metrigi en yuksek satir (esitlikte OOF). Betikler 3 sinifta
    # basligi zaten K2 adaylariyla sinirliyor; bu yuzden DONGUSEL satirlar iki secimden de cikar.
    # HIZASIZ satirlar ise bugunku secimde yer aliyor (hata bu), o yuzden burada kalir.
    adaylar = [r for r in zengin if "DONGUSEL" not in r["isaret"]]
    testle = max(adaylar, key=lambda r: (r["test"], r["oof"]))
    # Onerilen: OOF metrigi en yuksek TEMIZ satir (esitlikte ilk gelen; teste bakilmaz).
    temiz = [r for r in zengin if not r["isaret"]]
    cv_ile = max(temiz, key=lambda r: r["oof"]) if temiz else None
    return {"testle": testle, "cv_ile": cv_ile, "n_satir": len(zengin), "n_elenen": len(zengin) - len(temiz)}


def _fmt(v: float) -> str:
    return "-" if v != v else f"{v:.4f}"


def rapor_uret(cikti_kok: Path) -> tuple[list[str], int]:
    satirlar_md = [
        "# Baslik sonucunun secimi: test ile mi, capraz dogrulama ile mi?",
        "",
        "Uretildi: `adni_egitim/deneyler/deney10_ablasyon_denetim/cv_ile_sec.py` (yeni egitim yok; yalniz mevcut tablolar).",
        "",
        "| Tablo | Metrik (OOF / test) | Testle secilen | OOF | Test | CV ile secilen | OOF | Test | Test farki |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    n_tablo = 0
    for yol in sorted(cikti_kok.glob("deney*/karsilastirma_tablosu_*.csv")):
        okunan = tablo_oku(yol)
        if okunan is None:
            continue
        tablo, oof_m, test_m = okunan
        ad = yol.stem.replace("karsilastirma_tablosu_", "")
        r = sec(tablo, yol.as_posix(), oof_m, test_m)
        t, c = r["testle"], r["cv_ile"]
        t_ad = t["yontem"] + (" [" + ",".join(t["isaret"]) + "]" if t["isaret"] else "")
        if c is None:
            c_ad, c_oof, c_test, fark = "(temiz satir yok)", "-", "-", "-"
        else:
            c_ad, c_oof, c_test = c["yontem"], _fmt(c["oof"]), _fmt(c["test"])
            fark = f"{c['test'] - t['test']:+.4f}"
        satirlar_md.append(
            f"| {ad} | {oof_m} / {test_m} | {t_ad} | {_fmt(t['oof'])} | {_fmt(t['test'])} | {c_ad} | {c_oof} | {c_test} | {fark} |"
        )
        n_tablo += 1
    satirlar_md += [
        "",
        "Okuma: \"Test farki\" = CV ile secilen satirin test skoru - testle secilen satirin test skoru.",
        "Negatif deger, bugunku baslik sayisinin o kadar iyimser oldugunu gosterir.",
        "[HIZASIZ] = Deney 6 harman satiri (OOF'u hizasiz dizilerden hesaplanmis); [DONGUSEL] = tani olcutuyle ortusen degiskenler.",
    ]
    return satirlar_md, n_tablo


def main() -> int:
    p = argparse.ArgumentParser(description="Baslik sonucunu capraz dogrulama ile yeniden secer (egitim yok).")
    p.add_argument("--cikti_kok", type=Path, default=VARSAYILAN_CIKTI_KOK, help="adni_egitim/cikti klasoru")
    p.add_argument("--md", type=Path, default=None, help="Tabloyu bu Markdown dosyasina da yaz")
    a = p.parse_args()

    md, n_tablo = rapor_uret(a.cikti_kok)
    if n_tablo == 0:
        print(f"HATA: {a.cikti_kok} altinda test sutunu olan karsilastirma tablosu bulunamadi.", file=sys.stderr)
        return 1
    print("\n".join(md))
    if a.md is not None:
        a.md.parent.mkdir(parents=True, exist_ok=True)
        if a.md.exists():
            print(f"HATA: {a.md} zaten var; uzerine yazilmadi (once yeniden adlandirin).", file=sys.stderr)
            return 2
        a.md.write_text("\n".join(md) + "\n", encoding="utf-8")
        print(f"\n[OK] yazildi: {a.md}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
