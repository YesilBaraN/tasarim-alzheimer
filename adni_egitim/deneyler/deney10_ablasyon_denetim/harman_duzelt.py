# -*- coding: utf-8 -*-
r"""
harman_duzelt.py — Deney 10 / Adim 2: Deney 6 "Transfer+ZeroShot Harman" satirlarini
YENIDEN EGITIM YAPMADAN, kayitli tahminlerden dogru hizalamayla yeniden hesaplar.

Hata: `egit_v5_longitudinal.py` harmani soyle kuruyordu:
    harman_oof_p = 0.65 * tr_oof_p + 0.35 * zs_cv_p
`tr_oof_p` katlar sirasiyla (kat 0, 1, ... 4) birlestirilir; `zs_cv_p` ise CV tablosunun
satir sirasindadir. Bolme tablosu katlara gore sirali yazilmadigi icin iki dizi FARKLI
deneklerin skorlarini ayni indekste tutar. Sonuc: Harman satirlarinin OOF AUC / BAcc degeri
ve OOF'tan secilen karar esigi yanlis; test AUC'si dogru (test dizileri hizali), ama test
BAcc / F1 yanlis esikle hesaplanmis.

Bu betik her omurga ve 3-omurga super harmani icin ESKI (hizasiz) ve YENI (hizali) degerleri
yan yana verir. ESKI degerlerin depodaki tabloyla tutmasi, hesabin betikle ayni oldugunu
dogrular (tutmuyorsa betik uyarir).

Bagimlilik: numpy + standart kutuphane. sklearn / torch / GPU gerekmez.
Cikti denek kimligi icermez (ADNI DUA).

Kullanim (kendi bilgisayarinizda; <cache> = Deney 6'da kullanilan onbellek klasoru):
  python adni_egitim\deneyler\deney10_ablasyon_denetim\harman_duzelt.py --kendini_sina
  python adni_egitim\deneyler\deney10_ablasyon_denetim\harman_duzelt.py ^
      --bolme <cache>\bolme_smci_pmci_5kat.csv ^
      --md adni_egitim\cikti\deney10_ablasyon_denetim\HARMAN_DUZELTME.md
"""
from __future__ import annotations

import argparse
import csv
import sys
import tempfile
from pathlib import Path

import numpy as np

for _akis in (sys.stdout, sys.stderr):
    try:
        _akis.reconfigure(errors="replace")
    except Exception:
        pass

KOK = Path(__file__).resolve().parents[3]
DENEY6_CIKTI = KOK / "adni_egitim" / "cikti" / "deney6_smci_pmci_mni_v4"
ETIKET = {"sMCI": 0, "pMCI": 1}
W_TR, W_ZS = 0.65, 0.35  # egit_v5_longitudinal.py ile ayni sabit agirliklar


# ---------------------------------------------------------------- metrikler (sklearn'siz)
def auc_hesapla(y: np.ndarray, p: np.ndarray) -> float:
    """ROC-AUC, Mann-Whitney sira toplamiyla; esit skorlarda ortalama sira (sklearn ile ayni)."""
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=np.float64)
    n1 = int(y.sum())
    n0 = int(len(y) - n1)
    if n1 == 0 or n0 == 0:
        return float("nan")
    sira = np.empty(len(p), dtype=np.float64)
    sira[np.argsort(p, kind="mergesort")] = np.arange(1, len(p) + 1)
    _, ters, adet = np.unique(p, return_inverse=True, return_counts=True)
    sira = (np.bincount(ters, weights=sira) / adet)[ters]
    return float((sira[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def ikili_metrik(y: np.ndarray, p: np.ndarray, esik: float) -> dict:
    """egit_v5_longitudinal.ikili_metrik_hesapla ile ayni tanimlar (bacc, makro F1, sens, spec)."""
    y = np.asarray(y, dtype=int)
    t = (np.asarray(p, dtype=np.float64) >= esik).astype(int)
    tp = int(((y == 1) & (t == 1)).sum())
    tn = int(((y == 0) & (t == 0)).sum())
    fp = int(((y == 0) & (t == 1)).sum())
    fn = int(((y == 1) & (t == 0)).sum())
    sens = tp / max(tp + fn, 1)
    spec = tn / max(tn + fp, 1)
    f1_poz = (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
    f1_neg = (2 * tn / (2 * tn + fn + fp)) if (2 * tn + fn + fp) > 0 else 0.0
    return {
        "auc": auc_hesapla(y, p),
        "bacc": (sens + spec) / 2.0,
        "f1": (f1_poz + f1_neg) / 2.0,
        "sens": sens,
        "spec": spec,
        "esik": float(esik),
    }


def esik_bul(y: np.ndarray, p: np.ndarray) -> float:
    """egit_v5_longitudinal.val_esik_bul ile ayni: 0.25-0.75 izgarasinda BAcc + 0.25*F1 en buyuk."""
    en_iyi_e, en_iyi_skor = 0.5, -1e9
    for e in np.linspace(0.25, 0.75, 51):
        m = ikili_metrik(y, p, float(e))
        skor = m["bacc"] + 0.25 * m["f1"]
        if skor > en_iyi_skor + 1e-6:
            en_iyi_skor, en_iyi_e = skor, float(e)
    return en_iyi_e


# ---------------------------------------------------------------- hizalama
def bolme_oku(yol: Path) -> tuple[np.ndarray, np.ndarray]:
    """Bolme CSV'sinden CV satirlarinin (tablo sirasinda) etiketini ve kat numarasini dondurur."""
    etiketler, katlar = [], []
    with open(yol, encoding="utf-8", newline="") as f:
        for s in csv.DictReader(f):
            if s["bolum"] != "cv":
                continue
            etiketler.append(ETIKET[s["label"]])
            katlar.append(int(float(s["val_kat"])))
    return np.array(etiketler, dtype=int), np.array(katlar, dtype=int)


def kat_sirasi_bul(katlar: np.ndarray) -> np.ndarray:
    """Tablo sirasindaki bir diziyi kat sirasina (kat 0..4, kat icinde tablo sirasi) ceviren indeks."""
    return np.concatenate([np.flatnonzero(katlar == k) for k in range(5)])


def harman_hesapla(tr_oof_y, tr_oof_p, zs_cv_p_kullan, test_y, te_harman_p) -> tuple[dict, dict]:
    oof_p = W_TR * np.asarray(tr_oof_p) + W_ZS * np.asarray(zs_cv_p_kullan)
    esik = esik_bul(tr_oof_y, oof_p)
    return ikili_metrik(tr_oof_y, oof_p, esik), ikili_metrik(test_y, te_harman_p, esik)


def omurga_yukle(npz_yol: Path, y_tablo: np.ndarray, kat_sirasi: np.ndarray) -> dict:
    d = np.load(npz_yol)
    eksik = [k for k in ("test_y", "zs_cv_p", "zs_te_p", "tr_oof_y", "tr_oof_p", "tr_te_p") if k not in d]
    if eksik:
        raise SystemExit(f"HATA: {npz_yol.name} icinde eksik anahtar: {eksik}")
    if len(d["zs_cv_p"]) != len(y_tablo) or len(d["tr_oof_p"]) != len(y_tablo):
        raise SystemExit(f"HATA: {npz_yol.name} CV uzunlugu bolme tablosuyla uyusmuyor.")
    if not np.array_equal(d["tr_oof_y"].astype(int), y_tablo[kat_sirasi]):
        raise SystemExit(
            f"HATA: {npz_yol.name}: transfer OOF etiketleri kat sirasina dizilmis tabloyla uyusmuyor. "
            "Yanlis bolme dosyasi verilmis olabilir; duzeltme uygulanmadi."
        )
    return {k: np.asarray(d[k]) for k in d.files}


def degerlendir(kayitlar: Path, bolme: Path) -> list[dict]:
    y_tablo, katlar = bolme_oku(bolme)
    kat_sirasi = kat_sirasi_bul(katlar)
    zaten_sirali = bool(np.array_equal(kat_sirasi, np.arange(len(katlar))))
    satirlar, havuz = [], {}
    for npz_yol in sorted(kayitlar.glob("*_deney6_tahminler.npz")):
        ad = npz_yol.name.replace("_deney6_tahminler.npz", "")
        d = omurga_yukle(npz_yol, y_tablo, kat_sirasi)
        te_h = d["harman_te_p"] if "harman_te_p" in d else W_TR * d["tr_te_p"] + W_ZS * d["zs_te_p"]
        eski_oof, eski_te = harman_hesapla(d["tr_oof_y"], d["tr_oof_p"], d["zs_cv_p"], d["test_y"], te_h)
        yeni_oof, yeni_te = harman_hesapla(d["tr_oof_y"], d["tr_oof_p"], d["zs_cv_p"][kat_sirasi], d["test_y"], te_h)
        satirlar.append({"yontem": f"{ad} (Transfer+ZeroShot Harman)", "eski_oof": eski_oof, "eski_te": eski_te,
                         "yeni_oof": yeni_oof, "yeni_te": yeni_te})
        havuz[ad] = d
    if len(havuz) >= 2:
        adlar = list(havuz.keys())
        w = np.array([max(auc_hesapla(havuz[a]["tr_oof_y"], havuz[a]["tr_oof_p"]), 0.5) for a in adlar])
        w = w / w.sum()
        tr_oof_y = havuz[adlar[0]]["tr_oof_y"]
        test_y = havuz[adlar[0]]["test_y"]
        oof_tr = sum(wi * havuz[a]["tr_oof_p"] for wi, a in zip(w, adlar))
        te_tr = sum(wi * havuz[a]["tr_te_p"] for wi, a in zip(w, adlar))
        oof_zs = np.mean([havuz[a]["zs_cv_p"] for a in adlar], axis=0)
        te_zs = np.mean([havuz[a]["zs_te_p"] for a in adlar], axis=0)
        te_h = W_TR * te_tr + W_ZS * te_zs
        eski_oof, eski_te = harman_hesapla(tr_oof_y, oof_tr, oof_zs, test_y, te_h)
        yeni_oof, yeni_te = harman_hesapla(tr_oof_y, oof_tr, oof_zs[kat_sirasi], test_y, te_h)
        satirlar.append({"yontem": "uc_omurga_transfer_zeroshot_harman", "eski_oof": eski_oof, "eski_te": eski_te,
                         "yeni_oof": yeni_oof, "yeni_te": yeni_te})
    for s in satirlar:
        s["zaten_sirali"] = zaten_sirali
    return satirlar


def tabloyla_karsilastir(satirlar: list[dict], tablo: Path) -> list[str]:
    """ESKI degerler depodaki CSV ile tutuyor mu? (Tutuyorsa hesap betikle ayni demektir.)"""
    if not tablo.exists():
        return [f"(Karsilastirma atlandi: {tablo} bulunamadi.)"]
    with open(tablo, encoding="utf-8", newline="") as f:
        csv_satir = {s["Yontem"]: s for s in csv.DictReader(f)}
    notlar = []
    for s in satirlar:
        c = csv_satir.get(s["yontem"])
        if c is None:
            notlar.append(f"- `{s['yontem']}`: depodaki tabloda yok.")
            continue
        farklar = {
            "OOF_AUC": abs(float(c["OOF_AUC"]) - s["eski_oof"]["auc"]),
            "OOF_BAcc": abs(float(c["OOF_BAcc"]) - s["eski_oof"]["bacc"]),
            "Test_AUC": abs(float(c["Test_AUC"]) - s["eski_te"]["auc"]),
            "Test_BAcc": abs(float(c["Test_BAcc"]) - s["eski_te"]["bacc"]),
        }
        tutmayan = [k for k, v in farklar.items() if v > 6e-4]
        durum = "tutuyor" if not tutmayan else "TUTMUYOR (" + ", ".join(tutmayan) + ")"
        notlar.append(f"- `{s['yontem']}`: eski hesap depodaki tabloyla {durum}.")
    return notlar


def rapor(satirlar: list[dict], notlar: list[str]) -> list[str]:
    md = [
        "# Deney 6 harman satirlari: hizasiz (eski) ve hizali (yeni) hesap",
        "",
        "Uretildi: `adni_egitim/deneyler/deney10_ablasyon_denetim/harman_duzelt.py` (yeni egitim yok; kayitli tahminler).",
        "",
        "| Yontem | OOF AUC eski | OOF AUC yeni | OOF BAcc eski | OOF BAcc yeni | Esik eski | Esik yeni | Test AUC | Test BAcc eski | Test BAcc yeni | Test F1 eski | Test F1 yeni |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for s in satirlar:
        eo, yo, et, yt = s["eski_oof"], s["yeni_oof"], s["eski_te"], s["yeni_te"]
        md.append(
            f"| {s['yontem']} | {eo['auc']:.4f} | {yo['auc']:.4f} | {eo['bacc']:.4f} | {yo['bacc']:.4f} | "
            f"{eo['esik']:.2f} | {yo['esik']:.2f} | {yt['auc']:.4f} | {et['bacc']:.4f} | {yt['bacc']:.4f} | "
            f"{et['f1']:.4f} | {yt['f1']:.4f} |"
        )
    md += ["", "Test AUC esikten bagimsizdir; hizalama onu degistirmez.", ""]
    if satirlar and satirlar[0]["zaten_sirali"]:
        md.append("UYARI: bolme tablosu zaten kat sirasinda; eski ve yeni hesap ayni cikar (hata bu dosyada etkisiz).")
    md += ["Depodaki tabloyla karsilastirma (eski hesap):", *notlar]
    return md


# ---------------------------------------------------------------- kendini sinama
def kendini_sina() -> int:
    rng = np.random.default_rng(2026)

    # 1) AUC: kaba kuvvet cift sayimiyla ayni mi (esit skorlar dahil)?
    y = rng.integers(0, 2, size=60)
    p = np.round(rng.random(60), 1)  # bilerek cok sayida esit skor
    poz, neg = p[y == 1], p[y == 0]
    kaba = float(((poz[:, None] > neg[None, :]).sum() + 0.5 * (poz[:, None] == neg[None, :]).sum()) / (len(poz) * len(neg)))
    assert abs(auc_hesapla(y, p) - kaba) < 1e-12, "AUC kaba kuvvetle uyusmuyor"

    # 2) Metrikler: elle hesaplanan kucuk ornek
    m = ikili_metrik(np.array([0, 0, 0, 1, 1, 1]), np.array([0.1, 0.6, 0.2, 0.7, 0.4, 0.9]), 0.5)
    assert abs(m["sens"] - 2 / 3) < 1e-12 and abs(m["spec"] - 2 / 3) < 1e-12 and abs(m["bacc"] - 2 / 3) < 1e-12
    assert abs(m["f1"] - 2 / 3) < 1e-12, "makro F1 beklenen degerde degil"

    # 3) Hizalama: karisik kat sirali sentetik bolme + kayitli tahminler
    n_cv, n_te = 240, 40
    katlar = rng.integers(0, 5, size=n_cv)          # katlara gore SIRALI DEGIL
    y_tablo = rng.integers(0, 2, size=n_cv)
    gizli = y_tablo + rng.normal(0, 1.2, size=n_cv)  # her denegin gercek sinyali
    kat_sirasi = kat_sirasi_bul(katlar)
    assert not np.array_equal(kat_sirasi, np.arange(n_cv))
    sig = lambda v: 1.0 / (1.0 + np.exp(-v))
    zs_tablo = sig(gizli + rng.normal(0, 0.8, size=n_cv))                 # tablo sirasinda
    tr_kat = sig(gizli[kat_sirasi] + rng.normal(0, 0.8, size=n_cv))       # kat sirasinda
    test_y = np.array([0] * 20 + [1] * 20)
    te_gizli = test_y + rng.normal(0, 1.2, size=n_te)
    with tempfile.TemporaryDirectory() as gecici:
        g = Path(gecici)
        with open(g / "bolme.csv", "w", encoding="utf-8", newline="") as f:
            yaz = csv.writer(f)
            yaz.writerow(["Subject ID", "label", "bolum", "val_kat"])
            for i in range(n_cv):
                yaz.writerow([f"S{i:04d}", "pMCI" if y_tablo[i] else "sMCI", "cv", int(katlar[i])])
            for i in range(n_te):
                yaz.writerow([f"T{i:04d}", "pMCI" if test_y[i] else "sMCI", "test", -1])
        (g / "kayitlar").mkdir()
        for ad in ("omurga_a", "omurga_b"):
            np.savez_compressed(
                g / "kayitlar" / f"{ad}_deney6_tahminler.npz",
                test_y=test_y, zs_cv_p=zs_tablo, zs_te_p=sig(te_gizli + rng.normal(0, 0.8, size=n_te)),
                tr_oof_y=y_tablo[kat_sirasi], tr_oof_p=tr_kat, tr_te_p=sig(te_gizli + rng.normal(0, 0.8, size=n_te)),
            )
        satirlar = degerlendir(g / "kayitlar", g / "bolme.csv")
    assert len(satirlar) == 3, "iki omurga + super harman bekleniyordu"
    for s in satirlar:
        # Dogru hizalamada harman, tek basina transferden kotu olmamali; hizasiz toplamada sinyal seyrelir.
        assert s["yeni_oof"]["auc"] > s["eski_oof"]["auc"] + 0.01, "hizali harman hizasizdan belirgin iyi olmali"
        assert abs(s["yeni_te"]["auc"] - s["eski_te"]["auc"]) < 1e-12, "test AUC hizalamadan etkilenmemeli"
    # Bagimsiz yoldan dogrulama: her seyi tablo sirasina cevirip harmani orada hesapla
    ters = np.empty(n_cv, dtype=int)
    ters[kat_sirasi] = np.arange(n_cv)
    beklenen = auc_hesapla(y_tablo, W_TR * tr_kat[ters] + W_ZS * zs_tablo)
    assert abs(satirlar[0]["yeni_oof"]["auc"] - beklenen) < 1e-12, "hizali harman bagimsiz hesapla uyusmuyor"
    print("[OK] kendini sinama: AUC, metrikler, hizalama ve bagimsiz dogrulama gecti "
          f"(sentetik: hizasiz OOF AUC {satirlar[0]['eski_oof']['auc']:.3f} -> hizali {satirlar[0]['yeni_oof']['auc']:.3f}).")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description="Deney 6 harman satirlarini dogru hizalamayla yeniden hesaplar (egitim yok).")
    p.add_argument("--kayitlar", type=Path, default=DENEY6_CIKTI / "kayitlar", help="*_deney6_tahminler.npz klasoru")
    p.add_argument("--bolme", type=Path, default=None, help="bolme_smci_pmci_5kat.csv (Deney 6'da kullanilan)")
    p.add_argument("--tablo", type=Path, default=DENEY6_CIKTI / "karsilastirma_tablosu_deney6_smci_pmci.csv")
    p.add_argument("--md", type=Path, default=None, help="Raporu bu Markdown dosyasina da yaz (var olanin uzerine yazmaz)")
    p.add_argument("--kendini_sina", action="store_true", help="Sentetik veriyle hesaplari sinar; gercek veri gerekmez")
    a = p.parse_args()

    if a.kendini_sina:
        return kendini_sina()
    if a.bolme is None or not a.bolme.exists():
        print("HATA: --bolme ile Deney 6'da kullanilan bolme_smci_pmci_5kat.csv dosyasini verin.", file=sys.stderr)
        return 1
    if not list(a.kayitlar.glob("*_deney6_tahminler.npz")):
        print(f"HATA: {a.kayitlar} altinda *_deney6_tahminler.npz bulunamadi.", file=sys.stderr)
        return 1
    satirlar = degerlendir(a.kayitlar, a.bolme)
    md = rapor(satirlar, tabloyla_karsilastir(satirlar, a.tablo))
    print("\n".join(md))
    if a.md is not None:
        a.md.parent.mkdir(parents=True, exist_ok=True)
        if a.md.exists():
            print(f"HATA: {a.md} zaten var; uzerine yazilmadi.", file=sys.stderr)
            return 2
        a.md.write_text("\n".join(md) + "\n", encoding="utf-8")
        print(f"\n[OK] yazildi: {a.md}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
