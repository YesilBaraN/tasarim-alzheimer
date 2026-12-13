# -*- coding: utf-8 -*-
r"""
esli_test.py — Deney 10 / Adim 5: iki yontemin farki gercek mi, gurultu mu?

Ayni denekler uzerindeki iki tahmin dizisini ESLI olarak karsilastirir:
  - ikili gorev  : AUC farki icin DeLong testi (DeLong vd. 1988; hizli algoritma Sun & Xu 2014)
                   + tabakali bootstrap %95 guven araligi
  - 3 sinif      : makro-F1 ve makro OvR-AUC farki icin tabakali bootstrap %95 guven araligi

Neden esli: iki model ayni deneklerde degerlendirildiginde hatalari iliskilidir; bagimsiz varsayan
bir karsilastirma gereksiz genis aralik verir. 242 denekte tek bir AUC'nin belirsizligi +-0,07,
40 denekte +-0,17 oldugu icin tablodaki cogu fark bu test olmadan yorumlanamaz.

Bagimlilik: numpy + standart kutuphane. Cikti denek kimligi icermez.

Kullanim:
  python adni_egitim\deneyler\deney10_ablasyon_denetim\esli_test.py --kendini_sina
  python ...\esli_test.py --hazir kovaryat            # kovaryat_ablasyon.py ciktisi uzerinde
  python ...\esli_test.py --hazir katman              # katman_ablasyon.py ciktisi uzerinde
  python ...\esli_test.py --hazir deney6 --bolme <cache>\bolme_smci_pmci_5kat.csv
  python ...\esli_test.py --npz dosya.npz --y y_mci_cv --a anahtar_A --b anahtar_B
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np

for _akis in (sys.stdout, sys.stderr):
    try:
        _akis.reconfigure(errors="replace")
    except Exception:
        pass

KOK = Path(__file__).resolve().parents[3]
DENEY10_CIKTI = KOK / "adni_egitim" / "cikti" / "deney10_ablasyon_denetim"
DENEY6_KAYIT = KOK / "adni_egitim" / "cikti" / "deney6_smci_pmci_mni_v4" / "kayitlar"


# ---------------------------------------------------------------- temel istatistik
def _orta_sira(x: np.ndarray) -> np.ndarray:
    """Esit degerlerde ortalama sira (midrank), 1'den baslar."""
    x = np.asarray(x, dtype=np.float64)
    sira = np.empty(len(x), dtype=np.float64)
    sira[np.argsort(x, kind="mergesort")] = np.arange(1, len(x) + 1)
    _, ters, adet = np.unique(x, return_inverse=True, return_counts=True)
    return (np.bincount(ters, weights=sira) / adet)[ters]


def auc_hesapla(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, dtype=int)
    n1, n0 = int(y.sum()), int(len(y) - y.sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((_orta_sira(p)[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def delong(y: np.ndarray, p_a: np.ndarray, p_b: np.ndarray) -> dict:
    """
    Iki iliskili ROC-AUC'nin farki icin DeLong testi. y: 0/1; p_a, p_b: ayni deneklerin skorlari.
    Dondurur: auc_a, auc_b, fark, se_fark, z, p (iki yonlu), se_a, se_b.
    """
    y = np.asarray(y, dtype=int)
    poz, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    m, n = len(poz), len(neg)
    if m < 2 or n < 2:
        raise ValueError("DeLong icin her siniftan en az 2 denek gerekir")
    aucs, v01, v10 = [], [], []
    for p in (np.asarray(p_a, dtype=np.float64), np.asarray(p_b, dtype=np.float64)):
        x, yy = p[poz], p[neg]
        tx, ty, tz = _orta_sira(x), _orta_sira(yy), _orta_sira(np.concatenate([x, yy]))
        aucs.append(tz[:m].sum() / (m * n) - (m + 1.0) / (2.0 * n))
        v01.append((tz[:m] - tx) / n)          # her pozitif denegin yerlestirme degeri
        v10.append(1.0 - (tz[m:] - ty) / m)    # her negatif denegin yerlestirme degeri
    s = np.cov(np.vstack(v01)) / m + np.cov(np.vstack(v10)) / n   # 2x2 kovaryans
    fark = aucs[0] - aucs[1]
    var_fark = float(s[0, 0] + s[1, 1] - 2.0 * s[0, 1])
    if var_fark <= 1e-18:
        z, p_deger = 0.0, 1.0   # iki dizi siralama olarak ozdes: fark tanimsiz degil, sifir
    else:
        z = fark / math.sqrt(var_fark)
        p_deger = math.erfc(abs(z) / math.sqrt(2.0))
    return {"auc_a": float(aucs[0]), "auc_b": float(aucs[1]), "fark": float(fark),
            "se_fark": math.sqrt(max(var_fark, 0.0)), "z": float(z), "p": float(p_deger),
            "se_a": math.sqrt(max(float(s[0, 0]), 0.0)), "se_b": math.sqrt(max(float(s[1, 1]), 0.0))}


def _tabakali_indeks(y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Her siniftan kendi buyuklugu kadar, yerine koyarak ornekler (sinif oranlari korunur)."""
    return np.concatenate([rng.choice(np.flatnonzero(y == s), size=int((y == s).sum()), replace=True) for s in np.unique(y)])


def bootstrap_fark(y: np.ndarray, p_a: np.ndarray, p_b: np.ndarray, metrik, n_tekrar: int = 2000, tohum: int = 2026) -> dict:
    """metrik(y, p) -> sayi. Ayni yeniden ornekleme iki yonteme birlikte uygulanir (esli)."""
    y = np.asarray(y, dtype=int)
    rng = np.random.default_rng(tohum)
    farklar = np.empty(n_tekrar, dtype=np.float64)
    for i in range(n_tekrar):
        idx = _tabakali_indeks(y, rng)
        farklar[i] = metrik(y[idx], p_a[idx]) - metrik(y[idx], p_b[idx])
    alt, ust = np.percentile(farklar, [2.5, 97.5])
    return {"a": float(metrik(y, p_a)), "b": float(metrik(y, p_b)), "fark": float(metrik(y, p_a) - metrik(y, p_b)),
            "alt": float(alt), "ust": float(ust), "se": float(farklar.std(ddof=1))}


def makro_f1(y: np.ndarray, p: np.ndarray) -> float:
    """Cok sinifli olasilik matrisinden argmax ile makro-F1 (sklearn average='macro', zero_division=0)."""
    t = np.argmax(p, axis=1)
    f1 = []
    for s in range(p.shape[1]):
        tp = int(((t == s) & (y == s)).sum())
        fp = int(((t == s) & (y != s)).sum())
        fn = int(((t != s) & (y == s)).sum())
        f1.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0)
    return float(np.mean(f1))


def makro_ovr_auc(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean([auc_hesapla((y == s).astype(int), p[:, s]) for s in range(p.shape[1])]))


# ---------------------------------------------------------------- karsilastirma
def karsilastir(ad: str, y: np.ndarray, p_a: np.ndarray, p_b: np.ndarray, n_tekrar: int) -> dict:
    y = np.asarray(y, dtype=int)
    p_a, p_b = np.asarray(p_a, dtype=np.float64), np.asarray(p_b, dtype=np.float64)
    if p_a.shape != p_b.shape or p_a.shape[0] != len(y):
        raise SystemExit(f"HATA [{ad}]: dizi boyutlari uyusmuyor: y={y.shape}, A={p_a.shape}, B={p_b.shape}")
    sayilar = "/".join(str(int((y == s).sum())) for s in np.unique(y))
    if p_a.ndim == 1:
        d = delong(y, p_a, p_b)
        b = bootstrap_fark(y, p_a, p_b, auc_hesapla, n_tekrar)
        return {"Karsilastirma": ad, "n (sinif basina)": sayilar, "Metrik": "AUC",
                "A": f"{d['auc_a']:.4f}", "B": f"{d['auc_b']:.4f}", "Fark": f"{d['fark']:+.4f}",
                "%95 GA (bootstrap)": f"[{b['alt']:+.3f}, {b['ust']:+.3f}]",
                "DeLong z": f"{d['z']:+.2f}", "p": f"{d['p']:.4f}"}
    b = bootstrap_fark(y, p_a, p_b, makro_f1, n_tekrar)
    b_auc = bootstrap_fark(y, p_a, p_b, makro_ovr_auc, n_tekrar)
    return {"Karsilastirma": ad, "n (sinif basina)": sayilar, "Metrik": "makro-F1 (ve OvR-AUC)",
            "A": f"{b['a']:.4f} ({b_auc['a']:.4f})", "B": f"{b['b']:.4f} ({b_auc['b']:.4f})",
            "Fark": f"{b['fark']:+.4f} ({b_auc['fark']:+.4f})",
            "%95 GA (bootstrap)": f"[{b['alt']:+.3f}, {b['ust']:+.3f}] ([{b_auc['alt']:+.3f}, {b_auc['ust']:+.3f}])",
            "DeLong z": "-", "p": "-"}


def md_tablo(satirlar: list[dict]) -> list[str]:
    kol = list(satirlar[0].keys())
    return ["| " + " | ".join(kol) + " |", "| " + " | ".join(["---"] * len(kol)) + " |"] + [
        "| " + " | ".join(s[c] for c in kol) + " |" for s in satirlar
    ]


# (aciklama, y anahtari, A anahtari, B anahtari) — A - B farki raporlanir
HAZIR = {
    "kovaryat": ("tahminler_kovaryat_ablasyon.npz", [
        ("sCN/cAD: kovaryat acik - kapali (yalniz SVM)", "y_scn", "acik__yalniz_svm__scn", "kapali__yalniz_svm__scn"),
        ("sCN/cAD: kovaryat acik - kapali (SVM + bolge)", "y_scn", "acik__svm_bolge__scn", "kapali__svm_bolge__scn"),
        ("sCN/cAD: SVM + bolge - yalniz SVM (kovaryat acik)", "y_scn", "acik__svm_bolge__scn", "acik__yalniz_svm__scn"),
        ("sCN/cAD: yalniz SVM - yalniz bolge (kovaryat acik)", "y_scn", "acik__yalniz_svm__scn", "acik__yalniz_bolge__scn"),
        ("zero-shot CV: kovaryat acik - kapali (SVM + bolge)", "y_mci_cv", "acik__svm_bolge__zs_cv", "kapali__svm_bolge__zs_cv"),
        ("sMCI/pMCI CV: zero-shot - dogrudan (kovaryat acik)", "y_mci_cv", "acik__svm_bolge__zs_cv", "acik__svm_bolge__dr_cv"),
    ]),
    "katman": ("tahminler_katman_ablasyon.npz", [
        ("MRI'in klinige katkisi: klinik+yas/cins+ag - klinik+yas/cins", "y_mci_cv",
         "mci__Klinik_K2_Yas_Cinsiyet_arti_Ag_Skorlari__cv", "mci__Klinik_K2_arti_Yas_Cinsiyet__cv"),
        ("Yas+cinsiyetin 'yalniz MRI' icindeki payi: K0 - K0d", "y_mci_cv",
         "mci__K0_Yalniz_MRI__cv", "mci__K0d_Ag_Skorlari_arti_Morfometri__cv"),
        ("Klinik - yalniz ag skorlari", "y_mci_cv", "mci__Yalniz_Klinik_K2__cv", "mci__K0a_Yalniz_Ag_Skorlari__cv"),
        ("Morfometrinin ag skorlarina katkisi: K0d - K0a", "y_mci_cv",
         "mci__K0d_Ag_Skorlari_arti_Morfometri__cv", "mci__K0a_Yalniz_Ag_Skorlari__cv"),
        ("3 sinif: klinik K2 - LDELTOTL'siz", "y_uc_cv", "uc__Yalniz_Klinik_K2__cv", "uc__Yalniz_Klinik_K2_LDELTOTLsiz__cv"),
        ("3 sinif: klinik K2 - LM/FAQ'suz", "y_uc_cv", "uc__Yalniz_Klinik_K2__cv", "uc__Yalniz_Klinik_K2_LM_FAQsiz__cv"),
        ("3 sinif: MRI'in katkisi (LM/FAQ'suz)", "y_uc_cv", "uc__K2_MRI_LM_FAQsiz__cv", "uc__Yalniz_Klinik_K2_LM_FAQsiz__cv"),
    ]),
}


def hazir_calistir(ad: str, klasor: Path, n_tekrar: int) -> list[dict]:
    dosya, liste = HAZIR[ad]
    yol = klasor / dosya
    if not yol.exists():
        raise SystemExit(f"HATA: {yol} yok. Once ilgili ablasyon betigini kosun.")
    d = np.load(yol)
    return [karsilastir(aciklama, d[y], d[a], d[b], n_tekrar) for aciklama, y, a, b in liste]


def deney6_calistir(kayitlar: Path, bolme: Path | None, n_tekrar: int) -> list[dict]:
    """Omurga basina: transfer - dogrudan (ikisi de kat sirasinda) ve transfer - zero-shot (hizalanarak)."""
    kat_sirasi = None
    if bolme is not None:
        katlar = []
        with open(bolme, encoding="utf-8", newline="") as f:
            for s in csv.DictReader(f):
                if s["bolum"] == "cv":
                    katlar.append(int(float(s["val_kat"])))
        katlar = np.array(katlar, dtype=int)
        kat_sirasi = np.concatenate([np.flatnonzero(katlar == k) for k in range(5)])
    satirlar = []
    dosyalar = sorted(kayitlar.glob("*_deney6_tahminler.npz"))
    if not dosyalar:
        raise SystemExit(f"HATA: {kayitlar} altinda *_deney6_tahminler.npz yok.")
    for yol in dosyalar:
        ad = yol.name.replace("_deney6_tahminler.npz", "")
        d = np.load(yol)
        y = d["tr_oof_y"].astype(int)
        satirlar.append(karsilastir(f"{ad}: transfer - dogrudan (CV)", y, d["tr_oof_p"], d["bz_oof_p"], n_tekrar))
        if kat_sirasi is not None:
            if len(kat_sirasi) != len(y):
                raise SystemExit("HATA: bolme dosyasindaki CV satir sayisi tahminlerle uyusmuyor.")
            satirlar.append(karsilastir(f"{ad}: transfer - zero-shot (CV)", y, d["tr_oof_p"], d["zs_cv_p"][kat_sirasi], n_tekrar))
        satirlar.append(karsilastir(f"{ad}: transfer - dogrudan (test)", d["test_y"].astype(int), d["tr_te_p"], d["bz_te_p"], n_tekrar))
    return satirlar


# ---------------------------------------------------------------- kendini sinama
def kendini_sina() -> int:
    rng = np.random.default_rng(7)
    sig = lambda v: 1.0 / (1.0 + np.exp(-v))

    # 1) DeLong AUC'si sira-toplami AUC'siyle ayni; ozdes dizilerde fark 0, p = 1
    y = np.array([0] * 60 + [1] * 50)
    gizli = y * 1.0 + rng.normal(0, 1, size=len(y))
    a, b = sig(gizli + rng.normal(0, 0.5, size=len(y))), sig(gizli + rng.normal(0, 0.5, size=len(y)))
    d = delong(y, a, b)
    assert abs(d["auc_a"] - auc_hesapla(y, a)) < 1e-12 and abs(d["auc_b"] - auc_hesapla(y, b)) < 1e-12
    d0 = delong(y, a, a)
    assert d0["fark"] == 0.0 and d0["p"] == 1.0

    # 2) Tek AUC'nin DeLong standart hatasi Hanley-McNeil yaklasimina yakin olmali
    A = d["auc_a"]
    q1, q2 = A / (2 - A), 2 * A * A / (1 + A)
    hm = math.sqrt((A * (1 - A) + 49 * (q1 - A * A) + 59 * (q2 - A * A)) / (50 * 60))
    assert 0.6 < d["se_a"] / hm < 1.6, f"DeLong SE ({d['se_a']:.4f}) Hanley-McNeil ({hm:.4f}) ile uyumsuz"

    # 3) Kalibrasyon: sifir hipotezi altinda (iki yontem esit iyi) p < 0,05 orani %5 civarinda olmali
    red, n_sim = 0, 600
    for _ in range(n_sim):
        g = y * 0.9 + rng.normal(0, 1, size=len(y))
        if delong(y, g + rng.normal(0, 0.7, size=len(y)), g + rng.normal(0, 0.7, size=len(y)))["p"] < 0.05:
            red += 1
    oran = red / n_sim
    assert 0.02 <= oran <= 0.09, f"sifir hipotezi altinda red orani {oran:.3f}; beklenen ~0,05"

    # 4) Guc: biri sinyalli, digeri saf gurultu -> fark pozitif ve p kucuk
    dg = delong(y, gizli, rng.normal(0, 1, size=len(y)))
    assert dg["fark"] > 0.1 and dg["p"] < 0.01

    # 5) Bootstrap: esli fark araligi DeLong standart hatasiyla uyumlu; ozdes dizilerde tam sifir
    bt = bootstrap_fark(y, a, b, auc_hesapla, n_tekrar=1500)
    assert bt["alt"] <= d["fark"] <= bt["ust"]
    assert 0.6 < bt["se"] / max(d["se_fark"], 1e-9) < 1.6, "bootstrap SE ile DeLong SE uyumsuz"
    b0 = bootstrap_fark(y, a, a, auc_hesapla, n_tekrar=200)
    assert b0["alt"] == 0.0 and b0["ust"] == 0.0

    # 6) Cok sinifli metrikler: elle ornek
    y3 = np.array([0, 0, 1, 1, 2, 2])
    p3 = np.eye(3)[[0, 1, 1, 1, 2, 0]] * 0.8 + 0.1
    assert abs(makro_f1(y3, p3) - (0.5 + 0.8 + 2 / 3) / 3) < 1e-12
    satir = karsilastir("ornek", np.tile(y3, 20), np.tile(p3, (20, 1)), np.tile(p3[::-1], (20, 1)), 200)
    assert satir["Metrik"].startswith("makro-F1")

    print(f"[OK] kendini sinama gecti: DeLong = sira-toplami AUC, SE Hanley-McNeil ile uyumlu, "
          f"sifir hipotezinde red orani {oran:.3f} (~0,05), bootstrap ve cok sinifli metrikler tutarli.")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description="Iki yontemin farki icin esli test (DeLong + bootstrap)")
    p.add_argument("--kendini_sina", action="store_true")
    p.add_argument("--hazir", choices=["kovaryat", "katman", "deney6"], help="Hazir karsilastirma listesi")
    p.add_argument("--klasor", type=Path, default=DENEY10_CIKTI, help="kovaryat / katman tahmin dosyalarinin klasoru")
    p.add_argument("--kayitlar", type=Path, default=DENEY6_KAYIT, help="deney6: *_deney6_tahminler.npz klasoru")
    p.add_argument("--bolme", type=Path, default=None, help="deney6: bolme_smci_pmci_5kat.csv (zero-shot hizalamasi icin)")
    p.add_argument("--npz", type=Path, help="Serbest kullanim: tahmin dosyasi")
    p.add_argument("--y", help="Serbest kullanim: etiket anahtari")
    p.add_argument("--a", help="Serbest kullanim: A yonteminin anahtari")
    p.add_argument("--b", help="Serbest kullanim: B yonteminin anahtari")
    p.add_argument("--n_tekrar", type=int, default=2000, help="bootstrap tekrar sayisi")
    p.add_argument("--md", type=Path, default=None, help="Tabloyu bu Markdown dosyasina da yaz (uzerine yazmaz)")
    a = p.parse_args()

    if a.kendini_sina:
        return kendini_sina()
    if a.hazir == "deney6":
        satirlar = deney6_calistir(a.kayitlar, a.bolme, a.n_tekrar)
        baslik = "Deney 6: transfer, dogrudan egitim ve zero-shot (esli test)"
    elif a.hazir:
        satirlar = hazir_calistir(a.hazir, a.klasor, a.n_tekrar)
        baslik = f"Deney 10 {a.hazir} ablasyonu (esli test)"
    elif a.npz and a.y and a.a and a.b:
        d = np.load(a.npz)
        satirlar = [karsilastir(f"{a.a} - {a.b}", d[a.y], d[a.a], d[a.b], a.n_tekrar)]
        baslik = f"{a.npz.name}: esli test"
    else:
        p.error("--kendini_sina, --hazir ya da (--npz, --y, --a, --b) verin")
    md = [f"# {baslik}", "", "Fark = A - B. p: iki yonlu DeLong. GA sifiri iceriyorsa fark gurultuden ayirt edilemez.", "",
          *md_tablo(satirlar)]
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
