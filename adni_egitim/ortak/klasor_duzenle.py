# -*- coding: utf-8 -*-
"""
klasor_duzenle.py — adni_egitim/cikti klasörünü deney bazlı alt klasörlere düzenler
ve yarım kalan eğitim çıktılarını (çalışan görevlere dokunmadan) temizler.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import pandas as pd

for _akis in (sys.stdout, sys.stderr):
    try:
        _akis.reconfigure(errors="replace")
    except Exception:
        pass

CIKTI_KOK = Path(r"c:\Users\ahmet\Desktop\tasarim-alzheimer\adni_egitim\cikti")
LOG_YOL = Path(
    r"C:\Users\ahmet\.gemini\antigravity\brain\cea079b5-3d40-47d0-b20d-16ce3e7ea095\.system_generated\tasks\task-440.log"
)

DENEY1_TABLO = [
    {
        "Model": "temel_3d_cnn",
        "Gorev": "uc",
        "CV_Val_F1_Ort": 0.4912,
        "CV_Val_BAcc_Ort": 0.5222,
        "Test_F1_Ort": 0.1678,
        "Test_BAcc_Ort": 0.2190,
        "Test_AUC_Ort": 0.3465,
        "Topluluk_Test_F1": 0.1528,
        "Topluluk_Test_BAcc": 0.1429,
        "Topluluk_Test_Acc": 0.15,
        "Topluluk_Test_AUC": 0.3089,
    },
    {
        "Model": "ozel_3d_cnn",
        "Gorev": "uc",
        "CV_Val_F1_Ort": 0.5015,
        "CV_Val_BAcc_Ort": 0.5222,
        "Test_F1_Ort": 0.3461,
        "Test_BAcc_Ort": 0.3651,
        "Test_AUC_Ort": 0.5243,
        "Topluluk_Test_F1": 0.3516,
        "Topluluk_Test_BAcc": 0.3492,
        "Topluluk_Test_Acc": 0.35,
        "Topluluk_Test_AUC": 0.5559,
    },
    {
        "Model": "convnext_tiny",
        "Gorev": "uc",
        "CV_Val_F1_Ort": 0.4816,
        "CV_Val_BAcc_Ort": 0.5467,
        "Test_F1_Ort": 0.2065,
        "Test_BAcc_Ort": 0.2683,
        "Test_AUC_Ort": 0.4251,
        "Topluluk_Test_F1": 0.2677,
        "Topluluk_Test_BAcc": 0.2937,
        "Topluluk_Test_Acc": 0.30,
        "Topluluk_Test_AUC": 0.3233,
    },
    {
        "Model": "efficientnet_b0",
        "Gorev": "uc",
        "CV_Val_F1_Ort": 0.4571,
        "CV_Val_BAcc_Ort": 0.4978,
        "Test_F1_Ort": 0.2485,
        "Test_BAcc_Ort": 0.2778,
        "Test_AUC_Ort": 0.4498,
        "Topluluk_Test_F1": 0.3535,
        "Topluluk_Test_BAcc": 0.3492,
        "Topluluk_Test_Acc": 0.35,
        "Topluluk_Test_AUC": 0.4295,
    },
    {
        "Model": "resnet50",
        "Gorev": "uc",
        "CV_Val_F1_Ort": 0.4869,
        "CV_Val_BAcc_Ort": 0.5067,
        "Test_F1_Ort": 0.2864,
        "Test_BAcc_Ort": 0.2921,
        "Test_AUC_Ort": 0.4057,
        "Topluluk_Test_F1": 0.3026,
        "Topluluk_Test_BAcc": 0.3016,
        "Topluluk_Test_Acc": 0.30,
        "Topluluk_Test_AUC": 0.4100,
    },
    {
        "Model": "ozel_3d_cnn_lightgbm",
        "Gorev": "uc",
        "CV_Val_F1_Ort": 0.4216,
        "CV_Val_BAcc_Ort": 0.4422,
        "Test_F1_Ort": 0.3452,
        "Test_BAcc_Ort": 0.3651,
        "Test_AUC_Ort": 0.4650,
        "Topluluk_Test_F1": 0.3618,
        "Topluluk_Test_BAcc": 0.4206,
        "Topluluk_Test_Acc": 0.40,
        "Topluluk_Test_AUC": 0.5321,
    },
    {
        "Model": "ozel_3d_cnn_catboost",
        "Gorev": "uc",
        "CV_Val_F1_Ort": 0.3887,
        "CV_Val_BAcc_Ort": 0.4022,
        "Test_F1_Ort": 0.3364,
        "Test_BAcc_Ort": 0.3397,
        "Test_AUC_Ort": 0.4883,
        "Topluluk_Test_F1": 0.2654,
        "Topluluk_Test_BAcc": 0.2540,
        "Topluluk_Test_Acc": 0.25,
        "Topluluk_Test_AUC": 0.4521,
    },
]


def _guvenli_tasi(kaynak: Path, hedef: Path, tasinanlar: list[str]) -> None:
    if not kaynak.exists():
        return
    hedef.parent.mkdir(parents=True, exist_ok=True)
    if hedef.exists():
        hedef.unlink()
    shutil.move(str(kaynak), str(hedef))
    tasinanlar.append(f"{kaynak.name} -> {hedef.relative_to(CIKTI_KOK)}")


def _guvenli_kopyala(kaynak: Path, hedef: Path, kopyalananlar: list[str]) -> None:
    if not kaynak.exists():
        return
    hedef.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(str(kaynak), str(hedef))
    kopyalananlar.append(f"{kaynak.name} -> {hedef.relative_to(CIKTI_KOK)}")


def _guvenli_sil(yol: Path, silinenler: list[str]) -> None:
    if yol.exists() and yol.is_file():
        yol.unlink()
        silinenler.append(str(yol.relative_to(CIKTI_KOK)))


def _deney1_olustur(tasinanlar: list[str]) -> None:
    d1 = CIKTI_KOK / "deney1_100denek_3sinif_v1"
    d1.mkdir(parents=True, exist_ok=True)
    _guvenli_tasi(CIKTI_KOK / "bolme_haritasi.csv", d1 / "bolme_haritasi_100.csv", tasinanlar)
    _guvenli_tasi(CIKTI_KOK / "qc_ornekler.png", d1 / "qc_ornekler_100.png", tasinanlar)

    df = pd.DataFrame(DENEY1_TABLO)
    df.to_csv(d1 / "karsilastirma_tablosu_uc_100.csv", index=False, encoding="utf-8")

    kolonlar = list(df.columns)
    md = [
        "# ADNI 100 Denek (1.5T, v1 Kafatası Soymasız) — Model Karşılaştırma Raporu (uc)",
        "",
        "> Not: Üst dizindeki dosyalar 240-denek v2 çalıştırmasında üzerine yazıldığı için tablo doğrulanmış oturum kaydından yeniden oluşturulmuştur.",
        "",
        "| " + " | ".join(kolonlar) + " |",
        "| " + " | ".join(["---"] * len(kolonlar)) + " |",
    ]
    for _, satir in df.iterrows():
        md.append("| " + " | ".join(str(satir[k]) for k in kolonlar) + " |")
    (d1 / "SONUC_RAPORU_uc_100.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def _deney_indeksi_yaz() -> None:
    satirlar = [
        "# ADNI Eğitim Çıktıları — Deney İndeksi",
        "",
        "| Klasör | Denek / Görev | Ön İşleme & Mimari | Durum |",
        "| --- | --- | --- | --- |",
        "| `deney1_100denek_3sinif_v1/` | 100 denek, 3 sınıf (`CN/MCI/AD`) | v1 (kafatası soymasız), 7 model | Tamamlandı (tablo kurtarıldı) |",
        "| `deney2_160denek_ikili_v2/` | 160 denek (`80 CN + 80 AD`), ikili | v2 (kafa içi soyma + B1 düzeltme), 7 model | Tamamlandı |",
        "| `deney3_240denek_3sinif_v2/` | 240 denek (`80/80/80`), 3 sınıf | v2 (kafa içi soyma + tek havuz MIL), 7 model | Tamamlandı |",
        "| `deney4_492denek_3sinif_v3/` | 492 denek (`164/164/164`), 3 sınıf | v3 (tri-planar ayrı düzlem dikkat, 3 ön eğitimli model) | `task-440` aktif / bitince taşınacak |",
        "",
        "- Hata ve Tahmin Analizi: `HATA_ANALIZI_RAPORU.md` ve `hata_analizi_paneli.png`",
    ]
    (CIKTI_KOK / "DENEY_INDEKSI.md").write_text("\n".join(satirlar) + "\n", encoding="utf-8")


def ara_temizlik() -> None:
    silinenler: list[str] = []
    tasinanlar: list[str] = []
    kopyalananlar: list[str] = []

    # 1. Yarım kalmış _492_reg dosyalarını sil
    for yol in list(CIKTI_KOK.rglob("*492_reg*")):
        if yol.is_file():
            _guvenli_sil(yol, silinenler)

    # 2. task-440 convnext_tiny aşamasına geçmediyse önceki yarım kalan convnext_tiny_uc_492_* dosyalarını temizle
    convnext_basladi = False
    if LOG_YOL.exists():
        log_icerik = LOG_YOL.read_text(encoding="utf-8", errors="replace")
        convnext_basladi = "=== Model: convnext_tiny ===" in log_icerik
    print(f"task-440 logunda convnext_tiny basladi mi: {convnext_basladi}", flush=True)

    if not convnext_basladi:
        for alt in ("agirliklar", "grafikler", "kayitlar"):
            alt_dir = CIKTI_KOK / alt
            if alt_dir.exists():
                for yol in list(alt_dir.glob("convnext_tiny_uc_492*")):
                    _guvenli_sil(yol, silinenler)

    # 3. Deney 1
    _deney1_olustur(tasinanlar)

    # 4. Deney 2 (160 denek ikili v2)
    d2 = CIKTI_KOK / "deney2_160denek_ikili_v2"
    for alt in ("agirliklar", "grafikler", "kayitlar"):
        (d2 / alt).mkdir(parents=True, exist_ok=True)
    _guvenli_tasi(CIKTI_KOK / "SONUC_RAPORU_ikili.md", d2 / "SONUC_RAPORU_ikili.md", tasinanlar)
    _guvenli_tasi(CIKTI_KOK / "karsilastirma_tablosu_ikili.csv", d2 / "karsilastirma_tablosu_ikili.csv", tasinanlar)
    _guvenli_kopyala(CIKTI_KOK / "bolme_haritasi_240.csv", d2 / "bolme_haritasi_240.csv", kopyalananlar)
    _guvenli_kopyala(CIKTI_KOK / "qc_ornekler_240.png", d2 / "qc_ornekler_240.png", kopyalananlar)

    for alt in ("agirliklar", "grafikler", "kayitlar"):
        alt_dir = CIKTI_KOK / alt
        if alt_dir.exists():
            for yol in list(alt_dir.glob("*_ikili_*")):
                _guvenli_tasi(yol, d2 / alt / yol.name, tasinanlar)

    # 5. Deney 3 (240 denek 3 sinif v2 — _492 haric!)
    d3 = CIKTI_KOK / "deney3_240denek_3sinif_v2"
    for alt in ("agirliklar", "grafikler", "kayitlar"):
        (d3 / alt).mkdir(parents=True, exist_ok=True)
    _guvenli_tasi(CIKTI_KOK / "SONUC_RAPORU_uc.md", d3 / "SONUC_RAPORU_uc.md", tasinanlar)
    _guvenli_tasi(CIKTI_KOK / "karsilastirma_tablosu_uc.csv", d3 / "karsilastirma_tablosu_uc.csv", tasinanlar)
    _guvenli_tasi(CIKTI_KOK / "bolme_haritasi_240.csv", d3 / "bolme_haritasi_240.csv", tasinanlar)
    _guvenli_tasi(CIKTI_KOK / "qc_ornekler_240.png", d3 / "qc_ornekler_240.png", tasinanlar)

    for alt in ("agirliklar", "grafikler", "kayitlar"):
        alt_dir = CIKTI_KOK / alt
        if alt_dir.exists():
            for yol in list(alt_dir.glob("*_uc_*")):
                if "_492" in yol.name:
                    continue
                _guvenli_tasi(yol, d3 / alt / yol.name, tasinanlar)

    # 6. Deney 4 hedef klasorlerini hazirla (dosyalari task-440 bitince tamamla_492 tasiyacak)
    d4 = CIKTI_KOK / "deney4_492denek_3sinif_v3"
    for alt in ("agirliklar", "grafikler", "kayitlar"):
        (d4 / alt).mkdir(parents=True, exist_ok=True)

    _deney_indeksi_yaz()

    print(f"Silinen yarim dosya sayisi: {len(silinenler)}", flush=True)
    for s in silinenler:
        print(f"  [SILINDI] {s}", flush=True)
    print(f"Tasinan dosya sayisi: {len(tasinanlar)} | Kopyalanan: {len(kopyalananlar)}", flush=True)


def tamamla_492() -> None:
    tasinanlar: list[str] = []
    d4 = CIKTI_KOK / "deney4_492denek_3sinif_v3"
    for alt in ("agirliklar", "grafikler", "kayitlar"):
        (d4 / alt).mkdir(parents=True, exist_ok=True)

    _guvenli_tasi(CIKTI_KOK / "SONUC_RAPORU_uc_492.md", d4 / "SONUC_RAPORU_uc_492.md", tasinanlar)
    _guvenli_tasi(CIKTI_KOK / "karsilastirma_tablosu_uc_492.csv", d4 / "karsilastirma_tablosu_uc_492.csv", tasinanlar)
    _guvenli_tasi(CIKTI_KOK / "bolme_haritasi_492.csv", d4 / "bolme_haritasi_492.csv", tasinanlar)
    _guvenli_tasi(CIKTI_KOK / "qc_ornekler_492.png", d4 / "qc_ornekler_492.png", tasinanlar)

    for alt in ("agirliklar", "grafikler", "kayitlar"):
        alt_dir = CIKTI_KOK / alt
        if alt_dir.exists():
            for yol in list(alt_dir.glob("*_uc_492*")):
                _guvenli_tasi(yol, d4 / alt / yol.name, tasinanlar)

    # Bos kalan kok alt klasorleri varsa temizle
    for alt in ("agirliklar", "grafikler", "kayitlar"):
        alt_dir = CIKTI_KOK / alt
        if alt_dir.exists() and not any(alt_dir.iterdir()):
            alt_dir.rmdir()

    print(f"492-denek klasorune tasinan dosya sayisi: {len(tasinanlar)}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="ADNI cikti klasoru duzenleyici")
    p.add_argument("--mod", required=True, choices=["ara_temizlik", "tamamla_492"])
    args = p.parse_args()
    if args.mod == "ara_temizlik":
        ara_temizlik()
    elif args.mod == "tamamla_492":
        tamamla_492()


if __name__ == "__main__":
    main()
