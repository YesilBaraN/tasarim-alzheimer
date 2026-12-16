# -*- coding: utf-8 -*-
"""
rapor_deney13.py — Deney 13 (Bolum 6):
Deney 11 (Baseline 2215) vs Deney 13 (ComBatCV, Diffeomorfik+Jacobian VBM,
FreeSurfer Referans, 3D Cube MIL & Patch-Transformer, MedicalNet3D-ResNet18,
K4 AT(N) Biyobelirtecler) tum sonuclarini birlestirir, 300 DPI kiyaslama grafigi
ve SONUC_RAPORU_deney13_ileri_yontemler.md uretir.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

KOK = Path(__file__).resolve().parents[3]
DENEY11_CIKTI = KOK / "adni_egitim" / "cikti" / "deney11_tam_veri_15t_3t"
DENEY13_CIKTI = KOK / "adni_egitim" / "cikti" / "deney13_ileri_yontemler"


def _df_oku(yol: Path) -> pd.DataFrame:
    return pd.read_csv(yol) if yol.exists() else pd.DataFrame()


def grafik_ciz(df_mr: pd.DataFrame, df_mm: pd.DataFrame, grafik_dir: Path) -> None:
    grafik_dir.mkdir(parents=True, exist_ok=True)

    # 1) Yalniz-MR kiyaslama grafigi (sCN/cAD OOF AUC, sMCI/pMCI OOF+Test AUC, CN/MCI/AD Test F1+AUC)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.4), dpi=300)
    ayarlar = [
        ("scn_cad", "oof_auc", "sCN vs cAD (OOF AUC)", "#2B5B84"),
        ("smci_pmci", "oof_auc", "sMCI vs pMCI (OOF AUC)", "#D95F02"),
        ("uc_sinif", "test_f1", "CN / MCI / AD (Test Macro-F1)", "#1B9E77"),
    ]
    for ax, (g, col, baslik, renk) in zip(axes, ayarlar):
        sub = df_mr[df_mr["gorev"] == g].dropna(subset=[col]).copy()
        if len(sub) == 0:
            ax.set_title(baslik)
            continue
        sub = sub.sort_values(col, ascending=True)
        y_pos = np.arange(len(sub))
        renkler = ["#777777" if "FreeSurfer" in str(m) else ("#555555" if "Baseline" in str(m) else renk) for m in sub["model"]]
        bars = ax.barh(y_pos, sub[col].values, color=renkler, alpha=0.88, edgecolor="black", linewidth=0.5)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(sub["model"].values, fontsize=8.5)
        ax.set_title(baslik, fontsize=11, fontweight="bold")
        ax.set_xlim(max(0.35, float(sub[col].min()) - 0.08), min(1.0, float(sub[col].max()) + 0.08))
        ax.grid(axis="x", linestyle="--", alpha=0.4)
        for b, v in zip(bars, sub[col].values):
            ax.text(v + 0.004, b.get_y() + b.get_height() / 2, f"{v:.4f}", va="center", fontsize=8)
    plt.suptitle("Deney 13 — Yalniz-MR Ileri Yontemler Kiyaslamasi (N=2.215, 1.5T+3.0T)", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(grafik_dir / "deney13_yalniz_mr_kiyas.png", dpi=300)
    plt.close()

    # 2) K4 AT(N) Multimodal katman grafigi
    if len(df_mm) > 0:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), dpi=300)
        for ax, (g, col, baslik) in zip(
            axes,
            [
                ("smci_pmci", "test_auc", "sMCI vs pMCI — Katmanli Multimodal (Test AUC)"),
                ("uc_sinif", "test_f1", "CN / MCI / AD — Katmanli Multimodal (Test Macro-F1)"),
            ],
        ):
            sub = df_mm[df_mm["gorev"] == g].dropna(subset=[col]).copy()
            if len(sub) == 0:
                continue
            y_pos = np.arange(len(sub))
            bars = ax.barh(y_pos, sub[col].values, color="#4C72B0", alpha=0.88, edgecolor="black", linewidth=0.5)
            ax.set_yticks(y_pos)
            ax.set_yticklabels(sub["model"].values, fontsize=8.5)
            ax.set_title(baslik, fontsize=11, fontweight="bold")
            ax.set_xlim(max(0.35, float(sub[col].min()) - 0.08), min(1.0, float(sub[col].max()) + 0.07))
            ax.grid(axis="x", linestyle="--", alpha=0.4)
            for b, v in zip(bars, sub[col].values):
                ax.text(v + 0.004, b.get_y() + b.get_height() / 2, f"{v:.4f}", va="center", fontsize=8)
        plt.suptitle("Deney 13 — AT(N) Biyobelirtec (CSF + PET + Plazma p-Tau217) Katman Etkisi", fontsize=13, fontweight="bold")
        plt.tight_layout(rect=[0, 0, 1, 0.93])
        plt.savefig(grafik_dir / "deney13_k4_atn_multimodal.png", dpi=300)
        plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cikti-dizini", type=Path, default=DENEY13_CIKTI)
    args = ap.parse_args()
    cdir = args.cikti_dizini

    df1 = _df_oku(cdir / "sonuc_1_combat_vbm.csv")
    df2 = _df_oku(cdir / "sonuc_2_diffeo_ve_freesurfer.csv")
    df3 = _df_oku(cdir / "sonuc_3_3d_kup_mil.csv")
    df4 = _df_oku(cdir / "sonuc_4_medicalnet3d.csv")
    df5 = _df_oku(cdir / "sonuc_5_k4_atn_biyobelirtec.csv")

    df_mr = pd.concat([d for d in [df1, df2, df3, df4] if len(d) > 0], ignore_index=True)
    df_mr.to_csv(cdir / "tum_yalniz_mr_sonuclari.csv", index=False)

    grafik_ciz(df_mr, df5, cdir / "grafikler")

    lines = [
        "# Deney 13 — Ileri Yontemler Ablasyon ve Kiyaslama Raporu (N=2.215, 1.5T+3.0T)",
        "",
        "Bu deneyde, Deney 11'deki birebir ayni 5-kat CV ve kilitli Test bolmeleri uzerinde su 5 ileri yontem sistematik olarak test edilmistir:",
        "1. **Sizintisiz CV-ici Ampirik Bayesyen ComBat (`ComBatCV`)** — `field x vendor` uyumu (tani etiketi sizdirmadan).",
        "2. **GPU Diffeomorfik (Non-lineer) Kayit + Jacobian Determinanti (`ModGM + log det J`)** + **FreeSurfer (`ADSP_PHC_T1_FS`)** referans ust-siniri.",
        "3. **3B Kup / Yama Tabanli Derin Ogrenme (`Cube3D_GatedMIL` ve `Cube3D_PatchTransformer`)** — beyni 36 adet $32\\times 32\\times 32$ 3B kupe bolme.",
        "4. **3B Tibbi On-Egitimli Omurga (`MedicalNet3D_ResNet18`)** — 23 tibbi veri setinde on-egitimli 3B ResNet-18 fine-tuning.",
        "5. **AT(N) Biyobelirtec Katmani (`K4`)** — baseline CSF (Elecsys) + Amyloid/Tau PET + Plazma (p-Tau217, A$\\beta$42/40, NfL, GFAP).",
        "",
        "> **Not (Longitudinal MR):** Diskteki ham ADNI DICOM arivinde her denekten yalnizca baseline (`t=0`) tarama bulundugundan (`0/300` coklu tarih), longitudinal takip MR modeli mevcut veride atlanmistir.",
        "> **Yeniden Calistirilabilirlik:** Kalan ~500 ADNI taramasi indirildiginde tum Deney 13 betikleri `--bolme-dizini` parametresiyle yeni tam veri seti (~2.712) uzerinde tek komutla yeniden calistirilabilir.",
        "",
    ]

    if len(df_mr) > 0:
        lines.append("## 1. Yalniz-MR Modelleri Kiyaslamasi")
        for g, baslik in [("scn_cad", "sCN vs cAD (5-Kat OOF)"), ("smci_pmci", "sMCI vs pMCI (5-Kat CV + Kilitli Test N=100)"), ("uc_sinif", "CN / MCI / AD 3-Sinif (5-Kat CV + Kilitli Test N=300)")]:
            sub = df_mr[df_mr["gorev"] == g]
            if len(sub) > 0:
                lines.append(f"\n### {baslik}")
                lines.append(sub.drop(columns=["gorev"]).to_markdown(index=False))

    if len(df5) > 0:
        lines.append("\n## 2. AT(N) Biyobelirtec Katmani (K4) Multimodal Kiyaslamasi")
        for g, baslik in [("smci_pmci", "sMCI vs pMCI — K2 / K3 / K4 AT(N)"), ("uc_sinif", "CN / MCI / AD — K2 / K3 / K4 AT(N)")]:
            sub = df5[df5["gorev"] == g]
            if len(sub) > 0:
                lines.append(f"\n### {baslik}")
                lines.append(sub.drop(columns=["gorev"]).to_markdown(index=False))

    rapor_yol = cdir / "SONUC_RAPORU_deney13_ileri_yontemler.md"
    rapor_yol.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[TAMAM] Rapor ve grafikler uretildi: {rapor_yol}", flush=True)


if __name__ == "__main__":
    main()
