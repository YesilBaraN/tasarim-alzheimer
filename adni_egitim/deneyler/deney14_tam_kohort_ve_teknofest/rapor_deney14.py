# -*- coding: utf-8 -*-
r"""
rapor_deney14.py — Deney 14 Final Raporu & 300 DPI Grafikler:
  - Deney 13 (N=2.215) vs Deney 14 (Tam Kohort N~2.519, ayni kilitli Test uzerinde!)
  - Teknofest raporlarindan uyarlanan 4 yontemin (MedicalNet3D-Sym4Ch, ConvNeXt-Tiny 2.5D MIL,
    mRMR Derin Gomme + CatBoost + K4 AT(N), Cok-merkezli 1.5T/3.0T & Uretici Genelleme) ozeti.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

KOK = Path(__file__).resolve().parents[3]
D13 = KOK / "adni_egitim" / "cikti" / "deney13_ileri_yontemler"
D14 = KOK / "adni_egitim" / "cikti" / "deney14_tam_kohort_ve_teknofest"


def _oku(p: Path) -> pd.DataFrame:
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


def main():
    ozet = json.loads((D14 / "veri_genisletme_ozeti.json").read_text(encoding="utf-8")) if (D14 / "veri_genisletme_ozeti.json").exists() else {}
    df1 = _oku(D14 / "sonuc_1_mednet3d_sym4ch.csv")
    df2 = _oku(D14 / "sonuc_2_convnext_mil.csv")
    df3 = _oku(D14 / "sonuc_1_combat_vbm.csv")
    df_fs = _oku(D14 / "sonuc_2_diffeo_ve_freesurfer.csv")
    df4 = _oku(D14 / "sonuc_4_hibrit_mrmr_catboost_k4.csv")
    df_kir = _oku(D14 / "alan_ve_uretici_kirilimi_deney14.csv")

    df_mr = pd.concat([d for d in [df1, df2, df3, df_fs] if len(d) > 0], ignore_index=True)
    df_mr.to_csv(D14 / "tum_yalniz_mr_deney14.csv", index=False)

    # 300 DPI Grafik 1: Yalniz-MR kiyaslama
    gdir = D14 / "grafikler"
    gdir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), dpi=300)
    for ax, (g, col, baslik, renk) in zip(
        axes,
        [
            ("scn_cad", "oof_auc", "sCN vs cAD (OOF AUC)", "#2B5B84"),
            ("smci_pmci", "test_auc", "sMCI vs pMCI (Test AUC)", "#D95F02"),
            ("uc_sinif", "test_f1", "CN / MCI / AD (Test Macro-F1)", "#1B9E77"),
        ],
    ):
        sub = df_mr[df_mr["gorev"] == g].dropna(subset=[col]).sort_values(col, ascending=True)
        if len(sub) == 0:
            continue
        y = np.arange(len(sub))
        renkler = ["#777777" if "FreeSurfer" in str(m) else renk for m in sub["model"]]
        bars = ax.barh(y, sub[col].values, color=renkler, alpha=0.88, edgecolor="black", linewidth=0.5)
        ax.set_yticks(y)
        ax.set_yticklabels(sub["model"].values, fontsize=8.5)
        ax.set_title(baslik, fontsize=11, fontweight="bold")
        ax.set_xlim(max(0.4, float(sub[col].min()) - 0.06), min(1.0, float(sub[col].max()) + 0.06))
        ax.grid(axis="x", linestyle="--", alpha=0.4)
        for b, v in zip(bars, sub[col].values):
            ax.text(v + 0.004, b.get_y() + b.get_height() / 2, f"{v:.4f}", va="center", fontsize=8)
    n_tot = ozet.get("yeni_toplam", 2519)
    plt.suptitle(f"Deney 14 — Tam Kohort (N={n_tot}) Yalniz-MR + Teknofest Yontemleri", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(gdir / "deney14_yalniz_mr_kiyas.png", dpi=300)
    plt.close()

    # 300 DPI Grafik 2: Multimodal mRMR + CatBoost + K4 AT(N)
    if len(df4) > 0:
        fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2), dpi=300)
        for ax, (g, col, baslik) in zip(
            axes,
            [
                ("smci_pmci", "oof_auc", "sMCI vs pMCI — mRMR+CatBoost+K4 (OOF AUC)"),
                ("uc_sinif", "test_f1", "CN / MCI / AD — mRMR+CatBoost+K4 (Test Macro-F1)"),
            ],
        ):
            sub = df4[df4["gorev"] == g].dropna(subset=[col])
            y = np.arange(len(sub))
            bars = ax.barh(y, sub[col].values, color="#4C72B0", alpha=0.88, edgecolor="black", linewidth=0.5)
            ax.set_yticks(y)
            ax.set_yticklabels(sub["model"].values, fontsize=8.5)
            ax.set_title(baslik, fontsize=11, fontweight="bold")
            ax.set_xlim(max(0.4, float(sub[col].min()) - 0.06), min(1.0, float(sub[col].max()) + 0.06))
            ax.grid(axis="x", linestyle="--", alpha=0.4)
            for b, v in zip(bars, sub[col].values):
                ax.text(v + 0.004, b.get_y() + b.get_height() / 2, f"{v:.4f}", va="center", fontsize=8)
        plt.suptitle(f"Deney 14 (N={n_tot}) — Derin Gomme mRMR + CatBoost + K4 AT(N) Multimodal", fontsize=13, fontweight="bold")
        plt.tight_layout(rect=[0, 0, 1, 0.93])
        plt.savefig(gdir / "deney14_hibrit_catboost_k4.png", dpi=300)
        plt.close()

    # Markdown Rapor
    lines = [
        f"# Deney 14 — Tam Kohort (N={n_tot}) + Teknofest Uyarlamali 4 Yontem Raporu",
        "",
        f"- **Veri Genislemesi:** Eski `N={ozet.get('eski_toplam', 2215)}` -> Yeni **`N={n_tot}`** (`+{ozet.get('yeni_eklenen', 304)}` yeni denek; eski kilitli Test kumesi **300** 3-sinif ve **100** sMCI/pMCI birebir korunarak elma-elma kiyaslama yapildi).",
        "- **Uygulanan 4 Yontem:**",
        "  1. `MedicalNet3D_Sym4Ch`: 23 tibbi veri setinde on-egitimli 3B ResNet-18 + 4. kanal Sol-Sag Yarimkure Asimetrisi (`GM - flip_LR(GM)`, `3D-SymNet` fikri) + 128-d derin gomme.",
        "  2. `ConvNeXtTiny_25D_MIL`: ImageNet on-egitimli `ConvNeXt-Tiny` (7x7 genis cekirdek, BN+ReLU+Dropout 256->128 kafa) 10 hipokampal/triplanar kesitli Gated MIL + 128-d derin gomme.",
        "  3. `mRMR + CatBoost + K4 AT(N)`: 256-d derin MR gommesinden CV-ici sizintisiz `mRMR (K=40)` + `CatBoost/LightGBM/LogReg` hibrit + `K4 AT(N)` (CSF + PET + Plazma p-Tau217).",
        "  4. Cok-merkezli genelleme kirilimi (`1.5T` vs `3.0T` ve `SIEMENS/GE/PHILIPS`).",
        "",
    ]
    if len(df_mr) > 0:
        lines.append("## 1. Yalniz-MR Modelleri (Tam Kohort)")
        for g, bas in [("scn_cad", "sCN vs cAD (5-Kat OOF)"), ("smci_pmci", "sMCI vs pMCI (5-Kat CV + Kilitli Test N=100)"), ("uc_sinif", "CN / MCI / AD (5-Kat CV + Kilitli Test N=300)")]:
            sub = df_mr[df_mr["gorev"] == g]
            if len(sub) > 0:
                lines.append(f"\n### {bas}")
                lines.append(sub.drop(columns=["gorev"]).to_markdown(index=False))

    if len(df4) > 0:
        lines.append("\n## 2. Derin Gomme mRMR + CatBoost + K4 AT(N) Multimodal")
        for g, bas in [("smci_pmci", "sMCI vs pMCI"), ("uc_sinif", "CN / MCI / AD")]:
            sub = df4[df4["gorev"] == g]
            if len(sub) > 0:
                lines.append(f"\n### {bas}")
                lines.append(sub.drop(columns=["gorev"]).to_markdown(index=False))

    if len(df_kir) > 0:
        lines.append("\n## 3. Cok-Merkezli Genelleme Kirilimi (1.5T vs 3.0T & Uretici)")
        lines.append(df_kir.to_markdown(index=False))

    rapor_yol = D14 / "SONUC_RAPORU_deney14_tam_kohort.md"
    rapor_yol.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[TAMAM] Deney 14 raporu ve grafikler yazildi: {rapor_yol}", flush=True)


if __name__ == "__main__":
    main()
