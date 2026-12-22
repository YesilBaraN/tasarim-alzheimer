# -*- coding: utf-8 -*-
r"""
adim3_deney16_fuzyon_ve_rapor.py — Deney 16 (Adim 3):
Yeni orta-efor/yuksek-tavan mimarilerini (MTL3D_DualScale_FiLM + ConvNeXt25D_MTLPlus_FiLM)
Deney 14 ve Deney 15 akislariyla birlestirip:
  - Deney 14 vs Deney 15 vs Deney 16 elma-elma kilitli Test (N=300 3-sinif, N=100 sMCI/pMCI) kiyasi,
  - Yas (>79 CN yanlis pozitif orani!), Alan Gucu (1.5T vs 3.0T) ve Uretici (GE/PHILIPS/SIEMENS) alt-grup denetimi,
  - Temperature Scaling + Konformal Tahmin & %85 Kapsama Secici Cekimserlik analizi,
  - SONUC_RAPORU_deney16.md uretimi.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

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

from adni_egitim.deneyler.deney15_yuksek_etki_iyilestirmeler.adim2_hizali_fuzyon_ve_kalibrasyon import (  # noqa: E402
    _probs_to_logits,
    _simplex_logit_blend_cv,
    altgrup_analizi,
    kalibrasyon_ve_konformal_analiz,
)
from adni_egitim.deneyler.deney15_yuksek_etki_iyilestirmeler.adim2b_rafine_ve_rapor import (  # noqa: E402
    _bayesyen_eksiklik_guvenli_atn,
    _kompakt_meta_cv,
)
from adni_egitim.deneyler.deney15_yuksek_etki_iyilestirmeler.ortak_d15 import (  # noqa: E402
    VARSAYILAN_BOLME_V2,
    VARSAYILAN_CIKTI_D14,
    VARSAYILAN_CIKTI_D15,
    atn_tablosu_olustur,
    bolme_yukle,
    olasilik_satir_metrik,
)
from adni_egitim.deneyler.deney16_orta_efor_yuksek_tavan.ortak_d16 import (  # noqa: E402
    VARSAYILAN_CIKTI_D16,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bolme-dizini", type=Path, default=VARSAYILAN_BOLME_V2)
    ap.add_argument("--d14-dizini", type=Path, default=VARSAYILAN_CIKTI_D14)
    ap.add_argument("--d15-dizini", type=Path, default=VARSAYILAN_CIKTI_D15)
    ap.add_argument("--cikti-dizini", type=Path, default=VARSAYILAN_CIKTI_D16)
    ap.add_argument("--tohum", type=int, default=42)
    args = ap.parse_args()

    d14, d15, d16 = args.d14_dizini, args.d15_dizini, args.cikti_dizini
    d16.mkdir(parents=True, exist_ok=True)

    mf = pd.read_csv(args.bolme_dizini / "manifest_tam_15t_3t.csv")
    klinik_df = pd.read_csv(args.bolme_dizini / "adnimerge_tam_klinik.csv").set_index("Subject ID")
    atn_df = atn_tablosu_olustur(mf)

    haric_k2 = {"MMSCORE", "MMSE", "CDRSB", "DX", "DIAGNOSIS", "label"}
    tum_num = [c for c in klinik_df.columns if pd.api.types.is_numeric_dtype(klinik_df[c])]
    k2_cols = [c for c in tum_num if c not in haric_k2]
    k3_cols = tum_num
    atn_cols = list(atn_df.columns)

    tum_sonuc = []
    tum_kalib = []
    tum_kirilim = []
    agirlik_ozeti = {}

    for gorev in ["smci_pmci", "uc_sinif"]:
        print(f"\n{'='*78}\n[ADIM 3] DENEY 16 BIRLESIK FUZYON & DENETIM: {gorev}\n{'='*78}", flush=True)
        cv_df, test_df, y_cv, y_te, n_sinif = bolme_yukle(gorev, args.bolme_dizini)
        val_kat = cv_df["val_kat"].values

        # Referanslar (D14 & D15)
        refs = [
            ("D14_Ref_ConvNeXt_MIL", d14 / f"oof_convnext_{gorev}.npy", d14 / f"test_convnext_{gorev}.npy"),
            ("D14_Ref_MedNet3D_Sym", d14 / f"oof_mednet_sym_{gorev}.npy", d14 / f"test_mednet_sym_{gorev}.npy"),
            ("D14_Ref_K4_Multimodal", d14 / f"oof_d14_{gorev}_K4_Tam_Multimodal_mRMR_CatBoost.npy", d14 / f"test_d14_{gorev}_K4_Tam_Multimodal_mRMR_CatBoost.npy"),
            ("D15_Ref_DeepTTA_Blend", d15 / f"oof_d15b_{gorev}_DeepTTA_Blend.npy", d15 / f"test_d15b_{gorev}_DeepTTA_Blend.npy"),
            ("D15_Ref_TB_Bayesyen", d15 / f"oof_d15b_{gorev}_TB_Bayesyen_MR_ATN.npy", d15 / f"test_d15b_{gorev}_TB_Bayesyen_MR_ATN.npy"),
            ("D15_Ref_K4_Kompakt", d15 / f"oof_d15b_{gorev}_D15B_K4_Kompakt_TamMultimodal.npy", d15 / f"test_d15b_{gorev}_D15B_K4_Kompakt_TamMultimodal.npy"),
        ]
        for ad, po, pt in refs:
            if po.exists() and pt.exists():
                ro, rt = np.load(po), np.load(pt)
                tum_sonuc.append(olasilik_satir_metrik(gorev, ad, y_cv, ro, y_te, rt, n_sinif))
                if ad in ("D14_Ref_ConvNeXt_MIL", "D15_Ref_K4_Kompakt"):
                    tum_kirilim.extend(altgrup_analizi(test_df, y_te, rt, y_cv, ro, n_sinif, gorev, ad))

        # Yeni Deney 16 tekil modelleri
        d16_specs = [
            ("D16_MTL3D_DualScale_FiLM", d16 / f"oof_mtl3d_film_{gorev}.npy", d16 / f"test_mtl3d_film_{gorev}.npy"),
            ("D16_ConvNeXt_MTLPlus_FiLM", d16 / f"oof_convnext_mtlplus_{gorev}.npy", d16 / f"test_convnext_mtlplus_{gorev}.npy"),
        ]
        if gorev == "smci_pmci":
            d16_specs.extend([
                ("D16_MTL3D_FiLM_ZeroShot", d16 / "oof_mtl3d_film_zeroshot_smci_pmci.npy", d16 / "test_mtl3d_film_zeroshot_smci_pmci.npy"),
                ("D16_ConvNeXt_MTLPlus_ZeroShot", d16 / "oof_convnext_mtlplus_zeroshot_smci_pmci.npy", d16 / "test_convnext_mtlplus_zeroshot_smci_pmci.npy"),
            ])

        new_oofs, new_tes, new_names = [], [], []
        for ad, po, pt in d16_specs:
            if po.exists() and pt.exists():
                po_a, pt_a = np.load(po), np.load(pt)
                new_oofs.append(po_a)
                new_tes.append(pt_a)
                new_names.append(ad)
                s = olasilik_satir_metrik(gorev, ad, y_cv, po_a, y_te, pt_a, n_sinif)
                tum_sonuc.append(s)
                print(f"  >> {ad:34s} | OOF F1={s['oof_f1']:.4f} AUC={s['oof_auc']:.4f} | Test F1={s['test_f1']:.4f} AUC={s['test_auc']:.4f} BAcc={s['test_bacc']:.4f}", flush=True)
                if ad in ("D16_MTL3D_DualScale_FiLM", "D16_ConvNeXt_MTLPlus_FiLM"):
                    tum_kirilim.extend(altgrup_analizi(test_df, y_te, pt_a, y_cv, po_a, n_sinif, gorev, ad))

        # 1) Sadece Deney 16 yeni mimarileri (MTL3D_FiLM + ConvNeXt_MTLPlus_FiLM)
        oof_new, te_new, w_new = _simplex_logit_blend_cv(new_oofs, new_tes, y_cv, val_kat, n_sinif)
        np.save(d16 / f"oof_d16_{gorev}_NewArch_Blend.npy", oof_new)
        np.save(d16 / f"test_d16_{gorev}_NewArch_Blend.npy", te_new)
        s_new = olasilik_satir_metrik(gorev, "D16_T0_NewArch_FiLM_Blend", y_cv, oof_new, y_te, te_new, n_sinif)
        tum_sonuc.append(s_new)
        tum_kalib.append(kalibrasyon_ve_konformal_analiz(gorev, "D16_T0_NewArch_FiLM_Blend", y_cv, oof_new, y_te, te_new, n_sinif))
        tum_kirilim.extend(altgrup_analizi(test_df, y_te, te_new, y_cv, oof_new, n_sinif, gorev, "D16_T0_NewArch_FiLM_Blend"))
        agirlik_ozeti[f"{gorev}_new"] = {n: round(float(w), 4) for n, w in zip(new_names, w_new)}
        print(f"  >> D16_T0_NewArch_FiLM_Blend          | OOF F1={s_new['oof_f1']:.4f} AUC={s_new['oof_auc']:.4f} | Test F1={s_new['test_f1']:.4f} AUC={s_new['test_auc']:.4f} BAcc={s_new['test_bacc']:.4f}", flush=True)

        # 2) Tum Tamamlayici MR Akislari (D16 Yeni FiLM Mimarileri + D15 TTA & VBM_V3)
        all_specs = list(d16_specs) + [
            ("D15_ConvNeXt_TTA", d15 / f"oof_convnext_tta_{gorev}.npy", d15 / f"test_convnext_tta_{gorev}.npy"),
            ("D15_MedNet3D_TTA", d15 / f"oof_mednet_sym_tta_{gorev}.npy", d15 / f"test_mednet_sym_tta_{gorev}.npy"),
        ]
        if gorev == "smci_pmci":
            all_specs.extend([
                ("D15_ConvNeXt_ZS", d15 / "oof_convnext_zeroshot_smci_pmci.npy", d15 / "test_convnext_zeroshot_smci_pmci.npy"),
                ("D15_VBM_V3_ZS", d15 / "oof_vbm_v3_zeroshot_smci_pmci.npy", d15 / "test_vbm_v3_zeroshot_smci_pmci.npy"),
            ])
        else:
            all_specs.append(("D15_VBM_V3", d15 / f"oof_vbm_v3_{gorev}.npy", d15 / f"test_vbm_v3_{gorev}.npy"))

        all_oofs, all_tes, all_names = [], [], []
        for ad, po, pt in all_specs:
            if po.exists() and pt.exists():
                all_oofs.append(np.load(po))
                all_tes.append(np.load(pt))
                all_names.append(ad)

        oof_sup, te_sup, w_sup = _simplex_logit_blend_cv(all_oofs, all_tes, y_cv, val_kat, n_sinif)
        np.save(d16 / f"oof_d16_{gorev}_SuperMRI_Blend.npy", oof_sup)
        np.save(d16 / f"test_d16_{gorev}_SuperMRI_Blend.npy", te_sup)
        s_sup = olasilik_satir_metrik(gorev, "D16_T0_SuperMRI_LogitBlend", y_cv, oof_sup, y_te, te_sup, n_sinif)
        tum_sonuc.append(s_sup)
        tum_kalib.append(kalibrasyon_ve_konformal_analiz(gorev, "D16_T0_SuperMRI_LogitBlend", y_cv, oof_sup, y_te, te_sup, n_sinif))
        tum_kirilim.extend(altgrup_analizi(test_df, y_te, te_sup, y_cv, oof_sup, n_sinif, gorev, "D16_T0_SuperMRI_LogitBlend"))
        agirlik_ozeti[f"{gorev}_super"] = {n: round(float(w), 4) for n, w in zip(all_names, w_sup)}
        print(f"  >> D16_T0_SuperMRI_LogitBlend         | OOF F1={s_sup['oof_f1']:.4f} AUC={s_sup['oof_auc']:.4f} | Test F1={s_sup['test_f1']:.4f} AUC={s_sup['test_auc']:.4f} BAcc={s_sup['test_bacc']:.4f}", flush=True)
        print(f"     Agirliklar: {agirlik_ozeti[f'{gorev}_super']}", flush=True)

        # 3) Eksiklik-Guvenli Bayesyen MR + AT(N) (Bilisel test YOK!)
        cv_sids = cv_df["Subject ID"].astype(str)
        te_sids = test_df["Subject ID"].astype(str)
        X_atn_cv = atn_df.reindex(cv_sids)[atn_cols].to_numpy(dtype=np.float32)
        X_atn_te = atn_df.reindex(te_sids)[atn_cols].to_numpy(dtype=np.float32)
        X_k2_cv = klinik_df.reindex(cv_sids)[k2_cols].to_numpy(dtype=np.float32)
        X_k2_te = klinik_df.reindex(te_sids)[k2_cols].to_numpy(dtype=np.float32)
        X_k3_cv = klinik_df.reindex(cv_sids)[k3_cols].to_numpy(dtype=np.float32)
        X_k3_te = klinik_df.reindex(te_sids)[k3_cols].to_numpy(dtype=np.float32)
        bag_oof = np.load(d15 / f"brainage_gap_oof_{gorev}.npy")[:, None]
        bag_te = np.load(d15 / f"brainage_gap_test_{gorev}.npy")[:, None]

        oof_tb, te_tb = _bayesyen_eksiklik_guvenli_atn(
            oof_sup, te_sup, X_atn_cv, X_atn_te, y_cv, val_kat, n_sinif, tohum=args.tohum
        )
        np.save(d16 / f"oof_d16_{gorev}_TB_Bayesyen_MR_ATN.npy", oof_tb)
        np.save(d16 / f"test_d16_{gorev}_TB_Bayesyen_MR_ATN.npy", te_tb)
        s_tb = olasilik_satir_metrik(gorev, "D16_TB_Bayesyen_SuperMRI_ATN", y_cv, oof_tb, y_te, te_tb, n_sinif)
        tum_sonuc.append(s_tb)
        tum_kalib.append(kalibrasyon_ve_konformal_analiz(gorev, "D16_TB_Bayesyen_SuperMRI_ATN", y_cv, oof_tb, y_te, te_tb, n_sinif))
        tum_kirilim.extend(altgrup_analizi(test_df, y_te, te_tb, y_cv, oof_tb, n_sinif, gorev, "D16_TB_Bayesyen_SuperMRI_ATN"))
        print(f"  >> D16_TB_Bayesyen_SuperMRI_ATN       | OOF F1={s_tb['oof_f1']:.4f} AUC={s_tb['oof_auc']:.4f} | Test F1={s_tb['test_f1']:.4f} AUC={s_tb['test_auc']:.4f} BAcc={s_tb['test_bacc']:.4f}", flush=True)

        # 4) Kompakt K2+AT(N) ve K4 Tam Multimodal
        X_mr_cv = np.hstack([_probs_to_logits(oof_new), _probs_to_logits(oof_sup), bag_oof])
        X_mr_te = np.hstack([_probs_to_logits(te_new), _probs_to_logits(te_sup), bag_te])

        for ad, Xc, Xt in [
            ("D16_K2_plus_ATN_Daireselliksiz", np.hstack([X_mr_cv, X_k2_cv, X_atn_cv]), np.hstack([X_mr_te, X_k2_te, X_atn_te])),
            ("D16_K4_Tam_Multimodal", np.hstack([X_mr_cv, X_k3_cv, X_atn_cv]), np.hstack([X_mr_te, X_k3_te, X_atn_te])),
        ]:
            oof_m, te_m = _kompakt_meta_cv(Xc, Xt, y_cv, val_kat, n_sinif, tohum=args.tohum)
            np.save(d16 / f"oof_d16_{gorev}_{ad}.npy", oof_m)
            np.save(d16 / f"test_d16_{gorev}_{ad}.npy", te_m)
            s_m = olasilik_satir_metrik(gorev, ad, y_cv, oof_m, y_te, te_m, n_sinif)
            tum_sonuc.append(s_m)
            tum_kalib.append(kalibrasyon_ve_konformal_analiz(gorev, ad, y_cv, oof_m, y_te, te_m, n_sinif))
            tum_kirilim.extend(altgrup_analizi(test_df, y_te, te_m, y_cv, oof_m, n_sinif, gorev, ad))
            print(f"  >> {ad:34s} | OOF F1={s_m['oof_f1']:.4f} AUC={s_m['oof_auc']:.4f} | Test F1={s_m['test_f1']:.4f} AUC={s_m['test_auc']:.4f} BAcc={s_m['test_bacc']:.4f}", flush=True)

    df_s = pd.DataFrame(tum_sonuc)
    df_k = pd.DataFrame(tum_kirilim)
    df_s.to_csv(d16 / "sonuc_deney16_tum.csv", index=False)
    df_k.to_csv(d16 / "altgrup_kirilimi_deney16.csv", index=False)
    (d16 / "kalibrasyon_ve_konformal_d16.json").write_text(
        json.dumps(tum_kalib, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (d16 / "simplex_agirliklari_d16.json").write_text(
        json.dumps(agirlik_ozeti, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Rapor uretimi
    df_m1 = pd.read_csv(d16 / "sonuc_adim1_mtl3d_film.csv") if (d16 / "sonuc_adim1_mtl3d_film.csv").exists() else pd.DataFrame()
    df_m2 = pd.read_csv(d16 / "sonuc_adim2_convnext_mtlplus.csv") if (d16 / "sonuc_adim2_convnext_mtlplus.csv").exists() else pd.DataFrame()

    md = [
        "# Deney 16 — Orta Efor / Yuksek Tavan Mimari Yukseltme Raporu (N=2.692)",
        "",
        "Tum egitimler ve degerlendirmeler Deney 14 & 15 ile **birebir ayni** 5-kat CV ve kilitli Test bolmeleri (`N=300` 3-sinif, `N=100` sMCI/pMCI) uzerinde sifir sizintiyla gerceklestirilmistir.",
        "",
        "## 1. Uygulanan 4 Mimari & Alan Genellemesi Yukseltmesi",
        "1. **`MTL3D_DualScale_FiLM` (Cift-Olcekli 3B Ag):** Dogal MNI cozunurlugunde bilateral MTL/hipokampus kirpimi `(4,40,44,64)` (ResSE3D) + Kuresel MedicalNet3D-ResNet18 `(4,48,56,48)` + `FiLM(Age, Age^2, Sex, TIV)` + Yardimci Brain-Age basligi + GPU Tarayici-Fizigi Alan Rastgelelestirme.",
        "2. **`ConvNeXt25D_MTLPlus_FiLM` (2.5D Kalin-Levha + Zoom-MTL):** 3-kesitli Gauss kalin levhalar (`8` tum-beyin + `6` 2.2x yakinlastirilmis bilateral MTL kesiti) + 2-baslikli Gated Attention MIL + kesit-dropout + `FiLM(Age, Age^2, Sex, TIV)` + Yardimci Brain-Age + GPU Tarayici-Fizigi Alan Rastgelelestirme.",
        "3. **Denek-Ayrik `sCN/cAD -> sMCI/pMCI` Transferi:** Her iki yeni mimaride `sMCI/pMCI` modeli `sCN/cAD` (0 ortak denek) agirliklarindan hem sifir-atis hem yumusak ince-ayar ile egitildi.",
        "4. **Birlesik Super-MR + Eksiklik-Guvenli Bayesyen AT(N) + Kalibrasyon & Konformal Cekimserlik.**",
        "",
        "## 2. Tekil Yeni Mimariler (`sCN/cAD`, `sMCI/pMCI`, `CN/MCI/AD`)",
        df_m1.to_markdown(index=False) if len(df_m1) else "",
        "",
        df_m2.to_markdown(index=False) if len(df_m2) else "",
        "",
        "## 3. Deney 14 vs Deney 15 vs Deney 16 — Tum Katmanlar Kiyaslamasi",
        df_s.to_markdown(index=False),
        "",
        "## 4. Alt-Grup Genelleme Denetimi (Yas >79 CN FP, 1.5T vs 3.0T, Uretici)",
        df_k.to_markdown(index=False),
        "",
        "## 5. Kalibrasyon (Temperature Scaling) ve Konformal Cekimserlik",
    ]
    for k in tum_kalib:
        c85 = k["secici_cekimserlik"].get("cov_85", {})
        c80 = k["secici_cekimserlik"].get("cov_80", {})
        cf = k["konformal_alpha010"]
        md.append(
            f"- **`[{k['gorev']}] {k['model']}`**: `T={k['T_opt']}`, ECE `{k['ece_oncesi']} -> {k['ece_sonrasi']}`, "
            f"Brier `{k['brier_oncesi']} -> {k['brier_sonrasi']}`, "
            f"@85%cov Test F1=`{c85.get('test_f1')}`, @80%cov Test F1=`{c80.get('test_f1')}`, "
            f"Konformal(%90) cov=`{cf['deneysel_kapsama']}`, tekil=`{cf['tekil_karar_orani']}` (acc=`{cf['tekil_karar_dogruluk']}`)"
        )

    rapor_yol = d16 / "SONUC_RAPORU_deney16.md"
    rapor_yol.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\n[TAMAM] Deney 16 raporu kaydedildi: {rapor_yol}", flush=True)
    print("\n--- YAS >79 & 1.5T/3.0T KIRILIMI (uc_sinif) ---")
    print(df_k[(df_k["gorev"] == "uc_sinif") & (df_k["kirilim"].isin(["Yas:>79", "Alan:1.5T", "Alan:3.0T"]))].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
