# ADNI Eğitim Çıktıları — Deney İndeksi

> **Kural:** Yapılan her eğitim denemesi, görev değişikliği ve ablasyon mutlaka bu dizin altında yeni bir `deney<N>_<aciklama>/` klasöründe tutulur; eski deney klasörlerinin üzerine yazılmaz.

| Klasör | Denek / Görev | Ön İşleme & Mimari | Durum |
| --- | --- | --- | --- |
| `deney1_100denek_3sinif_v1/` | 100 denek, 3 sınıf (`CN/MCI/AD`) | v1 (kafatası soymasız), 7 model | Tamamlandı |
| `deney2_160denek_ikili_v2/` | 160 denek (`80 CN + 80 AD`), ikili | v2 (kafa içi soyma + B1 düzeltme), 7 model | Tamamlandı |
| `deney3_240denek_3sinif_v2/` | 240 denek (`80/80/80`), 3 sınıf | v2 (kafa içi soyma + tek havuz MIL), 7 model | Tamamlandı |
| `deney4_492denek_3sinif_v3/` | 492 denek (`164/164/164`), 3 sınıf | v3 (ayrı 3-düzlem dikkat, 3 ön eğitimli model) | Tamamlandı |
| `deney5_714denek_mni_v4/` | 714 denek (`624 CV / 90 Test`), 3 sınıf | v4 (12-DOF MNI afin kayıt + Nyúl + Hipokampal MIL + Yaş/Morfometri FiLM + Sıralı Kayıp) | Tamamlandı (`efficientnet_b0 (Val-Kalibre Topluluk)` Test F1: `0.5123`) |
| `deney6_smci_pmci_mni_v4/` | Longitudinal (DXSUM): Faz 1 `sCN/cAD` (287) → hedef `sMCI/pMCI` (282: 242 CV / 40 Test) | v4 MNI + sCN/cAD transfer (en iyi test: `resnet50 Transfer+ZeroShot Harman` AUC `0.6650`, F1 `0.5683`; 3-omurga transfer topluluğu OOF AUC `0.6795`, test AUC `0.6200`) | Tamamlandı |
| `deney7_adnimerge_multimodal_v5/` | `ADNIMERGE2` Multimodal (`sMCI/pMCI` + `CN/MCI/AD`) | 4-katmanli ablasyon + E2E FiLM (`tab=38`) (`sMCI/pMCI`: `Yalniz_Klinik_K2` AUC `0.8050`, `3-sinif K2`: F1 `0.7980`) | Tamamlandı |
| `deney8_gm_kovaryat_v6/` | Yalniz-MR GM+Kovaryat (`sCN/cAD`, `sMCI/pMCI`, `CN/MCI/AD`) | Bayesyen GMM-MRF + CN kovaryat artigi + VBM-SVM + GMResAtt3D + MIL-3ch (`sMCI/pMCI`: `VBM_GM_Artik_SVM_ZeroShot` AUC `0.6975`, `3-sinif`: `GM_Kovaryat_3Model_Topluluk` F1 `0.5692`) | Tamamlandı |
| `deney9_gm_multimodal_v7/` | Nihai Birlesik (`Deney 8 GM+Kovaryat` + `Deney 7 ADNIMERGE2`) | GM+CSF artik + 36 ROI + ADNIMERGE2 + E2E 3ch-MIL FiLM (`sMCI/pMCI`: `Yalniz_Klinik_K2` AUC `0.8050`, `3-sinif K2`: `K2_GM_MR_Demo_APOE4_NoroPsik` F1 `0.8098`) | Tamamlandı |

- Hata ve Tahmin Analizi (492 vs 240): `HATA_ANALIZI_RAPORU.md` ve `hata_analizi_paneli.png`
- Veri ve Mimari Ölçekleme Kıyaslaması: `VERI_OLCEKLEME_KIYASI.md`
