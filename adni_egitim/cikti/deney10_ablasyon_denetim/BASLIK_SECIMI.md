# Baslik sonucunun secimi: test ile mi, capraz dogrulama ile mi?

Uretildi: `adni_egitim/deneyler/deney10_ablasyon_denetim/cv_ile_sec.py` (yeni egitim yok; yalniz mevcut tablolar).

| Tablo | Metrik (OOF / test) | Testle secilen | OOF | Test | CV ile secilen | OOF | Test | Test farki |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| deney6_smci_pmci | OOF_AUC / Test_AUC | resnet50 (Transfer+ZeroShot Harman) [HIZASIZ] | 0.6395 | 0.6650 | uc_omurga_transfer_topluluk | 0.6795 | 0.6200 | -0.0450 |
| deney7_3sinif | OOF_BF1 / Test_F1 | K2_MRI_Demo_APOE4_NoroPsik | 0.8642 | 0.7980 | K2_MRI_Demo_APOE4_NoroPsik | 0.8642 | 0.7980 | +0.0000 |
| deney7_smci_pmci | OOF_AUC / Test_AUC | Yalniz_Klinik_K2 | 0.7996 | 0.8050 | K2_MRI_Demo_APOE4_NoroPsik | 0.8024 | 0.7850 | -0.0200 |
| deney8_3sinif | OOF_BF1 / Test_F1 | GM_Kovaryat_3Model_Topluluk | 0.4528 | 0.5692 | Yalniz_MR_Super_Topluluk_GM_plus_T1 | 0.4997 | 0.5524 | -0.0168 |
| deney8_smci_pmci | OOF_AUC / Test_AUC | VBM_GM_Artik_SVM_ZeroShot | 0.6800 | 0.6975 | VBM_GM_Artik_SVM_Harman | 0.6871 | 0.6525 | -0.0450 |
| deney9_3sinif | OOF_BF1 / Test_F1 | K2_GM_MR_Demo_APOE4_NoroPsik | 0.8565 | 0.8098 | K2_GM_MR_Demo_APOE4_NoroPsik | 0.8565 | 0.8098 | +0.0000 |
| deney9_smci_pmci | OOF_AUC / Test_AUC | Yalniz_Klinik_K2 | 0.7996 | 0.8050 | K3_GM_Tam_Multimodal | 0.8043 | 0.7725 | -0.0325 |

Okuma: "Test farki" = CV ile secilen satirin test skoru - testle secilen satirin test skoru.
Negatif deger, bugunku baslik sayisinin o kadar iyimser oldugunu gosterir.
[HIZASIZ] = Deney 6 harman satiri (OOF'u hizasiz dizilerden hesaplanmis); [DONGUSEL] = tani olcutuyle ortusen degiskenler.
