# Deney 16 — Orta Efor / Yuksek Tavan Mimari Yukseltme Raporu (N=2.692)

Tum egitimler ve degerlendirmeler Deney 14 & 15 ile **birebir ayni** 5-kat CV ve kilitli Test bolmeleri (`N=300` 3-sinif, `N=100` sMCI/pMCI) uzerinde sifir sizintiyla gerceklestirilmistir.

## 1. Uygulanan 4 Mimari & Alan Genellemesi Yukseltmesi
1. **`MTL3D_DualScale_FiLM` (Cift-Olcekli 3B Ag):** Dogal MNI cozunurlugunde bilateral MTL/hipokampus kirpimi `(4,40,44,64)` (ResSE3D) + Kuresel MedicalNet3D-ResNet18 `(4,48,56,48)` + `FiLM(Age, Age^2, Sex, TIV)` + Yardimci Brain-Age basligi + GPU Tarayici-Fizigi Alan Rastgelelestirme.
2. **`ConvNeXt25D_MTLPlus_FiLM` (2.5D Kalin-Levha + Zoom-MTL):** 3-kesitli Gauss kalin levhalar (`8` tum-beyin + `6` 2.2x yakinlastirilmis bilateral MTL kesiti) + 2-baslikli Gated Attention MIL + kesit-dropout + `FiLM(Age, Age^2, Sex, TIV)` + Yardimci Brain-Age + GPU Tarayici-Fizigi Alan Rastgelelestirme.
3. **Denek-Ayrik `sCN/cAD -> sMCI/pMCI` Transferi:** Her iki yeni mimaride `sMCI/pMCI` modeli `sCN/cAD` (0 ortak denek) agirliklarindan hem sifir-atis hem yumusak ince-ayar ile egitildi.
4. **Birlesik Super-MR + Eksiklik-Guvenli Bayesyen AT(N) + Kalibrasyon & Konformal Cekimserlik.**

## 2. Tekil Yeni Mimariler (`sCN/cAD`, `sMCI/pMCI`, `CN/MCI/AD`)
| gorev     | model                         |   oof_f1 |   oof_auc |   oof_bacc |   test_f1 |   test_auc |   test_bacc |
|:----------|:------------------------------|---------:|----------:|-----------:|----------:|-----------:|------------:|
| scn_cad   | MTL3D_DualScale_FiLM          |   0.8746 |    0.9462 |     0.8863 |  nan      |   nan      |    nan      |
| smci_pmci | MTL3D_DualScale_FiLM_ZeroShot |   0.7015 |    0.7464 |     0.7016 |    0.6779 |     0.6884 |      0.68   |
| smci_pmci | MTL3D_DualScale_FiLM          |   0.6854 |    0.7386 |     0.6885 |    0.67   |     0.7072 |      0.67   |
| uc_sinif  | MTL3D_DualScale_FiLM          |   0.5986 |    0.7279 |     0.6095 |    0.59   |     0.7653 |      0.5967 |

| gorev     | model                             |   oof_f1 |   oof_auc |   oof_bacc |   test_f1 |   test_auc |   test_bacc |
|:----------|:----------------------------------|---------:|----------:|-----------:|----------:|-----------:|------------:|
| scn_cad   | ConvNeXt25D_MTLPlus_FiLM          |   0.8833 |    0.9496 |     0.8914 |  nan      |   nan      |    nan      |
| smci_pmci | ConvNeXt25D_MTLPlus_FiLM_ZeroShot |   0.7254 |    0.776  |     0.7258 |    0.7093 |     0.74   |      0.71   |
| smci_pmci | ConvNeXt25D_MTLPlus_FiLM          |   0.6916 |    0.7477 |     0.6927 |    0.6847 |     0.7336 |      0.69   |
| uc_sinif  | ConvNeXt25D_MTLPlus_FiLM          |   0.5789 |    0.7351 |     0.5803 |    0.5748 |     0.7718 |      0.5833 |

## 3. Deney 14 vs Deney 15 vs Deney 16 — Tum Katmanlar Kiyaslamasi
| gorev     | model                          |   oof_f1 |   oof_auc |   oof_bacc |   test_f1 |   test_auc |   test_bacc |
|:----------|:-------------------------------|---------:|----------:|-----------:|----------:|-----------:|------------:|
| smci_pmci | D14_Ref_ConvNeXt_MIL           |   0.67   |    0.7033 |     0.6701 |    0.627  |     0.7108 |      0.63   |
| smci_pmci | D14_Ref_MedNet3D_Sym           |   0.6002 |    0.6242 |     0.6003 |    0.6162 |     0.6912 |      0.62   |
| smci_pmci | D14_Ref_K4_Multimodal          |   0.7803 |    0.8434 |     0.7803 |    0.7599 |     0.8292 |      0.76   |
| smci_pmci | D15_Ref_DeepTTA_Blend          |   0.7071 |    0.76   |     0.7071 |    0.6697 |     0.69   |      0.67   |
| smci_pmci | D15_Ref_TB_Bayesyen            |   0.7642 |    0.8245 |     0.7645 |    0.7093 |     0.744  |      0.71   |
| smci_pmci | D15_Ref_K4_Kompakt             |   0.7818 |    0.8628 |     0.7827 |    0.7374 |     0.818  |      0.74   |
| smci_pmci | D16_MTL3D_DualScale_FiLM       |   0.6854 |    0.7386 |     0.6885 |    0.67   |     0.7072 |      0.67   |
| smci_pmci | D16_ConvNeXt_MTLPlus_FiLM      |   0.6916 |    0.7477 |     0.6927 |    0.6847 |     0.7336 |      0.69   |
| smci_pmci | D16_MTL3D_FiLM_ZeroShot        |   0.7015 |    0.7464 |     0.7016 |    0.6779 |     0.6884 |      0.68   |
| smci_pmci | D16_ConvNeXt_MTLPlus_ZeroShot  |   0.7254 |    0.776  |     0.7258 |    0.7093 |     0.74   |      0.71   |
| smci_pmci | D16_T0_NewArch_FiLM_Blend      |   0.7138 |    0.7682 |     0.7141 |    0.7093 |     0.7384 |      0.71   |
| smci_pmci | D16_T0_SuperMRI_LogitBlend     |   0.7104 |    0.7677 |     0.7104 |    0.719  |     0.7312 |      0.72   |
| smci_pmci | D16_TB_Bayesyen_SuperMRI_ATN   |   0.765  |    0.8279 |     0.765  |    0.7293 |     0.764  |      0.73   |
| smci_pmci | D16_K2_plus_ATN_Daireselliksiz |   0.7752 |    0.8526 |     0.7759 |    0.7681 |     0.8228 |      0.77   |
| smci_pmci | D16_K4_Tam_Multimodal          |   0.7785 |    0.8605 |     0.7784 |    0.74   |     0.8276 |      0.74   |
| uc_sinif  | D14_Ref_ConvNeXt_MIL           |   0.5699 |    0.7112 |     0.5862 |    0.586  |     0.7628 |      0.5967 |
| uc_sinif  | D14_Ref_MedNet3D_Sym           |   0.5199 |    0.6639 |     0.5226 |    0.5335 |     0.7071 |      0.54   |
| uc_sinif  | D14_Ref_K4_Multimodal          |   0.8879 |    0.9751 |     0.8864 |    0.8764 |     0.974  |      0.8767 |
| uc_sinif  | D15_Ref_DeepTTA_Blend          |   0.5874 |    0.7152 |     0.5908 |    0.5913 |     0.7554 |      0.5967 |
| uc_sinif  | D15_Ref_TB_Bayesyen            |   0.6191 |    0.7578 |     0.6245 |    0.5847 |     0.7891 |      0.59   |
| uc_sinif  | D15_Ref_K4_Kompakt             |   0.8947 |    0.9817 |     0.8945 |    0.8802 |     0.976  |      0.88   |
| uc_sinif  | D16_MTL3D_DualScale_FiLM       |   0.5986 |    0.7279 |     0.6095 |    0.59   |     0.7653 |      0.5967 |
| uc_sinif  | D16_ConvNeXt_MTLPlus_FiLM      |   0.5789 |    0.7351 |     0.5803 |    0.5748 |     0.7718 |      0.5833 |
| uc_sinif  | D16_T0_NewArch_FiLM_Blend      |   0.6016 |    0.7352 |     0.5996 |    0.5976 |     0.7718 |      0.5933 |
| uc_sinif  | D16_T0_SuperMRI_LogitBlend     |   0.6093 |    0.7428 |     0.6068 |    0.5837 |     0.7654 |      0.58   |
| uc_sinif  | D16_TB_Bayesyen_SuperMRI_ATN   |   0.631  |    0.7749 |     0.6309 |    0.6274 |     0.8012 |      0.6233 |
| uc_sinif  | D16_K2_plus_ATN_Daireselliksiz |   0.8421 |    0.9514 |     0.8418 |    0.8442 |     0.9554 |      0.8433 |
| uc_sinif  | D16_K4_Tam_Multimodal          |   0.8978 |    0.9827 |     0.898  |    0.8767 |     0.9765 |      0.8767 |

## 4. Alt-Grup Genelleme Denetimi (Yas >79 CN FP, 1.5T vs 3.0T, Uretici)
| gorev     | model                          | kirilim         |   n |   test_f1 |   test_auc |   test_bacc |   cn_to_mci_ad_fp |
|:----------|:-------------------------------|:----------------|----:|----------:|-----------:|------------:|------------------:|
| smci_pmci | D14_Ref_ConvNeXt_MIL           | Alan:1.5T       |  44 |    0.5637 |     0.6069 |      0.5828 |          nan      |
| smci_pmci | D14_Ref_ConvNeXt_MIL           | Alan:3.0T       |  56 |    0.5333 |     0.6939 |      0.5333 |          nan      |
| smci_pmci | D14_Ref_ConvNeXt_MIL           | Uretici:GE      |  25 |    0.5921 |     0.5694 |      0.6111 |          nan      |
| smci_pmci | D14_Ref_ConvNeXt_MIL           | Uretici:PHILIPS |  17 |    0.5296 |     0.7571 |      0.5429 |          nan      |
| smci_pmci | D14_Ref_ConvNeXt_MIL           | Uretici:SIEMENS |  58 |    0.6033 |     0.7145 |      0.6075 |          nan      |
| smci_pmci | D14_Ref_ConvNeXt_MIL           | Yas:73-79       |  28 |    0.5204 |     0.6103 |      0.5256 |          nan      |
| smci_pmci | D14_Ref_ConvNeXt_MIL           | Yas:<73         |  48 |    0.7281 |     0.8    |      0.7278 |          nan      |
| smci_pmci | D14_Ref_ConvNeXt_MIL           | Yas:>79         |  24 |    0.4991 |     0.7014 |      0.5417 |          nan      |
| smci_pmci | D15_Ref_K4_Kompakt             | Alan:1.5T       |  44 |    0.7261 |     0.8138 |      0.7299 |          nan      |
| smci_pmci | D15_Ref_K4_Kompakt             | Alan:3.0T       |  56 |    0.6778 |     0.7755 |      0.6714 |          nan      |
| smci_pmci | D15_Ref_K4_Kompakt             | Uretici:GE      |  25 |    0.8162 |     0.9306 |      0.8021 |          nan      |
| smci_pmci | D15_Ref_K4_Kompakt             | Uretici:PHILIPS |  17 |    0.7167 |     0.8571 |      0.7143 |          nan      |
| smci_pmci | D15_Ref_K4_Kompakt             | Uretici:SIEMENS |  58 |    0.6758 |     0.7503 |      0.6786 |          nan      |
| smci_pmci | D15_Ref_K4_Kompakt             | Yas:73-79       |  28 |    0.6782 |     0.7231 |      0.6795 |          nan      |
| smci_pmci | D15_Ref_K4_Kompakt             | Yas:<73         |  48 |    0.7857 |     0.8974 |      0.7861 |          nan      |
| smci_pmci | D15_Ref_K4_Kompakt             | Yas:>79         |  24 |    0.7037 |     0.7639 |      0.7083 |          nan      |
| smci_pmci | D16_MTL3D_DualScale_FiLM       | Alan:1.5T       |  44 |    0.6527 |     0.6598 |      0.6471 |          nan      |
| smci_pmci | D16_MTL3D_DualScale_FiLM       | Alan:3.0T       |  56 |    0.6017 |     0.6694 |      0.6    |          nan      |
| smci_pmci | D16_MTL3D_DualScale_FiLM       | Uretici:GE      |  25 |    0.5714 |     0.6389 |      0.5729 |          nan      |
| smci_pmci | D16_MTL3D_DualScale_FiLM       | Uretici:PHILIPS |  17 |    0.4711 |     0.6571 |      0.5214 |          nan      |
| smci_pmci | D16_MTL3D_DualScale_FiLM       | Uretici:SIEMENS |  58 |    0.7061 |     0.7348 |      0.7067 |          nan      |
| smci_pmci | D16_MTL3D_DualScale_FiLM       | Yas:73-79       |  28 |    0.641  |     0.5795 |      0.641  |          nan      |
| smci_pmci | D16_MTL3D_DualScale_FiLM       | Yas:<73         |  48 |    0.6571 |     0.7896 |      0.6609 |          nan      |
| smci_pmci | D16_MTL3D_DualScale_FiLM       | Yas:>79         |  24 |    0.6951 |     0.7639 |      0.7083 |          nan      |
| smci_pmci | D16_ConvNeXt_MTLPlus_FiLM      | Alan:1.5T       |  44 |    0.5637 |     0.6943 |      0.5828 |          nan      |
| smci_pmci | D16_ConvNeXt_MTLPlus_FiLM      | Alan:3.0T       |  56 |    0.6631 |     0.6925 |      0.6667 |          nan      |
| smci_pmci | D16_ConvNeXt_MTLPlus_FiLM      | Uretici:GE      |  25 |    0.5    |     0.7083 |      0.5556 |          nan      |
| smci_pmci | D16_ConvNeXt_MTLPlus_FiLM      | Uretici:PHILIPS |  17 |    0.664  |     0.7857 |      0.6643 |          nan      |
| smci_pmci | D16_ConvNeXt_MTLPlus_FiLM      | Uretici:SIEMENS |  58 |    0.6882 |     0.7324 |      0.6977 |          nan      |
| smci_pmci | D16_ConvNeXt_MTLPlus_FiLM      | Yas:73-79       |  28 |    0.5625 |     0.5282 |      0.5641 |          nan      |
| smci_pmci | D16_ConvNeXt_MTLPlus_FiLM      | Yas:<73         |  48 |    0.7913 |     0.8157 |      0.7948 |          nan      |
| smci_pmci | D16_ConvNeXt_MTLPlus_FiLM      | Yas:>79         |  24 |    0.5901 |     0.8194 |      0.625  |          nan      |
| smci_pmci | D16_T0_NewArch_FiLM_Blend      | Alan:1.5T       |  44 |    0.6725 |     0.7379 |      0.6644 |          nan      |
| smci_pmci | D16_T0_NewArch_FiLM_Blend      | Alan:3.0T       |  56 |    0.6791 |     0.702  |      0.681  |          nan      |
| smci_pmci | D16_T0_NewArch_FiLM_Blend      | Uretici:GE      |  25 |    0.6362 |     0.7361 |      0.6354 |          nan      |
| smci_pmci | D16_T0_NewArch_FiLM_Blend      | Uretici:PHILIPS |  17 |    0.664  |     0.8    |      0.6643 |          nan      |
| smci_pmci | D16_T0_NewArch_FiLM_Blend      | Uretici:SIEMENS |  58 |    0.7068 |     0.7348 |      0.7091 |          nan      |
| smci_pmci | D16_T0_NewArch_FiLM_Blend      | Yas:73-79       |  28 |    0.5303 |     0.559  |      0.5308 |          nan      |
| smci_pmci | D16_T0_NewArch_FiLM_Blend      | Yas:<73         |  48 |    0.8118 |     0.8313 |      0.8113 |          nan      |
| smci_pmci | D16_T0_NewArch_FiLM_Blend      | Yas:>79         |  24 |    0.6951 |     0.7708 |      0.7083 |          nan      |
| smci_pmci | D16_T0_SuperMRI_LogitBlend     | Alan:1.5T       |  44 |    0.727  |     0.7126 |      0.7149 |          nan      |
| smci_pmci | D16_T0_SuperMRI_LogitBlend     | Alan:3.0T       |  56 |    0.6631 |     0.7048 |      0.6667 |          nan      |
| smci_pmci | D16_T0_SuperMRI_LogitBlend     | Uretici:GE      |  25 |    0.6711 |     0.7222 |      0.6667 |          nan      |
| smci_pmci | D16_T0_SuperMRI_LogitBlend     | Uretici:PHILIPS |  17 |    0.664  |     0.8714 |      0.6643 |          nan      |
| smci_pmci | D16_T0_SuperMRI_LogitBlend     | Uretici:SIEMENS |  58 |    0.7068 |     0.7145 |      0.7091 |          nan      |
| smci_pmci | D16_T0_SuperMRI_LogitBlend     | Yas:73-79       |  28 |    0.5625 |     0.5795 |      0.5641 |          nan      |
| smci_pmci | D16_T0_SuperMRI_LogitBlend     | Yas:<73         |  48 |    0.8118 |     0.84   |      0.8113 |          nan      |
| smci_pmci | D16_T0_SuperMRI_LogitBlend     | Yas:>79         |  24 |    0.6951 |     0.7292 |      0.7083 |          nan      |
| smci_pmci | D16_TB_Bayesyen_SuperMRI_ATN   | Alan:1.5T       |  44 |    0.7135 |     0.754  |      0.6989 |          nan      |
| smci_pmci | D16_TB_Bayesyen_SuperMRI_ATN   | Alan:3.0T       |  56 |    0.673  |     0.702  |      0.6714 |          nan      |
| smci_pmci | D16_TB_Bayesyen_SuperMRI_ATN   | Uretici:GE      |  25 |    0.6711 |     0.8194 |      0.6667 |          nan      |
| smci_pmci | D16_TB_Bayesyen_SuperMRI_ATN   | Uretici:PHILIPS |  17 |    0.7424 |     0.7571 |      0.7357 |          nan      |
| smci_pmci | D16_TB_Bayesyen_SuperMRI_ATN   | Uretici:SIEMENS |  58 |    0.7061 |     0.7276 |      0.7067 |          nan      |
| smci_pmci | D16_TB_Bayesyen_SuperMRI_ATN   | Yas:73-79       |  28 |    0.5942 |     0.5436 |      0.5974 |          nan      |
| smci_pmci | D16_TB_Bayesyen_SuperMRI_ATN   | Yas:<73         |  48 |    0.8536 |     0.8522 |      0.853  |          nan      |
| smci_pmci | D16_TB_Bayesyen_SuperMRI_ATN   | Yas:>79         |  24 |    0.619  |     0.8056 |      0.625  |          nan      |
| smci_pmci | D16_K2_plus_ATN_Daireselliksiz | Alan:1.5T       |  44 |    0.7977 |     0.8368 |      0.7977 |          nan      |
| smci_pmci | D16_K2_plus_ATN_Daireselliksiz | Alan:3.0T       |  56 |    0.6778 |     0.7728 |      0.6714 |          nan      |
| smci_pmci | D16_K2_plus_ATN_Daireselliksiz | Uretici:GE      |  25 |    0.9132 |     0.9722 |      0.9132 |          nan      |
| smci_pmci | D16_K2_plus_ATN_Daireselliksiz | Uretici:PHILIPS |  17 |    0.7167 |     0.8571 |      0.7143 |          nan      |
| smci_pmci | D16_K2_plus_ATN_Daireselliksiz | Uretici:SIEMENS |  58 |    0.6997 |     0.7563 |      0.6995 |          nan      |
| smci_pmci | D16_K2_plus_ATN_Daireselliksiz | Yas:73-79       |  28 |    0.641  |     0.6974 |      0.641  |          nan      |
| smci_pmci | D16_K2_plus_ATN_Daireselliksiz | Yas:<73         |  48 |    0.8286 |     0.9113 |      0.8278 |          nan      |
| smci_pmci | D16_K2_plus_ATN_Daireselliksiz | Yas:>79         |  24 |    0.7884 |     0.7708 |      0.7917 |          nan      |
| smci_pmci | D16_K4_Tam_Multimodal          | Alan:1.5T       |  44 |    0.7486 |     0.8322 |      0.7322 |          nan      |
| smci_pmci | D16_K4_Tam_Multimodal          | Alan:3.0T       |  56 |    0.6569 |     0.7878 |      0.6524 |          nan      |
| smci_pmci | D16_K4_Tam_Multimodal          | Uretici:GE      |  25 |    0.8571 |     0.9444 |      0.8333 |          nan      |
| smci_pmci | D16_K4_Tam_Multimodal          | Uretici:PHILIPS |  17 |    0.7167 |     0.8857 |      0.7143 |          nan      |
| smci_pmci | D16_K4_Tam_Multimodal          | Uretici:SIEMENS |  58 |    0.6715 |     0.7658 |      0.672  |          nan      |
| smci_pmci | D16_K4_Tam_Multimodal          | Yas:73-79       |  28 |    0.6354 |     0.7128 |      0.6359 |          nan      |
| smci_pmci | D16_K4_Tam_Multimodal          | Yas:<73         |  48 |    0.8322 |     0.9096 |      0.8313 |          nan      |
| smci_pmci | D16_K4_Tam_Multimodal          | Yas:>79         |  24 |    0.6667 |     0.7917 |      0.6667 |          nan      |
| uc_sinif  | D14_Ref_ConvNeXt_MIL           | Alan:1.5T       | 107 |    0.6068 |     0.7707 |      0.5912 |            0.5652 |
| uc_sinif  | D14_Ref_ConvNeXt_MIL           | Alan:3.0T       | 193 |    0.5374 |     0.7597 |      0.5551 |            0.1299 |
| uc_sinif  | D14_Ref_ConvNeXt_MIL           | Uretici:GE      |  57 |    0.7318 |     0.8235 |      0.7058 |            0.3    |
| uc_sinif  | D14_Ref_ConvNeXt_MIL           | Uretici:PHILIPS |  39 |    0.4883 |     0.7386 |      0.5147 |            0.2941 |
| uc_sinif  | D14_Ref_ConvNeXt_MIL           | Uretici:SIEMENS | 204 |    0.559  |     0.7494 |      0.5711 |            0.2055 |
| uc_sinif  | D14_Ref_ConvNeXt_MIL           | Yas:73-79       |  77 |    0.5765 |     0.7565 |      0.5718 |            0.3846 |
| uc_sinif  | D14_Ref_ConvNeXt_MIL           | Yas:<73         | 152 |    0.5843 |     0.7807 |      0.5957 |            0.0656 |
| uc_sinif  | D14_Ref_ConvNeXt_MIL           | Yas:>79         |  71 |    0.4908 |     0.7035 |      0.4864 |            0.6923 |
| uc_sinif  | D15_Ref_K4_Kompakt             | Alan:1.5T       | 107 |    0.9426 |     0.9936 |      0.9415 |            0      |
| uc_sinif  | D15_Ref_K4_Kompakt             | Alan:3.0T       | 193 |    0.841  |     0.9649 |      0.837  |            0.0649 |
| uc_sinif  | D15_Ref_K4_Kompakt             | Uretici:GE      |  57 |    0.9257 |     0.9878 |      0.9236 |            0      |
| uc_sinif  | D15_Ref_K4_Kompakt             | Uretici:PHILIPS |  39 |    0.8719 |     0.9769 |      0.8655 |            0.1176 |
| uc_sinif  | D15_Ref_K4_Kompakt             | Uretici:SIEMENS | 204 |    0.8648 |     0.972  |      0.8642 |            0.0411 |
| uc_sinif  | D15_Ref_K4_Kompakt             | Yas:73-79       |  77 |    0.9088 |     0.986  |      0.9082 |            0.0385 |
| uc_sinif  | D15_Ref_K4_Kompakt             | Yas:<73         | 152 |    0.8998 |     0.979  |      0.8939 |            0.0492 |
| uc_sinif  | D15_Ref_K4_Kompakt             | Yas:>79         |  71 |    0.8127 |     0.947  |      0.8127 |            0.0769 |
| uc_sinif  | D16_MTL3D_DualScale_FiLM       | Alan:1.5T       | 107 |    0.525  |     0.7434 |      0.5146 |            0.6522 |
| uc_sinif  | D16_MTL3D_DualScale_FiLM       | Alan:3.0T       | 193 |    0.5913 |     0.7728 |      0.5968 |            0.1558 |
| uc_sinif  | D16_MTL3D_DualScale_FiLM       | Uretici:GE      |  57 |    0.603  |     0.7805 |      0.5689 |            0.5    |
| uc_sinif  | D16_MTL3D_DualScale_FiLM       | Uretici:PHILIPS |  39 |    0.5778 |     0.7647 |      0.5839 |            0.3529 |
| uc_sinif  | D16_MTL3D_DualScale_FiLM       | Uretici:SIEMENS | 204 |    0.578  |     0.7606 |      0.5869 |            0.2192 |
| uc_sinif  | D16_MTL3D_DualScale_FiLM       | Yas:73-79       |  77 |    0.5244 |     0.7215 |      0.5205 |            0.3846 |
| uc_sinif  | D16_MTL3D_DualScale_FiLM       | Yas:<73         | 152 |    0.6149 |     0.7972 |      0.6189 |            0.0984 |
| uc_sinif  | D16_MTL3D_DualScale_FiLM       | Yas:>79         |  71 |    0.4604 |     0.71   |      0.4688 |            0.8462 |
| uc_sinif  | D16_ConvNeXt_MTLPlus_FiLM      | Alan:1.5T       | 107 |    0.5239 |     0.7548 |      0.515  |            0.5652 |
| uc_sinif  | D16_ConvNeXt_MTLPlus_FiLM      | Alan:3.0T       | 193 |    0.571  |     0.7795 |      0.5821 |            0.0909 |
| uc_sinif  | D16_ConvNeXt_MTLPlus_FiLM      | Uretici:GE      |  57 |    0.5941 |     0.8243 |      0.5936 |            0.3    |
| uc_sinif  | D16_ConvNeXt_MTLPlus_FiLM      | Uretici:PHILIPS |  39 |    0.5465 |     0.7882 |      0.5819 |            0.2353 |
| uc_sinif  | D16_ConvNeXt_MTLPlus_FiLM      | Uretici:SIEMENS | 204 |    0.5728 |     0.7577 |      0.5799 |            0.1781 |
| uc_sinif  | D16_ConvNeXt_MTLPlus_FiLM      | Yas:73-79       |  77 |    0.6299 |     0.8037 |      0.6231 |            0.3077 |
| uc_sinif  | D16_ConvNeXt_MTLPlus_FiLM      | Yas:<73         | 152 |    0.5371 |     0.7873 |      0.552  |            0.0492 |
| uc_sinif  | D16_ConvNeXt_MTLPlus_FiLM      | Yas:>79         |  71 |    0.4608 |     0.6809 |      0.4586 |            0.6923 |
| uc_sinif  | D16_T0_NewArch_FiLM_Blend      | Alan:1.5T       | 107 |    0.5104 |     0.7485 |      0.5078 |            0.7826 |
| uc_sinif  | D16_T0_NewArch_FiLM_Blend      | Alan:3.0T       | 193 |    0.5974 |     0.7821 |      0.5943 |            0.2208 |
| uc_sinif  | D16_T0_NewArch_FiLM_Blend      | Uretici:GE      |  57 |    0.535  |     0.795  |      0.5272 |            0.8    |
| uc_sinif  | D16_T0_NewArch_FiLM_Blend      | Uretici:PHILIPS |  39 |    0.628  |     0.7741 |      0.6284 |            0.3529 |
| uc_sinif  | D16_T0_NewArch_FiLM_Blend      | Uretici:SIEMENS | 204 |    0.5759 |     0.7654 |      0.574  |            0.2877 |
| uc_sinif  | D16_T0_NewArch_FiLM_Blend      | Yas:73-79       |  77 |    0.5551 |     0.752  |      0.5456 |            0.5385 |
| uc_sinif  | D16_T0_NewArch_FiLM_Blend      | Yas:<73         | 152 |    0.6178 |     0.8015 |      0.6153 |            0.1475 |
| uc_sinif  | D16_T0_NewArch_FiLM_Blend      | Yas:>79         |  71 |    0.4284 |     0.7008 |      0.4457 |            0.9231 |
| uc_sinif  | D16_T0_SuperMRI_LogitBlend     | Alan:1.5T       | 107 |    0.5085 |     0.7554 |      0.5006 |            0.7391 |
| uc_sinif  | D16_T0_SuperMRI_LogitBlend     | Alan:3.0T       | 193 |    0.5832 |     0.7665 |      0.5791 |            0.2468 |
| uc_sinif  | D16_T0_SuperMRI_LogitBlend     | Uretici:GE      |  57 |    0.5661 |     0.8018 |      0.543  |            0.7    |
| uc_sinif  | D16_T0_SuperMRI_LogitBlend     | Uretici:PHILIPS |  39 |    0.5446 |     0.7539 |      0.5447 |            0.4706 |
| uc_sinif  | D16_T0_SuperMRI_LogitBlend     | Uretici:SIEMENS | 204 |    0.5753 |     0.7562 |      0.574  |            0.2877 |
| uc_sinif  | D16_T0_SuperMRI_LogitBlend     | Yas:73-79       |  77 |    0.5558 |     0.7486 |      0.5462 |            0.5    |
| uc_sinif  | D16_T0_SuperMRI_LogitBlend     | Yas:<73         | 152 |    0.6116 |     0.7853 |      0.6032 |            0.1967 |
| uc_sinif  | D16_T0_SuperMRI_LogitBlend     | Yas:>79         |  71 |    0.4218 |     0.7078 |      0.4259 |            0.8462 |
| uc_sinif  | D16_TB_Bayesyen_SuperMRI_ATN   | Alan:1.5T       | 107 |    0.4861 |     0.7647 |      0.4833 |            0.7826 |
| uc_sinif  | D16_TB_Bayesyen_SuperMRI_ATN   | Alan:3.0T       | 193 |    0.6622 |     0.8186 |      0.6579 |            0.2468 |
| uc_sinif  | D16_TB_Bayesyen_SuperMRI_ATN   | Uretici:GE      |  57 |    0.4879 |     0.7781 |      0.4746 |            0.8    |
| uc_sinif  | D16_TB_Bayesyen_SuperMRI_ATN   | Uretici:PHILIPS |  39 |    0.7318 |     0.8391 |      0.7485 |            0.4118 |
| uc_sinif  | D16_TB_Bayesyen_SuperMRI_ATN   | Uretici:SIEMENS | 204 |    0.6227 |     0.7983 |      0.6202 |            0.3014 |
| uc_sinif  | D16_TB_Bayesyen_SuperMRI_ATN   | Yas:73-79       |  77 |    0.5787 |     0.7625 |      0.5728 |            0.5769 |
| uc_sinif  | D16_TB_Bayesyen_SuperMRI_ATN   | Yas:<73         | 152 |    0.6635 |     0.8381 |      0.6578 |            0.1803 |
| uc_sinif  | D16_TB_Bayesyen_SuperMRI_ATN   | Yas:>79         |  71 |    0.4532 |     0.7282 |      0.4595 |            0.8462 |
| uc_sinif  | D16_K2_plus_ATN_Daireselliksiz | Alan:1.5T       | 107 |    0.8839 |     0.9752 |      0.8835 |            0.0435 |
| uc_sinif  | D16_K2_plus_ATN_Daireselliksiz | Alan:3.0T       | 193 |    0.8226 |     0.9412 |      0.8181 |            0.0909 |
| uc_sinif  | D16_K2_plus_ATN_Daireselliksiz | Uretici:GE      |  57 |    0.913  |     0.9773 |      0.9173 |            0      |
| uc_sinif  | D16_K2_plus_ATN_Daireselliksiz | Uretici:PHILIPS |  39 |    0.8898 |     0.957  |      0.8909 |            0.1176 |
| uc_sinif  | D16_K2_plus_ATN_Daireselliksiz | Uretici:SIEMENS | 204 |    0.8162 |     0.9456 |      0.8148 |            0.0822 |
| uc_sinif  | D16_K2_plus_ATN_Daireselliksiz | Yas:73-79       |  77 |    0.8716 |     0.9691 |      0.8692 |            0.0769 |
| uc_sinif  | D16_K2_plus_ATN_Daireselliksiz | Yas:<73         | 152 |    0.8728 |     0.9688 |      0.8649 |            0.0656 |
| uc_sinif  | D16_K2_plus_ATN_Daireselliksiz | Yas:>79         |  71 |    0.7524 |     0.896  |      0.7534 |            0.1538 |
| uc_sinif  | D16_K4_Tam_Multimodal          | Alan:1.5T       | 107 |    0.9347 |     0.9928 |      0.9347 |            0      |
| uc_sinif  | D16_K4_Tam_Multimodal          | Alan:3.0T       | 193 |    0.841  |     0.9663 |      0.837  |            0.0649 |
| uc_sinif  | D16_K4_Tam_Multimodal          | Uretici:GE      |  57 |    0.9117 |     0.9869 |      0.9117 |            0      |
| uc_sinif  | D16_K4_Tam_Multimodal          | Uretici:PHILIPS |  39 |    0.8719 |     0.9835 |      0.8655 |            0.1176 |
| uc_sinif  | D16_K4_Tam_Multimodal          | Uretici:SIEMENS | 204 |    0.8647 |     0.9731 |      0.8642 |            0.0411 |
| uc_sinif  | D16_K4_Tam_Multimodal          | Yas:73-79       |  77 |    0.8834 |     0.985  |      0.8821 |            0.0385 |
| uc_sinif  | D16_K4_Tam_Multimodal          | Yas:<73         | 152 |    0.9    |     0.98   |      0.8939 |            0.0492 |
| uc_sinif  | D16_K4_Tam_Multimodal          | Yas:>79         |  71 |    0.8279 |     0.9463 |      0.8279 |            0.0769 |

## 5. Kalibrasyon (Temperature Scaling) ve Konformal Cekimserlik
- **`[smci_pmci] D16_T0_NewArch_FiLM_Blend`**: `T=1.0436`, ECE `0.1184 -> 0.1206`, Brier `0.4099 -> 0.409`, @85%cov Test F1=`0.7229`, @80%cov Test F1=`0.7185`, Konformal(%90) cov=`0.87`, tekil=`0.6` (acc=`0.7833`)
- **`[smci_pmci] D16_T0_SuperMRI_LogitBlend`**: `T=1.0696`, ECE `0.0934 -> 0.0641`, Brier `0.4176 -> 0.4157`, @85%cov Test F1=`0.6957`, @80%cov Test F1=`0.7011`, Konformal(%90) cov=`0.86`, tekil=`0.56` (acc=`0.75`)
- **`[smci_pmci] D16_TB_Bayesyen_SuperMRI_ATN`**: `T=1.1277`, ECE `0.1014 -> 0.0889`, Brier `0.3901 -> 0.3877`, @85%cov Test F1=`0.7765`, @80%cov Test F1=`0.771`, Konformal(%90) cov=`0.86`, tekil=`0.7` (acc=`0.8`)
- **`[smci_pmci] D16_K2_plus_ATN_Daireselliksiz`**: `T=1.0339`, ECE `0.0876 -> 0.0801`, Brier `0.3407 -> 0.3407`, @85%cov Test F1=`0.8072`, @80%cov Test F1=`0.7949`, Konformal(%90) cov=`0.89`, tekil=`0.62` (acc=`0.8226`)
- **`[smci_pmci] D16_K4_Tam_Multimodal`**: `T=1.027`, ECE `0.04 -> 0.034`, Brier `0.3365 -> 0.3364`, @85%cov Test F1=`0.8`, @80%cov Test F1=`0.8204`, Konformal(%90) cov=`0.89`, tekil=`0.67` (acc=`0.8358`)
- **`[uc_sinif] D16_T0_NewArch_FiLM_Blend`**: `T=1.0623`, ECE `0.0278 -> 0.0373`, Brier `0.5102 -> 0.5106`, @85%cov Test F1=`0.5409`, @80%cov Test F1=`0.5332`, Konformal(%90) cov=`0.8933`, tekil=`0.1533` (acc=`0.7391`)
- **`[uc_sinif] D16_T0_SuperMRI_LogitBlend`**: `T=1.0353`, ECE `0.0359 -> 0.03`, Brier `0.5144 -> 0.5145`, @85%cov Test F1=`0.545`, @80%cov Test F1=`0.5401`, Konformal(%90) cov=`0.8733`, tekil=`0.1767` (acc=`0.7358`)
- **`[uc_sinif] D16_TB_Bayesyen_SuperMRI_ATN`**: `T=1.1632`, ECE `0.0242 -> 0.0274`, Brier `0.4805 -> 0.4815`, @85%cov Test F1=`0.5991`, @80%cov Test F1=`0.5962`, Konformal(%90) cov=`0.9233`, tekil=`0.1833` (acc=`0.8727`)
- **`[uc_sinif] D16_K2_plus_ATN_Daireselliksiz`**: `T=0.9559`, ECE `0.0373 -> 0.0476`, Brier `0.2309 -> 0.2308`, @85%cov Test F1=`0.9026`, @80%cov Test F1=`0.9095`, Konformal(%90) cov=`0.91`, tekil=`0.8` (acc=`0.9`)
- **`[uc_sinif] D16_K4_Tam_Multimodal`**: `T=0.9524`, ECE `0.0282 -> 0.0363`, Brier `0.1734 -> 0.1743`, @85%cov Test F1=`0.9452`, @80%cov Test F1=`0.9684`, Konformal(%90) cov=`0.88`, tekil=`0.9967` (acc=`0.8796`)
