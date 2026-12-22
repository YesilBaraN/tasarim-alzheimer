# Deney 15 — Dusuk Efor / Yuksek Etki Teknik Iyilestirme Raporu (N=2.692)

Tum deneyler Deney 14 ile **birebir ayni** 5-kat CV ve kilitli Test bolmeleri (`N=300` 3-sinif, `N=100` sMCI/pMCI) uzerinde sifir sizintiyla kosulmustur.

## 1. Tespit Edilen ve Giderilen Deney 14 Darbogazlari
1. **Sessizce atlanan VBM akisi:** Deney 14 `egit_hibrit_catboost_k4.py`, `oof_combat_*` dosyalarini `deney14` klasorunde bulamadigi icin VBM akisini hic eklemeden atlamisti -> Tam kohort (`N=2.692`) uzerinde kuadratik CN-yalniz kovaryat artigi (`Age + Age^2 + Sex + TIV + Vendor + Field`) ve 60 hizali anatomik/asimetri ROI ile `VBM_V3` akisi eklendi.
2. **Katlar-arasi hizasiz OOF gomme / mRMR cokmesi:** 5 bagimsiz kattan cikan 128-d derin gomme eksenleri hizasiz oldugu icin Deney 14'te `Yalniz_MR_DerinGomme_mRMR_CatBoost` `sMCI/pMCI` OOF AUC'si `0.4158`'e cokmustu -> Yerine **logit-uzayi simpleks karisimi + denek-ayrik `sCN/cAD -> sMCI/pMCI` sifir-atis transferi + es-degiskenli L-R TTA + CN-yalniz Brain-Age Gap + katlar-arasi hizali ROI60** kuruldu.
3. **AT(N) eksiklik kisayolu (1.5T ADNI-1 vs 3.0T ADNI-2/3):** Agac tabanli ortak fuzyonda eksik AT(N) olcumu 1.5T kohort kisayoluna donuserek 1.5T CN yanlis pozitifini `%91.3`'e cikardi -> **Eksiklik-Guvenli Bayesyen Eklemeli Logit Fuzyonu** ile biyobelirtec yoksa 0 kanit eklenmesi saglandi.
4. **Kalibrasyon & Konformal Cekimserlik:** OOF uzerinde **Temperature Scaling** (ECE/Brier iyilestirmesi) ve **Split Konformal Tahmin + %85 kapsama secici cekimserlik** eklendi.

## 2. Saf MR Tabanli Brain-Age Gap (CN-Yalniz RidgeCV + Lineer Yas Duzeltmesi)
```json
{
  "scn_cad": {
    "OOF_sCN_ort_yil": -0.01,
    "OOF_cAD_ort_yil": 4.68
  },
  "uc_sinif": {
    "OOF_CN_ort_yil": 0.0,
    "Test_CN_ort_yil": 0.04,
    "OOF_MCI_ort_yil": 2.13,
    "Test_MCI_ort_yil": 1.52,
    "OOF_AD_ort_yil": 4.38,
    "Test_AD_ort_yil": 4.68
  },
  "smci_pmci": {
    "OOF_sMCI_ort_yil": 1.38,
    "Test_sMCI_ort_yil": 2.17,
    "OOF_pMCI_ort_yil": 3.61,
    "Test_pMCI_ort_yil": 4.39
  }
}
```

## 3. Adim 1 & 1B — Yalniz-MR Yeni Akislar, Sifir-Atis Transfer ve TTA
| gorev     | model                   |   oof_f1 |   oof_auc |   oof_bacc |   test_f1 |   test_auc |   test_bacc |
|:----------|:------------------------|---------:|----------:|-----------:|----------:|-----------:|------------:|
| scn_cad   | VBM_V3_KovArtik_ROI60   |   0.8604 |    0.9292 |     0.8672 |  nan      |   nan      |      nan    |
| uc_sinif  | VBM_V3_KovArtik_ROI60   |   0.57   |    0.7202 |     0.5648 |    0.4874 |     0.6971 |        0.48 |
| smci_pmci | VBM_V3_KovArtik_ROI60   |   0.6536 |    0.6811 |     0.6545 |    0.6081 |     0.7032 |        0.61 |
| smci_pmci | VBM_V3_ZeroShot_sCN_cAD |   0.7121 |    0.7504 |     0.7121 |    0.66   |     0.6888 |        0.66 |

| gorev     | model                         |   oof_f1 |   oof_auc |   oof_bacc |   test_f1 |   test_auc |   test_bacc |
|:----------|:------------------------------|---------:|----------:|-----------:|----------:|-----------:|------------:|
| smci_pmci | ConvNeXt_ZeroShot_sCN_cAD_TTA |   0.7101 |    0.7645 |     0.7101 |    0.6989 |     0.6992 |        0.7  |
| smci_pmci | MedNet3D_ZeroShot_sCN_cAD_TTA |   0.7035 |    0.7498 |     0.7045 |    0.64   |     0.64   |        0.64 |
| smci_pmci | ConvNeXt_Direct_TTA           |   0.6736 |    0.7035 |     0.6745 |    0.6457 |     0.7104 |        0.65 |
| smci_pmci | MedNet3D_Direct_TTA           |   0.6051 |    0.6273 |     0.6052 |    0.6081 |     0.6868 |        0.61 |
| uc_sinif  | ConvNeXt_Direct_TTA           |   0.5756 |    0.7147 |     0.5823 |    0.5961 |     0.7683 |        0.6  |
| uc_sinif  | MedNet3D_Direct_TTA           |   0.5259 |    0.6704 |     0.5301 |    0.5109 |     0.7114 |        0.52 |

## 4. Deney 14 vs Deney 15 — Tum Katmanlar Kiyaslamasi (Ayni Kilitli Test)
| gorev     | model                           |   oof_f1 |   oof_auc |   oof_bacc |   test_f1 |   test_auc |   test_bacc |
|:----------|:--------------------------------|---------:|----------:|-----------:|----------:|-----------:|------------:|
| smci_pmci | D14_Ref_ConvNeXt_MIL            |   0.67   |    0.7033 |     0.6701 |    0.627  |     0.7108 |      0.63   |
| smci_pmci | D14_Ref_MedNet3D_Sym            |   0.6002 |    0.6242 |     0.6003 |    0.6162 |     0.6912 |      0.62   |
| smci_pmci | D14_Ref_YalnizMR_mRMR_Hizasiz   |   0.4735 |    0.4158 |     0.4792 |    0.5524 |     0.7232 |      0.59   |
| smci_pmci | D14_Ref_MR_plus_ATN             |   0.6482 |    0.7018 |     0.6495 |    0.6862 |     0.7264 |      0.69   |
| smci_pmci | D14_Ref_K2_plus_ATN             |   0.7784 |    0.8396 |     0.7783 |    0.78   |     0.8224 |      0.78   |
| smci_pmci | D14_Ref_K4_TamMultimodal        |   0.7803 |    0.8434 |     0.7803 |    0.7599 |     0.8292 |      0.76   |
| smci_pmci | D15_T0_LogitBlend_YalnizMR      |   0.707  |    0.7627 |     0.7069 |    0.6788 |     0.698  |      0.68   |
| smci_pmci | D15_T0_Hizali_YalnizMR_Meta     |   0.6972 |    0.742  |     0.6974 |    0.6995 |     0.7144 |      0.7    |
| smci_pmci | D15_T0b_MR_plus_YasCinsTarayici |   0.6955 |    0.7487 |     0.6957 |    0.6697 |     0.718  |      0.67   |
| smci_pmci | D15_TB_Hizali_MR_plus_ATN       |   0.7402 |    0.803  |     0.741  |    0.7396 |     0.7476 |      0.74   |
| smci_pmci | D15_K2_MMSE_CDRSB_Haric         |   0.7737 |    0.8382 |     0.774  |    0.7391 |     0.802  |      0.74   |
| smci_pmci | D15_K2_plus_ATN_Daireselliksiz  |   0.7736 |    0.8453 |     0.7735 |    0.7698 |     0.81   |      0.77   |
| smci_pmci | D15_K3_Tam_Klinik               |   0.777  |    0.8434 |     0.7775 |    0.71   |     0.8116 |      0.71   |
| smci_pmci | D15_K4_Tam_Multimodal           |   0.7702 |    0.852  |     0.771  |    0.7469 |     0.8176 |      0.75   |
| uc_sinif  | D14_Ref_ConvNeXt_MIL            |   0.5699 |    0.7112 |     0.5862 |    0.586  |     0.7628 |      0.5967 |
| uc_sinif  | D14_Ref_MedNet3D_Sym            |   0.5199 |    0.6639 |     0.5226 |    0.5335 |     0.7071 |      0.54   |
| uc_sinif  | D14_Ref_YalnizMR_mRMR_Hizasiz   |   0.5283 |    0.6827 |     0.538  |    0.4961 |     0.7574 |      0.5567 |
| uc_sinif  | D14_Ref_MR_plus_ATN             |   0.5864 |    0.7365 |     0.5964 |    0.584  |     0.7908 |      0.6167 |
| uc_sinif  | D14_Ref_K2_plus_ATN             |   0.8271 |    0.9391 |     0.8248 |    0.8396 |     0.9528 |      0.84   |
| uc_sinif  | D14_Ref_K4_TamMultimodal        |   0.8879 |    0.9751 |     0.8864 |    0.8764 |     0.974  |      0.8767 |
| uc_sinif  | D15_T0_LogitBlend_YalnizMR      |   0.594  |    0.7329 |     0.5918 |    0.5751 |     0.7461 |      0.5733 |
| uc_sinif  | D15_T0_Hizali_YalnizMR_Meta     |   0.5831 |    0.7277 |     0.5876 |    0.529  |     0.73   |      0.5333 |
| uc_sinif  | D15_T0b_MR_plus_YasCinsTarayici |   0.5876 |    0.7379 |     0.5903 |    0.5508 |     0.7491 |      0.5533 |
| uc_sinif  | D15_TB_Hizali_MR_plus_ATN       |   0.6188 |    0.7644 |     0.6147 |    0.5684 |     0.7694 |      0.5633 |
| uc_sinif  | D15_K2_MMSE_CDRSB_Haric         |   0.8295 |    0.9434 |     0.8284 |    0.8156 |     0.9506 |      0.8133 |
| uc_sinif  | D15_K2_plus_ATN_Daireselliksiz  |   0.8351 |    0.9466 |     0.8348 |    0.8387 |     0.9513 |      0.8367 |
| uc_sinif  | D15_K3_Tam_Klinik               |   0.889  |    0.9801 |     0.8886 |    0.8707 |     0.9767 |      0.87   |
| uc_sinif  | D15_K4_Tam_Multimodal           |   0.8927 |    0.9804 |     0.8928 |    0.8668 |     0.9761 |      0.8667 |

## 5. Adim 2B — Seyreltmesiz Derin-TTA & Eksiklik-Guvenli Bayesyen Fuzyon
| gorev     | model                         |   oof_f1 |   oof_auc |   oof_bacc |   test_f1 |   test_auc |   test_bacc |
|:----------|:------------------------------|---------:|----------:|-----------:|----------:|-----------:|------------:|
| smci_pmci | D15B_T0_DeepTTA_LogitBlend    |   0.7071 |    0.76   |     0.7071 |    0.6697 |     0.69   |      0.67   |
| smci_pmci | D15B_TB_Bayesyen_MR_plus_ATN  |   0.7642 |    0.8245 |     0.7645 |    0.7093 |     0.744  |      0.71   |
| smci_pmci | D15B_K2_Kompakt_plus_ATN      |   0.7853 |    0.857  |     0.7852 |    0.7396 |     0.8068 |      0.74   |
| smci_pmci | D15B_K4_Kompakt_TamMultimodal |   0.7818 |    0.8628 |     0.7827 |    0.7374 |     0.818  |      0.74   |
| uc_sinif  | D15B_T0_DeepTTA_LogitBlend    |   0.5874 |    0.7152 |     0.5908 |    0.5913 |     0.7554 |      0.5967 |
| uc_sinif  | D15B_TB_Bayesyen_MR_plus_ATN  |   0.6191 |    0.7578 |     0.6245 |    0.5847 |     0.7891 |      0.59   |
| uc_sinif  | D15B_K2_Kompakt_plus_ATN      |   0.8368 |    0.9484 |     0.8363 |    0.8354 |     0.9541 |      0.8333 |
| uc_sinif  | D15B_K4_Kompakt_TamMultimodal |   0.8947 |    0.9817 |     0.8945 |    0.8802 |     0.976  |      0.88   |

## 6. Adim 2B Alt-Grup Kirilimi (1.5T vs 3.0T & Yas & Uretici)
| gorev     | model                         | kirilim         |   n |   test_f1 |   test_auc |   test_bacc |   cn_to_mci_ad_fp |
|:----------|:------------------------------|:----------------|----:|----------:|-----------:|------------:|------------------:|
| smci_pmci | D15B_T0_DeepTTA_LogitBlend    | Alan:1.5T       |  44 |    0.6333 |     0.6552 |      0.6299 |          nan      |
| smci_pmci | D15B_T0_DeepTTA_LogitBlend    | Alan:3.0T       |  56 |    0.6414 |     0.6449 |      0.6429 |          nan      |
| smci_pmci | D15B_T0_DeepTTA_LogitBlend    | Uretici:GE      |  25 |    0.5714 |     0.6736 |      0.5729 |          nan      |
| smci_pmci | D15B_T0_DeepTTA_LogitBlend    | Uretici:PHILIPS |  17 |    0.4711 |     0.6429 |      0.5214 |          nan      |
| smci_pmci | D15B_T0_DeepTTA_LogitBlend    | Uretici:SIEMENS |  58 |    0.7068 |     0.6918 |      0.7115 |          nan      |
| smci_pmci | D15B_T0_DeepTTA_LogitBlend    | Yas:73-79       |  28 |    0.5942 |     0.5077 |      0.5974 |          nan      |
| smci_pmci | D15B_T0_DeepTTA_LogitBlend    | Yas:<73         |  48 |    0.7    |     0.8174 |      0.7026 |          nan      |
| smci_pmci | D15B_T0_DeepTTA_LogitBlend    | Yas:>79         |  24 |    0.6444 |     0.7431 |      0.6667 |          nan      |
| smci_pmci | D15B_TB_Bayesyen_MR_plus_ATN  | Alan:1.5T       |  44 |    0.7135 |     0.7126 |      0.6989 |          nan      |
| smci_pmci | D15B_TB_Bayesyen_MR_plus_ATN  | Alan:3.0T       |  56 |    0.6345 |     0.6925 |      0.6333 |          nan      |
| smci_pmci | D15B_TB_Bayesyen_MR_plus_ATN  | Uretici:GE      |  25 |    0.6362 |     0.7917 |      0.6354 |          nan      |
| smci_pmci | D15B_TB_Bayesyen_MR_plus_ATN  | Uretici:PHILIPS |  17 |    0.7424 |     0.7143 |      0.7357 |          nan      |
| smci_pmci | D15B_TB_Bayesyen_MR_plus_ATN  | Uretici:SIEMENS |  58 |    0.6893 |     0.7157 |      0.6906 |          nan      |
| smci_pmci | D15B_TB_Bayesyen_MR_plus_ATN  | Yas:73-79       |  28 |    0.6257 |     0.5436 |      0.6308 |          nan      |
| smci_pmci | D15B_TB_Bayesyen_MR_plus_ATN  | Yas:<73         |  48 |    0.8104 |     0.8365 |      0.8096 |          nan      |
| smci_pmci | D15B_TB_Bayesyen_MR_plus_ATN  | Yas:>79         |  24 |    0.5714 |     0.7847 |      0.5833 |          nan      |
| smci_pmci | D15B_K2_Kompakt_plus_ATN      | Alan:1.5T       |  44 |    0.727  |     0.8138 |      0.7149 |          nan      |
| smci_pmci | D15B_K2_Kompakt_plus_ATN      | Alan:3.0T       |  56 |    0.6621 |     0.7524 |      0.6571 |          nan      |
| smci_pmci | D15B_K2_Kompakt_plus_ATN      | Uretici:GE      |  25 |    0.8571 |     0.9653 |      0.8333 |          nan      |
| smci_pmci | D15B_K2_Kompakt_plus_ATN      | Uretici:PHILIPS |  17 |    0.7167 |     0.8571 |      0.7143 |          nan      |
| smci_pmci | D15B_K2_Kompakt_plus_ATN      | Uretici:SIEMENS |  58 |    0.6676 |     0.7348 |      0.6673 |          nan      |
| smci_pmci | D15B_K2_Kompakt_plus_ATN      | Yas:73-79       |  28 |    0.6748 |     0.6718 |      0.6744 |          nan      |
| smci_pmci | D15B_K2_Kompakt_plus_ATN      | Yas:<73         |  48 |    0.7884 |     0.9009 |      0.7878 |          nan      |
| smci_pmci | D15B_K2_Kompakt_plus_ATN      | Yas:>79         |  24 |    0.7078 |     0.7569 |      0.7083 |          nan      |
| smci_pmci | D15B_K4_Kompakt_TamMultimodal | Alan:1.5T       |  44 |    0.7261 |     0.8138 |      0.7299 |          nan      |
| smci_pmci | D15B_K4_Kompakt_TamMultimodal | Alan:3.0T       |  56 |    0.6778 |     0.7755 |      0.6714 |          nan      |
| smci_pmci | D15B_K4_Kompakt_TamMultimodal | Uretici:GE      |  25 |    0.8162 |     0.9306 |      0.8021 |          nan      |
| smci_pmci | D15B_K4_Kompakt_TamMultimodal | Uretici:PHILIPS |  17 |    0.7167 |     0.8571 |      0.7143 |          nan      |
| smci_pmci | D15B_K4_Kompakt_TamMultimodal | Uretici:SIEMENS |  58 |    0.6758 |     0.7503 |      0.6786 |          nan      |
| smci_pmci | D15B_K4_Kompakt_TamMultimodal | Yas:73-79       |  28 |    0.6782 |     0.7231 |      0.6795 |          nan      |
| smci_pmci | D15B_K4_Kompakt_TamMultimodal | Yas:<73         |  48 |    0.7857 |     0.8974 |      0.7861 |          nan      |
| smci_pmci | D15B_K4_Kompakt_TamMultimodal | Yas:>79         |  24 |    0.7037 |     0.7639 |      0.7083 |          nan      |
| uc_sinif  | D15B_T0_DeepTTA_LogitBlend    | Alan:1.5T       | 107 |    0.5591 |     0.7471 |      0.5459 |            0.6522 |
| uc_sinif  | D15B_T0_DeepTTA_LogitBlend    | Alan:3.0T       | 193 |    0.5659 |     0.7559 |      0.5742 |            0.1299 |
| uc_sinif  | D15B_T0_DeepTTA_LogitBlend    | Uretici:GE      |  57 |    0.7318 |     0.8251 |      0.7058 |            0.3    |
| uc_sinif  | D15B_T0_DeepTTA_LogitBlend    | Uretici:PHILIPS |  39 |    0.5299 |     0.7527 |      0.5311 |            0.2353 |
| uc_sinif  | D15B_T0_DeepTTA_LogitBlend    | Uretici:SIEMENS | 204 |    0.5566 |     0.7349 |      0.5623 |            0.2466 |
| uc_sinif  | D15B_T0_DeepTTA_LogitBlend    | Yas:73-79       |  77 |    0.5693 |     0.7472 |      0.5585 |            0.3846 |
| uc_sinif  | D15B_T0_DeepTTA_LogitBlend    | Yas:<73         | 152 |    0.603  |     0.7733 |      0.604  |            0.0984 |
| uc_sinif  | D15B_T0_DeepTTA_LogitBlend    | Yas:>79         |  71 |    0.5021 |     0.6952 |      0.4923 |            0.6923 |
| uc_sinif  | D15B_TB_Bayesyen_MR_plus_ATN  | Alan:1.5T       | 107 |    0.4357 |     0.7586 |      0.4457 |            0.8261 |
| uc_sinif  | D15B_TB_Bayesyen_MR_plus_ATN  | Alan:3.0T       | 193 |    0.6163 |     0.8022 |      0.6213 |            0.2727 |
| uc_sinif  | D15B_TB_Bayesyen_MR_plus_ATN  | Uretici:GE      |  57 |    0.53   |     0.796  |      0.5085 |            0.7    |
| uc_sinif  | D15B_TB_Bayesyen_MR_plus_ATN  | Uretici:PHILIPS |  39 |    0.6167 |     0.8238 |      0.6596 |            0.4118 |
| uc_sinif  | D15B_TB_Bayesyen_MR_plus_ATN  | Uretici:SIEMENS | 204 |    0.5764 |     0.7792 |      0.5821 |            0.3562 |
| uc_sinif  | D15B_TB_Bayesyen_MR_plus_ATN  | Yas:73-79       |  77 |    0.4892 |     0.7618 |      0.4969 |            0.6538 |
| uc_sinif  | D15B_TB_Bayesyen_MR_plus_ATN  | Yas:<73         | 152 |    0.6327 |     0.8258 |      0.6365 |            0.1803 |
| uc_sinif  | D15B_TB_Bayesyen_MR_plus_ATN  | Yas:>79         |  71 |    0.4048 |     0.7123 |      0.4314 |            0.9231 |
| uc_sinif  | D15B_K2_Kompakt_plus_ATN      | Alan:1.5T       | 107 |    0.8975 |     0.9739 |      0.8916 |            0.0435 |
| uc_sinif  | D15B_K2_Kompakt_plus_ATN      | Alan:3.0T       | 193 |    0.8011 |     0.9398 |      0.7994 |            0.1818 |
| uc_sinif  | D15B_K2_Kompakt_plus_ATN      | Uretici:GE      |  57 |    0.91   |     0.976  |      0.906  |            0      |
| uc_sinif  | D15B_K2_Kompakt_plus_ATN      | Uretici:PHILIPS |  39 |    0.8586 |     0.9538 |      0.8739 |            0.2353 |
| uc_sinif  | D15B_K2_Kompakt_plus_ATN      | Uretici:SIEMENS | 204 |    0.8093 |     0.944  |      0.8073 |            0.1507 |
| uc_sinif  | D15B_K2_Kompakt_plus_ATN      | Yas:73-79       |  77 |    0.8589 |     0.9653 |      0.8574 |            0.1154 |
| uc_sinif  | D15B_K2_Kompakt_plus_ATN      | Yas:<73         | 152 |    0.846  |     0.9663 |      0.8407 |            0.1639 |
| uc_sinif  | D15B_K2_Kompakt_plus_ATN      | Yas:>79         |  71 |    0.8031 |     0.9034 |      0.7871 |            0.1538 |
| uc_sinif  | D15B_K4_Kompakt_TamMultimodal | Alan:1.5T       | 107 |    0.9426 |     0.9936 |      0.9415 |            0      |
| uc_sinif  | D15B_K4_Kompakt_TamMultimodal | Alan:3.0T       | 193 |    0.841  |     0.9649 |      0.837  |            0.0649 |
| uc_sinif  | D15B_K4_Kompakt_TamMultimodal | Uretici:GE      |  57 |    0.9257 |     0.9878 |      0.9236 |            0      |
| uc_sinif  | D15B_K4_Kompakt_TamMultimodal | Uretici:PHILIPS |  39 |    0.8719 |     0.9769 |      0.8655 |            0.1176 |
| uc_sinif  | D15B_K4_Kompakt_TamMultimodal | Uretici:SIEMENS | 204 |    0.8648 |     0.972  |      0.8642 |            0.0411 |
| uc_sinif  | D15B_K4_Kompakt_TamMultimodal | Yas:73-79       |  77 |    0.9088 |     0.986  |      0.9082 |            0.0385 |
| uc_sinif  | D15B_K4_Kompakt_TamMultimodal | Yas:<73         | 152 |    0.8998 |     0.979  |      0.8939 |            0.0492 |
| uc_sinif  | D15B_K4_Kompakt_TamMultimodal | Yas:>79         |  71 |    0.8127 |     0.947  |      0.8127 |            0.0769 |

## 7. Kalibrasyon (Temperature Scaling) ve Konformal Cekimserlik (Adim 2B)
- **`[smci_pmci] D15B_T0_DeepTTA_LogitBlend`**: `T=1.0449`, ECE `0.0699 -> 0.0748`, Brier `0.4522 -> 0.4499`, @85% kapsama Test F1=`0.6807` (gercek=0.94), @80% kapsama Test F1=`0.6813`, Konformal(%90) kapsama=`0.84`, tekil karar=`0.54` (dogruluk=`0.7037`)
- **`[smci_pmci] D15B_TB_Bayesyen_MR_plus_ATN`**: `T=1.1263`, ECE `0.0737 -> 0.0617`, Brier `0.4182 -> 0.414`, @85% kapsama Test F1=`0.7271` (gercek=0.88), @80% kapsama Test F1=`0.7436`, Konformal(%90) kapsama=`0.86`, tekil karar=`0.64` (dogruluk=`0.7812`)
- **`[smci_pmci] D15B_K2_Kompakt_plus_ATN`**: `T=1.0266`, ECE `0.0683 -> 0.0525`, Brier `0.3598 -> 0.3593`, @85% kapsama Test F1=`0.7555` (gercek=0.82), @80% kapsama Test F1=`0.7718`, Konformal(%90) kapsama=`0.89`, tekil karar=`0.64` (dogruluk=`0.8281`)
- **`[smci_pmci] D15B_K4_Kompakt_TamMultimodal`**: `T=1.0217`, ECE `0.0542 -> 0.0521`, Brier `0.3504 -> 0.3502`, @85% kapsama Test F1=`0.7673` (gercek=0.86), @80% kapsama Test F1=`0.7712`, Konformal(%90) kapsama=`0.9`, tekil karar=`0.58` (dogruluk=`0.8276`)
- **`[uc_sinif] D15B_T0_DeepTTA_LogitBlend`**: `T=1.0705`, ECE `0.0577 -> 0.055`, Brier `0.5279 -> 0.5286`, @85% kapsama Test F1=`0.4865` (gercek=0.7933), @80% kapsama Test F1=`0.5003`, Konformal(%90) kapsama=`0.89`, tekil karar=`0.16` (dogruluk=`0.75`)
- **`[uc_sinif] D15B_TB_Bayesyen_MR_plus_ATN`**: `T=1.1669`, ECE `0.0421 -> 0.022`, Brier `0.4909 -> 0.4926`, @85% kapsama Test F1=`0.5565` (gercek=0.79), @80% kapsama Test F1=`0.5482`, Konformal(%90) kapsama=`0.9233`, tekil karar=`0.1733` (dogruluk=`0.8269`)
- **`[uc_sinif] D15B_K2_Kompakt_plus_ATN`**: `T=0.9457`, ECE `0.0284 -> 0.0224`, Brier `0.2346 -> 0.2344`, @85% kapsama Test F1=`0.8913` (gercek=0.8267), @80% kapsama Test F1=`0.9171`, Konformal(%90) kapsama=`0.91`, tekil karar=`0.7933` (dogruluk=`0.8992`)
- **`[uc_sinif] D15B_K4_Kompakt_TamMultimodal`**: `T=0.9395`, ECE `0.0341 -> 0.0408`, Brier `0.1752 -> 0.1763`, @85% kapsama Test F1=`0.9427` (gercek=0.8167), @80% kapsama Test F1=`0.9603`, Konformal(%90) kapsama=`0.8767`, tekil karar=`0.9967` (dogruluk=`0.8763`)
