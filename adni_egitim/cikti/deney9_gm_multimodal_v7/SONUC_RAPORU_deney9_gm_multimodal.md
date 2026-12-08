# Deney 9 — `Deney 8 (GM+Kovaryat)` + `Deney 7 (ADNIMERGE2)` Nihai Multimodal Raporu

- **Tarih / Commit:** `2026-12-08T18:23:38` | `ce5f537` | `NVIDIA GeForce RTX 4060 Laptop GPU`
- **Bilesenler:** Bayesyen GM+CSF artigi + 36 ROI_res + Ham-T1 sinyalleri + `ADNIMERGE2` (`ADSL.rda`) + E2E 3-Kanalli FiLM CNN.

## 1. `sMCI` vs `pMCI` (242 CV / 40 Kilitli Test)

| Yontem | OOF_AUC | OOF_BAcc | Test_AUC | Test_BAcc | Test_F1 | Test_Sens_pMCI | Test_Spec_sMCI |
| --- | --- | --- | --- | --- | --- | --- | --- |
| K0_GM_Kovaryat_Yalniz_MR | 0.7071 | 0.6796 | 0.5175 | 0.55 | 0.5396 | 0.4 | 0.7 |
| K1_GM_MR_Demo_APOE4 | 0.6983 | 0.6772 | 0.54 | 0.575 | 0.5523 | 0.35 | 0.8 |
| K2_GM_MR_Demo_APOE4_NoroPsik | 0.7981 | 0.7297 | 0.7375 | 0.675 | 0.6647 | 0.85 | 0.5 |
| K3_GM_Tam_Multimodal | 0.8043 | 0.7366 | 0.7725 | 0.675 | 0.6732 | 0.75 | 0.6 |
| Yalniz_Klinik_K2 | 0.7996 | 0.7327 | 0.805 | 0.775 | 0.7749 | 0.8 | 0.75 |
| Yalniz_Klinik_K3 | 0.799 | 0.7213 | 0.805 | 0.775 | 0.7714 | 0.9 | 0.65 |
| E2E_GM_3chMIL_FiLM_K3 | 0.7218 | 0.706 | 0.7325 | 0.65 | 0.65 | 0.65 | 0.65 |
| Super_Birlesik_E2E_plus_Late_K3 | 0.7871 | 0.7324 | 0.75 | 0.7 | 0.697 | 0.8 | 0.6 |

## 2. `CN / MCI / AD` 3-Sınıflı (624 CV / 90 Kilitli Test)

| Yontem | OOF_BF1 | OOF_AUC | Test_F1 | Test_BAcc | Test_AUC |
| --- | --- | --- | --- | --- | --- |
| K0_GM_Kovaryat_Yalniz_MR | 0.4729 | 0.6505 | 0.4848 | 0.5111 | 0.6802 |
| K1_GM_MR_Demo_APOE4 | 0.4873 | 0.6769 | 0.5769 | 0.5889 | 0.7226 |
| K2_GM_MR_Demo_APOE4_NoroPsik | 0.8565 | 0.9483 | 0.8098 | 0.8111 | 0.9265 |
| K3_GM_Tam_Multimodal | 0.9239 | 0.977 | 0.9102 | 0.9111 | 0.9807 |
| Yalniz_Klinik_K2 | 0.8559 | 0.9562 | 0.798 | 0.8 | 0.9419 |
| Yalniz_Klinik_K3 | 0.9241 | 0.9843 | 0.9107 | 0.9111 | 0.9894 |
| E2E_GM_3chMIL_FiLM_K2 | 0.6125 | 0.7682 | 0.694 | 0.6889 | 0.8554 |
| Super_Birlesik_K2_E2E_plus_Late | 0.8381 | 0.933 | 0.7884 | 0.7889 | 0.9261 |
