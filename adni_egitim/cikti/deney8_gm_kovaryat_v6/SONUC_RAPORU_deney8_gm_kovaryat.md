# Deney 8 — Yalnız-MR Gri Madde (GM) Segmentasyonu ve Kovaryat Artık Raporu

- **Tarih / Commit:** `2026-12-08T16:39:59` | `ce5f537` | `NVIDIA GeForce RTX 4060 Laptop GPU`
- **Ön İşleme:** Sızıntısız CV-CN TPM + GPU Bayesyen GMM-MRF (`GM`, `CSF`) + Kat-içi P08 CN Kovaryat Artığı (`Yaş, Cinsiyet, TIV, Tarayıcı`).
- **Karşılaştırma Bazları (Yalnız-MR Ham T1):** Deney 5 (3-sınıf `Test F1=0.5123`, `AUC=0.7061`), Deney 6 (`sMCI/pMCI OOF AUC=0.6795`, `Test AUC=0.6650`).

## 1. `sCN` vs `cAD` (5-Kat CV, N=287)

| Yontem | OOF_AUC | OOF_BAcc | OOF_F1 |
| --- | --- | --- | --- |
| VBM_GM_Artik_SVM | 0.8422 | 0.7782 | 0.7735 |
| GMResAtt3D_CNN | 0.6895 | 0.6565 | 0.6548 |
| MIL_3Kanal_ResNet50 | 0.8006 | 0.758 | 0.7582 |

## 2. `sMCI` vs `pMCI` (242 CV / 40 Kilitli Test)

| Yontem | OOF_AUC | OOF_BAcc | Test_AUC | Test_BAcc | Test_F1 | Test_Sens_pMCI | Test_Spec_sMCI |
| --- | --- | --- | --- | --- | --- | --- | --- |
| VBM_GM_Artik_SVM_ZeroShot | 0.68 | 0.6658 | 0.6975 | 0.55 | 0.5489 | 0.5 | 0.6 |
| VBM_GM_Artik_SVM_Dogrudan | 0.646 | 0.6142 | 0.52 | 0.5 | 0.4949 | 0.4 | 0.6 |
| VBM_GM_Artik_SVM_Harman | 0.6871 | 0.6679 | 0.6525 | 0.575 | 0.5683 | 0.45 | 0.7 |
| GMResAtt3D_ZeroShot | 0.6477 | 0.6406 | 0.5625 | 0.6 | 0.599 | 0.65 | 0.55 |
| GMResAtt3D_Transfer | 0.6219 | 0.6243 | 0.535 | 0.625 | 0.6248 | 0.65 | 0.6 |
| MIL_3Kanal_ZeroShot | 0.6214 | 0.6267 | 0.5975 | 0.55 | 0.5489 | 0.5 | 0.6 |
| MIL_3Kanal_Transfer | 0.6117 | 0.6155 | 0.555 | 0.475 | 0.4667 | 0.6 | 0.35 |
| GM_Kovaryat_3Model_Topluluk | 0.6605 | 0.6366 | 0.615 | 0.525 | 0.5175 | 0.65 | 0.4 |
| Yalniz_MR_Super_Topluluk_GM_plus_T1 | 0.6825 | 0.6621 | 0.6025 | 0.6 | 0.5833 | 0.4 | 0.8 |

## 3. `CN / MCI / AD` 3-Sınıflı (624 CV / 90 Kilitli Test)

| Yontem | OOF_BF1 | OOF_AUC | Test_F1 | Test_BAcc | Test_AUC |
| --- | --- | --- | --- | --- | --- |
| VBM_GM_Artik_SVM | 0.4455 | 0.6686 | 0.5002 | 0.5 | 0.7209 |
| GMResAtt3D_CNN | 0.4208 | 0.5682 | 0.4042 | 0.4222 | 0.5987 |
| MIL_3Kanal_ResNet50 | 0.444 | 0.6236 | 0.5269 | 0.5222 | 0.7115 |
| GM_Kovaryat_3Model_Topluluk | 0.4528 | 0.6588 | 0.5692 | 0.5667 | 0.7311 |
| Yalniz_MR_Super_Topluluk_GM_plus_T1 | 0.4997 | 0.6762 | 0.5524 | 0.5556 | 0.7233 |
