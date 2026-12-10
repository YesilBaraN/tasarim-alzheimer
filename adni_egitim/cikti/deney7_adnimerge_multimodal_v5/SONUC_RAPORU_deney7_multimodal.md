# Deney 7 — `ADNIMERGE2` Multimodal Füzyon ve End-to-End FiLM Raporu

- **Tarih / Commit:** `2026-12-08T14:40:25` | `ce5f537` | `NVIDIA GeForce RTX 4060 Laptop GPU`
- **Klinik Veri:** `ADNIMERGE2` (`ADSL.rda` + `APOERES.rda`) — 714 denekten `694` (%97.2), `sMCI/pMCI` kümesinden `282/282` (%100) eşleşme.
- **Bilimsel Şeffaflık Notu:** `sMCI vs pMCI` görevinde tüm baseline klinik testler **%100 sızıntısızdır** (gelecekteki dönüşümü tahmin eder). 3-sınıflı `CN / MCI / AD` görevinde ise `MMSCORE` ve `CDRSB` (Katman 3) ADNI tanı kriteriyle örtüştüğü için bağımsız nöropsikoloji katmanı (**Katman 2**) ayrıca vurgulanmıştır.

## 1. Görev A: `sMCI` (>=22 ay stabil) vs `pMCI` (AD'ye dönüşen) — `242 CV / 40 Test`

| Yontem | OOF_AUC | OOF_BAcc | OOF_F1 | Test_AUC | Test_BAcc | Test_F1 | Test_Sens_pMCI | Test_Spec_sMCI | Esik |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| K0_Yalniz_MRI | 0.6772 | 0.6412 | 0.6125 | 0.6275 | 0.575 | 0.5726 | 0.5 | 0.65 | 0.53 |
| K1_MRI_Demo_APOE4 | 0.6769 | 0.6449 | 0.5993 | 0.615 | 0.625 | 0.619 | 0.5 | 0.75 | 0.56 |
| K2_MRI_Demo_APOE4_NoroPsik | 0.8024 | 0.7282 | 0.7143 | 0.785 | 0.675 | 0.6732 | 0.75 | 0.6 | 0.5 |
| K3_Tam_Multimodal | 0.7953 | 0.7205 | 0.6937 | 0.7975 | 0.65 | 0.6491 | 0.7 | 0.6 | 0.55 |
| Yalniz_Klinik_K2 | 0.7996 | 0.7327 | 0.6819 | 0.805 | 0.775 | 0.7749 | 0.8 | 0.75 | 0.57 |
| Yalniz_Klinik_K3 | 0.799 | 0.7213 | 0.7156 | 0.805 | 0.775 | 0.7714 | 0.9 | 0.65 | 0.43 |
| E2E_Multimodal_FiLM_efficientnet_b0 | 0.727 | 0.6941 | 0.6529 | 0.7375 | 0.65 | 0.6491 | 0.6 | 0.7 | 0.6 |
| E2E_Multimodal_FiLM_resnet50 | 0.7141 | 0.6953 | 0.6885 | 0.8025 | 0.75 | 0.7494 | 0.8 | 0.7 | 0.47 |
| E2E_Multimodal_FiLM_Topluluk | 0.7399 | 0.7041 | 0.6997 | 0.79 | 0.65 | 0.6419 | 0.8 | 0.5 | 0.47 |
| Super_Hibrit_E2E_plus_Late_K3 | 0.785 | 0.7297 | 0.7198 | 0.7925 | 0.725 | 0.7206 | 0.85 | 0.6 | 0.49 |

## 2. Görev B: `CN / MCI / AD` 3-Sınıflı — `624 CV / 90 Test`

| Yontem | OOF_BF1 | OOF_F1 | OOF_AUC | Test_F1 | Test_BAcc | Test_AUC |
| --- | --- | --- | --- | --- | --- | --- |
| K0_Yalniz_MRI | 0.4778 | 0.435 | 0.6801 | 0.5122 | 0.5444 | 0.7254 |
| K1_MRI_Demo_APOE4 | 0.5218 | 0.4787 | 0.7018 | 0.5787 | 0.6 | 0.7813 |
| K2_MRI_Demo_APOE4_NoroPsik | 0.8642 | 0.8556 | 0.9522 | 0.798 | 0.8 | 0.9354 |
| K3_Tam_Multimodal | 0.925 | 0.9244 | 0.9799 | 0.8986 | 0.9 | 0.985 |
| Yalniz_Klinik_K2 | 0.8559 | 0.8475 | 0.9562 | 0.798 | 0.8 | 0.9419 |
| Yalniz_Klinik_K3 | 0.9241 | 0.927 | 0.9843 | 0.9107 | 0.9111 | 0.9894 |
