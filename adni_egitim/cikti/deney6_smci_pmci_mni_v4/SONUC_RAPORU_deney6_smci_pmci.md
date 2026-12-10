# Deney 6 — Longitudinal `sMCI vs pMCI` ve `sCN vs cAD` Transfer Öğrenme Raporu

- **Tarih / Commit:** `2026-12-07T18:37:16` | `ce5f537` | `NVIDIA GeForce RTX 4060 Laptop GPU`
- **Faz 1 (Ön-Eğitim):** `sCN` vs `cAD` (`N=287`, 5-Kat CV, `sMCI/pMCI` ile 0 denek kesişimi)
- **Faz 2 & 3 (Hedef Görev):** `sMCI` (>=22 ay stabil) vs `pMCI` (AD'ye dönüşen) — CV `N=242` | Kilitli Test `N=40` (`20 sMCI + 20 pMCI`)
- **En İyi Test Sonucu:** `resnet50 (Transfer+ZeroShot Harman)` — Test AUC=`0.6650`, Test BAcc=`0.5750`, Test Macro-F1=`0.5683`

| Yontem | OOF_AUC | OOF_BAcc | Test_AUC | Test_BAcc | Test_F1 | Test_Sens_pMCI | Test_Spec_sMCI | Esik |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| efficientnet_b0 (sCN/cAD Zero-Shot) | 0.6533 | 0.6139 | 0.6125 | 0.55 | 0.5396 | 0.7 | 0.4 | 0.32 |
| efficientnet_b0 (Dogrudan sMCI/pMCI) | 0.6176 | 0.612 | 0.485 | 0.475 | 0.447 | 0.7 | 0.25 | 0.45 |
| efficientnet_b0 (Transfer sCN/cAD -> sMCI/pMCI) | 0.6646 | 0.6584 | 0.575 | 0.5 | 0.4987 | 0.45 | 0.55 | 0.51 |
| efficientnet_b0 (Hibrit Meta LR+LGBM) | 0.5767 | 0.5755 | 0.555 | 0.55 | 0.5396 | 0.7 | 0.4 | 0.46 |
| efficientnet_b0 (Transfer+ZeroShot Harman) | 0.6502 | 0.6348 | 0.6025 | 0.55 | 0.55 | 0.55 | 0.55 | 0.49 |
| resnet50 (sCN/cAD Zero-Shot) | 0.6755 | 0.6435 | 0.6525 | 0.625 | 0.6229 | 0.55 | 0.7 | 0.5 |
| resnet50 (Dogrudan sMCI/pMCI) | 0.6522 | 0.6335 | 0.515 | 0.525 | 0.4689 | 0.85 | 0.2 | 0.49 |
| resnet50 (Transfer sCN/cAD -> sMCI/pMCI) | 0.6638 | 0.6698 | 0.6575 | 0.525 | 0.51 | 0.35 | 0.7 | 0.52 |
| resnet50 (Hibrit Meta LR+LGBM) | 0.5564 | 0.5586 | 0.61 | 0.6 | 0.596 | 0.7 | 0.5 | 0.53 |
| resnet50 (Transfer+ZeroShot Harman) | 0.6395 | 0.616 | 0.665 | 0.575 | 0.5683 | 0.45 | 0.7 | 0.51 |
| convnext_tiny (sCN/cAD Zero-Shot) | 0.6762 | 0.6401 | 0.5825 | 0.5 | 0.5 | 0.5 | 0.5 | 0.51 |
| convnext_tiny (Dogrudan sMCI/pMCI) | 0.6448 | 0.6272 | 0.4725 | 0.5 | 0.4792 | 0.7 | 0.3 | 0.51 |
| convnext_tiny (Transfer sCN/cAD -> sMCI/pMCI) | 0.6665 | 0.6372 | 0.565 | 0.575 | 0.5726 | 0.5 | 0.65 | 0.51 |
| convnext_tiny (Hibrit Meta LR+LGBM) | 0.5222 | 0.5449 | 0.47 | 0.525 | 0.3866 | 1.0 | 0.05 | 0.4 |
| convnext_tiny (Transfer+ZeroShot Harman) | 0.6444 | 0.6351 | 0.59 | 0.55 | 0.5455 | 0.45 | 0.65 | 0.57 |
| uc_omurga_zero_shot_topluluk | 0.6734 | 0.6417 | 0.6275 | 0.575 | 0.5747 | 0.6 | 0.55 | 0.48 |
| uc_omurga_dogrudan_topluluk | 0.6615 | 0.6288 | 0.49 | 0.5 | 0.4987 | 0.45 | 0.55 | 0.58 |
| uc_omurga_transfer_topluluk | 0.6795 | 0.6542 | 0.62 | 0.6 | 0.599 | 0.55 | 0.65 | 0.5 |
| uc_omurga_hibrit_meta_topluluk | 0.5738 | 0.5493 | 0.5525 | 0.575 | 0.5726 | 0.65 | 0.5 | 0.49 |
| uc_omurga_transfer_zeroshot_harman | 0.6582 | 0.6348 | 0.6125 | 0.575 | 0.5747 | 0.6 | 0.55 | 0.51 |
