# 4. ARA RAPOR — SONUÇLANDIRMA VE DEĞERLENDİRME

## KAPAK

**Proje adı:** Alzheimer Hastalığının Erken Teşhisi İçin 3B Derin Öğrenme Tabanlı Karar Destek Sistemi Geliştirilmesi

**Öğrenciler:**
Ahmet Görkem Yavuz (G231210032) · Ertuğrul Kabaoğlu (G231210376) · Baran Yeşilyurt (G231210078)

**Danışman:** Dr. Öğr. Üyesi Can Yüzkollar

**Ders:** BSM 401 Bilgisayar Mühendisliği Tasarımı — 2026-2027 Güz

**Bölüm:** Sakarya Üniversitesi, Bilgisayar Mühendisliği

**Proje deposu:** https://github.com/YesilBaraN/tasarim-alzheimer

**Rapor tarihi:** 20 Aralık 2026

---

## 1. ÖZET VE NİHAİ MİMARİ

Bu rapor, BSM 401 tasarım projesi kapsamında **ADNI veri tabanı üzerinde** gerçekleştirilen kapsamlı deneysel çalışmaların nihai mimarisini, test sonuçlarını, açıklanabilirlik doğrulamasını, hedefe ulaşma derecesini ve kısıtlarını sunmaktadır. *(Başlangıçta kurulan ortak protokol ve doğrulama iskeleti ADNI onayı beklenirken küçük bir köprü kümesinde sınanmış; projenin tüm bilimsel bulguları ve nihai sonuçları ADNI üzerinde üretilmiştir.)*

ADNI temel (`t = 0`) T1-ağırlıklı MRI kohortu **`N = 2.692`** taramaya (`748` adet `1.5T`, `1.944` adet `3.0T`, **sıfır bozuk dosya**) ölçeklenmiş; sıfır kesişimli **`N = 1.501` bağımsız `3.0T` sıfır-atış dış testi**, çok-üreticili (`SIEMENS`, `GE`, `PHILIPS`) dayanıklılık analizi, katmanlı **AT(N) biyobelirteç füzyonu** ve **`N = 300`** kilitli test taramasında **nicel 3B açıklanabilir yapay zekâ (XAI)** doğrulaması tamamlanmıştır.

### 1.1 Nihai önerilen çift-akışlı ve katmanlı mimari

1. **Standartlaştırılmış ön işleme ve asimetri kanalı:** Kanonik RAS yönlendirme → kafatası sıyırma → N4 bias düzeltme → Nyúl-Udupa yoğunluk uyumlaştırması → 1,8 mm³ izotropik yeniden örnekleme (`96×112×96`) → sabit `1.5T` CN şablonuna 12-DOF GPU afin hizalama → maske içi z-skor kırpma (`[-5, 5]`) → GPU Bayesyen GMM-MRF doku segmentasyonu (`GM`, `CSF`) → sol-sağ hemisferik gri madde asimetrisi:
   $$A_{\text{GM}, i}(z, y, x) = \text{GM}_i(z, y, x) - \text{GM}_i(z, y, W - 1 - x)$$
2. **Çift-akışlı ön eğitimli MR kodlayıcı (sıralı-duyarlı kayıp):**
   - **Akış 1 (`ConvNeXtTiny_25D_MIL`):** `[GM, CSF, T1]` hacminden anatomik olarak sabitlenmiş 10 hipokampal/üç-düzlemli `160×160` kesit çıkarılır; ImageNet ön eğitimli `ConvNeXt-Tiny` omurgası ve Kapılı Dikkat MIL ile 128-boyutlu gömme ($e_i^{\text{2.5D}}$) ve olasılıklar ($p_i^{\text{2.5D}}$) üretilir.
   - **Akış 2 (`MedicalNet3D_Sym4Ch`):** 4-kanallı `[GM, CSF, T1, A_GM]` hacmi `64×72×64` boyutunda, 23 tıbbi veri setinde ön eğitimli 3B ResNet-18'e verilir (sol-sağ çevirmede $A_{\text{GM}}$ işareti ters çevrilir) ve 128-boyutlu gömme ($e_i^{\text{3D}}$) üretilir.
3. **Kat-içi `FCQ-mRMR` ve katmanlı çok-modlu füzyon:** Her eğitim katı içinde 256-boyutlu birleşik gömmeden `FCQ-mRMR` ($K = 40$) ile artıklıksız öznitelikler seçilir; dengeli meta-öğrenici (`0,45 CatBoost + 0,35 LightGBM + 0,20 L2-LogReg`) bunları dört iç içe klinik katmanda (`Katman 0` Yalnız-MR, `Katman B` MR+AT(N) bilişsel testsiz, `K2+AT(N)` döngüselliksiz klinik+AT(N), `K4` Tam çok-modlu) kaynaştırır.
4. **Klinik karar destek ve açıklanabilirlik:** ONNX çıkarım motoru (`KararDestek`), olasılıklar, 3B `Input×Gradient` / Grad-CAM / LRP ısı haritaları ve zorunlu yasal uyarı (*"Bu sistem bir karar destek aracıdır; tek başına tanı yerine geçmez."*).

![Şekil 1: Altı katmanlı nihai sistem mimarisi](sekiller/mimari.png)

---

## 2. NİHAİ YAZILIM YAPISI

| Klasör / Modül | İçerik | Durum |
|---|---|---|
| `adni_egitim/cikti/` | **Deney 1–14** tüm ADNI sonuç tabloları, grafikler, hata analizi ve XAI raporları | ✅ Tamamlandı |
| `onisleme/` | `onisle.py`, `test_onisle.py` — HD-BET, N4, MNI152, z-skor, meta JSON | ✅ Tamamlandı (CI yeşil) |
| `uygulama/ortak/` | Ortak eğitim döngüsü, `StratifiedGroupKFold` bölme, K5 sağlık testi, ONNX, dış test | ✅ Tamamlandı (CI yeşil) |
| `uygulama/` modeller | P01 (`VoxCNN`/`VoxResNet`), P02 (`MedicalNet`), P06 (`LRP`), P07 (`ResAttNet`), P11 (`FCN+DPM`), P12 (`DenseNet-121`) | ✅ Tamamlandı |
| `uygulama/api/` | `tahmin.py` (`KararDestek` ONNX) ve `isi_haritasi.py` (Grad-CAM + oklüzyon) | ✅ Tamamlandı (CI yeşil) |
| `makaleler/` | 15 makale incelemesi (P01–P15, §13 doğrulama dâhil) ve `KARSILASTIRMA-15.md` | ✅ Tamamlandı |
| `makale/` | Türkçe/İngilizce akademik makale taslakları, LaTeX ve yayın figürleri | ✅ Tamamlandı |
| `rapor/` | Ara Rapor 2, 3, 4 (`.md`), diyagramlar (`sekiller/`) ve `md_to_docx.py` | ✅ Tamamlandı |

![Şekil 2: Kullanım senaryoları](sekiller/usecase.png)

![Şekil 3: İlişkisel veritabanı ER diyagramı](sekiller/er.png)

---

## 3. ADNI KOHORT ÖLÇEKLEMESİ VE SIZINTISIZ PROTOKOL

Tüm ADNI deneylerinde **denek düzeyinde bölme** (PROTOKOL K1) ve **kilitli dengeli test kümesi** (PROTOKOL K2) uygulanmış; tüm ölçekleyiciler, CN-referanslı kovaryat regresyonları (`Z = [1, Yaş, Cinsiyet, TIV, GE, Philips, is_3T]`), `ComBatCV` ve `FCQ-mRMR` seçicileri yalnızca her eğitim katı içinde öğrenilmiştir.

| ADNI Kohort / Görev | Toplam ($N$) | `1.5T / 3.0T` | 5-Katlı CV Havuzu | Kilitli Test Kümesi | Amaç |
|---|---:|---|---|---|
| Deney 1–5 (`1.5T` evrim) | `100 → 714` | `714 / 0` | `80 → 624` | `20 → 90` | Ön işleme (`v1→v4`) ve ölçekleme |
| Deney 6–9 (`1.5T` çok-modlu) | `714` | `714 / 0` | `624` / `242` (`s/pMCI`) | `90` / `40` (`s/pMCI`) | `sMCI/pMCI`, `ADNIMERGE2`, GMM-MRF |
| **Deney 10 (Sıfır-atış `3.0T` dış test)** | **`1.501`** | `0 / 1.501` | — *(714 `1.5T` donduruldu)* | **`1.501`** (`356 sMCI/pMCI`) | Alan-dışı genelleme |
| Deney 11 & 13 (Birleşik) | `2.215` | `714 / 1.501` | `1.915` / `538` | `300` / `100` | Mimari, ComBat, difeo, K4 ablasyon |
| Deney 14 (Ara anlık görüntü) | `2.519` | `714 / 1.805` | `2.219` / `546` | `300` / `100` | Makale taslağı karşılaştırma anı |
| **Deney 14 (Nihai Tam Kohort)** | **`2.692`** | **`748 / 1.944`** | **`2.392`** (`984/1.110/298`) / **`601`** (`296/305`) | **`300`** (`100/100/100`) / **`100`** (`50/50`) | **Nihai ADNI değerlendirmesi** |

Tam kohort genişletmesinde (`2.215 → 2.692`, `+477` yeni denek, **`bozuk_dislanan = 0`**) kilitli test kümeleri **birebir korunmuş**, yeni olgular yalnızca 5-katlı çapraz doğrulama havuzuna eklenmiştir. `sCN / cAD` ikili görevi nihai kohortta **`1.314`** denek (`932 sCN / 382 cAD`) üzerinde 5-katlı OOF olarak ölçülmüştür.

---

## 4. KAPSAMLI ADNI TEST VE DEĞERLENDİRME SONUÇLARI

### 4.1 Tek-modlu MR sınıflandırması ve mimari ablasyon

**A) Birleşik ADNI kohortu (`N = 2.215`, Deney 11 & 13) — geniş mimari ve ön işleme ablasyonu:**

| Model / Yöntem | `sCN/cAD` OOF AUC | `sMCI/pMCI` Test F1 / AUC | `CN/MCI/AD` Test F1 / BAcc / AUC |
|---|---:|---:|---:|
| `GMResAtt3D` (sıfırdan 3B CNN) | 0,8917 | 0,6297 / 0,6528 | 0,4601 / 0,4667 / 0,6760 |
| `Cube3D_GatedMIL` (sıfırdan 3B küp) | 0,8185 | 0,3333 / 0,5808 | 0,1667 / 0,3333 / 0,5891 |
| `Cube3D_PatchTransformer` (sıfırdan) | 0,6481 | 0,3333 / 0,5916 | 0,4867 / 0,4833 / 0,6489 |
| `Diffeo_ModGM_Jac_Kovaryat` (GPU SVF) | 0,8487 | 0,5556 / 0,6216 | 0,4600 / 0,4633 / 0,6782 |
| `VBM_GM_Artik_SVM` (afin CN-artık) | 0,9175 | 0,5920 / 0,6824 | 0,4935 / 0,4933 / 0,7029 |
| `KovaryatArtikV2_plus_ComBatCV` | 0,9026 | 0,5920 / 0,6636 | 0,5004 / 0,5033 / 0,7003 |
| `MIL_3Kanal_ResNet50` (2.5B taban) | — | 0,6073 / 0,6836 | 0,5190 / 0,5167 / 0,7001 |
| `MIL_3Kanal_Transformer` (M3T ablasyonu) | — | 0,5773 / 0,6720 | 0,4930 / 0,4867 / 0,6876 |
| `MedicalNet3D_ResNet18` (3-kanal) | 0,9088 | 0,6190 / 0,6796 | 0,5059 / 0,5167 / 0,6894 |
| *`FreeSurfer_ADSP_Ref` (398 morf., üst-sınır)* | *0,9583* | *0,6808 / 0,7224* | *0,5902 / 0,5867 / 0,7799* |

![Şekil 4: Deney 13 yalnız-MR yöntem kıyaslaması](../adni_egitim/cikti/deney13_ileri_yontemler/grafikler/deney13_yalniz_mr_kiyas.png)

**B) Nihai ADNI tam kohortu (`N = 2.692`, Deney 14) — önerilen çift-akış yalnız-MR modelleri:**

| Model | `sCN/cAD` OOF F1 / AUC / BAcc | `sMCI/pMCI` Test F1 / AUC / BAcc | `CN/MCI/AD` Test F1 / AUC / BAcc |
|---|---:|---:|---:|
| **`MedicalNet3D_Sym4Ch`** (+L-R asimetri) | 0,8247 / 0,9059 / 0,8415 | 0,6162 / 0,6912 / 0,6200 | 0,5335 / 0,7071 / 0,5400 |
| **`ConvNeXtTiny_25D_MIL`** (önerilen) | **0,8755 / 0,9446 / 0,8843** | **0,6270 / 0,7108 / 0,6300** | **0,5860 / 0,7628 / 0,5967** |

Nihai tam kohortta `ConvNeXtTiny_25D_MIL`, yalnızca yapısal MR kullanarak **`sCN/cAD` OOF AUC = `0,9446` (BAcc = `0,8843`)** değerine ulaşarak projenin birincil hedefi olan **AD vs. CN ≥ %85 BAcc ve ≥ 0,90 AUC** ölçütünü aşmıştır. 3-sınıf `CN/MCI/AD` görevinde ise saatler süren `FreeSurfer` yüzey rekonstrüksiyonu olmadan **`0,5860` F1 / `0,5967` BAcc / `0,7628` AUC** elde ederek 398-öznitelikli üst-sınır referansına (`0,5902` F1 / `0,5867` BAcc) eşitlenmiştir.

![Şekil 5: Deney 14 tam kohort yalnız-MR kıyaslaması](../adni_egitim/cikti/deney14_tam_kohort_ve_teknofest/grafikler/deney14_yalniz_mr_kiyas.png)

### 4.2 Katmanlı çok-modlu ve AT(N) biyobelirteç füzyonu (Deney 14, `N = 2.692`)

| Füzyon katmanı (`mRMR K=40 + CatBoost/LGBM/LogReg`) | `sMCI/pMCI` OOF AUC | `sMCI/pMCI` Test F1 / AUC / BAcc | `CN/MCI/AD` Test F1 / AUC / BAcc |
|---|---:|---:|---:|
| `Yalniz_MR_Olasilik_CatBoost` | 0,6594 | 0,5968 / 0,7500 / 0,6200 | 0,5771 / 0,7532 / 0,5833 |
| `Yalniz_MR_DerinGomme_mRMR_CatBoost` | 0,4158 | 0,5524 / 0,7232 / 0,5900 | 0,4961 / 0,7574 / 0,5567 |
| **Katman B:** `MR (mRMR) + AT(N)` *(bilişsel test yok)* | 0,7018 | **0,6862 / 0,7264 / 0,6900** | **0,5840 / 0,7908 / 0,6167** |
| **Katman K2:** `MR (mRMR) + Klinik` *(`MMSE`/`CDRSB` hariç)* | 0,8246 | 0,7565 / **0,8480** / 0,7600 | 0,8485 / 0,9534 / 0,8500 |
| **Katman K2 + AT(N):** *(döngüselliksiz klinik + AT(N))* | 0,8396 | **0,7800** / 0,8224 / **0,7800** | 0,8396 / 0,9528 / 0,8400 |
| **Katman K3:** `MR (mRMR) + Tam Klinik` | 0,8253 | 0,7596 / 0,8444 / 0,7600 | **0,8831 / 0,9754 / 0,8833** |
| **Katman K4:** `Tam Çok-Modlu (MR + Klinik + AT(N))` | **0,8434** | **0,7599** / 0,8292 / 0,7600 | **0,8764 / 0,9740 / 0,8767** |

*(Karşılaştırma notu: Ara `N = 2.519` anlık görüntüsünde Katman B `sMCI/pMCI` Test F1 = `0,7396`, `K4` 3-sınıf Test F1 = `0,8702` / AUC = `0,9744`; Deney 13 `N = 2.215` üzerinde `K4` `sMCI/pMCI` OOF AUC = `0,8593` olarak kaydedilmiştir.)*

- **Bilişsel testsiz AT(N) katkısı (`Katman B`):** Hiçbir bilişsel ölçek kullanmadan `sMCI/pMCI` Test F1 **`0,5524 → 0,6862`** (`+13,38` puan) ve 3-sınıf Test AUC **`0,7574 → 0,7908`** yükselmiştir.
- **Döngüselliksiz doğrulama (`K2 + AT(N)`):** `MMSE` ve `CDRSB` çıkarıldığında dahi `sMCI/pMCI` Test F1 **`0,7800`** ve 3-sınıf Test AUC **`0,9528`** düzeyindedir.
- **Tam çok-modlu (`K3 / K4`):** 3-sınıf görevde **`0,8764–0,8831` Test F1** ve **`0,9740–0,9754` Test AUC** elde edilmektedir.

![Şekil 6: Deney 14 hibrit CatBoost ve K4 AT(N) çok-modlu sonuçları](../adni_egitim/cikti/deney14_tam_kohort_ve_teknofest/grafikler/deney14_hibrit_catboost_k4.png)

### 4.3 Sıfır-atış alan-dışı genelleme (`1.5T → 3.0T`) ve çok-üreticili dayanıklılık

**A) Sıfır-atış dış test (Deney 10, `N = 1.501`):** Yalnızca `714` adet `1.5T` tarama ile eğitilen modeller dondurularak hiç görmedikleri `1.501` adet `3.0T` taramada (`356 sMCI/pMCI`) sınanmıştır:
- 3-sınıf `VBM_GM_Artik_SVM`: `1.5T` iç test AUC = `0,7209` → `3.0T` dış test **`0,6820`** (`-0,039`).
- `sMCI/pMCI` 3-model topluluğu: `1.5T` iç test AUC = `0,6150` → `3.0T` dış test **`0,6512`** (`F1 = 0,6111`).
- Tek-alan eğitimde az temsil edilen `PHILIPS` cihazlarında düşüş gözlenmiştir (`SIEMENS` AUC `0,6880` vs. `PHILIPS` `0,6439`).

![Şekil 7: Deney 10 — 1.5T iç test vs 3.0T sıfır-atış dış test genellemesi](../adni_egitim/cikti/deney10_3t_dis_test/grafikler/deney10_15t_vs_3t_genelleme.png)

**B) Ortak `1.5T + 3.0T` eğitimi sonrası üretici kırılımı (Deney 14, `N = 2.692`):**

| Alt grup (Kilitli test) | 3-sınıf ($n$) | `MR+AT(N)` AUC | `K4` F1 / AUC | `sMCI/pMCI` ($n$) | `MR+AT(N)` AUC | `K4` F1 / AUC |
|---|---:|---:|---:|---:|---:|---:|
| **Alan: `1.5T`** | 107 | 0,7781 | **0,9255 / 0,9925** | 44 | 0,7839 | 0,7708 / 0,8437 |
| **Alan: `3.0T`** | 193 | 0,7936 | **0,8464 / 0,9631** | 56 | 0,5891 | 0,6621 / 0,7837 |
| **Üretici: `GE`** | 57 | 0,7996 | **0,9100 / 0,9884** | 25 | 0,8403 | 0,8571 / 0,9722 |
| **Üretici: `PHILIPS`** | 39 | 0,8149 | **0,8808 / 0,9755** | 17 | 0,7286 | 0,7167 / 0,9000 |
| **Üretici: `SIEMENS`** | 204 | 0,7811 | **0,8645 / 0,9694** | 58 | 0,6440 | 0,7047 / 0,7622 |

Ortak eğitim, Deney 10'da saptanan `PHILIPS` açığını kapatmıştır: 3-sınıf `K4` altında **tüm üreticilerde Test AUC > `0,969`** ve `MR + AT(N)` altında **`PHILIPS` (`0,8149`) ≥ `GE` (`0,7996`) ≥ `SIEMENS` (`0,7811`)** elde edilmiştir.

![Şekil 8: Deney 11 veri ölçekleme kıyaslaması](../adni_egitim/cikti/deney11_tam_veri_15t_3t/grafikler/deney11_olcekleme_kiyas.png)

### 4.4 Nicel açıklanabilirlik (XAI) ve nörobiyolojik doğrulama (Deney 12, `N = 300`)

`300` kilitli ADNI 3-sınıf test taramasının tamamında yapılan istatistiksel doğrulama sonuçları:

| XAI yöntemi | Ölçüt | Değer | `p`-değeri |
|---|---|---:|---:|
| **3B Grad-CAM** | MTL zenginleşme oranı (Hipokampus+Entorhinal / tüm beyin) | **1,0760×** | `8,12 × 10⁻⁷` |
| **3B `Input×Gradient`** | MTL zenginleşme oranı (Hipokampus+Entorhinal / tüm beyin) | **1,2459×** | **`6,74 × 10⁻¹⁷`** |
| 3B `Input×Gradient` | Hipokampal atıf vs. gerçek hipokampal GM atrofisi ($N=300$) | **$r = 0,4195$** | **`3,22 × 10⁻¹⁴`** |
| 3B `Input×Gradient` | Hipokampal atıf vs. `CDRSB` ($N=266$) | **$r = 0,2407$** | `7,34 × 10⁻⁵` |
| 3B `Input×Gradient` | Hipokampal atıf vs. `ADAS13` ($N=264$) | **$r = 0,2004$** | `1,06 × 10⁻³` |
| 3B `Input×Gradient` | Hipokampal atıf vs. `MMSCORE` ($N=266$) | $r = -0,1898$ | `1,88 × 10⁻³` |
| 2.5B MIL Grad-CAM | Hipokampal atıf vs. gerçek hipokampal GM atrofisi ($N=300$) | $r = 0,1664$ | `3,86 × 10⁻³` |

![Şekil 9: Deney 12 — XAI ve nörobiyolojik korelasyon paneli](../adni_egitim/cikti/deney12_xai_nicel_dogrulama/grafikler/xai_korelasyon_paneli.png)

![Şekil 10: Deney 12 — CN, sMCI, pMCI ve AD örnek vaka XAI paneli](../adni_egitim/cikti/deney12_xai_nicel_dogrulama/grafikler/xai_vaka_paneli_cn_smci_pmci_ad.png)

### 4.5 ADNI olumsuz ablasyonlar ve çıkarılan dersler

- **Sıfırdan 3B küp ve transformer ağları (`Cube3D_GatedMIL`, `Cube3D_PatchTransformer`):** `N = 2.215` ölçeğinde bile ön eğitimli `ConvNeXt-Tiny` 2.5B MIL ve `MedicalNet3D` modellerinin gerisinde kalmıştır (`sMCI/pMCI` Test AUC: `0,58–0,59` vs. `0,71`).
- **Agresif GPU difeomorfik (SVF) kayıt:** Yerel atrofiyi şablona aşırı büktüğü için `sCN/cAD` AUC'yi `0,9175 → 0,8487` düşürmüştür; 12-DOF afin hizalama makro-yapısal atrofiyi daha iyi korumaktadır.
- **Denetimsiz `ComBatCV`:** 3-sınıf VBM F1'i sınırlı artırmış (`0,4935 → 0,5004`), ancak `sCN/cAD` kontrastını hafifçe zayıflatmıştır (`0,9175 → 0,9026`).
- **MCI sınır örtüşmesi (Deney 4 hata analizi):** 3-sınıf hataların **%85,7'si** komşu `CN↔MCI` / `MCI↔AD` sınırından kaynaklanmaktadır; yalnızca `CN↔AD` hatası %14,3'tür.

### 4.6 Sızıntısız ADNI literatürü ile karşılaştırma

| Çalışma | Modalite / Mimari | `AD vs CN` AUC | `sMCI vs pMCI` AUC | 3-Sınıf (`CN/MCI/AD`) | Alan-dışı / Dış test | Nicel XAI |
|---|---|:---:|:---:|:---:|:---:|:---:|
| Korolev vd. (2017) [1] | 3B VoxCNN / ResNet (sMRI) | 0,88 | ~0,50–0,60 | — | Hayır | Hayır |
| Wen vd. (2020) [3] | 3B/2B CNN Denetim | 0,85–0,92 | 0,68–0,74 | — | AIBL / OASIS | Hayır |
| Lian vd. (2020) [13] | H-FCN Yama CNN (sMRI) | 0,95 | 0,78 | — | ADNI-1→ADNI-2 | Yama |
| Zhang vd. (2021) [7] | 3D ResAttNet (sMRI) | 0,94 | 0,76 | — | Hayır | Nitel |
| Jang & Hwang (2022) [14] | M3T Transformer (sMRI) | 0,96 | — | — | AIBL / OASIS | Dikkat |
| **Bizim — Çift-Akış Yalnız-MR** | `ConvNeXt-Tiny` MIL + `MedNet3D-Sym4Ch` | **0,945** | **0,711 Test** | **F1 0,586 / AUC 0,763** | **`1.5T→3.0T` (`N=1.501`)** | **Evet (`r=0,42`)** |
| **Bizim — `MR + AT(N)` (Bilişsel yok)** | `mRMR` + AT(N) | — | **0,726 Test (F1 0,686)** | **F1 0,584 / AUC 0,791** | Çok-üreticili | Evet (`N=300`) |
| **Bizim — `K2+AT(N)` / `K4 Tam`** | `mRMR` + `CatBoost` | — | **0,829 Test / 0,843 OOF** | **F1 0,876 / AUC 0,974** | Tüm üreticiler > `0,969` | Evet (`N=300`) |

---

## 5. SONUÇ, HEDEFE ULAŞMA DERECESİ VE ÖNERİLER

### 5.1 Gereksinim ve hedefe ulaşma özeti

| No | Hedef / Gereksinim | Durum | Kanıt / Açıklama |
|---|---|---|---|
| FR-1 / FR-2 | DICOM/NIfTI kabul ve otomatik ön işleme | ✅ Sağlandı | ADNI `N=2.692` (`0` bozuk), GPU 12-DOF + Bayesyen GMM-MRF |
| FR-3 / FR-4 | AD/MCI/NC olasılıkları ve XAI haritaları | ✅ Sağlandı | LRP, Grad-CAM, DPM, 3B `Input×Gradient` (`r=0,42`) |
| FR-5 | Çoklu mimarinin ortak protokolde kıyası | ✅ Sağlandı | ADNI Deney 1–14 + `uygulama/` 6 literatür mimarisi |
| FR-6 / FR-7 | ONNX dışa aktarma ve çıkarım API'si | ✅ Sağlandı | `onnx_disa_aktar.py` (fark `1,9e-06`) + `KararDestek` |
| FR-8–FR-10 | Web arayüzü, VT ve rol yönetimi | ⚠ Kısmi | E1–E7 mock-up, ER şeması ve API çekirdeği hazır; tam UI sonraki adım |
| NFR-1 | AD-NC hedefi: BAcc ≥ %85, AUC ≥ 0,90 | ✅ **Aşıldı** | Yalnız-MR `sCN/cAD` **BAcc = `0,8843`, AUC = `0,9446`** |
| NFR-3–NFR-6 | Tekrarlanabilirlik, DUA gizliliği, CI, lisans | ✅ Sağlandı | Sabit tohum, sıfır kesişim, Windows+Ubuntu CI, MIT/Apache/BSD |

### 5.2 Güçlü yönler

1. **Veri sızıntısız ADNI ölçeği:** `N = 2.692` temel tarama, kilitli dengeli Test (`300` ve `100`), kat-içi `FCQ-mRMR` ve kovaryat öğrenimi.
2. **Alan-dışı ve çok-üreticili dayanıklılık:** `N = 1.501` sıfır-atış `1.5T → 3.0T` testi ve `GE / PHILIPS / SIEMENS` kırılımında `> 0,969` AUC.
3. **Klinik olarak dürüst katmanlama:** Bilişsel testsiz `MR + AT(N)` ve döngüselliksiz `K2 + AT(N)` katmanlarının `K4` tam füzyondan ayrı raporlanması.
4. **Nicel nörobiyolojik XAI:** `300` test taramasında `p = 3,22 × 10⁻¹⁴` ile hipokampal doğrulama.

### 5.3 Kısıtlılıklar ve gelecek çalışmalar

1. **Kesitsel MR sınırı:** Diskteki ham ADNI arşivinde denek başına yalnızca temel (`t = 0`) tarama bulunduğundan boylamsal atrofi hızı ($\Delta\text{GM}/\Delta t$) henüz modellenememiştir.
2. **ADNI-dışı bağımsız dış doğrulama:** İleri aşamada `OASIS-3` veya `AIBL` kohortlarında ADNI çift-akış modelinin sıfır-atış testi önerilmektedir.
3. **Tam web arayüzü:** Hazır `KararDestek` ONNX sınıfı ve E1–E7 mock-up ekranlarının FastAPI + React tabanlı klinik arayüze bağlanması.
4. **Eksik AT(N) ölçümleri:** Daha yüksek plazma `p-Tau217` kapsama oranı `Katman B` duyarlılığını daha da artıracaktır.

---

## 6. KAYNAKLAR

[1] S. Korolev, A. Safiullin, M. Belyaev, and Y. Dodonova, "Residual and plain convolutional neural networks for 3D brain MRI classification," in *Proc. IEEE 14th Int. Symp. Biomed. Imaging (ISBI)*, 2017, pp. 835–838.  
[2] S. Chen, K. Ma, and Y. Zheng, "Med3D: Transfer learning for 3D medical image analysis," *arXiv:1904.00625*, 2019.  
[3] J. Wen *et al.*, "Convolutional neural networks for classification of Alzheimer's disease: Overview and reproducible evaluation," *Medical Image Analysis*, vol. 63, Art. no. 101694, 2020.  
[4] G. Folego *et al.*, "Alzheimer's disease detection through whole-brain 3D-CNN MRI," *Frontiers in Bioengineering and Biotechnology*, vol. 8, Art. no. 534592, 2020.  
[5] E. Yagis *et al.*, "Effect of data leakage in brain MRI classification using 2D convolutional neural networks," *Scientific Reports*, vol. 11, Art. no. 22544, 2021.  
[6] M. Böhle, F. Eitel, M. Weygandt, and K. Ritter, "Layer-wise relevance propagation for explaining deep neural network decisions in MRI-based Alzheimer's disease classification," *Frontiers in Aging Neuroscience*, vol. 11, Art. no. 194, 2019.  
[7] X. Zhang *et al.*, "An explainable 3D residual self-attention deep neural network for joint atrophy localization and Alzheimer's disease diagnosis using structural MRI," *IEEE J. Biomed. Health Inform.*, vol. 26, no. 11, pp. 5289–5297, 2021.  
[8] M. Dyrba *et al.*, "Improving 3D convolutional neural network comprehensibility via interactive visualization of relevance maps: Evaluation in Alzheimer's disease," *Alzheimer's Research & Therapy*, vol. 13, Art. no. 191, 2021.  
[9] G. M. Hoang *et al.*, "A reproducible 3D convolutional neural network with dual attention module (3D-DAM) for Alzheimer's disease classification," *arXiv:2310.12574*, 2023.  
[10] D. Jin *et al.*, "Generalizable, reproducible, and neuroscientifically interpretable imaging biomarkers for Alzheimer's disease," *Advanced Science*, vol. 7, no. 14, Art. no. 2000675, 2020.  
[11] S. Qiu *et al.*, "Development and validation of an interpretable deep learning framework for Alzheimer's disease classification," *Brain*, vol. 143, no. 6, pp. 1920–1933, 2020.  
[12] B. Solano-Rojas and R. Villalón-Fonseca, "A low-cost three-dimensional DenseNet neural network for Alzheimer's disease early discovery," *Sensors*, vol. 21, no. 4, Art. no. 1302, 2021.  
[13] C. Lian *et al.*, "Hierarchical fully convolutional network for joint atrophy localization and Alzheimer's disease diagnosis using structural MRI," *IEEE Trans. Pattern Anal. Mach. Intell.*, vol. 42, no. 4, pp. 880–893, 2020.  
[14] J. Jang and D. Hwang, "M3T: Three-dimensional medical image classifier using multi-plane and multi-slice transformer," in *Proc. IEEE/CVF CVPR*, 2022, pp. 20718–20729.  
[15] N. J. Dhinagar *et al.*, "Video and synthetic MRI pre-training of 3D vision architectures for neuroimage analysis," *arXiv:2309.04651*, 2023.  
[16] Alzheimer's Disease Neuroimaging Initiative (ADNI), "Data Use Agreement." https://adni.loni.usc.edu  
[17] D. S. Marcus *et al.*, "Open Access Series of Imaging Studies (OASIS): Cross-sectional MRI data," *J. Cogn. Neurosci.*, vol. 19, no. 9, pp. 1498–1507, 2007.  
[18] M. J. Cardoso *et al.*, "MONAI: An open-source framework for deep learning in healthcare," *arXiv:2211.02701*, 2022.  
[19] F. Isensee *et al.*, "Automated brain extraction of multisequence MRI using artificial neural networks," *Human Brain Mapping*, vol. 40, no. 17, pp. 4952–4964, 2019.  
[20] N. J. Tustison *et al.*, "N4ITK: Improved N3 bias correction," *IEEE Trans. Med. Imaging*, vol. 29, no. 6, pp. 1310–1320, 2010.

---

## 7. EKLER

### Ek A — ADNI deney dizini

| Deney | Klasör | Öne çıkan kapsam |
|---|---|---|
| Deney 1–5 | `adni_egitim/cikti/deney1..5_*` | `100 → 714` denek `1.5T` ölçekleme ve `v1→v4` MNI geçişi |
| Deney 6–9 | `adni_egitim/cikti/deney6..9_*` | `sMCI/pMCI`, `ADNIMERGE2`, Bayesyen GMM-MRF |
| Deney 10 | `adni_egitim/cikti/deney10_3t_dis_test/` | `1.5T → 3.0T` sıfır-atış dış test (`N = 1.501`) |
| Deney 11 | `adni_egitim/cikti/deney11_tam_veri_15t_3t/` | `N = 2.215` birleşik eğitim ve M3T Transformer ablasyonu |
| Deney 12 | `adni_egitim/cikti/deney12_xai_nicel_dogrulama/` | `N = 300` nicel 3B XAI doğrulaması |
| Deney 13 | `adni_egitim/cikti/deney13_ileri_yontemler/` | `ComBatCV`, difeomorfik SVF, `FreeSurfer` ref., `Cube3D`, `K4 AT(N)` |
| Deney 14 | `adni_egitim/cikti/deney14_tam_kohort_ve_teknofest/` | **Tam kohort `N = 2.692`**, asimetri kanalı, `ConvNeXt-Tiny` MIL, `mRMR+CatBoost` |

### Ek B — Doğrulama ve `.docx` dönüşüm komutları

```powershell
# 1. Model, ön işleme ve PROTOKOL K5 sağlık testleri
python uygulama\test_model.py
python onisleme\test_onisle.py
python uygulama\ortak\saglik_testi.py

# 2. Raporların Word (.docx) biçimine dönüştürülmesi
python rapor\md_to_docx.py rapor\ARA-RAPOR-3-UYGULAMA.md rapor\ARA-RAPOR-3-UYGULAMA.docx
python rapor\md_to_docx.py rapor\ARA-RAPOR-4-SONUCLANDIRMA.md rapor\ARA-RAPOR-4-SONUCLANDIRMA.docx
```

### Ek C — Ekip içi iş bölümü ve katkılar

| Ekip üyesi | İncelenen makaleler | Uygulanan modeller | Ek sorumluluklar |
|---|---|---|---|
| **Baran Yeşilyurt** (G231210078) | P01–P05 | P01 (`VoxCNN`/`VoxResNet`), P02 (`MedicalNet`) | Ortak altyapı, `PROTOKOL.md`, ön işleme, CI, ONNX/API |
| **Ahmet Görkem Yavuz** (G231210032) | P06–P10 | P06 (`BohleCNN3D` + LRP), P07 (`ResAttNet` + Grad-CAM) | Gereksinim analizi, use-case, E1–E7 mock-up, XAI doğrulama |
| **Ertuğrul Kabaoğlu** (G231210376) | P11–P15 | P11 (`QiuFCN3D` + DPM), P12 (`DenseNet-121`) | Sistem mimarisi, ER, akış diyagramları, Gantt |
