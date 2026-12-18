# ADNI 3B T1 sMRI Eğitim ve Değerlendirme Hattı (`adni_egitim`)

## Zorunlu Deney, Klasör ve Loglama Politikası
- Her yeni deney veya çalışma için hem **`adni_egitim/deneyler/deney<N>_<kisa_aciklama>/`** (ön işleme, etiketleme, eğitim, analiz betikleri) hem de **`adni_egitim/cikti/deney<N>_<kisa_aciklama>/`** (ağırlıklar, kayıtlar, grafikler, raporlar) şeklinde ayrı klasör açılır.
- Paylaşılan çekirdek yardımcılar yalnızca **`adni_egitim/ortak/`** altında tutulur; `adni_egitim/` köküne doğrudan yeni `.py` dosyası konulmaz.
- Mevcut bir deney klasörünün üzerine yazmak yasaktır (yeni eğitim betikleri dolu çıktı klasörünü gördüğünde `--uzerine_yaz` açıkça verilmedikçe hata vererek durur).
- Her deney klasörü kendi `deney_yapilandirma.json`, `kayitlar/`, `agirliklar/`, `grafikler/`, `karsilastirma_tablosu_*.csv` ve `SONUC_RAPORU_*.md` çıktılarını bağımsız şekilde barındırır.
- Her tamamlanan deney sonrasında `adni_egitim/cikti/DENEY_INDEKSI.md` dosyasına **eski satırları silmeden** yeni satır eklenir.
- **Standart Epoch Loglama Kalıbı (`adni_egitim/ortak/ortak_log.py`):** Tüm PyTorch eğitimlerinde hiçbir epoch atlanmadan her epoch sonunda `Train | Val | Test` tüm temel metrikler (`L`, `Acc`, `F1`/`BF1`, `BAcc`, `AUC`, `Gap`, `*EN IYI*`, süre) canlı (`flush=True`) basılır.

Bu modül, ADNI 1.5T ve 3.0T 3B T1 sMRI kohortları (`N=100` başlangıçtan `N=2519` birleşik tam kohorta kadar) üzerinde ön işleme, MNI152 hizalama, Bayesyen GM/CSF segmentasyonu, longitudinal `sMCI/pMCI` kestirimi, `ADNIMERGE2` multimodal / `AT(N)` biyobelirteç füzyonu, bağımsız 3.0T dış testi ve nicel XAI doğrulamasını sızıntısız 5-kat çapraz doğrulama ve kilitli test protokolüyle yürütür. Tüm deneylerin özet tablosu [`cikti/DENEY_INDEKSI.md`](cikti/DENEY_INDEKSI.md) dosyasındadır.

## Klasör Yapısı
- **`ortak/`**: DICOM ön işleme, sızıntısız bölme/veri yükleyici, ortak model mimarileri ve değişmez epoch loglama (`ortak_log.py`).
- **`deneyler/`**: Her deney için izole betik klasörü:
  - `deney1_4_temel_v1_v3/`: İlk temel 1.5T deneyleri (v1–v3, 100–492 denek).
  - `deney5_714denek_mni_v4/`: 714 denek MNI152 + Nyúl + Hipokampal MIL (v4).
  - `deney6_smci_pmci_mni_v4/`: DXSUM longitudinal `sCN/cAD` → `sMCI/pMCI` transferi.
  - `deney7_adnimerge_multimodal_v5/`: `ADNIMERGE2` katmanlı multimodal füzyon + E2E FiLM.
  - `deney8_gm_kovaryat_v6/`: Bayesyen GM/CSF + CN kovaryat artığı + VBM-SVM / GMResAtt3D / MIL-3ch.
  - `deney9_gm_multimodal_v7/`: GM+Kovaryat + ADNIMERGE2 birleşik hat.
  - `deney10_ablasyon_denetim/`: CV seçimi, eşli anlamlılık testleri, katman ve kovaryat ablasyonları.
  - `deney10_3t_dis_test/`: Sıfır kesişimli bağımsız 3.0T dış testi (`N=1501` 3-sınıf, `N=356` `sMCI/pMCI`).
  - `deney11_tam_veri_15t_3t/`: `1.5T + 3.0T` birleşik tam veri (`N=2215`) Yalnız-MR ve multimodal.
  - `deney12_xai_nicel_dogrulama/`: 3B Grad-CAM, 3B Input×Gradient ve 2.5D MIL/E2E Grad-CAM nicel hipokampal doğrulaması.
  - `deney13_ileri_yontemler/`: `ComBatCV`, diffeomorfik Jacobian / FreeSurfer referansı, `Cube3D MIL`, `MedicalNet3D` ve `K4 AT(N)` biyobelirteçleri.
  - `deney14_tam_kohort_ve_teknofest/`: Genişletilmiş tam kohort (`N=2519`), `MedicalNet3D-Sym4Ch`, `ConvNeXt-Tiny 2.5D MIL` ve `mRMR + CatBoost` `K4` füzyonu.
- **`cikti/`**: Her deneyin bağımsız sonuç raporu, karşılaştırma tabloları, grafikleri ve `DENEY_INDEKSI.md`.

## Kurulan Boru Hattı (Temel Katmanlar)
1. **Kafa İçi Beyin Çıkarımı (`ortak/dicom_onisle.py`):**
   - `ImageOrientationPatient` + `ImagePositionPatient` ile kanonik `(Axial +S, Row +P, Col +L)` eksen hizalama.
   - En üst kafa kesitinden aşağıya `150 mm` keserek boyun/çene temizliği + `8.0 mm` fiziksel mesafe dönüşümüyle deri/yağ/kafatası soyma + `20 mm` B1 bias alanı düzeltmesi + Z-skor normalizasyonu → `(64, 128, 128)` `float16` `.npy`.
2. **Sızıntısız Bölme ve RAM Önbellekli Veri Artırma (`ortak/bolme_ve_veri.py`):**
   - Denek düzeyinde kilitli test + 5 katlı tabakalı CV (tüm ön işleme, kovaryat artığı, mRMR seçimi ve kalibrasyon yalnızca eğitim katlarında sığdırılır).
3. **Model Mimarileri (`ortak/modeller.py`, `ortak/modeller_v4.py` ve `deney13`–`deney14`):**
   - `VBM-SVM`, `GMResAtt3D`, `MedicalNet3D` / `MedicalNet3D-Sym4Ch` (L-R asimetri 4. kanalı)
   - `ConvNeXt-Tiny`, `EfficientNet-B0`, `ResNet50` (Tri-Planar Axial+Coronal+Sagittal 2.5D MIL)
   - Katmanlı multimodal + `AT(N)` füzyon (`CatBoost` / `LightGBM` / `LogReg` + E2E FiLM)

## Çalıştırma Komutları (`torchVenv`)

```powershell
# 1. Kafa içi ön işleme + bölme üretimi (ortak çekirdek)
.\torchVenv\Scripts\python.exe adni_egitim\ortak\dicom_onisle.py
.\torchVenv\Scripts\python.exe adni_egitim\ortak\bolme_ve_veri.py

# 2. Deney 1-4 (v1-v3) duman testi ve eğitim
.\torchVenv\Scripts\python.exe adni_egitim\deneyler\deney1_4_temel_v1_v3\duman_testi.py
.\torchVenv\Scripts\python.exe -u adni_egitim\deneyler\deney1_4_temel_v1_v3\egit_ve_degerlendir.py --gorev uc --epoch 45 --sabir 12

# 3. Deney 6 longitudinal sMCI/pMCI
.\torchVenv\Scripts\python.exe adni_egitim\deneyler\deney6_smci_pmci_mni_v4\longitudinal_etiketle.py --ozet_json adni_egitim\cikti\deney6_smci_pmci_mni_v4\kohort_ozeti.json
.\torchVenv\Scripts\python.exe -u adni_egitim\deneyler\deney6_smci_pmci_mni_v4\egit_v5_longitudinal.py --cikti adni_egitim\cikti\deney6_smci_pmci_mni_v4

# 4. Deney 7 ADNIMERGE2 multimodal, Deney 8 GM+Kovaryat & Deney 9 Nihai Birlesik
.\torchVenv\Scripts\python.exe -u adni_egitim\deneyler\deney7_adnimerge_multimodal_v5\egit_v6_multimodal.py --cikti adni_egitim\cikti\deney7_adnimerge_multimodal_v5
.\torchVenv\Scripts\python.exe -u adni_egitim\deneyler\deney8_gm_kovaryat_v6\egit_v7_gm_kovaryat.py --cikti adni_egitim\cikti\deney8_gm_kovaryat_v6
.\torchVenv\Scripts\python.exe -u adni_egitim\deneyler\deney9_gm_multimodal_v7\egit_v8_gm_multimodal.py --cikti adni_egitim\cikti\deney9_gm_multimodal_v7

# 5. Deney 10-14 (3.0T dis test, N=2215/2519 tam kohort, XAI ve K4 AT(N))
.\torchVenv\Scripts\python.exe -u adni_egitim\deneyler\deney10_3t_dis_test\dis_test_3t.py
.\torchVenv\Scripts\python.exe -u adni_egitim\deneyler\deney11_tam_veri_15t_3t\egit_v9_tam_yalniz_mr.py
.\torchVenv\Scripts\python.exe -u adni_egitim\deneyler\deney12_xai_nicel_dogrulama\xai_nicel_dogrula.py
.\torchVenv\Scripts\python.exe -u adni_egitim\deneyler\deney14_tam_kohort_ve_teknofest\egit_hibrit_catboost_k4.py
```
