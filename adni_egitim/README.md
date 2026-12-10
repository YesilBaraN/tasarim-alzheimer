# ADNI 3B T1 sMRI Eğitim ve Değerlendirme Hattı (`adni_egitim`)

## Zorunlu Deney, Klasör ve Loglama Politikası
- Her yeni deney veya çalışma için hem **`adni_egitim/deneyler/deney<N>_<kisa_aciklama>/`** (ön işleme, etiketleme, eğitim, analiz betikleri) hem de **`adni_egitim/cikti/deney<N>_<kisa_aciklama>/`** (ağırlıklar, kayıtlar, grafikler, raporlar) şeklinde ayrı klasör açılır.
- Paylaşılan çekirdek yardımcılar yalnızca **`adni_egitim/ortak/`** altında tutulur; `adni_egitim/` köküne doğrudan yeni `.py` dosyası konulmaz.
- Mevcut bir deney klasörünün üzerine yazmak yasaktır (yeni eğitim betikleri dolu çıktı klasörünü gördüğünde `--uzerine_yaz` açıkça verilmedikçe hata vererek durur).
- Her deney klasörü kendi `deney_yapilandirma.json`, `kayitlar/`, `agirliklar/`, `grafikler/`, `karsilastirma_tablosu_*.csv` ve `SONUC_RAPORU_*.md` çıktılarını bağımsız şekilde barındırır.
- Her tamamlanan deney sonrasında `adni_egitim/cikti/DENEY_INDEKSI.md` dosyasına **eski satırları silmeden** yeni satır eklenir.
- **Standart Epoch Loglama Kalıbı (`adni_egitim/ortak/ortak_log.py`):** Tüm PyTorch eğitimlerinde hiçbir epoch atlanmadan her epoch sonunda `Train | Val | Test` tüm temel metrikler (`L`, `Acc`, `F1`/`BF1`, `BAcc`, `AUC`, `Gap`, `*EN IYI*`, süre) canlı (`flush=True`) basılır.

Bu modül, `veri/adni_15t_240_dengeli.csv` içinde seçilen 240 tekil ADNI 1.5T deneği (`CN=80, MCI=80, AD=80`) üzerinde doğrudan DICOM'dan başlayarak 7 farklı modeli sızıntısız 5-kat çapraz doğrulama ve %20 kilitli test ile eğitip karşılaştırmak için hazırlanmıştır.

## Kurulan Boru Hattı
1. **Kafa İçi Beyin Çıkarımı (`dicom_onisle.py`):**
   - `ImageOrientationPatient` + `ImagePositionPatient` ile kanonik `(Axial +S, Row +P, Col +L)` eksen hizalama.
   - En üst kafa kesitinden aşağıya `150 mm` keserek boyun/çene temizliği + `8.0 mm` fiziksel mesafe dönüşümüyle deri/yağ/kafatası soyma + `20 mm` B1 bias alanı düzeltmesi + Z-skor normalizasyonu → `(64, 128, 128)` `float16` `.npy`.
2. **Sızıntısız Bölme ve RAM Önbellekli Veri Artırma (`bolme_ve_veri.py`):**
   - İkili (`AD vs CN`: `160` denek) ve 3 sınıflı (`CN / MCI / AD`: `240` denek) görevlerde denek düzeyinde **%20 Kilitli Test** + **5 Katlı Tabakalı CV**.
3. **7 Model Mimarisi (`modeller.py`):**
   - `temel_3d_cnn` ve `ozel_3d_cnn` (`GroupNorm` + `SE3D` + `Dropout3d` + `LayerNorm`)
   - `convnext_tiny`, `efficientnet_b0`, `resnet50` (Tri-Planar Axial+Coronal+Sagittal 2.5D MIL)
   - `ozel_3d_cnn_lightgbm` ve `ozel_3d_cnn_catboost` (`112` anatomik bölge özelliği + `PCA(24)` derin öznitelik)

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
```
