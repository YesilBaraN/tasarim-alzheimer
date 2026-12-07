# ADNI 3B T1 sMRI Eğitim ve Değerlendirme Hattı (`adni_egitim`)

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
# 1. Kafa içi ön işleme + QC görseli
.\torchVenv\Scripts\python.exe adni_egitim\dicom_onisle.py

# 2. Bölme üretimi
.\torchVenv\Scripts\python.exe adni_egitim\bolme_ve_veri.py

# 3. GPU duman testi
.\torchVenv\Scripts\python.exe adni_egitim\duman_testi.py

# 4. İkili (AD vs CN) ve 3 sınıflı (CN / MCI / AD) canlı epoch loglamalı eğitim
.\torchVenv\Scripts\python.exe -u adni_egitim\egit_ve_degerlendir.py --gorev ikili --epoch 45 --sabir 12
.\torchVenv\Scripts\python.exe -u adni_egitim\egit_ve_degerlendir.py --gorev uc --epoch 45 --sabir 12
```
