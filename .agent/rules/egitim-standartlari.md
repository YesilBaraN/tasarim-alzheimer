# ADNI Eğitim ve Deney Standartları (Proje Kuralları)

1. **Ayrı Deney Klasörü Politikası (Kod + Çıktı):**
   - Her yeni deney veya çalışma için hem **`adni_egitim/deneyler/deney<N>_<kisa_aciklama>/`** (ön işleme, etiketleme, eğitim, analiz betikleri) hem de **`adni_egitim/cikti/deney<N>_<kisa_aciklama>/`** (ağırlıklar, kayıtlar, grafikler, raporlar) şeklinde ayrı klasör açılır.
   - `adni_egitim/` köküne doğrudan yeni `.py` dosyası konulmaz; ortak çekirdek yardımcılar yalnızca **`adni_egitim/ortak/`** altında tutulur.
   - Mevcut dolu bir deney klasörünün üzerine `--uzerine_yaz` açıkça verilmeden yazmak yasaktır (`cikti_klasoru_dogrula`).
   - Her tamamlanan deney sonrasında `adni_egitim/cikti/DENEY_INDEKSI.md` dosyasına eski satırları silmeden yeni satır eklenir.

2. **Değişmez Epoch Loglama Kalıbı (`adni_egitim/ortak/ortak_log.py`):**
   - Tüm PyTorch eğitim döngüleri `adni_egitim.ortak.ortak_log` fonksiyonlarını (`kat_basligi_yaz`, `epoch_satiri_yaz`, `early_stop_yaz`, `kat_ozeti_yaz`) kullanır.
   - **Her epoch'ta** (hiçbir epoch atlanmadan, `ep % k == 0` filtresi olmadan) `flush=True` ile tek satırda şu sabit kalıp terminale yazılır:
     `[Ep 01/24] Train(L=... Acc=... F1=... AUC=...) | Val(L=... Acc=... F1=... BAcc=... AUC=...) | Test(L=... Acc=... F1=... BAcc=... AUC=...) | Gap=+0.000 *EN IYI* (4.2s)`
   - Test kümesi olmayan fazlarda `Test(-)` yazılır. Model seçimi ve early stopping her zaman yalnızca `Val` üzerinde yapılır.

3. **ADNI DUA Güvenliği:**
   - Hasta kimliği veya klinik veri içeren dosyalar (`veri/ADNIMERGE2/`, `veri/DXSUM*.csv`, `veri/DATADIC*.csv`, tam bölme CSV'leri) asla git deposuna eklenmez; yalnızca depo dışındaki `ADNI_Dataset/` önbellek dizininde tutulur.
