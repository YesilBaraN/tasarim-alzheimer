# Deney 10 — Ablasyon ve denetim paketi

Deney 5–9'un sonuçlarını **yeniden ağ eğitmeden** sınayan beş betik. Amaç, "şu makaleden şunu aldık,
kazancı şu oldu" cümlelerini kanıta bağlamak ve başlık sayılarındaki iyimserliği gidermek.

GPU gerekmez. Çıktıların hiçbiri denek kimliği içermez (ADNI DUA). Hiçbir betik var olan dosyanın
üzerine yazmaz; hedef dosya varsa hata verip durur.

## Betikler

| Adım | Betik | Kapattığı soru | Gereken | Burada sınandı mı |
| --- | --- | --- | --- | --- |
| 1 | `cv_ile_sec.py` | Başlık sonucu test yerine çapraz doğrulamayla seçilince ne oluyor? | Yalnız depodaki CSV'ler | Evet, gerçek tablolarla çalıştırıldı (`cikti/deney10_ablasyon_denetim/BASLIK_SECIMI.md`) |
| 2 | `harman_duzelt.py` | Deney 6 harman satırlarının hizasız hesabı sonucu ne kadar değiştiriyor? | Deney 6 `kayitlar/*.npz` + bölme CSV'si; numpy | Sentetik veriyle (`--kendini_sina`) |
| 3 | `kovaryat_ablasyon.py` | Kovaryat düzeltmesi, SVM ve 36 bölge özelliği ayrı ayrı ne kazandırıyor? | T1 ve GM önbellekleri; projenin tam ortamı (betik Deney 8 modülünü içe aktarır: torch, sklearn, lightgbm) | Hayır — yalnız derlendi; ilk iş `--duman_testi` |
| 4 | `katman_ablasyon.py` | "Yalnız MRI" katmanındaki yaş/cinsiyetin payı ne? Üç sınıfta K2 döngüsel mi? | Deney 5 ve 6 `kayitlar/*.npz`, klinik CSV; projenin tam ortamı (betik Deney 7 modülünü içe aktarır: torch, catboost, lightgbm) | Hayır — yalnız derlendi; ilk iş `--duman_testi` |
| 5 | `esli_test.py` | Ölçülen farklar gürültüden ayırt edilebiliyor mu (DeLong + bootstrap)? | Adım 3–4'ün `tahminler_*.npz` çıktıları; numpy | Sentetik veriyle (`--kendini_sina`) |

## Çalıştırma sırası (kendi bilgisayarınızda, depo kökünden)

`<T1>` = `cache_714_mni_v4`, `<GM>` = `cache_714_gm_v6` klasörünüz. Deney 7 ve 8 betiklerindeki
varsayılan yollar tek bir bilgisayara ait olduğu için yolları açıkça verin.

```powershell
# 1) Başlık seçimi (veri gerekmez)
python adni_egitim\deneyler\deney10_ablasyon_denetim\cv_ile_sec.py

# 2) Harman düzeltmesi
python adni_egitim\deneyler\deney10_ablasyon_denetim\harman_duzelt.py --kendini_sina
python adni_egitim\deneyler\deney10_ablasyon_denetim\harman_duzelt.py --bolme <T1>\bolme_smci_pmci_5kat.csv --md adni_egitim\cikti\deney10_ablasyon_denetim\HARMAN_DUZELTME.md

# 3) Kovaryat ablasyonu (yalnız işlemci)
python adni_egitim\deneyler\deney10_ablasyon_denetim\kovaryat_ablasyon.py --duman_testi
python adni_egitim\deneyler\deney10_ablasyon_denetim\kovaryat_ablasyon.py --t1_cache <T1> --gm_cache <GM>

# 4) Katman ablasyonu
python adni_egitim\deneyler\deney10_ablasyon_denetim\katman_ablasyon.py --duman_testi
python adni_egitim\deneyler\deney10_ablasyon_denetim\katman_ablasyon.py --veri_kok <T1>

# 5) Eşli anlamlılık testleri
python adni_egitim\deneyler\deney10_ablasyon_denetim\esli_test.py --kendini_sina
python adni_egitim\deneyler\deney10_ablasyon_denetim\esli_test.py --hazir kovaryat --md adni_egitim\cikti\deney10_ablasyon_denetim\ESLI_TEST_KOVARYAT.md
python adni_egitim\deneyler\deney10_ablasyon_denetim\esli_test.py --hazir katman --md adni_egitim\cikti\deney10_ablasyon_denetim\ESLI_TEST_KATMAN.md
python adni_egitim\deneyler\deney10_ablasyon_denetim\esli_test.py --hazir deney6 --bolme <T1>\bolme_smci_pmci_5kat.csv --md adni_egitim\cikti\deney10_ablasyon_denetim\ESLI_TEST_DENEY6.md
```

## Sonuçlar nasıl okunur

- **Yeniden üretim denetimi önce gelir.** Adım 3 ve 4, Deney 7 ve 8 ile aynı adı taşıyan kolları da
  koşar ve depodaki tablolarla karşılaştırır. Raporda `TUTMUYOR` görürseniz ablasyon farklarını
  kullanmayın; önce nedenini bulun (farklı önbellek, farklı kütüphane sürümü, farklı tohum).
- **Fark tek başına kazanç değildir.** Bir farkı rapora "kazanç" diye yazmadan önce Adım 5'teki
  güven aralığına bakın: aralık sıfırı içeriyorsa fark gürültüden ayırt edilemiyor demektir.
- **Test kümesi karar vermez.** sMCI/pMCI testi 40 denek; tek bir AUC'nin belirsizliği ±0,17.
  Karşılaştırmalar çapraz doğrulama tahminleri üzerinden yapılır.
- **Kovaryat kapalı kolu** ham hacmi değil, sağlıklı kontrol ortalaması çıkarılmış hacmi kullanır.
  Böylece yalnız yaş, cinsiyet, kafa içi hacim vekili ve üretici düzeltmesinin etkisi ölçülür.

## Mevcut betiklerde yapılan değişiklikler

| Dosya | Değişiklik |
| --- | --- |
| `deney6_.../egit_v5_longitudinal.py` | Zero-shot ve transfer tahminleri toplanmadan önce denek kimliğiyle hizalanıyor; hizalama bir `assert` ile denetleniyor. Önceki sürümde harman satırlarının OOF metriği ve eşiği hizasız dizilerden hesaplanıyordu. |
| `deney8_.../egit_v7_gm_kovaryat.py` | `_kat_kovaryat_hazirla` fonksiyonuna `kovaryat=True` parametresi (ablasyon anahtarı). Varsayılan davranış aynı. |
| `deney5` – `deney9` eğitim betikleri | Rapor ve indekse yazılan "en iyi" satır artık test metriğine göre değil OOF metriğine göre seçiliyor (PROTOKOL K2). |

Bu değişiklikler önceki çıktıları değiştirmez; yalnız betikler yeniden koşulduğunda etkili olur.

## Bilinen sınırlar

- Kovaryat ablasyonu Wen 2020'nin SVM'ini birebir vermez: Wen modüle edilmiş gri madde haritası
  kullanır, PCA uygulamaz ve C değerini iç içe çapraz doğrulamayla seçer.
- Tablo modellerinde (Deney 7 ve bu paketin 4. adımı) LightGBM ve CatBoost erken durdurmayı OOF tahmininin
  üretildiği katta yapar; bu yüzden mutlak OOF değerleri iyimserdir. Kollar aynı yanlılığı paylaştığı için
  kollar arası farklar karşılaştırılabilir.
- Güven aralıkları tek bölme ve tek tohum içindir; farklı tohumlar arası değişkenliği içermez.
- Deney 1–5'in sonuç dosyaları depoda olmadığı için bu paket Nyúl, afin kayıt, FiLM ve sıralı kayıp
  bileşenlerinin katkısını ölçmez; onlar için ağın yeniden eğitilmesi gerekir.
