# ADNI indirme ve hazırlama adımları

Onayı olan her ekip üyesi **kendi hesabıyla, kendi kopyasını** indirir.

## 0. Kurallar (ADNI veri kullanım sözleşmesi)
- ADNI görüntüsü, ADNIMERGE satırı, katılımcı kimliği ya da bunları gösteren ekran görüntüsü **hiçbir yapay zekâ
  aracına** verilmez. Komutları ayrı bir PowerShell penceresinde çalıştırın.
- Kişi düzeyinde hiçbir dosya GitHub'a girmez (bölme haritası dahil). `.gitignore` bunu dışlar, `git add -f` kullanmayın.
- Birbirinize dosya göndermeyin.
- Veri depo klasörünün **dışında** durur.
- Kaggle/Colab gibi bir platforma yüklemeden önce sözleşmenin hesaplama kaynağı maddesini okuyun.

## 1. Görüntüler (IDA)
**Önce disk yeri açın.** 1.5T için zip, açılmış hali ve işlenmiş dosyalar birlikte kabaca 40 GB isteyebilir
(tahmin; gerçek boyutu IDA indirme ekranında görürsünüz). İşlenmiş dosyalar hacim başına yaklaşık 4 MB tutar.

1. https://ida.loni.usc.edu/login.jsp?project=ADNI adresinden giriş yap.
2. **Download → Image Collections**
3. Soldan **Other Shared Collections → ADNI**
4. Koleksiyon: **ADNI1: Screening 1.5T** (3T için **ADNI1: Baseline 3T**, önce aşağıdaki uyarıyı oku)
5. Hepsini seç, biçim sorulursa **NIfTI**, indir.
6. Zip'leri `Desktop\veri\adni_15t\ham` içine aç (alt klasörler kalabilir).

Menü adları sitede farklı görünebilir. Kaynak:
https://adni.loni.usc.edu/data-samples/adni-data/neuroimaging/mri/mri-image-data-sets

## 2. Klinik tablo
**Download → Study Data** sayfasında **ADNIMERGE** dosyasını bul, `Desktop\veri\ADNIMERGE.csv` olarak kaydet.

## 3. Komutlar (depo klasöründe)
```text
cd "$HOME\Desktop\tasarim-alzheimer"
```
Ön işleme (uzun sürer; yarıda kesilirse aynı komut kaldığı yerden devam eder):
```text
.venv\Scripts\python.exe onisleme\onisle.py --girdi "$HOME\Desktop\veri\adni_15t\ham" --cikti "$HOME\Desktop\veri\adni_15t\islenmis" --toplu --cihaz 0
```
Etiket:
```text
.venv\Scripts\python.exe uygulama\ortak\bolme.py etiket-adni --adnimerge "$HOME\Desktop\veri\ADNIMERGE.csv" --islenmis "$HOME\Desktop\veri\adni_15t\islenmis" --cikti veri\adni_15t_etiket.csv
```
Bölme (**3T dış testi yapılacaksa önce §4'ü oku**):
```text
.venv\Scripts\python.exe uygulama\ortak\bolme.py bol --etiket veri\adni_15t_etiket.csv --set adni_15t --cikti veri\bolme
```
Eğitim (kat 0):
```text
.venv\Scripts\python.exe karsilastirma\kos_oasis.py --veri "$HOME\Desktop\veri\adni_15t\islenmis" --set adni_15t --kat 0
```

## 4. 3T dış testi
**Önce başvuruyu güncelle** (My Account → Data Use → Update): gönderilen metinde yalnız ADNI1 1.5T yazıyor.

**Uyarı:** ADNI1'de 3T çekilen kişilerin 1.5T taraması da olduğu biliniyor. 3T'den "1.5T'de olanları" çıkarırsanız
test kümesi boşalabilir. İki yol var:

- **A (ADNI1 ile):** 3T kişilerini 1.5T **eğitiminden** çıkarın. Önce 3T etiketini üretin, sonra 1.5T etiketini
  `--haric veri\adni_3t_etiket.csv` ekleyerek yeniden üretip bölün.
- **B (yeni kişiler):** ADNIGO/2'nin 3T başlangıç taramalarını kullanın ve 3T etiketini
  `--haric veri\adni_15t_etiket.csv` ile üretin. Başvuru metnine ADNI2 de eklenmeli.

Her iki durumda 3T ayrı klasörde (`adni_3t`) ön işlenir. Dış test, model başına:
```text
.venv\Scripts\python.exe uygulama\ortak\dis_test.py --model baran_P01_korolev --tum_ckpt "baran_P01_korolev-resnet_adni_15t_ikili*" --dis_set adni_3t --etiket veri\adni_3t_etiket.csv --veri "$HOME\Desktop\veri\adni_3t\islenmis" --kaynak_etiket veri\adni_15t_etiket.csv
```
`--kaynak_etiket` her zaman verilsin: ortak kişi varsa test durur.
