# Şamandıra eğitim verisi incelemesi

Bu belge ilk eğitim verisi incelemesinin tarihsel kaydıdır. Sonraki V2/V3
deneyleri ve güncel karar için [sonuç belgesine](BUOY_FINETUNE_RESULTS.md) bakın.

LaRS v1.0.0 görüntü ve etiketleri indirildi. Eğitim manifestindeki 9.620
dosyanın SHA256 eşleşmesi doğrulandı. Model veya eğitim kodu değiştirilmedi.

| Kontrol | Eğitim | Doğrulama |
|---|---:|---:|
| Şamandıra instance sayısı | 1.568 | 125 |
| Şamandıra içeren görüntü | 734 | 48 |
| Girişte kısa kenarı <8 piksel | 1.230 (%78,44) | 104 (%83,2) |
| Girişte kısa kenarı <16 piksel | 1.417 (%90,37) | 113 (%90,4) |
| Şamandıra instance piksellerinin semantic karşılığı | %100 engel | %100 engel |

Boyutlar checkpoint'in 512×896 girişine, mevcut en-boy oranı koruyan
ön işleme ile indirgeme üzerinden hesaplandı. Crowd instance'lar bu genel
envantere dahildir; tahmin örneklerine alınmadılar.

## Bulgular

- Instance/semantic eşlemesinde suya dönüşen şamandıra pikseli yok.
  Bu sonuç insan çiziminin doğru silueti izlediğini kanıtlamaz; bazı açık
  kafesli örneklerde kaba dolgu sınırları görsel olarak fark edildi.
- Eğitim şamandıralarının toplamı 1.259.630 piksel. Bu, tüm engel
  piksellerinin yaklaşık %0,182'si. Engel ağırlığı tüm engelleri birlikte
  etkiliyor; şamandıralara özgü ayrı örnekleme/ağırlık yok.
- Kısa kenarı orijinalde en az 64 piksel olan, crowd olmayan 46 eğitim
  örneğinin tamamı görsel olarak incelendi. Benzer kafesli yeşil şamandıralar
  ve sarı/turuncu formlar baskın. Bu büyük örnekler arasında videodaki koyu,
  oluklu gövdeyle aynı görünüm saptanmadı. Küçük örneklerin tamamı görsel
  olarak sınıflandırılmadı; veri setinde hiç böyle şamandıra olmadığı sonucu çıkmaz.
- Büyük ve alan sırasından yayılmış, crowd olmayan 23 eğitim ve 22 doğrulama
  instance'ında mevcut model çalıştırıldı. Büyük, alışık olduğu eğitim
  örneklerinin çoğunda gövde kapsaması yüksek; bazı küçük nesneler tamamen
  kaçırılıyor. Örnekler rastgele bir benchmark değildir.

## Sonuç

Etiket ID hatası lehine kanıt yok. Daha güçlü adaylar, hedef görünümün büyük
eğitim örnekleri arasındaki zayıf temsili, küçük nesne ağırlıklı dağılım ve
şamandıraların toplam kayıptaki düşük piksel payı. Yakın çekimdeki gövde
hatasının bunlardan hangisiyle oluştuğu kontrollü deney olmadan kesinleşmez.

Bu incelemeden sonra dört karede taslak gövde maskeleriyle ölçüm,
üç kope71 örneğinin maskelenmesi ve V2/V3 ek eğitimleri tamamlandı.
Orijinal modele karşı tutarlı gövde iyileşmesi sağlanmadı. Yeni büyük
koyu/oluklu kaynakların ve ayrı test sahnelerinin hazırlanması hâlâ gereklidir. Kullanılan demo kareleri
eğitime alınırsa aynı karelerde bağımsız başarı iddiasında bulunulmamalı.

Ayrıntılı rapor ve karşılaştırmalı görseller:
`runs/segmentation/buoy_training_audit_01/report.html`.
Sayısal bulgular: aynı klasörde `audit.json`.
Veri ve üretilen görseller Git tarafından dışlanır.
