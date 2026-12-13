# Sekiz MODS görünümü: manuel maskeler ve sabit kaynak ayrımı

13 Aralık 2026. Seçilen sekiz kaynak görüntü için elle çizilmiş kısmi
semantik maskeler hazırlandı ve sekiz görselin tamamı kontrol edildi.
Etiketler asistanın manuel taslaklarıdır; bağımsız uzman onayı değildir.
Eğitim, optimizer adımı, commit veya push yapılmadı.

## Sabit roller

| Kayıt ailesi | Kaynak kareler | Rol |
|---|---|---|
| MODS `stru02` | 108850, 109090, 109110, 109120 ve diğer sahneden 99960 | Train için hazırlanmış 5 görüntü; aynı aileden diğer kareler otomatik eklenmez |
| MODS `kope103` | 28700, 29650 | Ayrı geliştirme doğrulaması; ailenin tamamı bu ayrımda train dışında |
| MODS `kope104` | 23090 | kope103 ile aynı doğrulama tarafında; aile train dışında |
| MODD2 `kope81` | Önceki dört tanı karesi ve tüm aile | Önceki geliştirme tanısı; train dışında korunur |

Yakın dört stru02 karesi birbirinden bağımsız örnek sayılmaz; tüm stru02
aynı tarafta tutulur. Aynı Koper çevresinden kope103 ve kope104, yeni
train/val arasına dağıtılmadı. Makine tarafından okunabilen politika:
`configs/large_buoy_split_v1.json`.

Bu kaynak ayrımı, farklı çekim günleri/fiziksel nesneler veya önceki LaRS
eğitim kaynakları arasında bağımsızlık kanıtı değildir. Önceki 2.803 orijinal
LaRS train/val görüntüsüyle hash/pHash kontrolünde birebir veya belirlenen
eşik altında yakın görüntü tekrarı bulunmadı. Bu kontrol farklı karelerde
aynı nesnenin bulunmasını dışlamaz. Kaynaklar önceden görsel olarak
incelendiği için yeni kör test iddiası yapılmaz.

Yeni üç doğrulama görüntüsü, **ek kısmi-maske geliştirme doğrulaması** içindir.
Mevcut 198 tam LaRS val görüntüsüyle model seçimi veya tam görüntü mIoU'su
hesabına doğrudan karıştırılmamalıdır. Tam kare/kırpma da ilişkili
görünümlerdir; bağımsız altı doğrulama gözlemi gibi toplanmamalıdır.

## Etiketler ve kapsam

- `0`: görünür, net fiziksel gövdenin iç kısmı.
- `1`: elle kontrol edilen sınırlı yerel su alanları; tüm arka plan etiketli değildir.
- `255`: diğer görüntü alanları, 2 piksel belirsiz siluet sınırı (kesilmiş
  koyu örnekte 3 piksel), üst açıklıklar/karışan başka nesneler, bulanık
  su çizgisi ve yansımalar. Loss ve skor hesabından çıkarılır.

Su çizgisine yakın belirsiz deniz canlısı kaplı bantlar da dışarıda bırakıldı.
Kenarları dikdörtgen veya düz kesilmiş beyaz ölçüm maskeleri bu belirsiz
bölgelerin yok sayılmasından kaynaklanır; tam fiziksel siluet iddiası değildir.
Resmî kutular maske olarak doldurulmadı; model tahminleri kullanılmadı.
Sağdan kesilen 99960L örneğinde yalnızca görüntüdeki net gövde etiketlendi;
görüntü dışına taşan kısım tahmin edilmedi.

| Kaynak kare | Rol | Net gövde px | Kontrol edilen su px |
|---|---|---:|---:|
| kope103 / 28700 | val | 2.231 | 1.630 |
| kope103 / 29650 | val | 7.129 | 1.680 |
| kope104 / 23090 | val | 3.782 | 1.543 |
| stru02 / 108850 | train | 5.041 | 3.283 |
| stru02 / 109090 | train | 7.250 | 4.345 |
| stru02 / 109110 | train | 8.199 | 4.990 |
| stru02 / 109120 | train | 6.368 | 3.044 |
| stru02 / 99960 | train, kesilmiş | 18.398 | 10.359 |

Poligonlar, ROI başlangıçları, belirsizlik alanları ve kaynak SHA256
değerleri `configs/large_buoy_masks_v1.json` içindedir. Bunlar görsellerin
üzerinden elle belirlendi. Yeniden üretici `scripts/prepare_large_buoy_masks.py`
mevcut çıktı klasörünü korur; üzerine yazmayı reddeder.

## Yerel çıktı ve kontroller

Paket: `datasets/large_buoy_annotations_v1/`.

- `masks/`: sekiz tam boyutlu (1278×958) 0/1/255 kısmi etiket.
- `scoring_masks/`: yalnızca net gövde `0`, geri kalan `255` olan sekiz ölçüm maskesi.
- `outlines/`: elle izlenen yaklaşık görünür siluetler; ölçümde bunların tamamı kullanılmaz.
- `images/`, `crop_masks/`: sekiz karşılıklı ROI kırpması.
- `train_manifest.json`: 5 tam kare + 5 kırpma.
- `val_manifest.json`: 3 tam kare + 3 kırpma.
- `annotations.json`, `split_policy.json`, `preparation_report.json`: kaynaklar, roller, poligonlar, hash ve kontrol sonuçları.
- `report.html` ve `reviews/`: orijinal / renkli etiket / beyaz gövde çekirdeği karşılaştırması.

16 görünüm mevcut `ManifestSegmentation` ile okundu; tüm görüntü/maske
boyutları ve 0/1/255 etiketleri kontrol edildi. 512×896 ön işleme sonrasında
hem gövde hem su etiketleri korundu. Kırpmalar orijinal görüntü ve maskenin
aynı ROI'siyle birebir eşleşir. Yeni train–val arasında kayıt grubu ve
birebir görüntü hash'i çakışması yoktur; yeni train mevcut LaRS val ve
kope81 tanı manifestiyle de bu kontrollerden geçti. Bu, kaynakların tam
bağımsız olduğu anlamına gelmez.

Mevcut V3 train/val/tanı manifestleri ve orijinal/model dosyaları korunur.
Bu ayrı hazırlık paketi V3'e birleştirilmedi; yeni örnekleme planı veya
eğitim komutu oluşturulmadı. Train/val manifestleri maskeleri denetlemek
içindir; beş yakın görüntüyle tek başına eğitim başlatmak önerilmez.

Orijinal modelin bu maskelerle başlangıç ölçümü tamamlandı; sonuçlar
aşağıdadır. Yeni eğitim veya örnekleme kararı henüz verilmedi.

## Orijinal modelle başlangıç ölçümü — 13 Aralık 2026

1278×958 tam kaynak görüntüler checkpoint boyutuna (512×896) letterbox ile
alındı; çıktı tekrar doğal koordinatlara taşınıp argmax ile ölçüldü.
Kırpma üzerinde ayrı model çıkarımı yapılmadı; ölçüm yalnızca 0/1 maskeli
alanlarda. 255 alanları iki oranın pay ve paydasından çıkarıldı.

| Kaynak | Rol | Kaçırılan gövde % | Yerel suyun engel sayılması % |
|---|---|---:|---:|
| kope103 / 00028700L | geliştirme val | 11.83 | 0.00 |
| kope103 / 00029650L | geliştirme val | 1.40 | 35.18 |
| kope104 / 00023090L | geliştirme val | 0.08 | 0.00 |
| stru02 / 00099960L | train için hazırlanmış | 0.73 | 0.00 |
| stru02 / 00108850L | train için hazırlanmış | 0.00 | 0.37 |
| stru02 / 00109090L | train için hazırlanmış | 4.70 | 4.90 |
| stru02 / 00109110L | train için hazırlanmış | 5.23 | 0.18 |
| stru02 / 00109120L | train için hazırlanmış | 2.42 | 0.00 |

Piksel sayılarıyla ağırlıklandırılmış, ayrı rol özetleri:

| Küme | Gövde kaçırma % | Yerel su → engel % |
|---|---:|---:|
| train_prepared | 2.34 | 0.90 |
| development_val | 2.79 | 12.18 |

Bunlar görüntü başına eşit ağırlıklı ortalama değildir. JSON raporu her iki
özeti de verir. Korelasyonlu kareler ve büyük kesilmiş gövdenin piksel sayısı
bu özetleri etkiler; bağımsız başarı ölçümü olarak yorumlanmamalıdır.

Orijinal model bu seçili net gövde içlerinde çoğunlukla zaten iyi. En büyük
gövde hatası kope103/28700 karesinde (%11,83); yatay kope103/29650 karesinde
yerel su hatası %35,18. Oran yalnızca elle etiketlenmiş küçük su alanlarına
aittir; tüm deniz, tüm yansımalar veya olay bazında yanlış alarm oranı değildir.
Bu sekiz görünümün eğitime eklenmesinin eski dört karedeki sorunu çözeceği
gösterilmedi. Yeni eğitimden önce zor örnek kapsamı ve su/gövde dengesi
değerlendirilmeli; aynı kaynaklardan komşu kareler test diye ayrılmamalıdır.

Çıkarım/ölçüm kodu: `scripts/evaluate_large_buoy_masks.py`.
Yerel rapor: `runs/experiments/large_buoys_original_01/report.html`.
Piksel sayıları ve kimlikler: aynı klasörde `measurements.json` ve CSV.
Orijinal checkpoint ve sekiz görüntü/maskenin hash kontrolleri geçti;
eğitim, optimizer, commit veya push yoktur.

## Yeniden oluşturma için gerekenler

Ham görüntüler ve üretilen maskeler `Data/`, `datasets/` ve `runs/` Git
dışında kalır. Bunlar paylaşımda yer almaz. Yeni klonda önce LaRS v1.0.0
görüntü/etiketlerini ve önceki V3 manifestlerini ekipteki veri saklama
konumundan yerleştirin; sonra aşağıdaki sırayı izleyin:

```powershell
.\.venv\Scripts\python.exe scripts/fetch_large_buoy_sources.py
.\.venv\Scripts\python.exe scripts/prepare_large_buoy_review.py
.\.venv\Scripts\python.exe scripts/prepare_large_buoy_masks.py
.\.venv\Scripts\python.exe scripts/evaluate_large_buoy_masks.py --model runs/segmentation/lars_v1/best.pt --output runs/experiments/large_buoys_original_01 --device cuda
```

İlk betik yalnızca yapılandırmada sabitlenen sekiz MODS karesini resmî
`mods.zip` arşivinden HTTP byte-range ile alır; tam arşivi indirmez. Kaynak
SHA256 ve boyutlarını doğrular, var olan farklı dosyaların üzerine yazmaz.
Sonraki hazırlık adımları LaRS train/val görüntülerini ve
`datasets/buoy_finetune_v3/{train,val,diagnostic}_manifest.json` dosyalarını
yakınlık/ayrım kontrolü için ister. `best.pt` yalnızca son değerlendirme
komutu için gereklidir. Temiz klonda V3 manifestleri veya LaRS verisi yoksa
bu üretim adımları henüz çalıştırılamaz; paylaşım kapsamındaki dosyalar kaynak
kodu, kaynak kimlik/hash bilgileri ve manuel maske koordinatlarıdır.
