# Şamandıra ek eğitim veri paketi v1

Paket: `datasets/buoy_finetune_v1/`. Bu belge V1 hazırlığının tarihsel
kaydıdır. V1 ile 10 ek epoch, sonraki V2 ve V3 ile ayrı ayrı 3 ek epoch
tamamlandı. Orijinal `best.pt`, LaRS görüntüleri ve etiketleri korunur.
[Güncel sonuç ve sonraki adımlar](BUOY_FINETUNE_RESULTS.md).

| Görünüm | Eğitim | Doğrulama |
|---|---:|---:|
| Tam görüntü | 2.452 | 198 |
| Şamandıraya odaklanan kırpma | 326 | 27 |
| Tam görüntülerde crowd olmayan şamandıra instance'ı | 1.491 | 125 |

Kırpmalar tam görüntülerle ilişkili görünümlerdir; yeni bağımsız çekimler
değildir. Özellikle doğrulama tam kare ve kırpma sonuçları ayrı raporlanmalı.
Tam doğrulama kümesi küçük nesneler dahil bütün etiketleri korur; 27 kırpma
yalnızca en az 16 piksel kısa kenarlı, crowd olmayan şamandıralara odaklanır.

## Ayrım ve seçim

- Resmî LaRS train/val üyelikleri korundu; val'den train'e veri taşınmadı.
- YouTube video numarası aynı olan farklı çekim parçaları tek grup sayıldı.
  MaSTr ailesi tek grup; diğer kaynaklarda son kare numarası çıkarılmış
  dosya öneki kullanıldı. Bu muhafazakâr bir sezgiseldir; doğrulanmış çekim
  kimliği veya tam bağımsızlık kanıtı değildir.
- Her iki tarafta görülen 16 kaynak grubu nedeniyle 153 train karesi yalnızca
  yeni paketin eğitim listesinden çıkarıldı. Orijinaller silinmedi.
- Kırpma: orijinalde kısa kenar >=16 piksel; görüntü başına alana göre en
  büyük üç crowd olmayan şamandıra. En uzun kutu kenarının dört katı bağlam
  (en az 64 piksel) kullanılır; görüntü sınırında kesilir, hedef gövde korunur.
- Kırpmalar yeniden boyutlandırılmadan PNG kaydedilir. Görüntü ve semantic
  maske aynı koordinatlarla kırpılır. Etiketler değiştirilmez: 0 engel,
  1 su, 2 gökyüzü, 255 ignore. Yakın kırpma yeni ayrıntı üretmez.
- MODD2 videoları ve elle işaretlediğimiz dört tanı karesi eğitime veya bu
  doğrulama paketine alınmadı.

## Kontroller

- Kullanılan orijinal görüntü, maske ve hedef panoptik etiketlerin SHA256
  değerleri eğitim manifestiyle eşleşti.
- Tam görüntülerde boyutlar ve maske ID'leri kontrol edildi.
- 353 kırpmanın tamamı tekrar yüklendi; görüntü/maske boyutları ve dosya
  hash'leri kontrol edildi. Mevcut letterbox ön işlemiyle 512×896 girişe
  dönüştürülünce engel pikselleri ve geçerli etiketler korundu.
- Train/val arasında eş kaynak grubu ve birebir aynı örnek görüntüsü yok.
- Hedef instance'ın tamamının kırpma içinde kaldığı kontrol edildi.
- Her kümeden boyut aralığına yayılmış 24 kırpmanın görüntü/etiket özetleri
  görsel olarak incelendi. Bu, tüm etiketlerin uzman onayından geçtiği anlamına gelmez.
- Mevcut çıktı klasörünün üzerine yazma girişimi reddedildi.

## Dosyalar ve kullanım

- `train_manifest.json`, `val_manifest.json`: proje köküne göre göreli kaynak
  yolları, kaynak grubu, hash ve kırpma koordinatları; bütün şamandıra hedefleri.
- `train/images`, `train/masks`, `val/images`, `val/masks`: yalnızca yeni kırpmalar.
- `preparation_report.json`: sayılar, dışlanan dosyalar, sınırlamalar ve kontroller.
- `train_preview.jpg`, `val_preview.jpg`: orijinal/etiket çiftleri.
- `sampling_recipe.json`: pakete ait tarihsel örnekleme kaydı.
  V1 paketindeki tarihsel %50/%50 kaba kaynak grubu reçetesi `_02` koşusunda
  kullanıldı. Paket dosyası korunur; güncel kodun varsayılanı %75/%25 ve
  kaynak görüntü bazlı örneklemedir. [Örnekleme v2](DARK_BUOYS_SAMPLING.md).

Üretim komutu (mevcut çıktı korunur; tekrar için yeni klasör seçin):

```powershell
.\.venv\Scripts\python.exe scripts/prepare_buoy_finetune.py --output datasets/buoy_finetune_v1_repeat
```

Bu manifestler `scripts/finetune_segmentation.py` tarafından okunur.
Komutun güncel varsayılanı %75 tam kare / %25 kırpmadır; kırpmalar kaynak
görüntüye göre dengelenir. `best.pt` ağırlıklarından yeni optimizer ile devam eder.
Sıfırdan eğitim komutu korunur. V1, V2 ve V3 deneyleri tamamlandı;
son V3 modeli orijinalden tutarlı biçimde daha iyi değildir. Ayrıntılar: [Ek eğitim kullanımı](FINETUNE.md).

## Sınırlar

Bu sürüm mevcut LaRS verisini kullanır; yeni koyu/oluklu şamandıra çekimleri
eklemez. Böyle örneklerin daha sonra doğru maskelerle eklenmesi ayrı iştir.
Doğrulama kümesi başlangıç modelinin seçiminde zaten kullanılmıştır; yepyeni
bağımsız bir test kümesi değildir. Kaynak videoların örtüşmesini dosya
isimleri dışında doğrulamak ek inceleme gerektirir.
