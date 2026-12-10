# Oluklu şamandıra maskeleri ve kesin veri ayrımı

Üç yeni MODD2 karesi için manuel semantic maskeler hazırlandı, orijinal
görüntülerle görsel olarak kontrol edildi ve eğitim paketi v2 oluşturuldu.
Hazırlıkta optimizer çalıştırılmadı; sonrasında kullanıcı V2 ile 3 ek epoch
eğitimi tamamladı. V2 last modelinde dört tanı karesinin yalnızca biri
iyileşti. Bu üç örnek sonraki V3 paketinde de korundu. Eski paketler ve
orijinal model korunur. [Güncel sonuçlar](BUOY_FINETUNE_RESULTS.md). Maskeler asistan tarafından elle çizilmiş ve
kontrol edilmiş taslaklardır; bağımsız uzman doğrulaması değildir.

## Sabit roller

| Veri | Rol |
|---|---|
| `kope71-01-00017650-00017825`, sol kareler 17750, 17800, 17825 | Üçü birlikte train; tek çekim ailesi |
| Filtrelenmiş LaRS train, mevcut `inhouse_seq_378` dahil | Önceki eğitim üyeliği korunur |
| LaRS val, `inhouse_seq_273` dahil | Resmî 198 tam kare + 27 odak kırpması; aynı manifest dosyası korunur |
| MODD2 `kope81` ailesinin tamamı | Train dışında; mevcut dört maskeli kare ayrı gövde tanı doğrulaması |
| Diğer MODD2 aileleri | Atanmadı; yeni pakete eklenmedi |

`kope71` çekiminin diğer kareleri otomatik olarak eğitime alınmadı. Üç
yakın kare train/val arasında bölünmedi. Politikayı makine tarafından
okunabilir biçimde `configs/dark_buoy_split.json` kaydeder.

Farklı dosya önekleri, farklı gün veya farklı fiziksel şamandıra olduğunu
kanıtlamaz. LaRS ile çekim/site örtüşmesi tamamen çözülmüş değildir.
`kope81` kareleri önceden çok kez incelenmiş geliştirme verisidir; yeni,
kör bağımsız test değildir. kope71 artık eğitimde kullanıldığından
tüm MODD2'nin dokunulmamış benchmark olduğu iddia edilemez.

## Maskeler

- `0`: net görünen fiziksel gövde.
- `1`: kontrol edilen yerel su alanı ve gövdeden açıkça ayrılmış yansıma.
- `255`: etiketlenmemiş görüntü, 1 piksel belirsiz siluet sınırı, bulanık
  üst açıklık ve belirsiz su çizgisi bandı. Kayıp hesabına girmez.

Tüm görüntüyü etiketlediğimiz varsayılmadı. Sadece incelenen yerel ROI ve
gövde etiketli, diğer alanlar ignore'dur. Kırmızı/beyaz gövde görselleri
kesin fiziksel siluetin her sınır pikselini kapsama iddiası taşımaz.

| Kaynak kare | Net gövde pikseli | Yerel su pikseli |
|---|---:|---:|
| 17750L | 1.132 | 5.390 |
| 17800L | 4.873 | 11.207 |
| 17825L | 13.245 | 25.298 |

Orijinal kaynaklar değişmedi. Maskeler, elle çizilen poligonlar ve kaynak
SHA256 kayıtları `datasets/dark_buoy_annotations_v1/` içindedir.
Görsel rapor: aynı klasörde `report.html`.

## Paket v2 ve kontrol

`datasets/buoy_finetune_v2/`:

- Train: **2.455 tam kare + 329 kırpma**. V1'in 2.452 + 326 örneğine yalnızca
  üç yeni ebeveyn görüntünün tam/yerel görünümleri eklendi.
- Val: **198 tam kare + 27 kırpma**. V1 val manifesti byte-byte aynıdır.
- `diagnostic_manifest.json`: yalnızca ayrı raporlanacak dört `kope81`
  gövde örneği; tam görüntü mIoU model seçimine karıştırılmamalı.
- `manual_buoy_targets`: yeni manuel hedeflerin kaynak ve anotasyon kayıtları.
- `sampling_recipe.json`: %75 tam / %25 kırpma, görüntü bazlı öneri ve
  gerçekleşmesi beklenen analitik seçim payları. V2 üç-epoch koşusunda uygulandı.

Yeni paket eski V1 kırpmalarına, orijinal `Data/` dosyalarına ve yeni
anotasyon klasörüne göreli referans verir. Başka bilgisayara aktarırken bu
bağımlılıklar birlikte taşınmalıdır; manifest dosyaları tek başına yeterli değildir.

Kontroller: yeni altı görünümde görüntü/maske uyumu ve 512×896 ön işleme;
doğru 0/1/255 değerleri; train–val–tanı arasında ayrık kaynak grupları ve
birebir görüntü hash'leri; kaynak ve mevcut son model SHA256 koruması.
Altı yeni görünümün tamamında salt ileri hesaplama ve kayıp sonluluk
kontrolü geçti; optimizer oluşturulmadı.

Yeni paketle `--dry-run` kontrolü:
`runs/segmentation/dark_buoy_v2_preflight_02/dry_run.json`; 0 optimizer adımı.
Anotasyon ileri kontrolü: `datasets/dark_buoy_annotations_v1/forward_checks.json`.

Yeniden üretim kodu `scripts/prepare_dark_buoy_annotations.py` içindedir;
mevcut paket/anotasyonların üzerine yazmayı reddeder. Üç kare yalnızca
**bir** yeni çekim ailesi ekler; genelleme sorununun çözüldüğü iddia edilmez.
