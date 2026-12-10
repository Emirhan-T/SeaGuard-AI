# Koyu/oluklu şamandıralar ve örnekleme v2

Bu belge örnekleme düzeltmesinin tarihsel hazırlık kaydıdır. O aşamada
eğitim yapılmadı; sonrasında V2 ve V3 ile ayrı ayrı 3 ek epoch tamamlandı.
Orijinal model ve doğrulama ayrımı korunur. [Güncel sonuçlar](BUOY_FINETUNE_RESULTS.md).

## Mevcut verideki adaylar

LaRS'ta buoy/float/other sınıflarının crowd olmayan, en az 8 piksel kısa
kenarlı, uygun en-boy oranlı nesneleri renk/boyut filtresiyle tarandı.
335 koyu adayın yedi özet sayfası ve 19 büyütülmüş kırpması incelendi.
Bu tarama koyu görünümü filtreler; otomatik oluklu gövde tanıyıcısı değildir.
Parlak veya çok küçük nesneleri kaçırabilir. Bulanık küçük görüntüyü büyütmek
orada olmayan ayrıntıyı ortaya çıkarmaz.

| Kaynak | Bulgu | Ayrım durumu |
|---|---|---|
| LaRS `inhouse_seq_378_00104.jpg`, `...00152.jpg` | 4 koyu kauçuk gövde adayı; kısa kenarlar 22–31 piksel, oluklar net değil | Train tarafında mevcut; iki kare aynı çekim ailesinden |
| LaRS `yt073_09_00029.jpg` | Koyu, uzun fender benzeri nesne; kenardan kısmen kesilmiş, oluklar belirsiz | Ortak val kaynağı nedeniyle eğitim dışında kalır |
| LaRS `inhouse_seq_273_00049.jpg`, `...00203.jpg` | Koyu gövdeli, farklı biçimli örnekler | Yalnızca val; train'e taşınmadı |
| MODD2 `kope71-01-00017650-00017825`, sol kareler 17750, 17800, 17825 | Görsel olarak doğrulanmış koyu/oluklu şamandıra | Sonradan manuel maskelerle V2/V3 train listesine eklendi |

MODD2 adayları aynı çekimden üç yakındaki karedir; bağımsız üç sahne değil.
Farklı kayıt öneki, farklı gün veya fiziksel nesne olduğunu kanıtlamaz.
`kope81` çekim ailesinin tamamı, değerlendirme videosu ve komşu kareleriyle
birlikte eğitim dışında korunur. MODD2 etiket paketi dense semantic gövde
maskesi sağlamaz; adaylar için kontrollü maske gerekir. MODD2'den eğitim verisi
seçilirse tüm MODD2'nin dokunulmamış bağımsız test olduğu iddia edilemez.

Kaynaklar, hash'ler, görüntüler ve aday durumları yerel raporda:
`runs/data_audit/dark_buoys_01/report.html` ve `reviewed_candidates.json`.
Aday taraması otomatik eğitim üyeliği oluşturmaz. Üç net kope71 karesi
sonradan elle maskelenerek V2/V3 paketine açıkça eklendi.

## Örnekleme düzeltmesi

`source_group` yalnızca sızıntı koruması ve raporlama için aynı şekilde
korunur. Yeni `parent_image` modunda kırpma seçimi önce kaynak görüntüler,
sonra aynı görüntünün kırpmaları arasında eşit yapılır. Bir görüntüden daha
çok kırpma çıkması o görüntünün toplam payını artırmaz.

| Reçete | Tam kare / kırpma | MaSTr'ın **kırpmalar içindeki** beklenen payı |
|---|---|---:|
| Önceki `_02` deneyi: kaba aileye eşit ağırlık | %50 / %50 | %1,96 |
| Yalnızca örnekleme birimi düzeltmesi | %50 / %50 | %69,90 |
| Yeni varsayılan deney önerisi | %75 / %25 | %69,90 |

326 kırpma 289 kaynak görüntüden gelir; 202 kaynak görüntü MaSTr ailesindedir.
Yeni varsayılanda MaSTr kırpmalarının **tüm eğitim çekimlerindeki** payı
%17,47'dir; bu sayı tam kare MaSTr görüntülerinin payını içermez. Yalnızca
birim düzeltmesiyle kırpma oranı değişikliğinin etkileri ayrı denenebilir.

Görüntü başına dengeleme gerçek çekim/nesne çeşitliliğini garanti etmez;
yakın kareler ve tekrar eden fiziksel şamandıralar hâlâ bulunabilir.
Matematiksel örnekleme sorunu giderildi; model doğruluğunun arttığı henüz
gösterilmedi. Varsayılan %75/%25 V2 deneyinde uygulandı; V3 ayrıca sabit zor örnek
kotaları kullanır. Bu dört karede orijinalden tutarlı iyileşme gösterilmedi.

## Komutlar ve korumalar

Yeni seçenekler:

- `--crop-probability 0.25`: beklenen kırpma oranı, kalan pay tam görüntüdür.
- `--crop-sampling parent_image`: varsayılan yeni örnekleme birimi.
- `--crop-probability 0.5 --crop-sampling legacy_source_group`: eski deneyi
  tekrar üretmek için korunmuş seçenekler; yeni deney için önerilmez.

Eski `datasets/buoy_finetune_v1/sampling_recipe.json` tarihsel reçetedir ve
değiştirilmedi. Eğitim kodu bu dosyayı otomatik uygulamaz; gerçek seçimleri
CLI seçeneklerinden alır ve config'e analitik olasılıklarıyla yazar.
Hazırlama scripti ileride yeni paket üretildiğinde yeni reçeteyi yazacak.

Gerçek veri paketiyle yalnızca `--dry-run` çalıştırıldı:
`runs/segmentation/sampling_v2_preflight_01/dry_run.json`.
Optimizer oluşturulmadı; 0 optimizer adımı. 2.778 örnekleme çekiminde 2.116
tam kare / 662 kırpma görüldü. Yerine koymalı rastgele seçim tam %75/%25
olmak zorunda değildir; bu bir eğitim epoch'u değil, sadece indeks listesidir.

38 test geçti. Kaba kaynak gruplarını birleştirmenin yeni modda ağırlıkları
değiştirmediği, aynı görüntünün çoklu kırpmalarının tek payı paylaştığı,
eski reçetenin tekrar üretilebildiği ve sızıntı korumalarının sürdüğü doğrulandı.

Sonraki iş aday kayıtlarının eğitim/doğrulama rollerini kesinleştirmek ve
net oluklu gövdelerde semantic maskeleri hazırlamaktı. Bu hazırlık tamamlandı:
[Maskeler ve sabit veri ayrımı](DARK_BUOY_MASKS_SPLIT.md). Sonrasında V2
eğitimi, etiket okuma kontrolü, V3 hazırlığı ve V3 eğitimi tamamlandı.
Bu bölümdeki 38 test tarihsel hazırlık sonucudur; son toplam 40 testtir.
