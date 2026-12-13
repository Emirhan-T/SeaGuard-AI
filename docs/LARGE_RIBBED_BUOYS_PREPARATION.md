# Büyük koyu/oluklu şamandıra hazırlığı — 13 Aralık 2026

Bu çalışma veri keşfi ve etiketleme hazırlığıdır. Eğitim, commit veya push
yapılmadı. Orijinal model, V1/V2/V3 paketleri ve doğrulama manifestleri korunur.
Yeni eğitime hazır bir V4 paketi henüz yoktur.

**Sonraki hazırlık tamamlandı:** Sekiz maskenin çizimi ve 5 train / 3 ayrı
geliştirme doğrulaması ayrımı artık hazırdır. Aşağıdaki keşif/kuyruk bölümleri
ilk hazırlık kaydıdır. [Güncel maskeler ve sabit roller](LARGE_BUOY_MASKS_SPLIT.md).

## Önceki kontrolün sonucu

V3 koşusunun doğrulama puanı en yüksek modeli olan 2. ek epoch `best.pt`
orijinalle aynı dört taslak gövde maskesinde karşılaştırıldı:

| Kare | Orijinal kaçırılan gövde | V3 best kaçırılan gövde |
|---|---:|---:|
| 100 | %5,68 | %9,08 |
| 120 | %24,73 | %13,70 |
| 140 | %52,09 | %60,21 |
| 160 | %14,88 | %42,49 |

Yalnızca bir kare iyileşti. En iyi genel doğrulama modeli de hedef gövde
kapsamasında tutarlı kazanç sağlamadı; orijinal model referans kalır.
Yerel çıktı: `runs/experiments/buoy_finetune_v3_best_comparison_01/`.

## Mevcut kaynakların yeniden incelenmesi

LaRS'ta eğitime izin verilen train tarafının buoy/float/other kategorilerinden
crowd olmayan, doğal kısa kenarı en az 40 ve uzun kenarı en az 80 piksel
**86 nesne** dört görsel sayfada incelendi. Parlaklık filtresiyle aday
atılmadı. Bu taramada büyük koyu ve oluklu hedef görünümü doğrulanmadı;
bu sonuç tüm LaRS'ta böyle nesne olmadığı iddiası değildir.

MODD2 genel görselleri tekrar incelendi. Önceden etiketlenen kope71
şamandırasının komşu kareleri yeni bağımsız çeşitlilik olarak sayılmadı.
`kope81` ailesi eğitim dışında kalır.

## Yeni kaynak: MODS keşif alt kümesi

Resmî kaynak: [MODS veri ve değerlendirme deposu](https://github.com/bborja/mods_evaluation).
Depodaki indirme bağlantısı: [mods.zip](https://data.lmi.link/datasets/mods.zip).
Kutu açıklamaları: [gt_data/mods.json](https://github.com/bborja/mods_evaluation/blob/master/gt_data/mods.json).

Arşiv HEAD isteğiyle **4.328.640.949 bayt** olarak doğrulandı. Tam arşiv
indirilmedi: ZIP indeksine ve seçili girdilere HTTP byte-range erişimi
kullanıldı; indirilen girdilerin CRC'si doğrulandı. Dosyalar
`Data/mods_discovery_01/` altında, mevcut veri paketlerinden ayrı tutulur.
Bu kaynak daha önce planlanan değerlendirme kaynaklarından biridir;
incelenen kayıtlar artık keşif/geliştirme verisidir. Eğitim için hangi
kayıtların kullanılacağı ve kalan bağımsız test ayrımı henüz kesinleştirilmedi.

MODS `other` kategorisi şamandıraya özgü değildir. Büyük kutu adayları
arasında direk, yüzer cisim ve farklı şamandıralar vardı; kutuları otomatik
gövde etiketi saymadık. İlk 9 aday ve genişletilmiş 27 sahne karesi görsel
olarak incelendi; dört tamamlayıcı görünüm daha indirildi.

## Hazırlanan etiketleme kuyruğu

`datasets/buoy_large_review_v1/` içinde `selection.json`,
`annotation_queue.csv` ve açıklama dosyası oluşturulur. Bu bir eğitim
manifesti değildir. Kuyrukta **8 görünüm / 3 dosya öneki ailesi / 4 sahne** vardır:

| Aile / sahne | Sol kareler | Görünüm ve sınır |
|---|---|---|
| kope103 / 28030–30100 | 28700, 29650 | Koyu oluklu dik ve yatay gövde; kısa kenarlar 51 ve 61 px, tamamlayıcı orta ölçek |
| kope104 / 22710–23880 | 23090 | Kahverengi/koyu oluklu gövde, 81×97 px kutu |
| stru02 / 108720–109150 | 108850, 109090, 109110, 109120 | Kahverengi, kirlenmiş/deniz canlısı kaplı oluklu gövde; 87×133–138×140 px kutular, yakın ve ilişkili kareler |
| stru02 / 99710–99970 | 99960 | Koyu oluklu gövde, 220×186 px görünür kutu; sağdan kesilmiş, yardımcı örnek |

Altı görünüm doğal kısa kenar ≥64 ve uzun kenar ≥96 koşulunu sağlar;
bunlardan biri kenardan kesilmiştir. Beş tam büyük görünümün çoğu
kahverengi/aşınmış yüzeylidir. Daha fazla büyük **siyah** gövde ve daha çok
bağımsız çekim gereksinimi devam eder. Yakın kareler ve farklı kayıt
önekleri sekiz bağımsız nesne veya üç bağımsız saha kanıtı değildir.

## Ayrım ve etiket güvenliği

- Tüm seçili kaynaklar `quarantine_unassigned`; `training_inclusion: false`.
  Kayıt ailesini train/val arasında bölmeyin; komşu kareleri farklı taraflara koymayın.
- Kaynak SHA256 ve orijinal resmî kutu kaydedilir. LaRS'ın orijinal train/val
  görüntüleriyle exact-hash ve pHash yakınlık taraması yapılır. Sonuçlar
  `selection.json` içindedir. pHash yakınlığı inceleme işaretidir; uzak olması
  aynı çekim/nesne örtüşmesini dışlamaz. Resmî MODS–LaRS kaynak ilişkileri ayrıca
  incelenmeden yeni bağımsız veri iddiasında bulunmayın.
- Henüz **gövde maskesi yoktur**. Resmî kutular dikdörtgen maske olarak
  kullanılmaz. Görünür gövde `0`, incelenmiş yerel su `1`, belirsiz su çizgisi,
  yansıma sınırı, üst açıklık ve incelenmemiş alan `255` olacak şekilde elle
  hazırlanmalı; açık delikler ve su üzerindeki yansıma gövdeye eklenmemelidir.
- Büyük tam görünüm ile yardımcı orta ölçek/kesilmiş örnekleri ayrı raporlayın.
  Kaynak grupları ve maske kontrolleri tamamlanmadan eğitim listesine eklemeyin.

## Dosyalar ve sonraki iş

- Görsel inceleme: `runs/data_audit/large_ribbed_buoys_01/report.html` ve `selected_ribbed.jpg`.
- Kaynak indirme kayıtları: `Data/mods_discovery_01/discovery.json`, `expanded_discovery.json`, `extra_discovery.json`.
- `scripts/discover_large_buoys.py`: resmî arşivden ilk sınırlı keşif adaylarını indirir; model çalıştırmaz.
- `scripts/fetch_large_buoy_sources.py`: sabit sekiz maske karesini hash doğrulayarak yeniden indirir; tam arşivi almaz.
- `scripts/prepare_large_buoy_review.py`: yereldeki keşif dosyalarından sabit sekizli kuyruğu, tekrar işaretlerini ve görsel raporu üretir.

İlk tarama scripti tek başına genişletilmiş keşfin tüm dosyalarını yeniden
indirmez. Yeniden kurulum için seçim kaydındaki tam kaynak kare yolları ve
arşiv son ekleri de gerekir; mevcut kaynaklar yerelde korunmuştur.

Bu ilk keşif sonrasındaki kaynak rolü ve maske hazırlığı tamamlandı:
[Maskeler ve ayrım](LARGE_BUOY_MASKS_SPLIT.md). Paket mevcut V3'e eklenmedi;
eğitim örnekleme payı artırılmadı ve yeni eğitim komutu hazırlanmadı.

Sonraki farklı kayıt aramasında istenen aydınlık/yatay-oluklu gövde-su
karışmasıyla eşleşen yeni bir güçlü örnek bulunmadı. Bu sonuç ve sınırları
[ek arama notunda](BUOY_CONFUSION_SEARCH.md) kayıtlıdır.
