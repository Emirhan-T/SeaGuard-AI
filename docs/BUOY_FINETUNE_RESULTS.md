# Şamandıra ek eğitimleri: güncel sonuçlar ve sonraki adımlar

Güncelleme: 10 Aralık 2026. Kullanıcı bir 10-epoch ve iki ayrı 3-epoch ek
eğitimi tamamladı. Her koşu orijinal `runs/segmentation/lars_v1/best.pt`
modelinden (epoch 37) başladı; yeni AdamW, batch 2, lr 0,0001, seed 42,
512×896 giriş kullanıldı. Koşular birbirinin devamı değildir. Bu belge
güncellemesinde eğitim, commit veya push yapılmadı.

## Güncel karar

Orijinal model referans/demo modeli olarak kalır. Son V3 `last.pt` modeli
iki tanı karesinde daha iyi, ikisinde daha kötüdür; tutarlı iyileşme elde
edilmedi. V3, V2'nin son modeline göre dört karede de daha iyidir; bu,
orijinal modelin aşıldığı veya bağımsız test başarısı anlamına gelmez.

## Tamamlanan deneyler

| Koşu | Veri / örnekleme | Ek epoch | Son tam kare val mIoU |
|---|---|---:|---:|
| Orijinal referans | İlk LaRS eğitimi, epoch 37 | — | %90,78 |
| `buoy_finetune_02` | V1; %50/%50, kaba kaynak grubu | 10 | %89,00 |
| `buoy_finetune_v2_3ep_01` | V2; üç manuel kope71 karesi; %75/%25, görüntü bazlı | 3 | %91,41 |
| `buoy_finetune_v3_3ep_01` | V3; 23 zor LaRS görüntüsü, %20 zor örnek kotası | 3 | %90,25 |

Tablo her koşunun **son epoch / last.pt** sonucunu gösterir. V3'ün en iyi
tam kare val puanı 2. ek epoch'ta %91,01 idi; çıktı `best.pt` bu epoch'u
tutar. Talep edilen karşılaştırma 3. epoch `last.pt` ile yapıldı; V3
`best.pt` için bu dört karelik karşılaştırma henüz yapılmadı. V2'nin en iyi
epoch'u 3; ilk 10-epoch deneyi başlangıcı geçemediği için çıktı `best.pt`
başlangıç modelini korur. Çıktı dosya adını modelin gerçekten iyileştiğinin
kanıtı olarak yorumlamayın.

## Aynı dört karede kaçırılan gövde alanı

Düşük daha iyidir. Aynı kaynak kareler, aynı mevcut taslak gövde maskeleri,
aynı giriş boyutu ve CUDA üzerinde çıkarım kullanıldı. Belirsiz kenar,
üst açıklık ve su çizgisi/yansıma dışlanır; son karede görünen gövde ölçülür.

| Kare / zaman | Orijinal | V1, 10 epoch last | V2, 3 epoch last | V3, 3 epoch last |
|---|---:|---:|---:|---:|
| 100 / 10 sn | %5,68 | %6,81 | %11,35 | %9,30 |
| 120 / 12 sn | %24,73 | %51,28 | %14,99 | %14,84 |
| 140 / 14 sn | %52,09 | %86,66 | %70,23 | %50,75 |
| 160 / 16 sn | %14,88 | %64,22 | %63,87 | %33,05 |

V3'te orijinale göre farklar sırasıyla +3,62 / −9,89 / −1,33 / +18,17
yüzde puanıdır. Özellikle son karede önemli gerileme devam eder.
Kaçırılan gövde alanı yanlış engel tahminlerini ölçmez. Alarmın açık kalması
da doğru gövde segmentasyonunu kanıtlamaz; tekne parçası ve kıyı etkileri vardır.

## Artılar

- Manifest/hash ve kaynak ayrımı kontrolleriyle tekrar edilebilir ek eğitim
  altyapısı hazır. Eski paketler ve orijinal ağırlık korundu.
- Üç kope71 görüntüsünün tam/kırpma görünümlerinde görüntü–maske eşleşmesi,
  0/1/255 değerleri, boyutlandırma, eşleşen dönüşümler ve ignore kaybı kontrol edildi;
  okuma hatası bulunmadı. Bu, çizimlerin uzman doğrulaması değildir.
- Eğitimde izin verilen 289 LaRS görüntüsünden 93 zor şamandıra adayı
  bulundu; görsel incelemeyle 23 görüntü / 22 kaynak ailesi seçildi.
- V3 sampler, her zor görüntü için epoch başına en az 18 tam kare ve
  6 kırpma seçimini sağlar. Rastgele ağırlıkların yalnızca beklenen payına
  güvenmek yerine görünme sıklığı kontrol edilir.
- 40 birim testi ve gerçek V3 paketinde eğitim başlatmayan kontrol geçti.
  Son V3 denemesi, V2 last modelinden dört karede de daha iyi.

## Eksiler ve belirsizlikler

- Hedef gövde kapsaması orijinale karşı tutarlı biçimde iyileşmedi. Son V3
  genel val puanı da düştü. Hazırlık ilerledi; model iyileştirme hedefi tamamlanmadı.
- Üç kope71 tam eğitim görüntüsünde bile V2 modeli daha fazla gövde kaçırdı:
  %0,62→%6,10, %2,07→%12,58, %5,61→%6,31. Buna karşılık üçünde de yerel
  suyu yanlış engel sayma azaldı. Sorun yalnızca farklı videoya aktarım değil.
- Yeni zor örnekler mevcut eğitim verisinden seçildi; yeni bağımsız çekimler
  eklenmedi. Çoğu 16–38 piksel kısa kenarlı küçük şamandıra; büyük oluklu
  gövde görünümünün yeterli temsili hâlâ gösterilmedi.
- Dört tanı karesi tekrar tekrar incelendi; maskeleri asistan taslağıdır.
  LaRS val de model seçiminde kullanılmıştır. İkisi de yeni kör test değildir.
- Aynı fiziksel nesne/çekimin farklı veri setlerinde bulunması tamamen
  dışlanamadı. Kaynak aileleri çekim bağımsızlığının kesin kanıtı değildir.
- Örnekler, örnekleme ve epoch sayısı birlikte değiştiği için tek bir kök
  neden veya belirli değişikliğin nedensel katkısı kesinleştirilemez.

## Sonraki adımlar — henüz yapılmadı

1. Yeni eğitimden önce V3'ün **2. ek epoch best.pt** modelini aynı dört
   maskeyle karşılaştırın; yalnızca son epoch'a bağlı gerileme olup olmadığını
   kontrol edin. Bu yeni eğitim gerektirmez ve başarı garantisi taşımaz.
2. V3'ün seçilen zor eğitim örneklerinde gövde kapsamasını ve su üzerindeki
   yanlış engel oranını ayrı ölçün. Görünme kotası öğrenme başarısı değildir.
3. Büyük koyu/oluklu şamandıranın farklı açı, uzaklık ve ışıklarını içeren
   yeni kaynaklar bulun; maskeleri gözden geçirin ve çekim bazında ayrı,
   daha önce incelenmemiş doğrulama/test sahneleri ayırın. kope81'i train'e almayın.
4. Bu kontrollerden sonra tek değişkenli kısa bir deney tasarlayın: veri,
   örnekleme, lr ve epoch sayısını aynı anda değiştirmeyin. Gövde kapsaması,
   yanlış engel oranı ve genel val puanını birlikte izleyin.
5. Ekip devralması için Git dışındaki özel ölçüm maskeleri ve gerekli yerel
   dosyalara ortak erişim sağlayın. [Kaynaklar ve eksik aktarım parçaları](DATA_SOURCES.md).

## Son koşuların kimliği ve yerel kayıtlar

- V2 last SHA256: `6969d002185bc1adaeb1c9cfcd2c5d1a94422e0d35fc58301d0424442d9a6659`.
- V3 last SHA256: `5fd53b5b32c859a9f642e484fcaf77ad93f23800de1d45d324de57b6ce2d38ea`.
- Eğitim geçmişleri: `runs/segmentation/buoy_finetune_v2_3ep_01/` ve
  `runs/segmentation/buoy_finetune_v3_3ep_01/`.
- Karşılaştırmalar: `runs/experiments/buoy_finetune_v2_3ep_01_comparison/`
  ve `runs/experiments/buoy_finetune_v3_3ep_01_comparison/` içindeki
  `comparison.json`, `report.html`, `side_by_side.mp4`.
- Üç eğitim görüntüsünün kontrolü: `runs/experiments/buoy_training_audit_v2_3ep_01/`.

Bu yollar yereldir, GitHub bağlantısı değildir. Kod/ayar/bu özet Git'e
hazırlanır; veri, videolar, yeni ağırlıklar ve ham raporlar otomatik paylaşılmaz.

## Tarihsel kayıt: ilk tamamlanan 10-epoch deneyi

`buoy_finetune_02`: mevcut MarineSegNet-v1 / 37. epoch ağırlıklarından 10 ek
epoch; batch 2, AdamW öğrenme hızı 0,0001, 512×896, seed 42. Eğitim yaklaşık
49,5 dakika sürdü. Orijinal `best.pt` değişmedi. Son ağırlık `last.pt` içinde;
tam kare val mIoU'su başlangıcı geçmediğinden yeni `best.pt` başlangıcı korudu.

| Ölçüm | Başlangıç | Son epoch |
|---|---:|---:|
| Tam kare val mIoU | %90,78 | %89,00 |
| Tam kare engel piksel recall | %95,96 | %94,38 |
| Odak kırpma mIoU | %18,21 | %85,97 |
| Odak kırpma engel piksel precision | %14,17 | %76,59 |
| Odak kırpma engel piksel recall | %89,61 | %89,90 |
| Odak kırpma su piksel recall | %32,24 | %97,86 |

Odaklı kümedeki mIoU artışı, hedef şamandıra gövdesinin daha iyi yakalandığı
anlamına gelmedi. Su üzerindeki yanlış engel tahminlerinin azalması önemli
bir katkı; engel piksellerinin recall'u neredeyse aynı. Bunlar tüm kırpma
sınıflarının metrikleri; şamandıra instance recall'u değildir.

## Aynı MODD2 videosunda gövde ölçümü

Her iki model CUDA'da aynı kaynak kare, giriş boyutu ve uyarı ayarlarıyla
çalıştırıldı. Aynı elle çizilmiş taslak maskelerin iç bölgeleri ölçüldü;
belirsiz kenarlar, üst açıklık ve yansıma hariçtir. 16. saniyede yalnızca
görünen gövde ölçülür. Bu dört kare bağımsız benchmark değildir.

| Zaman | Orijinal: kaçırılan gövde | last.pt: kaçırılan gövde |
|---|---:|---:|
| 10 s | %5,7 | %6,8 |
| 12 s | %24,7 | %51,3 |
| 14 s | %52,1 | %86,7 |
| 16 s | %14,9 | %64,2 |

Kaçırılan pikseller su tahmin edildi. Her iki modelin alarmı 0,5–16,1 saniye
açık kaldı; tekne parçası/kıyı etkileri nedeniyle alarm, gövde başarısının
göstergesi değildir. Hedef sahnede iyileşme elde edilmedi.

## Bulgular ve neden adayları

- Yeni koyu/oluklu gövde görüntüleri eklenmedi; aynı LaRS görüntüleri farklı
  ölçek ve bağlamla örneklendi. Hedef görünümün yetersiz temsilini gidermiş değiliz.
- Eğitim çekimlerinin beklenen %50'si kırpma oldu. Orijinal tam görüntü
  dağılımından bu kaymanın etkisi kontrollü olarak ayrıştırılmadı.
- 326 eğitim kırpması 51 grupta. Bunların 207'si `mastr_family` altında;
  grup başına eşit seçim nedeniyle bu 207 kırpma, kırpma çekimlerinin yalnızca
  1/51'ini (%1,96), toplam eğitim çekimlerinin yaklaşık %0,98'ini alıyor.
  Bu, tam kare olarak görülen MaSTr görüntülerinin payını ifade etmez.
  Sızıntıyı kontrol etmek için kullanılan kaba kaynak ailesini doğrudan
  örnekleme grubu olarak kullanmak büyük grup boyutu dengesizliği oluşturuyor.
- Genel val puanı ilk ek epoch'ta bile başlangıcın altında. Eğitim kaybının
  düşmesi hedef videoda iyileşme kanıtı değil. Genelleme kaybı olasıdır;
  tek bir kök nedeni bu deneyle kesinleştiremiyoruz.

## İlk deney sonrası tarihsel öneriler

Bu bölüm ilk 10-epoch denemesinin ardından yazıldı. Örnekleme düzeltmesi,
manuel maskeler, V2 ve V3 eğitimleri artık tamamlandı. Güncel bekleyen işler
belgenin üstündeki “Sonraki adımlar” bölümündedir.

1. Orijinal modeli referans tutmak; bu last.pt'yi yeni varsayılan yapmamak.
2. Kaynak ayrımı için muhafazakâr grupları koruyup örnekleme gruplarını ayrı
   tanımlamak; her kaynak/nesne/boyut grubunun beklenen çekim payını eğitimden
   önce raporlamak. MaSTr ailesini otomatik olarak tek örnekleme birimi saymamak.
3. Farklı çekimlerden koyu/oluklu şamandıra örnekleri toplamak ve maskelerini
   kontrol etmek. Mevcut dört tanı karesini yeni deneyde de eğitim dışında tutmak.
4. Daha az kırpma payı gibi tek değişkenli küçük deneyler yapmak; genel
   doğrulamayı ve ayrı şamandıra gövde ölçümünü birlikte izlemek. Aynı reçeteyle
   körlemesine daha fazla epoch çalıştırmamak.

Mevcut sampler matematiksel olarak tanımlandığı gibi çalışıyor; ağırlık
dağılımının hedef görev için uygun olduğu doğrulanmış değil. Kod, başarılı
bir model iyileştirmesi olarak değil, deney altyapısı olarak paylaşılmalı.

## Kayıtlar

- Başlangıç checkpoint SHA256:
  `348b018dfe97f17e171a0ce8105bb8d2771b318a7dafb6c4e6dfa5def82b5e50`
- Son checkpoint SHA256:
  `6a180a2dc40dddf65fe12ba38797e696244bd37014e073c294d33321cd9a421a`
- Eğitim: `runs/segmentation/buoy_finetune_02/`.
- Video/maske karşılaştırması: `runs/experiments/buoy_finetune_02_comparison/`.
- Sayısal ham veriler `baseline.json`, `history.jsonl`, `comparison.json` içindedir.
  Bu büyük/üretilmiş yerel klasörler Git tarafından dışlanır; bu özet
  sonuçların GitHub'da izlenebilmesi için tutulur.
