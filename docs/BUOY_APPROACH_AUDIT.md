# Şamandıra yaklaşması: hata nerede ve ne zaman görülüyor?

13 Aralık 2026. Orijinal epoch-37 modeli, aynı `Data/videos/obstacle.mp4`
klibinin **8,0–16,0 saniye** arasındaki 81 karesinde (10 FPS) çalıştırıldı.
Bu aralık dışındaki kareler için başlangıç zamanı iddiası yapılmaz.
Görsel raporda 0,5 saniye aralıklı 17 panel; orta gövde bozulmasının
başlangıcı için 11,0–12,5 saniyede 0,1 saniye aralıklı 16 ek panel var.

Yeni eğitim, optimizer, commit veya push yoktur. Orijinal model ve dört
mevcut referans maskesi değişmedi. kope81 eğitim dışında kalır.

## Yöntem ve kanıt sınırı

- Çıkarım daima tam 1278×958 kareden, checkpoint'in 512×896 letterbox
  girişiyle yapıldı. Yakınlaştırılmış görüntüler yalnızca gösterim içindir;
  model farklı bir kırpma veya çözünürlükte çalıştırılmadı.
- Yeni gövde maskesi çizilmedi veya akışla türetilmedi. Sayısal hata oranı
  yalnızca önceden çizilmiş 100/120/140/160 referans karelerinde hesaplandı.
  Diğer zamanlardaki konum/süre ifadeleri görsel gözlemdir.
- Gövde, mevcut görünür siluet kutusunun üst/orta/alt ve sol/merkez/sağ
  üçte birlik dilimlerine ayrıldı. Her oran yalnızca o dilimdeki net
  referans gövde piksellerine aittir; belirsiz kenar, delik, yansıma yok sayılır.
- 16. saniyede gövde görüntü dışına taşar; yalnızca görünen kısım ve onun
  kutusu ölçülür. Dilimler fiziksel yüzey üzerindeki aynı noktaları izleyen
  kalibre edilmiş bir takip değildir.
- Video Understanding ile yaklaşma hareketi ayrıca görsel incelendi;
  kesin piksel ölçümleri yerel orijinal kareler üzerinden yapıldı. Klipte ses yok.

## Zaman çizelgesi — görsel bulgular

| Kaynak zamanı | Gözlem |
|---|---|
| 8,0–11,1 sn | Ana gövde büyük ölçüde engel. Küçük sınır hataları olabilir; üst bölüm bazı karelerde kıyı engel bölgesine bağlanır. Kusursuz segmentasyon veya sıfır hata iddiası değildir. |
| Yaklaşık 11,2 sn | Orta gövdenin iç kısmında ilk belirgin küçük su lekeleri görülür; bu, incelenen orta-gövde bozulmasının görsel başlangıcıdır, videodaki ilk hata zamanı değildir. |
| 11,3–12,1 sn | Orta yatay mavi bant ve sol yandan içeri giren su parçaları büyüyüp küçülür. Hata kareler arasında kararsızdır. |
| 12,2–14,5 sn | Üst/orta gövdenin geniş bölümü suya dönüşür; özellikle sol ve merkez yüzeyde belirgin. Alt bölüm birçok karede daha iyi korunur; 14–14,5'te alt iç bölgede de delikler görünür. |
| 15,0–15,5 sn | Üst ve alt bölümler daha iyi görünürken orta gövdede yatay bantlar ve geniş su parçaları devam eder. |
| 16,0 sn | Üst bölüm toparlanır; hata özellikle sağ-orta yüzeyde yoğunlaşır. Gövdenin yalnızca görünür kısmı değerlendirilir. |

Görsel zaman çizelgesi genel bir gövde-kapsama yüzdesi eğrisi değildir.
Maskesiz karelerden kesin kayıp yüzdesi veya tepe hata zamanı türetilmedi.

## Dört değişmeyen referansta bölgesel ölçüm

Düşük daha iyidir. Tablodaki yüzdelerin paydaları farklı bölgelere ait net
gövde piksel sayılarıdır; üç bölge yüzdesinin basit ortalaması toplam değildir.

| Zaman | Toplam kaçırılan gövde | Üst üçte bir | Orta üçte bir | Alt üçte bir |
|---|---:|---:|---:|---:|
| 10 sn | %5,68 | %0,00 | %0,00 | %19,23 |
| 12 sn | %24,73 | %7,07 | %50,86 | %0,09 |
| 14 sn | %52,09 | %66,89 | %71,45 | %21,25 |
| 16 sn | %14,88 | %0,00 | %24,39 | %13,24 |

Yatay dilimlerde 12. saniyede sol bölümün %49,0'ı, 14. saniyede solun
%61,4'ü ve merkezin %70,1'i kaçırılıyor; sağ bölüm 14. saniyede %7,3.
16. saniyede ise sağ bölüm %42,4, merkez %3,7. Bu yüzden tek bir sabit
gövde parçasına veya sadece uzaklığa bağlı hata açıklaması yeterli değil.

12/14. saniyelerde kaçırılan piksellerin kaynak gri-seviye ortalaması
yaklaşık 106; doğru algılananların 69/73. 10 ve 16. saniyede ilişki ters
yönde. Bu yalnızca aynı karedeki görüntü parlaklığı ilişkisidir; kalibre
ışık ölçümü veya nedensellik kanıtı değildir. Hatanın yalnızca koyu oluk
aralarında olduğunu varsaymak bu bulgularla desteklenmiyor.

## Veri hazırlığı için çıkarım

Yeni hedef örneklerde yalnızca koyu/oluklu görünüm aramak yeterli değil.
Orta/yakın ölçekte, belirgin yatay doku ve aydınlık gövde yüzeylerinin parlak,
dalgalı su arka planıyla birlikte bulunduğu, orijinal modelin **gövde içinde**
su adacıkları ürettiği farklı kayıtlar aranmalı. Bu ilişki bir sonraki veri
seçim ölçütüdür; doğrulanmış hata nedeni veya eğitim iyileşmesi değildir.

Sekiz yeni MODS görünümünün çoğunda gövde zaten iyi yakalanmıştı. Bunların
tamamını daha sık göstermek yerine, bu hata desenini taşıyan ek kaynaklar
bulmak ve gövde ile çevredeki suyu birlikte ölçmek daha hedefli olur.
Mevcut kope81 tanı videosu ve komşu kareleri train'e alınmamalıdır.

Yerel çıktılar `runs/experiments/buoy_approach_dense_01/` içindedir:

- `report.html`, `approach_zoom.mp4`: zaman damgalı yakınlaştırılmış kaynak/tahmin karşılaştırması.
- `timeline_1.jpg`–`timeline_3.jpg`: 0,5 saniyelik özetler.
- `onset_detail_1.jpg`, `onset_detail_2.jpg`: 11,0–12,5 sn için 0,1 saniyelik görsel ayrıntı.
- `analysis.json`: kaynak kimlikleri, dört referansın tüm bölgesel pay/payda ve olasılıkları.
- `predictions/`: 81 karenin sınıf haritaları; `anchor_errors_*.png`: dört değişmeyen referansta yeşil doğru/kırmızı kaçırılan gövde.

Ana analiz kodu `scripts/analyze_buoy_approach.py` içindedir. 0,1 saniyelik
ek görsel paneller, kaydedilen tahminlerden yeniden çıkarım yapmadan üretildi.
Bu yerel görsel dosyaları Git'e dahil değildir; bu aşamada paylaşım yapılmadı.
