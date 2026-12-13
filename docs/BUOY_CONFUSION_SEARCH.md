# Benzer şamandıra hatası için ek kayıt araması

13 Aralık 2026. Amaç, eski yaklaşma videosundaki aydınlık gövde yüzeyi ve
yatay olukların parlak/dalgalı suyla karışmasına benzeyen örnekleri farklı
kayıtlarda bulmaktı. Orijinal `best.pt` kullanıldı. Eğitim, optimizer adımı,
commit veya push yapılmadı.

## Taranan kaynaklar

- LaRS train bölümündeki 86 büyük `buoy`/`float`/`other` adayı, orijinal
  modelin tam kare tahmini ve panoptic instance maskeleriyle tarandı. V3 train
  kayıtları dışında örnek kullanılmadı.
- Daha önce incelenen MODS kaynak kareleri yeniden gözden geçirildi. Farklı
  sahnelerde iki ek MODS karesi bulundu: `kope103-00025800-00026410` ve
  `stru02-00088350-00088690`. Bunlar MODS'un `other` kutularından seçildi;
  kutu nesne gövdesinin piksel maskesi değildir.

MODS kaynağı ve veri açıklaması: [bborja/mods_evaluation](https://github.com/bborja/mods_evaluation).

## Sonuç

LaRS'taki en büyük gövde-su kaçırmaları `mastr` kayıt ailesinde veya gerçek
şamandıra olmayan `Float`/`Other` kategorilerindeydi. `mastr` dışındaki iki
etiketli gerçek şamandırada:

| Kayıt | Gövdenin su sayılması | Yakın incelenmiş suyun engel sayılması | Görsel değerlendirme |
|---|---:|---:|---|
| `inhouse_seq_390_00273` | %3,55 | %0,00 | Aydınlık sarı, yatay oluk görünmüyor; gövde içinde belirgin su adacıkları yok. |
| `inhouse_seq_212_00049` | %0,00 | %7,60 | Aydınlık yuvarlak şamandıra; yatay oluklu değil. |

İki ek MODS görünümü küçüktü (36×65 ve 73×46 piksel) ve aranan aydınlık,
yatay oluklu gövde desenini taşımıyordu. Bu MODS adaylarında gövde maskesi
olmadığı için gövde-kaçırma oranı ölçülmedi.

**Bu taramada, farklı bir kayıt ailesinden istenen hata desenini doğrulayan
yeni ve güçlü bir örnek bulunmadı.** Bu, başka kayıtlarda böyle bir hata
olmadığını kanıtlamaz; mevcut LaRS/MODS aday havuzu ve boyut filtresiyle
bulunmadı. Dosya önekleri kaynak ayrımı için kullanıldı; fiziksel nesne,
çekim günü veya tüm veri kümeleri arasında bağımsızlık kanıtı değildir.

Bu sonuç eğitim verisine örnek eklemek için gerekçe oluşturmaz. Sonraki
yararlı adım, yeni gerçek deniz kayıt aileleri bulup orta/yakın ölçekte
aydınlık ve yatay oluklu gövdeleri görsel olarak taramaktır. Uygun kare
bulunursa elle gövde ve çevre su maskeleri hazırlanmalı; model tahminiyle
seçilen bu kareler bağımsız başarı testi olarak sunulmamalıdır.

## Yerel inceleme çıktıları

Kaynak kareler `Data/`, tahmin panelleri ve ölçüm JSON'u `runs/` altında
yereldir; bu klasörler `.gitignore` ile paylaşım dışında tutulur. Kaynak ve
çıktı görselleri repoya eklenmedi. LaRS taraması
[`scripts/search_buoy_confusion.py`](../scripts/search_buoy_confusion.py)
ile tekrar üretilebilir. Özgün LaRS verisi, V3 train manifesti ve orijinal
checkpoint gerekir:

```powershell
.\.venv-gpu\Scripts\python.exe scripts/search_buoy_confusion.py --output runs/experiments/buoy_confusion_search_01 --device cuda
```

Yeni MODS kareleri yalnızca aday keşfidir; ölçümlü LaRS sıralamasına katılmaz.
