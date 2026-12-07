# Deniz ortamında segmentasyon ve bölge uyarısı

Projenin ana teslimi **kendi tanımladığımız MarineSegNet-v1 ağı + LaRS ile
sıfırdan eğitim + video üzerinde bölge uyarısı**. Önceden eğitilmiş ağırlık,
YOLO veya hazır encoder kullanılmaz. Ağ standart encoder–decoder ve skip
bağlantı fikirleriyle tasarlanmıştır; yeni bir bilimsel yöntem iddiası yoktur.

Tek kişilik ders projesi: Mac'te geliştirme, Windows/RTX 5080 üzerinde tam
 eğitim. Bu dosyadaki segmentasyon komutları güncel ana akıştır. Önceki YOLO
çalışmaları `docs/LEGACY_YOLO.md` içinde korunur ve yalnızca eski denemelerdir.
Eski `dist/windows_code.zip` ana proje için kullanılmamalı.

## Kapsam ve mevcut durum

- **Çalışan:** kendi ağımız, veri yükleyici, eğitim, checkpoint kaydı/yükleme,
  piksel metrikleri, küçük nesne kapsama ölçümü, video segmentasyonu ve uyarı.
- **Kontrol edildi:** 2605 eğitim ve 198 doğrulama görüntüsü/semantic maskesi;
  Mac MPS'te sekiz görüntüyle bir epoch eğitim; CPU'da değerlendirme ve video.
- **Henüz yapılmadı:** tam eğitim, MODD2/MODS üzerinde uygun bağımsız test,
  olay etiketli gerçek videoda yanlış alarm oranı ve eşik ayarı.
- **Ek hedef:** süre kalırsa LaRS kutuları / SeaDronesSee ile nesne türü ayrımı.

Üç sınıflı çıktı nesnenin yüzücü, tekne veya şamandıra olduğunu söylemez.
Kıyı ve iskele de görünür engel sınıfına dahildir. Görüntüdeki su tahmini;
seyir derinliği, su altındaki engeller veya güvenli rota ölçümü değildir.
Uyarı, aynı nesne kimliğinin takibi yerine bölgede sürekli engel kanıtını izler.

## Mimari

`maritime/segmentation.py` içinde katmanlar açıkça tanımlıdır:

| Aşama | Varsayılan kanal | Çözünürlük |
|---|---:|---|
| Encoder 1 | 16 | Tam |
| Encoder 2 | 32 | 1/2 |
| Encoder 3 | 64 | 1/4 |
| Bottleneck | 128 | 1/8 |
| Decoder 3 | 64 | 1/4; encoder 3 bağlantısı |
| Decoder 2 | 32 | 1/2; encoder 2 bağlantısı |
| Decoder 1 | 16 | Tam; encoder 1 bağlantısı |
| 1×1 çıkış | 3 | Tam; engel/su/gökyüzü logits |

Her blok: iki 3×3 konvolüsyon, GroupNorm ve ReLU. Yukarı örnekleme bilinear.
Varsayılan ağ **488.035 parametre** içerir. Rastgele PyTorch başlangıcı
kullanılır. Küçük teknik kontrolde kanal tabanı 8 seçildi: 122.483 parametre.

Kayıp: engel sınıfına 2, su/gökyüzüne 1 ağırlık veren cross entropy + 0.5×
soft Dice. Bu ağırlıklar başlangıç tercihi; doğrulamayla değerlendirilmelidir.
Model seçimi doğrulama mIoU'suna göre; sınıf bazında engel precision/recall
ayrıca incelenmeli. Rastgelelik tohumları sabitlenir, cihazlar arasında
birebir tekrarlanabilirlik garanti edilmez. Otomatik resume henüz yoktur;
`last.pt` model ve optimizer durumunu arşivler, komut yeni eğitim başlatır.

## Veri

Orijinaller `Data/` altında değişmeden kalır. YOLO dönüşümüne gerek yoktur.
Segmentasyon doğrudan şu çiftleri okur:

- `Data/lars_v1.0.0_images/train/images/*.jpg`
- `Data/lars_v1.0.0_annotations/train/semantic_masks/*.png`
- Aynı yolların `val` sürümleri.

| Piksel ID | Anlam |
|---|---|
| 0 | Engel |
| 1 | Su |
| 2 | Gökyüzü |
| 255 | Ignore; kayıp ve metrik hesabından çıkarılır |

Tespit deneyindeki crowd kareleri bu görevde dışlanmaz: **train 2605, val 198**.
Etiketsiz test görüntüleri eğitimde veya sayısal değerlendirmede kullanılmaz.
Görüntü en/boy oranıyla küçültülür; padding maske pikselleri 255 olur.
Maskeler sadece nearest-neighbor ile boyutlandırılır. Eğitimde yatay çevirme
ve parlaklık değişimi var; doğrulamada yok. Çok küçük nesneler küçültmede
kaybolabilir; gerçek başarıyı özellikle bunlarda ölçmek gerekir.

LaRS zaten MaSTr1325'ten 1323 görüntü içerir. Veri kaynakları birleştirilmeden
önce tekrarlar ve ortak kaynak çekimleri kontrol edilmeli. MODS değerlendirme
kaynağı olarak ayrılacak; test üzerinde eğitim veya eşik seçimi yapılmayacak.
MODD2 etiketleri dense semantic maskeleri değildir; mevcut LaRS yükleyicisine
olduğu gibi verilemez. Bağımsız değerlendirme adaptörü henüz yazılmadı.

## Mac'te çalışan kontroller

Proje klasöründe:

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python scripts/audit_segmentation.py
.venv/bin/python scripts/check_environment.py --require-mps
```

MPS kısıtlı araç oturumunda görünmeyebilir; normal Terminal'de kontrol edin.
Mac GPU matris hesabı ve özel ağın eğitimi host oturumunda doğrulandı.

Yapılan küçük eğitim kontrolünün tekrar komutu (yeni çıktı klasörü seçin):

```bash
.venv/bin/python scripts/train_segmentation.py --output runs/segmentation/smoke_repeat --epochs 1 --batch 2 --height 96 --width 160 --base-channels 8 --train-limit 8 --val-limit 4 --smoke --device mps
```

Mevcut kontrol modeli: `runs/segmentation/mac_smoke/best.pt`.
Bu model sekiz görüntüyle bir tur eğitildi; gerçek başarı/demoda kullanılmaz.
Checkpoint'te `integration_only: true` olarak işaretlidir. Kod, bu modeli
kullanmak için açıkça `--allow-smoke-checkpoint` ister.

```bash
.venv/bin/python scripts/evaluate_segmentation.py --model runs/segmentation/mac_smoke/best.pt --output runs/segmentation/eval_repeat --limit 4 --allow-smoke-checkpoint --device cpu
.venv/bin/python scripts/segment_video.py --source reports/synthetic_test.mp4 --model runs/segmentation/mac_smoke/best.pt --output runs/segmentation/video_repeat --allow-smoke-checkpoint --device cpu
```

Mevcut kontrol çıktıları:

- `reports/segmentation_audit.json`: tüm maske/görüntü kontrolü ve piksel sayıları.
- `runs/segmentation/mac_smoke/config.json`: mimari, seed ve kullanılan örnekler.
- `runs/segmentation/mac_smoke/history.jsonl`: teknik eğitim kaydı.
- `runs/segmentation/eval_smoke/evaluation.json`: kısmi, teknik değerlendirme.
- `runs/segmentation/eval_smoke/preview_*.jpg`: gerçek etiket / tahmin karşılaştırması.
- `runs/segmentation/video_smoke/report.html`: teknik video raporu.

Teknik kaynak video tek LaRS fotoğrafının tekrarından oluşur; gerçek hareket
veya takip başarısı değildir. İki ayrı durum raporlanır: modelin teknik
kontrol olması ve girdinin sentetik olması. Bu kayıtları dersin başarı
sonuçları olarak sunmayın.

## Windows / RTX 5080: yarın uygulanacak adımlar

Windows komutları bu Mac'te çalıştırılamadı; CUDA kontrolü geçmeden tam
 eğitim başlatılmamalı. Python 3.12 ve uygun NVIDIA sürücüsü gerekir.

`dist/windows_segmentation_code.zip` dosyasını Windows'ta açın, orijinal
`Data` klasörünü yanına kopyalayın. Data ZIP'te yoktur. `.venv`, `datasets`
ve `runs` taşınmaz. Paket hazır ağırlık içermez.

PowerShell'de açtığınız proje klasöründe:

```powershell
py -3.12 scripts/verify_data.py
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/check_environment.py --require-cuda --output reports/environment-windows.json
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe scripts/audit_segmentation.py
```

Önce küçük CUDA eğitim kontrolü:

```powershell
.\.venv\Scripts\python.exe scripts/train_segmentation.py --output runs/segmentation/cuda_smoke --epochs 1 --batch 2 --height 96 --width 160 --train-limit 8 --val-limit 4 --smoke --device cuda
```

Geçerse, tüm veriyle rastgele başlangıçtan ilk asıl eğitim:

```powershell
.\.venv\Scripts\python.exe scripts/train_segmentation.py --output runs/segmentation/lars_v1 --epochs 40 --batch 4 --height 512 --width 896 --device cuda
.\.venv\Scripts\python.exe scripts/evaluate_segmentation.py --model runs/segmentation/lars_v1/best.pt --output runs/segmentation/lars_v1_eval --device cuda
.\.venv\Scripts\python.exe -m pip freeze > requirements-windows.lock.txt
```

Eğitim süresi ve bu ayarların Windows VRAM kullanımı ölçülmedi. Bellek
hatasında batch 2'ye düşürülür. Yeni eğitim yeni çıktı klasörü ister.
Günlükte batch ilerlemesi, eğitim/doğrulama kaybı ve mIoU görünür. `best.pt`
ve `last.pt` ile birlikte tam yapılandırma/örnek listesi kaydedilir.

## Değerlendirmeyi nasıl okuyacağız?

- Sınıf bazında IoU, precision, recall ve confusion matrix.
- Genel mIoU ve pixel accuracy; bunlar tek başına küçük engel başarısı değildir.
- Küçük nesne kapsama recall: orijinal kutusunun kısa kenarı 16 pikselden küçük,
  crowd olmayan dinamik nesnelerin gerçek instance maskelerinin en az %50'si
  engel olarak tahmin edildi mi? Bu **özel tanı ölçümüdür**, resmî MODS F1 veya
  nesne tespit AP'si değildir. Her şeyi engel tahmin eden model de bu ölçümde
  iyi görünebilir; engel precision ile birlikte yorumlanır.
- Değerlendirme, tahmini orijinal çözünürlüğe getirir ve ignore pikselleri çıkarır.
- Değerlendirme hızı dosya okuma/rapor üretimini de içerir. Video raporu uçtan
  uca işleme hızını verir; bu değerler cihaz/çözünürlük ve ısınmaya bağlıdır.
- Dakika başına yanlış alarm, olay etiketli gerçek video olmadan hesaplanamaz.
  MODD2/MODS nesne/su sınırı değerlendirmesi de doğrudan alarm doğruluğu değildir.

## Asıl modelle video

Eğitimden gelen `best.pt` dosyasını Mac'te `models/segmentation_best.pt` olarak
kaydedin. `Demo_Mac.command` çift tıklama başlatıcısı bunu kullanır; hazır
YOLO veya teknik kontrol modeliyle otomatik devam etmez. Başlatıcının dosya
seçme penceresi elle henüz doğrulanmadı; aynı alttaki CLI test edildi.

```bash
.venv/bin/python scripts/segment_video.py --source "/tam/yol/video.mp4" --model models/segmentation_best.pt --output runs/segmentation/real_video_01 --device mps
```

`configs/segmentation_alert.json` ayarları: görüntüde dışbükey çokgen bölge,
engel olasılığı >=0.6, en az 16 piksel ve bölgenin >=0.0001'i; ardından
0.5 saniye ve en az üç kare kesintisiz kanıt. Bunlar deney başlangıç ayarlarıdır,
gerçek veriyle henüz doğrulanmadı. Farklı nesneler peş peşe bölgeyi kaplarsa
aynı bölge olayı sürebilir. Statik kıyı/iskele de uyarı oluşturabilir.

Kırmızı engel, mavi su, mor gökyüzüdür. Bölgede engel kanıtı kaybolduğunda
bekleme sıfırlanır. Çıktılar: `annotated.mp4`, `frames.jsonl`, `events.json`,
`summary.json`, `report.html`, ilk kare ve varsa ilk uyarı görüntüsü.
Sabit FPS varsayılır (`kare_no / fps`); ses çıktı videoya kopyalanmaz.
Çıktı klasörünün üzerine yazılmaz. Mesafe veya çarpışma olasılığı hesaplanmaz.

## Kaynaklar

- [LaRS veri/etiket açıklamaları](https://lojzezust.github.io/lars-dataset/)
- [LaRS makalesi ve veri kaynaklarının örtüşmesi](https://arxiv.org/html/2308.09618v1)
- [MODS değerlendirme araçları](https://github.com/bborja/mods_evaluation)
- [MODD2 / MaSTr1325](https://github.com/bborja/modd)
- [PyTorch resmî CUDA kurulum komutları](https://pytorch.org/get-started/previous-versions/)

Kod/veri değişince `scripts/package_windows.py --output dist/yeni_paket.zip`
ile yeni paket oluşturun. Asıl hat için `requirements.txt`; önceki isteğe
bağlı YOLO denemeleri için `requirements-legacy.txt` kullanılır.
