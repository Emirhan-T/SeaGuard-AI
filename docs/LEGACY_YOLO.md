# Deniz ortamında insan ve engel tespiti

Tek kişilik, bir haftalık ders projesi. Mac üzerinde geliştirme ve video demosu;
Windows / RTX 5080 üzerinde eğitim.

İlk hedef: hazır videolarda görünür yüzücü, tekne ve şamandıraları algılamak,
takip etmek ve görüntüde tanımlanan bölge için uyarı üretmek.
Uyarı bölgesi metre cinsinden mesafe veya doğrulanmış çarpışma tahmini değildir.

## Şu an çalışanlar

- LaRS verisinin YOLO kutu etiketlerine dönüşümü ve veri raporu.
- YOLO11n hazır modeliyle üç doğrulama görüntüsünde tespit denemesi.
- Eğitim ve görüntü/video tahmini komutları.
- Kutuların gerçek etiketlerini gösteren görsel kontrol çıktıları.
- Video üzerinde ByteTrack takibi, zamanla doğrulanan bölge uyarısı ve olay kaydı.
- MP4 video ve tarayıcıda açılan yerel HTML raporu.
- MPS üzerinde küçük eğitim kontrolü ve sınıf eşleşmesini denetleyen değerlendirme komutu.

Henüz yapılmayanlar: tam veriyle asıl eğitim ve bağımsız, gerçek hareket içeren
video testi. Teknik test videosu tek bir LaRS karesinin tekrarıdır;
gerçek video takibi başarısı veya model doğruluğu kanıtı değildir.

## Veri ve sınıflar

Orijinaller `Data/` altında korunur. Dönüşüm sonucu `datasets/lars_detection/`
oluşturulur. Mevcut çıktı klasörünün üzerine yazılmaz.

LaRS'ın sekiz nesne sınıfı korunur; su/gökyüzü/statik engel bölgeleri bu
nesne tespit deneyinin sınıfları değildir. Sekiz sınıfı korumak, diğer görünür
nesneleri etiket dışı bırakıp arka plan olarak öğretmeyi önler.
Statik kıyı ve iskele engellerinin algılanması bu sürümde garanti edilmez.

| ID | Sınıf | Eğitim nesnesi | Doğrulama nesnesi |
|---|---|---:|---:|
| 0 | boat_ship | 4049 | 510 |
| 1 | row_boat | 366 | 29 |
| 2 | paddle_board | 140 | 28 |
| 3 | buoy | 1384 | 99 |
| 4 | swimmer | 327 | 21 |
| 5 | animal | 339 | 28 |
| 6 | float | 20 | 2 |
| 7 | other | 480 | 62 |

Kaynakta train/val/test sayıları 2605/198/1203. Crowd etiketli kareler
tamamen çıkarıldı: train 187, val 23. Kullanılan train/val: **2418/175**.
571 eğitim ve 38 doğrulama karesinde seçilen nesne sınıflarından hiçbiri yok;
boş etiketleri bilinçli korunur. Bu, filtrelenmiş özel bir detection deneyidir;
resmî LaRS benchmark skoru değildir.

Kaynağın train/val üyelikleri korundu; SHA256 ile bu iki küme arasında
birebir aynı görüntü olmadığı kontrol edildi. Bu kontrol, farklı karelerin
aynı çekimden gelmediğini kanıtlamaz. Çekim düzeyinde bağımsızlık ayrıca
incelenmeli. Test nesne etiketleri yerelde yok; test görüntülerine boş
etiket verilmedi ve bunlar eğitime alınmadı.

Yüzücülerin eğitimde 187/327, doğrulamada 15/21 kutusunda en az bir kenar
16 pikselden küçüktür. Bu nedenle küçük nesne başarısı ayrı raporlanmalı.
Doğrulamadaki 21 yüzücü ve iki float örneği güçlü genelleme iddiası için azdır.

## Dosyalar ne işe yarıyor?

- `scripts/prepare_lars.py`: JSON içindeki COCO x,y,w,h kutularını YOLO'nun
  0–1 aralığındaki merkez-x, merkez-y, genişlik, yükseklik biçimine çevirir;
  dosyaları doğrular ve orijinallerden ayrı kopyalar oluşturur.
- `scripts/check_environment.py`: paket sürümleri ve CPU/MPS/CUDA durumunu gösterir;
  kullanılabilir GPU varsa küçük bir matris çarpımı yapar.
- `scripts/preview_labels.py`: üç seçilmiş kare üzerinde **gerçek etiketleri** çizer.
- `scripts/predict.py`: model tahminlerini görüntüye veya videoya çizer ve kaydeder.
- `scripts/train.py`: eğitim ayarlarını tek yerde tutar; Windows giriş koruması içerir.
- `maritime/alerts.py`: süre, güven eşiği ve kesintisiz gözlem koşulunu uygular.
- `scripts/video_demo.py`: video takibi, uyarı çizimi, MP4 ve kayıtlar.
- `scripts/evaluate.py`: model/veri sınıfları eşleşirse doğrulama ve JSON metrikleri.
- `scripts/analyze_dataset.py`: sınıf dengesi, yüzücü boyutları ve dosya öneki incelemesi.
- `reports/data_audit.json`: sınıf sayıları, küçük kutular ve çıkarılan kareler.
- `requirements-mac.lock.txt`: bu Mac'te kurulan tam paket sürümleri;
  Windows kurulumu için kullanılmaz.

## Mac'te tekrar çalıştırma

Proje klasöründeki Terminal'de:

```bash
.venv/bin/python scripts/check_environment.py
.venv/bin/python scripts/preview_labels.py
.venv/bin/python scripts/predict.py --source reports/smoke_inputs --device cpu --name baseline_repeat
.venv/bin/python -m unittest discover -s tests -v
```

İlk kurulumda Python 3.14.8, Ultralytics 8.4.228, PyTorch 2.15.0 kuruldu.
Kısıtlı araç oturumunda MPS görünmedi; normal host oturumunda MPS ve GPU
matris çarpımı doğrulandı. CPU ve MPS üzerinde video hattı çalıştırıldı.
Kısa testte MPS ilk çalıştırma maliyeti nedeniyle CPU'dan yavaştı;
bu dört saniyelik testten genel hız karşılaştırması çıkarılmaz.

Model ağırlığı `models/yolo11n.pt`; Ultralytics'in COCO üzerinde önceden
eğitilmiş küçük modeli. `person` ve `boat` sınıfları var; `swimmer`/`buoy`
adlı özel sınıfları yok. Görsel deneme henüz LaRS eğitimi veya nicel
baseline değildir. COCO ve LaRS sınıf ID'leri doğrudan karşılaştırılmaz.

## Windows / RTX 5080 kurulumu

Windows üzerinde henüz çalıştırılmadı. Python 3.12 ve uygun NVIDIA sürücüsü
olan bilgisayarda, PowerShell'i proje klasöründe açın. Şu klasörleri taşıyın:
`Data`, `scripts`, `tests`, `models`, `maritime`, `configs`; ayrıca `requirements.txt` ve bu README.
Mac'teki `.venv`, `.ultralytics`, `datasets` klasörlerini taşımayın.
Veriyi Windows'ta yeniden hazırlamak `data.yaml` içindeki mutlak yolu düzeltir.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/check_environment.py --require-cuda
```

Bu PyTorch/CUDA 12.8 kurulumu resmî sürüm tablosundaki Windows komutuna
dayanır. GPU uyumluluğu yalnızca kurulumla varsayılmaz: `CUDA: True`,
GPU adı ve `CUDA hesaplama kontrolü: 64.0` görülmeden eğitime geçmeyin.
Kontrol hata verirse tam çıktıyla sürücü/paket uyumu incelenir.

Veri hazırlama ve kısa eğitim kontrolü:

```powershell
.\.venv\Scripts\python.exe scripts/prepare_lars.py
.\.venv\Scripts\python.exe scripts/train.py --epochs 1 --batch 2 --imgsz 640 --fraction 0.02 --name cuda_smoke
```

Bu kısa koşu başarı ölçümü değildir; GPU ve veri yükleme kontrolüdür.
Sorunsuz tamamlanınca ilk tam eğitim:

```powershell
.\.venv\Scripts\python.exe scripts/train.py --epochs 50 --batch 8 --imgsz 960 --name lars_yolo11n
.\.venv\Scripts\python.exe -m pip freeze > requirements-windows.lock.txt
```

`batch 8` ve `imgsz 960` başlangıç ayarlarıdır; 16 GB VRAM'e sığdığı
Windows'ta ölçülmedi. Bellek hatası olursa batch 4 veya 2'ye düşürülür.
50 epoch süresi henüz ölçülmedi. `runs/train/` altında yeni koşu klasörleri,
metrikler ve `weights/best.pt` oluşur. Aynı isim tekrar kullanılırsa aracın
ürettiği gerçek çıktı klasörü konsoldan takip edilir.

Eğitilmiş `best.pt` Mac'e kopyalanınca:

```bash
.venv/bin/python scripts/predict.py --source reports/smoke_inputs --model models/best.pt --device cpu --name trained_preview
```

## Sıradaki işler

1. Windows GPU kontrolü ve kısa eğitim koşusu.
2. Tam eğitim; sınıf bazında precision/recall ve mAP sonuçları.
3. Doğrulama kümesini ayar seçimi için kullanıp ayrıca bağımsız, kullanım
   koşulları uygun video ayırma; takip/uyarı demosu için gerçek video gerekli.
4. Hazır takip/uyarı hattını gerçek tekne videolarında test etme ve ayarlama.
5. Küçük yüzücü hataları, yanlış alarmlar, işlem hızı ve sınırlamalarla rapor.

## Kaynaklar

- [LaRS veri ve etiket açıklamaları](https://lojzezust.github.io/lars-dataset/)
- [Ultralytics kurulum](https://docs.ultralytics.com/quickstart/)
- [Ultralytics eğitim](https://docs.ultralytics.com/modes/train/)
- [PyTorch Windows/CUDA sürüm komutları](https://pytorch.org/get-started/previous-versions/)
- [Model ağırlığının kaynağı](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt)
- [Ultralytics nesne takibi / ByteTrack](https://docs.ultralytics.com/modes/track/)

Veri ve model kullanımı ilgili sağlayıcıların kullanım koşullarına tabidir.

## Mac'te video demosu

Finder'da `Demo_Mac.command` dosyasına çift tıklayın ve yerel video seçin.
Başlatıcı MPS kullanılabiliyorsa onu, aksi durumda CPU'yu seçer.
Bu Finder/Terminal dosya seçimi akışı elle henüz denenmedi; alttaki CLI
aynı video hattıdır ve CPU/MPS üzerinde doğrulandı.
Başlatıcı varsayılan olarak hazır COCO modelini kullanır. Asıl eğitimden
sonra özel model için CLI'da `--model models/best.pt` verilir.

```bash
.venv/bin/python scripts/video_demo.py --source /tam/yol/video.mp4 --output runs/video/gercek_video_01 --device mps
```

Kaynak yolu boşluk içeriyorsa tırnak içine alın. Çıktı klasörü yeni olmalı;
var olan koşu üzerine yazılmaz. Ses çıktı videoya taşınmaz. Kareler
atlanmadan işlenir ve video zamanı `kare_no / kaynak_fps` ile hesaplanır;
bu sürüm sabit kare hızlı video varsayar.

`configs/alert.json` içindeki çokgen, görüntü genişlik/yüksekliğine göre 0–1
koordinatlarıyla tanımlıdır. Köşeler sırayla, dışbükey bölge oluşturmalı.
Kutunun alt orta noktası bölgede, güven puanı en az 0.25 ve nesne en az
üç gözlem / 0.5 saniye kesintisiz görünürse uyarı başlar. Noktanın bölge
sınırına değmesi içeride sayılır. Güven düşerse, nesne kaybolursa veya
bölgeden çıkarsa süre sıfırlanır. Aynı ID yeniden girerse yeni olay olabilir.
Bu eşikler başlangıç ayarıdır; gerçek videoyla henüz ayarlanmadı.

ByteTrack kamera hareketini telafi etmez; dalga ve ani kamera hareketinde
ID değişimleri olabilir. ID değişimi süreyi sıfırlayabilir veya aynı nesne
için birden fazla olay üretebilir. Nesnenin kutusunun altı fiziksel su
temas noktasının kesin ölçümü değildir. Bu sürüm kaptan için araştırma demosudur.

Her koşunun çıktıları:

- `annotated.mp4`: kutular, takip numaraları, bölge ve uyarı sayısı.
- `frames.jsonl`: kare bazında nesne, güven, konum ve uyarı durumu.
- `events.json`: bölgeye giriş, onay, son gözlem, bitiş ve bitiş nedeni.
- `summary.json`: model, ayarlar, cihaz, süre ve işleme hızı.
- `report.html`: videoyu ve olay tablosunu gösteren yerel rapor.
- `alert_frame.jpg`: ilk uyarı anının görüntüsü, uyarı varsa.

Gri kutu düşük güven; yeşil bölge dışı; sarı bekleyen; kırmızı doğrulanmış
bölge uyarısıdır. Bu renkler fiziksel çarpışma riski sınıfları değildir.

Teknik test tekrar çalıştırılabilir:

```bash
.venv/bin/python scripts/video_demo.py --source reports/synthetic_test.mp4 --output runs/video/test_repeat --device cpu --imgsz 640
```

Test videosunun yanındaki JSON bunu sentetik olarak otomatik işaretler;
girdi videosu yalnız başına taşınırsa `--synthetic-test` de verilmelidir.
Mevcut örnek çıktı: `runs/video/mac_demo/report.html`.

## Mac'teki küçük eğitim kontrolü

`runs/train/mac_integration_only/` altında 48 eğitim görüntüsü, 320 piksel
giriş ve bir epoch ile yapılmış kontrol var. Veri yükleme, geri yayılım,
sekiz sınıf ve model kaydetme doğrulandı. Modelin başarı sonuçları çok
düşüktür; bu model demoda kullanılmaz ve asıl eğitim yerine geçmez.
MPS bazı işlemlerde tam deterministik davranışı desteklemediğini bildirdi;
aynı seed farklı aygıtlarda birebir aynı sonuç garantisi vermez.

Kontrol modelinin değerlendirme raporu
`runs/evaluate/mac_integration_only/evaluation.json` içinde
`integration_only: true` ile işaretlidir. Asıl eğitilmiş modeli değerlendirme:

```bash
.venv/bin/python scripts/evaluate.py --model models/best.pt --output runs/evaluate/final_val --device mps
```

COCO modelini sekiz LaRS sınıfına doğrudan değerlendirme girişimi hata verir.
Doğrulama metrikleri sabit güven eşikli video alarm başarısıyla aynı değildir;
video alarmının değerlendirilmesi için ayrıca olay etiketleri gerekir.

## Windows'a hazır paket

`dist/windows_code.zip` kod, model, ayarlar, testler ve veri bütünlük listesini
içerir. **Data klasörü ZIP içinde değildir.** ZIP'i Windows'ta bir klasöre
açın; mevcut orijinal `Data` klasörünü de aynı klasöre kopyalayın.
`.venv`, `datasets` ve `runs` taşınmaz. Paket içindeki dosyalar açıldıktan sonra:

```powershell
py -3.12 scripts/verify_data.py
```

Bu komut standart Python ile orijinal dosyaların Mac'teki SHA256 değerlerini
kontrol eder. Sonra yukarıdaki Windows kurulumu ve veri hazırlama adımlarını
uygulayın. Paket yeniden üretilecekse `scripts/package_windows.py` yeni
`--output` ister. Kaynak kod değiştiğinde paketin yeniden oluşturulması gerekir.
