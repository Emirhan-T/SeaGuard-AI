# Ekip için veri kaynakları ve erişim notları

Son kontrol: 10 Aralık 2026. `Data/`, `datasets/` ve üretilen videolar Git'e
dahil değildir. Depoyu klonlamak bunları indirmez. Aşağıdaki bağlantılar
orijinal veriye erişmek, sürüm ve klasör adları ise aynı hazırlığı kurmak içindir.

V1 ile 10 ek epoch, V2 ve V3 ile ayrı ayrı 3 ek epoch tamamlandı. Paket
hazırlık raporlarındaki `prepared_not_trained` gibi durum alanları raporun
üretildiği aşamayı anlatır; sonraki koşuların güncel durumu için
[deney sonuçlarını](BUOY_FINETUNE_RESULTS.md) izleyin. Orijinal model
referans kalır; yeni ağırlıklar otomatik olarak paylaşılmış değildir.

## 1. LaRS — mevcut modelin eğitim verisi

Resmî sayfa: [LaRS dataset](https://lojzezust.github.io/lars-dataset/).
Sayfanın **Download** bölümünden erişim formunu ve kullanım koşullarını
tamamlayarak şu iki paketi indirin:

| Paket | Sayfada belirtilen boyut | Projedeki hedef klasör |
|---|---:|---|
| Images v1.0.0 | 966 MB | `Data/lars_v1.0.0_images/` |
| Annotations v1.0.0 | 22,3 MB | `Data/lars_v1.0.0_annotations/` |

Bu çalışma için 13,6 GB'lık **Sequence images** paketi gerekmez. Images,
tek kare görüntüler; Annotations, semantik/panoptik etiketler içerir.
Arşivleri açarken fazladan iç içe klasör oluşmamasına dikkat edin:

```text
Data/
  lars_v1.0.0_images/train/images/*.jpg
  lars_v1.0.0_images/val/images/*.jpg
  lars_v1.0.0_annotations/train/semantic_masks/*.png
  lars_v1.0.0_annotations/train/panoptic_masks/*.png
  lars_v1.0.0_annotations/train/panoptic_annotations.json
  lars_v1.0.0_annotations/val/...
```

Kurulu ortamla proje kökünde dosyaları doğrulayın; bu komut eğitim başlatmaz:

```powershell
.\.venv\Scripts\python.exe scripts/verify_data.py
```

Beklenen dosya hash'leri `reports/data_manifest.json` içindedir. Orijinal
LaRS train/val ayrımı ile ek eğitimde kullanılan filtrelenmiş manifestler
aynı şey değildir: ortak kaynak aileleri ek eğitim train listesinden
çıkarıldı. Doğrulama kayıtlarını eğitim listesine taşımayın.

## 2. MODD2 — deneme videolarının kaynağı

Resmî açıklama: [MODD2 / ViCoS](https://data.vicos.si/borja/viamaro/index.html).
Sayfadaki MODD2 Downloads bölümünden **RAW images** ve buna ait etiketleri
seçin; rectified/undistorted paketleriyle karıştırmayın.

| Paket | Doğrudan indirme | Yerelde indirilen boyut |
|---|---|---:|
| Video Data and IMU Measurements — RAW images | [MODD2_video_data.zip](https://data.vicos.si/borja/modd2_dataset/MODD2_video_data.zip) | 6.071.598.305 bayt |
| Ground Truth Annotations — RAW images | [MODD2_annotations_v2.zip](https://data.vicos.si/borja/modd2_dataset/MODD2_annotations_v2.zip) | 6.011.217 bayt |

Arşivleri `Data/modd2/` altında saklayın ve aynı konuma açın. Beklenen yapı:

```text
Data/modd2/
  video_data/<sahne>/frames/00010940L.jpg
  annotations_v2_redone/<sahne>/ground_truth/00010940L.mat
```

Stereo çiftlerden yalnızca **L / sol kamera** kullanıldı. Orijinal RAW
görüntüler 1278×958; edinim açıklamasındaki zamanlama 10 FPS'dir. Etiketler
su sınırı ve engel kutularıdır; doğrudan yoğun gövde segmentasyon maskesi
olarak eğitim koduna verilemez.

İndirdiğimiz sürümlerin SHA256 değerleri:

```text
MODD2_video_data.zip
cd1fa1081ab2f52c6730498ac643d28a5fea88e5dc378448a2113e1c0baae6a3

MODD2_annotations_v2.zip
6a4cabbb48c2f72a02889c07f49019d5c5cf2584d28f40804f0ebefe7edce4dc
```

PowerShell'de `Get-FileHash Data/modd2/MODD2_video_data.zip -Algorithm SHA256`
ile karşılaştırılabilir. İndirme ve açma için arşivin yanında yaklaşık
6,21 GB açılmış RAW veri alanı da gerekir; türetilmiş paketler ayrıca yer kaplar.

## 3. Videoları yeniden hazırlamak için seçim kaydı

Bu MP4'ler ayrı bir internet videosundan indirilmedi; MODD2 karelerinden
üretildi. Aşağıdaki aralıklardaki sol kareleri numara sırasıyla, atlamadan
ve tekrarlamadan **10 FPS / H.264 MP4** olarak birleştirin:

| Çıktı (`Data/videos/`) | Kaynak sahne | Sol kare aralığı, dahil | Kare / süre |
|---|---|---|---|
| `clear_water.mp4` | `kope75-00-00037550-00037860` | 37711–37860 | 150 / 15 sn |
| `obstacle.mp4` | `kope81-00-00010940-00011100` | 10940–11100 | 161 / 16,1 sn |
| `reflections.mp4` | `kope71-01-00011800-00012000` | 11800–12000 | 201 / 20,1 sn |

Çözünürlük 1278×958 olarak korunmalıdır. Çıktıların bütün karelerini OpenCV
ile okuyup kare sayısı, boyut ve FPS'yi kontrol edin. Ayrıntılı demo kaydı:
[MODD2 demo notları](MODD2_DEMO.md). Bu klipler tekrar tekrar incelenmiş
geliştirme örnekleridir; bağımsız başarı testi değildir.

## 4. Türetilmiş eğitim paketleri ve özel maskeler

- **V1:** `scripts/prepare_buoy_finetune.py` LaRS'tan filtrelenmiş manifestleri ve şamandıra kırpmalarını üretir. [Veri hazırlama notları](BUOY_FINETUNE_DATA.md).
- **V2:** V1'e MODD2 `kope71-01-00017650-00017825` sahnesinin **17750, 17800, 17825 sol kareleri** için üç elle hazırlanmış kısmi gövde/su etiketi eklenir. Bunlar resmî MODD2 indirmesinde yoktur. Poligon tarifleri `scripts/prepare_dark_buoy_annotations.py` içindedir. [Maske ve ayrım notları](DARK_BUOY_MASKS_SPLIT.md).
- **V3:** Mevcut LaRS train içinden seçilmiş 23 zor şamandıra görüntüsü ve kotalı örnekleme düzenidir. Sabit seçim `configs/hard_buoy_v3.json`, tarama `scripts/mine_hard_buoys.py`, hazırlama `scripts/prepare_hard_buoys.py` içindedir. [V3 hazırlık notları](HARD_BUOYS_V3.md).

**Devralma sırasında ayrıca gerekli yerel dosyalar:** V2 hazırlayıcısı,
dört tanı karesinin `runs/segmentation/resolution_comparison_01/source_*.png`
dosyalarını ve `runs/segmentation/buoy_body_measurement_01/scoring_mask_*.png`
maskelerini referans alır. Bu elle hazırlanmış ölçüm maskeleri resmî veri
paketlerinde veya Git'te bulunmaz. Aynı dört-kare ölçümünü tekrarlamak için
bunları ve `measurements.json` dosyasını mevcut çalışma sahibinden ayrıca
almak gerekir; henüz ortak indirme bağlantısı oluşturulmadı. Sadece kaynak
verileri indirmek tüm yerel deney çıktılarının yeniden kurulması için yeterli
değildir. Karşılaştırma scriptleri ve raporlar da `runs/` altında yereldir.

`kope81` kayıt ailesinin tamamı eğitim dışında kalır. Üç kope71 kare eğitimde
kullanıldığı için MODD2'nin tamamı artık dokunulmamış bağımsız test sayılamaz.
Yeni verileri birleştirirken aynı görüntü ve kayıt ailelerinin ayrımlar
arasında tekrar etmediğini kontrol edin.

## 5. Araştırma bağlantıları — mevcut pakete eklenmedi

İlk proje araştırmasında değerlendirilen diğer bağlantılar:

- [MaCVi veri setleri](https://macvi.org/dataset)
- [MODS değerlendirme deposu](https://github.com/bborja/mods_evaluation)
- [MODD kaynak sayfası](https://www.vicos.si/resources/modd/)
- [MODD değerlendirme kodu](https://github.com/bborja/modd)

Bunları kullanılan eğitim verisiyle karıştırmayın; bu hazırlığın kullanılan
orijinal kaynakları yukarıdaki LaRS v1.0.0 ve MODD2 RAW paketleridir.
Kullanım koşulları ve akademik atıf bilgileri için ilgili resmî sayfayı izleyin.
