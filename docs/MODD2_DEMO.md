# MODD2 demo görüntüleri — 10 Aralık 2026

Üç gerçek sol kamera klibi model tahminine bakılmadan hazırlandı.
Sonrasında şamandıra klibinde orijinal ve ek eğitilmiş modeller karşılaştırıldı.
V3 son model iki tanı karesinde iyi, ikisinde kötüdür; orijinal referans kalır.
[Güncel deney özeti](BUOY_FINETUNE_RESULTS.md).
Seçim, kaynak görüntüler ve resmî zor koşul listesi incelenerek yapıldı.
Bu görüntüler geliştirme demosudur; bağımsız test veya olay etiketli alarm
başarı ölçümü olarak kullanılmamalıdır.

| Dosya (`Data/videos/`) | Kaynak sahne | Sol kare aralığı | Süre |
|---|---|---|---:|
| `clear_water.mp4` | kope75-00-00037550-00037860 | 37711–37860 | 15 s |
| `obstacle.mp4` | kope81-00-00010940-00011100 | 10940–11100 | 16,1 s |
| `reflections.mp4` | kope71-01-00011800-00012000 | 11800–12000 | 20,1 s |

İlk klip öndeki belirgin engelsiz suyu, ikinci yaklaşan şamandırayı,
üçüncü güneş parlamasını gösterir. Uzak kıyı görüntüde korunur.
Klipler 1278×958, H.264, 10 FPS'dir; kare atlama veya tekrarı yapılmadı.

## Kaynaklar ve zamanlama

- [Resmî veri açıklaması](https://data.vicos.si/borja/viamaro/index.html)
- [RAW video/kare ve IMU paketi](https://data.vicos.si/borja/modd2_dataset/MODD2_video_data.zip)
- [RAW etiket paketi](https://data.vicos.si/borja/modd2_dataset/MODD2_annotations_v2.zip)
- [Resmî zor koşul listesi](https://raw.githubusercontent.com/bborja/modd/master/get_extreme_conditions.m): güneş parlaması için sahne 12.

Zamanlama resmî edinim açıklamasındaki 10 Hz değerine dayanır. Arşivdeki IMU
dosyalarında yönelim değerleri vardır; kare zaman damgası bulunamadı.
Seçilen kliplerin numaraları kesintisizdir. Süre kare sayısı / 10'dur.

## Kontroller

- RAW ZIP: 6.071.598.305 bayt; etiket ZIP: 6.011.217 bayt.
- İki arşivin tüm girdileri ZIP CRC kontrolünden geçti; SHA256 kayıtları tutuldu.
- 28 sahnede 11.738 sol kamera görüntüsü çözüldü: bozuk görüntü ve boyut değişimi yok.
- Paketteki sayılar resmî sayfadaki özet sayılardan farklıdır; burada indirilen
  arşivin fiilî envanteri raporlanır.
- Bir sahnede numara boşlukları, toplam 35 görüntüde aynı adlı sol `.mat`
  etiketi eksikliği görüldü. Etiketler MATLAB biçimindedir; bu hazırlıkta
  etiket içerikleri sayısal değerlendirme için çözümlenmedi.
- Seçilen üç klipte numara boşluğu veya eksik sol etiket dosyası yoktur.
- Üç çıktı baştan sona OpenCV ile okundu; bildirilen ve çözülen kare sayıları,
  boyutlar ve FPS uyuştu. Her klipte başlangıç/orta/son dahil dokuz örnek
  kaynak kareyle karşılaştırıldı ve görsel olarak incelendi.

Ayrıntılı kayıt: `Data/videos/preparation_report.json`. Kaynak karelerin
SHA256 kayıtları `*_source_frames.jsonl`, klip bilgileri aynı adlı `.json`,
görsel özetleri `*_preview.jpg` dosyalarındadır. Arşivler ve değişmeden açılan
orijinaller `Data/modd2/` içindedir. Veri ve videolar Git'e dahil edilmez.

## Mevcut modelle demo

Mevcut varsayılan çokgen uzak kıyıyı kapsayabildiği için bu demo için ayrı
`Data/videos/modd2_demo_alert.json` hazırlandı. Üst sınır y=0,65'tir;
diğer eşikler korunur. Ana proje ayarına dokunulmadı. Bu bölge elle, model
çalıştırılmadan seçildi; gerçek alarm doğruluğu için kalibre edilmiş değildir.

Mevcut orijinal `runs/segmentation/lars_v1/best.pt` ile (veriler ve demo
ayar dosyası yerelde bulunmalı; çıktı klasörü yeni olmalıdır):

```powershell
.\.venv\Scripts\python.exe scripts/segment_video.py --source Data/videos/obstacle.mp4 --model runs/segmentation/lars_v1/best.pt --config Data/videos/modd2_demo_alert.json --output runs/segmentation/modd2_obstacle_repeat --device cpu
```

Diğer iki klip için kaynak ve çıktı adını değiştirin. Her koşuda yeni çıktı
klasörü kullanın. Teknik deneme checkpoint'ine izin veren bayrağı eklemeyin.
Bağımsız test için farklı kaynak çekimler ayrılmalı ve LaRS eğitim
kaynaklarıyla örtüşme ayrıca incelenmelidir.
