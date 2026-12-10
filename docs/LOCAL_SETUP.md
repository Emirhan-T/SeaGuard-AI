# Windows yerel hazırlık

Komutları proje kökünde PowerShell ile çalıştırın. Bu hazırlık CPU içindir;
eğitim başlatmaz ve eğitim veri setini gerektirmez.

## Kurulum ve kontrol

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe scripts/check_environment.py --output reports/environment-local.json
```

Son kontrolde 40 test geçti. Testlerin geçmesi yazılım kontrolüdür;
gerçek video başarısını göstermez.
Ortam kontrolünde eski YOLO hattının ultralytics, torchvision, lap ve scipy
paketleri eksik görünebilir. Segmentasyon hattı bunları gerektirmez.

## Gerçek videolar

Bu çalışma bilgisayarında `Data/videos/` altında üç MODD2 klibi hazırdır;
Git tarafından dışlanır, klonlamayla gelmez. Kaynak kareler ve erişim:
[DATA_SOURCES.md](DATA_SOURCES.md). Yeni sahneler için tercihen tekne
kamerasından çekilmiş 10–30 saniyelik, sabit FPS'li MP4 kullanın:

- `clear_water.mp4`: belirgin engel olmayan su.
- `obstacle.mp4`: görünür tekne, şamandıra veya başka engel.
- `reflections.mp4`: yansıma ve dalga içeren zor görüntü.

Model çalıştırılmadan önce her videonun tüm kareleri OpenCV ile okunmalı;
FPS'nin pozitif ve sonlu olduğu, çözünürlüğün değişmediği, okunan kare
sayısının bildirilen toplamla uyuştuğu kontrol edilmeli. Video yoksa bu
aşama tamamlanmış sayılmaz. Sentetik video gerçek video yerine geçmez.

## Mevcut orijinal modelle çalışma

Orijinal model `runs/segmentation/lars_v1/best.pt` içindedir. Yeni deney
ağırlıkları Git dışında kalır; repoda zaten takip edilen orijinal model
bu çalışmada silinmedi. Dosya yoksa ekipten aynı hash ile temin edin.

```powershell
Get-FileHash runs/segmentation/lars_v1/best.pt -Algorithm SHA256
```

Repodaki kayıtla aynı checkpoint için beklenen SHA256:
`348b018dfe97f17e171a0ce8105bb8d2771b318a7dafb6c4e6dfa5def82b5e50`.
Farklıysa dosyanın hangi eğitimden geldiğini ekip arkadaşınızla doğrulayın.

İlk deneme (çıktı klasörü önceden var olmamalı):

```powershell
.\.venv\Scripts\python.exe scripts/segment_video.py --source Data/videos/obstacle.mp4 --model runs/segmentation/lars_v1/best.pt --config Data/videos/modd2_demo_alert.json --output runs/segmentation/real_video_repeat --device cpu
```

Komut mimari, sınıf ve ağırlık uyumluluğunu kontrol eder; teknik deneme
checkpoint'lerini varsayılan olarak reddeder. `--allow-smoke-checkpoint`
kullanmayın. `report.html`, `annotated.mp4`, `events.json`, `frames.jsonl`
ve `summary.json` dosyaları oluşur. CPU çalışması gerçek zamandan yavaş olabilir.
Başlangıç uyarı eşikleri gerçek videoda henüz doğrulanmamıştır.
