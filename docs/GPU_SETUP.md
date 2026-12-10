# RTX 3050 ortamı ve kısa benchmark

10 Aralık 2026: i5-12500H / RTX 3050 Laptop 4 GB / sürücü 576.02.
Bilgisayar ölçüm sırasında prize bağlıydı. CPU `.venv` korunarak ayrı
`.venv-gpu` oluşturuldu ve Git dışında tutuldu.

## Kurulum

[Resmî PyTorch 2.11.0 CUDA 12.8 dağıtımı](https://pytorch.org/get-started/previous-versions/)
kullanıldı. Bu kurulum için mevcut NVIDIA sürücüsüyle CUDA hesaplama kontrolü geçti.

```powershell
python -m venv .venv-gpu
.\.venv-gpu\Scripts\python.exe -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv-gpu\Scripts\python.exe -m pip install -r requirements.txt
.\.venv-gpu\Scripts\python.exe scripts/check_environment.py --require-cuda --output reports/environment-rtx3050.json
```

Kurulu PyTorch: `2.11.0+cu128`. CUDA matris hesabı, `pip check` ve GPU
ortamında 35 birim testi geçti. Paket sürümleri:
`reports/requirements-rtx3050.lock.txt`. Eski `.venv` hâlâ `2.11.0+cpu`.

## Ölçüm yöntemi

```powershell
.\.venv-gpu\Scripts\python.exe scripts/benchmark_finetune_gpu.py --output runs/hardware/rtx3050_batch_benchmark_02 --steps 30 --warmup 3
```

Mevcut sonuç: `runs/hardware/rtx3050_batch_benchmark_01/benchmark.json`.
Her batch boyutunda aynı checkpoint ayrı bellek kopyasına yüklendi:
3 ısınma + 30 ölçüm adımı; toplam 66 kısa optimizer adımı. Bu kopyalar
kaydedilmeden atıldı. Yalnızca bu benchmark sırasında tam epoch çalıştırılmadı;
model dosyası veya eğitim geçmişi yazılmadı. Sonraki kullanıcı eğitimleri
ayrı koşulardır. Kaynak checkpoint SHA256 değeri değişmedi.

512×896 giriş, FP32, AMP kapalı, mevcut AdamW/kayıp fonksiyonu kullanıldı.
Eğitim ölçümü veri yükleme, augmentation, CPU→GPU aktarımı, forward,
backward ve optimizer adımını içerir. Doğrulamada veri okuma ve CPU piksel
metrikleri de ölçüldü. Karşılaştırma bir doğruluk/iyileşme deneyi değildir.

| Ölçüm | Batch 1 | Batch 2 |
|---|---:|---:|
| Ortalama eğitim adımı | 0,101 s | 0,198 s |
| Görüntü/saniye | 9,94 | 10,09 |
| PyTorch tepe aktif bellek | 718 MiB | 1.427 MiB |
| PyTorch tepe rezerv bellek | 962 MiB | 1.896 MiB |
| Tahmini eğitim + doğrulama / epoch | 4,95 dk | 4,85 dk |
| Tahmini 10 epoch + başlangıç doğrulaması | 49,8 dk | 48,8 dk |

Bellek değerleri PyTorch havuzuna aittir; sürücü/CUDA context ve başka
uygulamaların belleğini içermez. İki batch de bellek hatası olmadan tamamlandı.
Hız farkı küçük; kısa örnekten kesin bir üstünlük çıkarılamaz. Batch 2 bu
kurulumda kullanılabilir, daha fazla bellek payı için batch 1 seçilebilir.

Süreler kısa ölçümden ekstrapolasyondur. Başlangıç hash kontrolleri ve model
kaydı dahil değildir; ısınma, güç modu, OneDrive/disk erişimi ve diğer işler
uzun koşuyu etkileyebilir. 10 epoch için yaklaşık 50–75 dakika planlama
aralığı ilk planlama tahminiydi. Sonradan kullanıcı 10 ek epoch
koşusunu yaklaşık 49,5 dakikada tamamladı. V2/V3 üç-epoch eğitim
döngülerinin history kayıtları yaklaşık 16,2 / 16,8 dakikadır; başlangıç
doğrulaması ve hazırlık dahil uçtan uca süre olarak yorumlanmamalıdır.

Bu belge ilk benchmark kaydıdır; sonraki ek eğitimler kullanıcı tarafından
tamamlandı. Güncel kullanım [FINETUNE.md](FINETUNE.md), sonuçlar
[BUOY_FINETUNE_RESULTS.md](BUOY_FINETUNE_RESULTS.md) içindedir.
İlk GPU kurulumundaki 35 test tarihsel sayıdır; son CPU test toplamı 40
(geçti), gerçek V3 CUDA dry-run kontrolü de geçti.
