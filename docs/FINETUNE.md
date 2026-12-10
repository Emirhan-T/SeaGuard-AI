# MarineSegNet ek eğitim kullanımı

Güncelleme: 10 Aralık 2026. İlk tamamlanan koşu V1 ile 10 ek epoch;
sonraki V2 ve V3 koşuları ayrı ayrı 3 ek epoch'tur. Hepsi orijinal
`runs/segmentation/lars_v1/best.pt` modelinden başladı. Kaynak model korunur.
[Güncel sonuçlar ve bekleyen adımlar](BUOY_FINETUNE_RESULTS.md).

V3 last modeli dört gövde karesinin ikisinde iyileşti, ikisinde kötüleşti;
genel val mIoU %90,78 → %90,25. Varsayılan demo modeli değiştirilmedi.
Bu belge güncellemesi eğitim başlatmaz; yeni eğitim kararı verilmedi.

## Paket ve örnekleme seçimi

| Paket | Eğitim görünümü | Kullanılan düzen |
|---|---|---|
| V1 | 2.452 tam + 326 kırpma | İlk 10-epoch deneyinde %50/%50, legacy kaynak grubu |
| V2 | 2.455 tam + 329 kırpma | %75/%25, kaynak görüntü bazlı |
| V3 | 2.455 tam + 322 kırpma | Manifest hash'ine bağlı sabit kotalar |

V3 planı: %70 diğer tam kare + %10 diğer kırpma + %15 zor tam kare + %5
zor kırpma. 2.777 seçimlik epoch'ta kotalar 1.944 / 278 / 416 / 139'dur.
23 zor görüntünün her biri en az 18 tam kare ve 6 kırpma seçimi alır.
Bu doğruluk garantisi değildir. [V3 ayrıntıları](HARD_BUOYS_V3.md).

`--sampling-plan` verildiğinde `--crop-probability` ve `--crop-sampling`
yerine plan kullanılır; bu durum config'e kaydedilir. Plan verilmezse
varsayılan %75/%25 ve `parent_image` modudur. Eski reçete ancak
`--crop-probability 0.5 --crop-sampling legacy_source_group` ile seçilir.

## Eğitim başlatmadan kontrol

Kurulu CUDA ortamıyla, proje kökünde PowerShell:

```powershell
.\.venv-gpu\Scripts\python.exe -u scripts/finetune_segmentation.py `
  --package datasets/buoy_finetune_v3 `
  --model runs/segmentation/lars_v1/best.pt `
  --sampling-plan datasets/buoy_finetune_v3/sampling_plan.json `
  --output runs/segmentation/hard_buoys_v3_preflight_repeat `
  --epochs 3 --batch 2 --device cuda --dry-run
```

Çıktı klasörü yokken çalıştırılmalıdır; örnek ad önceden kullanıldıysa yeni
bir ad seçin. `--dry-run` optimizer oluşturmaz, backward/optimizer adımı
çalıştırmaz; model kaydetmez. Dosya hash'leri, kaynak/içerik ayrımı, model
uyumu, ileri hesaplama ve örnekleme indeksleri kontrol edilir.

Gerçek kontrol kaydı: `runs/segmentation/hard_buoys_v3_preflight_01/dry_run.json`.
Sıfır optimizer adımı; 2.360 tam kare / 417 kırpma indeksi. Kaynak model
SHA256 değişmedi. Toplam 40 birim testi geçti; bu model doğruluk testi değildir.

## Tamamlanan V3 eğitiminin komutu — tarihsel kayıt

Aşağıdaki komutu kullanıcı çalıştırdı ve 3 epoch tamamlandı. **Yeniden
çalıştırma önerisi değildir.** Çıktı klasörü artık vardır; kod üzerine yazmayı
reddeder. Tekrar deney ancak yeni karar ve yeni çıktı adıyla yapılmalıdır.

```powershell
.\.venv-gpu\Scripts\python.exe -u scripts/finetune_segmentation.py `
  --package datasets/buoy_finetune_v3 `
  --model runs/segmentation/lars_v1/best.pt `
  --sampling-plan datasets/buoy_finetune_v3/sampling_plan.json `
  --output runs/segmentation/buoy_finetune_v3_3ep_01 `
  --epochs 3 --batch 2 --lr 0.0001 --device cuda
```

Aktivasyon gerekmez; komut doğrudan GPU ortamının Python'unu kullanır.
`--dry-run` olmayan komut gerçekten eğitim yapar. CUDA kurulumu:
[GPU_SETUP.md](GPU_SETUP.md). Veriler, türetilmiş kırpmalar ve özel maskeler
ayrıca gerekir; depoyu klonlamak bunları sağlamaz. [Erişim notları](DATA_SOURCES.md).

## Checkpoint ve değerlendirme davranışı

- Yeni AdamW oluşturulur; eski optimizer durumuyla birebir resume değildir.
- Varsayılan lr 0,0001, ek epoch 10, batch 4, seed 42'dir. Yukarıdaki tarihsel
  komut batch 2 ve 3 ek epoch'u açıkça seçer. Kaynak epoch 37'den sonra
  kayıtlar 38–40; `finetune_epoch` ise 1–3 olur.
- Eğitimde eşleşen yatay çevirme ve görüntü parlaklığı dönüşümü vardır.
  Doğrulamada augmentation veya rastgele örnekleme yoktur.
- 198 tam val görüntüsü ile 27 odak kırpması ayrı ölçülür. `best.pt` tam
  kare val mIoU'suyla seçilir; kırpma puanı veya dört gövde karesiyle seçilmez.
- Başlangıç geçilemezse çıktı `best.pt` başlangıç modelini korur.
  `last.pt` daima son tamamlanan epoch'tur; en iyi model olmak zorunda değildir.
- V3 `best.pt`, 2. ek epoch'tur (%91,01); `last.pt`, 3. ek epoch'tur
  (%90,25). V3 best'in dört kare karşılaştırması henüz yapılmadı.
- `baseline.json`, `history.jsonl`, `config.json` ile model/manifest/plan
  hash'leri koşu klasörüne yazılır. Orijinal model ve eski çıktılar korunur.
- V1/V2/V3 doğrulama manifestleri aynı kalır. `kope81` eğitim dışında;
  dört gövde karesi ayrı, tekrar incelenmiş geliştirme tanısıdır. Bağımsız
  kör benchmark veya olay etiketli alarm testi değildir.

İlk iptal edilen kısmi koşu `buoy_finetune_01`, ilk tamamlanan 10-epoch koşu
`buoy_finetune_02`, sonraki üç-epoch koşuları `buoy_finetune_v2_3ep_01` ve
`buoy_finetune_v3_3ep_01` altında korunur. Yeni koşular otomatik başlatılmaz.
