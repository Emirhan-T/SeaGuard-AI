# Zor şamandıra örnekleri ve kota düzeni

Hazırlık aşamasında eğitim yapılmadı; sonrasında kullanıcı V3 planıyla
orijinal modelden batch 2, lr 0,0001 ile 3 ek epoch tamamladı. Son model
ikisi iyi, ikisi kötü olmak üzere dört tanı karesinde karışık sonuç verdi;
genel val mIoU %90,78 → %90,25. Orijinal model referans kalır.
[Güncel artılar, eksiler ve sonraki adımlar](BUOY_FINETUNE_RESULTS.md).
Bu belge güncellemesinde commit veya push yapılmadı.

## Seçim

Orijinal `runs/segmentation/lars_v1/best.pt` ile yalnızca mevcut eğitim
ayrımına izin verilen LaRS görüntüleri tarandı. Doğrulama, kope81 ve diğer
MODD2 kayıtlarından aday seçilmedi. 289 görüntüde, kısa kenarı en az 16 piksel,
1 piksel aşındırılmış gövde içi en az 80 piksel olan şamandıralar incelendi.
Gövde içinin en az %20'sini kaçıran 93 aday bulundu. Bu metrik, önceki dört
karedeki elle çizilmiş maske ölçümüyle doğrudan aynı değildir.

Kaynak başına en fazla iki görüntüyle oluşturulan 36 adaylık özet görsel
olarak incelendi. Belirsiz beyaz lekeler, kesilmiş hedef ve bazı benzer komşu
kareler elendi. 23 görüntü / 22 kaynak ailesi seçildi. Bu aile sayısı bağımsız
çekim veya fiziksel nesne sayısını kanıtlamaz. Kısa kenarlar 16–38 pikseldir;
bu örnekler büyük oluklu demo şamandırasının birebir karşılığı değildir.

Mevcut resmî LaRS semantik maskeleri aynen kullanıldı; model tahmininden
etiket üretilmedi. Seçilen hedef için 4 kat bağlam içeren, en az 96 piksel
kenarlı kırpma oluşturuldu. Yeni pakette seçili görüntülerin eski kırpma
kayıtları bu hedef kırpmasıyla değiştirildi; eski dosyalar silinmedi.

Paket: `datasets/buoy_finetune_v3` — 2.455 tam kare ve 322 kırpma.
23 görüntü mevcut eğitim verisinden seçildi; yeni bağımsız veri toplanmadı.
Üç eski kope71 örneği de pakette korunur, ancak zor havuzuna eklenmedi.
Doğrulama ve dört karelik tanı manifestleri V2 ile birebir aynıdır.

## Örnekleme

`QuotaSampler` her epoch için havuz kotalarını sabitler; aynı havuzda
görüntüleri karışık sırayla birer kez dolaşarak tekrar eder. Bütün seçimler
sonunda birlikte karıştırılır. Bir görüntünün çok kırpması olması toplam
görüntü payını artırmaz. Kaynak ailesi seçimi sınırlamak ve sızıntıyı kontrol
etmek için kullanılır.

| Havuz | Hedef pay | 2.777 seçimlik epoch'ta kota |
|---|---:|---:|
| Diğer tam kareler | %70 | 1.944 |
| Diğer kırpmalar | %10 | 278 |
| Zor tam kareler | %15 | 416 |
| Zor kırpmalar | %5 | 139 |

Her zor görüntü her epoch'ta en az 18 tam kare ve 6 kırpma seçimi alır.
Bu garanti görünme sıklığı içindir; doğruluk artışı garanti edilmez.
Toplam %20 zor örnek payı tamamlanan V3 deneyinin tercihidir; daha iyi
doğruluk sağladığı kanıtlanmadı. Fazlası aynı görüntülere aşırı uyumu
artırabilir. Tam kareler korunarak gerçek ölçekteki
görünümün kaybolmaması hedeflenir. Su üzerindeki yanlış engel tahminleri ve
gövde kaçırma oranı ayrı izlenmelidir. Kotalar tamamlanan V3 koşusunda
uygulandı; görünme sıklığı kontrolü başarı artışı garantisi olmadı.

## Kod ve kontrol

- `configs/hard_buoy_v3.json`: sabit aday kimlikleri, model/manifest hash'leri ve havuz payları.
- `scripts/mine_hard_buoys.py`: yalnızca eski modelle eğitim örneklerini tarar.
- `scripts/prepare_hard_buoys.py`: yeni paketi ve manifest hash'ine bağlı `sampling_plan.json` dosyasını üretir; mevcut çıktının üzerine yazmaz.
- Eğitim kodundaki `--sampling-plan` seçeneği bu kotaları kullanır; eski crop seçeneklerini geçersiz kıldığı config'e yazılır. Seçenek verilmezse önceki davranış korunur.
- Hash'i uymayan plan, eksik görüntü, boş havuz veya her zor görüntüyü kapsamayan kota reddedilir.

Gerçek paketle yalnızca `--dry-run` çalıştırıldı:
`runs/segmentation/hard_buoys_v3_preflight_01/dry_run.json`.
Optimizer oluşturulmadı; sıfır optimizer adımı. 2.360 tam kare / 417 kırpma
indeksi üretildi. 46 zor görüntü/maske görünümü gerçek yükleyiciyle okundu,
gövde etiketinin boyutlandırmadan sonra korunduğu kontrol edildi.

Görsel seçim raporu: `runs/data_audit/hard_buoys_v3_01/report.html`.
Sayısal hazırlık raporu: `datasets/buoy_finetune_v3/preparation_report.json`.
`Data`, `datasets` ve `runs` Git dışında kalır; kod, seçim tanımı ve bu belge
hazırlığı yeniden üretmek içindir. Henüz commit/push yapılmadı.
