#!/bin/zsh
# Finder'da çift tıklayarak çalıştırılabilen yerel video demosu.
set -eu
cd "$(dirname "$0")"
if [[ ! -x .venv/bin/python ]]; then
  print 'Önce README içindeki Mac kurulumunu tamamlayın.'
  read '?Kapatmak için Enter... '
  exit 1
fi
print 'İşlenecek yerel videoyu seçin. Çıktı video sessiz kaydedilir.'
if [[ ! -f models/segmentation_best.pt ]]; then
  print 'Asıl segmentasyon modeli henüz yok. Eğitimden çıkan best.pt dosyasını models/segmentation_best.pt konumuna kopyalayın.'
  print 'Teknik kontrol modeli bu başlatıcıda kullanılmaz.'
  read '?Kapatmak için Enter... '
  exit 1
fi
video_path=$(osascript -e 'POSIX path of (choose file with prompt "İşlenecek video dosyasını seç")')
device='cpu'
if .venv/bin/python scripts/check_environment.py --require-mps >/dev/null 2>&1; then
  device='mps'
fi
output_path="runs/video/demo_$(date +%Y%m%d_%H%M%S)"
.venv/bin/python scripts/segment_video.py --source "$video_path" --model models/segmentation_best.pt --output "$output_path" --device "$device"
open "$output_path/report.html"
read '?İşlem tamamlandı. Kapatmak için Enter... '
