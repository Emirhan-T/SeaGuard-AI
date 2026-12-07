"""Modelden bağımsız, video zamanına göre çalışan bölge uyarıları."""
from dataclasses import dataclass
import math


def validate_polygon(points):
    if len(points) < 3 or any(len(p) != 2 or not all(math.isfinite(v) and 0 <= v <= 1 for v in p) for p in points):
        raise ValueError('Bölge en az üç adet [x,y] noktası içermeli; koordinatlar 0–1 arasında olmalı.')
    if len(set(map(tuple, points))) != len(points):
        raise ValueError('Bölge noktaları tekrarlanamaz.')
    area = sum(points[i][0] * points[(i+1) % len(points)][1] - points[(i+1) % len(points)][0] * points[i][1]
               for i in range(len(points)))
    if abs(area) < 1e-8:
        raise ValueError('Bölge alanı sıfır olamaz.')
    # Projenin arayüzü sıralı, dışbükey çokgen kabul eder; kesişen kenarlar reddedilir.
    signs = []
    for i in range(len(points)):
        a, b, c = points[i-2], points[i-1], points[i]
        cross = (b[0]-a[0])*(c[1]-b[1]) - (b[1]-a[1])*(c[0]-b[0])
        if abs(cross) < 1e-10:
            raise ValueError('Ardışık bölge noktaları aynı doğru üzerinde olamaz.')
        signs.append(cross > 0)
    if len(set(signs)) != 1:
        raise ValueError('Bölge noktaları sırayla verilen dışbükey bir çokgen oluşturmalı.')
    # Dışbükey yıldız sıralamalarını da engelle: tüm diğer köşeler her kenarın aynı yanında olmalı.
    for i, a in enumerate(points):
        b = points[(i+1) % len(points)]
        sides = [(b[0]-a[0])*(p[1]-a[1])-(b[1]-a[1])*(p[0]-a[0]) for p in points]
        if any(v > 1e-9 for v in sides) and any(v < -1e-9 for v in sides):
            raise ValueError('Bölge kenarları kesişemez.')


def contains(point, polygon):
    """Dışbükey bölge sınırı da içeride kabul edilir."""
    x, y = point
    sides = [(polygon[(i+1) % len(polygon)][0]-a[0])*(y-a[1])
             - (polygon[(i+1) % len(polygon)][1]-a[1])*(x-a[0]) for i, a in enumerate(polygon)]
    return not (any(v > 1e-9 for v in sides) and any(v < -1e-9 for v in sides))


@dataclass(frozen=True)
class Detection:
    track_id: int
    label: str
    confidence: float
    bbox: tuple[float, float, float, float]


@dataclass
class Visit:
    label: str
    entered_s: float
    entered_frame: int
    last_seen_s: float
    observations: int = 1
    event: dict | None = None


class AlertEngine:
    """Kesintisiz gözlemi doğrular. Kaybolan nesnede sayaç bekletilmez.

    Zamanlar duvar saati değil video zamanıdır. Her kare için update gerekir.
    Bir karede aynı ID iki kez gelirse veya kare atlanırsa hata verir.
    """
    def __init__(self, polygon, dwell_seconds=0.5, min_observations=3, min_confidence=0.25):
        validate_polygon(polygon)
        if not math.isfinite(dwell_seconds) or dwell_seconds < 0 or not isinstance(min_observations,int) or min_observations < 2:
            raise ValueError('Bekleme süresi >= 0 ve asgari gözlem sayısı >= 2 olmalı.')
        if not math.isfinite(min_confidence) or not 0 <= min_confidence <= 1:
            raise ValueError('Uyarı güven eşiği 0–1 arasında olmalı.')
        self.polygon = polygon
        self.dwell = dwell_seconds
        self.min_observations = min_observations
        self.min_confidence = min_confidence
        self.visits = {}
        self.events = []
        self.last_frame = -1
        self.last_time = -1.0

    def _end(self, track_id, timestamp, reason):
        visit = self.visits.pop(track_id)
        if visit.event is not None:
            visit.event.update(ended_s=timestamp, last_seen_s=visit.last_seen_s,
                               end_reason=reason, observations=visit.observations)

    def update(self, frame_index, timestamp, detections, width, height):
        if frame_index != self.last_frame + 1 or timestamp < 0 or not math.isfinite(timestamp) or timestamp <= self.last_time:
            raise ValueError('Kareler 0’dan başlayarak sırayla, artan video zamanıyla verilmelidir.')
        if width <= 0 or height <= 0:
            raise ValueError('Görüntü boyutları pozitif olmalı.')
        ids = [d.track_id for d in detections]
        if len(set(ids)) != len(ids):
            raise ValueError('Aynı karede yinelenen takip ID’si.')
        self.last_frame, self.last_time = frame_index, timestamp
        current = {d.track_id: d for d in detections}
        for track_id in list(self.visits):
            if track_id not in current:
                self._end(track_id, timestamp, 'not_observed')
            elif current[track_id].label != self.visits[track_id].label:
                self._end(track_id, timestamp, 'class_changed')
        statuses = {}
        for d in detections:
            x1, y1, x2, y2 = d.bbox
            point = ((x1+x2)/2/width, y2/height)
            if d.confidence < self.min_confidence:
                if d.track_id in self.visits:
                    self._end(d.track_id,timestamp,'below_confidence')
                statuses[d.track_id] = {'state':'low_confidence','anchor':point}
                continue
            inside = contains(point, self.polygon)
            if not inside:
                if d.track_id in self.visits:
                    self._end(d.track_id, timestamp, 'left_zone')
                statuses[d.track_id] = {'state': 'outside', 'anchor': point}
                continue
            visit = self.visits.get(d.track_id)
            if visit is None:
                visit = Visit(d.label, timestamp, frame_index, timestamp)
                self.visits[d.track_id] = visit
            else:
                visit.observations += 1
                visit.last_seen_s = timestamp
            if (visit.event is None and timestamp-visit.entered_s + 1e-9 >= self.dwell
                    and visit.observations >= self.min_observations):
                visit.event = {'event_id': len(self.events)+1, 'track_id': d.track_id,
                               'label': d.label, 'entered_s': visit.entered_s,
                               'entered_frame': visit.entered_frame, 'confirmed_s': timestamp,
                               'confirmed_frame': frame_index, 'ended_s': None,
                               'confidence_at_confirmation': d.confidence,
                               'last_seen_s': timestamp, 'observations': visit.observations,
                               'end_reason': None}
                self.events.append(visit.event)
            if visit.event is not None:
                visit.event.update(last_seen_s=timestamp, observations=visit.observations)
            statuses[d.track_id] = {'state': 'alert' if visit.event else 'pending', 'anchor': point}
        return statuses

    def close(self, timestamp, reason='end_of_video'):
        for track_id in list(self.visits):
            self._end(track_id, timestamp, reason)
