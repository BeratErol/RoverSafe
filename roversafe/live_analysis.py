"""Video oynarken saniye saniye başlangıç alanı analizi.

Her kare gösterilir; analiz belirli aralıklarla (ör. saniyede 2 kez) yapılır. İki analiz
arasında kararlı öneri kutusu, hafif bir kare hizalayıcıyla kamera hareketine göre taşınır.
Karar kuralları `process_frame` ve `TemporalConsensus` ile aynıdır.
"""

from dataclasses import dataclass, field, replace

import cv2
import numpy as np

from roversafe.landing_score import ScoringConfig
from roversafe.pipeline import process_frame
from roversafe.temporal_consensus import ConsensusConfig, FrameAligner, TemporalConsensus, _transform


@dataclass
class LiveState:
    time_s: float
    analyzed: bool
    status: str  # son analiz karesinin durumu
    consensus: dict | None
    score: float | None
    analysis_seconds: float | None
    detections: int | None = None
    timeline: list = field(default_factory=list)


class LiveAnalyzer:
    def __init__(self, options=None, *, analyses_per_second=2.0, consensus_config=None):
        if not analyses_per_second > 0:
            raise ValueError("Analiz sıklığı pozitif olmalı.")
        self.options = dict(options or {})
        self.options.setdefault("scoring_config", ScoringConfig())
        self.interval = 1.0 / analyses_per_second
        if consensus_config is None:
            consensus_config = ConsensusConfig()
            seg = self.options.get("segmentation_config")
            if seg is not None and seg.safety_margin > 0:
                # Ölçekli modda ayak izi küçüktür; aynı öneri sayılma yarıçapı bırakma alanına göre alınır.
                zone = (seg.rover_width + 2 * seg.safety_margin, seg.rover_height + 2 * seg.safety_margin)
                consensus_config = replace(consensus_config, match_radius_px=0.5 * float(np.hypot(*zone)))
        self.consensus = TemporalConsensus(consensus_config)
        self.display_aligner = FrameAligner(self.consensus.config)
        self.last_analysis_time = None
        self.last = None  # son analiz çıktısı
        self.overlay = None  # gösterilen kararlı kutu: merkez, boyut, durum
        self.timeline = []
        self.zone = None  # son önerinin bırakma alanı boyutu (px)
        self.snapshots = []  # onaylı önerilerin temiz görüntüleri (video sonu örnekleri için)

    def step(self, image_bgr, time_s):
        """Bir kare işler; çizilecek kareyi (BGR) ve durum bilgisini döndürür."""
        homography, _ = self.display_aligner.update(image_bgr)
        if self.overlay is not None:
            moved = _transform(self.overlay["center"], homography) if homography is not None else None
            self.overlay = dict(self.overlay, center=moved) if moved is not None else None
        analyzed = self.last_analysis_time is None or time_s - self.last_analysis_time >= self.interval - 1e-9
        if analyzed:
            tick = cv2.getTickCount()
            frame = process_frame(image_bgr, **self.options)
            seconds = (cv2.getTickCount() - tick) / cv2.getTickFrequency()
            best = frame.scoring.best
            stable = self.consensus.update(image_bgr, best, len(self.timeline))
            self.last_analysis_time = time_s
            self.last = {"frame": frame, "best": best, "stable": stable, "seconds": seconds}
            if best is not None:
                self.zone = (int(best.margin_box[2]), int(best.margin_box[3]))
            self.overlay = ({"center": tuple(stable["center"]), "size": stable["footprint_px"],
                             "zone": self.zone, "status": stable["status"]}
                            if stable["center"] is not None else None)
            self.timeline.append({"time_s": round(time_s, 2), "status": frame.scoring.status,
                                  "stable": stable["status"], "support": stable["support"],
                                  "score": round(best.score, 3) if best else None,
                                  "analysis_seconds": round(seconds, 3)})
            if stable["status"] == "confirmed" and best is not None:
                self.snapshots.append({"time_s": round(time_s, 2), "score": float(best.score),
                                       "image": self.snapshot(image_bgr, stable, self.zone)})
        rendered = self.render(image_bgr, time_s, analyzed)
        last = self.last
        state = LiveState(time_s=time_s, analyzed=analyzed, status=last["frame"].scoring.status,
                          consensus=last["stable"], score=last["best"].score if last["best"] else None,
                          analysis_seconds=last["seconds"],
                          detections=len(last["frame"].obstacles.detections) if last["frame"].obstacles else None,
                          timeline=self.timeline)
        return rendered, state

    @staticmethod
    def snapshot(image_bgr, stable, zone=None):
        """Yalnız onaylı başlangıç alanını gösteren sade kare: dış kutu bırakma alanı, iç kutu rover."""
        image = image_bgr.copy()
        cx, cy = (int(round(v)) for v in stable["center"])
        draw_zone(image, (cx, cy), stable["footprint_px"], zone, (80, 220, 40))
        return image

    def highlights(self, count=5):
        """Videonun farklı bölümlerinden en yüksek puanlı onaylı önerileri seçer."""
        if not self.snapshots or count < 1:
            return []
        start, end = self.snapshots[0]["time_s"], self.snapshots[-1]["time_s"]
        span = max(end - start, 1e-9)
        buckets = {}
        for item in self.snapshots:
            key = min(count - 1, int((item["time_s"] - start) / span * count))
            if key not in buckets or item["score"] > buckets[key]["score"]:
                buckets[key] = item
        return [buckets[key] for key in sorted(buckets)]

    def render(self, image_bgr, time_s, analyzed):
        image = image_bgr.copy()
        last = self.last
        frame = last["frame"]
        if frame.obstacles is not None and analyzed:
            for item in frame.obstacles.detections:
                x, y, w, h = item.bounding_box
                cv2.rectangle(image, (x, y), (x + w, y + h), (40, 40, 230), 2)
                cv2.putText(image, item.class_name, (x, max(12, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (40, 40, 230), 1)
        best = last["best"]
        if analyzed and best is not None:
            x, y, w, h = best.footprint_box
            cv2.rectangle(image, (x, y), (x + w, y + h), (240, 190, 20), 1)
        if self.overlay is not None:
            cx, cy = (int(round(v)) for v in self.overlay["center"])
            color = (80, 220, 40) if self.overlay["status"] == "confirmed" else (40, 220, 230)
            top = draw_zone(image, (cx, cy), self.overlay["size"], self.overlay.get("zone"), color)
            label = "ONAYLI" if self.overlay["status"] == "confirmed" else "ADAY"
            cv2.putText(image, label, (top[0], max(14, top[1] - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
        cv2.rectangle(image, (0, 0), (image.shape[1], 28), (25, 25, 25), -1)
        stable = last["stable"]["status"]
        text = f"t={time_s:5.1f}s | {frame.scoring.status} | stable: {stable}"
        cv2.putText(image, text, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        if analyzed:
            cv2.circle(image, (image.shape[1] - 14, 14), 6, (0, 200, 255), -1)
        return image


def draw_zone(image, center, footprint, zone, color):
    """Rover ayak izini ve (varsa) bırakma alanını çizer; dış kutunun sol üst köşesini döndürür."""
    cx, cy = center
    w, h = footprint
    cv2.rectangle(image, (cx - w // 2, cy - h // 2), (cx + w // 2, cy + h // 2), color, 2 if zone else 3)
    if zone:
        zw, zh = zone
        cv2.rectangle(image, (cx - zw // 2, cy - zh // 2), (cx + zw // 2, cy + zh // 2), color, 3)
        return cx - zw // 2, cy - zh // 2
    return cx - w // 2, cy - h // 2


def iterate_video(path, max_side=960):
    """Kareleri (zaman, görüntü) olarak verir; büyük videolar gösterim için küçültülür."""
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError("Video açılamadı.")
    fps = capture.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(fps) or fps <= 0:
        capture.release()
        raise ValueError("Video kare hızı okunamadı.")
    index = 0
    try:
        while True:
            ok, image = capture.read()
            if not ok:
                break
            scale = min(1.0, max_side / max(image.shape[:2]))
            if scale < 1.0:
                image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            yield index / fps, image, fps
            index += 1
    finally:
        capture.release()
