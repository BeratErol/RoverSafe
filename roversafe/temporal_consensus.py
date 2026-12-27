"""Kayıtlı videoda kareler arası hizalama ve kararlı başlangıç alanı önerisi.

Her kare bağımsız puanlanır. Bu modül ardışık kareleri ORB + RANSAC ile hizalar,
önceki öneriyi yeni kareye taşır ve bir öneriyi ancak yeterli sayıda ardışık karede
aynı yerde desteklendiğinde "confirmed" sayar. Dünya koordinatında takip/SLAM değildir;
hizalama yalnız görüntü düzlemindeki kamera hareketini telafi eder.
"""

from dataclasses import asdict, dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class ConsensusConfig:
    min_support: int = 3  # Onay için gereken ardışık destekleyen kare sayısı.
    max_misses: int = 2  # Onaylı öneri bu kadar desteksiz kareden sonra düşer.
    match_radius_px: float | None = None  # Verilmezse ayak izi köşegeninin yarısı.
    orb_features: int = 1000
    min_inliers: int = 15
    max_side: int = 640  # Hizalama için küçültülmüş en uzun kenar.

    def __post_init__(self):
        for name in ("min_support", "max_misses", "orb_features", "min_inliers", "max_side"):
            value = getattr(self, name)
            if type(value) is not int or value < (0 if name == "max_misses" else 1):
                raise ValueError(f"{name} pozitif tam sayı olmalı.")
        if self.match_radius_px is not None and not (self.match_radius_px > 0):
            raise ValueError("match_radius_px pozitif olmalı.")


class FrameAligner:
    """Önceki kareden yeni kareye 3x3 homografi tahmin eder."""

    def __init__(self, config: ConsensusConfig):
        self.config = config
        self.orb = cv2.ORB_create(config.orb_features)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self.previous = None

    def _features(self, image_bgr):
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY) if image_bgr.ndim == 3 else image_bgr
        scale = min(1.0, self.config.max_side / max(gray.shape[:2]))
        if scale < 1.0:
            gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        keypoints, descriptors = self.orb.detectAndCompute(gray, None)
        return keypoints, descriptors, scale

    def update(self, image_bgr):
        """Önceki → yeni kare homografisini ve hizalama bilgisini döndürür."""
        current = self._features(image_bgr)
        previous, self.previous = self.previous, current
        if previous is None:
            return None, {"ok": False, "reason": "first_frame", "inliers": 0}
        (kp0, des0, s0), (kp1, des1, s1) = previous, current
        if des0 is None or des1 is None or len(kp0) < 4 or len(kp1) < 4:
            return None, {"ok": False, "reason": "too_few_features", "inliers": 0}
        matches = self.matcher.match(des0, des1)
        if len(matches) < self.config.min_inliers:
            return None, {"ok": False, "reason": "too_few_matches", "inliers": 0}
        src = np.float32([kp0[m.queryIdx].pt for m in matches]) / s0
        dst = np.float32([kp1[m.trainIdx].pt for m in matches]) / s1
        homography, mask = cv2.findHomography(src, dst, cv2.RANSAC, 4.0 / min(s0, s1))
        inliers = int(mask.sum()) if mask is not None else 0
        if homography is None or inliers < self.config.min_inliers:
            return None, {"ok": False, "reason": "too_few_inliers", "inliers": inliers}
        shift = float(np.hypot(homography[0, 2], homography[1, 2]))
        height, width = image_bgr.shape[:2]
        scale = float(np.sqrt(abs(np.linalg.det(homography[:2, :2]))))
        # Seyrek veya alakasız karelerde RANSAC dejenere çözüm verebilir; bunlar hizalama sayılmaz.
        if not (0.5 <= scale <= 2.0) or shift > max(height, width) \
                or np.abs(homography[2, :2]).max() > 2e-3 or inliers < 0.1 * len(matches):
            return None, {"ok": False, "reason": "implausible_motion", "inliers": inliers}
        return homography, {"ok": True, "reason": None, "inliers": inliers, "translation_px": round(shift, 2)}


def _transform(point, homography):
    x, y = point
    vector = homography @ np.array([x, y, 1.0])
    if abs(vector[2]) < 1e-9:
        return None
    return float(vector[0] / vector[2]), float(vector[1] / vector[2])


@dataclass
class _Track:
    center: tuple[float, float]
    footprint: tuple[int, int]
    support: int
    misses: int = 0


class TemporalConsensus:
    """Kare önerilerini histerezisle birleştirir; tek karelik sıçramaları onaylamaz."""

    def __init__(self, config: ConsensusConfig | None = None):
        self.config = config or ConsensusConfig()
        self.aligner = FrameAligner(self.config)
        self.track: _Track | None = None
        self.confirmed = False
        self.switches = 0
        self.confirmed_frames = 0
        self.last_confirmed = None
        self._previous_raw = None
        self._previous_stable = None
        self.raw_jitter = []
        self.stable_jitter = []

    def _radius(self, footprint):
        if self.config.match_radius_px is not None:
            return self.config.match_radius_px
        return 0.5 * float(np.hypot(*footprint))

    def update(self, image_bgr, best, frame_index):
        homography, alignment = self.aligner.update(image_bgr)
        shape = image_bgr.shape[:2]
        raw = (float(best.center[0]), float(best.center[1])) if best is not None else None
        if homography is not None and raw is not None and self._previous_raw is not None:
            # Kamera hareketi çıkarıldıktan sonra ardışık önerilerin kayması.
            moved_raw = _transform(self._previous_raw, homography)
            if moved_raw is not None:
                self.raw_jitter.append(float(np.hypot(raw[0] - moved_raw[0], raw[1] - moved_raw[1])))
        previous_stable = _transform(self._previous_stable, homography) \
            if homography is not None and self._previous_stable is not None else None
        if self.track is not None:
            moved = _transform(self.track.center, homography) if homography is not None else None
            if homography is None and alignment["reason"] != "first_frame":
                # Hizalama yoksa konum taşınamaz; onaylı öneri korunmaz.
                self._reset()
            elif moved is None or not (0 <= moved[0] < shape[1] and 0 <= moved[1] < shape[0]):
                self._reset()
            else:
                self.track.center = moved
        if best is not None:
            center = (float(best.center[0]), float(best.center[1]))
            footprint = (int(best.footprint_box[2]), int(best.footprint_box[3]))
            if self.track is not None and np.hypot(center[0] - self.track.center[0],
                                                   center[1] - self.track.center[1]) <= self._radius(footprint):
                self.track.support += 1
                self.track.misses = 0
                # Onaylı merkez yavaş güncellenir; tek karelik gürültü öneriyi kaydırmaz.
                weight = 0.3 if self.confirmed else 0.5
                self.track.center = tuple((1 - weight) * a + weight * b for a, b in zip(self.track.center, center))
                self.track.footprint = footprint
            elif self.track is not None and self.confirmed:
                self.track.misses += 1
            else:
                self.track = _Track(center, footprint, support=1)
                self.confirmed = False
        elif self.track is not None:
            self.track.misses += 1
        if self.track is not None and self.track.misses > self.config.max_misses:
            self._reset()
        if self.track is not None and not self.confirmed and self.track.support >= self.config.min_support:
            self.confirmed = True
            self.switches += self.last_confirmed is not None
        if self.confirmed:
            self.confirmed_frames += 1
            self.last_confirmed = {"frame_index": frame_index,
                                   "center": [round(v, 1) for v in self.track.center],
                                   "footprint_px": list(self.track.footprint), "support": self.track.support}
        status = "confirmed" if self.confirmed else ("tentative" if self.track is not None else "none")
        if self.confirmed and previous_stable is not None:
            self.stable_jitter.append(float(np.hypot(self.track.center[0] - previous_stable[0],
                                                     self.track.center[1] - previous_stable[1])))
        self._previous_raw = raw
        self._previous_stable = self.track.center if self.confirmed else None
        return {"status": status,
                "center": [round(v, 1) for v in self.track.center] if self.track else None,
                "footprint_px": list(self.track.footprint) if self.track else None,
                "support": self.track.support if self.track else 0,
                "misses": self.track.misses if self.track else 0,
                "alignment": alignment}

    def _reset(self):
        self.track = None
        self.confirmed = False

    def summary(self, processed_frames):
        return {"method": "orb_ransac_homography_hysteresis", "config": asdict(self.config),
                "confirmed_frames": self.confirmed_frames,
                "confirmed_ratio": self.confirmed_frames / processed_frames if processed_frames else 0.0,
                "confirmed_switches": self.switches,
                "final_status": "confirmed" if self.confirmed else ("tentative" if self.track else "none"),
                "last_confirmed": self.last_confirmed,
                "raw_jitter_px_median": float(np.median(self.raw_jitter)) if self.raw_jitter else None,
                "stable_jitter_px_median": float(np.median(self.stable_jitter)) if self.stable_jitter else None,
                "jitter_pairs": {"raw": len(self.raw_jitter), "stable": len(self.stable_jitter)},
                "interpretation": "Image-plane stabilization of per-frame proposals; not world-coordinate tracking or SLAM."}
