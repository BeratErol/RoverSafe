"""Eğik açılı karelerde ufkun üstündeki gökyüzünü aday alanlardan çıkarır.

RoverSafe tepeden (nadir) drone görüntüsü için tasarlanmıştır. Eğik çekilmiş videolarda
gökyüzü düz ve kenarsız göründüğünden klasik doku puanı onu "uygun alan" sanabilir.
Bu koruma yalnız üst kenara bağlı, geniş ve gökyüzü renginde bölgeleri dışlar; tepeden
görüntüde genellikle hiçbir şey dışlamaz. Bir anlamsal model değildir.
"""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class SkyGuardResult:
    mask: np.ndarray  # bool, gökyüzü olarak dışlanan pikseller
    fraction: float
    oblique_view: bool


def detect_sky(image_bgr, *, min_fraction=0.05, min_top_coverage=0.5) -> SkyGuardResult:
    height, width = image_bgr.shape[:2]
    hsv = cv2.cvtColor(cv2.GaussianBlur(image_bgr, (5, 5), 0), cv2.COLOR_BGR2HSV)
    hue, saturation, value = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    blue_sky = (hue >= 90) & (hue <= 135) & (saturation >= 25) & (value >= 120)
    clouds = (saturation < 25) & (value >= 230)
    candidate = (blue_sky | clouds).astype(np.uint8)
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    count, labels = cv2.connectedComponents(candidate, connectivity=4)
    mask = np.zeros((height, width), dtype=bool)
    for label in set(np.unique(labels[0])) - {0}:
        component = labels == label
        rows = np.nonzero(component.any(axis=1))[0]
        # Gökyüzü üst kenarı geniş ölçüde kaplar ve görüntünün üst yarısında yoğunlaşır.
        if component[0].mean() >= min_top_coverage and np.nonzero(component)[0].mean() < 0.5 * height \
                and rows.max() < 0.9 * height:
            mask |= component
    fraction = float(mask.mean())
    if fraction < min_fraction:
        mask[:] = False
        fraction = 0.0
    else:
        mask = cv2.dilate(mask.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
        fraction = float(mask.mean())
    return SkyGuardResult(mask, fraction, fraction > 0)


def detect_shadow(image_bgr, *, relative=0.5, absolute=30, min_fraction=0.01) -> SkyGuardResult:
    """Görüntünün geri kalanına göre çok karanlık (gölgede kalmış) alanları döndürür.

    Gölge altındaki zemin görünmez; düz ve dokusuz göründüğü için klasik puan onu
    "temiz alan" sanabilir. Helikopter veya kaya gölgeleri bilinmeyen zemin sayılır.
    """
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY) if image_bgr.ndim == 3 else image_bgr
    gray = cv2.GaussianBlur(gray, (7, 7), 0)
    # Referans parlaklık: aydınlık zeminin üst yüzdeliği; gölge karenin çoğunu kaplasa da kayma olmaz.
    reference = float(np.percentile(gray, 90))
    threshold = max(absolute, relative * reference)
    mask = gray < threshold
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.dilate(mask, np.ones((9, 9), np.uint8)).astype(bool)
    fraction = float(mask.mean())
    if fraction < min_fraction or fraction > 0.9:
        # Çok küçük lekeler gürültüdür; neredeyse tamamı karanlık kare için göreli eşik anlamsızdır.
        return SkyGuardResult(np.zeros_like(mask), 0.0, False)
    return SkyGuardResult(mask, fraction, True)
