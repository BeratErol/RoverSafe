"""Görüntü ölçeğini (metre/piksel) rover ayak izine ve bırakma payına çevirir.

Kuşbakışı görüntüde bir pikselin yerde kaç metreye karşılık geldiği (GSD) biliniyorsa,
rover'ın gerçek boyutu, çevre güvenlik payı ve drone'un bırakma hassasiyeti piksel cinsine
çevrilir. Böylece "rover'a yetecek büyüklükte alan" piksel varsayımıyla değil, metreyle aranır.

Varsayılanlar Husky A200 referans ölçüleridir (configs/rover_husky_a200.json). Bırakma hatası
payı (`drop_error_m`) bir proje varsayımıdır: drone'un rover'ı hedef noktadan bu kadar sapmayla
bırakabileceği kabul edilir ve aday alan bu sapmayı da karşılayacak kadar geniş olmalıdır.
"""

from dataclasses import dataclass, replace
from math import ceil, isfinite, radians, tan

from roversafe.landing_score import ScoringConfig
from roversafe.segmentation import SegmentationConfig


@dataclass(frozen=True)
class GroundScale:
    metres_per_pixel: float
    rover_length_m: float = 0.99
    rover_width_m: float = 0.67
    safety_margin_m: float = 0.20
    drop_error_m: float = 1.0
    clearance_target_m: float = 2.0

    def __post_init__(self):
        for name in self.__dataclass_fields__:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value < 0:
                raise ValueError(f"{name} negatif olmayan sonlu bir sayı olmalı.")
        if min(self.metres_per_pixel, self.rover_length_m, self.rover_width_m, self.clearance_target_m) <= 0:
            raise ValueError("Ölçek, rover boyutları ve boşluk hedefi pozitif olmalı.")

    def pixels(self, metres):
        return max(1, int(ceil(metres / self.metres_per_pixel - 1e-9)))

    @property
    def margin_m(self):
        """Ayak izinin her yanında aranan toplam pay: güvenlik payı + bırakma hatası."""
        return self.safety_margin_m + self.drop_error_m

    def segmentation_config(self, base=None):
        base = base if base is not None else SegmentationConfig()
        width, height = self.pixels(self.rover_length_m), self.pixels(self.rover_width_m)
        margin = self.pixels(self.margin_m) if self.margin_m > 0 else 0
        footprint = (width + 2 * margin) * (height + 2 * margin)
        return replace(base, rover_width=width, rover_height=height, safety_margin=margin,
                       min_area=min(base.min_area, footprint))

    def scoring_config(self, base=None):
        base = base if base is not None else ScoringConfig()
        return replace(base, clearance_target=float(self.pixels(self.clearance_target_m)))

    def frame_options(self):
        """`process_frame` için ölçekli ayarlar."""
        return {"segmentation_config": self.segmentation_config(), "scoring_config": self.scoring_config()}

    def describe(self):
        return {"metres_per_pixel": self.metres_per_pixel,
                "rover_m": [self.rover_length_m, self.rover_width_m],
                "rover_px": [self.pixels(self.rover_length_m), self.pixels(self.rover_width_m)],
                "safety_margin_m": self.safety_margin_m, "drop_error_m": self.drop_error_m,
                "margin_px": self.pixels(self.margin_m) if self.margin_m > 0 else 0}


def gsd_from_altitude(altitude_m, horizontal_fov_deg, image_width_px):
    """Tepeden bakan iğne deliği kamerada görüntü merkezindeki yaklaşık metre/piksel."""
    if not altitude_m > 0 or not 0 < horizontal_fov_deg < 180 or not image_width_px > 0:
        raise ValueError("İrtifa, görüş açısı ve görüntü genişliği pozitif olmalı.")
    return 2 * altitude_m * tan(radians(horizontal_fov_deg) / 2) / image_width_px
