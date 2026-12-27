"""Eğik açılı karelerde gökyüzü korumasını ve tepeden görüntüde etkisizliğini kontrol eder."""

import unittest

import numpy as np

from roversafe.landing_score import ScoringConfig
from roversafe.pipeline import process_frame
from roversafe.sky_guard import detect_sky


def oblique_frame():
    image = np.zeros((240, 320, 3), dtype=np.uint8)
    image[:110] = (235, 170, 90)  # BGR açık mavi gökyüzü
    image[:30, 40:140] = (245, 245, 245)  # bulut
    rng = np.random.default_rng(1)
    image[110:] = rng.integers(40, 120, (130, 320, 3), dtype=np.uint8)  # dokulu zemin
    image[170:230, 100:220] = (70, 90, 80)  # düz zemin yaması
    return image


class SkyGuardTests(unittest.TestCase):
    def test_sky_connected_to_top_is_excluded(self):
        result = detect_sky(oblique_frame())
        self.assertTrue(result.oblique_view)
        self.assertTrue(result.mask[:100].all())
        self.assertFalse(result.mask[150:].any())

    def test_top_down_ground_is_untouched(self):
        rng = np.random.default_rng(2)
        image = rng.integers(40, 140, (240, 320, 3), dtype=np.uint8)
        image[:, :120] = (60, 110, 70)
        result = detect_sky(image)
        self.assertFalse(result.oblique_view)
        self.assertFalse(result.mask.any())

    def test_proposal_never_lands_in_sky(self):
        image = oblique_frame()
        frame = process_frame(image, scoring_config=ScoringConfig())
        self.assertTrue(frame.settings["sky_guard"]["oblique_view"])
        if frame.scoring.best is not None:
            self.assertGreater(frame.scoring.best.center[1], 110)
        unguarded = process_frame(image, scoring_config=ScoringConfig(), sky_guard=False)
        self.assertFalse(unguarded.settings["sky_guard"]["enabled"])


if __name__ == "__main__":
    unittest.main()


class ShadowGuardTests(unittest.TestCase):
    def test_dark_shadow_is_excluded_and_never_proposed(self):
        from roversafe.sky_guard import detect_shadow
        rng = np.random.default_rng(3)
        image = rng.integers(120, 200, (240, 320, 3), dtype=np.uint8)  # dokulu, aydınlık zemin
        image[60:200, 80:260] = (12, 12, 12)  # düz ve karanlık gölge
        result = detect_shadow(image)
        self.assertTrue(result.oblique_view)
        self.assertTrue(result.mask[80:180, 100:240].all())
        frame = process_frame(image, scoring_config=ScoringConfig())
        if frame.scoring.best is not None:
            x, y, w, h = frame.scoring.best.footprint_box
            self.assertFalse(result.mask[y:y + h, x:x + w].all())
            self.assertFalse((60 <= frame.scoring.best.center[1] < 200) and (80 <= frame.scoring.best.center[0] < 260))

    def test_uniformly_lit_ground_has_no_shadow(self):
        from roversafe.sky_guard import detect_shadow
        image = np.full((120, 160, 3), 140, dtype=np.uint8)
        self.assertFalse(detect_shadow(image).oblique_view)
