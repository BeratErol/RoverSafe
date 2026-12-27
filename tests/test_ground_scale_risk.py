"""Metre ölçekli rover kutusu, risk katmanları ve çakışmayan ilk 3 aday."""

import unittest

import numpy as np

from roversafe.ground_scale import GroundScale, gsd_from_altitude
from roversafe.pipeline import process_frame
from roversafe.risk_overlay import fractions, render_risk, risk_layers, top_candidates


def rocky_scene():
    rng = np.random.default_rng(7)
    image = np.full((480, 640, 3), 120, dtype=np.uint8)
    for _ in range(40):  # dağınık "kayalar"
        y, x = rng.integers(0, 480), rng.integers(0, 640)
        image[max(0, y - 8):y + 8, max(0, x - 8):x + 8] = rng.integers(0, 255, (1, 1, 3))
    image[300:470, 20:300] = 120  # geniş düz alan
    return image


class GroundScaleTests(unittest.TestCase):
    def test_metres_are_converted_to_pixels(self):
        scale = GroundScale(0.05, drop_error_m=1.0)
        seg = scale.segmentation_config()
        self.assertEqual((seg.rover_width, seg.rover_height), (20, 14))  # 0,99 m ve 0,67 m
        self.assertEqual(seg.safety_margin, 24)  # 0,20 + 1,0 m
        self.assertEqual(scale.scoring_config().clearance_target, 40.0)
        self.assertLessEqual(seg.min_area, (20 + 48) * (14 + 48))
        with self.assertRaises(ValueError):
            GroundScale(0)

    def test_drop_error_makes_required_area_larger(self):
        small = GroundScale(0.05, drop_error_m=0).segmentation_config()
        large = GroundScale(0.05, drop_error_m=2).segmentation_config()
        self.assertLess(small.safety_margin, large.safety_margin)

    def test_gsd_from_altitude(self):
        self.assertAlmostEqual(gsd_from_altitude(10, 90, 1000), 0.02, places=6)


class RiskOverlayTests(unittest.TestCase):
    def test_layers_and_top_candidates(self):
        frame = process_frame(rocky_scene(), **GroundScale(0.05, drop_error_m=0.5).frame_options())
        layers = risk_layers(frame)
        self.assertGreater(fractions(layers)["rough"], 0.01)
        # Aday alanlar hiçbir eleme katmanında değildir.
        for mask in layers.values():
            self.assertFalse((mask & frame.candidates.candidate_mask).any())
        picks = top_candidates(frame, 3)
        self.assertEqual(picks[0]["center"], frame.scoring.best.center)
        self.assertEqual(len(picks), 3)
        for i, a in enumerate(picks):
            for b in picks[i + 1:]:
                ax, ay, aw, ah = a["margin_box"]
                self.assertTrue(abs(a["center"][0] - b["center"][0]) >= aw or abs(a["center"][1] - b["center"][1]) >= ah)
        self.assertEqual(render_risk(frame).shape, (480, 640, 3))


if __name__ == "__main__":
    unittest.main()
