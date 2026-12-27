"""DEM doğrulamasında güvenli hücre ve kutu kontrolü."""

from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from evaluate_cinder_lake import base_rate, box_fraction, safe_cells  # noqa: E402

PROFILE = {"max_slope_deg": 10.0, "max_roughness_m": 0.02, "max_step_m": 0.05}


class CinderValidationTests(unittest.TestCase):
    def test_flat_is_safe_and_rock_is_not(self):
        z = np.zeros((80, 80), dtype=np.float32)
        z[30:40, 30:40] = 0.3  # 30 cm kaya
        safe = safe_cells(z, 0.05, PROFILE)
        self.assertTrue(safe[60:75, 60:75].all())
        self.assertFalse(safe[35, 28:32].any())  # kaya kenarı (basamak) güvensiz
        integral = cv2.integral(safe.astype(np.uint8), sdepth=cv2.CV_64F)
        self.assertEqual(box_fraction(integral, (60, 60, 10, 10)), 1.0)
        self.assertLess(box_fraction(integral, (28, 28, 14, 14)), 1.0)
        self.assertLess(box_fraction(integral, (75, 75, 10, 10)), 1.0)  # görüntü dışı güvensiz
        self.assertLess(base_rate(safe, 10, 10), 1.0)


if __name__ == "__main__":
    unittest.main()
