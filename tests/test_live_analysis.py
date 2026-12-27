"""Canlı oynatma analizinin sıklığını, kutu taşımayı ve engel dışlamayı kontrol eder."""

from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from roversafe.landing_score import ScoringConfig
from roversafe.live_analysis import LiveAnalyzer, iterate_video
from roversafe.obstacle_detection import Obstacle, ObstacleConfig, ObstacleResult
from roversafe.pipeline import process_frame


def scene():
    rng = np.random.default_rng(5)
    image = rng.integers(0, 255, (60, 80, 3), dtype=np.uint8)
    image = cv2.resize(image, (640, 480), interpolation=cv2.INTER_NEAREST)
    image[180:330, 220:420] = (90, 110, 100)  # düz, engelsiz alan
    return image


class FakeDetector:
    """Düz alanın üstünde duran bir 'araç' bildirir."""
    config = ObstacleConfig()

    def detect(self, image):
        mask = np.zeros(image.shape[:2], dtype=bool)
        mask[170:340, 210:430] = True
        box = (210, 170, 220, 170)
        return ObstacleResult(mask, [Obstacle(5, "bus", .9, box, box)], 0.0, "fake", "0", "0", self.config)


class LiveAnalysisTests(unittest.TestCase):
    def test_obstacle_area_is_never_proposed(self):
        image = scene()
        free = process_frame(image, scoring_config=ScoringConfig())
        self.assertIsNotNone(free.scoring.best)
        x, y = free.scoring.best.center
        self.assertTrue(220 <= x < 420 and 180 <= y < 330)
        blocked = process_frame(image, scoring_config=ScoringConfig(), obstacle_detector=FakeDetector())
        if blocked.scoring.best is not None:
            x, y, w, h = blocked.scoring.best.footprint_box
            self.assertFalse(FakeDetector().detect(image).exclusion_mask[y:y + h, x:x + w].any())

    def test_analysis_rate_and_overlay_follow_camera(self):
        big = cv2.resize(scene(), (960, 720))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pan.avi"
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (640, 480))
            for step in range(20):
                writer.write(big[60:540, 40 + 4 * step:680 + 4 * step].copy())
            writer.release()
            analyzer = LiveAnalyzer(analyses_per_second=2)
            states = [analyzer.step(image, t)[1] for t, image, _ in iterate_video(path)]
        analyzed = [state.time_s for state in states if state.analyzed]
        self.assertEqual(analyzed, [0.0, 0.5, 1.0, 1.5])
        self.assertEqual(states[-1].consensus["status"], "confirmed")
        # İki analiz arasında kutu kamera hareketiyle sola kayar.
        self.assertLess(analyzer.overlay["center"][0], states[-1].consensus["center"][0])
        # Video sonu örnekleri yalnız onaylı önerilerden, zaman sırasıyla ve en fazla istenen sayıda seçilir.
        examples = analyzer.highlights(5)
        self.assertTrue(1 <= len(examples) <= 5)
        self.assertEqual([item["time_s"] for item in examples], sorted(item["time_s"] for item in examples))
        confirmed = {row["time_s"] for row in analyzer.timeline if row["stable"] == "confirmed"}
        self.assertTrue({item["time_s"] for item in examples} <= confirmed)
        self.assertEqual(examples[0]["image"].shape, (480, 640, 3))

    def test_invalid_rate_is_rejected(self):
        with self.assertRaises(ValueError):
            LiveAnalyzer(analyses_per_second=0)


if __name__ == "__main__":
    unittest.main()
