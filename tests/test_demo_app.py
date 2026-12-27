"""Sunum arayüzünün fotoğraf ve canlı video bölümlerinin hatasız çalıştığını kontrol eder."""

from importlib.util import find_spec
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipIf(find_spec("streamlit") is None, "İsteğe bağlı streamlit yok")
class DemoAppTests(unittest.TestCase):
    def run_app(self, steps):
        from streamlit.testing.v1 import AppTest
        runs = ROOT / "outputs/app_runs"
        before = set(runs.iterdir()) if runs.exists() else set()
        try:
            app = AppTest.from_file(str(ROOT / "demo_app.py"), default_timeout=300).run()
            self.assertFalse(app.exception)
            self.assertEqual([tab.label for tab in app.tabs], ["Canlı video (Mars)", "Fotoğraf analizi (Mars benzeri)",
                                                              "Dünya örneği", "Derin öğrenme"])
            steps(app)
        finally:
            for path in (set(runs.iterdir()) if runs.exists() else set()) - before:
                shutil.rmtree(path)

    @unittest.skipUnless(any((ROOT / "data/samples/mars").glob("*.png")), "Mars örnekleri yok")
    def test_photo_section_runs_on_mars_samples(self):
        def steps(app):
            app.button(key="run_image").click().run()
            self.assertFalse(app.exception)
            self.assertIn("Karar", [metric.label for metric in app.metric])
            app.button(key="run_all").click().run()
            self.assertFalse(app.exception)
        self.run_app(steps)

    @unittest.skipUnless(any((ROOT / "data/samples/earth").glob("*.png")), "Dünya örnekleri yok")
    def test_earth_section_runs_on_samples(self):
        def steps(app):
            app.button(key="earth_run_image").click().run()
            self.assertFalse(app.exception)
            self.assertIn("Karar", [metric.label for metric in app.metric])
        self.run_app(steps)

    @unittest.skipUnless(any((ROOT / "data/samples/potsdam").glob("*.png"))
                         and (ROOT / "outputs/dense_aerial_joint/surface_dense.pth").is_file(),
                         "Potsdam örnekleri veya eğitilmiş model yok")
    def test_potsdam_comparison_runs(self):
        def steps(app):
            app.button(key="potsdam_compare").click().run()
            self.assertFalse(app.exception)
            self.assertIn("**Potsdam 1: düz çatı ve cadde**", [item.value for item in app.markdown])
            app.button(key="potsdam_run_all").click().run()
            self.assertFalse(app.exception)
            rows = [item.value for item in app.markdown if item.value.startswith("**Potsdam")]
            self.assertEqual(len(rows), len(list((ROOT / "data/samples/potsdam").glob("*.png"))))
        self.run_app(steps)

    def test_live_section_plays_and_shows_examples(self):
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "pan.avi"
            rng = np.random.default_rng(3)
            big = cv2.resize(rng.integers(0, 255, (72, 96, 3), dtype=np.uint8), (960, 720),
                             interpolation=cv2.INTER_NEAREST)
            big[200:420, 300:600] = (90, 110, 100)
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 8, (640, 480))
            for step in range(24):
                writer.write(big[80:560, 40 + 3 * step:680 + 3 * step].copy())
            writer.release()

            def steps(app):
                app.select_slider[0].set_value(2.0).run()
                app.button(key="run_live").click().run()
                self.assertFalse(app.exception)
                self.assertTrue(any("analiz yapıldı" in item.value for item in app.success))
                self.assertIn("Uygun alan örnekleri", [item.value for item in app.subheader])

            with mock.patch.dict("os.environ", {"ROVERSAFE_DEMO_VIDEO": str(video)}):
                self.run_app(steps)


if __name__ == "__main__":
    unittest.main()
