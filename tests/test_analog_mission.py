"""Analog saha DEM'inden görev hazırlamayı ve metre tabanlı kararı küçük sentetik kraterle kontrol eder."""

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import rasterio
from rasterio.transform import from_origin

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("prepare_cinder_lake_mission", ROOT / "scripts/prepare_cinder_lake_mission.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class AnalogMissionTests(unittest.TestCase):
    def test_crater_dem_mission_selects_flat_start_outside_crater(self):
        from roversafe.start_area_cli import run
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            n = 600
            yy, xx = np.mgrid[0:n, 0:n]
            distance = np.hypot(xx - 150, yy - 200) / 80
            z = np.where(distance < 1, -0.6 * (1 - distance ** 2), 0).astype("float32")
            with rasterio.open(root / "dem.tif", "w", driver="GTiff", height=n, width=n, count=1, dtype="float32",
                               crs="EPSG:32612", transform=from_origin(450000, 3900000, 0.02, 0.02)) as dst:
                dst.write(z[None])
            manifest = module.prepare(root / "dem.tif", root / "inputs", size_m=10, resolution_m=0.05,
                                      rover_profile=ROOT / "configs/rover_husky_a200.json")
            data = json.loads(manifest.read_text(encoding="utf-8"))
            self.assertEqual(data["rover"]["width_m"], 0.67)
            self.assertIn("doi:10.5066/P13W5FTZ", data["dataset_source"])
            report = run(manifest, root / "result")
            self.assertEqual(report["status"], "candidate_selected")
            x, y = report["best"]["center_pixel"]
            # Krater merkezi (3 m, 4 m) çevresindeki eğimli alan seçilmez.
            self.assertGreater(np.hypot(x * 0.05 - 3.0, y * 0.05 - 4.0), 1.6)
            self.assertLessEqual(report["best"]["max_slope_deg"], 10.0)

    def test_window_outside_dem_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            z = np.zeros((50, 50), dtype="float32")
            with rasterio.open(root / "dem.tif", "w", driver="GTiff", height=50, width=50, count=1, dtype="float32",
                               crs="EPSG:32612", transform=from_origin(0, 1, 0.02, 0.02), nodata=np.nan) as dst:
                dst.write(z[None])
            with self.assertRaises(ValueError):
                module.prepare(root / "dem.tif", root / "inputs", center=(100, 100), size_m=5)


if __name__ == "__main__":
    unittest.main()
