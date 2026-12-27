"""Mars videosundan iniş karelerinin sabit kuralla çıkarıldığını kontrol eder."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from prepare_mars_demo import cruise_frame_count  # noqa: E402


class MarsDemoTests(unittest.TestCase):
    def test_landing_frames_are_cut_at_first_non_cruise_frame(self):
        frames = [{"imageid": f"HNM_{i}_LUJ"} for i in range(5)] + [{"imageid": "HNM_5_A0J"}, {"imageid": "HNM_6_LUJ"}]
        self.assertEqual(cruise_frame_count({"frames": frames}), 5)
        self.assertEqual(cruise_frame_count({"frames": frames[:3]}), 3)


if __name__ == "__main__":
    unittest.main()
