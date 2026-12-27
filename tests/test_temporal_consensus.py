"""Kareler arası hizalama ve kararlı öneri histerezisini kontrol eder."""

import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import cv2
import numpy as np

from roversafe.temporal_consensus import ConsensusConfig, TemporalConsensus


def textured_scene(seed=3, size=(600, 800)):
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 255, (size[0] // 8, size[1] // 8, 3), dtype=np.uint8)
    scene = cv2.resize(base, (size[1], size[0]), interpolation=cv2.INTER_NEAREST)
    return cv2.GaussianBlur(scene, (3, 3), 0)


def crop(scene, dx, dy, width=320, height=240):
    return scene[100 + dy:100 + dy + height, 100 + dx:100 + dx + width].copy()


def proposal(x, y, width=40, height=30):
    return SimpleNamespace(center=(x, y), footprint_box=(x - width // 2, y - height // 2, width, height))


class TemporalConsensusTests(unittest.TestCase):
    def test_camera_motion_is_compensated_and_proposal_confirmed(self):
        scene = textured_scene()
        consensus = TemporalConsensus(ConsensusConfig(min_support=3))
        statuses = []
        for step in range(6):
            dx, dy = 6 * step, 3 * step
            # Sahnedeki aynı nokta: kamera kaydıkça görüntü koordinatı ters yönde kayar.
            result = consensus.update(crop(scene, dx, dy), proposal(160 - dx, 120 - dy), step)
            statuses.append(result["status"])
        self.assertEqual(statuses[:3], ["tentative", "tentative", "confirmed"])
        self.assertTrue(all(status == "confirmed" for status in statuses[2:]))
        self.assertTrue(result["alignment"]["ok"])
        self.assertLess(np.hypot(result["center"][0] - 130, result["center"][1] - 105), 4)
        self.assertEqual(consensus.summary(6)["confirmed_switches"], 0)

    def test_single_frame_jump_does_not_replace_confirmed_proposal(self):
        scene = textured_scene()
        consensus = TemporalConsensus(ConsensusConfig(min_support=2, max_misses=1))
        for step in range(3):
            consensus.update(crop(scene, 0, 0), proposal(100, 100), step)
        jumped = consensus.update(crop(scene, 0, 0), proposal(260, 200), 3)
        self.assertEqual(jumped["status"], "confirmed")
        self.assertEqual(jumped["center"], [100.0, 100.0])
        back = consensus.update(crop(scene, 0, 0), proposal(102, 100), 4)
        self.assertEqual(back["status"], "confirmed")
        self.assertEqual(back["misses"], 0)

    def test_persistent_absence_or_lost_alignment_drops_confirmation(self):
        scene = textured_scene()
        consensus = TemporalConsensus(ConsensusConfig(min_support=2, max_misses=1))
        for step in range(2):
            consensus.update(crop(scene, 0, 0), proposal(100, 100), step)
        self.assertEqual(consensus.update(crop(scene, 0, 0), None, 2)["status"], "confirmed")
        self.assertEqual(consensus.update(crop(scene, 0, 0), None, 3)["status"], "none")
        for step in range(4, 6):
            consensus.update(crop(scene, 0, 0), proposal(100, 100), step)
        blank = np.zeros((240, 320, 3), dtype=np.uint8)
        lost = consensus.update(blank, proposal(100, 100), 6)
        self.assertFalse(lost["alignment"]["ok"])
        self.assertEqual(lost["status"], "tentative")
        self.assertEqual(consensus.summary(7)["final_status"], "tentative")

    def test_invalid_config_is_rejected(self):
        with self.assertRaises(ValueError):
            ConsensusConfig(min_support=0)
        with self.assertRaises(ValueError):
            ConsensusConfig(match_radius_px=-1)

    def test_video_records_consensus_per_frame_and_summary(self):
        from roversafe.landing_score import ScoringConfig
        from roversafe.segmentation import SegmentationConfig
        from roversafe.terrain_analysis import TerrainConfig
        from roversafe.video import process_video
        options = {"terrain_config": TerrainConfig(window_size=3),
                   "segmentation_config": SegmentationConfig(min_area=1, opening_size=1, rover_width=3,
                                                             rover_height=3, safety_margin=0),
                   "scoring_config": ScoringConfig()}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input.avi"
            writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
            for index in range(4):
                writer.write(np.full((48, 64, 3), 100 + index, dtype=np.uint8))
            writer.release()
            summary = process_video(source, root / "out", options=options)
            records = [json.loads(line) for line in (root / "out/frames.jsonl").read_text().splitlines()]
            self.assertTrue(all("consensus" in row for row in records))
            self.assertEqual(summary["temporal_consensus"]["method"], "orb_ransac_homography_hysteresis")
            self.assertFalse(summary["tracking_applied"])


if __name__ == "__main__":
    unittest.main()
