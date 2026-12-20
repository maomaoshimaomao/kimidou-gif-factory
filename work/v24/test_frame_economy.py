"""Checks for lightweight V24 review and conservative GIF frame thinning."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
from compact_gif import adaptive_schedule, frame_schedule
from review_media import make_export_packets


class FrameEconomy(unittest.TestCase):
    def test_quiet_frames_fall_but_small_fast_paw_and_time_remain(self):
        base = Image.new("RGB", (144, 144), (50, 50, 50))
        frames = [base.copy() for _ in range(30)]
        ImageDraw.Draw(frames[14]).rectangle((42, 42, 49, 49), fill="white")
        boundaries = [round(i * 1_000_000 / 30) for i in range(31)]
        # A one-frame excursion can fall between two uniform 15fps samples.
        indices, holds = adaptive_schedule(frames, boundaries, 15)
        self.assertEqual((indices[0], indices[-1]), (0, 29))
        self.assertIn(14, indices)
        self.assertLess(len(indices), 15)
        self.assertEqual(sum(holds), 1000)
        self.assertTrue(all(h > 0 for h in holds))

    def test_continuous_large_motion_keeps_uniform_budget(self):
        frames = [
            Image.new("RGB", (144, 144), (30 if i % 2 else 200,) * 3)
            for i in range(16)
        ]
        indices, holds = adaptive_schedule(frames, [i * 67_000 for i in range(17)], 15)
        self.assertEqual(indices, list(range(16)))
        self.assertEqual(sum(holds), 1070)
        self.assertEqual(holds, frame_schedule([i * 67_000 for i in range(17)], 15)[1])

    def test_mp4_anchors_keep_full_decode_and_all_gif_frames(self):
        photo = Image.new("RGB", (12, 12))
        def seq(n, fps):
            return ((i, i / fps, photo) for i in range(n))
        import tempfile
        with tempfile.TemporaryDirectory() as root:
            with patch("review_media._gif_frames", return_value=seq(12, 15)), \
                 patch("review_media._mp4_frames", return_value=seq(60, 30)):
                evidence = make_export_packets(
                    Path("clip.gif"), Path("preview.mp4"), Path(root), mp4_mode="anchors"
                )
            self.assertEqual(evidence["gif"]["review_frames"], 12)
            self.assertEqual(evidence["mp4"]["frames"], 60)
            self.assertLess(evidence["mp4"]["review_frames"], 16)
            self.assertEqual(evidence["mp4"]["review_indices"][-1], 59)


if __name__ == "__main__":
    unittest.main()
