from pathlib import Path
import unittest

import av

from render_cycle import indexed_frames, prepare_clip


ORIGINAL = (
    Path(__file__).resolve().parents[1]
    / "v24/production_batch/resume_round19/raw/BV1cNHe6WEqE.mp4"
)


@unittest.skipUnless(ORIGINAL.is_file(), "Retained source original is unavailable")
class IndexedClipTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with av.open(str(ORIGINAL)) as container:
            cls.times = [float(frame.pts * frame.time_base) for frame in container.decode(video=0)]
        cls.start = cls.times[1052] + 0.003
        cls.end = cls.times[1144] + 0.008
        cls.crop = [0, 375, 720, 1075]
        cls.baseline = prepare_clip(ORIGINAL, cls.start, cls.end, cls.crop)

    def check_output(self, times):
        rows, images, size = prepare_clip(
            ORIGINAL, self.start, self.end, self.crop, native_timestamps=times
        )
        old_rows, old_images, old_size = self.baseline
        self.assertEqual(rows, old_rows)
        self.assertEqual(size, old_size)
        self.assertEqual([i.tobytes() for i in images], [i.tobytes() for i in old_images])

    def test_indexed_seek_keeps_absolute_native_indices_and_crops(self):
        iterator = indexed_frames(ORIGINAL, self.times, self.start, self.end)
        try:
            index, _, timestamp = next(iterator)
            self.assertEqual((index, timestamp), (1052, self.times[1052]))
        finally:
            iterator.close()
        self.check_output(self.times)

    def test_index_disagreement_after_seek_falls_back_to_source(self):
        stale = self.times.copy()
        stale[1090] += 0.007
        self.check_output(stale)

    def test_short_index_falls_back_to_source(self):
        self.check_output(self.times[:1060])


if __name__ == "__main__":
    unittest.main()
