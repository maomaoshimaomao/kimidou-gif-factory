import unittest

from source_review import overview_indices, review_gaps


class OverviewTest(unittest.TestCase):
    def test_keeps_timeline_and_local_peaks_with_bounded_image_count(self):
        times = [i / 30 for i in range(1801)]
        scores = [0.0] * len(times)
        scores[711] = 2
        scores[1388] = 4
        indices = overview_indices(times, scores)
        self.assertEqual((indices[0], indices[-1]), (0, 1800))
        self.assertIn(711, indices)
        self.assertIn(1388, indices)
        self.assertLessEqual(len(indices), 35)
        self.assertLessEqual(max(times[b] - times[a] for a, b in zip(indices, indices[1:])), 4.1)

    def test_quiet_short_video_keeps_ends_without_repeating_frames(self):
        self.assertEqual(overview_indices([0.0, 0.05], [0.0, 0.0]), [0, 1])

    def test_hidden_change_between_overview_frames_creates_focus_hint(self):
        data = dict(times=[0, 0.6, 1.25, 2.0, 2.5, 3.125],
                    scores=[0, 0.5, 3.4, 1.2, 0, 7], overview_indices=[0, 5])
        self.assertEqual(review_gaps(data), [dict(start=0, end=3.125, peak=1.25)])
