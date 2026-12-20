import unittest

from apply_continuity_revision import validate_interval


def clip(start, end, bvid="test"):
    return dict(start=start, end=end, bvid=bvid)


class RevisionIntervalTests(unittest.TestCase):
    def test_continuous_context_replaces_both_old_ranges(self):
        validate_interval(clip(57.4, 63.1), [clip(57.66, 58.6), clip(60.16, 61.87)], [clip(47, 50)])

    def test_losing_the_preceding_action_is_not_a_merge(self):
        with self.assertRaises(ValueError):
            validate_interval(clip(58.9, 63.1), [clip(57.66, 58.6), clip(60.16, 61.87)], [])

    def test_unrelated_accepted_event_cannot_be_swallowed(self):
        with self.assertRaises(ValueError):
            validate_interval(clip(57.4, 63.1), [clip(57.66, 58.6)], [clip(60.16, 61.87)])

    def test_no_cross_source_merge(self):
        with self.assertRaises(ValueError):
            validate_interval(clip(1, 8), [clip(2, 4), clip(5, 7, "another")], [])

    def test_longer_natural_context_can_replace_one_clip(self):
        validate_interval(clip(2.6, 5.3), [clip(3.1, 4.8)], [])


if __name__ == "__main__":
    unittest.main()
