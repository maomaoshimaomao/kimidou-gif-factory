"""A published event must not need an obsolete staged GIF to remain published."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image
import publish_batch as pub


class PublishedRetentionTests(unittest.TestCase):
    def test_archived_overlap_can_be_skipped_without_staging_media(self):
        with TemporaryDirectory() as td:
            base = Path(td).resolve()
            final = base / "final"
            final.mkdir()
            r = base / "review"
            r.mkdir()
            bv = "BV1Abcdefghi"
            filename = "2026-11-28_老吴TV_" + bv + "_01.gif"
            path = final / filename
            Image.new("RGB", (4, 4), "red").save(path)
            published = [dict(bvid=bv, filename=filename, start=1, end=5,
                              publisher="老吴TV")]
            for p, d in (
                (base / "catalog.json", {"videos": [dict(bvid=bv, uid=21084648, published="2026-11-28", duration=8)]}),
                (base / "published.json", published),
                (r / "records.json", {"clips": [dict(bvid=bv, start=2, end=3, gif=str(r/"retired.gif"), note="已审校")]})
            ):
                p.write_text(json.dumps(d), encoding="utf-8")
            with patch.object(pub, "BASE", base), patch.object(pub, "FINAL", final):
                pub.main()
            self.assertEqual(json.loads((base / "published.json").read_text(encoding="utf-8")), published)


if __name__ == "__main__":
    unittest.main()
