"""Regression: empty/list partial-file records must not interrupt cleanup bookkeeping."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cleanup_completed_batch as c


class CleanupReceiptTests(unittest.TestCase):
    def test_named_round_does_not_touch_active_batch(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            final = base / 'final'
            final.mkdir()
            c.save(base/'published.json', [])
            c.save(base/'catalog.json', {'videos': [{'bvid': 'done', 'raw': None}]})
            c.save(base/'coverage.json', {'coverage': [{'bvid': 'done'}]})
            for n, bv in [(11, 'done'), (12, 'active')]:
                d = base/f'resume_round{n}'
                d.mkdir()
                c.save(d/'verified_catalog.json', {'videos': [{'bvid': bv}], **({'acquisition_completed_utc': 'done'} if n == 11 else {})})
                review = base/f'resume{n}_review_root'
                review.mkdir()
                c.save(review/'records.json', {'videos': {bv: {}}, 'clips': []})
                (review/'packet.jpg').write_bytes(b'packet')
            with patch.object(c, 'BASE', base), patch.object(c, 'FINAL', final):
                plan, _, _, _, rounds = c.inventory([11])
                self.assertEqual([Path(x['path']).parent.name for x in plan], ['resume11_review_root'])
                self.assertEqual([x.parent.name for x in rounds], ['resume_round11'])
                with self.assertRaises(ValueError):
                    c.inventory([12])
                with self.assertRaises(ValueError):
                    c.inventory()

    def fixture(self, tmp):
        base = Path(tmp).resolve()
        folder = base / "resume_round9"
        folder.mkdir()
        incomplete = folder / "incomplete"
        incomplete.mkdir()
        part = incomplete / "sample.part"
        part.write_bytes(b"partial")
        target = dict(path=str(part), kind="failed_partial_download", bvid="BVtest", bytes=7)
        master = {"videos": []}
        coverage = {}
        data = {"videos": [], "missing": [
            {"bvid": "BVempty", "retained_incomplete": []},
            {"bvid": "BVtest", "retained_incomplete": [str(part)]},
        ]}
        rounds = {folder / "verified_catalog.json": data}
        return base, part, target, master, coverage, rounds

    def test_list_record_bookkeeping_after_unlink(self):
        with TemporaryDirectory() as tmp:
            base, part, target, master, coverage, rounds = self.fixture(tmp)
            with patch.object(c, "BASE", base), patch.object(c, "FINAL", base/"final"), \
                 patch.object(c, "inventory", return_value=([target], master, coverage, [], rounds)):
                c.main(True)
            self.assertFalse(part.exists())
            row = c.read(next(iter(rounds)))["missing"][1]
            self.assertIn(str(part), row["former_incomplete"])
            self.assertEqual(row["incomplete_retention"], "deleted_failed_partial")
            receipt = next((base/"completed_cleanup").glob("*.json"))
            self.assertEqual(c.read(receipt)["status"], "complete")

    def test_recover_old_planned_receipt_only_when_targets_absent(self):
        with TemporaryDirectory() as tmp:
            base, part, target, master, coverage, rounds = self.fixture(tmp)
            journal = base/"completed_cleanup"
            journal.mkdir()
            receipt = journal/"planned.json"
            c.save(receipt, {"status":"planned","summary":{"files":1,"bytes":7},"targets":[target]})
            with patch.object(c, "BASE", base), patch.object(c, "FINAL", base/"final"), \
                 patch.object(c, "inventory", return_value=([], master, coverage, [], rounds)):
                with self.assertRaises(ValueError):
                    c.recover_receipt(receipt)
                part.unlink()
                c.recover_receipt(receipt)
            self.assertEqual(c.read(receipt)["status"], "complete")
            self.assertEqual(c.read(receipt)["deleted"], [target])
            self.assertEqual(c.read(next(iter(rounds)))["missing"][1]["incomplete_retention"], "deleted_failed_partial")


if __name__ == "__main__":
    unittest.main()
