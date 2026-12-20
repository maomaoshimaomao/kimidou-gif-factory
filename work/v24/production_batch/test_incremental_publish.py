import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image
import publish_batch as pub
import finalize_reviewed_rounds as finalize
import cleanup_completed_batch as cleanup


class IncrementalPublishTests(unittest.TestCase):
    def test_scoped_plan_uses_history_without_opening_unchanged_gifs(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            final = base / "final"
            final.mkdir()
            staged = base / "new.gif"
            images = [Image.new("RGB", (4, 4), color) for color in ("red", "blue")]
            images[0].save(staged, save_all=True, append_images=images[1:], duration=100)
            old = final / "2026-11-20_老吴TV_BV1234567890_01.gif"
            old.write_bytes(staged.read_bytes())
            old_rows = [dict(bvid="BV1234567890", filename=old.name, start=1, end=2,
                             gif_bytes=old.stat().st_size, gif_sha256=pub.sha(old),
                             verified_file_stat=pub.file_signature(old))]
            metadata = {"BV1234567891": dict(uid=21084648, author="老吴TV", published="2026-11-21", duration=6)}
            records = [(dict(bvid="BV1234567891", gif=str(staged), start=1, end=1.2,
                             category="roll", note="reviewed", reviewed_gif_frames=2), True)]
            with patch.object(pub, "BASE", base), patch.object(pub, "FINAL", final), patch.object(pub, "sha", wraps=pub.sha) as spy:
                planned, copies, skipped = pub.plan_publication(metadata, old_rows, [], records, scoped=True)
                self.assertEqual(planned, old_rows)
                self.assertEqual(copies, [])
                self.assertEqual(skipped, 1)
                self.assertEqual([call.args[0] for call in spy.call_args_list], [staged])
                st = old.stat()
                os.utime(old, ns=(st.st_atime_ns, st.st_mtime_ns + 10_000_000))
                spy.reset_mock()
                pub.plan_publication(metadata, old_rows, [], records, scoped=True)
                self.assertEqual([call.args[0] for call in spy.call_args_list], [old, staged])

    def test_transaction_resumes_after_gif_and_metadata_are_partially_installed(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            final = base/"final"
            final.mkdir()
            catalog, manifest, result = (base/name for name in ("catalog.json", "published.json", "batch_result.json"))
            finalize.save(catalog, {"videos": []})
            finalize.save(manifest, [])
            staged_gif = base/"clip.gif"
            staged_gif.write_bytes(b"visually accepted fixture")
            row = dict(filename="date_author_BV1_01.gif", source_gif=str(staged_gif),
                       gif_sha256=pub.sha(staged_gif))
            journal = base/".pending_publication.json"
            transaction = dict(round_ids=[20], copies=[row], files=[
                dict(path=str(catalog), before=pub.sha(catalog), data={"videos": ["new"]}),
                dict(path=str(manifest), before=pub.sha(manifest), data=[row]),
                dict(path=str(result), before=None, data={"added": 1}),
            ])
            finalize.save(journal, transaction)
            original_save = finalize.save

            def fail_once_at_result(path, data):
                if path == result:
                    raise OSError("simulated restart")
                original_save(path, data)

            with patch.object(finalize, "BASE", base), patch.object(finalize, "FINAL", final):
                with patch.object(finalize, "save", side_effect=fail_once_at_result):
                    with self.assertRaisesRegex(OSError, "simulated restart"):
                        finalize.commit_transaction(journal, transaction)
                self.assertTrue((final/row["filename"]).is_file())
                self.assertTrue(journal.is_file())
                finalize.commit_transaction(journal, finalize.read(journal))
            self.assertEqual(finalize.read(result), {"added": 1})
            self.assertEqual(len(finalize.read(manifest)), 1)
            self.assertEqual(len(list(final.glob("*.gif"))), 1)
            self.assertFalse(journal.exists())

    def test_finalize_and_cleanup_keep_the_finished_gif_and_source(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            base = root/"work/v24/production_batch"
            final = root/"final"
            final.mkdir()
            catalog_dir = base/"resume_round20"
            raw_dir = catalog_dir/"raw"
            raw_dir.mkdir(parents=True)
            keep, drop, never_acquired = "BV1234567890", "BV1234567891", "BV1234567892"
            acquired = []
            for bv in (keep, drop):
                src = raw_dir/f"{bv}.mp4"
                src.write_bytes(b"verified input fixture")
                page = catalog_dir/f"{bv}.html"
                page.write_text("<html></html>", encoding="utf-8")
                acquired.append(dict(bvid=bv, uid=21084648, author="老吴TV", published="2026-12-04",
                                     raw=str(src), verification_source=str(page), bytes=src.stat().st_size,
                                     duration=4, decoded_frames=5, download=1, native_pts_strict=True,
                                     complete=True, title="fixture", source_url=f"https://example.test/{bv}"))
            for path, data in (
                (base/"catalog.json", {"videos": []}),
                (base/"published.json", []),
                (base/"coverage.json", {"coverage": [], "public_total": 3}),
                (base/"quality_hold.json", []),
                (base/"next_unprocessed_leads.json", {"videos": []}),
                (root/"work/CURRENT_STATE.json", {"v24": {"production_batch": {}}}),
                (catalog_dir/"verified_catalog.json", {"videos": acquired}),
                (catalog_dir/"selected_leads.json", {"videos": [dict(bvid=bv, owner={"mid": 21084648})
                     for bv in (keep, drop, never_acquired)]}),
            ):
                finalize.save(path, data)
            for suffix in ("root", "a", "b"):
                review = base/f"resume20_review_{suffix}"
                review.mkdir()
                finalize.save(review/"records.json", {"videos": {}, "clips": []})
            review = base/"resume20_review_root"
            staged = review/"clip.gif"
            images = [Image.new("RGB", (8, 8), color) for color in ("red", "blue")]
            images[0].save(staged, save_all=True, append_images=images[1:], duration=100)
            crop = [0, 0, 8, 8]
            finalize.save(review/"audit.json", dict(source=acquired[0]["raw"], start=1, end=1.2, crop=crop,
                                                   content_speed=1, concatenated_segments=1,
                                                   gif={"colors": 192, "cadence": "adaptive", "decoded_frames": 2}))
            finalize.save(review/"records.json", dict(
                videos={bv: dict(status="reviewed", source_frames=5, note="checked") for bv in (keep, drop)},
                clips=[dict(bvid=keep, gif=str(staged), start=1, end=1.2, crop=crop,
                            category="roll", note="approved", reviewed_gif_frames=2)]))
            with patch.multiple(finalize, BASE=base, FINAL=final), patch.multiple(pub, BASE=base, FINAL=final), patch.multiple(cleanup, BASE=base, FINAL=final):
                first = finalize.main([20], cleanup=True)
                second = finalize.main([20], cleanup=True)
            self.assertEqual(first, second)
            self.assertEqual(first["pending"], [never_acquired])
            self.assertEqual(first["added"], 1)
            self.assertEqual(len(list(final.glob("*.gif"))), 1)
            self.assertTrue((raw_dir/f"{keep}.mp4").is_file())
            self.assertFalse((raw_dir/f"{drop}.mp4").exists())
            self.assertFalse(staged.exists())
            self.assertIn("acquisition_completed_utc", finalize.read(catalog_dir/"verified_catalog.json"))


if __name__ == "__main__":
    unittest.main()
