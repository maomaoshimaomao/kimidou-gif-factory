"""Regression tests for Kimidou GIF Factory V1.0 standardization."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image

PB = Path(__file__).resolve().parent
REPO_ROOT = PB.parents[2]
for p in (REPO_ROOT, PB):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import acquire_public_template as acq
import cleanup_completed_batch as cleanup
import finalize_reviewed_rounds as finalize
import gif_browser
import kimidou_cli
import publish_batch as pub
import threading
from urllib.request import Request, urlopen
import json as _json


class V1StandardizationTests(unittest.TestCase):
    def test_init_workspace_creates_clean_ledgers_and_preserves_existing(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            wdir = root / "work"
            bdir = wdir / "v24" / "production_batch"
            gdir = root / "output_gifs"
            first = kimidou_cli.init_workspace(gdir, batch_dir=bdir, work_dir=wdir)
            self.assertEqual(len(first["created"]), 6)
            self.assertEqual(first["preserved"], [])
            self.assertTrue(gdir.is_dir())
            # Calling again must preserve every ledger
            second = kimidou_cli.init_workspace(gdir, batch_dir=bdir, work_dir=wdir)
            self.assertEqual(second["created"], [])
            self.assertEqual(len(second["preserved"]), 6)

    def test_single_reviewer_finalize_works_without_empty_a_b_and_allows_round_1(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            wdir = root / "work"
            bdir = wdir / "v24" / "production_batch"
            final = root / "output_gifs"
            kimidou_cli.init_workspace(final, batch_dir=bdir, work_dir=wdir)

            rdir = bdir / "resume_round1"
            raw_dir = rdir / "raw"
            raw_dir.mkdir(parents=True)
            bv = "BV1234567890"
            src = raw_dir / f"{bv}.mp4"
            src.write_bytes(b"mp4-fixture")
            page = rdir / f"{bv}.html"
            page.write_text("<html></html>", encoding="utf-8")
            acquired = [
                dict(
                    bvid=bv,
                    uid=21084648,
                    author="老吴TV",
                    published="2026-12-20",
                    raw=str(src),
                    verification_source=str(page),
                    bytes=src.stat().st_size,
                    duration=4,
                    decoded_frames=5,
                    download=1,
                    native_pts_strict=True,
                    complete=True,
                    title="fixture",
                    source_url=f"https://example.test/{bv}",
                )
            ]
            finalize.save(rdir / "verified_catalog.json", {"videos": acquired})
            finalize.save(rdir / "selected_leads.json", {"videos": [dict(bvid=bv, owner={"mid": 21084648})]})

            # ONLY create resume1_review_root (NO resume1_review_a or resume1_review_b!)
            rev = bdir / "resume1_review_root"
            rev.mkdir()
            staged = rev / "clip.gif"
            frames = [Image.new("RGB", (16, 16), c) for c in ("red", "green")]
            frames[0].save(staged, save_all=True, append_images=frames[1:], duration=100)
            finalize.save(
                rev / "audit.json",
                dict(
                    source=str(src),
                    start=1.0,
                    end=1.2,
                    crop=[0, 0, 16, 16],
                    content_speed=1,
                    concatenated_segments=1,
                    gif={"colors": 256, "cadence": "adaptive", "decoded_frames": 2},
                ),
            )
            finalize.save(
                rev / "records.json",
                dict(
                    videos={bv: dict(status="reviewed", source_frames=5, note="ok")},
                    clips=[
                        dict(
                            bvid=bv,
                            gif=str(staged),
                            start=1.0,
                            end=1.2,
                            crop=[0, 0, 16, 16],
                            category="gag",
                            note="visual ok",
                            reviewed_gif_frames=2,
                        )
                    ],
                ),
            )
            with patch.multiple(finalize, BASE=bdir, FINAL=final), patch.multiple(
                pub, BASE=bdir, FINAL=final
            ), patch.multiple(cleanup, BASE=bdir, FINAL=final):
                res = finalize.main([1], cleanup=True)
            self.assertEqual(res["added"], 1)
            self.assertEqual(res["total_gifs"], 1)

            # Positive verify test
            rep_ok = kimidou_cli.verify_library(gdir=final, published_path=bdir / "published.json", check_caps=True)
            self.assertTrue(rep_ok["ok"])
            self.assertEqual(rep_ok["disk_count"], 1)

            # Negative verify test: corrupt published gif on disk -> must catch bad_hash
            published_gif = next(final.glob("*.gif"))
            published_gif.write_bytes(published_gif.read_bytes() + b"tampered")
            rep_bad = kimidou_cli.verify_library(gdir=final, published_path=bdir / "published.json", check_caps=False)
            self.assertFalse(rep_bad["ok"])
            self.assertEqual(rep_bad["bad_hash"], [published_gif.name])

    def test_acquire_prebuild_overview_does_not_swallow_positional_args(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            bdir = root / "pb"
            bdir.mkdir()
            (bdir / "catalog.json").write_text('{"videos": []}', encoding="utf-8")
            rev_dir = root / "rev_root"
            with patch.object(acq, "BATCH_DIR", bdir), patch.object(
                acq, "fetch_page", side_effect=acq.VideoUnavailableError("404 test")
            ):
                acq.main(["--round", "7", "--prebuild-overview", str(rev_dir), "--skip-unavailable", "21084648", "BV1234567890"])
            self.assertTrue((bdir / "resume_round7" / "verified_catalog.json").is_file())
            self.assertFalse((root / "21084648").exists())

    def test_gif_browser_categories_security_and_meta_persistence(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            gdir = root / "gifs"
            gdir.mkdir()
            g1 = gdir / "2026-12-19_老吴TV_BV1axUzzBEQy_01.gif"
            g2 = gdir / "2026-12-14_老吴TV_BV1jzCXzzEsY_01.gif"
            frames = [Image.new("RGB", (12, 12), c) for c in ("red", "blue")]
            frames[0].save(g1, save_all=True, append_images=frames[1:], duration=100)
            frames[0].save(g2, save_all=True, append_images=frames[1:], duration=100)

            pub_path = root / "published.json"
            pub_path.write_text(
                _json.dumps(
                    [
                        {
                            "filename": g1.name,
                            "title": "基米变身棘背龙击退大狗",
                            "category": "炸毛吓狗",
                            "publisher": "老吴TV",
                            "published_date": "2026-12-19",
                            "gif_bytes": g1.stat().st_size,
                            "gif_frames": 2,
                        },
                        {
                            "filename": g2.name,
                            "title": "小狸花吊打布偶猫",
                            "category": "趣味打斗",
                            "publisher": "老吴TV",
                            "published_date": "2026-12-14",
                            "gif_bytes": g2.stat().st_size,
                            "gif_frames": 2,
                        },
                    ],
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            tags_path = root / "user_tags.json"

            # Path traversal negative test
            with self.assertRaises(ValueError):
                gif_browser.safe_gif_path(gdir, "../secret.gif")
            with self.assertRaises(FileNotFoundError):
                gif_browser.safe_gif_path(gdir, "missing.gif")

            # Live HTTP server check
            srv = gif_browser.create_server(gdir, port=0, published_path=pub_path, user_tags_path=tags_path)
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                with urlopen(f"http://127.0.0.1:{port}/api/items", timeout=5) as resp:
                    doc = _json.loads(resp.read().decode("utf-8"))
                self.assertEqual(doc["total"], 2)
                cats = {it["filename"]: it["category"] for it in doc["items"]}
                self.assertEqual(cats[g1.name], "跨物种")
                self.assertEqual(cats[g2.name], "趣味打斗")

                # Update favorite + category via POST /api/meta (must include CSRF token)
                req = Request(
                    f"http://127.0.0.1:{port}/api/meta",
                    data=_json.dumps({"filename": g1.name, "category": "炸毛威吓", "favorite": True}).encode("utf-8"),
                    headers={"Content-Type": "application/json", "X-Kimidou-Token": srv.csrf_token},
                    method="POST",
                )
                with urlopen(req, timeout=5) as resp:
                    updated = _json.loads(resp.read().decode("utf-8"))
                self.assertTrue(updated["ok"])

                with urlopen(f"http://127.0.0.1:{port}/api/items", timeout=5) as resp:
                    doc2 = _json.loads(resp.read().decode("utf-8"))
                g1_item = next(it for it in doc2["items"] if it["filename"] == g1.name)
                self.assertEqual(g1_item["category"], "炸毛威吓")
                self.assertTrue(g1_item["favorite"])
                self.assertEqual(doc2["favorites"], 1)
            finally:
                srv.shutdown()
                srv.server_close()


if __name__ == "__main__":
    unittest.main()
