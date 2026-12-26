"""Regression & contract tests for Kimidou GIF Factory V1.1 lossless speedups."""
from fractions import Fraction
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import threading
import time
import unittest
from unittest.mock import patch

import av
import numpy as np
from PIL import Image

PB = Path(__file__).resolve().parent
WORK = PB.parents[1]
REPO_ROOT = PB.parents[2]
for p in (REPO_ROOT, PB, WORK / "v24", WORK / "shared"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import acquire_public_template as acq
import render_cycle
import source_review


def _make_textured_mp4(path: Path, width=520, height=380, fps=30, count=42):
    tb = Fraction(1, fps)
    rng = np.random.default_rng(20261227)
    base = rng.integers(20, 235, size=(height, width, 3), dtype=np.uint8)
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv420p"
        stream.time_base = tb
        stream.codec_context.time_base = tb
        stream.codec_context.max_b_frames = 0
        for i in range(count):
            arr = np.roll(base, shift=(i * 7, i * 5), axis=(0, 1)).copy()
            arr[15:95, 15 + (i * 4) % (width - 95):75 + (i * 4) % (width - 95)] = (
                (i * 23) % 255,
                (i * 41) % 255,
                190,
            )
            frame = av.VideoFrame.from_image(Image.fromarray(arr))
            frame.pts = i
            frame.time_base = tb
            for pkt in stream.encode(frame):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)


class V11SpeedupTests(unittest.TestCase):
    def test_sweet_spot_floor_short_circuits_without_wasted_probes_or_redecode(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            mp4 = root / "dense.mp4"
            _make_textured_mp4(mp4, width=520, height=380, fps=30, count=42)
            with av.open(str(mp4)) as c:
                times = [float(f.pts * f.time_base) for f in c.decode(video=0)]
            out = root / "out_floor"
            # Force floor (460px @ 12fps) to exceed hard_max so search must stop immediately (<= 3 probes, 0 redecode)
            with patch.object(render_cycle, "export_cycle", side_effect=AssertionError("must reuse cached bytes")):
                audit = render_cycle.export_sweet_spot_cycle(
                    mp4, times[0], times[-1], [0, 0, 520, 380], out,
                    native_timestamps=times, write_mp4_preview=False,
                    force_256_colors=True, min_width_floor=460, min_fps_floor=12,
                    sweet_low=50_000, sweet_target=60_000, sweet_high=70_000, hard_max=80_000,
                    encoder="ffmpeg", bayer_scale=4,
                )
            self.assertLessEqual(audit["sweet_spot"]["probes_run"], 3)
            self.assertIsNone(audit["sweet_spot"]["baseline_bytes"])
            self.assertEqual(audit["gif"]["width"], 460)
            self.assertEqual(audit["gif"]["requested_fps"], 12)
            self.assertEqual(audit["gif"]["encoder"], "ffmpeg")
            self.assertTrue((out / "clip.gif").is_file())
            self.assertTrue((out / "clip.jpg").is_file())

    def test_exact_width_floor_avoids_float_truncation_on_720px_crop(self):
        # 720 * (460 / 720) == 459.99999999999994 in IEEE-754; target_w must stay exactly 460, not 458
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            mp4 = root / "w720.mp4"
            _make_textured_mp4(mp4, width=720, height=540, fps=30, count=30)
            with av.open(str(mp4)) as c:
                times = [float(f.pts * f.time_base) for f in c.decode(video=0)]
            out = root / "out_720"
            audit = render_cycle.export_sweet_spot_cycle(
                mp4, times[0], times[-1], [0, 0, 720, 540], out,
                native_timestamps=times, write_mp4_preview=False,
                force_256_colors=True, min_width_floor=460, min_fps_floor=12,
                sweet_low=50_000, sweet_target=60_000, sweet_high=70_000, hard_max=80_000,
                encoder="ffmpeg", bayer_scale=4,
            )
            self.assertEqual(audit["gif"]["width"], 460)
            self.assertLessEqual(audit["sweet_spot"]["probes_run"], 3)

    def test_batch_focus_and_batch_render_parallel_and_fail_closed_on_bad_job(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            rdir = root / "resume_round99"
            raw_dir = rdir / "raw"
            raw_dir.mkdir(parents=True)
            bv1, bv2 = "BV1AaBbCcDd1", "BV1AaBbCcDd2"
            entries = []
            for bv in (bv1, bv2):
                mp4 = raw_dir / f"{bv}.mp4"
                _make_textured_mp4(mp4, width=320, height=240, fps=30, count=36)
                meta = acq.visual_stream(mp4, expected_duration=1.2)
                entries.append({
                    **meta,
                    "bvid": bv, "uid": 21084648, "author": "老吴TV", "published": "2026-12-27",
                    "raw": str(mp4), "bytes": mp4.stat().st_size, "duration": 1.2, "download": 1,
                })
            (rdir / "verified_catalog.json").write_text(
                json.dumps({"videos": entries}, ensure_ascii=False), encoding="utf-8"
            )
            rev_dir = root / "rev99"
            with patch.object(source_review, "BASE", root):
                focus_rep = source_review.batch_focus_jobs(
                    rev_dir, 99,
                    [
                        {"bvid": bv1, "label": "a", "start": 0.1, "end": 0.9},
                        {"bvid": bv2, "label": "a", "start": 0.1, "end": 0.9},
                    ],
                    workers=2,
                )
                self.assertEqual(focus_rep["ok"], 2)
                self.assertEqual(focus_rep["failed"], 0)
                for r in focus_rep["results"]:
                    self.assertTrue(Path(r["pages"][0]).is_file())

                # Positive + negative batch render (third job has invalid reversed interval -> fail-closed)
                render_rep = source_review.batch_render_jobs(
                    rev_dir, 99,
                    [
                        {"bvid": bv1, "label": "final_01", "start": 0.1, "end": 1.0, "crop": [0, 0, 320, 240], "width": 240, "fps": 12},
                        {"bvid": bv2, "label": "final_01", "start": 0.1, "end": 1.0, "crop": [0, 0, 320, 240], "width": 240, "fps": 12},
                        {"bvid": bv2, "label": "bad_01", "start": 1.0, "end": 0.2, "crop": [0, 0, 320, 240]},
                    ],
                    workers=2,
                )
                self.assertEqual(render_rep["ok"], 2)
                self.assertEqual(render_rep["failed"], 1)
                self.assertTrue(render_rep["results"][0]["ok"])
                self.assertTrue(render_rep["results"][1]["ok"])
                self.assertFalse(render_rep["results"][2]["ok"])
                self.assertTrue((rev_dir / bv1 / "final_01" / "visual_evidence" / "gif_001.jpg").is_file())
                self.assertTrue((rev_dir / bv2 / "final_01" / "visual_evidence" / "gif_001.jpg").is_file())

    def test_pipelined_acquire_overlaps_decode_and_respects_target_count(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            bdir = root / "pb"
            bdir.mkdir()
            (bdir / "catalog.json").write_text('{"videos": []}', encoding="utf-8")
            rev_dir = root / "rev_root"
            active_decodes = 0
            peak_decodes = 0
            lock = threading.Lock()

            def fake_fetch(vid):
                p = acq.PAGES / f"{vid}.video_public.html"
                p.write_text("<html></html>", encoding="utf-8")
                return p

            def fake_verify(path, vid, uid):
                return dict(
                    bvid=vid, uid=uid, author="老吴TV", published="2026-12-27",
                    title=vid, duration=1.0, download=1, pages=1,
                    source_url=f"https://www.bilibili.com/video/{vid}/",
                    verification_source=str(path),
                )

            def fake_download(v):
                mp4 = acq.RAW / f"{v['bvid']}.mp4"
                mp4.write_bytes(b"fake-mp4")
                time.sleep(0.05)
                return mp4, "public"

            def fake_visual_stream(path, expected_duration, overview_dest=None):
                nonlocal active_decodes, peak_decodes
                with lock:
                    active_decodes += 1
                    peak_decodes = max(peak_decodes, active_decodes)
                try:
                    time.sleep(0.18)
                finally:
                    with lock:
                        active_decodes -= 1
                return dict(decoded_frames=30, duration_seconds=1.0, dimensions=[720, 1280],
                            audio_streams=0, complete=True, native_pts_strict=True)

            bvids = ["BV1PipeTst01", "BV1PipeTst02", "BV1PipeTst03"]
            with patch.object(acq, "BATCH_DIR", bdir), \
                 patch.object(acq, "fetch_page", side_effect=fake_fetch), \
                 patch.object(acq, "verify_page", side_effect=fake_verify), \
                 patch.object(acq, "download_raw", side_effect=fake_download), \
                 patch.object(acq, "visual_stream", side_effect=fake_visual_stream):
                acq.main([
                    "--round", "88", "--prebuild-overview", str(rev_dir),
                    "--target-count", "2", "--min-interval", "0.0", "--decode-workers", "2",
                    "21084648", *bvids,
                ])

            cat = json.loads((bdir / "resume_round88" / "verified_catalog.json").read_text(encoding="utf-8"))
            self.assertEqual(len(cat["videos"]), 2)
            self.assertEqual(peak_decodes, 2)

    def test_pipelined_acquire_fails_closed_on_background_decode_error(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            bdir = root / "pb"
            bdir.mkdir()
            (bdir / "catalog.json").write_text('{"videos": []}', encoding="utf-8")

            def fake_fetch(vid):
                p = acq.PAGES / f"{vid}.video_public.html"
                p.write_text("<html></html>", encoding="utf-8")
                return p

            def fake_verify(path, vid, uid):
                return dict(
                    bvid=vid, uid=uid, author="老吴TV", published="2026-12-27",
                    title=vid, duration=1.0, download=1, pages=1,
                    source_url=f"https://www.bilibili.com/video/{vid}/",
                    verification_source=str(path),
                )

            def fake_download(v):
                mp4 = acq.RAW / f"{v['bvid']}.mp4"
                mp4.write_bytes(b"corrupt")
                return mp4, "public"

            with patch.object(acq, "BATCH_DIR", bdir), \
                 patch.object(acq, "fetch_page", side_effect=fake_fetch), \
                 patch.object(acq, "verify_page", side_effect=fake_verify), \
                 patch.object(acq, "download_raw", side_effect=fake_download), \
                 patch.object(acq, "visual_stream", side_effect=ValueError("Corrupt frame")):
                with self.assertRaises(ValueError):
                    acq.main([
                        "--round", "89", "--min-interval", "0.0", "--decode-workers", "2",
                        "21084648", "BV1FailTst01",
                    ])
            cat = json.loads((bdir / "resume_round89" / "verified_catalog.json").read_text(encoding="utf-8"))
            self.assertEqual(len(cat["videos"]), 0)
            self.assertEqual(cat["attempts"][-1]["status"], "stopped")


if __name__ == "__main__":
    unittest.main()
