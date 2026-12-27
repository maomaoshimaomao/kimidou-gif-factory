"""Adversarial & regression tests for Kimidou GIF Factory V1.2 red-team hardening."""
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
import io
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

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
import cleanup_completed_batch as cleanup
import compact_gif
import finalize_reviewed_rounds as finalize
import gif_browser
import kimidou_cli
import publish_batch as pub
import render_cycle
import source_review


def _make_mp4(path: Path, width=360, height=1000, fps=30, count=36):
    tb = Fraction(1, fps)
    rng = np.random.default_rng(12345)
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
            arr = np.roll(base, shift=(i * 5, i * 3), axis=(0, 1)).copy()
            frame = av.VideoFrame.from_image(Image.fromarray(arr))
            frame.pts = i
            frame.time_base = tb
            for pkt in stream.encode(frame):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)


class V12HardeningTests(unittest.TestCase):
    def test_gif_browser_csrf_host_origin_and_concurrency_protection(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            gdir = root / "gifs"
            gdir.mkdir()
            gfiles = []
            for i in range(12):
                p = gdir / f"2026-12-27_老吴TV_BV1AaBbCc0{i:02d}_01.gif"
                frames = [Image.new("RGB", (12, 12), "red"), Image.new("RGB", (12, 12), "blue")]
                frames[0].save(p, save_all=True, append_images=frames[1:], duration=100)
                gfiles.append(p)
            pub_path = root / "published.json"
            pub_path.write_text("[]", encoding="utf-8")
            tags_path = root / "tags.json"

            srv = gif_browser.create_server(gdir, port=0, published_path=pub_path, user_tags_path=tags_path)
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                base = f"http://127.0.0.1:{port}"
                # 1. Missing CSRF token -> 403
                req = Request(
                    f"{base}/api/meta",
                    data=json.dumps({"filename": gfiles[0].name, "favorite": True}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(HTTPError) as ctx:
                    urlopen(req, timeout=5)
                self.assertEqual(ctx.exception.code, 403)

                # 2. Cross-origin Origin header even with valid token -> 403
                req = Request(
                    f"{base}/api/meta",
                    data=json.dumps({"filename": gfiles[0].name, "favorite": True}).encode("utf-8"),
                    headers={
                        "Content-Type": "application/json",
                        "X-Kimidou-Token": srv.csrf_token,
                        "Origin": "https://evil.example",
                    },
                    method="POST",
                )
                with self.assertRaises(HTTPError) as ctx:
                    urlopen(req, timeout=5)
                self.assertEqual(ctx.exception.code, 403)

                # 3. DNS rebinding spoofed Host header on GET -> 403
                req = Request(f"{base}/api/items", headers={"Host": f"evil.rebind:{port}"})
                with self.assertRaises(HTTPError) as ctx:
                    urlopen(req, timeout=5)
                self.assertEqual(ctx.exception.code, 403)

                # 4. Non-JSON Content-Type -> 403
                req = Request(
                    f"{base}/api/meta",
                    data=b"{}",
                    headers={"Content-Type": "text/plain", "X-Kimidou-Token": srv.csrf_token},
                    method="POST",
                )
                with self.assertRaises(HTTPError) as ctx:
                    urlopen(req, timeout=5)
                self.assertEqual(ctx.exception.code, 403)

                # 5. Concurrent tag updates must not lose any entry
                def mark_fav(fn: str):
                    r = Request(
                        f"{base}/api/meta",
                        data=json.dumps({"filename": fn, "favorite": True}).encode("utf-8"),
                        headers={"Content-Type": "application/json", "X-Kimidou-Token": srv.csrf_token},
                        method="POST",
                    )
                    with urlopen(r, timeout=5) as resp:
                        return json.loads(resp.read().decode("utf-8"))

                with ThreadPoolExecutor(max_workers=8) as pool:
                    outs = list(pool.map(mark_fav, [p.name for p in gfiles]))
                self.assertTrue(all(o["ok"] for o in outs))
                saved = json.loads(tags_path.read_text(encoding="utf-8"))
                self.assertEqual(len(saved), len(gfiles))

                # 6. Corrupt tags.json must return 500 and NOT overwrite the file
                corrupt_raw = "{corrupt-json"
                tags_path.write_text(corrupt_raw, encoding="utf-8")
                req = Request(
                    f"{base}/api/meta",
                    data=json.dumps({"filename": gfiles[0].name, "favorite": False}).encode("utf-8"),
                    headers={"Content-Type": "application/json", "X-Kimidou-Token": srv.csrf_token},
                    method="POST",
                )
                with self.assertRaises(HTTPError) as ctx:
                    urlopen(req, timeout=5)
                self.assertEqual(ctx.exception.code, 500)
                self.assertEqual(tags_path.read_text(encoding="utf-8"), corrupt_raw)
            finally:
                srv.shutdown()
                srv.server_close()

    def test_clipboard_copy_blocks_unicode_smart_quote_and_bracket_injection(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            marker = Path.cwd() / "kimidou_v12_pwned_marker.txt"
            if marker.exists():
                marker.unlink()
            evil = root / "cat\u2019;New-Item kimidou_v12_pwned_marker.txt[1].gif"
            evil.write_bytes(b"GIF89a")
            captured = {}

            def fake_run(cmd, **kwargs):
                captured["cmd"] = cmd
                captured["env"] = kwargs.get("env")
                return subprocess.CompletedProcess(cmd, 0, "", "")

            with patch.object(gif_browser.platform, "system", return_value="Windows"), \
                 patch.object(gif_browser.subprocess, "run", side_effect=fake_run):
                ok, _ = gif_browser.copy_gif_file_to_clipboard(evil)
            self.assertTrue(ok)
            # Command string must be static and never contain the filename
            self.assertNotIn(evil.name, " ".join(captured["cmd"]))
            self.assertEqual(captured["env"]["KIMIDOU_CLIP_PATH"], str(evil))
            self.assertFalse(marker.exists())

            # Real Windows PowerShell 5.1 check with smart-quote + bracket path
            if platform.system().lower() == "windows":
                ok_live, msg_live = gif_browser.copy_gif_file_to_clipboard(evil)
                self.assertTrue(ok_live, msg_live)
                self.assertFalse(marker.exists())

    def test_cli_argument_forwarding_and_empty_env_dir_safety(self):
        a1 = kimidou_cli.parse_cli_args(["login", "--check"])
        self.assertEqual(a1.command, "login")
        self.assertEqual(a1.extra, ["--check"])

        a2 = kimidou_cli.parse_cli_args(["login", "--", "--qr-out", "q.png"])
        self.assertEqual(a2.extra, ["--qr-out", "q.png"])

        a3 = kimidou_cli.parse_cli_args(["acquire", "1", "--uid", "999", "--allow-any-author", "BV1AaBbCcDd1"])
        self.assertEqual(a3.command, "acquire")
        self.assertEqual(a3.uid, 999)
        self.assertTrue(a3.allow_any_author)
        self.assertEqual(a3.bvids, ["BV1AaBbCcDd1"])

        a4 = kimidou_cli.parse_cli_args(["acquire", "1", "BV1AaBbCcDd1", "--uid", "999"])
        self.assertEqual(a4.bvids, ["BV1AaBbCcDd1"])
        self.assertEqual(a4.uid, 999)

        a5 = kimidou_cli.parse_cli_args(
            ["review", "1", "BV1AaBbCcDd1", "focus", "a", "1.0", "2.0", "--rate", "10", "--review-dir", "rev_x"]
        )
        self.assertEqual(a5.review_dir, "rev_x")
        self.assertEqual(a5.extra, ["a", "1.0", "2.0", "--rate", "10"])

        a6 = kimidou_cli.parse_cli_args(["local-prepare", "v.mp4", "run", "--with-sam", "--custom", "1"])
        self.assertTrue(a6.with_sam)
        self.assertEqual(a6.extra, ["--custom", "1"])

        # Empty KIMIDOU_GIF_DIR="" must never resolve to CWD
        with TemporaryDirectory() as tmp:
            fake_root = Path(tmp).resolve()
            with patch.dict(os.environ, {"KIMIDOU_GIF_DIR": ""}):
                resolved = pub.resolve_final_dir(fake_root)
                self.assertEqual(resolved, (fake_root / "output_gifs").resolve())
                self.assertNotEqual(resolved, Path.cwd().resolve())

    def test_adaptive_signatures_anti_aliased_on_1px_jitter_and_matches_schedule(self):
        # High-frequency vertical stripes shifted by 1px at 720x1280
        h, w = 1280, 720
        x = np.arange(w)
        stripe0 = np.where((x % 4) < 2, 240, 16).astype(np.uint8)
        stripe1 = np.roll(stripe0, 1)
        f0 = np.broadcast_to(stripe0[None, :, None], (h, w, 3)).copy()
        f1 = np.broadcast_to(stripe1[None, :, None], (h, w, 3)).copy()

        sigs = compact_gif.compute_adaptive_signatures([f0, f1])
        diff = np.abs(sigs[0] - sigs[1]).mean(axis=2)
        # INTER_LINEAR previously exploded to ~69; INTER_AREA must stay low (< 10)
        self.assertLess(float(diff.mean()), 10.0)
        self.assertLess(float(diff.reshape(18, 8, 18, 8).mean(axis=(1, 3)).max()), 15.0)

        # PIL images vs ndarray signatures must produce identical schedules
        frames_np = [f0 if i % 2 == 0 else f1 for i in range(30)]
        frames_pil = [Image.fromarray(a) for a in frames_np]
        boundaries = [round(i * 1_000_000 / 30) for i in range(31)]
        s1 = compact_gif.adaptive_schedule(frames_pil, boundaries, 15)
        s2 = compact_gif.adaptive_schedule(
            frames_np, boundaries, 15, signatures=compact_gif.compute_adaptive_signatures(frames_np)
        )
        self.assertEqual(s1, s2)

    def test_tall_skinny_crop_respects_pixel_area_and_fps_caps(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            mp4 = root / "skinny.mp4"
            _make_mp4(mp4, width=360, height=1000, fps=30, count=30)
            with av.open(str(mp4)) as c:
                times = [float(f.pts * f.time_base) for f in c.decode(video=0)]
            out = root / "out_skinny"
            audit = render_cycle.export_sweet_spot_cycle(
                mp4, times[0], times[-1], [0, 0, 360, 1000], out,
                native_timestamps=times, write_mp4_preview=False,
                min_bytes=10 * 1024 * 1024,
                sweet_low=12 * 1024 * 1024,
                sweet_target=14 * 1024 * 1024,
                sweet_high=16 * 1024 * 1024,
                hard_max=20 * 1024 * 1024,
                encoder="pillow",
            )
            w, h = audit["gif"]["width"], audit["gif"]["height"]
            self.assertLessEqual(w * h, 325_000)
            actual_fps = audit["gif"]["decoded_frames"] / (audit["gif"]["duration_ms"] / 1000.0)
            self.assertLessEqual(actual_fps, 18.5)

    def test_ffmpeg_encoder_fails_closed_instead_of_silent_pillow_fallback(self):
        frames = [Image.new("RGB", (32, 32), "red"), Image.new("RGB", (32, 32), "blue")]
        with patch.object(compact_gif.shutil, "which", return_value=None):
            with self.assertRaises(RuntimeError):
                compact_gif.encode_selected_gif_bytes(frames, [100, 100], 128, encoder="ffmpeg")
        with self.assertRaises(ValueError):
            compact_gif._patch_gif_durations(b"GIF89a\x01\x00", [100])
        with self.assertRaises(ValueError):
            compact_gif._patch_gif_durations(
                compact_gif.encode_selected_gif_bytes(frames, [100, 100], 64, encoder="pillow")[0],
                [100, 700_000],
            )

    def test_allow_any_author_filename_sanitization_and_python_O_enforcement(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            wdir = root / "work"
            bdir = wdir / "v24" / "production_batch"
            final = root / "output_gifs"
            kimidou_cli.init_workspace(final, batch_dir=bdir, work_dir=wdir)

            rdir = bdir / "resume_round1"
            raw_dir = rdir / "raw"
            raw_dir.mkdir(parents=True)
            bv = "BV1AaBbCcDd9"
            src = raw_dir / f"{bv}.mp4"
            src.write_bytes(b"mp4-any-author")
            page = rdir / f"{bv}.html"
            page.write_text("<html></html>", encoding="utf-8")

            nasty_author = "坏\u2019猫[测试]/\\$calc"
            acquired = [
                dict(
                    bvid=bv,
                    uid=987654321,
                    allow_any_author=True,
                    author=nasty_author,
                    published="2026-12-27",
                    raw=str(src),
                    verification_source=str(page),
                    bytes=src.stat().st_size,
                    duration=4,
                    decoded_frames=5,
                    download=1,
                    native_pts_strict=True,
                    complete=True,
                    title="any author test",
                    source_url=f"https://example.test/{bv}",
                )
            ]
            finalize.save(rdir / "verified_catalog.json", {"allow_any_author": True, "videos": acquired})
            finalize.save(rdir / "selected_leads.json", {"videos": [dict(bvid=bv, owner={"mid": 987654321})]})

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
            # 1. End-to-end finalize succeeds for non-default UID with sanitized filename
            with patch.multiple(finalize, BASE=bdir, FINAL=final), \
                 patch.multiple(pub, BASE=bdir, FINAL=final), \
                 patch.multiple(cleanup, BASE=bdir, FINAL=final):
                res = finalize.main([1], cleanup=True)
            self.assertEqual(res["added"], 1)
            fn = res["new"][0]["filename"]
            for bad_ch in ("\u2019", "[", "]", "/", "\\", "$"):
                self.assertNotIn(bad_ch, fn)

            # 2. Under python -O, finalize invariants still raise ValueError (no assert bypass)
            script = (
                f"import sys; sys.path.insert(0, {str(PB)!r}); "
                "import finalize_reviewed_rounds as f; "
                "f._require(False, 'boom')"
            )
            proc = subprocess.run([sys.executable, "-O", "-c", script], capture_output=True, text=True)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("ValueError: boom", proc.stderr)

    def test_cleanup_guards_empty_records_and_source_limited_under_review_root(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            final = base / "final"
            final.mkdir()
            cleanup.save(base / "published.json", [])
            cleanup.save(base / "catalog.json", {"videos": [{"bvid": "BV1Done000001", "raw": None}]})
            cleanup.save(base / "coverage.json", {"coverage": [{"bvid": "BV1Done000001"}]})
            rev = base / "resume9_review_root"
            rev.mkdir()
            cleanup.save(rev / "records.json", {"videos": {}, "clips": []})
            (rev / "draft.jpg").write_bytes(b"active-draft")
            with patch.object(cleanup, "BASE", base), patch.object(cleanup, "FINAL", final):
                with self.assertRaises(ValueError):
                    cleanup.inventory()

            # Unpublished source_limited under resume9_review_root must stay protected
            sl_gif = rev / "limited.gif"
            sl_gif.write_bytes(b"GIF89a")
            cleanup.save(
                rev / "records.json",
                {
                    "videos": {"BV1Done000001": {}},
                    "clips": [
                        {
                            "bvid": "BV1Done000001",
                            "start": 1.0,
                            "end": 2.0,
                            "gif": str(sl_gif),
                            "source_limited": True,
                        }
                    ],
                },
            )
            with patch.object(cleanup, "BASE", base), patch.object(cleanup, "FINAL", final):
                plan, *_ = cleanup.inventory()
            planned_paths = {Path(x["path"]).resolve() for x in plan}
            self.assertNotIn(sl_gif.resolve(), planned_paths)

    def test_acquire_removes_corrupt_raw_on_visual_stream_failure(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            acq.set_work_dir(root)
            acq.RAW.mkdir(parents=True)
            acq.PAGES.mkdir(parents=True)
            bad_mp4 = acq.RAW / "BV1BadRaw0001.mp4"
            bad_mp4.write_bytes(b"corrupt")
            v = {"bvid": "BV1BadRaw0001", "duration": 3.0}
            with patch.object(acq, "download_raw", return_value=(bad_mp4, "public")), \
                 patch.object(acq, "visual_stream", side_effect=ValueError("corrupt stream")):
                with self.assertRaises(ValueError):
                    acq.acquire(v, {"videos": []})
            self.assertFalse(bad_mp4.exists())

    def test_batch_focus_rejects_unsafe_or_duplicate_labels(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            with patch.object(source_review, "BASE", root):
                with self.assertRaises(ValueError):
                    source_review.batch_focus_jobs(root, 1, [{"bvid": "BV1AaBbCcDd1", "label": "overview", "start": 0, "end": 1}])
                with self.assertRaises(ValueError):
                    source_review.batch_focus_jobs(root, 1, [{"bvid": "BV1AaBbCcDd1", "label": "../bad", "start": 0, "end": 1}])
                with self.assertRaises(ValueError):
                    source_review.batch_focus_jobs(
                        root,
                        1,
                        [
                            {"bvid": "BV1AaBbCcDd1", "label": "a", "start": 0, "end": 1},
                            {"bvid": "BV1AaBbCcDd1", "label": "a", "start": 1, "end": 2},
                        ],
                    )


if __name__ == "__main__":
    unittest.main()
