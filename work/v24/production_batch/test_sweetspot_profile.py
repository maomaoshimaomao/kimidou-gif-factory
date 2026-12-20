"""Unit tests for 4-5 MiB sweet-spot auto-escalation and public high-bitrate stream sorting."""
from fractions import Fraction
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import av
import numpy as np
from PIL import Image

PB = Path(__file__).resolve().parent
WORK = PB.parents[1]
for p in (PB, WORK / "v24", WORK / "shared"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import acquire_public_template as acq
import render_cycle


def _make_textured_mp4(path: Path, width=480, height=360, fps=30, count=45):
    """Generate a deterministic noisy/textured synthetic MP4 whose GIF size scales strongly with width and fps."""
    tb = Fraction(1, fps)
    rng = np.random.default_rng(20261211)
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
            arr[20:100, 20 + (i * 5) % (width - 100):80 + (i * 5) % (width - 100)] = (
                (i * 19) % 255,
                (i * 37) % 255,
                200,
            )
            frame = av.VideoFrame.from_image(Image.fromarray(arr))
            frame.pts = i
            frame.time_base = tb
            for pkt in stream.encode(frame):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)


class SweetSpotProfileTests(unittest.TestCase):
    def test_below_min_bytes_escalates_width_and_colors_keeping_adaptive(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            mp4 = root / "textured.mp4"
            _make_textured_mp4(mp4, width=520, height=360, fps=30, count=36)
            with av.open(str(mp4)) as c:
                times = [float(f.pts * f.time_base) for f in c.decode(video=0)]
            crop = [0, 0, 520, 360]

            # Measure baseline and full-width sizes via export_cycle / sweet-spot bounds
            base_out = root / "base"
            base_audit = render_cycle.export_cycle(
                mp4, times[0], times[-1], crop, base_out,
                gif_cadence="adaptive", gif_width=360, gif_colors=192,
                native_timestamps=times, write_mp4_preview=False,
                single_step_resize=True,
            )
            base_bytes = base_audit["gif"]["bytes"]

            full_out = root / "full"
            full_audit = render_cycle.export_cycle(
                mp4, times[0], times[-1], crop, full_out,
                gif_cadence="adaptive", gif_width=520, gif_colors=256,
                native_timestamps=times, write_mp4_preview=False,
                palette_thumb=160, single_step_resize=True,
            )
            full_bytes = full_audit["gif"]["bytes"]
            self.assertGreater(full_bytes, base_bytes)

            # Set sweet-spot band strictly between base_bytes and full_bytes so width search triggers
            sweet_low = int(base_bytes + (full_bytes - base_bytes) * 0.35)
            sweet_target = int(base_bytes + (full_bytes - base_bytes) * 0.55)
            sweet_high = int(base_bytes + (full_bytes - base_bytes) * 0.78)
            ss_out = root / "sweet"
            ss_audit = render_cycle.export_sweet_spot_cycle(
                mp4, times[0], times[-1], crop, ss_out,
                native_timestamps=times, write_mp4_preview=False,
                min_bytes=base_bytes + 1,
                sweet_low=sweet_low,
                sweet_target=sweet_target,
                sweet_high=sweet_high,
                hard_max=int(full_bytes * 0.95),
            )
            self.assertTrue(ss_audit["sweet_spot"]["escalated"])
            self.assertEqual(ss_audit["gif"]["colors"], 256)
            self.assertEqual(ss_audit["gif"]["cadence"], "adaptive")
            self.assertGreater(ss_audit["gif"]["width"], 360)
            self.assertLessEqual(ss_audit["gif"]["width"], 520)
            self.assertGreaterEqual(ss_audit["gif"]["bytes"], sweet_low)
            self.assertLessEqual(ss_audit["gif"]["bytes"], int(full_bytes * 0.95))

    def test_crop_width_ceiling_escalates_fps_without_upscaling(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            mp4 = root / "narrow.mp4"
            _make_textured_mp4(mp4, width=320, height=240, fps=30, count=36)
            with av.open(str(mp4)) as c:
                times = [float(f.pts * f.time_base) for f in c.decode(video=0)]
            crop = [20, 20, 300, 220]  # native crop_width = 280

            out_15 = root / "at15"
            a15 = render_cycle.export_cycle(
                mp4, times[0], times[-1], crop, out_15,
                gif_cadence="adaptive", gif_width=280, gif_colors=256, gif_fps=15,
                native_timestamps=times, write_mp4_preview=False,
                palette_thumb=160, single_step_resize=True,
            )
            # Demand a higher target so width hits crop_w=280 ceiling and fps escalates > 15
            ss_out = root / "ss_fps"
            ss_audit = render_cycle.export_sweet_spot_cycle(
                mp4, times[0], times[-1], crop, ss_out,
                native_timestamps=times, write_mp4_preview=False,
                min_bytes=a15["gif"]["bytes"] * 2,
                sweet_low=int(a15["gif"]["bytes"] * 1.4),
                sweet_target=int(a15["gif"]["bytes"] * 1.6),
                sweet_high=int(a15["gif"]["bytes"] * 1.85),
                hard_max=int(a15["gif"]["bytes"] * 2.2),
            )
            self.assertTrue(ss_audit["sweet_spot"]["escalated"])
            self.assertEqual(ss_audit["gif"]["width"], 280)  # never upscales beyond native crop_width
            self.assertEqual(ss_audit["gif"]["colors"], 256)
            self.assertEqual(ss_audit["gif"]["cadence"], "adaptive")
            self.assertGreater(ss_audit["gif"]["requested_fps"], 15)
            self.assertLessEqual(ss_audit["gif"]["requested_fps"], 18)

    def test_tall_clip_respects_anti_stutter_pixel_and_fps_caps(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            mp4 = root / "tall.mp4"
            _make_textured_mp4(mp4, width=700, height=1000, fps=30, count=24)
            with av.open(str(mp4)) as c:
                times = [float(f.pts * f.time_base) for f in c.decode(video=0)]
            crop = [0, 0, 700, 1000]
            out = root / "tall_ss"
            audit = render_cycle.export_sweet_spot_cycle(
                mp4, times[0], times[-1], crop, out,
                native_timestamps=times, write_mp4_preview=False,
                min_bytes=10 * 1024 * 1024,
                sweet_low=12 * 1024 * 1024,
                sweet_target=14 * 1024 * 1024,
                sweet_high=16 * 1024 * 1024,
                hard_max=20 * 1024 * 1024,
            )
            w, h = audit["gif"]["width"], audit["gif"]["height"]
            self.assertLessEqual(w, 540)
            self.assertLessEqual(w * h, 325_000)
            self.assertLessEqual(audit["gif"]["requested_fps"], 18)

    def test_above_min_bytes_stays_at_baseline(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            mp4 = root / "already_large.mp4"
            _make_textured_mp4(mp4, width=420, height=300, fps=30, count=24)
            with av.open(str(mp4)) as c:
                times = [float(f.pts * f.time_base) for f in c.decode(video=0)]
            crop = [0, 0, 420, 300]
            ss_out = root / "stay_base"
            ss_audit = render_cycle.export_sweet_spot_cycle(
                mp4, times[0], times[-1], crop, ss_out,
                native_timestamps=times, write_mp4_preview=False,
                min_bytes=1024,  # baseline easily exceeds 1 KiB
            )
            self.assertFalse(ss_audit["sweet_spot"]["escalated"])
            self.assertEqual(ss_audit["gif"]["width"], 360)
            self.assertEqual(ss_audit["gif"]["colors"], 192)
            self.assertEqual(ss_audit["gif"]["requested_fps"], 15)
            self.assertEqual(ss_audit["gif"]["cadence"], "adaptive")

            ss_out_256 = root / "stay_base_256"
            ss_audit_256 = render_cycle.export_sweet_spot_cycle(
                mp4, times[0], times[-1], crop, ss_out_256,
                native_timestamps=times, write_mp4_preview=False,
                min_bytes=1024, force_256_colors=True,
            )
            self.assertFalse(ss_audit_256["sweet_spot"]["escalated"])
            self.assertEqual(ss_audit_256["gif"]["width"], 360)
            self.assertEqual(ss_audit_256["gif"]["colors"], 256)
            self.assertEqual(ss_audit_256["gif"]["cadence"], "adaptive")

    def test_hd_ffmpeg_mode_preserves_width_floor_and_exact_durations(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            mp4 = root / "hd_floor.mp4"
            _make_textured_mp4(mp4, width=600, height=450, fps=30, count=48)
            with av.open(str(mp4)) as c:
                times = [float(f.pts * f.time_base) for f in c.decode(video=0)]
            crop = [0, 0, 600, 450]
            out = root / "hd_out"
            audit = render_cycle.export_sweet_spot_cycle(
                mp4, times[0], times[-1], crop, out,
                native_timestamps=times, write_mp4_preview=False,
                min_bytes=1024,  # even when baseline > min_bytes, min_width_floor must prevent 360px lock-in
                force_256_colors=True,
                min_width_floor=460,
                min_fps_floor=12,
                sweet_low=2 * 1024 * 1024,
                sweet_target=int(2.4 * 1024 * 1024),
                sweet_high=int(2.8 * 1024 * 1024),
                hard_max=int(3.2 * 1024 * 1024),
                encoder="ffmpeg",
                bayer_scale=4,
            )
            self.assertTrue(audit["sweet_spot"]["escalated"])
            self.assertGreaterEqual(audit["gif"]["width"], 460)
            self.assertLessEqual(audit["gif"]["width"], 540)
            self.assertEqual(audit["gif"]["colors"], 256)
            self.assertEqual(audit["gif"]["encoder"], "ffmpeg")
            with Image.open(out / "clip.gif") as im:
                self.assertEqual(im.n_frames, audit["gif"]["decoded_frames"])
                total_ms = sum(im.info["duration"] for i in range(im.n_frames) if (im.seek(i) or True))
                self.assertEqual(total_ms, audit["gif"]["duration_ms"])

    def test_acquire_public_template_uses_sdr_1080p_sort_and_optional_cookies(self):
        captured = {}

        class FakeYDL:
            def __init__(self, opts):
                captured["opts"] = opts

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def extract_info(self, url, download=False):
                return {"id": "BV1Test000001", "ext": "mp4"}

            def prepare_filename(self, info):
                return str(captured["fake_mp4"])

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw_dir = root / "raw"
            raw_dir.mkdir()
            fake_mp4 = raw_dir / "BV1Test000001.mp4"
            fake_mp4.write_bytes(b"0" * 128)
            captured["fake_mp4"] = fake_mp4
            v = dict(bvid="BV1Test000001", duration=1.0, source_url="https://www.bilibili.com/video/BV1Test000001/")
            output = {"videos": []}
            with patch.object(acq, "RAW", raw_dir), \
                 patch.object(acq, "CATALOG", root / "verified_catalog.json"), \
                 patch.object(acq, "resolve_cookiefile", return_value=None), \
                 patch.object(acq.yt_dlp, "YoutubeDL", FakeYDL), \
                 patch.object(acq, "visual_stream", return_value=dict(
                     decoded_frames=30, duration_seconds=1.0, dimensions=[720, 1280],
                     audio_streams=0, complete=True, native_pts_strict=True)):
                acq.acquire(v, output)
            self.assertEqual(captured["opts"]["format"], "bv[ext=mp4]")
            self.assertEqual(captured["opts"]["format_sort"], ["+hdr", "res:1080", "fps", "tbr", "vbr"])
            self.assertNotIn("cookiefile", captured["opts"])

            cookie_file = root / ".bili_cookies.txt"
            cookie_file.write_text("# Netscape HTTP Cookie File\n", encoding="utf-8")
            v2 = dict(bvid="BV1Test000001", duration=1.0, source_url="https://www.bilibili.com/video/BV1Test000001/")
            with patch.object(acq, "RAW", raw_dir), \
                 patch.object(acq, "CATALOG", root / "verified_catalog.json"), \
                 patch.dict(os.environ, {"KIMIDOU_BILI_COOKIES": str(cookie_file)}), \
                 patch.object(acq.yt_dlp, "YoutubeDL", FakeYDL), \
                 patch.object(acq, "visual_stream", return_value=dict(
                     decoded_frames=30, duration_seconds=1.0, dimensions=[1080, 1920],
                     audio_streams=0, complete=True, native_pts_strict=True)):
                acq.acquire(v2, {"videos": []})
            self.assertEqual(captured["opts"]["cookiefile"], str(cookie_file.resolve()))
            self.assertIn("authenticated", v2["mode"])

            # Expired/inactive cookie file must fall back to public no-cookie mode (avoiding 480P downgrade)
            v3 = dict(bvid="BV1Test000001", duration=1.0, source_url="https://www.bilibili.com/video/BV1Test000001/")
            with patch.object(acq, "RAW", raw_dir), \
                 patch.object(acq, "CATALOG", root / "verified_catalog.json"), \
                 patch.dict(os.environ, {"KIMIDOU_BILI_COOKIES": str(cookie_file)}), \
                 patch.object(acq, "_cookie_session_active", return_value=False), \
                 patch.object(acq.yt_dlp, "YoutubeDL", FakeYDL), \
                 patch.object(acq, "visual_stream", return_value=dict(
                     decoded_frames=30, duration_seconds=1.0, dimensions=[720, 1280],
                     audio_streams=0, complete=True, native_pts_strict=True)):
                acq.acquire(v3, {"videos": []})
            self.assertNotIn("cookiefile", captured["opts"])
            self.assertIn("public mp4", v3["mode"])


if __name__ == "__main__":
    unittest.main()
