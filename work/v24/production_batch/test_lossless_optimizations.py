"""Verify all four lossless workflow optimizations preserve exact output contracts."""
from fractions import Fraction
import hashlib
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import av
from PIL import Image, ImageDraw

PB = Path(__file__).resolve().parent
WORK = PB.parents[1]
for p in (PB, WORK / "v24", WORK / "shared"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import acquire_public_template as acq
import render_cycle
import review_media
import source_review


def _make_test_mp4(path: Path, width=160, height=240, fps=30, count=30):
    tb = Fraction(1, fps)
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv420p"
        stream.time_base = tb
        stream.codec_context.time_base = tb
        stream.codec_context.max_b_frames = 0
        for i in range(count):
            img = Image.new("RGB", (width, height), (40 + i * 3, 80, 120))
            draw = ImageDraw.Draw(img)
            draw.rectangle((10 + i * 2, 40 + i * 3, 50 + i * 2, 90 + i * 3), fill=(240, 200, 60))
            frame = av.VideoFrame.from_image(img)
            frame.pts = i
            frame.time_base = tb
            for pkt in stream.encode(frame):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)


class LosslessOptimizationTests(unittest.TestCase):
    def test_skip_mp4_preview_produces_bit_identical_gif(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            mp4 = root / "sample.mp4"
            _make_test_mp4(mp4, width=160, height=240, fps=30, count=30)
            with av.open(str(mp4)) as container:
                times = [float(f.pts * f.time_base) for f in container.decode(video=0)]
            crop = [0, 20, 160, 220]
            out_with = root / "with_mp4"
            out_without = root / "without_mp4"
            a_with = render_cycle.export_cycle(
                mp4, times[2], times[24], crop, out_with,
                gif_cadence="adaptive", gif_width=160, gif_colors=192,
                native_timestamps=times, write_mp4_preview=True,
            )
            a_without = render_cycle.export_cycle(
                mp4, times[2], times[24], crop, out_without,
                gif_cadence="adaptive", gif_width=160, gif_colors=192,
                native_timestamps=times, write_mp4_preview=False,
            )
            sha_with = hashlib.sha256((out_with / "clip.gif").read_bytes()).hexdigest()
            sha_without = hashlib.sha256((out_without / "clip.gif").read_bytes()).hexdigest()
            self.assertEqual(sha_with, sha_without)
            self.assertTrue((out_with / "preview.mp4").is_file())
            self.assertFalse((out_without / "preview.mp4").exists())
            self.assertIsNone(a_without["preview_file"])
            self.assertEqual(a_with["gif"]["decoded_frames"], a_without["gif"]["decoded_frames"])
            self.assertEqual(a_with["native_frames"], a_without["native_frames"])

    def test_endpoints_sheet_trims_empty_columns_and_accepts_none_mp4(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            gif = root / "sample.gif"
            frames = [Image.new("RGB", (120, 120), c) for c in ("red", "green", "blue", "yellow")]
            frames[0].save(gif, save_all=True, append_images=frames[1:], duration=100)

            ev_end = review_media.make_export_packets(
                gif, None, root / "ev_endpoints", mp4_mode="none", gif_mode="endpoints"
            )
            self.assertEqual(ev_end["gif"]["review_frames"], 2)
            self.assertEqual(ev_end["mp4"]["frames"], 0)
            with Image.open(ev_end["gif"]["sheets"][0]) as im:
                self.assertEqual(im.size, (504, 338))

            ev_full = review_media.make_export_packets(
                gif, None, root / "ev_full", mp4_mode="none", gif_mode="full"
            )
            self.assertEqual(ev_full["gif"]["review_frames"], 4)
            with Image.open(ev_full["gif"]["sheets"][0]) as im:
                self.assertEqual(im.size, (1008, 338))

    def test_focus_contact_sheet_renders_pixel_ruler_for_source_size(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            thumb = Image.new("RGB", (160, 284), (30, 60, 90))
            pages = source_review.contact_sheets(
                [(0, 0.0, thumb), (3, 0.1, thumb)], root, "ruler", dense=True, source_size=(720, 1280)
            )
            self.assertEqual(len(pages), 1)
            with Image.open(pages[0]) as im:
                self.assertEqual(im.size, (5 * 246, 324))

    def test_visual_stream_single_pass_prebuilds_overview_cache(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            mp4 = root / "clip.mp4"
            _make_test_mp4(mp4, width=160, height=240, fps=30, count=30)
            dest = root / "review_a" / "BV1Test000001" / "source_review"
            meta = acq.visual_stream(mp4, expected_duration=1.0, overview_dest=dest)
            self.assertEqual(meta["decoded_frames"], 30)
            self.assertTrue((dest / "timeline.json").is_file())
            self.assertTrue((dest / "overview_01.jpg").is_file())

            with patch.object(source_review, "prepare", side_effect=AssertionError("must hit prebuilt cache")):
                data = source_review.load_index(mp4, dest, expected_frames=30, require_overview=True)
            self.assertEqual(len(data["times"]), 30)
            self.assertEqual(len(data["scores"]), 30)
            self.assertTrue(all(Path(p).is_file() for p in data["pages"]))


if __name__ == "__main__":
    unittest.main()
