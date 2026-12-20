"""Unit tests for kimidou_radar (Gemini Decisions API pre-screening & QA alarms)."""
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image

PB = Path(__file__).resolve().parent
if str(PB) not in sys.path:
    sys.path.insert(0, str(PB))

import kimidou_radar as radar


class KimidouRadarTests(unittest.TestCase):
    def test_graceful_skip_when_disabled_or_no_key(self):
        with TemporaryDirectory() as tmp:
            img = Path(tmp) / "ov.jpg"
            Image.new("RGB", (64, 64), "gray").save(img)
            with patch.dict(os.environ, {"KIMIDOU_NO_RADAR": "1"}):
                r1 = radar.rank_leads([{"bvid": "BV1Test000001", "duration": 15, "title": "打架"}])
                r2 = radar.scan_overview("BV1Test000001", [img])
                r3 = radar.check_endpoints(img)
            self.assertTrue(r1["skipped"])
            self.assertTrue(r2["skipped"])
            self.assertTrue(r3["skipped"])

    def test_rank_leads_filters_compilations_chunks_under_1000_and_sorts(self):
        leads = [
            {"bvid": "BV1Comp000001", "duration": 45, "title": "哈基米死斗合集一次看爽", "owner": {"mid": 21084648}},
            {"bvid": "BV1Long000001", "duration": 240, "title": "五分钟听爽了", "owner": {"mid": 21084648}},
            {"bvid": "BV1Stat000001", "duration": 18, "title": "小猫静坐听老吴", "owner": {"mid": 21084648}},
            {"bvid": "BV1Act0000001", "duration": 14, "title": "双猫翻滚抱摔直接开蹬", "owner": {"mid": 21084648}},
        ]

        def fake_call(payload, questions, api_key, **kwargs):
            self.assertLessEqual(len(questions), 1000)
            self.assertEqual(len(questions), 6)  # 2 eligible * 3 questions
            return ({
                "answers": {
                    "L001_comp": {"type": "noul", "noul": 0.05},
                    "L001_static": {"type": "noul", "noul": 0.90},
                    "L001_act": {"type": "score", "score": 0.4},
                    "L002_comp": {"type": "noul", "noul": 0.02},
                    "L002_static": {"type": "noul", "noul": 0.04},
                    "L002_act": {"type": "score", "score": 2.9},
                },
                "usage": {"total_input_tokens": 500, "total_output_tokens": 0},
            }, 120)

        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "leads_radar.json"
            with patch.object(radar, "resolve_api_key", return_value=("fake-key", "test")), \
                 patch.object(radar, "call_decisions", side_effect=fake_call):
                res = radar.rank_leads(leads, top_k=5, out_path=out)
            self.assertFalse(res["skipped"])
            self.assertEqual(res["filtered_out"], 2)
            self.assertEqual(res["evaluated"], 2)
            self.assertEqual(res["ranked"][0]["bvid"], "BV1Act0000001")
            self.assertGreater(res["ranked"][0]["priority"], res["ranked"][1]["priority"])
            self.assertEqual(res["usage"]["total_output_tokens"], 0)
            self.assertTrue(out.is_file())

    def test_scan_overview_routes_and_derives_focus_window(self):
        with TemporaryDirectory() as tmp:
            img = Path(tmp) / "overview_01.jpg"
            Image.new("RGB", (200, 120), "white").save(img)

            def fake_call(payload, questions, api_key, **kwargs):
                self.assertEqual(payload[1]["type"], "image")
                self.assertEqual(payload[1]["mime_type"], "image/jpeg")
                return ({
                    "answers": {
                        "night_or_distant": {"noul": 0.05},
                        "sticker_or_intro_heavy": {"noul": 0.04},
                        "static_or_walk_only": {"noul": 0.06},
                        "has_qualifying_action": {"noul": 0.94},
                        "action_kind": {"choice": "tumble_grapple"},
                        "quality_tier": {"score": 2.8},
                        "best_quarter": {"choice": "q2"},
                    },
                    "usage": {"total_input_tokens": 1400, "total_output_tokens": 0},
                }, 210)

            out = Path(tmp) / "overview_radar.json"
            with patch.object(radar, "resolve_api_key", return_value=("fake-key", "test")), \
                 patch.object(radar, "call_decisions", side_effect=fake_call):
                res = radar.scan_overview(
                    "BV1Act0000001", [img], duration_seconds=20.0, max_score=4.5,
                    top_peaks=[{"time": 7.5, "score": 4.5}], out_path=out
                )
            self.assertEqual(res["summary"]["route"], "high_priority_focus")
            self.assertEqual(res["summary"]["action_kind"], "tumble_grapple")
            self.assertEqual(res["summary"]["suggested_focus_window"], [5.5, 10.5])
            self.assertTrue(out.is_file())

    def test_check_endpoints_triggers_alarms(self):
        with TemporaryDirectory() as tmp:
            img = Path(tmp) / "gif_001.jpg"
            Image.new("RGB", (504, 338), "gray").save(img)

            def fake_call(payload, questions, api_key, **kwargs):
                return ({
                    "answers": {
                        "border_clipped": {"noul": 0.88},
                        "watermark_or_caption": {"noul": 0.72},
                        "empty_ground_heavy": {"noul": 0.10},
                        "severe_banding": {"noul": 0.08},
                        "pass_tier": {"score": 0.9},
                    },
                    "usage": {"total_input_tokens": 1200, "total_output_tokens": 0},
                }, 180)

            out = Path(tmp) / "endpoint_radar.json"
            with patch.object(radar, "resolve_api_key", return_value=("fake-key", "test")), \
                 patch.object(radar, "call_decisions", side_effect=fake_call):
                res = radar.check_endpoints(img, out_path=out)
            flags = [a["flag"] for a in res["summary"]["alarms"]]
            self.assertEqual(flags, ["border_clipped", "watermark_or_caption"])
            self.assertFalse(res["summary"]["ok"])
            self.assertTrue(out.is_file())


if __name__ == "__main__":
    unittest.main()
