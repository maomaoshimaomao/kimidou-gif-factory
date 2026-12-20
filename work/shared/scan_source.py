"""Measure local motion and transitions across a complete video at native PTS."""

import json
from pathlib import Path
import sys

import av
import cv2

WORK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK / "shared"))
from source_check import make_detector, suspected_cuts, thumbnail_features
from kimidou.motion_proposals import propose_motion_candidates
from kimidou.scoring import ObservationMaker, score_observations
from kimidou.video_decode import probe_video


def write_result(path, value):
    with Path(path).open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)


def scan_source(source):
    cv2.setNumThreads(1)
    detector = make_detector("yolo11s")
    probe = probe_video(source)
    maker = ObservationMaker()
    observations, native, jumps = [], [], []
    next_scan = probe["timeline_start"]
    previous = None
    with av.open(str(source)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 2
        for index, frame in enumerate(container.decode(stream)):
            if frame.pts is None:
                raise ValueError("Missing source frame PTS")
            instant = float(frame.pts * frame.time_base)
            if native and instant <= native[-1]["time"]:
                raise ValueError("Source frame PTS did not increase")
            gray, hist, white = thumbnail_features(frame)
            if previous is not None:
                old_gray, old_hist = previous
                jumps.append((instant, cv2.absdiff(gray, old_gray).mean() / 255,
                              cv2.compareHist(hist, old_hist, cv2.HISTCMP_BHATTACHARYYA)))
            previous = gray, hist
            width = min(frame.width, 640)
            height = round(frame.height * width / frame.width)
            bgr = frame.reformat(width=width, height=height, format="bgr24").to_ndarray()
            boxes = []
            sampled = instant >= next_scan - 1e-7
            if sampled:
                boxes = [box for box in detector.detect(bgr, instant)
                         if box.class_name in ("cat", "dog")]
                while next_scan <= instant + 1e-7:
                    next_scan += 0.125
            observations.append(maker.observe(instant, bgr, boxes))
            native.append(dict(index=index, time=instant, pts=frame.pts, white_card=white,
                               detector_sampled=sampled))
    if len(native) < 2:
        raise ValueError("At least two source frames are required")
    cuts = set(suspected_cuts(jumps))
    rows = score_observations(observations, with_cats=True)
    for record, row in zip(native, rows, strict=True):
        record.update({name: row[name] for name in (
            "boxes", "cat_motion", "background_motion", "contact_motion", "motion",
            "motion_speed_body_per_second", "roi_provenance", "roi_age_seconds",
        )})
        # The paired-frame motion estimator can report a cut several frames late.
        # Give shot ownership to the native adjacent-frame check instead.
        row.update(time=record["time"], scene_cut=record["time"] in cuts or record["white_card"])
    return dict(source=str(Path(source).resolve()), probe=probe, native_frames=len(native),
                detector="local YOLO11s ONNX CPU, 8 Hz; native motion at every frame",
                cuts=sorted(cuts), video_read_to_eof=True, rows=native,
                motion_proposals=propose_motion_candidates(rows))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_result(args.output, scan_source(args.video))
