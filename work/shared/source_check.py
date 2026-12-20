"""Inspect a proposed interval before reframing or writing any GIF."""

import argparse
import json
from pathlib import Path
from statistics import median
import sys

import av
import cv2
import numpy as np

WORK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK / "shared"))
from kimidou.detectors import OnnxYoloDetector


def make_detector(model="yolo11n"):
    return OnnxYoloDetector(
        str(WORK / "models" / f"{model}.onnx"),
        conf=0.25,
        target_classes=("cat", "dog", "person"),
        max_detections=None,
    )


def thumbnail_features(frame):
    rgb = frame.reformat(width=112, height=112, format="rgb24").to_ndarray()
    # Keep the original coordinate system. Only suppress obvious outer bars
    # when measuring white cards; they are not content.
    rows = np.mean(rgb.max(axis=2) <= 16, axis=1) < 0.98
    columns = np.mean(rgb.max(axis=2) <= 16, axis=0) < 0.98
    active = rgb[np.ix_(rows, columns)]
    white_card = active.size > 0 and np.mean(active.min(axis=2) >= 244) >= 0.60
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    hist = cv2.calcHist([gray], [0], None, [32], [0, 256])
    cv2.normalize(hist, hist, alpha=1, norm_type=cv2.NORM_L1)
    return gray, hist, bool(white_card)


def suspected_cuts(jumps):
    """Find abrupt jumps even when adjacent shots share a similar histogram."""
    found = []
    for index, (time, pixel_jump, histogram_jump) in enumerate(jumps):
        strong_change = pixel_jump >= 0.25 and histogram_jump >= 0.34
        isolated_jump = False
        if 2 <= index < len(jumps) - 2 and pixel_jump >= 0.14:
            before = median(jump[1] for jump in jumps[index-2:index])
            after = median(jump[1] for jump in jumps[index+1:index+3])
            background = max(before, after)
            isolated_jump = pixel_jump >= 4 * background and pixel_jump - background >= 0.10
        if strong_change or isolated_jump:
            found.append(time)
    return found


def crop_detections(frame, time, detector, crop, dimensions):
    """Map proposals from a second pass back to the full source frame."""
    left, top, right, bottom = crop
    width, height = dimensions
    crop_width, crop_height = right-left, bottom-top
    if crop_width*crop_height >= 0.82*width*height:
        return []
    proposals = detector.detect(np.ascontiguousarray(frame[top:bottom, left:right]), time)
    result = []
    for proposal in proposals:
        box = proposal.to_dict()
        x1, y1, x2, y2 = (box[key] for key in ("x1", "y1", "x2", "y2"))
        if min(x1, y1, 1-x2, 1-y2) <= 0.02:
            continue
        result.append(dict(box, x1=(left+x1*crop_width)/width, y1=(top+y1*crop_height)/height,
                           x2=(left+x2*crop_width)/width, y2=(top+y2*crop_height)/height))
    return result


def duplicate_box(first, second):
    intersection = (
        max(0, min(first["x2"], second["x2"]) - max(first["x1"], second["x1"]))
        * max(0, min(first["y2"], second["y2"]) - max(first["y1"], second["y1"]))
    )
    a = (first["x2"] - first["x1"]) * (first["y2"] - first["y1"])
    b = (second["x2"] - second["x1"]) * (second["y2"] - second["y1"])
    return intersection / (a + b - intersection) >= 0.45


def check_source(source, start, end, detector, *, required_visible=1, crop=None,
                 refine_crop=False):
    """Return screening evidence. Missing boxes and visual changes merit review."""
    if not 0 <= start < end or required_visible < 1:
        raise ValueError("Expected an ordered source interval and a positive participant count")
    sampled = []
    frame_jumps = []
    white_times = []
    previous = None
    next_sample = start
    first_time = None
    source_duration = None
    with av.open(str(source)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 2
        dimensions = stream.width, stream.height
        if container.duration is not None:
            source_duration = container.duration / 1_000_000
        if crop is not None:
            x1, y1, x2, y2 = crop
            width, height = dimensions
            if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                raise ValueError("Crop must fit the original frame")
        for index, frame in enumerate(container.decode(stream)):
            if frame.pts is None:
                raise ValueError("Missing native presentation timestamp")
            time = float(frame.pts * frame.time_base)
            if time < start:
                continue
            if time >= end:
                break
            if first_time is None:
                first_time = time
            gray, hist, white_card = thumbnail_features(frame)
            if white_card:
                white_times.append(time)
            if previous is not None:
                old_gray, old_hist = previous
                pixel_jump = cv2.absdiff(gray, old_gray).mean() / 255
                histogram_jump = cv2.compareHist(hist, old_hist, cv2.HISTCMP_BHATTACHARYYA)
                frame_jumps.append((time, pixel_jump, histogram_jump))
            previous = gray, hist
            if time + 1e-7 < next_sample:
                continue
            next_sample += 0.125
            while next_sample <= time:
                next_sample += 0.125
            bgr = frame.to_ndarray(format="bgr24")
            full_boxes = [box.to_dict() for box in detector.detect(bgr, time)]
            boxes = list(full_boxes)
            if refine_crop and crop is not None and len(full_boxes) < required_visible:
                for box in crop_detections(bgr, time, detector, crop, dimensions):
                    if not any(duplicate_box(box, old) for old in boxes):
                        boxes.append(box)
            sampled.append(dict(index=index, time=time, boxes=boxes,
                                full_frame_box_count=len(full_boxes)))

    return summarize(
        sampled, dimensions, start, end, required_visible, crop,
        suspected_cuts(frame_jumps), white_times, first_time, source_duration,
    )


def summarize(sampled, dimensions, start, end, required_visible, crop,
              cut_times, white_times, first_time, source_duration):
    edge_hits = []
    crop_hits = []
    gaps = []
    missing_since = None
    width, height = dimensions
    for frame in sampled:
        time, boxes = frame["time"], frame["boxes"]
        if len(boxes) < required_visible:
            if missing_since is None:
                missing_since = time
        elif missing_since is not None:
            if time - missing_since >= 0.24:
                gaps.append([missing_since, time])
            missing_since = None
        for box in boxes:
            left, top, right, bottom = (box[k] for k in ("x1", "y1", "x2", "y2"))
            # Box proximity to an edge is evidence of risk, not a proof of clipping.
            if min(left, top, 1-right, 1-bottom) <= 0.012:
                edge_hits.append(time)
                break
        if crop is not None and any(
            box["x1"] * width < crop[0] - 1 or box["y1"] * height < crop[1] - 1
            or box["x2"] * width > crop[2] + 1 or box["y2"] * height > crop[3] + 1
            for box in boxes
        ):
            crop_hits.append(time)
    if missing_since is not None and end - missing_since >= 0.24:
        gaps.append([missing_since, end])
    coverage_short = (
        not sampled or first_time is None or first_time - start > 0.15
        or end - sampled[-1]["time"] > 0.25
        or (source_duration is not None and end > source_duration + 0.03)
    )
    flags = [name for name, condition in (
        ("source_edge_risk", edge_hits),
        ("actor_visibility_gap", gaps),
        ("proposed_crop_loses_boxes", crop_hits),
        ("shot_boundary_suspected", cut_times),
        ("white_card_suspected", white_times),
        ("insufficient_interval_coverage", coverage_short),
    ) if condition]
    return dict(
        start=start, end=end, dimensions=dimensions, crop=crop,
        required_visible_hint=required_visible, source_duration=source_duration,
        sampled=sampled, edge_hits=edge_hits, actor_gaps=gaps, crop_hits=crop_hits,
        suspected_cut_times=cut_times, white_card_times=white_times,
        status="needs_review" if flags else "no_risk_observed",
        flags=flags, semantic_completion_verified=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--start", type=float, required=True)
    parser.add_argument("--end", type=float, required=True)
    parser.add_argument("--required-visible", type=int, default=1)
    parser.add_argument("--crop", type=int, nargs=4)
    parser.add_argument("--refine-crop", action="store_true",
                        help="Also check within the supplied crop when full-frame actor evidence is sparse")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", choices=("yolo11n", "yolo11s"), default="yolo11n")
    args = parser.parse_args()
    result = check_source(args.source, args.start, args.end, make_detector(args.model),
                          required_visible=args.required_visible, crop=args.crop,
                          refine_crop=args.refine_crop)
    result["model"] = args.model
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(result, output, ensure_ascii=False, indent=2, allow_nan=False)
    print(result["status"], ", ".join(result["flags"]))


if __name__ == "__main__":
    main()
