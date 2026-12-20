"""Source-only V23. Recover a completed burst inside a rejected broad interval."""

import argparse
from bisect import bisect_left
import json
from pathlib import Path
import sys

import numpy as np
from scipy.signal import find_peaks

WORK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK / "shared"))
# Load this via a distinct module name to avoid importing this entry point again.
import importlib.util

_v22_spec = importlib.util.spec_from_file_location("v22_auto_clip", WORK / "shared/auto_clip.py")
v22 = importlib.util.module_from_spec(_v22_spec)
_v22_spec.loader.exec_module(v22)
from propose_cycles import edge_distance, motion_curve


def mask_clear(row, size, required):
    width, height = size
    if len(row["masks"]) != required:
        return False
    return all(min(x1, y1, width-x2, height-y2) > 2
               for x1, y1, x2, y2 in (mask["bbox"] for mask in row["masks"]))


def ground_motion_valid(row):
    return (row["cat_motion"] is not None and row["background_motion"] is not None
            and row["background_motion"] <= 0.18)


def settled_before_edge(scores, times, peak, last_safe, cadence):
    """Return the original frame at recovery, or none without a visible recovery."""
    first_review = bisect_left(times, times[peak] + 0.53)
    if first_review >= last_safe:
        return None
    # Stop at a genuine quiet change before a new rise. A very low absolute
    # motion threshold would merge successive turns in an ongoing grapple.
    valid_scores = scores[:last_safe+1]
    follow_ups, _ = find_peaks(valid_scores, prominence=max(0.012, 0.035*scores[peak]),
                               distance=max(1, round(0.18/cadence)))
    for point in follow_ups:
        if point <= first_review:
            continue
        valley = first_review + int(np.argmin(scores[first_review:point]))
        if valley > first_review and scores[valley] <= 0.87*scores[peak]:
            return valley
    for index in range(first_review, last_safe):
        if (scores[index] <= 0.60*scores[peak]
                and scores[index + 1] <= 0.63*scores[peak]
                and times[last_safe] - times[index] >= 0.15):
            return index
    return None


def recover_interval(scan, candidate, tracking):
    """Bound a salvage attempt by observed source edges and camera/ROI gaps."""
    source_rows = v22.bounds_inside(scan, candidate)
    if len(source_rows) < 3:
        return None
    mask_by_index = {row["source_frame_index"]: row for row in tracking["frames"]}
    masks = [mask_by_index[row["index"]] for row in source_rows]
    size = tracking["width"], tracking["height"]
    required = len(tracking["initial_boxes_normalized"])
    clear = [mask_clear(mask, size, required) and all(edge_distance(box) > 0.012
             for box in row["boxes"]) for row, mask in zip(source_rows, masks, strict=True)]
    times = [row["time"] for row in source_rows]
    peak = bisect_left(times, candidate["turn"])
    if peak >= len(times) or not clear[peak] or not ground_motion_valid(source_rows[peak]):
        return None
    before = max((index for index in range(peak) if not clear[index]), default=-1) + 1
    after = next((index for index in range(peak+1, len(clear)) if not clear[index]), len(clear))
    if after == len(clear) or times[after] - times[peak] < 0.70:
        return None

    # Do not bridge a blind lead-in caused by tracking loss or unstable camera.
    last_gap = next((index for index in range(peak-1, before-1, -1)
                     if not ground_motion_valid(source_rows[index])), before-1)
    first = max(before, last_gap+1)
    if times[peak] - times[first] > 0.70:
        first = bisect_left(times, times[peak] - 0.70)
    if times[peak] - times[first] < 0.20:
        return None

    scores, observed, cadence = motion_curve(source_rows)
    end = settled_before_edge(scores, times, peak, after-1, cadence)
    if end is None or times[after] - times[end] < 0.15 or times[end] - times[first] < 0.72:
        return None
    if not all(observed[first:end]) or not all(clear[first:end]):
        return None
    return dict(start=times[first], end=times[end], peak=times[peak],
                later_edge=times[after], old_interval=[candidate["start"], candidate["end"]],
                indices=[source_rows[first]["index"], source_rows[end-1]["index"]],
                source_mask_ids=required, settlement_motion=float(scores[end]))


def recover_export(scan, candidate, tracking, output):
    recovered = recover_interval(scan, candidate, tracking)
    if recovered is None:
        return None
    first, last = recovered["indices"]
    rows = scan["rows"][first:last+1]
    masks = [row for row in tracking["frames"] if first <= row["source_frame_index"] <= last]
    size = tracking["width"], tracking["height"]
    count = recovered["source_mask_ids"]
    plan = v22.plan_mask_framing(masks, *size, required_ids=range(1, count+1),
                                side_padding=0.18, vertical_padding=0.23, min_vertical_ratio=0.65)
    guard = v22.guard_crop_with_detections(plan, rows, *size)
    if plan["possible_source_clipping"] or plan["missing"]:
        return None
    crop = v22.wide_crop(guard["combined_envelope"], *size) if count < 2 else guard["safe_crop"]
    audit = v22.export_cycle(scan["source"], recovered["start"], recovered["end"], crop, output, gif_colors=96)
    recovered.update(status="exported_for_visual_QA", crop=crop, gif=audit["gif"]["file"],
                     native_frames=audit["native_frames"], participant_completeness="unverified")
    return recovered


def run(scan, destination):
    all_candidates, shortlist = v22.propose(scan)
    v22.write_result(destination / "proposals.json", dict(candidates=all_candidates))
    results = []
    for candidate in shortlist:
        rank = candidate["rank"]
        folder = destination / f"candidate_{rank:02d}"
        print("tracking V23 candidate", rank, candidate["start"], candidate["end"], flush=True)
        original = v22.render_candidate(scan, candidate, folder)
        repaired = None
        if original["status"] == "source_edge_review":
            evidence = json.loads((folder/"tracking"/"sam_evidence.json").read_text(encoding="utf8"))
            repaired = recover_export(scan, candidate, evidence, folder/"recovered")
        results.append(dict(rank=rank, original=original, recovered=repaired))
    v22.write_result(destination / "result.json", dict(source=scan["source"], native_frames=scan["native_frames"],
        outputs=results, time_or_crop_supplied=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    scanned = v22.scan_source(args.video)
    v22.write_result(args.output / "scan.json", scanned)
    run(scanned, args.output)
