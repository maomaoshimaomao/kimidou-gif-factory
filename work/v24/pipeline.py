"""V24. Guard framed graphics, and recover distinct turns before a shortened burst."""

import argparse
import json
from pathlib import Path
import sys

from local_motion import find_turn, measure

WORK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK / "v23"))
import auto_clip as v23
from propose_cycles import MAX_EXPORTS, choose_anchor, edge_distance, source_regions

v22 = v23.v22


def overlaps(start, end, intervals):
    return any(start < item["end"] and end > item["start"] for item in intervals)


def previous_search(scan, proposals, current, later, graphics):
    """Recover only the area masked by the original, overly wide selection."""
    end = later["start"]
    earlier = [item for item in proposals if item["status"] == "overlap_suppressed"
               and item["start"] < current["start"] < item["end"]
               and item["turn"] < end]
    if not earlier:
        return None
    before = max(earlier, key=lambda item: item["turn"])
    start = before["turn"] + 0.35
    if not 0.8 <= end-start <= 2.65 or overlaps(start, end, graphics):
        return None
    for region, region_end in source_regions(scan):
        if not region[0]["time"] <= start < end <= region_end:
            continue
        rows = [row for row in region if start <= row["time"] < end]
        if not rows or any(edge_distance(box) <= 0.012 for row in rows for box in row["boxes"]):
            return None
        allowed = [row for row in region if not overlaps(min(row["time"], start),
                   max(row["time"], end), graphics)]
        anchor = choose_anchor(allowed, rows[0]["time"], end)
        if anchor:
            return rows, anchor
    return None


def export_previous(scan, rows, tracking, folder):
    found = find_turn(rows, *measure(scan["source"], tracking, rows))
    if found is None:
        return None
    first, last = found["indices"]
    clip = scan["rows"][first:last+1]
    masks = [row for row in tracking["frames"] if first <= row["source_frame_index"] <= last]
    size = tracking["width"], tracking["height"]
    count = len(tracking["initial_boxes_normalized"])
    if (len(masks) != len(clip) or not all(v23.mask_clear(row, size, count) for row in masks)):
        return None
    plan = v22.plan_mask_framing(masks, *size, required_ids=range(1, count+1),
                                side_padding=0.18, vertical_padding=0.23, min_vertical_ratio=0.65)
    guard = v22.guard_crop_with_detections(plan, clip, *size)
    crop = v22.wide_crop(guard["combined_envelope"], *size) if count == 1 else guard["safe_crop"]
    media = v22.export_cycle(scan["source"], found["start"], found["end"], crop, folder, gif_colors=96)
    return dict(found, crop=crop, gif=media["gif"]["file"], native_frames=media["native_frames"],
                status="exported_for_visual_QA", action_type="unverified")


def remove_graphics(proposals, graphics):
    """Reapply the existing export budget after removing masked graphic scenes."""
    shortlist = []
    for candidate in proposals:
        candidate.pop("rank", None)
        start, end = candidate["start"], candidate["end"]
        if overlaps(start, end, graphics):
            candidate["status"] = "graphic_aperture_review"
        elif candidate["source_edge_evidence"]:
            candidate["status"] = "source_edge_review"
        elif overlaps(start, end, shortlist):
            candidate["status"] = "overlap_suppressed"
        elif len(shortlist) >= MAX_EXPORTS:
            candidate["status"] = "below_budget"
        else:
            candidate.update(status="shortlisted", rank=len(shortlist)+1)
            shortlist.append(candidate)
    return shortlist


def run(scan, output, *, skip_sam=False):
    from graphics import graphic_intervals
    graphics = graphic_intervals(scan["source"])
    proposals, shortlist = v22.propose(scan)
    if graphics:
        shortlist = remove_graphics(proposals, graphics)
    v22.write_result(output / "proposals.json", dict(candidates=proposals, graphic_intervals=graphics))
    results = []
    for candidate in ([] if skip_sam else shortlist):
        rank = candidate["rank"]
        folder = output / f"candidate_{rank:02d}"
        start, end = candidate["start"], candidate["end"]
        print(f"Checking V24 candidate {rank}: {start:.3f} to {end:.3f}", flush=True)
        original = v22.render_candidate(scan, candidate, folder)
        repaired, previous = None, None
        if original["status"] == "source_edge_review":
            evidence = json.loads((folder/"tracking"/"sam_evidence.json").read_text(encoding="utf8"))
            repaired = v23.recover_export(scan, candidate, evidence, folder/"recovered")
        if repaired:
            search = previous_search(scan, proposals, candidate, repaired, graphics)
            if search:
                rows, anchor = search
                tracking = v22.segment_video_interval(scan["source"],
                    min(rows[0]["time"], anchor["time"]), max(rows[-1]["time"], anchor["time"]),
                    anchor["boxes"], v22.SAM / "sam2.1_hiera_small.pt", folder / "previous_tracking",
                    prompt_time=anchor["time"], device="cuda", sam2_source_dir=v22.SAM / "official_sam2",
                    prompt_provenance="automatic_yolo11s_native_box")
                previous = export_previous(scan, rows, tracking, folder / "previous")
        results.append(dict(rank=rank, start=start, end=end, original=original,
                            recovered=repaired, previous=previous))
    v22.write_result(output / "result.json", dict(source=scan["source"], native_frames=scan["native_frames"],
        outputs=results, graphic_intervals=graphics, time_or_crop_supplied=False))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    scanned = v22.scan_source(args.video)
    v22.write_result(args.output / "scan.json", scanned)
    run(scanned, args.output)
