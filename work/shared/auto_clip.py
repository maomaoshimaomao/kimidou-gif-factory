"""Experimental source-only automatic motion clipping, followed by visual QA."""
import argparse
from math import ceil, floor
from pathlib import Path
import sys

import av

from scan_source import WORK, make_detector, scan_source, write_result
from source_check import crop_detections
from propose_cycles import choose_anchor, propose
from kimidou.sam_framing import guard_crop_with_detections, plan_mask_framing, segment_video_interval

sys.path.insert(0, str(WORK / "shared"))
from render_cycle import export_cycle

SAM = WORK / "shared/sam"


def wide_crop(envelope, width, height, *, vertical_padding=0.17):
    if envelope is None:
        return [0, 0, width, height]
    _, top, _, bottom = envelope
    padding = max(height * 0.05, (bottom - top) * vertical_padding)
    return [0, max(0, floor(top-padding)), width, min(height, ceil(bottom+padding))]


def bounds_inside(scan, candidate):
    first, last = candidate["interval_indices"]
    return scan["rows"][first:last+1]


def improve_prompt(scan, candidate):
    anchor = candidate["anchor"]
    if len(anchor["boxes"]) == 2:
        return anchor
    width, height = scan["probe"]["width"], scan["probe"]["height"]
    rows = bounds_inside(scan, candidate)
    boxes = [box for row in rows for box in row["boxes"]]
    if not boxes:
        return anchor
    bounds = [0, min(box["y1"] for box in boxes)*height,
              width, max(box["y2"] for box in boxes)*height]
    crop = wide_crop(bounds, width, height, vertical_padding=0.35)
    detector = make_detector("yolo11s")
    sampled = {row["index"]: row for row in rows if row["detector_sampled"]}
    refined = []
    with av.open(scan["source"]) as container:
        container.streams.video[0].codec_context.thread_count = 2
        for index, frame in enumerate(container.decode(video=0)):
            if index > rows[-1]["index"]:
                break
            if index not in sampled:
                continue
            row = sampled[index]
            boxes = crop_detections(frame.to_ndarray(format="bgr24"), row["time"],
                                    detector, crop, (width, height))
            refined.append(dict(row, boxes=[box for box in boxes if box["class_name"] in ("cat", "dog")]))
    better = choose_anchor(refined, candidate["start"], candidate["end"])
    if better is not None and len(better["boxes"]) == 2:
        return dict(better, detector_second_pass_crop=crop)
    return anchor


def render_candidate(scan, candidate, directory):
    directory.mkdir()
    anchor = improve_prompt(scan, candidate)
    rows = bounds_inside(scan, candidate)
    tracking = segment_video_interval(scan["source"], min(rows[0]["time"], anchor["time"]),
        max(rows[-1]["time"], anchor["time"]), anchor["boxes"], SAM / "sam2.1_hiera_small.pt",
        directory / "tracking", prompt_time=anchor["time"], device="cuda",
        sam2_source_dir=SAM / "official_sam2", prompt_provenance="automatic_yolo11s_native_box")
    width, height = tracking["width"], tracking["height"]
    first, last = candidate["interval_indices"]
    mask_rows = [row for row in tracking["frames"] if first <= row["source_frame_index"] <= last]
    if [row["source_frame_index"] for row in mask_rows] != list(range(first, last+1)):
        raise RuntimeError("Mask evidence must cover the complete clip at native frame cadence")
    plan = plan_mask_framing(mask_rows, width, height, required_ids=range(1, len(anchor["boxes"])+1),
                             side_padding=0.18, vertical_padding=0.23, min_vertical_ratio=0.65)
    guard = guard_crop_with_detections(plan, rows, width, height)
    if plan["possible_source_clipping"]:
        decision = dict(status="source_edge_review", gif=None, prompt=anchor, crop=None,
                        source_edge_contacts=plan["source_edge_contacts"])
    else:
        use_wide = len(anchor["boxes"]) < 2 or bool(plan["missing"])
        crop = wide_crop(guard["combined_envelope"], width, height) if use_wide else guard["safe_crop"]
        audit = export_cycle(scan["source"], candidate["start"], candidate["end"], crop, directory / "media", gif_colors=96)
        decision = dict(status="exported_for_visual_QA", gif=audit["gif"]["file"], prompt=anchor, crop=crop,
                        full_width_fallback=use_wide, missing_mask_frames=len(plan["missing"]),
                        native_frames=len(mask_rows), sam_seconds=tracking["elapsed_seconds"],
                        participant_completeness="unverified", action_type="unverified")
    write_result(directory / "decision.json", decision)
    return decision


def run(scan, output):
    output = Path(output)
    candidates, shortlist = propose(scan)
    write_result(output / "proposals.json", dict(candidates=candidates, native_frames=scan["native_frames"]))
    executions = []
    for item in shortlist:
        print("tracking candidate", item["rank"], item["start"], item["end"], flush=True)
        decision = render_candidate(scan, item, output / f"candidate_{item['rank']:02d}")
        executions.append(dict(rank=item["rank"], start=item["start"], end=item["end"], **decision))
    write_result(output / "result.json", dict(source=scan["source"], native_frames=scan["native_frames"],
        outputs=executions, single_input_media=True, time_or_crop_supplied_by_user=False))
    return executions


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    scan = scan_source(args.video)
    write_result(args.output / "scan.json", scan)
    run(scan, args.output)
