"""Local V24 proposal -> Work visual review -> verified GIF workflow.

The review decisions are deliberately supplied by the reviewer. A model score
or a generated preview cannot approve an export.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import sys

WORK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK / "shared"))
from render_cycle import export_cycle
from review_media import make_export_packets, make_source_packets


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_identity(path):
    stat = path.stat()
    return dict(path=str(path), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)


def check_source(run):
    data = read(run / "queue.json")
    source = Path(data["source"]["path"])
    if source_identity(source) != data["source"]:
        raise ValueError("Source changed since review preparation; prepare it again.")
    return source, data


def build_queue(proposals, analysis):
    queue = []
    for index, item in enumerate(proposals["candidates"], 1):
        entry = {k: item[k] for k in ("start", "end", "turn", "status", "selection_score", "source_edge_evidence")}
        entry.update(id=f"P{index:03d}", rank=item.get("rank"), suggestions=[])
        if item.get("rank"):
            folder = analysis / f"candidate_{item['rank']:02d}"
            for name in ("media", "recovered", "previous"):
                audit_path = folder / name / "audit.json"
                if audit_path.is_file():
                    audit = read(audit_path)
                    entry["suggestions"].append(dict(kind=name, start=audit["start"], end=audit["end"],
                        crop=audit["crop"], audit=str(audit_path.resolve()),
                        gif=str(audit_path.with_name("clip.gif").resolve())))
        # Keep all proposals, including suppressed, capped and edge-rejected ones.
        queue.append(entry)
    return queue


def prepare(source, run, existing_run=None, existing_scan=None, *, skip_sam=False):
    source, run = source.resolve(strict=True), run.resolve()
    identity = source_identity(source)
    run.mkdir(parents=True)
    if existing_run:
        analysis = existing_run.resolve(strict=True)
        scan_path = (existing_scan or analysis / "scan.json").resolve(strict=True)
        scan = read(scan_path)
        existing_result = read(analysis / "result.json")
        if (not scan.get("video_read_to_eof") or scan["native_frames"] != existing_result["native_frames"]
                or Path(scan["source"]).resolve() != source
                or Path(existing_result["source"]).resolve() != source):
            raise ValueError("Existing whole-source evidence does not match this video.")
        from kimidou.video_decode import probe_video
        probe = probe_video(source)
        if any(probe[key] != scan["probe"][key] for key in ("width", "height", "frames")):
            raise ValueError("Existing source geometry or frame count changed.")
    else:
        import pipeline
        analysis = run / "analysis"
        analysis.mkdir()
        scan = pipeline.v22.scan_source(source)
        scan_path = analysis / "scan.json"
        write(scan_path, scan)
        pipeline.run(scan, analysis, skip_sam=skip_sam)
    proposals = read(analysis / "proposals.json")
    queue = build_queue(proposals, analysis)
    packets = make_source_packets(source, scan["rows"], queue, run / "source_review")
    if source_identity(source) != identity or packets["source_frames_read"] != scan["native_frames"]:
        raise ValueError("Source changed or was not fully decoded during review preparation.")
    data = dict(source=identity, scan=str(scan_path), analysis=str(analysis), native_frames=scan["native_frames"],
                proposal_count=len(queue), candidates=queue, media=packets)
    write(run / "queue.json", data)
    print(f"Review queue: {len(queue)} proposals, {scan['native_frames']} source frames", flush=True)


def validate_decisions(decisions, queue, scan, proposals):
    if not isinstance(decisions.get("clips"), list) or not str(decisions.get("review_scope", "")).strip():
        raise ValueError("Missing review scope or clips list.")
    available = {row["id"] for row in queue["candidates"]}
    times = [float(row["time"]) for row in scan["rows"]] + [float(scan["probe"]["timeline_end"])]
    size = scan["probe"]["width"], scan["probe"]["height"]
    ids = set()
    approved = []
    for clip in decisions["clips"]:
        name = clip["id"]
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,39}", name) or name in ids:
            raise ValueError(f"Invalid or duplicate clip id: {name}")
        ids.add(name)
        references = clip.get("candidate_ids", [])
        if not isinstance(references, list) or not set(references) <= available:
            raise ValueError(f"Unknown proposal reference: {name}")
        if not references and clip.get("found_in_overview") is not True:
            raise ValueError(f"Specify proposals, or mark an overview discovery: {name}")
        if clip.get("source_complete") is not True or not str(clip.get("note", "")).strip():
            raise ValueError(f"Visual source review required: {name}")
        start, end = clip["start"], clip["end"]
        if (type(start) not in (int, float) or type(end) not in (int, float)
                or not math.isfinite(start) or not math.isfinite(end)
                or not times[0] <= start < end <= times[-1] + 1e-8):
            raise ValueError(f"Invalid time range: {name}")
        # Require actual half-open native frame boundaries, not rounded FPS positions.
        nearest = [min(times, key=lambda t: abs(t-x)) for x in (start, end)]
        if max(abs(start-nearest[0]), abs(end-nearest[1])) > 0.00001:
            raise ValueError(f"Use exact native time boundaries: {name}")
        if sum(start <= t < end for t in times[:-1]) < 2:
            raise ValueError(f"Clip is too short: {name}")
        if any(start < t < end for t in scan["cuts"]):
            raise ValueError(f"Clip crosses a detected cut: {name}")
        if any(start < x["end"] and end > x["start"] for x in proposals.get("graphic_intervals", [])):
            raise ValueError(f"Clip crosses a detected graphic aperture: {name}")
        crop = clip["crop"]
        if (not isinstance(crop, list) or len(crop) != 4 or any(type(x) is not int for x in crop)
                or not 0 <= crop[0] < crop[2] <= size[0] or not 0 <= crop[1] < crop[3] <= size[1]):
            raise ValueError(f"Invalid fixed crop: {name}")
        if not str(clip.get("category", "")).strip() or type(clip.get("intensity")) is not int or not 1 <= clip["intensity"] <= 5:
            raise ValueError(f"Category and intensity 1–5 are required: {name}")
        normalized = dict(clip, start=nearest[0], end=nearest[1])
        approved.append(normalized)
    ordered = sorted(approved, key=lambda x: x["start"])
    if any(a["end"] > b["start"] + 1e-8 for a, b in zip(ordered, ordered[1:])):
        raise ValueError("Approved clips overlap; resolve duplicate action cycles first.")
    return approved


def copy_reviewed_render(audit_path, source, clip, out):
    """Reuse a prior actual export only when source, boundaries and crop match."""
    audit = read(audit_path)
    if (Path(audit["source"]).resolve() != source or audit["crop"] != clip["crop"]
            or abs(audit["start"]-clip["start"]) > 1e-8 or abs(audit["end"]-clip["end"]) > 1e-8):
        raise ValueError(f"Prior export does not match the approved source interval: {clip['id']}")
    out.mkdir()
    shutil.copy2(audit_path.with_name("clip.gif"), out / "clip.gif")
    shutil.copy2(audit_path.with_name("preview.mp4"), out / "preview.mp4")
    audit["preview_file"] = str((out / "preview.mp4").resolve())
    audit["gif"]["file"] = str((out / "clip.gif").resolve())
    write(out / "audit.json", audit)
    return audit


def render(run, decisions_path, *, dense_preview=False, uniform_gif=False):
    run = run.resolve(strict=True)
    source, queue = check_source(run)
    scan, proposals = read(queue["scan"]), read(Path(queue["analysis"]) / "proposals.json")
    decisions = read(decisions_path)
    clips = validate_decisions(decisions, queue, scan, proposals)
    native_times = [float(row["time"]) for row in scan["rows"]]
    staging = run / "reviewed_previews"
    staging.mkdir()
    results = []
    for clip in clips:
        out = staging / clip["id"]
        if clip.get("reuse_audit"):
            audit = copy_reviewed_render(Path(clip["reuse_audit"]), source, clip, out)
        else:
            audit = export_cycle(source, clip["start"], clip["end"], clip["crop"], out,
                                 gif_cadence="uniform" if uniform_gif else "adaptive",
                                 native_timestamps=native_times)
        media = make_export_packets(out / "clip.gif", out / "preview.mp4", out / "visual_evidence",
                                    mp4_mode="full" if dense_preview else "none",
                                    gif_mode="full" if dense_preview else "endpoints")
        if media["mp4"]["frames"] != audit["native_frames"] or media["gif"]["frames"] != audit["gif"]["decoded_frames"]:
            raise ValueError(f"Decoded output count does not match audit: {clip['id']}")
        results.append(dict(id=clip["id"], clip=clip, media=media,
            gif=str(out / "clip.gif"), mp4=str(out / "preview.mp4"),
            gif_sha256=digest(out / "clip.gif"), mp4_sha256=digest(out / "preview.mp4")))
    write(run / "render_manifest.json", dict(source=queue["source"], review_scope=decisions["review_scope"],
        reviewed_previews=results, rejected_proposals=decisions.get("rejected", [])))
    print(f"{len(results)} actual outputs ready for visual QA; nothing published.", flush=True)


def publish(run, qa_path):
    run = run.resolve(strict=True)
    source, queue = check_source(run)
    rendered = read(run / "render_manifest.json")
    qa = read(qa_path)
    entries = qa.get("clips")
    if not isinstance(entries, list):
        raise ValueError("Actual output QA list required.")
    labels = {row["id"]: row for row in entries}
    expected = {row["id"] for row in rendered["reviewed_previews"]}
    if len(labels) != len(entries) or set(labels) != expected:
        raise ValueError("Every staged actual output needs a unique verdict.")
    passed = []
    for item in rendered["reviewed_previews"]:
        label = labels[item["id"]]
        if (label.get("gif_sha256") != item["gif_sha256"] or label.get("mp4_sha256") != item["mp4_sha256"]
                or digest(item["gif"]) != item["gif_sha256"] or digest(item["mp4"]) != item["mp4_sha256"]):
            raise ValueError(f"Output changed since QA: {item['id']}")
        preview = item["media"]["mp4"]
        mode = preview.get("review_mode", "full")
        if (label.get("reviewed_gif_frames") != item["media"]["gif"].get("review_frames", item["media"]["gif"]["frames"])
                or label.get("reviewed_mp4_frames") != preview.get("review_frames", preview["frames"])
                or label.get("mp4_review_mode", "full") != mode
                or not str(label.get("note", "")).strip()):
            raise ValueError(f"Actual frame review evidence required: {item['id']}")
        if label.get("verdict") not in ("accept", "reject"):
            raise ValueError(f"Invalid verdict: {item['id']}")
        if label["verdict"] == "accept":
            if not all(label.get(k) is True for k in ("complete_action", "no_added_crop_loss", "single_scene", "real_action")):
                raise ValueError(f"Accept requires positive visual checks: {item['id']}")
            passed.append((item, label))
    passed.sort(key=lambda pair: (-pair[0]["clip"]["intensity"], pair[0]["clip"]["start"]))
    final = run / "final"
    final.mkdir()
    records = []
    for rank, (item, label) in enumerate(passed, 1):
        clip = item["clip"]
        filename = f"{rank:03d}_{clip['id']}.gif"
        shutil.copy2(item["gif"], final / filename)
        records.append(dict(file=filename, source=str(source), start=clip["start"], end=clip["end"],
            category=clip["category"], intensity=clip["intensity"], crop=clip["crop"],
            candidate_ids=clip["candidate_ids"], source_review=clip["note"], output_review=label["note"],
            gif_sha256=item["gif_sha256"]))
    write(final / "manifest.json", dict(source=str(source), native_frames=queue["native_frames"],
        proposal_count=queue["proposal_count"], review_scope=rendered["review_scope"],
        approved=len(records), rejected_actual_outputs=len(entries)-len(records), clips=records))
    with (final / "manifest.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        fields = ("file", "source", "start", "end", "category", "intensity", "crop", "candidate_ids",
                  "source_review", "output_review")
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    print(f"Published {len(records)} visually approved GIF(s): {final}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    stage = sub.add_parser("prepare", help="Analyze source and create reviewer queue")
    stage.add_argument("video", type=Path)
    stage.add_argument("run", type=Path)
    stage.add_argument("--existing-run", type=Path)
    stage.add_argument("--existing-scan", type=Path)
    stage.add_argument("--skip-sam", action="store_true", help="Generate timeline and candidates without SAM previews")
    for name, flag in (("render", "decisions"), ("publish", "qa")):
        command = sub.add_parser(name)
        command.add_argument("run", type=Path)
        command.add_argument(flag, type=Path)
        if name == "render":
            command.add_argument("--dense-preview", action="store_true")
            command.add_argument("--uniform-gif", action="store_true")
    args = parser.parse_args()
    if args.command == "prepare":
        if args.existing_scan and not args.existing_run:
            parser.error("--existing-scan requires --existing-run")
        prepare(args.video, args.run, args.existing_run, args.existing_scan, skip_sam=args.skip_sam)
    elif args.command == "render":
        render(args.run, args.decisions, dense_preview=args.dense_preview, uniform_gif=args.uniform_gif)
    else:
        publish(args.run, args.qa)


if __name__ == "__main__":
    main()
