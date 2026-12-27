"""Reusable source review for batch production. An export is a draft until reviewed."""
import argparse
from bisect import bisect_left
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import re
import sys

import av
import cv2
import numpy as np
from PIL import Image, ImageDraw

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE.parent.parent / "shared"))
sys.path.insert(0, str(BASE.parent))
from review_media import make_export_packets

_TV_LUMA_FORMATS = frozenset({"yuv420p", "yuv422p", "yuv444p", "nv12"})
_PLANAR_LUMA_FORMATS = _TV_LUMA_FORMATS | frozenset({"yuvj420p", "yuvj422p", "yuvj444p", "gray"})


def decode_thread_count() -> int:
    return min(4, max(2, os.cpu_count() or 2))


def luma_80x80(frame):
    """Extract an 80x80 int16 luminance tile directly from the Y plane (no sws_scale overhead)."""
    fmt = frame.format.name
    if fmt in _PLANAR_LUMA_FORMATS:
        plane = frame.planes[0]
        arr = np.frombuffer(plane, dtype=np.uint8).reshape(plane.height, plane.line_size)[:, :plane.width]
        gray = cv2.resize(arr, (80, 80), interpolation=cv2.INTER_AREA).astype(np.int16)
        color_range = getattr(frame, "color_range", None)
        is_full_range = (color_range == 2) or (fmt not in _TV_LUMA_FORMATS)
        scale = 1.0 if is_full_range else (255.0 / 219.0)
        return gray, scale
    return frame.reformat(width=80, height=80, format="gray").to_ndarray().astype(np.int16), 1.0


def overview_frames(samples, thumbnail):
    """A time grid plus the strongest local change in each time band."""
    frames, peaks = {}, {}
    first = next_grid = None
    for index, instant, score, frame in samples:
        if first is None:
            first = next_grid = instant
        pick = None
        if instant >= next_grid:
            pick = (index, instant, thumbnail(frame))
            frames[index] = pick
            next_grid = first + (math.floor((instant - first) / 3.75) + 1) * 3.75
        band = int((instant - first) / 4.5)
        if score >= 0.45 and (band not in peaks or score > peaks[band][0]):
            peaks[band] = score, pick or (index, instant, thumbnail(frame))
    if first is not None and index not in frames:
        frames[index] = (index, instant, thumbnail(frame))
    # The time grid keeps quiet and low-scoring sections visible.
    for _, pick in peaks.values():
        frames.setdefault(pick[0], pick)
    return [frames[i] for i in sorted(frames)]


def overview_indices(times, scores):
    return [i for i, _, _ in overview_frames(
        ((i, t, s, None) for i, (t, s) in enumerate(zip(times, scores, strict=True))),
        lambda _: None)]


def review_gaps(data):
    times, scores, indices = data["times"], data["scores"], data["overview_indices"]
    windows = []
    for left, right in zip(indices, indices[1:]):
        if times[right] - times[left] < 2.0:
            continue
        start = bisect_left(times, times[left] + 0.25, left, right)
        stop = bisect_left(times, times[right] - 0.25, start, right)
        if start < stop:
            peak = max(range(start, stop), key=scores.__getitem__)
            if scores[peak] >= 0.8:
                windows.append(dict(start=round(times[left], 3), end=round(times[right], 3),
                                    peak=round(times[peak], 3)))
    return windows


def thumbnail(frame, max_width=169, max_height=205):
    # Scale prior to converting to a Pillow image.
    scale = min(1, max_width / frame.width, max_height / frame.height)
    return frame.reformat(width=max(1, round(frame.width * scale)),
                          height=max(1, round(frame.height * scale)), format="rgb24").to_image()


def contact_sheets(frames, dest, label, *, dense=False, source_size=None):
    dest.mkdir(parents=True, exist_ok=True)
    if not frames:
        raise ValueError("No frames in the requested interval")
    pages = []
    columns, width, height, per_page = (5, 246, 324, 20) if dense else (7, 181, 230, 35)
    for offset in range(0, len(frames), per_page):
        page = frames[offset:offset + per_page]
        path = dest / f"{label}_{offset // per_page + 1:02d}.jpg"
        sheet = Image.new("RGB", (columns * width, math.ceil(len(page) / columns) * height), "#171717")
        draw = ImageDraw.Draw(sheet)
        for cell, (index, instant, image) in enumerate(page):
            x, y = (cell % columns) * width, (cell // columns) * height
            header = f"#{index}  {instant:.3f}s"
            if dense and source_size and cell == 0:
                header += f"  ({source_size[0]}x{source_size[1]})"
            draw.text((x + 5, y + 3), header, fill="white")
            if dense and source_size:
                src_w, src_h = source_size
                px = x + 26 + (220 - image.width) // 2
                py = y + 20
                sheet.paste(image, (px, py))
                draw.rectangle((px - 1, py - 1, px + image.width, py + image.height), outline="#4a4a4a")
                for ny in range(0, src_h + 1, 100):
                    ty = py + round(ny / src_h * (image.height - 1))
                    if ny % 200 == 0:
                        draw.line((px - 4, ty, px - 1, ty), fill="#ffb347")
                        draw.line((px + image.width, ty, px + image.width + 3, ty), fill="#ffb347")
                        draw.text((x + 2, max(y + 16, min(py + image.height - 8, ty - 5))), str(ny), fill="#cccccc")
                    else:
                        draw.line((px - 2, ty, px - 1, ty), fill="#888888")
                        draw.line((px + image.width, ty, px + image.width + 1, ty), fill="#888888")
                for nx in range(0, src_w + 1, 200):
                    tx = px + round(nx / src_w * (image.width - 1))
                    draw.line((tx, py - 3, tx, py - 1), fill="#7ec8e3")
                    draw.line((tx, py + image.height, tx, py + image.height + 2), fill="#7ec8e3")
                    draw.text((max(px - 4, min(x + width - 22, tx - 8)), py + image.height + 4), str(nx), fill="#9bd8ee")
            else:
                sheet.paste(image, (x + (width - image.width) // 2, y + 21))
        sheet.save(path, quality=90)
        pages.append(str(path.resolve()))
    return pages


def identity(source):
    info = source.stat()
    return {"path": str(source.resolve()), "bytes": info.st_size, "mtime_ns": info.st_mtime_ns}


def prepare(source, dest, expected_frames=None):
    state = identity(source)
    times = []
    scores = []

    def samples(container, stream):
        previous = None
        for index, frame in enumerate(container.decode(stream)):
            if frame.is_corrupt or frame.pts is None:
                raise ValueError("The source must contain complete native frames with PTS")
            instant = float(frame.pts * frame.time_base)
            if times and instant <= times[-1]:
                raise ValueError("Source PTS must increase")
            gray, luma_scale = luma_80x80(frame)
            score = 0.0
            if previous is not None:
                tiles = np.abs(gray - previous).reshape(5, 16, 5, 16).mean(axis=(1, 3))
                score = float(tiles.max() - np.median(tiles)) * luma_scale
            previous = gray
            times.append(instant)
            scores.append(round(score, 3))
            yield index, instant, score, frame

    with av.open(str(source)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = decode_thread_count()
        frames = overview_frames(samples(container, stream), thumbnail)
    if len(times) < 2 or (expected_frames is not None and len(times) != expected_frames):
        raise ValueError("Source frame count differs from the verified source")
    if identity(source) != state:
        raise ValueError("Source changed while preparing review")
    pages = contact_sheets(frames, dest, "overview")
    data = dict(source=state, times=times, scores=scores,
                overview_indices=[i for i, _, _ in frames], pages=pages)
    staged = dest / "timeline.tmp"
    staged.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    staged.replace(dest / "timeline.json")
    return data


def load_index(source, dest, expected_frames=None, *, require_overview=False):
    path = dest / "timeline.json"
    if path.is_file():
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["source"] == identity(source) and (
                not require_overview or all(Path(p).is_file() for p in data["pages"])):
            if expected_frames is not None and len(data["times"]) != expected_frames:
                raise ValueError("Indexed frame count differs from the verified source")
            return data
    return prepare(source, dest, expected_frames)


def focus(source, dest, label, times, start, end, rate, *, dense=True):
    from render_cycle import indexed_frames
    frames = []
    next_time = start
    source_size = None
    for index, frame, instant in indexed_frames(source, times, start, end):
        if frame.is_corrupt:
            raise ValueError("Corrupt native frame in review interval")
        if instant < start or instant > end or instant + 1e-6 < next_time:
            continue
        if source_size is None:
            source_size = (frame.width, frame.height)
        image = thumbnail(frame, 210, 284) if dense else thumbnail(frame)
        frames.append((index, instant, image))
        next_time = start + (math.floor((instant + 1e-6 - start) * rate) + 1) / rate
    return contact_sheets(frames, dest, label, dense=dense, source_size=source_size), len(frames)


def top_motion_peaks(times, scores, limit=3, min_gap=2.0):
    picks = []
    for idx in sorted(range(len(scores)), key=scores.__getitem__, reverse=True):
        if scores[idx] < 0.45:
            break
        t = times[idx]
        if all(abs(t - prev["time"]) >= min_gap for prev in picks):
            picks.append(dict(time=round(t, 3), score=round(scores[idx], 3)))
            if len(picks) >= limit:
                break
    return picks


def snap(times, value):
    pos = bisect_left(times, value)
    return min(times[max(0, pos - 1):pos + 1], key=lambda time: abs(time - value))


def record(review_dir, row, data, note, accepted):
    if not note.strip():
        raise ValueError("A source review note is required")
    bvid = row["bvid"]
    videos = review_dir / "records.json"
    results = json.loads(videos.read_text(encoding="utf-8-sig")) if videos.is_file() else {"videos": {}, "clips": []}
    clips = []
    for label, category, frame_count, verdict in accepted:
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", label) or not category.strip() or not verdict.strip():
            raise ValueError("Each accepted clip needs a safe label, category and explicit visual verdict")
        folder = review_dir / bvid / label
        gif = folder / "clip.gif"
        audit = json.loads((folder / "audit.json").read_text(encoding="utf-8"))
        if (Path(audit["source"]).resolve() != Path(row["raw"]).resolve() or not gif.is_file()
                or not (folder / "visual_evidence").is_dir() or int(frame_count) != audit["gif"]["decoded_frames"]):
            raise ValueError("Acceptance must match the reviewed output and its actual decoded frame count")
        with Image.open(gif) as im:
            if im.n_frames != int(frame_count) or im.n_frames < 2:
                raise ValueError(f"Actual GIF frame count mismatch for {gif}")
        clips.append(dict(bvid=bvid, start=audit["start"], end=audit["end"],
                          crop=audit["crop"], category=category, gif=str(gif.resolve()),
                          reviewed_gif_frames=int(frame_count), note=verdict))
    if len({(clip["start"], clip["end"]) for clip in clips}) != len(clips):
        raise ValueError("Source review has duplicate accepted intervals")
    results["videos"][bvid] = dict(status="reviewed_with_qualified_clips" if clips else "reviewed_no_qualified_clip",
                                   source_frames=row["decoded_frames"], actual_gif_reviewed=bool(clips),
                                   overview_frames_read=len(data["overview_indices"]), note=note)
    results["clips"] = [clip for clip in results["clips"] if clip["bvid"] != bvid] + clips
    staged = videos.with_name(f"{videos.name}.{os.getpid()}.tmp")
    staged.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    staged.replace(videos)
    return dict(reviewed_sources=len(results["videos"]), accepted_clips=len(results["clips"]))


def _is_safe_label(label: str, *, allow_overview: bool = False) -> bool:
    if not isinstance(label, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", label):
        return False
    if label == "source_review":
        return False
    if not allow_overview and (label == "overview" or label.startswith("overview_")):
        return False
    return True


def _resolve_verified_source(round_id: int, bvid: str):
    if str(BASE) not in sys.path:
        sys.path.insert(0, str(BASE))
    from publish_batch import is_uid_allowed

    if not re.fullmatch(r"BV[A-Za-z0-9]{10}", bvid):
        raise ValueError(f"Invalid Bilibili video ID: {bvid}")
    root = BASE / f"resume_round{round_id}"
    catalog = json.loads((root / "verified_catalog.json").read_text(encoding="utf-8-sig"))
    row = next((entry for entry in catalog["videos"] if entry["bvid"] == bvid), None)
    allow_any = bool(catalog.get("allow_any_author") or (row and row.get("allow_any_author")))
    if not row or not is_uid_allowed(row.get("uid"), allow_any=allow_any) or not (
            row["complete"] and row["native_pts_strict"] and row["download"] == 1):
        raise ValueError(f"Verified complete downloadable source required for {bvid}")
    source = (root / "raw" / f"{bvid}.mp4").resolve(strict=True)
    if source != Path(row["raw"]).resolve() or source.stat().st_size != row["bytes"]:
        raise ValueError(f"Source differs from its acquisition record for {bvid}")
    return row, source


def render_clip_job(
    review_dir: Path,
    round_id: int,
    bvid: str,
    label: str,
    start: float,
    end: float,
    crop: list[int],
    *,
    width: int | None = None,
    colors: int | None = None,
    fps: int | None = None,
    no_sweet_spot: bool = False,
    with_radar: bool = False,
    preloaded_source: Path | None = None,
    preloaded_times: list[float] | None = None,
) -> dict:
    from render_cycle import export_cycle, export_sweet_spot_cycle

    if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", label) or label == "source_review":
        raise ValueError(f"Invalid clip label: {label}")
    if not (0 <= float(start) < float(end) < math.inf):
        raise ValueError(f"Ordered finite interval required for {bvid}/{label}")
    crop_ints = [int(v) for v in crop]
    if len(crop_ints) != 4:
        raise ValueError(f"Crop must have 4 integers for {bvid}/{label}")

    folder = Path(review_dir).resolve() / bvid
    if preloaded_source is not None and preloaded_times is not None:
        source = preloaded_source
        times = preloaded_times
    else:
        row, source = _resolve_verified_source(round_id, bvid)
        data = load_index(source, folder / "source_review", row["decoded_frames"], require_overview=False)
        times = data["times"]

    s_snap, e_snap = snap(times, float(start)), snap(times, float(end))
    out = folder / label
    if width is None and colors is None and fps is None and not no_sweet_spot:
        audit = export_sweet_spot_cycle(
            source, s_snap, e_snap, crop_ints, out,
            native_timestamps=times, write_mp4_preview=False,
            force_256_colors=True, min_width_floor=460, min_fps_floor=12,
            sweet_low=4 * 1024 * 1024, sweet_target=int(4.85 * 1024 * 1024),
            sweet_high=int(5.6 * 1024 * 1024), hard_max=int(6.2 * 1024 * 1024),
            encoder="ffmpeg", bayer_scale=4,
        )
    else:
        chosen_colors = colors or 256
        audit = export_cycle(
            source, s_snap, e_snap, crop_ints, out, gif_cadence="adaptive",
            gif_width=width or 480, gif_colors=chosen_colors,
            native_timestamps=times, write_mp4_preview=False,
            gif_fps=fps or 15,
            palette_thumb=160 if chosen_colors >= 256 else 96,
            single_step_resize=True, encoder="ffmpeg", bayer_scale=4,
        )
    make_export_packets(out / "clip.gif", None, out / "visual_evidence",
                        mp4_mode="none", gif_mode="endpoints")
    result = dict(
        bvid=bvid, label=label, start=s_snap, end=e_snap, crop=crop_ints,
        frames=audit["gif"]["decoded_frames"], bytes=audit["gif"]["bytes"],
        mib=round(audit["gif"]["bytes"] / 1048576, 2),
        width=audit["gif"]["width"], height=audit["gif"]["height"],
        colors=audit["gif"]["colors"], fps=audit["gif"]["requested_fps"],
        gif=str(out / "clip.gif"),
        probes=(audit.get("sweet_spot") or {}).get("probes_run"),
    )
    if with_radar:
        try:
            if str(BASE) not in sys.path:
                sys.path.insert(0, str(BASE))
            import kimidou_radar
            ep = kimidou_radar.check_endpoints(
                out / "visual_evidence" / "gif_001.jpg",
                out_path=out / "endpoint_radar.json",
            )
            result["radar"] = ep.get("summary") if not ep.get("skipped") else {
                "skipped": True, "reason": ep.get("reason")
            }
        except Exception as radar_err:
            result["radar"] = {"error": repr(radar_err)}
    return result


def batch_focus_jobs(review_dir: Path, round_id: int, jobs: list[dict], *, workers: int = 2) -> dict:
    """Build focus contact sheets concurrently for multiple clips in a round."""
    review_root = Path(review_dir).resolve()
    workers = max(1, min(4, int(workers)))
    seen_targets: set[tuple[str, str]] = set()
    for job in jobs:
        bvid = job["bvid"]
        label = job.get("label", "a")
        if not _is_safe_label(label, allow_overview=False):
            raise ValueError(f"Unsafe focus label for {bvid}: {label!r}")
        key = (bvid, label)
        if key in seen_targets:
            raise ValueError(f"Duplicate focus target in batch: {bvid}/{label}")
        seen_targets.add(key)

    preloaded = {}
    for job in jobs:
        bvid = job["bvid"]
        if bvid not in preloaded:
            row, source = _resolve_verified_source(round_id, bvid)
            data = load_index(source, review_root / bvid / "source_review", row["decoded_frames"], require_overview=False)
            preloaded[bvid] = (source, data["times"])

    def _run_one(job: dict) -> dict:
        bvid = job["bvid"]
        label = job.get("label", "a")
        start, end = float(job["start"]), float(job["end"])
        if not (0 <= start < end < math.inf):
            raise ValueError(f"Ordered finite interval required for {bvid}/{label}")
        rate = float(job.get("rate", 10))
        if not (0 < rate <= 60):
            raise ValueError(f"Review rate must be in (0, 60] for {bvid}/{label}")
        source, times = preloaded[bvid]
        dest = review_root / bvid / "source_review"
        pages, count = focus(source, dest, label, times, start, end, rate)
        return dict(ok=True, bvid=bvid, label=label, pages=pages, images=count)

    results = []
    failed = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [(job, pool.submit(_run_one, job)) for job in jobs]
        for job, fut in futs:
            try:
                results.append(fut.result())
            except Exception as err:
                failed += 1
                results.append(dict(ok=False, bvid=job.get("bvid"), label=job.get("label", "a"), error=repr(err)))
    return dict(round=round_id, workers=workers, total=len(jobs), ok=len(jobs) - failed, failed=failed, results=results)


def batch_render_jobs(review_dir: Path, round_id: int, jobs: list[dict], *, workers: int = 2) -> dict:
    """Render multiple GIF clips concurrently in a single process (GIL released in FFmpeg/PyAV/OpenCV)."""
    review_root = Path(review_dir).resolve()
    workers = max(1, min(4, int(workers)))
    seen_targets: set[tuple[str, str]] = set()
    for job in jobs:
        bvid = job["bvid"]
        label = job.get("label", "final_01")
        if not _is_safe_label(label, allow_overview=True):
            raise ValueError(f"Unsafe render label for {bvid}: {label!r}")
        key = (bvid, label)
        if key in seen_targets:
            raise ValueError(f"Duplicate render target in batch: {bvid}/{label}")
        seen_targets.add(key)

    preloaded = {}
    for job in jobs:
        bvid = job["bvid"]
        if bvid not in preloaded:
            row, source = _resolve_verified_source(round_id, bvid)
            data = load_index(source, review_root / bvid / "source_review", row["decoded_frames"], require_overview=False)
            preloaded[bvid] = (source, data["times"])

    def _run_one(job: dict) -> dict:
        bvid = job["bvid"]
        source, times = preloaded[bvid]
        res = render_clip_job(
            review_root, round_id, bvid,
            job.get("label", "final_01"),
            float(job["start"]), float(job["end"]), job["crop"],
            width=job.get("width"), colors=job.get("colors"), fps=job.get("fps"),
            no_sweet_spot=bool(job.get("no_sweet_spot", False)),
            with_radar=bool(job.get("with_radar", False)),
            preloaded_source=source, preloaded_times=times,
        )
        res["ok"] = True
        return res

    results = []
    failed = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [(job, pool.submit(_run_one, job)) for job in jobs]
        for job, fut in futs:
            try:
                results.append(fut.result())
            except Exception as err:
                failed += 1
                results.append(dict(ok=False, bvid=job.get("bvid"), label=job.get("label", "final_01"), error=repr(err)))
    return dict(round=round_id, workers=workers, total=len(jobs), ok=len(jobs) - failed, failed=failed, results=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("review_dir", type=Path)
    parser.add_argument("round", type=int)
    parser.add_argument("bvid")
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("overview").add_argument("--expanded", action="store_true")
    decision = modes.add_parser("record")
    decision.add_argument("--note", required=True)
    decision.add_argument("--accept", action="append", nargs=4, default=[],
                          metavar=("LABEL", "CATEGORY", "DECODED_FRAMES", "VISUAL_VERDICT"))
    for mode in ("focus", "render"):
        command = modes.add_parser(mode)
        command.add_argument("label")
        command.add_argument("start", type=float)
        command.add_argument("end", type=float)
        if mode == "focus":
            command.add_argument("--rate", type=float, default=10)
        else:
            command.add_argument("crop", type=int, nargs=4)
            command.add_argument("--width", type=int, default=None,
                                 help="Explicit GIF width; omit to auto-escalate <3 MiB clips to 4-5 MiB sweet spot")
            command.add_argument("--colors", type=int, default=None)
            command.add_argument("--fps", type=int, default=None)
            command.add_argument("--no-sweet-spot", action="store_true",
                                 help="Disable automatic <3 MiB -> 4-5 MiB sweet-spot escalation")
            command.add_argument("--with-radar", action="store_true",
                                 help="Run gemini-decision-1 pre-QA alarm on visual_evidence/gif_001.jpg")
    args = parser.parse_args()
    if not re.fullmatch(r"BV[A-Za-z0-9]{10}", args.bvid):
        parser.error("Invalid Bilibili video ID")
    if args.mode in {"focus", "render"} and (not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", args.label)
            or args.label == "source_review" or not 0 <= args.start < args.end < math.inf):
        parser.error("A safe label and ordered, finite interval are required")
    root = BASE / f"resume_round{args.round}"
    catalog = json.loads((root / "verified_catalog.json").read_text(encoding="utf-8-sig"))
    row = next((entry for entry in catalog["videos"] if entry["bvid"] == args.bvid), None)
    if str(BASE) not in sys.path:
        sys.path.insert(0, str(BASE))
    from publish_batch import is_uid_allowed

    allow_any = bool(catalog.get("allow_any_author") or (row and row.get("allow_any_author")))
    if not row or not is_uid_allowed(row.get("uid"), allow_any=allow_any) or not (
            row["complete"] and row["native_pts_strict"] and row["download"] == 1):
        parser.error("A verified complete downloadable source is required")
    source = (root / "raw" / f"{args.bvid}.mp4").resolve(strict=True)
    if source != Path(row["raw"]).resolve() or source.stat().st_size != row["bytes"]:
        parser.error("Source differs from its acquisition record")
    folder = args.review_dir.resolve() / args.bvid
    dest = folder / "source_review"
    data = load_index(source, dest, row["decoded_frames"], require_overview=args.mode == "overview")
    times = data["times"]
    if args.mode == "record":
        result = record(args.review_dir.resolve(), row, data, args.note, args.accept)
    elif args.mode == "overview" and args.expanded:
        pages, count = focus(source, dest, "expanded", times, times[0], times[-1], 2.5, dense=False)
        result = dict(pages=pages, images=count, count=len(times))
    elif args.mode == "overview":
        scores = data.get("scores", [])
        result = dict(pages=data["pages"], images=len(data["overview_indices"]), count=len(times),
                      review_gaps=review_gaps(data),
                      max_score=round(max(scores), 3) if scores else 0.0,
                      top_peaks=top_motion_peaks(times, scores))
        radar_path = dest / "overview_radar.json"
        if radar_path.is_file():
            radar_doc = json.loads(radar_path.read_text(encoding="utf-8-sig"))
            result["radar"] = radar_doc.get("summary") if not radar_doc.get("skipped") else {
                "skipped": True, "reason": radar_doc.get("reason")
            }
    elif args.mode == "focus":
        if not 0 < args.rate <= 60:
            parser.error("Review rate must be positive and no greater than 60 fps")
        pages, count = focus(source, dest, args.label, times, args.start, args.end, args.rate)
        result = dict(pages=pages, images=count)
    else:
        result = render_clip_job(
            args.review_dir.resolve(), args.round, args.bvid, args.label,
            args.start, args.end, args.crop,
            width=args.width, colors=args.colors, fps=args.fps,
            no_sweet_spot=args.no_sweet_spot, with_radar=args.with_radar,
            preloaded_source=source, preloaded_times=times,
        )
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
