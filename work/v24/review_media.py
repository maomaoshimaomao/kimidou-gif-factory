"""Contact sheets made from actual source and exported frames."""

from bisect import bisect_left
from collections import defaultdict
import math
from pathlib import Path
import re

import av
from PIL import Image, ImageDraw, ImageSequence


_CELL = (252, 310)
_COLUMNS = 4
_PAGE = 16


def _thumbnail(image):
    if isinstance(image, av.VideoFrame):
        image = image.to_image()
    image = image.convert("RGB")
    image.thumbnail((_CELL[0] - 8, _CELL[1] - 30))
    return image


def _save_sheet(pictures, path, title):
    if not pictures:
        raise ValueError("Cannot render an empty contact sheet")
    if path.exists():
        raise FileExistsError(path)
    width, height = _CELL
    cols = min(_COLUMNS, len(pictures))
    sheet = Image.new("RGB", (cols * width,
                              28 + height * math.ceil(len(pictures) / cols)), "#171717")
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 8), title, fill="white")
    for position, (index, instant, image) in enumerate(pictures):
        column, row = position % cols, position // cols
        x, y = column * width, 28 + row * height
        draw.text((x + 4, y + 4), f"#{index}  {instant:.6f}s", fill="white")
        sheet.paste(image, (x + (width - image.width) // 2, y + 22))
    sheet.save(path, quality=92)
    return str(path.resolve())


def _nearest(times, target, first=0, stop=None):
    stop = len(times) if stop is None else stop
    index = bisect_left(times, target, first, stop)
    choices = [i for i in (index - 1, index) if first <= i < stop]
    if not choices:
        raise ValueError("No source frames in sampling range")
    return min(choices, key=lambda i: (abs(times[i] - target), i))


def _window_samples(times, candidate):
    start, end = float(candidate["start"]), float(candidate["end"])
    if not (math.isfinite(start) and math.isfinite(end) and start < end):
        raise ValueError("Candidate range must be finite and increasing")
    first = bisect_left(times, start)
    stop = bisect_left(times, end)
    if stop <= first:
        raise ValueError("No native frame in candidate interval")
    indices = {
        _nearest(times, times[first] + (times[stop - 1] - times[first]) * part / 8,
                 first, stop)
        for part in range(9)
    }
    if candidate.get("turn") is not None:
        turn = float(candidate["turn"])
        if math.isfinite(turn):
            indices.add(_nearest(times, turn, first, stop))
    if first:
        indices.add(_nearest(times, start - 0.25, 0, first))
    if stop < len(times):
        indices.add(_nearest(times, end + 0.25, stop))
    return sorted(indices)


def make_source_packets(source: Path, rows: list, queue: list, output: Path):
    """Decode once; retain only selected thumbnails at native PTS."""
    source, output = Path(source), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if not rows or [row["index"] for row in rows] != list(range(len(rows))):
        raise ValueError("Expected complete contiguous source rows")
    times = [float(row["time"]) for row in rows]
    if not all(math.isfinite(t) for t in times) or any(
            second <= first for first, second in zip(times, times[1:])):
        raise ValueError("Source times must be finite and strictly increasing")

    overview_count = min(len(times), max(2, math.ceil((times[-1] - times[0]) / 1.5) + 1), 180)
    if overview_count == 1:
        overview = [0]
    else:
        overview = sorted({_nearest(times, times[0] + (times[-1] - times[0]) * i / (overview_count - 1))
                           for i in range(overview_count)})

    # A schedule frees each page's thumbnails as soon as its last frame is read.
    schedule = defaultdict(list)
    pages = {}
    partial = defaultdict(list)
    completed = {}

    def add_page(key, indices, filename, title):
        pages[key] = (len(indices), output / filename, title)
        for index in indices:
            schedule[index].append(key)

    overview_keys = []
    for offset in range(0, len(overview), _PAGE):
        key = ("overview", offset // _PAGE)
        overview_keys.append(key)
        add_page(key, overview[offset:offset + _PAGE],
                 f"overview_{offset // _PAGE + 1:03d}.jpg", "Full source overview")

    packet_keys = {}
    for item in queue:
        cid = str(item["id"])
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", cid) or cid in packet_keys:
            raise ValueError("Candidate ID must be unique and filename-safe")
        key = ("candidate", cid)
        packet_keys[cid] = key
        add_page(key, _window_samples(times, item), f"candidate_{cid}.jpg",
                 f"{cid}  {item['start']:.3f}s - {item['end']:.3f}s (includes context)")

    read = 0
    with av.open(str(source)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 2
        for index, frame in enumerate(container.decode(stream)):
            if index >= len(rows) or frame.pts is None:
                raise ValueError("Source decode differs from scan")
            instant = float(frame.pts * frame.time_base)
            if abs(instant - times[index]) > 1e-6:
                raise ValueError(f"Source PTS differs from scan at frame {index}")
            if "pts" in rows[index] and rows[index]["pts"] != frame.pts:
                raise ValueError(f"Source native PTS differs from scan at frame {index}")
            if index in schedule:
                thumbnail = _thumbnail(frame.to_image())
                for key in schedule[index]:
                    partial[key].append((index, instant, thumbnail))
                    count, filename, title = pages[key]
                    if len(partial[key]) == count:
                        completed[key] = _save_sheet(partial.pop(key), filename, title)
            read = index + 1
    if read != len(rows) or len(completed) != len(pages):
        raise ValueError("Source decode did not cover the complete scan")

    return {
        "overview": [completed[key] for key in overview_keys],
        "packets": {cid: [completed[key]] for cid, key in packet_keys.items()},
        "overview_frame_count": len(overview),
        "source_frames_read": read,
    }


def _gif_frames(path):
    elapsed = 0
    with Image.open(path) as animation:
        for index, frame in enumerate(ImageSequence.Iterator(animation)):
            yield index, elapsed / 1000, frame.convert("RGB")
            elapsed += frame.info["duration"]


def _mp4_frames(path):
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 2
        for index, frame in enumerate(container.decode(stream)):
            if frame.pts is None:
                raise ValueError("Exported MP4 missing native PTS")
            yield index, float(frame.pts * frame.time_base), frame


def make_export_packets(gif: Path, mp4: Path | None, output: Path, *, mp4_mode="full", gif_mode="full"):
    """Verify both streams and generate only the requested visual evidence."""
    if gif_mode not in ("full", "endpoints") or mp4_mode not in ("full", "anchors", "none"):
        raise ValueError("Invalid MP4 review mode")
    if mp4 is None and mp4_mode != "none":
        raise ValueError("MP4 path is required unless mp4_mode is 'none'")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    result = {}
    streams = [("gif", _gif_frames(gif))]
    if mp4 is None:
        result["mp4"] = {"frames": 0, "sheets": [], "review_frames": 0,
                         "review_indices": [], "review_mode": "none"}
    else:
        streams.append(("mp4", _mp4_frames(mp4)))
    for kind, frames in streams:
        pictures, sheets, count, indices = [], [], 0, []
        last_shown = -math.inf
        sample = kind == "mp4" and mp4_mode == "anchors"
        mode = gif_mode if kind == "gif" else mp4_mode
        title = f"Actual {kind.upper()} output ({mode})"
        pending = None

        def add(index, instant, image):
            indices.append(index)
            pictures.append((index, instant, _thumbnail(image)))
            if len(pictures) == _PAGE:
                filename = output / f"{kind}_{len(sheets) + 1:03d}.jpg"
                sheets.append(_save_sheet(pictures, filename, title))
                pictures.clear()

        for index, instant, image in frames:
            count += 1
            if mode == "none":
                continue
            if mode == "endpoints" and index:
                pending = (index, instant, image)
                continue
            if not sample or instant >= last_shown + 0.25 - 1e-8:
                add(index, instant, image)
                last_shown = instant
                pending = None
            else:
                pending = (index, instant, image)
        if pending is not None:
            add(*pending)
        if pictures:
            filename = output / f"{kind}_{len(sheets) + 1:03d}.jpg"
            sheets.append(_save_sheet(pictures, filename, title))
        if not count:
            raise ValueError(f"Empty {kind.upper()} output")
        result[kind] = {"frames": count, "sheets": sheets, "review_frames": len(indices),
                        "review_indices": indices, "review_mode": mode}
    return result
