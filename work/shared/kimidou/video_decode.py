"""Native video presentation timestamps; no FPS-based timestamp synthesis."""
from __future__ import annotations
import math
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

from .media import _resize


def probe_video(path):
    file=Path(path)
    stat=file.stat()
    return _probe_video(str(file.resolve()),stat.st_mtime_ns,stat.st_size).copy()


@lru_cache(maxsize=32)
def _probe_video(filename,mtime,size):
    import av
    with av.open(filename) as container:
        if not container.streams.video:raise ValueError('Input has no video stream')
        stream=container.streams.video[0]
        fps=float(stream.average_rate or stream.base_rate or 25)
        frames=int(stream.frames or 0)
        duration=float((int(stream.start_time or 0)+stream.duration)*stream.time_base) if stream.duration is not None else None
        decoded=container.decode(stream)
        first=next(decoded,None)
        if first is None or first.pts is None or first.time_base is None:
            raise ValueError('Cannot establish actual first video presentation timestamp')
        timeline_start=float(first.pts*first.time_base)
        if frames==0 or duration is None:
            frames=1;last=first
            for frame in decoded:frames+=1;last=frame
            if last is None or last.pts is None or not last.duration:
                raise ValueError('Cannot establish actual video end timestamp')
            duration=float((last.pts+last.duration)*last.time_base)
        if not math.isfinite(timeline_start) or not math.isfinite(duration) or duration<=timeline_start:
            raise ValueError('Invalid actual video presentation interval')
        return {'width':stream.codec_context.width,'height':stream.codec_context.height,
                'frames':frames,'fps':fps,'duration':duration,
                'timeline_start':timeline_start,'timeline_end':duration,
                'playback_duration':duration-timeline_start}


def iter_video_frames(info, start, end, max_width=960):
    """Yield (decode_index, original_pts_seconds, BGR, display_duration_seconds).

    Frames overlapping [start,end) are returned; a frame whose next PTS equals
    start is not returned. Durations are the distance to the following PTS,
    except at EOF where the decoder's explicit frame duration is required.
    Raw PTS are never rebased to the first displayed frame. Missing or
    non-monotonic timestamps are errors rather than estimated times.
    """
    import av
    if (info.kind != 'video' or not math.isfinite(start) or not math.isfinite(end)
            or start < 0 or end <= start or not isinstance(max_width, int)
            or isinstance(max_width, bool) or max_width <= 0):
        raise ValueError('Invalid video interval or width')
    start_q, end_q = Fraction(str(start)), Fraction(str(end))
    with av.open(info.path) as container:
        if not container.streams.video:
            raise ValueError('Input has no video stream')
        previous = None
        for index, frame in enumerate(container.decode(container.streams.video[0])):
            if frame.pts is None or frame.time_base is None:
                raise ValueError(f'Missing presentation timestamp at frame {index}')
            pts = Fraction(frame.pts) * frame.time_base
            if previous is not None:
                prev_index, prev_pts, prev_frame = previous
                if pts <= prev_pts:
                    raise ValueError(f'Non-increasing presentation timestamp at frame {index}')
                if prev_pts < end_q and pts > start_q:
                    yield prev_index, float(prev_pts), _resize(prev_frame.to_ndarray(format='bgr24'), max_width), float(pts-prev_pts)
                if pts >= end_q:
                    return
            previous = (index, pts, frame)
        if previous is not None:
            index, pts, frame = previous
            if pts < end_q:
                duration = getattr(frame, 'duration', None)
                if duration is None or duration <= 0 or frame.time_base is None:
                    raise ValueError('Final frame duration unavailable; cannot establish its display interval')
                duration_q = Fraction(duration) * frame.time_base
                if end_q > pts + duration_q + Fraction(1, 1_000_000_000):
                    raise ValueError('Requested interval extends beyond final video frame')
                if pts + duration_q > start_q:
                    yield index, float(pts), _resize(frame.to_ndarray(format='bgr24'), max_width), float(duration_q)
