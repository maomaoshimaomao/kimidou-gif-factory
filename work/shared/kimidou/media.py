"""Frame IO for videos, animated GIFs, animated WebP. Never mistake a still PNG named .gif for motion."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator
import math
import cv2
import numpy as np
from PIL import Image, ImageSequence

VIDEO_EXTS = {'.mp4', '.mov', '.mkv', '.avi', '.webm', '.m4v'}
IMAGE_EXTS = {'.gif', '.webp', '.png', '.jpg', '.jpeg'}
INPUT_EXTS = VIDEO_EXTS | IMAGE_EXTS

@dataclass
class MediaInfo:
    path: str
    format: str
    width: int
    height: int
    frames: int
    fps: float
    duration: float
    animated: bool
    kind: str


def inspect_media(file: Path) -> MediaInfo:
    # Pillow detects the actual magic/format, not the suffix.
    if file.suffix.lower() in IMAGE_EXTS:
        with Image.open(file) as im:
            n = int(getattr(im, 'n_frames', 1))
            dur = 0.0
            if n > 1:
                for fr in ImageSequence.Iterator(im):
                    fr.load()  # Animated WebP populates duration on decode.
                    dur += max(0, int(fr.info.get('duration', 0))) / 1000
            return MediaInfo(str(file), str(im.format or 'image'), im.width, im.height, n,
                             n / dur if dur > 0 else 0.0, dur, n > 1, 'animation' if n > 1 else 'still')
    from .video_decode import probe_video
    meta=probe_video(file)
    return MediaInfo(str(file),file.suffix[1:].upper(),meta['width'],meta['height'],meta['frames'],
                     meta['fps'],meta['duration'],meta['frames']!=1,'video')


def _resize(frame: np.ndarray, max_width: int) -> np.ndarray:
    h, w = frame.shape[:2]
    if w > max_width:
        return cv2.resize(frame, (max_width, max(1, int(h * max_width / w))), interpolation=cv2.INTER_AREA)
    return frame


def _gif_frames(file: Path) -> Iterator[tuple[float, np.ndarray, float]]:
    with Image.open(file) as im:
        t = 0.0
        for fr in ImageSequence.Iterator(im):
            fr.load()  # Duration may only become available after frame decoding.
            dur = max(0., float(fr.info.get('duration', 0)) / 1000)
            rgb = np.asarray(fr.convert('RGB'))
            yield t, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), dur
            t += dur


def analysis_frames(info: MediaInfo, analysis_fps: float | None = 8., max_width: int = 640) -> Iterator[tuple[float, np.ndarray]]:
    """Decode all native frames for None/0; a positive rate samples timestamps."""
    if analysis_fps is not None and (not math.isfinite(analysis_fps) or analysis_fps < 0):
        raise ValueError('analysis_fps must be None, zero, or positive and finite')
    native=analysis_fps is None or analysis_fps==0
    interval = None if native else 1. / analysis_fps
    next_at = -1e-6
    if info.kind == 'animation':
        for t, frame, _ in _gif_frames(Path(info.path)):
            if native or t + 1e-6 >= next_at:
                yield t, _resize(frame, max_width)
                if not native: next_at = (int((t+1e-6) / interval)+1) * interval
        return
    if info.kind == 'still':
        return
    from .video_decode import iter_video_frames
    for _,t,frame,_ in iter_video_frames(info,0,info.duration,max_width):
        if native or t+1e-6>=next_at:
            yield t,frame
            if not native: next_at=(int((t+1e-6)/interval)+1)*interval


def clip_frames(info: MediaInfo, start: float, end: float, fps: float = 12., max_width: int = 720) -> list[np.ndarray]:
    """Decode only selected interval, return uniform-fps frames. Output silent MP4 by design."""
    if end <= start: return []
    targets = start + np.arange(max(0,math.ceil((end-start)*fps-1e-9))) / fps
    if len(targets) < 2: return []
    output: list[np.ndarray] = []
    if info.kind == 'animation':
        frames = list(_gif_frames(Path(info.path)))
        if not frames: return []
        times = np.array([x[0] for x in frames])
        for t in targets:
            # Millisecond animation delays accumulated in binary floating point
            # can differ from the same output tick by one rounding ULP.
            j = min(len(frames) - 1, max(0, int(np.searchsorted(times, t+1e-9, side='right') - 1)))
            output.append(_resize(frames[j][1], max_width).copy())
        return output
    if info.kind != 'video': return []
    from .video_decode import iter_video_frames
    frames=list(iter_video_frames(info,start,end,max_width))
    if not frames:return []
    source_times=np.asarray([x[1] for x in frames])
    for t in targets:
        j=max(0,min(len(frames)-1,int(np.searchsorted(source_times,t+1e-9,side='right')-1)))
        output.append(frames[j][2].copy())
    return output
