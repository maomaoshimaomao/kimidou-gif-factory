"""Measure foreground change in the moving camera's coordinate system."""

from bisect import bisect_left
from pathlib import Path
from statistics import median
from zipfile import ZipFile

import av
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks


def camera_warp(old, new, background):
    points = cv2.goodFeaturesToTrack(old, 240, 0.01, 5, mask=background.astype(np.uint8))
    if points is None or len(points) < 12:
        return None
    moved, forward_ok, _ = cv2.calcOpticalFlowPyrLK(old, new, points, None)
    if moved is None:
        return None
    back, backward_ok, _ = cv2.calcOpticalFlowPyrLK(new, old, moved, None)
    if back is None:
        return None
    valid = (forward_ok[:, 0] != 0) & (backward_ok[:, 0] != 0)
    valid &= np.linalg.norm((back - points)[:, 0], axis=1) <= 1.5
    if valid.sum() < 12:
        return None
    matrix, inliers = cv2.estimateAffinePartial2D(points[valid], moved[valid],
        method=cv2.RANSAC, ransacReprojThreshold=1.8, maxIters=300)
    if matrix is None or inliers.mean() < 0.65:
        return None
    scale = np.hypot(*matrix[:, 0])
    if not 0.77 <= scale <= 1.30:
        return None
    return matrix


def local_change(old, new, old_mask, new_mask):
    height, width = new.shape
    size = (width, height)
    kernel = np.ones((9, 9), dtype=np.uint8)
    background = cv2.dilate(old_mask | new_mask, kernel) == 0
    affine = camera_warp(old, new, background)
    if affine is None:
        return None
    moved_old = cv2.warpAffine(old, affine, size)
    moved_mask = cv2.warpAffine(old_mask, affine, size, flags=cv2.INTER_NEAREST)
    valid = cv2.warpAffine(np.ones_like(old), affine, size, flags=cv2.INTER_NEAREST) > 0
    subject = (moved_mask | new_mask) > 0
    nearby = cv2.dilate(subject.astype(np.uint8), kernel) > 0
    background = valid & ~nearby
    measured = valid & subject
    if measured.sum() < 70 or background.mean() < 0.25:
        return None
    changed = cv2.absdiff(moved_old, new) >= 19
    bg = float(np.mean(changed[background]))
    if bg > 0.20:
        return None
    residual = max(0.0, float(np.mean(changed[measured])) - 1.5 * bg)
    return residual, bg, float(np.hypot(*affine[:, 0]))


def measure(source, tracking, rows):
    """Align adjacent short-interval frames on background, outside model masks."""
    data = tracking["mask_storage"]
    shape = tuple(data["shape"])
    native = {row["source_frame_index"]: row for row in tracking["frames"]}
    first, last = rows[0]["index"], rows[-1]["index"]
    scale = min(1.0, 448 / max(shape[1:]))
    reduced = (round(shape[2]*scale), round(shape[1]*scale))
    frames, aspects = [], []
    with ZipFile(Path(data["archive"])) as masks, av.open(str(source)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 2
        for index, frame in enumerate(container.decode(stream)):
            if index > last:
                break
            if index < first:
                continue
            raw = masks.read(f"{native[index]['frame_index']:06d}.bits")
            bits = np.unpackbits(np.frombuffer(raw, dtype=np.uint8), count=int(np.prod(shape)))
            mask = bits.reshape(shape).max(axis=0)
            moments = cv2.moments(mask, binaryImage=True)
            aspect = (0.5 * np.log(moments["mu20"] / moments["mu02"])
                      if min(moments["mu20"], moments["mu02"]) > 0 else np.nan)
            aspects.append(float(aspect))
            mask = cv2.resize(mask, reduced, interpolation=cv2.INTER_NEAREST)
            gray = frame.reformat(width=reduced[0], height=reduced[1], format="gray").to_ndarray()
            frames.append((gray, mask))
    if len(frames) != len(rows):
        raise ValueError("Local motion requires each native source frame")
    times = [row["time"] for row in rows]
    measurements = []
    for index, (frame, mask) in enumerate(frames):
        earlier = bisect_left(times, times[index] - 0.10, 0, index)
        if earlier < index and 0.055 <= times[index] - times[earlier] <= 0.14:
            old, old_mask = frames[earlier]
            measurements.append(local_change(old, frame, old_mask, mask))
        else:
            measurements.append(None)
    return measurements, np.array(aspects)


def find_turn(rows, measurements, aspects):
    """Find a compact-and-open cycle with separately confirmed camera scaling."""
    if len(rows) < 8 or not np.isfinite(aspects).all():
        return None
    times = [row["time"] for row in rows]
    cadence = median(np.diff(times))
    shape = gaussian_filter1d(aspects, 0.038 / cadence)
    troughs, _ = find_peaks(-shape, prominence=0.29, distance=max(1, round(.27/cadence)))
    crests, _ = find_peaks(shape, prominence=0.075)
    for middle in reversed(troughs):
        left = [point for point in crests if 0.16 <= times[middle]-times[point] <= 0.57
                and shape[point]-shape[middle] >= 0.29]
        right = [point for point in crests if 0.13 <= times[point]-times[middle] <= 0.55
                 and shape[point]-shape[middle] >= 0.34]
        if not left or not right:
            continue
        first, opened = int(left[-1]), int(right[0])
        # Require multiple independent background fits with camera scale change
        # in the follow-through. A mask swelling alone cannot establish zoom.
        scaling = [i for i in range(opened, len(rows))
                   if times[i]-times[opened] <= 0.40 and measurements[i] is not None
                   and abs(np.log(measurements[i][2])) >= 0.045]
        if len(scaling) < 3 or len({i for i in scaling if i-1 in scaling}) < 2:
            continue
        zoom_peak = max(scaling, key=lambda i: abs(np.log(measurements[i][2])))
        end = bisect_left(times, times[zoom_peak]+0.065)
        foreground = [item[0] for item in measurements[opened:zoom_peak+1] if item is not None]
        if (end >= len(rows) or times[end]-times[first] < 0.72
                or len(foreground) < 3 or median(foreground) < 0.27):
            continue
        return dict(start=times[first], end=times[end], turn=times[middle],
                    indices=[rows[first]["index"], rows[end-1]["index"]],
                    departure_log_aspect=float(shape[first]-shape[middle]),
                    return_log_aspect=float(shape[opened]-shape[middle]),
                    observed_zoom_scale=measurements[zoom_peak][2],
                    residual_foreground=median(foreground))
    return None
