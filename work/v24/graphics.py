"""Conservative detection of stationary, chromatically matted circular video apertures."""

import math

import av
import cv2
import numpy as np


_SAMPLE_INTERVAL = 0.125
_MIN_PERSISTENCE = 0.75
_ANGULAR_POINTS = np.linspace(0, 2 * np.pi, 96, endpoint=False)
_RADIAL_X = np.cos(_ANGULAR_POINTS)
_RADIAL_Y = np.sin(_ANGULAR_POINTS)


def _color_distance(first, second):
    return abs((first - second + 90) % 180 - 90)


def _sample_ring(matte, x, y, radius):
    xs = np.rint(x + radius * _RADIAL_X).astype(int)
    ys = np.rint(y + radius * _RADIAL_Y).astype(int)
    height, width = matte.shape
    valid = (xs >= 0) & (xs < width) & (ys >= 0) & (ys < height)
    sampled = np.full(len(xs), np.nan)
    sampled[valid] = matte[ys[valid], xs[valid]]
    return sampled


def _radial_support(matte, x, y, radius):
    height, width = matte.shape
    if min(x, y, width - x, height - y) < 0.91 * radius:
        return None
    inside = _sample_ring(matte, x, y, 0.77 * radius)
    outside = _sample_ring(matte, x, y, 1.14 * radius)
    matched = np.isfinite(inside) & np.isfinite(outside)
    if matched.mean() < 0.75:
        return None
    outward_change = np.where(matched, outside - inside, 0)
    support = float(np.mean(outward_change))
    # A title may obscure part of the outline. Require the matte transition
    # in three separate quadrants rather than just one smooth edge.
    quadrants = outward_change.reshape(4, -1).mean(axis=1)
    if np.nanmean(inside) <= 0.22 and support >= 0.45 and np.count_nonzero(quadrants >= 0.14) >= 3:
        return support
    return None


def _aperture(image, border, anchor=None):
    height, width = image.shape[:2]
    hue, saturation, value = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).transpose(2, 0, 1)
    chromatic = (saturation > 85) & (value > 24)
    colors = hue[border & chromatic]
    if len(colors) < 0.67 * border.sum():
        return None
    counts = np.bincount(colors, minlength=180)
    dominant = int(np.argmax(sum(np.roll(counts, offset) for offset in range(-10, 11))))
    matte = chromatic & (_color_distance(hue.astype(np.int16), dominant) <= 10)
    border_coverage = float(np.mean(matte[border]))
    if border_coverage < 0.67 or not 0.25 <= float(matte.mean()) <= 0.85:
        return None

    shortest = min(height, width)
    if anchor is not None and _color_distance(anchor["hue"], dominant) <= 14:
        # Once a circle is measured, recheck its ring directly. The moving
        # image inside the aperture can intermittently mask the gray outline.
        support = _radial_support(matte, anchor["center_x"] * width,
                                  anchor["center_y"] * height, anchor["radius"] * shortest)
        if support is not None:
            return dict(anchor, hue=dominant, peripheral_matte=border_coverage, radial_support=support)

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    circles = cv2.HoughCircles(
        cv2.GaussianBlur(gray, (5, 5), 0),
        cv2.HOUGH_GRADIENT,
        dp=1,
        minDist=shortest / 3,
        param1=60,
        param2=14,
        minRadius=round(0.22 * shortest),
        maxRadius=round(0.53 * shortest),
    )
    if circles is None:
        return None
    for x, y, radius in circles[0]:
        support = _radial_support(matte, x, y, radius)
        if support is not None:
            return dict(center_x=float(x / width), center_y=float(y / height),
                        radius=float(radius / shortest), hue=dominant,
                        peripheral_matte=border_coverage, radial_support=support)
    return None


def _stationary(anchor, current):
    return (_color_distance(anchor["hue"], current["hue"]) <= 14
            and abs(anchor["center_x"] - current["center_x"]) <= 0.075
            and abs(anchor["center_y"] - current["center_y"]) <= 0.045
            and abs(anchor["radius"] - current["radius"]) <= 0.075)


def _record(run, end):
    if len(run) < 2 or run[-1][0] - run[0][0] < _MIN_PERSISTENCE:
        return None
    changes = [change for _, _, change in run[1:]]
    median_change = float(np.median(changes))
    if median_change > 0.06:
        return None
    return dict(start=run[0][0], end=end, kind="stationary_graphic_aperture",
                observed_samples=len(run),
                minimum_peripheral_matte=min(shape["peripheral_matte"] for _, shape, _ in run),
                minimum_radial_support=min(shape["radial_support"] for _, shape, _ in run),
                median_perimeter_change=median_change)


def graphic_intervals(source):
    """Return half-open media-time intervals with sustained composited-aperture evidence.

    All timing comes from decoded source timestamps at an approximately 8 Hz
    inspection cadence. Small logos, captions and full-frame static cameras do
    not suffice. This intentionally recognises a narrow class of graphics.
    """
    intervals = []
    run = []
    previous_perimeter = None
    border = None
    next_sample = -math.inf
    source_end = None
    with av.open(str(source)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 2
        for frame in container.decode(stream):
            if frame.pts is None or frame.time_base is None:
                continue
            instant = float(frame.pts * frame.time_base)
            source_end = instant + float((frame.duration or 0) * frame.time_base)
            if instant < next_sample - 1e-8:
                continue
            next_sample = instant + _SAMPLE_INTERVAL
            scale = 96 / min(frame.width, frame.height)
            width = round(frame.width * scale)
            height = round(frame.height * scale)
            image = frame.reformat(width=width, height=height, format="bgr24").to_ndarray()
            if border is None or border.shape != (height, width):
                border = np.ones((height, width), dtype=bool)
                border[5:-5, 5:-5] = False
            shape = _aperture(image, border, run[0][1] if run else None)
            if run and (shape is None or not _stationary(run[0][1], shape)
                        or instant - run[-1][0] > 0.25):
                # Do not extrapolate a graphic through a gap in native samples.
                stop = min(instant, run[-1][0] + 0.25)
                result = _record(run, stop)
                if result is not None:
                    intervals.append(result)
                run.clear()
            if shape is None:
                previous_perimeter = None
                continue
            perimeter = image[border].astype(np.int16)
            change = 0.0
            if run and previous_perimeter is not None and previous_perimeter.shape == perimeter.shape:
                change = float(np.mean(np.max(abs(perimeter - previous_perimeter), axis=1) > 24))
            previous_perimeter = perimeter
            run.append((instant, shape, change))
    if run and source_end is not None:
        result = _record(run, min(source_end, run[-1][0] + 0.25))
        if result is not None:
            intervals.append(result)
    return intervals
