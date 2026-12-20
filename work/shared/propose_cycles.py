"""Generate bounded, non-overlapping motion cycles from whole-source evidence."""
from bisect import bisect_left
from itertools import combinations
from statistics import median

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

MAX_EXPORTS = 4


def edge_distance(box):
    return min(box["x1"], box["y1"], 1 - box["x2"], 1 - box["y2"])


def pair_overlap(first, second):
    area = lambda box: (box["x2"] - box["x1"]) * (box["y2"] - box["y1"])
    intersection = (
        max(0, min(first["x2"], second["x2"]) - max(first["x1"], second["x1"]))
        * max(0, min(first["y2"], second["y2"]) - max(first["y1"], second["y1"]))
    )
    return intersection / max(1e-9, min(area(first), area(second)))


def choose_anchor(rows, candidate_start, candidate_end):
    """Prefer a distinct in-frame pair and retain a single-box fallback."""
    center = (candidate_start + candidate_end) / 2
    best = None
    for row in rows:
        if not candidate_start - 1.5 <= row["time"] <= candidate_end + 1.5:
            continue
        safe_boxes = [box for box in row["boxes"] if edge_distance(box) > 0.018]
        prompts = list(combinations(safe_boxes, 2)) + [(box,) for box in safe_boxes]
        for boxes in prompts:
            overlap = pair_overlap(*boxes) if len(boxes) == 2 else 0
            if overlap > 0.52:
                continue
            offset = max(candidate_start - row["time"], row["time"] - candidate_end, 0)
            score = (sum(box["confidence"] for box in boxes) - 0.48*overlap
                     - 0.24*offset - 0.022*abs(row["time"] - center))
            if best is None or score > best["score"]:
                best = dict(time=row["time"], index=row["index"], score=score,
                            overlap=overlap, boxes=list(boxes))
    return best


def source_regions(scan):
    """Divide into right-owned shots, excluding the white-title frames."""
    cuts = set(scan["cuts"])
    region = []
    for row in scan["rows"]:
        if row["time"] in cuts or row["white_card"]:
            if region:
                yield region, row["time"]
            region = []
        if not row["white_card"]:
            region.append(row)
    if region:
        yield region, scan["probe"]["timeline_end"]


def motion_curve(rows):
    values = []
    for row in rows:
        local, background = row["cat_motion"], row["background_motion"]
        if local is None or background is None:
            values.append(np.nan)
        else:
            values.append(max(0, local - 1.4*background))
    values = np.array(values)
    known = np.isfinite(values)
    cadence = median(b["time"] - a["time"] for a, b in zip(rows, rows[1:]))
    # Do not turn an unobserved frame into a false quiet endpoint.
    valid_weight = gaussian_filter1d(known.astype(float), sigma=0.085 / cadence)
    smooth = gaussian_filter1d(np.nan_to_num(values), sigma=0.085 / cadence)
    return np.divide(smooth, valid_weight, out=np.zeros_like(smooth), where=valid_weight > 0.5), (
        valid_weight > 0.5
    ), cadence


def region_candidates(rows, region_end):
    if len(rows) < 3 or region_end - rows[0]["time"] < 1:
        return []
    times = [row["time"] for row in rows]
    scores, observed, cadence = motion_curve(rows)
    peaks, properties = find_peaks(scores, height=0.105, prominence=0.044,
                                    distance=max(1, round(0.65 / cadence)))
    candidates = []
    for peak, prominence in zip(peaks, properties["prominences"], strict=True):
        time = times[peak]
        before = np.flatnonzero(observed[bisect_left(times, time - 1.28):
                                         bisect_left(times, time - 0.36)])
        after_start = bisect_left(times, time + 0.46)
        after = np.flatnonzero(observed[after_start:bisect_left(times, time + 1.36)]) + after_start
        before += bisect_left(times, time - 1.28)
        if not len(before) or not len(after):
            continue
        onset = int(before[np.argmin(scores[before])])
        recovery = int(after[np.argmin(scores[after])])
        if max(scores[onset], scores[recovery]) > 0.81 * scores[peak]:
            continue
        first = bisect_left(times, times[onset] - 0.10)
        exclusive = bisect_left(times, times[recovery] + 0.16)
        start, end = times[first], times[exclusive] if exclusive < len(rows) else region_end
        if exclusive - first < 3 or end - start < 0.75:
            continue
        in_clip = rows[first:exclusive]
        if sum(observed[first:exclusive]) / len(in_clip) < 0.72:
            continue
        sample = [row for row in in_clip if row["boxes"]]
        edge_rows = [row["time"] for row in sample
                     if any(edge_distance(box) <= 0.012 for box in row["boxes"])]
        background = median(row["background_motion"] for row in in_clip
                            if row["background_motion"] is not None)
        anchor = choose_anchor(rows, start, end)
        if anchor is None:
            continue
        score = (0.46*float(scores[peak]) + 0.39*float(prominence)
                 + 0.17*float(np.mean(scores[first:exclusive])) - 0.45*background
                 - 0.8*len(edge_rows)/max(1, len(sample)))
        candidates.append(dict(start=start, end=end, onset=times[onset], turn=time,
            settled=times[recovery], peak_motion=float(scores[peak]), prominence=float(prominence),
            release_motion=float(scores[recovery]), background_motion=background,
            selection_score=score, anchor=anchor, source_edge_evidence=edge_rows,
            interval_indices=[rows[first]["index"], in_clip[-1]["index"]],
            sam_interval=[min(start, anchor["time"]), max(in_clip[-1]["time"], anchor["time"])]))
    return candidates


def propose(scan):
    all_candidates = [candidate for rows, end in source_regions(scan)
                      for candidate in region_candidates(rows, end)]
    proposed = sorted(all_candidates, key=lambda item: (-item["selection_score"], item["start"]))
    shortlist = []
    for item in proposed:
        if item["source_edge_evidence"]:
            item["status"] = "source_edge_review"
        elif any(item["start"] < other["end"] and item["end"] > other["start"] for other in shortlist):
            item["status"] = "overlap_suppressed"
        elif len(shortlist) >= MAX_EXPORTS:
            item["status"] = "below_budget"
        else:
            item["rank"] = len(shortlist) + 1
            item["status"] = "shortlisted"
            shortlist.append(item)
    return proposed, shortlist
