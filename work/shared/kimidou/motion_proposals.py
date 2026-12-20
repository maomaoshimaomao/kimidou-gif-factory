"""CPU native-cache motion proposals, independent of action/semantic gates.

Input cat_motion is the existing camera-registered changed-pixel fraction in
real cat ROIs. Neither a motion box nor a large whole-frame score is a cat ROI.
Output is a high-recall review proposal, never an energy or action label.
No models, labels, source IDs or GT files are loaded here. Physical timestamps
and existing ROI/camera evidence are preserved; unknown speed stays unknown.
"""
from __future__ import annotations

from collections import Counter, deque
from math import isfinite
from numbers import Real
from statistics import median


SCHEMA = 'kimidou-native-motion-proposal-v1'


def _finite(value):
    return isinstance(value, Real) and not isinstance(value, bool) and isfinite(value)


def _roi_boxes(row):
    provenance = row.get('roi_provenance')
    if provenance == 'observed':
        boxes = row.get('boxes') or []
    elif provenance in ('held_roi', 'tracked_roi'):
        age = row.get('roi_age_seconds')
        if (row.get('roi_series') is None or not _finite(age) or age < 0
                or age > (.35 if provenance == 'held_roi' else .8)):
            return []
        if provenance == 'tracked_roi':
            proof = row.get('roi_tracking') or {}
            if (proof.get('point_count', 0) < 8 or proof.get('fb_error_median_px', float('inf')) > 1.5
                    or proof.get('consistent_fraction', 0) < .65):
                return []
        # These coordinates were measured by the observation maker, not a
        # substitute detector, interpolation, or inferred body-part envelope.
        boxes = [dict(zip(('x1', 'y1', 'x2', 'y2'), r.get('roi_xyxy_normalized', [])))
                 for r in row.get('motion_speed_rois') or []]
    else:
        return []
    result = []
    for box in boxes:
        v = [box.get(k) for k in ('x1', 'y1', 'x2', 'y2')]
        if (box.get('class_name', 'cat') != 'cat' or not all(_finite(x) for x in v)
                or not (0 <= v[0] < v[2] <= 1 and 0 <= v[1] < v[3] <= 1)):
            continue
        result.append(v)
    return result


def _background_fraction(boxes):
    # Match the observation maker's exclusion margin; exact rectangle union.
    rectangles = [(max(0., a-.02), max(0., b-.02), min(1., c+.02), min(1., d+.02))
                  for a, b, c, d in boxes]
    xs = sorted({v for a, _, c, _ in rectangles for v in (a, c)})
    area = 0.
    for left, right in zip(xs, xs[1:]):
        intervals = sorted((b, d) for a, b, c, d in rectangles if a < right and c > left)
        end = -1.
        height = 0.
        for low, high in intervals:
            height += max(0., high-max(low, end))
            end = max(end, high)
        area += (right-left)*height
    return max(0., 1.-area)


def _camera_evidence(row, boxes):
    fields = ('camera_shift', 'camera_scale', 'alignment_method', 'alignment_inliers',
              'phase_response', 'alignment_background_before', 'alignment_background_after',
              'background_motion')
    evidence = {key: row.get(key) for key in fields}
    evidence['background_fraction_from_cat_boxes'] = _background_fraction(boxes)
    bg, shift, scale = (row.get(k) for k in ('background_motion', 'camera_shift', 'camera_scale'))
    supported, reason = False, 'camera_measurement_unavailable'
    if all(_finite(x) for x in (bg, shift, scale)) and 0 <= bg <= .12 and shift >= 0 and scale > 0:
        if shift <= .003 and abs(scale-1.) <= .01:
            supported, reason = True, 'no_material_registered_camera_transform'
        elif evidence['background_fraction_from_cat_boxes'] <= .12:
            reason = 'insufficient_visible_background_for_camera_validation'
        elif row.get('alignment_method') == 'ransac' and _finite(row.get('alignment_inliers')) and row['alignment_inliers'] >= .55:
            supported, reason = True, 'background_ransac_supported'
        elif row.get('alignment_method') == 'phase':
            before, after, response = (row.get(k) for k in (
                'alignment_background_before', 'alignment_background_after', 'phase_response'))
            if all(_finite(x) for x in (before, after, response)) and before >= 0 and after >= 0:
                if response >= .45 and before > 0 and after <= min(.02, before*.5):
                    supported, reason = True, 'phase_background_improvement_supported'
                elif (response >= .30 and shift <= .01 and abs(scale-1.) <= .01
                      and before <= .005 and after <= .002 and after <= before*.5
                      and bg <= .02):
                    # Global phase response also falls when a large foreground
                    # changes. With a small transform and measured almost static
                    # visible background, retain a proposal without upgrading
                    # the old optical-flow speed's trust flag.
                    supported, reason = True, 'small_shift_near_static_background'
                else:
                    reason = 'phase_background_or_transform_not_supported'
        else:
            reason = 'camera_transform_not_supported'
    elif _finite(bg) and bg > .12:
        reason = 'excessive_registered_background_motion'
    evidence.update(supported=supported, reason=reason)
    return evidence


def propose_motion_candidates(rows, *, min_local_motion=.03, min_contrast=.025,
                              min_rise=.025, baseline_seconds=.6,
                              recovery_seconds=.12, min_support_seconds=.05,
                              max_gap_seconds=.15):
    """Return local-motion envelopes for semantic review at original speed.

    A robust rolling baseline supplies a rise trigger. An absolute .12 local
    contrast trigger additionally preserves continuous/start-of-source action.
    Hysteresis measures envelope endpoints from observed support, rather than
    adding export padding or fixed peak-distance suppression. Cuts, missing
    ROIs/camera evidence and long native-frame gaps stop an envelope. Sustained
    grooming can be a proposal: semantic review must decide whether it is a
    burst. No proposal here is an automatic accepted clip.
    """
    params = (min_local_motion, min_contrast, min_rise, baseline_seconds,
              recovery_seconds, min_support_seconds, max_gap_seconds)
    if not all(_finite(v) and v > 0 for v in params):
        raise ValueError('motion proposal parameters must be positive finite numbers')
    rows = list(rows)
    times = [row.get('time') for row in rows]
    if any(not _finite(t) for t in times) or any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError('native physical timestamps must be finite and strictly increasing')
    events = []
    history = deque()
    active = []
    low_since = None
    low = 0.
    scene = 0
    previous = None

    def flush(boundary):
        nonlocal active, low_since
        if len(active) >= 2 and active[-1][0]['time']-active[0][0]['time'] >= min_support_seconds-1e-9:
            peak, _, camera, _ = max(active, key=lambda item: item[1])
            speed = peak.get('motion_speed_body_per_second')
            speed_available = bool(_finite(speed) and speed >= 0)
            native = {k: peak.get(k) for k in ('motion', 'cat_motion', 'background_motion', 'contact_motion',
                'comparison_span_seconds', 'roi_provenance', 'roi_series', 'roi_age_seconds',
                'motion_speed_quality')}
            native.update(local_background_contrast=peak['cat_motion']-peak['background_motion'],
                motion_speed_body_per_second=float(speed) if speed_available else None,
                speed_available=speed_available, motion_speed_trusted=peak.get('motion_speed_trusted') is True,
                support_row_count=len(active))
            camera = dict(camera, envelope_camera_reasons=dict(Counter(x[2]['reason'] for x in active)))
            events.append(dict(schema=SCHEMA, type='native_local_motion_candidate',
                time=peak['time'], active_start=active[0][0]['time'], active_end=active[-1][0]['time'],
                scene_id=active[0][3], camera_evidence=camera, native_features=native,
                boundary_reason=boundary, semantic_energy_verified=False,
                review_required=True))
        active, low_since = [], None

    for row in rows:
        t = row['time']
        boundary = None
        if row.get('scene_cut'):
            boundary = 'scene_cut'
        elif previous is not None:
            if t-previous['time'] > max_gap_seconds+1e-9:
                boundary = 'native_frame_gap'
            elif row.get('roi_series') != previous.get('roi_series'):
                boundary = 'roi_series_change'
        if boundary:
            flush(boundary)
            history.clear()
        if row.get('scene_cut'):
            scene += 1
            previous = row
            continue
        boxes = _roi_boxes(row)
        camera = _camera_evidence(row, boxes) if boxes else None
        local, bg = row.get('cat_motion'), row.get('background_motion')
        valid = (boxes and camera['supported'] and _finite(local) and 0 <= local <= 1
                 and _finite(bg) and 0 <= bg <= 1)
        if not valid:
            flush('unsupported_measurement')
            history.clear()
            previous = row
            continue
        value = max(0., local-bg)
        while history and t-history[0][0] > baseline_seconds+1e-9:
            history.popleft()
        baseline = median(v for _, v in history) if history else 0.
        mad = median(abs(v-baseline) for _, v in history) if history else 0.
        trigger = (local >= min_local_motion and value >= min_contrast
                   and (value-baseline >= max(min_rise, 3*mad) or value >= .12))
        if not active and trigger:
            low = max(min_contrast*.5, min(value*.6, baseline+min_rise*.5))
            active = [(row, value, camera, scene)]
        elif active:
            if value >= low:
                active.append((row, value, camera, scene))
                low_since = None
            else:
                low_since = t if low_since is None else low_since
                if t-low_since >= recovery_seconds-1e-9:
                    flush('measured_recovery')
        history.append((t, value))
        previous = row
    flush('end_of_available_measurements')
    return events
