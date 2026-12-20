"""Transparent, explainable, deliberately candidate-level scoring."""
from __future__ import annotations
from dataclasses import dataclass
from collections import deque
import math
import cv2
import numpy as np
from .detectors import CatBox

LABELS = {
    'faceoff_candidate': '双猫对峙/对视候选',
    'approach': '突然接近候选',
    'jumpin_candidate': '突然入镜候选',
    'burst_candidate': '局部动作爆发候选',
    'edge_activity_candidate': '画面边缘突发动静候选',
    'pause_candidate': '动作后停顿候选',
    'contact_burst_candidate': '双猫接触区突发动作候选（出爪/拍地待确认）',
    'lunge_recoil_candidate': '快速前探后退候选（威吓待确认）',
    'localized_action_candidate': '局部动作变化候选（待确认）',
}

LOCAL_ACTION_CONFIG = {'schema':'kimidou-local-action-v1','held_roi_max_seconds':.35,
                       'baseline_window_seconds':.45,'recovery_window_seconds':.40,
                       'minimum_local_motion':.03,'minimum_contrast':.025,
                       'minimum_peak_excess':.025,'minimum_fall':.02,
                       'minimum_recovery_duration_seconds':.05,'maximum_recovery_gap_seconds':.15,
                       'max_background_motion':.12,'minimum_camera_inlier_fraction':.55,
                       'camera_shift_review_threshold':.003,'support_seconds':.075,
                       'comparison_span_seconds':.10,'minimum_comparison_span_seconds':.08,
                       'maximum_comparison_span_seconds':.35,'tracked_roi_max_seconds':.8,
                       'tracking_min_points':8,'tracking_max_fb_error_px':1.5,
                       'tracking_min_consistent_fraction':.65,'tracking_max_step_fraction':.05,
                       'tracking_max_frame_gap_seconds':.15,'tracking_max_cumulative_fraction':.25,'phase_min_response':.45,
                       'phase_max_background_ratio':.5,'phase_max_background_residual':.02}

def clamp(x: float) -> float:
    return float(min(1.0, max(0.0, x)))

def best_pair(boxes: list[CatBox]) -> list[CatBox]:
    """Pick two prominent cats; under three cats this is trivial."""
    return sorted(boxes, key=lambda b: b.w * b.h * max(b.confidence, .3), reverse=True)[:2]


def pair_distance(boxes: list[CatBox]) -> float | None:
    if len(boxes) < 2: return None
    a, b = best_pair(boxes)
    return math.hypot(a.cx - b.cx, a.cy - b.cy)


def edge_distance(boxes: list[CatBox]) -> float | None:
    if len(boxes) < 2: return None
    a, b = best_pair(boxes)
    dx = max(0., a.x1 - b.x2, b.x1 - a.x2)
    dy = max(0., a.y1 - b.y2, b.y1 - a.y2)
    return math.hypot(dx, dy)


def box_motion(previous: list[CatBox], current: list[CatBox], dt: float) -> float:
    if not previous or not current or dt <= 0: return 0.
    prev = best_pair(previous)
    cur = best_pair(current)
    distances = []
    for b in cur:
        matching=[p for p in prev if b.track_id is not None and p.track_id==b.track_id]
        if not matching and b.track_id is not None and any(p.track_id is not None for p in prev):
            # A new cat entering the frame is not the displacement of an old cat.
            continue
        pool=matching if matching else prev
        distances.append(min(math.hypot(b.cx-p.cx,b.cy-p.cy) for p in pool))
    return max(distances, default=0.) / dt


@dataclass
class Observation:
    time: float
    boxes: list[CatBox]
    motion: float
    edge_motion: float
    scene_cut: bool = False
    camera_shift: float = 0.0  # normalized source-width movement estimated from background
    motion_box: tuple[float, float, float, float] | None = None  # candidate movement area, NOT a cat box
    cat_motion: float | None = None  # registered pixel motion inside detected cat boxes
    background_motion: float | None = None  # registered pixel motion outside cat boxes
    contact_motion: float | None = None  # pixels moving around interaction between a pair
    camera_scale: float = 1.0
    alignment_inliers: float = 0.0
    roi_provenance: str = 'none'
    roi_age: float | None = None
    roi_series: int | None = None
    comparison_span: float | None = None
    roi_tracking: dict | None = None
    alignment_method: str = 'none'
    phase_response: float | None = None
    alignment_background_before: float | None = None
    alignment_background_after: float | None = None
    motion_speed_body_per_second: float | None = None
    motion_speed_trusted: bool = False
    motion_speed_quality: str = 'unavailable'
    motion_speed_rois: list[dict] | None = None


class ObservationMaker:
    """Camera-compensated motion observation for stationary and slightly handheld recordings.

    Phase correlation aligns background translations before differencing. Ignore newly
    exposed border pixels so a moving camera isn't called a cat jumping in.
    """
    def __init__(self):
        self.previous_gray: np.ndarray | None = None
        self.previous_boxes: list[CatBox] = []
        self.last_detected_boxes: list[CatBox] = []
        self.last_detected_time: float | None = None
        self.frame_history = deque()
        self.roi_series = 0
        self.tracking_gray=None;self.tracking_points=None;self.tracking_boxes=[];self.tracking_time=None;self.tracking_origin=[]

    def _seed_tracking(self,gray,boxes,time):
        hh,ww=gray.shape;mask=np.zeros_like(gray)
        for b in boxes:
            x1=max(0,int(b.x1*ww));x2=min(ww,int(b.x2*ww));y1=max(0,int(b.y1*hh));y2=min(hh,int(b.y2*hh))
            if x2>x1 and y2>y1:mask[y1:y2,x1:x2]=255
        points=cv2.goodFeaturesToTrack(gray,maxCorners=100,qualityLevel=.01,minDistance=4,blockSize=5,mask=mask)
        self.tracking_gray=gray;self.tracking_time=float(time);self.tracking_boxes=list(boxes)
        self.tracking_origin=[(b.cx,b.cy) for b in boxes]
        self.tracking_points=points if points is not None and len(points)>=LOCAL_ACTION_CONFIG['tracking_min_points'] else None

    def _advance_tracking(self,gray,time):
        cfg=LOCAL_ACTION_CONFIG
        def fail(reason,**details):
            self.tracking_points=None
            self.tracking_failure={'status':'failed','reason':reason,**details}
            return None
        if (self.tracking_points is None or self.tracking_gray is None or self.tracking_time is None
            or gray.shape!=self.tracking_gray.shape or not 0<time-self.tracking_time<=cfg['tracking_max_frame_gap_seconds']):
            return fail('no_track_or_invalid_frame_gap')
        old=self.tracking_points
        forward,ok,_=cv2.calcOpticalFlowPyrLK(self.tracking_gray,gray,old,None,winSize=(21,21),maxLevel=3)
        if forward is None or ok is None:return fail('forward_flow_failed')
        backward,ok_back,_=cv2.calcOpticalFlowPyrLK(gray,self.tracking_gray,forward,None,winSize=(21,21),maxLevel=3)
        if backward is None or ok_back is None:return fail('backward_flow_failed')
        error=np.linalg.norm((backward-old).reshape(-1,2),axis=1)
        good=(ok.reshape(-1)>0)&(ok_back.reshape(-1)>0)&(error<=cfg['tracking_max_fb_error_px'])
        if good.sum()<cfg['tracking_min_points'] or good.mean()<cfg['tracking_min_consistent_fraction']:
            return fail('forward_backward_support_insufficient',point_count=int(good.sum()),point_total=len(old),consistent_fraction=float(good.mean()))
        delta=(forward-old).reshape(-1,2);median=np.median(delta[good],axis=0)
        consistent=good&(np.linalg.norm(delta-median,axis=1)<=2.)
        if consistent.sum()<cfg['tracking_min_points'] or consistent.sum()/len(old)<cfg['tracking_min_consistent_fraction']:
            return fail('motion_consistency_insufficient',point_count=int(consistent.sum()),point_total=len(old),consistent_fraction=float(consistent.sum()/len(old)))
        dx,dy=np.median(delta[consistent],axis=0);hh,ww=gray.shape
        if abs(dx)>ww*cfg['tracking_max_step_fraction'] or abs(dy)>hh*cfg['tracking_max_step_fraction']:
            return fail('excessive_step',delta_px=[float(dx),float(dy)])
        boxes=[]
        for b in self.tracking_boxes:
            x1,x2=max(0.,b.x1+float(dx)/ww),min(1.,b.x2+float(dx)/ww)
            y1,y2=max(0.,b.y1+float(dy)/hh),min(1.,b.y2+float(dy)/hh)
            if x2<=x1 or y2<=y1:return fail('tracked_roi_outside_frame')
            boxes.append(CatBox(x1,y1,x2,y2,b.confidence,b.track_id,b.class_name))
        cumulative=max((math.hypot(b.cx-origin[0],b.cy-origin[1]) for b,origin in zip(boxes,self.tracking_origin)),default=0.)
        if cumulative>cfg['tracking_max_cumulative_fraction']:return fail('excessive_cumulative_displacement',cumulative_shift_fraction=cumulative)
        self.tracking_gray=gray;self.tracking_time=float(time);self.tracking_boxes=boxes
        self.tracking_points=forward.reshape(-1,1,2)[consistent].copy()
        self.tracking_failure=None
        return {'status':'supported','point_count':int(consistent.sum()),'fb_error_median_px':float(np.median(error[consistent])),
                'consistent_fraction':float(consistent.sum()/len(old)),
                'delta_px':[float(dx),float(dy)],'cumulative_shift_fraction':cumulative,
                'roi_xyxy_normalized':[[b.x1,b.y1,b.x2,b.y2] for b in boxes],
                'coordinates_basis':'256px_width_working_frame'}

    def observe(self, time: float, frame: np.ndarray, boxes: list[CatBox]) -> Observation:
        if boxes:
            same=False
            if self.last_detected_time is not None and 0<=time-self.last_detected_time<=LOCAL_ACTION_CONFIG['held_roi_max_seconds']+1e-9:
                for a in self.last_detected_boxes:
                    for b in boxes:
                        if a.track_id is not None and b.track_id is not None:
                            same |= a.track_id==b.track_id
                        else:
                            same |= min(a.x2,b.x2)>max(a.x1,b.x1) and min(a.y2,b.y2)>max(a.y1,b.y1)
            if not same:self.roi_series+=1
            self.last_detected_boxes=list(boxes);self.last_detected_time=float(time)
            roi_boxes=list(boxes);roi_provenance='observed';roi_age=0.
        elif self.last_detected_time is not None and 0<=time-self.last_detected_time<=LOCAL_ACTION_CONFIG['held_roi_max_seconds']+1e-9:
            roi_boxes=list(self.last_detected_boxes);roi_provenance='held_roi';roi_age=float(time-self.last_detected_time)
        else:
            roi_boxes=[];roi_provenance='none';roi_age=None
        h, w = frame.shape[:2]
        reduced = cv2.resize(frame, (256, max(64, int(256 * h / w))))
        gray = cv2.GaussianBlur(cv2.cvtColor(reduced, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        tracking_evidence=None
        if boxes:
            self._seed_tracking(gray,boxes,time)
            self.tracking_failure=None
        elif self.last_detected_time is not None and 0<time-self.last_detected_time<=LOCAL_ACTION_CONFIG['tracked_roi_max_seconds']+1e-9:
            tracking_evidence=self._advance_tracking(gray,time)
            if tracking_evidence is not None and time-self.last_detected_time>LOCAL_ACTION_CONFIG['held_roi_max_seconds']:
                roi_boxes=list(self.tracking_boxes);roi_provenance='tracked_roi';roi_age=float(time-self.last_detected_time)
            if tracking_evidence is None:tracking_evidence=self.tracking_failure
        else:
            self.tracking_points=None
        history=[x for x in self.frame_history if LOCAL_ACTION_CONFIG['minimum_comparison_span_seconds']-1e-9 <= time-x[0] <= LOCAL_ACTION_CONFIG['maximum_comparison_span_seconds']+1e-9]
        reference=min(history,key=lambda x:abs((time-x[0])-LOCAL_ACTION_CONFIG['comparison_span_seconds'])) if history else None
        self.previous_gray=reference[1] if reference else None
        self.previous_boxes=reference[2] if reference else []
        comparison_span=float(time-reference[0]) if reference else None
        motion, edge, cut, shift_score, region = 0., 0., False, 0., None
        cat_activity, background_activity, contact_activity = None, None, None
        camera_scale, alignment_inliers = 1., 0.
        alignment_method='none';phase_response=None;alignment_before=None;alignment_after=None
        body_speed=None;speed_texture_ok=False;roi_speed_evidence=[]
        if self.previous_gray is not None and self.previous_gray.shape == gray.shape:
            old = self.previous_gray
            hh, ww = gray.shape
            valid = np.ones_like(gray, dtype=np.uint8)
            # Fit and validate camera motion on visible BACKGROUND whenever
            # possible. Foreground-heavy scenes otherwise align a cat's head
            # and turn stationary floor into the apparent action.
            background_mask=np.full_like(gray,255)
            for b in self.previous_boxes + roi_boxes:
                x1=max(0,int((b.x1-.02)*ww));x2=min(ww,int((b.x2+.02)*ww))
                y1=max(0,int((b.y1-.02)*hh));y2=min(hh,int((b.y2+.02)*hh))
                background_mask[y1:y2,x1:x2]=0
            enough_background=float((background_mask>0).mean())>.12
            (dx, dy), response = cv2.phaseCorrelate(old.astype(np.float32), gray.astype(np.float32))
            phase_response=float(response)
            candidates: list[tuple[np.ndarray,float,str]] = []
            if response >= .30 and abs(dx) < ww * .10 and abs(dy) < hh * .12 and (abs(dx)+abs(dy)) > .75:
                candidates.append((np.float32([[1, 0, dx], [0, 1, dy]]),0.,'phase'))
            # Camera zoom/rotation often defeats translation-only registration.
            # RANSAC requires the same motion in a majority of scene features;
            # an isolated moving cat is usually an outlier.
            if float((cv2.absdiff(gray, old) > 22).mean()) > .025:
                corners = cv2.goodFeaturesToTrack(old, maxCorners=350, qualityLevel=.01,
                                                  minDistance=6, blockSize=5,
                                                  mask=background_mask if enough_background else None)
                if corners is not None and len(corners) >= 14:
                    next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
                        old, gray, corners, None, winSize=(21,21), maxLevel=3)
                    if next_pts is not None and status is not None:
                        good = status.reshape(-1) > 0
                        src_pts, dst_pts = corners[good].reshape(-1,2), next_pts[good].reshape(-1,2)
                        if len(src_pts) >= 12:
                            fitted, inliers = cv2.estimateAffinePartial2D(
                                src_pts, dst_pts, method=cv2.RANSAC,
                                ransacReprojThreshold=2., maxIters=400)
                            if fitted is not None and inliers is not None:
                                scale = np.hypot(fitted[0,0], fitted[0,1])
                                angle = abs(np.degrees(np.arctan2(fitted[1,0], fitted[0,0])))
                                if (.75 <= scale <= 1.33 and angle < 10.0
                                    and float(inliers.mean()) >= .55
                                    and abs(fitted[0,2]) < ww * .30
                                    and abs(fitted[1,2]) < hh * .30):
                                    candidates.append((fitted.astype(np.float32),float(inliers.mean()),'ransac'))
            # Pick a transform only if it materially lowers residual motion,
            # with a valid-pixel mask to avoid border-related fake activity.
            raw_changed = float((cv2.absdiff(gray,old) > 22).mean())
            compare_mask=(background_mask>0) if enough_background else (valid>0)
            best_score = float((cv2.absdiff(gray,old)[compare_mask] > 22).mean())
            alignment_before=best_score
            best_old, best_valid = old, valid
            for candidate,candidate_inliers,candidate_method in candidates:
                aligned = cv2.warpAffine(old,candidate,(ww,hh),flags=cv2.INTER_LINEAR,
                                        borderMode=cv2.BORDER_REPLICATE)
                mask = cv2.warpAffine(valid,candidate,(ww,hh),flags=cv2.INTER_NEAREST,
                                      borderMode=cv2.BORDER_CONSTANT,borderValue=0)
                coverage = float(np.count_nonzero(mask)) / mask.size
                if coverage < .80: continue
                compare_valid=(mask>0)&compare_mask
                residual = float((cv2.absdiff(gray,aligned)[compare_valid]>22).mean()) if compare_valid.any() else 1.
                if residual < best_score * .94:
                    best_score, best_old, best_valid = residual, aligned, mask
                    shift_score = float(np.hypot(candidate[0,2]/ww,candidate[1,2]/hh))
                    camera_scale=float(np.hypot(candidate[0,0],candidate[0,1]))
                    alignment_inliers=candidate_inliers
                    alignment_method=candidate_method
            alignment_after=best_score
            old, valid = best_old, best_valid
            diff = cv2.absdiff(gray, old)
            changed = np.logical_and(diff > 22, valid > 0)
            motion = float(changed.sum() / max(1, np.count_nonzero(valid)))
            strip = max(4, int(ww * .16))
            side = np.concatenate((changed[:, :strip], changed[:, -strip:]), axis=1)
            side_valid = np.concatenate((valid[:, :strip], valid[:, -strip:]), axis=1)
            edge = float(side.sum() / max(1, np.count_nonzero(side_valid)))
            cut = motion > .70 and response < .40
            if roi_boxes:
                # YOLO boxes are normalized; masks use the *registered* residual,
                # not raw camera motion. This does not identify paws or a hiss.
                cats_mask = np.zeros_like(valid, dtype=np.uint8)
                for b in roi_boxes[:5]:
                    x1 = max(0, int((b.x1 - .03)*ww)); x2 = min(ww, int((b.x2 + .03)*ww))
                    y1 = max(0, int((b.y1 - .03)*hh)); y2 = min(hh, int((b.y2 + .03)*hh))
                    if x2 > x1 and y2 > y1: cats_mask[y1:y2, x1:x2] = 1
                inside = (cats_mask > 0) & (valid > 0)
                outside = (cats_mask == 0) & (valid > 0)
                if int(inside.sum()) > 150:
                    cat_activity = float(changed[inside].mean())
                    if comparison_span is not None and comparison_span>0:
                        flow=cv2.calcOpticalFlowFarneback(old,gray,None,.5,3,15,3,5,1.2,0)
                        for b in roi_boxes:
                            x1=max(0,int(b.x1*ww));x2=min(ww,math.ceil(b.x2*ww))
                            y1=max(0,int(b.y1*hh));y2=min(hh,math.ceil(b.y2*hh))
                            roi_mask=np.zeros_like(valid,dtype=np.uint8)
                            if x2>x1 and y2>y1:roi_mask[y1:y2,x1:x2]=1
                            roi_inside=(roi_mask>0)&(valid>0)
                            points=int(roi_inside.sum());feature_count=0;speed=None
                            if points>150:
                                feature_mask=np.uint8(roi_inside)*255
                                features=cv2.goodFeaturesToTrack(old,maxCorners=30,qualityLevel=.01,minDistance=4,mask=feature_mask)
                                feature_count=len(features) if features is not None else 0
                                magnitudes=np.linalg.norm(flow[roi_inside],axis=1)
                                body_length=max(x2-x1,y2-y1)
                                speed=float(np.percentile(magnitudes,95)/body_length/comparison_span)
                            roi_speed_evidence.append({'roi_xyxy_normalized':[b.x1,b.y1,b.x2,b.y2],
                                 'track_id':b.track_id,'roi_provenance':roi_provenance,
                                 'valid_pixel_count':points,'feature_count':feature_count,
                                 'body_length_working_pixels':max(x2-x1,y2-y1),
                                 'speed_body_per_second':speed})
                        eligible=[r['speed_body_per_second'] for r in roi_speed_evidence if r['feature_count']>=5 and r['speed_body_per_second'] is not None]
                        speed_texture_ok=bool(eligible)
                        body_speed=max(eligible) if eligible else None
                if int(outside.sum()) > 150:
                    background_activity = float(changed[outside].mean())
                if len(roi_boxes) >= 2:
                    a, b = best_pair(roi_boxes)
                    # A coarse shared-interaction ROI, intentionally larger than
                    # a paw to preserve recall. Only calls this a *candidate*.
                    mx = (a.cx+b.cx)*.5; my = (a.cy+b.cy)*.5
                    halfx = max(.09, min(.25, abs(a.cx-b.cx)*.42))
                    halfy = max(.09, min(.24, abs(a.cy-b.cy)*.40))
                    x1=max(0,int((mx-halfx)*ww)); x2=min(ww,int((mx+halfx)*ww))
                    y1=max(0,int((my-halfy)*hh)); y2=min(hh,int((my+halfy)*hh))
                    if x2>x1 and y2>y1:
                        roi_valid = valid[y1:y2,x1:x2] > 0
                        if int(roi_valid.sum()) > 100:
                            contact_activity = float(changed[y1:y2,x1:x2][roi_valid].mean())
            # Motion box from connected moving regions; never call this a cat detector.
            mask = np.uint8(changed) * 255
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            n, lab, stats, centroids = cv2.connectedComponentsWithStats(mask)
            components = [stats[k] for k in range(1, n) if stats[k, cv2.CC_STAT_AREA] > hh * ww * .0017]
            if components:
                largest = sorted(components, key=lambda a: a[cv2.CC_STAT_AREA], reverse=True)[:3]
                x1 = min(a[cv2.CC_STAT_LEFT] for a in largest)
                y1 = min(a[cv2.CC_STAT_TOP] for a in largest)
                x2 = max(a[cv2.CC_STAT_LEFT] + a[cv2.CC_STAT_WIDTH] for a in largest)
                y2 = max(a[cv2.CC_STAT_TOP] + a[cv2.CC_STAT_HEIGHT] for a in largest)
                region = (x1 / ww, y1 / hh, x2 / ww, y2 / hh)
        if cut:
            self.last_detected_boxes=[];self.last_detected_time=None
            self.frame_history.clear()
            self.tracking_points=None;tracking_evidence=None
            if roi_provenance in ('held_roi','tracked_roi'):
                roi_provenance='none';roi_age=None;cat_activity=None;contact_activity=None
        self.frame_history.append((float(time),gray,list(roi_boxes)))
        while self.frame_history and time-self.frame_history[0][0]>LOCAL_ACTION_CONFIG['maximum_comparison_span_seconds']+1e-9:
            self.frame_history.popleft()
        observation=Observation(float(time), boxes, motion, edge, cut, shift_score, region,
                           cat_activity, background_activity, contact_activity,camera_scale,alignment_inliers,
                           roi_provenance,roi_age,self.roi_series if roi_provenance!='none' else None,comparison_span,tracking_evidence,
                           alignment_method,phase_response,alignment_before,alignment_after)
        observation.motion_speed_body_per_second=body_speed
        changed=shift_score>LOCAL_ACTION_CONFIG['camera_shift_review_threshold'] or abs(camera_scale-1)>.01
        camera_ok=(not changed or (alignment_method=='ransac' and alignment_inliers>=LOCAL_ACTION_CONFIG['minimum_camera_inlier_fraction']) or
                   (alignment_method=='phase' and phase_response is not None and phase_response>=LOCAL_ACTION_CONFIG['phase_min_response']
                    and alignment_before is not None and alignment_before>0 and alignment_after is not None
                    and alignment_after<=alignment_before*LOCAL_ACTION_CONFIG['phase_max_background_ratio']
                    and alignment_after<=LOCAL_ACTION_CONFIG['phase_max_background_residual']))
        observation.motion_speed_trusted=bool(body_speed is not None and speed_texture_ok and not cut and camera_ok and
             background_activity is not None and background_activity<=LOCAL_ACTION_CONFIG['max_background_motion'] and roi_provenance!='none')
        observation.motion_speed_quality=('trusted_measurement' if observation.motion_speed_trusted else
              'insufficient_texture' if roi_speed_evidence and not speed_texture_ok else
              'no_measurement' if body_speed is None else
              'scene_cut' if cut else 'unreliable_camera_or_background')
        for roi in roi_speed_evidence:
            roi['trusted']=bool(observation.motion_speed_trusted and roi['feature_count']>=5 and roi['speed_body_per_second'] is not None)
        observation.motion_speed_rois=roi_speed_evidence
        return observation


def score_observations(obs: list[Observation], with_cats: bool) -> list[dict]:
    """Scores represent *candidate evidence*, not verified cat emotions or actions."""
    rows: list[dict] = []
    motion_history: deque[float] = deque(maxlen=20)
    cat_motion_history: deque[float] = deque(maxlen=20)
    still_for, pause_for = 0., 0.
    prev: Observation | None = None
    recent_burst = 0.
    for o in obs:
        dt = max(0., o.time - prev.time) if prev else 0.
        baseline = float(np.median(motion_history)) if motion_history else .0
        scores: dict[str, float] = {}
        if not o.scene_cut:
            # Both absolute movement and excess over the local camera-aligned baseline.
            # Cap baseline contribution: this avoids declaring 12s of camera jitter
            # one continuous 'sudden jump' while still detecting small local moves.
            excess = max(0., o.motion - baseline * 1.10)
            burst = clamp(max(excess * 8., (o.motion * 3.5 - baseline * 1.6)))
            if not prev: burst = 0.
            if len(motion_history) >= 4 and o.motion < .012: burst = 0.
            if with_cats and o.cat_motion is not None and o.background_motion is not None:
                # If almost all apparent activity is outside the cats, reduce the
                # generic motion cue. Do not erase it: the detector can miss paws.
                if o.background_motion > .075 and o.cat_motion < .7 * o.background_motion:
                    burst *= .48
            if burst >= .40: recent_burst = o.time
            scores['burst_candidate'] = burst
            if not with_cats:
                # Edge activity is only a location hint, never evidence a cat entered.
                edge_excess = max(0., o.edge_motion - baseline * 1.1)
                scores['edge_activity_candidate'] = clamp(edge_excess * 5.5) * .78
                if o.motion < max(.02, baseline * .45) and o.time - recent_burst < 1.8 and recent_burst > 0:
                    pause_for += dt
                    if pause_for >= .4:
                        scores['pause_candidate'] = clamp(.48 + .25 * min(pause_for, 1.))
                else:
                    pause_for = 0.
            if with_cats and len(o.boxes) >= 2:
                movement = box_motion(prev.boxes, o.boxes, dt) if prev else 0.
                nearest = edge_distance(o.boxes)
                closeness = clamp(1. - (nearest or 0.) / .24)
                is_still = movement < .13 and o.motion < .16
                still_for = still_for + dt if is_still and closeness > .45 else 0.
                live_history=cat_motion_history if cat_motion_history else motion_history
                if still_for >= .55 and sum(v>.002 for v in live_history)>=3:
                    scores['faceoff_candidate'] = min(.78, clamp(.41 + .36 * closeness * clamp(still_for / 1.0)))
                if prev and len(prev.boxes) >= 2 and dt > 0:
                    previous_distance = pair_distance(prev.boxes)
                    current_distance = pair_distance(o.boxes)
                    rate = max(0., ((previous_distance or 0.) - (current_distance or 0.)) / dt)
                    # Pairwise distance change is camera-translation invariant.
                    # Without a sustained geometric contraction, generic pixel
                    # motion cannot be called 'approach'.
                    scores['approach'] = clamp(rate * 1.8 + min(o.motion * 3., .15)) * (.55 + .45 * closeness) if rate > .035 else 0.
                if o.contact_motion is not None and o.cat_motion is not None:
                    local_baseline = float(np.median(cat_motion_history)) if cat_motion_history else .0
                    delta = max(0., o.cat_motion - local_baseline * 1.15)
                    bg = o.background_motion if o.background_motion is not None else 0.
                    local = max(delta, o.contact_motion - max(bg * 1.15, .018))
                    if local > .018 and o.contact_motion > max(.04, bg * 1.18):
                        scores['contact_burst_candidate'] = clamp((local * 4.2 + o.contact_motion * 1.1) * (.55 + .45 * closeness))
            else:
                still_for = 0.
            # Confirm entering cats across adjacent frames in a second pass.
        else:
            still_for, pause_for, recent_burst = 0., 0., 0.
        motion_history.append(o.motion)
        if o.cat_motion is not None: cat_motion_history.append(o.cat_motion)
        rows.append({
            'time': round(o.time, 4), 'boxes': [b.to_dict() for b in o.boxes],
            'motion': round(o.motion, 5), 'edge_motion': round(o.edge_motion, 5),
            'cat_motion': round(o.cat_motion, 5) if o.cat_motion is not None else None,
            'background_motion': round(o.background_motion, 5) if o.background_motion is not None else None,
            'contact_motion': round(o.contact_motion, 5) if o.contact_motion is not None else None,
            'camera_shift': round(o.camera_shift, 5),
            'camera_scale': round(o.camera_scale, 5),
            'alignment_inliers': round(o.alignment_inliers, 5),
            'alignment_method':o.alignment_method,'phase_response':o.phase_response,
            'alignment_background_before':o.alignment_background_before,'alignment_background_after':o.alignment_background_after,
            'motion_speed_body_per_second':o.motion_speed_body_per_second,
            'motion_speed_trusted':o.motion_speed_trusted,'motion_speed_quality':o.motion_speed_quality,
            'motion_speed_rois':o.motion_speed_rois,
            'roi_provenance': o.roi_provenance,
            'roi_age_seconds': round(o.roi_age,5) if o.roi_age is not None else None,
            'roi_series': o.roi_series,
            'roi_tracking': o.roi_tracking,
            'comparison_span_seconds': round(o.comparison_span,6) if o.comparison_span is not None else None,
            'local_action_config_schema': LOCAL_ACTION_CONFIG['schema'],
            'motion_box': list(o.motion_box) if o.motion_box else None,
            'scene_cut': o.scene_cut,
            'scores': {k: round(clamp(v), 4) for k, v in scores.items() if v > 0},
        })
        prev = o
    if with_cats:
        # Two-sided localized transient: the local change must rise over a
        # preceding baseline and subsequently subside. It is a proposal, not
        # an action class. Pure sustained activity has no recovery evidence.
        from bisect import bisect_left,bisect_right
        times=[o.time for o in obs]
        cfg=LOCAL_ACTION_CONFIG
        def usable_roi(v):
            if v.roi_provenance in ('observed','held_roi'):return True
            evidence=v.roi_tracking or {}
            return (v.roi_provenance=='tracked_roi' and evidence.get('point_count',0)>=cfg['tracking_min_points']
                    and evidence.get('fb_error_median_px',float('inf'))<=cfg['tracking_max_fb_error_px']
                    and evidence.get('consistent_fraction',0)>=cfg['tracking_min_consistent_fraction'])
        def camera_quality(v):
            changed=v.camera_shift>cfg['camera_shift_review_threshold'] or abs(v.camera_scale-1)>.01
            if not changed:return True
            if v.alignment_method=='ransac':return v.alignment_inliers>=cfg['minimum_camera_inlier_fraction']
            if v.alignment_method=='phase':
                before=v.alignment_background_before;after=v.alignment_background_after
                return (v.phase_response is not None and v.phase_response>=cfg['phase_min_response']
                        and before is not None and after is not None and before>0
                        and after<=before*cfg['phase_max_background_ratio']
                        and after<=cfg['phase_max_background_residual'])
            return False
        for i,o in enumerate(obs):
            local=o.cat_motion;bg=o.background_motion
            if (o.scene_cut or not usable_roi(o) or local is None or bg is None
                    or bg>cfg['max_background_motion'] or local<cfg['minimum_local_motion']
                    or local-bg<cfg['minimum_contrast']
                    or not camera_quality(o)):continue
            # Recovery must begin inside the normal window. Allow one bounded
            # later sample to confirm its duration at low frame rates.
            lo=bisect_left(times,o.time-cfg['baseline_window_seconds'])
            hi=bisect_right(times,o.time+cfg['recovery_window_seconds']+cfg['maximum_recovery_gap_seconds'])
            if o.roi_series is None:continue
            before=[];after=[]
            for v in reversed(obs[lo:i]):
                if v.scene_cut or v.roi_series!=o.roi_series:break
                before.append(v)
            before.reverse()
            for v in obs[i+1:hi]:
                if v.scene_cut or v.roi_series!=o.roi_series:break
                after.append(v)
            if len(before)<2 or len(after)<2:continue
            past=[v.cat_motion for v in before if v.cat_motion is not None and usable_roi(v)]
            future=[v.cat_motion for v in after if v.cat_motion is not None and usable_roi(v)]
            if len(past)<2 or len(future)<2:continue
            baseline=float(np.median(past))
            if local-baseline<cfg['minimum_peak_excess']:continue
            # A single low value may be a bad frame, not recovery. Require
            # sustained measured low values over real time; unknown frames,
            # unreliable ROIs and long gaps break the contiguous interval.
            recovery_start=None;recovery_end=None;last_low=None
            for v in after:
                good=(v.cat_motion is not None and usable_roi(v) and v.background_motion is not None
                      and v.background_motion<=cfg['max_background_motion'] and camera_quality(v)
                      and v.cat_motion<=local-cfg['minimum_fall'])
                if not good:
                    recovery_start=None;last_low=None;continue
                if last_low is None or v.time-last_low>cfg['maximum_recovery_gap_seconds']:
                    if v.time-o.time>cfg['recovery_window_seconds']+1e-9:break
                    recovery_start=v.time
                last_low=v.time
                if v.time-recovery_start>=cfg['minimum_recovery_duration_seconds']-1e-9:
                    recovery_end=v.time;break
            if recovery_end is None:continue
            if any(v.cat_motion is not None and v.cat_motion>local+1e-9 for v in after[:2]):continue
            score=clamp(.5+5*(local-baseline))
            for j in range(max(0,i-2),min(len(obs),i+3)):
                item=obs[j]
                if (abs(item.time-o.time)<=cfg['support_seconds'] and not item.scene_cut
                        and usable_roi(item) and item.cat_motion is not None
                        and item.background_motion is not None and item.background_motion<=cfg['max_background_motion']
                        and item.cat_motion>=local*.6 and item.cat_motion-item.background_motion>=cfg['minimum_contrast']
                        and camera_quality(item)):
                    previous_score=rows[j]['scores'].get('localized_action_candidate',0)
                    candidate_score=round(score,4)
                    if candidate_score>previous_score:
                        rows[j]['scores']['localized_action_candidate']=candidate_score
                        rows[j]['temporal_verified']={'schema':cfg['schema'],'baseline_start':before[0].time,'peak_time':o.time,
                            'recovery_start_time':recovery_start,'recovery_time':recovery_end,'roi_series':o.roi_series,'no_scene_cut':True}
        for i, o in enumerate(obs):
            if o.scene_cut or i < 2 or i + 2 >= len(obs): continue
            # Require evidence of absence followed by 3 frames of persistent
            # presence; a single miss/recovery is not an 'entrance'.
            past = obs[i-2:i]
            future = obs[i:i+3]
            old_count = max(len(p.boxes) for p in past)
            new_count = min(len(p.boxes) for p in future)
            if new_count > old_count and new_count >= 1:
                edge_cats = [b for b in o.boxes if min(b.x1,1-b.x2,b.y1,1-b.y2) < .09 and b.w*b.h<.55]
                if o.boxes and all(b.track_id is not None for b in o.boxes):
                    # Require a truly *new* stable identity, not YOLO order swap.
                    old_ids={b.track_id for sample in past for b in sample.boxes}
                    stable_ids=set.intersection(*[{b.track_id for b in sample.boxes} for sample in future])
                    edge_cats=[b for b in edge_cats if b.track_id in stable_ids and b.track_id not in old_ids]
                organic_motion=sum(sample.motion>.008 for sample in future)>=2
                if edge_cats and organic_motion and o.edge_motion > .04 and o.camera_shift < .07:
                    rows[i]['scores']['jumpin_candidate'] = round(clamp(.46+o.edge_motion*3.4),4)
        # Two-sided temporal pattern: sudden contraction followed by expansion
        # within ~0.8 s. It is not sufficient to label 'hiss' or 'paw hit'.
        for i in range(2, len(obs)-2):
            left, middle, right = obs[i-2], obs[i], obs[i+2]
            if any(o.scene_cut or len(o.boxes)<2 for o in (left,middle,right)): continue
            t1=max(.001,middle.time-left.time);t2=max(.001,right.time-middle.time)
            if t1>.9 or t2>.9: continue
            d1,d2,d3=[pair_distance(o.boxes) for o in (left,middle,right)]
            contraction=(d1-d2)/t1
            retreat=(d3-d2)/t2
            close = clamp(1.-(edge_distance(middle.boxes) or 0.)/.24)
            if contraction>.085 and retreat>.065 and close>.35:
                scores=rows[i]['scores']
                scores['lunge_recoil_candidate']=round(min(.88,clamp(.35+1.65*min(contraction,retreat))*(.5+.5*close)),4)
        # Explicit YOLO mode must not silently revert to generic motion during
        # non-cat scenes (dogs, cards, people). A short detection gap is allowed,
        # while full absence remains a miss rather than a fabricated cat event.
        presence_times=[o.time for o in obs if o.boxes]
        for row in rows:
            k=bisect_left(presence_times,row['time'])
            nearby=presence_times[max(0,k-1):k+1]
            if not any(abs(row['time']-t)<=.6 for t in nearby):
                # Supported optical-flow tracking is not a new cat detection;
                # only the explicitly verified local proposal can survive.
                local=row['scores'].get('localized_action_candidate')
                row['scores']={'localized_action_candidate':local} if local and row['roi_provenance']=='tracked_roi' and row.get('roi_tracking') else {}
                row['target_gate']='no_cat_within_0.6s'
    return rows


def select_events(rows: list[dict], threshold: float = .48, max_clips: int = 12, min_gap: float = 1.35) -> list[dict]:
    """Cluster adjacent positive detections, then global temporal NMS to reduce duplicates."""
    if not rows: return []
    classes = list(LABELS)
    candidates = []
    cut_times=[r['time'] for r in rows if r.get('scene_cut')]
    dt = float(np.median(np.diff([r['time'] for r in rows]))) if len(rows) >= 2 else .15
    def valid_temporal_evidence(row):
        v=row.get('temporal_verified')
        if not isinstance(v,dict) or v.get('schema')!=LOCAL_ACTION_CONFIG['schema'] or v.get('no_scene_cut') is not True or v.get('roi_series') is None:return False
        a,p,z=(v.get(k) for k in ('baseline_start','peak_time','recovery_time'))
        return all(isinstance(x,(int,float)) and math.isfinite(x) for x in (a,p,z)) and a<p<z and a<=row['time']<=z
    for kind in classes:
        active = [r for r in rows if not r.get('scene_cut') and r['scores'].get(kind, 0) >= threshold]
        if not active: continue
        segments: list[list[dict]] = []
        for r in active:
            crosses_cut=bool(segments) and any(segments[-1][-1]['time']<t<=r['time'] for t in cut_times)
            if not segments or crosses_cut or r['time'] - segments[-1][-1]['time'] > max(.36, dt * 1.9):
                segments.append([])
            segments[-1].append(r)
        for group in segments:
            # A one-sample difference spike is usually an edit/card transition.
            # Entrance has separate multi-frame presence confirmation upstream.
            # This deliberately sacrifices sub-sample paw hits; report that limit.
            verified=(kind=='localized_action_candidate' and any(valid_temporal_evidence(r) for r in group))
            if kind=='localized_action_candidate' and not verified:continue
            if kind not in ('jumpin_candidate',) and not verified and (len(group)<2 or group[-1]['time']-group[0]['time']<.10-1e-6):
                continue
            # An arbitrary window boundary is not a new event. Require a
            # return below threshold before admitting another action episode.
            subgroups = [group]
            for part in subgroups:
                def localization_quality(r):
                    cat=r.get('cat_motion');bg=r.get('background_motion')
                    return (max(0.,cat-bg)/(bg+.02)) if cat is not None and bg is not None else 0.
                eligible=[r for r in part if valid_temporal_evidence(r)] if verified else part
                top = max(eligible, key=lambda r: (r['scores'].get(kind, 0),localization_quality(r),
                            -abs(r['time'] - (part[0]['time']+part[-1]['time'])/2)))
                peak_time=top['temporal_verified']['peak_time'] if verified else top['time']
                candidates.append({'type': kind, 'label': LABELS[kind], 'time': peak_time,
                                   'scene_id':sum(t<=peak_time for t in cut_times),
                                   'score': top['scores'][kind], 'active_start': part[0]['time'],
                                   'active_end': part[-1]['time'],
                                   'evidence': {k:top.get(k) for k in ('motion','cat_motion','background_motion','contact_motion','camera_shift')}})
                if verified:candidates[-1]['temporal_verified']=top['temporal_verified']
    selected = []
    def priority(c):
        # Specific, localized evidence resolves saturated generic motion ties.
        e=c.get('evidence',{});cat=e.get('cat_motion');bg=e.get('background_motion')
        localized=cat is not None and bg is not None and cat>bg*1.5
        bonus=.12 if localized and c['type'] in ('contact_burst_candidate','lunge_recoil_candidate','approach') else 0.
        return c['score']+bonus
    for cand in sorted(candidates, key=priority, reverse=True):
        nearby = next((other for other in selected if cand['scene_id']==other['scene_id'] and abs(cand['time'] - other['time']) < min_gap), None)
        if nearby is not None:
            if cand['type'] != nearby['type']:
                nearby.setdefault('additional_types', []).append(cand['type'])
                if cand.get('temporal_verified'):nearby.setdefault('additional_temporal_evidence',{})[cand['type']]=cand['temporal_verified']
            nearby['active_start']=min(nearby['active_start'],cand['active_start'])
            nearby['active_end']=max(nearby['active_end'],cand['active_end'])
            continue
        selected.append(cand)
        if len(selected) == max_clips: break
    return sorted(selected, key=lambda r: r['time'])
