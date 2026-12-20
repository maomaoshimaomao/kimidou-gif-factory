"""Optional cat detector. COCO class 15 = cat for standard YOLO11 detection weights."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import json
from pathlib import Path

@dataclass
class CatBox:
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float = 1.0
    track_id: int | None = None
    class_name: str = 'cat'

    @property
    def cx(self): return (self.x1 + self.x2) / 2
    @property
    def cy(self): return (self.y1 + self.y2) / 2
    @property
    def w(self): return self.x2 - self.x1
    @property
    def h(self): return self.y2 - self.y1

    def to_dict(self):
        return {'x1': round(self.x1, 4), 'y1': round(self.y1, 4),
                'x2': round(self.x2, 4), 'y2': round(self.y2, 4),
                'confidence': round(self.confidence, 4), 'track_id': self.track_id,
                'class_name': self.class_name}

class MotionDetector:
    name = 'motion'
    def detect(self, frame: np.ndarray, time: float | None = None) -> list[CatBox]:
        return []  # Motion-only mode does NOT know the location/number of cats.

class YoloDetector:
    name = 'yolo'
    def __init__(self, weights: str = 'yolo11n.pt', conf: float = 0.28):
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError('YOLO mode requires: pip install ultralytics') from exc
        self.model = YOLO(weights)
        self.conf = conf
        names = self.model.names
        # Prefer names mapping over assuming custom weights retain COCO class order.
        self.cat_ids = [int(k) for k, v in names.items() if str(v).lower() == 'cat']
        if not self.cat_ids:
            raise RuntimeError(f'Weights {weights!r} do not have a cat class; use COCO detection weights.')

    def detect(self, frame: np.ndarray, time: float | None = None) -> list[CatBox]:
        h, w = frame.shape[:2]
        results = self.model.predict(source=frame, conf=self.conf, imgsz=640,
                                     classes=self.cat_ids, verbose=False)
        boxes = []
        for result in results:
            if result.boxes is None: continue
            for row, conf in zip(result.boxes.xyxy.cpu().numpy(), result.boxes.conf.cpu().numpy()):
                x1, y1, x2, y2 = row.tolist()
                boxes.append(CatBox(x1 / w, y1 / h, x2 / w, y2 / h, float(conf)))
        return sorted(boxes, key=lambda b: (b.w * b.h) * b.confidence, reverse=True)[:5]


class BoxReplayDetector:
    """Offline replay of pre-annotated boxes. For deterministic testing ONLY.

    JSON format: {"schema":"kimidou-box-replay-v1","sources":
      {"filename.gif": [{"time":0.0,"boxes":[[x1,y1,x2,y2,confidence], ...]}]}}
    Coordinates are normalized to 0..1. No interpolation/extrapolation.
    """
    name = 'box_replay'

    def __init__(self, filename: str, tolerance: float = 0.11):
        self.path = Path(filename)
        payload = json.loads(self.path.read_text(encoding='utf-8-sig'))
        if payload.get('schema') != 'kimidou-box-replay-v1':
            raise ValueError('Box replay schema must be kimidou-box-replay-v1')
        self.sources = payload.get('sources',{})
        if not isinstance(self.sources,dict): raise ValueError('Box replay sources must be a mapping')
        self.samples = []
        self.tolerance = tolerance

    def set_source(self, filename: str):
        self.samples=sorted(self.sources.get(Path(filename).name,[]),key=lambda r: r['time'])
        if not self.samples:
            raise ValueError(f'Missing box replay samples for {Path(filename).name}')

    def detect(self, frame: np.ndarray, time: float | None = None) -> list[CatBox]:
        if time is None: raise ValueError('Box replay needs a frame timestamp')
        match=min(self.samples,key=lambda v:abs(v['time']-time))
        if abs(match['time']-time)>self.tolerance:return []
        result=[]
        for box in match.get('boxes',[]):
            if len(box) not in (4,5):raise ValueError('Box must contain 4 or 5 values')
            a=list(map(float,box))
            if not (0<=a[0]<a[2]<=1 and 0<=a[1]<a[3]<=1):
                raise ValueError('Box coordinates must be normalized and ordered')
            result.append(CatBox(*a))
        return result


def build_detector(mode: str = 'auto', weights: str = 'yolo11n.pt', boxes_json: str | None = None):
    if boxes_json is not None:
        if mode not in ('auto','replay'): raise ValueError('Use --mode replay when specifying --boxes-json')
        return BoxReplayDetector(boxes_json), 'REPLAY MODE: boxes were supplied, not predicted by YOLO; not a model accuracy result.'
    if mode == 'replay': raise ValueError('--mode replay requires --boxes-json')
    if mode == 'motion': return MotionDetector(), None
    try:
        if str(weights).lower().endswith('.onnx'):
            return OnnxYoloDetector(weights), None
        return YoloDetector(weights), None
    except Exception as exc:
        if mode == 'yolo': raise
        return MotionDetector(), f'YOLO unavailable ({type(exc).__name__}: {exc}); fallback to motion-only.'


class OnnxYoloDetector:
    """YOLO detection export, RGB letterbox, decoded xywh + class scores, external NMS.

    Only accepts a model with explicit class names and a supported output schema.
    This executes real ONNX weights on CPU; no boxes are replayed or synthesized.
    """
    name = 'yolo'

    def __init__(self, weights: str, conf: float = .25,
                 target_classes: tuple[str,...] = ('cat',), max_detections: int | None = 5):
        import ast
        import onnxruntime as ort
        settings = ort.SessionOptions()
        settings.intra_op_num_threads = 2
        settings.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(weights), settings, providers=['CPUExecutionProvider'])
        self.input = self.session.get_inputs()[0]
        shape = self.input.shape
        if len(shape) != 4 or not all(isinstance(n,int) for n in shape[2:]):
            raise ValueError('Use a static NCHW ONNX detection model')
        self.height, self.width = shape[2:]
        names = ast.literal_eval(self.session.get_modelmeta().custom_metadata_map.get('names', '{}'))
        if isinstance(names,list): names = dict(enumerate(names))
        self.names={int(k):str(v).lower() for k,v in names.items()}
        requested=set(target_classes)
        if not requested or not requested.issubset(set(self.names.values())):
            raise ValueError('ONNX metadata must identify all requested framing classes')
        self.cat_ids = [k for k,v in self.names.items() if v in requested]
        self.class_count = len(names)
        self.conf = conf
        self.max_detections = max_detections

    def detect(self, frame: np.ndarray, time: float | None = None) -> list[CatBox]:
        import cv2
        h,w = frame.shape[:2]
        scale = min(self.width/w, self.height/h)
        nw,nh = round(w*scale), round(h*scale)
        left,top = (self.width-nw)//2,(self.height-nh)//2
        canvas = np.full((self.height,self.width,3),114,np.uint8)
        canvas[top:top+nh,left:left+nw] = cv2.resize(frame,(nw,nh))
        tensor = np.ascontiguousarray(canvas[:,:,::-1].transpose(2,0,1)[None],dtype=np.float32)/255.
        raw = self.session.run(None,{self.input.name:tensor})[0]
        if raw.ndim != 3 or raw.shape[1] != self.class_count+4:
            raise ValueError(f'Unsupported ONNX output {raw.shape}; expected [1,4+classes,anchors]')
        rows=raw[0].T
        best_ids=np.argmax(rows[:,4:],axis=1)
        scores=rows[np.arange(len(rows)),4+best_ids]
        keep=np.isin(best_ids,self.cat_ids)&(scores>=self.conf)
        rows,scores,selected_classes=rows[keep],scores[keep],best_ids[keep]
        boxes=[]; confs=[];labels=[]
        for (cx,cy,bw,bh),score,label in zip(rows[:,:4],scores,selected_classes):
            x1=max(0.,float((cx-bw/2-left)/scale));x2=min(float(w),float((cx+bw/2-left)/scale))
            y1=max(0.,float((cy-bh/2-top)/scale));y2=min(float(h),float((cy+bh/2-top)/scale))
            if x2>x1 and y2>y1:
                boxes.append([x1,y1,x2-x1,y2-y1]);confs.append(float(score));labels.append(int(label))
        # A dog's box must not suppress the overlapping cat at contact.
        indices=[]
        for label in set(labels):
            members=[i for i,v in enumerate(labels) if v==label]
            kept=cv2.dnn.NMSBoxes([boxes[i] for i in members],[confs[i] for i in members],self.conf,.45)
            indices.extend(members[int(j)] for j in np.asarray(kept,dtype=int).reshape(-1))
        result=[]
        for i in np.asarray(indices,dtype=int).reshape(-1):
            x,y,bw,bh=boxes[i]
            result.append(CatBox(x/w,y/h,(x+bw)/w,(y+bh)/h,confs[i],class_name=self.names[labels[i]]))
        result=sorted(result,key=lambda b:b.w*b.h*b.confidence,reverse=True)
        return result if self.max_detections is None else result[:self.max_detections]
