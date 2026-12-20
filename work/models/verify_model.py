import argparse
import ast
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

parser = argparse.ArgumentParser()
parser.add_argument('video')
parser.add_argument('--seconds', type=float, default=1.0)
parser.add_argument('--confidence', type=float, default=0.25)
args = parser.parse_args()
model = Path(__file__).with_name('yolo11n.onnx')
session = ort.InferenceSession(str(model), providers=['CPUExecutionProvider'])
names = ast.literal_eval(session.get_modelmeta().custom_metadata_map['names'])
assert names[15] == 'cat'
cap = cv2.VideoCapture(args.video)
assert cap.isOpened(), 'video could not be opened'
cap.set(cv2.CAP_PROP_POS_MSEC, args.seconds * 1000)
ok, frame = cap.read()
assert ok, 'video frame could not be read'
h, w = frame.shape[:2]
scale = min(640 / w, 480 / h)
nw, nh = round(w * scale), round(h * scale)
resized = cv2.resize(frame, (nw, nh))
left, top = (640 - nw) // 2, (480 - nh) // 2
canvas = np.full((480, 640, 3), 114, dtype=np.uint8)
canvas[top:top+nh, left:left+nw] = resized
image = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None].astype(np.float32) / 255
output = session.run(None, {'images': image})[0][0].T
class_ids = np.argmax(output[:, 4:], axis=1)
scores = output[np.arange(len(output)), 4 + class_ids]
rows = output[(class_ids == 15) & (scores >= args.confidence)]
scores = scores[(class_ids == 15) & (scores >= args.confidence)]
boxes = []
for cx, cy, bw, bh in rows[:, :4]:
    x1, y1 = max(0., (cx-bw/2-left)/scale), max(0., (cy-bh/2-top)/scale)
    x2, y2 = min(float(w), (cx+bw/2-left)/scale), min(float(h), (cy+bh/2-top)/scale)
    boxes.append([float(x1), float(y1), float(x2-x1), float(y2-y1)])
indices = cv2.dnn.NMSBoxes(boxes, scores.tolist(), args.confidence, 0.45) if boxes else []
detections = [{'box_xywh': boxes[int(i)], 'confidence': float(scores[int(i)])} for i in np.asarray(indices).flatten()]
print(json.dumps({'video': args.video, 'seconds': args.seconds, 'frame_wh': [w, h], 'cat_class': 15, 'detections': detections}, ensure_ascii=False, indent=2))
