"""YOLOv8n + ByteTrack tracks on the calibration and test segments (input of the YOLO baseline).

Every step-th frame is processed, step = round(f/10) with f the mean frame rate of the evaluated frames
(about 10 frames per second of video). Each frame is resized to a width of 640 pixels with area
interpolation and, for the smartphone recordings, warped to the anchor frame. The calibration segment and
the test segment are processed in two separate runs, each with a new model and tracker, so that no track
crosses the boundary between them. Every box is stored with the index k of its frame; event times are
taken from the decoded timestamps (core.det_yolo).
Model: yolov8n.pt (COCO), classes car, motorcycle, bus, truck; boxes with confidence >= 0.1 are kept and the
confidence threshold of the baseline is applied afterwards. Tracker: Ultralytics bytetrack.yaml (defaults).
Writes yolo/<name>.json. Usage: python yolo_run.py name [name ...]
"""
import os
import sys
import json
import time
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import paths, E
import core
from tvic import Stabilizer, video_info
from ultralytics import YOLO

TARGET_HZ = 10.0
W = 640
WEIGHTS = os.environ.get('YOLO_WEIGHTS', 'yolov8n.pt')


def run(n):
    vid, roi, st, win, role = paths(n)
    info = video_info(vid)
    ts = core.TS(n); K = core.K_eval(n)
    tc, T = core.split(n)
    kc = int(np.searchsorted(ts[:K], tc))          # first frame of the test segment
    step = max(1, int(round(core.F_mean(n) / TARGET_HZ)))
    h = int(round(W * info['height'] / info['width']))
    As = np.load(st) if st else None
    tracks, runs = [], []
    for seg, (k0, k1) in (('cal', (0, kc)), ('test', (kc, K))):
        model = YOLO(WEIGHTS)                        # new model and tracker for each segment
        cap = cv2.VideoCapture(vid)
        k, nproc, t0 = 0, 0, time.time()
        while k < k1:
            if not cap.grab():
                break
            if k >= k0 and k % step == 0:
                ok, fr = cap.retrieve()
                fr = cv2.resize(fr, (W, h), interpolation=cv2.INTER_AREA)
                if As is not None:
                    fr = Stabilizer.warp_to_anchor(fr, As[min(k, len(As) - 1)])
                r = model.track(fr, persist=True, conf=0.1, classes=[2, 3, 5, 7], device='cpu', imgsz=640,
                                verbose=False, tracker='bytetrack.yaml')[0]
                nproc += 1
                if r.boxes.id is not None:
                    for (x1, y1, x2, y2), tid, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.id.cpu().numpy(),
                                                        r.boxes.conf.cpu().numpy()):
                        tracks.append((k, seg, int(tid), round(float(c), 4), round(float(x1), 2),
                                       round(float(y1), 2), round(float(x2), 2), round(float(y2), 2)))
            k += 1
        cap.release()
        runs.append(dict(segment=seg, first_frame=k0, end_frame=k1, processed_frames=nproc,
                         time_s=round(time.time() - t0, 1)))
    json.dump(dict(video=n, weights=os.path.basename(WEIGHTS), step=step, rate_hz=core.F_mean(n) / step, W=W, H=h,
                   test_first_frame=kc, evaluated_frames=K, runs=runs,
                   columns=['frame', 'segment', 'track_id', 'conf', 'x1', 'y1', 'x2', 'y2'], tracks=tracks),
              open(E + f'yolo/{n}.json', 'w'))
    return n, step, kc, K, runs, len({(x[1], x[2]) for x in tracks})


if __name__ == '__main__':
    for n in sys.argv[1:]:
        print(run(n), flush=True)
