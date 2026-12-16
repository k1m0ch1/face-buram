"""Reference pipeline used to make the user-approved censor of the test video.

Detector: OpenCV YuNet (face_detection_yunet_2023mar.onnx) run at scales 0.5, 0.75 and 1.0 of the
full-resolution frame, score_threshold 0.3, then per-frame NMS (IoU 0.3) across scales.
Tracker: greedy; a detection >= WEAK (0.4) joins the nearest track whose last box is within
GAP (20) frames and overlaps (IoU > 0.2 or centre distance < 0.8 * face size). A track is kept only
if its best score >= STRONG (0.6) and it has >= 2 hits (or one hit >= 0.8). Per track: drop boxes whose
size is outside 0.6-1.6x the track median and sudden jumps > 1.5 face sizes. Boxes are linearly
interpolated across gaps, held HOLD (8) frames at track ends, never across a scene cut
(HSV hist Bhattacharyya > 0.35). Censor: ellipse, padding +60 %.

NOTE: the published reference ALSO had a manual review pass (a human removed ~25 false tracks such as
whiteboard / food / floor and disabled non-people scenes). An automatic engine therefore needs a
cheap *review step* (UI: click to remove/add a box; CLI: --review export/import of tracks) to match it.
"""
import cv2, numpy as np, subprocess, json, sys
import sys
SRC = sys.argv[1]
OUT = sys.argv[2]
W, H = 886, 1920
STRONG, WEAK = 0.6, 0.4     # seed threshold / continuation threshold
GAP = 20                    # interpolate across misses up to this many frames
HOLD = 8                    # keep box a few frames past the ends of a track
PAD = 0.6
DEBUG = "--debug" in sys.argv

dets = json.load(open("dets.json"))
N = len(dets)

def iou(a, b):
    iw = max(0, min(a[0]+a[2], b[0]+b[2]) - max(a[0], b[0]))
    ih = max(0, min(a[1]+a[3], b[1]+b[3]) - max(a[1], b[1]))
    i = iw*ih; return i / (a[2]*a[3] + b[2]*b[3] - i + 1e-6)

def near(a, b):
    ca = (a[0]+a[2]/2, a[1]+a[3]/2); cb = (b[0]+b[2]/2, b[1]+b[3]/2)
    d = ((ca[0]-cb[0])**2 + (ca[1]-cb[1])**2) ** .5
    return iou(a, b) > 0.2 or d < 0.8*max(a[2], a[3], b[2], b[3])

# per-frame NMS across scales
frames = []
for fd in dets:
    fd = sorted(fd, key=lambda d: -d[4]); keep = []
    for d in fd:
        if d[2] < 20 or d[3] < 20: continue
        if all(iou(d, k) < 0.3 for k in keep): keep.append(d)
    frames.append(keep)

# greedy tracking
tracks = []  # {"pts": {frame: box}, "last": frame, "best": score}
for f, fd in enumerate(frames):
    for d in fd:
        if d[4] < WEAK: continue
        cand = [t for t in tracks if f - t["last"] <= GAP and t["last"] < f and near(t["pts"][t["last"]], d)]
        if cand:
            t = min(cand, key=lambda t: f - t["last"])
            t["pts"][f] = d[:4]; t["last"] = f; t["best"] = max(t["best"], d[4]); t["n"] += 1
        else:
            tracks.append({"pts": {f: d[:4]}, "last": f, "best": d[4], "n": 1})

# keep tracks that contain a confident face (or many consistent weak hits)
good = [t for t in tracks if t["best"] >= STRONG and (t["n"] >= 2 or t["best"] >= 0.8)]
print(f"{len(tracks)} raw tracks -> {len(good)} kept")

