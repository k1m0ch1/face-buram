"""Score a censored video against a ground-truth face-box file.

usage: python bench/score.py <censored.mp4> <gt.json> [--color ff00ff] [--report out.json]

The censored video must be produced with `-m solid --color <color>` so coverage can be measured
exactly from pixels. For each GT face box we measure the fraction of its pixels painted with the
censor colour; a face counts as COVERED when >= 60 % is painted. Painted pixels farther than one
face-size from any GT box are FALSE POSITIVE area.

Metrics (higher recall, lower leak/FP = better):
  recall        covered GT boxes / all GT boxes
  leak_frames   frames where at least one GT face is NOT covered (the "flash" a viewer would see)
  longest_leak  longest run of consecutive leak frames (seconds)
  fp_frames     frames with painted area far away from every face (> 0.3 % of the frame)
"""
import json, subprocess, sys, argparse
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("video"); ap.add_argument("gt")
ap.add_argument("--color", default="ff00ff"); ap.add_argument("--tol", type=int, default=40)
ap.add_argument("--report")
a = ap.parse_args()

gt = json.load(open(a.gt)); W, H = gt["w"], gt["h"]; frames = gt["frames"]
col = np.array([int(a.color[i:i + 2], 16) for i in (0, 2, 4)], np.int16)  # RGB
p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", a.video, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                     stdout=subprocess.PIPE)
tot = cov = 0; leak = []; fp = []; per = []
for f, boxes in enumerate(frames):
    raw = p.stdout.read(W * H * 3)
    if len(raw) < W * H * 3: break
    im = np.frombuffer(raw, np.uint8).reshape(H, W, 3).astype(np.int16)
    painted = (np.abs(im - col).max(axis=2) < a.tol)
    near = np.zeros_like(painted)
    miss = 0
    for x, y, w, h in boxes:
        x0, y0, x1, y1 = int(max(0, x)), int(max(0, y)), int(min(W, x + w)), int(min(H, y + h))
        if x1 <= x0 or y1 <= y0: continue
        tot += 1
        frac = painted[y0:y1, x0:x1].mean()
        if frac >= 0.6: cov += 1
        else: miss += 1
        s = max(w, h)
        near[int(max(0, y - s)):int(min(H, y + h + s)), int(max(0, x - s)):int(min(W, x + w + s))] = True
    leak.append(miss > 0)
    far = (painted & ~near).mean()
    fp.append(far > 0.003)
    per.append({"f": f, "miss": miss, "fp": round(float(far), 4)})
run = best = 0
for l in leak:
    run = run + 1 if l else 0; best = max(best, run)
res = {"recall": round(cov / max(tot, 1), 4), "gt_boxes": tot, "covered": cov,
       "leak_frames": int(sum(leak)), "longest_leak_s": round(best / gt["fps"], 2),
       "fp_frames": int(sum(fp)), "frames": len(per)}
print(json.dumps(res))
if a.report: json.dump({"summary": res, "per_frame": per}, open(a.report, "w"))
