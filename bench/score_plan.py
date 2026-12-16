"""Fast offline scorer: score a tracker plan (JSON from examples/track_dump) against a GT file,
mimicking bench/score.py (solid ellipse, pad 0.5) without encoding video.
usage: python bench/score_plan.py plan.json gt.json [pad]"""
import json, sys
import numpy as np
plan = json.load(open(sys.argv[1])); gt = json.load(open(sys.argv[2]))
pad = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5
W, H, fps = gt["w"], gt["h"], gt["fps"]; S = 4
w, h = W // S, H // S
yy, xx = np.mgrid[0:h, 0:w]; yy = (yy + .5) * S; xx = (xx + .5) * S
tot = cov = 0; leak = []; fp = []; nbox = 0; missed = []
for f, boxes in enumerate(gt["frames"]):
    painted = np.zeros((h, w), bool)
    pb = plan[f] if f < len(plan) else []
    nbox += len(pb)
    for b in pb:
        x, y, bw, bh = b[:4]
        cx, cy = x + bw / 2, y + bh / 2; rx, ry = bw * (1 + pad) / 2, bh * (1 + pad) / 2
        painted |= ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1
    near = np.zeros((h, w), bool); miss = 0
    for x, y, bw, bh in boxes:
        x0, y0, x1, y1 = int(max(0, x) / S), int(max(0, y) / S), int(min(W, x + bw) / S), int(min(H, y + bh) / S)
        if x1 <= x0 or y1 <= y0: continue
        tot += 1
        if painted[y0:y1, x0:x1].mean() >= 0.6: cov += 1
        else: miss += 1
        s = max(bw, bh)
        near[int(max(0, y - s) / S):int(min(H, y + bh + s) / S), int(max(0, x - s) / S):int(min(W, x + bw + s) / S)] = True
    leak.append(miss > 0); fp.append((painted & ~near).mean() > 0.003)
    if miss: missed.append(f)
run = best = 0
for l in leak:
    run = run + 1 if l else 0; best = max(best, run)
print(json.dumps({"recall": round(cov / tot, 4), "leak_frames": int(sum(leak)), "longest_leak_s": round(best / fps, 2),
                  "fp_frames": int(sum(fp)), "boxes": nbox, "gt_boxes": tot}))
if "-v" in sys.argv:
    # list fp frame ranges and leak ranges
    def rng(v):
        out = []; s = None
        for i, x in enumerate(v + [False]):
            if x and s is None: s = i
            if not x and s is not None: out.append((s, i - 1)); s = None
        return out
    print("leaks", [(a, b) for a, b in rng(leak)])
    print("fps", [(a, b) for a, b in rng(fp)])
