"""Offline analysis helper: compare raw detector dumps (examples/dump_dets) with a GT file.
usage: python bench/tune.py dets.json gt.json   (dev tool; inputs are never committed)"""
import json, sys
import numpy as np
dets = json.load(open(sys.argv[1])); gt = json.load(open(sys.argv[2]))
def iou(a, b):
    ix = min(a[0]+a[2], b[0]+b[2]) - max(a[0], b[0]); iy = min(a[1]+a[3], b[1]+b[3]) - max(a[1], b[1])
    if ix <= 0 or iy <= 0: return 0
    i = ix*iy; return i/(a[2]*a[3]+b[2]*b[3]-i)
def cov(g, d):  # fraction of gt box inside det box
    ix = min(g[0]+g[2], d[0]+d[2]) - max(g[0], d[0]); iy = min(g[1]+g[3], d[1]+d[3]) - max(g[1], d[1])
    if ix <= 0 or iy <= 0: return 0
    return ix*iy/(g[2]*g[3])
for key in dets[0].keys():
    for thr in (0.3, 0.45, 0.6):
        tot = hit = fp = 0
        for f, g in enumerate(gt["frames"]):
            ds = [d for d in dets[f][key] if d[4] >= thr*100] if key != "pico" else dets[f][key]
            for b in g:
                tot += 1
                if any(iou(b, d) > 0.3 for d in ds): hit += 1
            for d in ds:
                if not any(iou(b, d) > 0.2 for b in g): fp += 1
        print(key, thr, "det-recall %.3f" % (hit/tot), "fp_dets", fp)
        if key == "pico": break
