"""Dev prototype: simulate tracker variants on raw detection dumps and estimate the bench score
without re-encoding video. usage: python bench/proto.py dets.json gt.json"""
import json, sys, itertools
import numpy as np
dets = json.load(open(sys.argv[1])); gt = json.load(open(sys.argv[2]))
W, H, N = gt["w"], gt["h"], len(gt["frames"])
cuts = set(gt["scene_cuts"])

def iou(a, b):
    ix = min(a[0]+a[2], b[0]+b[2]) - max(a[0], b[0]); iy = min(a[1]+a[3], b[1]+b[3]) - max(a[1], b[1])
    if ix <= 0 or iy <= 0: return 0
    i = ix*iy; return i/(a[2]*a[3]+b[2]*b[3]-i)

def nms(ds, thr=0.4):
    ds = sorted(ds, key=lambda d: -d[4]); keep = []
    for d in ds:
        if all(iou(k, d) <= thr for k in keep): keep.append(d)
    return keep

def frame_dets(f, scales, minscore):
    ds = [d for s in scales for d in dets[f][s] if d[4] >= minscore*100]
    return nms(ds)

def run(scales=("y480","y960"), seed=0.6, cont=0.45, gap=20, hold_after=8, hold_before=0, min_hits=2,
        ratio=1.6, use_cuts=True, jump=1.5):
    n = N
    tracks = []  # each: dict(obs=[(f,box)], cut_id)
    cur = []     # active tracks
    for f in range(n):
        if use_cuts and f in cuts: cur = []
        ds = frame_dets(f, scales, cont)
        pairs = []
        for ti, t in enumerate(cur):
            lf, lb = t["obs"][-1]
            if f - lf > gap + 1: continue
            for di, d in enumerate(ds):
                r = d[2] / max(lb[2], 1e-3)
                if r > ratio or r < 1/ratio: continue
                dist = np.hypot(d[0]+d[2]/2-lb[0]-lb[2]/2, d[1]+d[3]/2-lb[1]-lb[3]/2) / max(lb[2], d[2])
                if dist > jump*(1+0.0*(f-lf)) and iou(lb, d) < 0.2: continue
                pairs.append((dist - iou(lb, d), ti, di))
        pairs.sort()
        tu, du = set(), set()
        for _, ti, di in pairs:
            if ti in tu or di in du: continue
            tu.add(ti); du.add(di); cur[ti]["obs"].append((f, ds[di]))
        for di, d in enumerate(ds):
            if di not in du and d[4] >= seed*100:
                t = {"obs": [(f, d)]}; cur.append(t); tracks.append(t)
    plan = [[] for _ in range(n)]
    for t in tracks:
        obs = t["obs"]
        if len(obs) < min_hits or max(o[1][4] for o in obs) < seed*100: continue
        ws = sorted(o[1][2] for o in obs); med = ws[len(ws)//2]
        obs = [o for o in obs if med/ratio <= o[1][2] <= med*ratio] or obs
        f0, b0 = obs[0]
        for f in range(max(0, f0-hold_before), f0): plan[f].append(b0)
        for (fa, a), (fb, b) in zip(obs, obs[1:]):
            plan[fa].append(a)
            for f in range(fa+1, fb):
                u = (f-fa)/(fb-fa)
                plan[f].append([a[i]*(1-u)+b[i]*u for i in range(5)])
        fl, bl = obs[-1]; plan[fl].append(bl)
        for f in range(fl+1, fl+1+hold_after):
            if f >= n or (use_cuts and f in cuts): break
            plan[f].append(bl)
    return plan

yy, xx = np.mgrid[0:64, 0:64]
def covered(g, p, pad=0.6):
    # fraction of gt box inside padded ellipse of p
    cx, cy = p[0]+p[2]/2, p[1]+p[3]/2; rx, ry = p[2]*(1+pad)/2, p[3]*(1+pad)/2
    gx = g[0] + (xx+.5)/64*g[2]; gy = g[1] + (yy+.5)/64*g[3]
    return (((gx-cx)/rx)**2 + ((gy-cy)/ry)**2 <= 1).mean()

def score(plan, pad=0.6):
    tot = cov = 0; leak = []; fp = 0
    for f, g in enumerate(gt["frames"]):
        miss = 0
        for b in g:
            tot += 1
            c = max([covered(b, p, pad) for p in plan[f] if iou(b, p) > 0 or True] or [0])
            # union coverage approx via max (conservative)
            if c >= 0.6: cov += 1
            else: miss += 1
        leak.append(miss > 0)
        bad = False
        for p in plan[f]:
            pw, ph = p[2]*(1+pad), p[3]*(1+pad)
            if np.pi*pw*ph/4 < 0.003*W*H*0.5: continue
            s = max(max(b[2], b[3]) for b in g) if g else 0
            near = any(abs(p[0]+p[2]/2-(b[0]+b[2]/2)) < max(b[2],b[3])*1.5+p[2] and abs(p[1]+p[3]/2-(b[1]+b[3]/2)) < max(b[2],b[3])*1.5+p[3] for b in g)
            if not near: bad = True
        fp += bad
    run = best = 0
    for l in leak:
        run = run+1 if l else 0; best = max(best, run)
    return dict(recall=round(cov/tot, 3), leak=int(sum(leak)), longest=round(best/30, 2), fp=int(fp))

if __name__ == "__main__":
    for sc in [("y480",), ("y960",), ("y480","y960"), ("y480","y960","y1920")]:
        for ha, hb in [(8, 0), (8, 8), (15, 8)]:
            print(sc, ha, hb, score(run(scales=sc, hold_after=ha, hold_before=hb)))
