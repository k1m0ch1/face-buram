import cv2, numpy as np, subprocess, json
import sys
SRC = sys.argv[1]
W, H = 886, 1920
det = cv2.FaceDetectorYN.create("yunet.onnx", "", (W, H), 0.3, 0.3, 5000)
dec = subprocess.Popen(["ffmpeg","-v","error","-i",SRC,"-f","rawvideo","-pix_fmt","bgr24","-"],stdout=subprocess.PIPE)
out = []
while True:
    raw = dec.stdout.read(W*H*3)
    if len(raw) < W*H*3: break
    fr = np.frombuffer(raw,np.uint8).reshape(H,W,3)
    dets = []
    for s in (0.5, 0.75, 1.0):
        im = cv2.resize(fr,None,fx=s,fy=s)
        det.setInputSize((im.shape[1],im.shape[0]))
        _, f = det.detect(im)
        if f is not None:
            for r in f:
                dets.append([float(v) for v in (r[:4]/s)] + [float(r[14]), s])
    out.append(dets)
json.dump(out, open("dets.json","w"))
print(len(out), "frames")
