import sys, cv2, numpy as np; from PIL import Image
f=sys.argv[1]; d=sys.argv[2]; c=cv2.VideoCapture(f); n=int(c.get(cv2.CAP_PROP_FRAME_COUNT)); fps=c.get(cv2.CAP_PROP_FPS); print("frames",n,"fps",round(fps,3),"size",int(c.get(3)),int(c.get(4)),"duration",round(n/fps,3))
dec=0; dark=0; still=0; run=0; longest=(0,0); prev=None
while True:
    ok,im=c.read()
    if not ok: break
    g=cv2.resize(im,(160,90)).astype(np.int16)
    if g.mean()<6: dark+=1
    if prev is not None and np.abs(g-prev).max()<=1: run+=1; longest=max(longest,(run,dec))
    else: run=0
    if dec%300==150: cv2.imwrite(f"{d}/v_{dec//30:04d}.jpg",cv2.resize(im,(640,360)))
    prev=g; dec+=1
print("decoded",dec,"dark frames",dark,"longest frozen stretch %.1fs ending at %.1fs"%(longest[0]/30,longest[1]/30))
