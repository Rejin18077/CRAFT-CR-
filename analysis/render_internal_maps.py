import sys, numpy as np; from PIL import Image; from pathlib import Path
W=Path(sys.argv[1])
def ramp(a,lo,hi,c0,c1,c2):
    t=np.clip((a-lo)/(hi-lo),0,1)[...,None]; c0,c1,c2=[np.array(c,float) for c in(c0,c1,c2)]
    return np.where(t<.5,c0+(c1-c0)*t*2,c1+(c2-c1)*(t-.5)*2).astype(np.uint8)
for s in("spring_40_p91","summer_40_p870","fall_26_p792","winter_61_p82"):
    d=np.load(W/f"maps/{s}_internal.npz")
    Image.fromarray(ramp(d["M"],.5,.68,(14,42,58),(64,140,190),(240,248,255))).save(W/f"app/img/{s}_M.png")
    for k in("G1","G2","G3"): Image.fromarray(ramp(d[k],.17,.28,(20,50,95),(150,110,90),(246,190,120))).resize((256,256),Image.NEAREST).save(W/f"app/img/{s}_{k}.png")
