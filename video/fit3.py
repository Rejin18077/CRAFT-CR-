"""Check every line at a presenter's pace: the measured voice slowed to about 160 words a minute."""
import sys,json; sys.argv=[sys.argv[0],sys.argv[1]]
from pathlib import Path; import wave, numpy as np
W=Path(sys.argv[1]); d=json.loads((W/"script2.json").read_text(encoding="utf-8")); F=184/160
def dur(f):
    with wave.open(str(f)) as w: a=np.abs(np.frombuffer(w.readframes(w.getnframes()),np.int16)); r=w.getframerate()
    k=np.where(a>300)[0]; return (k[-1]-k[0])/r
i=0; tot=wc=bad=0
for s in d:
    for k,(t,x) in enumerate(s["l"]):
        v=dur(W/f"tts2/b{i}.wav")*F; i+=1; e=s["l"][k+1][0] if k+1<len(s["l"]) else s["e"]; tot+=v; wc+=len(x.split()); r=v/(e-t); bad+=r>1
        if r>.93 or len(sys.argv)>9: print(f"{s['id']:>2} {int(t)//60}:{t%60:04.1f} slot {e-t:4.1f} needs {v:4.1f} {r:.2f} {'OVER' if r>1 else ''} {x[:44]}")
print(f"lines {i}, words {wc}, speaking {tot:.0f} s of 420, over {bad}")
