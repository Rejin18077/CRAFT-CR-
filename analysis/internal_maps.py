"""Run the trained C2 on four test samples and save its real M and G maps."""
import sys, json; from pathlib import Path
W=Path(sys.argv[1]); R=Path(sys.argv[2])
sys.path.insert(0,str(R/"CRAFT-CR/src"))
import torch; import numpy as np
from craft_cr.experiment import make_model
from craft_cr.preprocessing import normalize_s1, normalize_s2
ck=torch.load(W/"ckpt/C2.pt",map_location="cpu",weights_only=False)
m=make_model(ck["config"]); m.load_state_dict(ck["model"],strict=True); m.eval()
dev="cuda" if torch.cuda.is_available() else "cpu"
print("epoch",ck["epoch"]+1,"device",dev); m=m.to(dev)
expect={"spring_40_p91":.037967,"summer_40_p870":.024233,"fall_26_p792":.040418,"winter_61_p82":.052449}; info={}
for s,e in expect.items():
    d=np.load(W/f"maps/{s}.npz"); t=[torch.from_numpy(d[k].astype(np.float32)) for k in("sar","cloudy","target")]
    sar,x,y=normalize_s1(t[0])[None],normalize_s2(t[1])[None],normalize_s2(t[2])[None]
    with torch.no_grad(): p,a=m(x.to(dev),sar.to(dev))
    mae=(p.cpu()-y).abs().mean().item(); M=a["M"][0,0].cpu().numpy(); G=[g[0].mean(0).cpu().numpy() for g in a["G"]]
    br=x[0,[1,2,3]].mean(0).numpy(); err=(p.cpu()-y).abs().mean(1)[0].numpy()
    info[s]=dict(mae=mae,expected=e,M=[float(M.min()),float(M.mean()),float(M.max())],corr_M_brightness=float(np.corrcoef(M.ravel(),br.ravel())[0,1]),G=[[float(g.min()),float(g.mean()),float(g.max())] for g in G],corr_G1_brightness=float(np.corrcoef(G[0].ravel(),br.ravel())[0,1]),cloud_M=float(M[br>.35].mean()) if (br>.35).any() else None,clear_M=float(M[br<.2].mean()) if (br<.2).any() else None,
      cloud_G1=float(G[0][br>.35].mean()) if (br>.35).any() else None,clear_G1=float(G[0][br<.2].mean()) if (br<.2).any() else None)
    np.savez_compressed(W/f"maps/{s}_internal.npz",M=M,G1=G[0],G2=G[1],G3=G[2],err=err)
    print(s,json.dumps({k:(round(v,4) if isinstance(v,float) else v) for k,v in info[s].items()},default=lambda v:round(v,4)))
(W/"maps/info.json").write_text(json.dumps(info,indent=1))
