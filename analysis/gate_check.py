"""What did C2's gate learn? Full test set. Reads the checkpoint and data only."""
import sys, csv, json, time, torch; from pathlib import Path
import numpy as np
W=Path(sys.argv[1]); sys.path.insert(0,str(Path(sys.argv[2])/"CRAFT-CR/src"))
from craft_cr.experiment import make_model
from craft_cr.preprocessing import normalize_s1, normalize_s2
ck=torch.load(W/"ckpt/C2.pt",map_location="cpu",weights_only=False); m=make_model(ck["config"]); m.load_state_dict(ck["model"],strict=True); m.eval().cuda()
saved={r["sample_id"]:float(r["mae"]) for r in csv.DictReader((W/"C2_test.csv").open())}; ids=sorted(saved)
def load(s):
    d=np.load(W/f"test/samples/{s}.npz"); t=[torch.from_numpy(d[k].astype(np.float32)) for k in("sar","cloudy","target")]
    return normalize_s1(t[0])[None].cuda(),normalize_s2(t[1])[None].cuda(),normalize_s2(t[2])[None].cuda()
grab={}
def hook(i):
    def f(mod,inp,out):
        o,s,_=inp; o,s=mod.opt(o),mod.sar(s); g=out[2]
        grab[i]=((g*s).abs().mean(1)[0],((1-g)*o).abs().mean(1)[0])
    return f
for i,f in enumerate(m.fusions): f.register_forward_hook(hook(i))
rows=[]; worst=0; t0=time.time()
for k,s in enumerate(ids):
    sar,x,y=load(s); mae=lambda p:(p-y).abs().mean().item()
    with torch.no_grad():
        p,a=m(x,sar); base=mae(p); worst=max(worst,abs(base-saved[s])); cont={i:(v[0].clone(),v[1].clone()) for i,v in grab.items()}
        zero=mae(m(x,torch.zeros_like(sar))[0]); other=load(ids[(k+37)%len(ids)])[0]; swap=mae(m(x,other)[0])
        flat=mae(m(x,sar.mean((2,3),keepdim=True).expand_as(sar))[0])
    b=x[0,1:4].mean(0); r=dict(id=s,base=base,zero=zero,swap=swap,flat=flat,M_min=a["M"].min().item(),M_max=a["M"].max().item(),corrM=torch.corrcoef(torch.stack([a["M"][0,0].ravel(),b.ravel()]))[0,1].item())
    for i,g in enumerate(a["G"]):
        bb=torch.nn.functional.interpolate(b[None,None],size=g.shape[-2:],mode="area")[0,0]; gm=g[0].mean(0); c=cont[i]; share=c[0]/(c[0]+c[1])
        r[f"G{i+1}"]=gm.mean().item(); r[f"sd{i+1}"]=g[0].std(0).mean().item()
        for n,mask in(("cloud",bb>.35),("clear",bb<.2)):
            if mask.sum()>50: r[f"G{i+1}_{n}"]=gm[mask].mean().item(); r[f"S{i+1}_{n}"]=share[mask].mean().item()
    rows.append(r)
    if k%16==15: print(k+1,f"{time.time()-t0:.0f}s",flush=True)
json.dump(rows,(W/"inside.json").open("w"))
mean=lambda k:float(np.mean([r[k] for r in rows if k in r])); 
print(f"reproduction: largest MAE difference from saved test {worst:.2e}")
print("MAE real SAR %.4f | zero SAR %.4f | another image's SAR %.4f | flat SAR %.4f"%tuple(mean(k) for k in("base","zero","swap","flat")))
print("images where swapped SAR is worse: %d/128, flat worse: %d/128"%(sum(r["swap"]>r["base"] for r in rows),sum(r["flat"]>r["base"] for r in rows)))
print("M range over test: %.3f to %.3f, mean corr with brightness %.3f"%(min(r["M_min"] for r in rows),max(r["M_max"] for r in rows),mean("corrM")))
for i in(1,2,3):
    both=[r for r in rows if f"G{i}_cloud" in r and f"G{i}_clear" in r]
    print(f"scale {i}: mean G {mean(f'G{i}'):.3f}, channel sd {mean(f'sd{i}'):.3f}; images with both regions {len(both)}: G cloud {np.mean([r[f'G{i}_cloud'] for r in both]):.3f} clear {np.mean([r[f'G{i}_clear'] for r in both]):.3f}, lower under cloud in {sum(r[f'G{i}_cloud']<r[f'G{i}_clear'] for r in both)}; radar share of fused features cloud {np.mean([r[f'S{i}_cloud'] for r in both]):.3f} clear {np.mean([r[f'S{i}_clear'] for r in both]):.3f}")
