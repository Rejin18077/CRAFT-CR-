#!/usr/bin/env python3
"""Real-input GPU forward checks only; no performance comparison."""
import sys,time,gc
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import torch
from craft_cr.data import MirrorPilotDataset
from craft_cr.experiment import make_model,write_json

def main():
    if not torch.cuda.is_available(): raise RuntimeError('GPU required')
    torch.set_num_threads(2); sample=MirrorPilotDataset('data/mirror_pilot/manifest.csv','val',256)[0]
    optical=sample['s2_cloudy'].unsqueeze(0).cuda(); sar=sample['s1_sar'].unsqueeze(0).cuda(); results=[]
    for name,cfg in [('A1_official_checkpoint',{'model':'A1','official_root':'external/ATT-CR','official_weights':'external/ATT-CR/experiments/sen12ms/models/model_best.pth'}),('C3_proposed_full',{'model':'C3','channels':48,'blocks':[1,2,8,2,1],'heads':[2,2,8,2,2],'scales':[3,5]})]:
        print('checking',name,flush=True); torch.cuda.reset_peak_memory_stats(); model=make_model(cfg).cuda().eval(); start=time.perf_counter()
        with torch.no_grad(): y,_=model(optical,sar)
        torch.cuda.synchronize()
        result={'model':name,'parameters':sum(p.numel() for p in model.parameters()),'input_shape':list(optical.shape),'output_shape':list(y.shape),'finite':bool(torch.isfinite(y).all()),'gpu':torch.cuda.get_device_name(0),'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'seconds_including_first_run':time.perf_counter()-start,'note':'Single real validation sample, no warmup; not a latency benchmark or performance evaluation.'}
        print(result,flush=True); results.append(result); del model,y; gc.collect(); torch.cuda.empty_cache()
    write_json('outputs/mirror_pilot/full_patch_forward.json',results)
if __name__=='__main__': main()
