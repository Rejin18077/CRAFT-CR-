#!/usr/bin/env python3
"""Count registered/gradient-participating parameters on one synthetic backward."""
import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import torch
from craft_cr.experiment import make_model

def main():
    torch.set_num_threads(1);result={}
    for name in ('A1','B','C1','C2','C3'):
        torch.manual_seed(42)
        cfg={'model':name,'channels':48,'blocks':[1,2,8,2,1],'heads':[2,2,8,2,2],'scales':[3,5],'official_root':'external/ATT-CR'}
        model=make_model(cfg);o=torch.rand(1,13,8,8);s=torch.rand(1,2,8,8)
        model(o,s)[0].square().mean().backward()
        params=list(model.named_parameters());active=[(n,p) for n,p in params if p.requires_grad and p.grad is not None];inactive=[(n,p) for n,p in params if p.requires_grad and p.grad is None]
        result[name]={'registered':sum(p.numel() for _,p in params),'registered_trainable':sum(p.numel() for _,p in params if p.requires_grad),'gradient_present':sum(p.numel() for _,p in active),'gradient_abs_nonzero':sum(p.numel() for _,p in active if torch.count_nonzero(p.grad).item()),'no_gradient':sum(p.numel() for _,p in inactive),'inactive_names':[n for n,_ in inactive]}
        print(name,{k:v for k,v in result[name].items() if k!='inactive_names'},flush=True)
        del model
    output=Path('reports/phase2a_parameter_activity.json');output.write_text(json.dumps({'configuration':'Full-width default C=48; seed 42, one 8x8 synthetic batch, output squared mean loss, preservation off, legacy projection, no mask. Gradient presence is path participation, not proof of meaningful contribution.','models':result},indent=2))
    print('Wrote',output)
if __name__=='__main__':main()
