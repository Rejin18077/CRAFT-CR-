import importlib.util,sys,torch
from pathlib import Path
sys.path.insert(0,'src')
from craft_cr.experiment import make_model
from craft_cr.models import CraftCR as Compare
from craft_cr.official_attcr import OfficialATTCR

torch.manual_seed(23);torch.set_num_threads(1)
for name in ('A1','B','C1','C2','C3'):
 cfg={'model':name,'channels':8,'blocks':[1,1,1,1,1],'heads':[2,2,2,2,2],'scales':[3,5],'tiny_baseline':True,'official_root':'external/ATT-CR'}
 model=make_model(cfg).eval()
 with torch.no_grad():
  for batch,size in [(1,32),(2,64)]:
   o=torch.rand(batch,13,size,size);s=torch.rand(batch,2,size,size);y,aux=model(o,s)
   assert y.shape==o.shape and torch.isfinite(y).all()
   print(f'{name} B={batch} size={size}: out={tuple(y.shape)}',flush=True)
   if name=='C3' and batch==1:
    for i,(f,r,g) in enumerate(zip(aux['fused'],aux['R'],aux['G']),1): print(f'  stage {i} F={tuple(f.shape)} R={tuple(r.shape)} G={tuple(g.shape)}')
 del model
spec=importlib.util.spec_from_file_location('craft_cr._audit_proposed',Path('../CRAFT-CR-Proposed/src/craft_cr/models.py'));p=importlib.util.module_from_spec(spec);spec.loader.exec_module(p)
kw={'channels':8,'blocks':(1,1,1,1,1),'heads':(2,2,2,2,2),'scales':(3,5)}
a=Compare(mode='full',**kw).eval();b=p.CraftCR(**kw).eval();b.load_state_dict(a.state_dict(),strict=True)
o=torch.rand(1,13,32,32);s=torch.rand(1,2,32,32)
with torch.no_grad(): ya,aa=a(o,s);yb,ab=b(o,s)
print('C3 cross-folder output max abs difference:',(ya-yb).abs().max().item());assert torch.equal(ya,yb)
for m in ('concat','gate','cloud','full'):
 model=Compare(mode=m,**kw);o=torch.rand(1,13,8,8);s=torch.rand(1,2,8,8);model(o,s)[0].mean().backward()
 print('mode',m,'cloud gradient?',model.cloud[0].weight.grad is not None,'reliability gradients?',[f.rel[0].weight.grad is not None if hasattr(f,'rel') else None for f in model.fusions])
model=OfficialATTCR('external/ATT-CR','external/ATT-CR/experiments/sen12ms/models/model_best.pth').eval()
o=torch.rand(1,13,8,8);s=torch.rand(1,2,8,8)
with torch.no_grad(): scan=model(o,s)[0]
causal=sys.modules['_craft_official_attcr.models.archs.causal_linear_attention']
def dense(self,q,k,v,*args):
 weights=torch.einsum('bnhd,bmhd->bhnm',q,k);n=q.shape[1];mask=torch.ones(n,n,dtype=torch.bool,device=q.device).tril();weights=weights*mask
 return (torch.einsum('bhnm,bmhd->bnhd',weights,v)/(weights.sum(-1).permute(0,2,1).unsqueeze(-1)+self.eps))
causal.CausalLinearAttention.forward=dense
with torch.no_grad(): reference=model(o,s)[0]
print('A1 official checkpoint full model scan vs dense max abs:',(scan-reference).abs().max().item());torch.testing.assert_close(scan,reference,rtol=2e-5,atol=2e-6)
try:
 with torch.no_grad():model(torch.rand(1,13,9,9),torch.rand(1,2,9,9))
 print('A1 odd size: accepted')
except Exception as e:print('A1 odd size:',type(e).__name__,str(e)[:200])
full=p.CraftCR().eval()
with torch.no_grad():
 x=torch.rand(1,13,32,32);y,aux=full(x,torch.rand(1,2,32,32))
print('default full C3 output:',tuple(y.shape),'finite:',bool(torch.isfinite(y).all()))
print('fused:',[tuple(t.shape) for t in aux['fused']])
print('reliability:',[tuple(t.shape) for t in aux['R']])
print('gate:',[tuple(t.shape) for t in aux['G']])
