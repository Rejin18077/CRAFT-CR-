#!/usr/bin/env python3
"""Compare the checked-out native CUDA operator with the PyTorch scan; GPU only."""
import argparse,importlib,json,sys,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import torch
from craft_cr.official_attcr import _scan,load_upstream_class

def run(device='cuda'):
 result={'status':'not_run','device':device,'precision':'fp32','rtol':1e-4,'atol':1e-5,'caveat':'Only small all-valid synthetic arrays. This is not an official benchmark or full-resolution/AMP parity.'}
 if device!='cuda' or not torch.cuda.is_available():result.update(status='not_run',reason='No active CUDA device');return result
 sys.path.insert(0,str(ROOT/'external/ATT-CR/basicsr'))
 try:native=importlib.import_module('causal_product').causal_dot_product
 except Exception as e:result.update(status='unavailable',reason=f'{type(e).__name__}: {e}');return result
 try:
  torch.manual_seed(11);device=torch.device('cuda')
  def native_attention(q,k,v,eps=1e-6):
   qh,kh,vh=[t.transpose(1,2).contiguous() for t in (q,k,v)]
   numerator=native(qh,kh,vh).transpose(1,2)
   denominator=(q*k.cumsum(1)).sum(-1,keepdim=True)+eps
   return numerator/denominator
  q,k,v=[(torch.rand(1,8,2,4,device=device)+.2).requires_grad_() for _ in range(3)]
  x=_scan(q,k,v);y=native_attention(q,k,v);gx=torch.autograd.grad(x.square().sum(),(q,k,v),retain_graph=True);gy=torch.autograd.grad(y.square().sum(),(q,k,v))
  output_diff=(x-y).abs().max().item();grad_diff=max((a-b).abs().max().item() for a,b in zip(gx,gy))
  torch.testing.assert_close(x,y,rtol=result['rtol'],atol=result['atol'])
  for a,b in zip(gx,gy):torch.testing.assert_close(a,b,rtol=result['rtol'],atol=result['atol'])
  cls=load_upstream_class(ROOT/'external/ATT-CR');up=sys.modules[cls.__module__];causal=sys.modules['_craft_official_attcr.models.archs.causal_linear_attention'];original=causal.CausalLinearAttention.forward
  block=up.MS_Linear_Attention(in_ch=8,num_head=2,scales=[3,5]).to(device).eval();inp=torch.randn(1,8,4,4,device=device,requires_grad=True)
  def native_forward(self,q,k,v,*masks):return native_attention(q,k,v,self.eps)
  def block_grads(forward):
   causal.CausalLinearAttention.forward=forward;block.zero_grad(set_to_none=True);z=inp.detach().clone().requires_grad_();out=block(z);out.square().mean().backward()
   return out.detach(),z.grad.detach(),{n:p.grad.detach().clone() for n,p in block.named_parameters() if p.grad is not None}
  try:a,ga,pa=block_grads(original);b,gb,pb=block_grads(native_forward)
  finally:causal.CausalLinearAttention.forward=original
  if pa.keys()!=pb.keys():raise AssertionError('Attention block gradient keys differ')
  torch.testing.assert_close(a,b,rtol=result['rtol'],atol=result['atol']);torch.testing.assert_close(ga,gb,rtol=result['rtol'],atol=result['atol'])
  for key in pa:torch.testing.assert_close(pa[key],pb[key],rtol=result['rtol'],atol=result['atol'])
  torch.cuda.synchronize();result.update(status='passed',primitive_max_abs=output_diff,primitive_gradient_max_abs=grad_diff,block_max_abs=(a-b).abs().max().item(),block_input_gradient_max_abs=(ga-gb).abs().max().item(),block_parameter_gradient_max_abs=max((pa[n]-pb[n]).abs().max().item() for n in pa))
 except Exception as e:result.update(status='failed',reason=f'{type(e).__name__}: {e}',traceback=traceback.format_exc())
 return result

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();path=Path(a.output)
 if path.exists():raise FileExistsError(path)
 path.parent.mkdir(parents=True,exist_ok=True);result=run();path.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)
 if result['status']=='failed':raise SystemExit(1)
if __name__=='__main__':main()
