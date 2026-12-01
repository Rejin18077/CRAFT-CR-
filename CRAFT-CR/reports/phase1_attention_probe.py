import sys,torch
sys.path.insert(0,'src')
from craft_cr.official_attcr import load_upstream_class
from craft_cr.blocks import MultiScaleAttention,GDFN

torch.set_num_threads(1);torch.manual_seed(89)
cls=load_upstream_class('external/ATT-CR');up=sys.modules[cls.__module__]
for scales in [(3,5),(3,)]:
 a=up.MS_Linear_Attention(in_ch=8,num_head=2,scales=list(scales)).double()
 b=MultiScaleAttention(8,heads=2,scales=scales).double()
 with torch.no_grad():
  b.query.load_state_dict(a.query.state_dict());b.kv.load_state_dict(a.aggreg.state_dict());b.selector.load_state_dict(a.gate.state_dict());b.output.load_state_dict(a.output_linear.state_dict())
  if len(scales)>1:
   b.proj.weight.copy_(a.proj.weight[:,:,None,None]);b.proj.bias.copy_(a.proj.bias)
  else:
   b.proj.weight.zero_();b.proj.bias.zero_()
   for i in range(8):b.proj.weight[i,i,0,0]=1
 x=torch.randn(1,8,4,4,dtype=torch.double,requires_grad=True);z=x.detach().clone().requires_grad_();y=a(x);w=b(z)
 gy=torch.autograd.grad(y.square().sum(),x)[0];gw=torch.autograd.grad(w.square().sum(),z)[0]
 print('scales',scales,'max output difference',float((y-w).abs().max()),'max input gradient difference',float((gy-gw).abs().max()))
 torch.testing.assert_close(y,w,rtol=1e-8,atol=1e-9);torch.testing.assert_close(gy,gw,rtol=1e-8,atol=1e-9)
print('For a single scale the proposed module requires a manually set identity projection; its default learns an extra projection.')
a=up.FeedForward(8,2.66,False).double();b=GDFN(8).double()
b.inp.load_state_dict(a.project_in.state_dict());b.dw.load_state_dict(a.dwconv.state_dict());b.out.load_state_dict(a.project_out.state_dict())
x=torch.randn(1,8,4,4,dtype=torch.double);torch.testing.assert_close(a(x),b(x),rtol=0,atol=0)
print('GDFN transferred-weight forward bitwise equality: pass')
