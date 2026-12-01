"""Load the user's official ATT-CR checkout without modifying its source.

The original CUDA-only causal product and mask construction are replaced at
runtime by an equivalent chunked PyTorch scan. State-dict names are unchanged.
Numerical parity with the original CUDA extension has not yet been measured.
"""
from pathlib import Path
import importlib.util
import sys
import types
import torch
from torch import nn


def _module(name,path):
    spec=importlib.util.spec_from_file_location(name,str(path)); mod=importlib.util.module_from_spec(spec); sys.modules[name]=mod; spec.loader.exec_module(mod); return mod


def _scan(q,k,v,chunk=128,eps=1e-6):
    # q,k,v: [B,N,H,D], already ELU+1 transformed by upstream.
    q,k,v=[x.transpose(1,2) for x in (q,k,v)]; original_dtype=q.dtype
    if q.dtype in (torch.float16,torch.bfloat16): q,k,v=[x.float() for x in (q,k,v)]
    b,h,n,d=q.shape; z=k.new_zeros((b,h,d)); state=k.new_zeros((b,h,d,v.shape[-1])); out=[]
    for i in range(0,n,chunk):
        qc,kc,vc=(x[:,:,i:i+chunk] for x in (q,k,v))
        ks=kc.cumsum(2)+z.unsqueeze(2)
        kv=(kc.unsqueeze(-1)*vc.unsqueeze(-2)).cumsum(2)+state.unsqueeze(2)
        out.append(torch.einsum('bhnd,bhnde->bhne',qc,kv)/((qc*ks).sum(-1,keepdim=True)+eps))
        z=ks[:,:,-1]; state=kv[:,:,-1]
    return torch.cat(out,2).transpose(1,2).to(original_dtype)


def load_upstream_class(root):
    root=Path(root).resolve(); arch=root/'basicsr/models/archs/ATT_CR_Model.py'
    if not arch.is_file(): raise FileNotFoundError(f'Official checkout missing: {arch}; git clone https://github.com/wuyang2691/ATT-CR.git')
    try: import einops  # noqa: F401
    except ImportError as e: raise ImportError('Install einops to use the official ATT-CR checkout') from e
    prefix='_craft_official_attcr'
    for name in (prefix,prefix+'.models',prefix+'.models.archs',prefix+'.models.feature_maps'):
        if name not in sys.modules:
            pkg=types.ModuleType(name); pkg.__path__=[]; sys.modules[name]=pkg
    base=_module(prefix+'.models.feature_maps.base',root/'basicsr/models/feature_maps/base.py')
    sys.modules[prefix+'.models.feature_maps'].elu_feature_map=base.elu_feature_map
    fake=types.ModuleType('causal_product'); fake.causal_dot_product=lambda *args: None
    previous=sys.modules.get('causal_product'); sys.modules['causal_product']=fake
    try: causal=_module(prefix+'.models.archs.causal_linear_attention',root/'basicsr/models/archs/causal_linear_attention.py')
    finally:
        if previous is None: sys.modules.pop('causal_product',None)
        else: sys.modules['causal_product']=previous
    # Original module constructs CUDA masks and a dense triangular mask even
    # though all positions are valid. The replacement scan needs neither.
    causal.CausalLinearAttention.forward=lambda self,q,k,v,*masks: _scan(q,k,v,eps=self.eps)
    mask=types.ModuleType(prefix+'.models.archs.masking'); mask.TriangularCausalMask=lambda *a,**kw:None; mask.FullMask=lambda *a,**kw:None; sys.modules[mask.__name__]=mask
    plot=types.ModuleType(prefix+'.models.plot_feature'); plot.__all__=[]; sys.modules[plot.__name__]=plot
    return _module(prefix+'.models.archs.ATT_CR_Model',arch).ATT_CR

class OfficialATTCR(nn.Module):
    def __init__(self,root,weights=None,optical_only=False,dim=48,num_blocks=(1,2,8,2,1),heads=(2,2,8,2,2),scales=((3,5),(3,5),(1,3),(3,5),(3,5))):
        super().__init__(); cls=load_upstream_class(root); self.optical_only=optical_only
        self.model=cls(inp_channels=13 if optical_only else 15,out_channels=13,dim=dim,num_blocks=list(num_blocks),heads=list(heads),scales=[list(s) for s in scales],ffn_expansion_factor=2.66,bias=False,LayerNorm_type='WithBias')
        if weights:
            checkpoint=torch.load(weights,map_location='cpu',weights_only=False); state=checkpoint.get('params',checkpoint); self.model.load_state_dict(state,strict=True)
    def forward(self,optical,sar):
        if optical.ndim!=4 or sar.ndim!=4 or optical.shape[1]!=13 or sar.shape[1]!=2 or optical.shape[0]!=sar.shape[0] or optical.shape[-2:]!=sar.shape[-2:]:
            raise ValueError('Expected aligned optical [B,13,H,W] and SAR [B,2,H,W]')
        if min(optical.shape[-2:])<4 or any(n%4 for n in optical.shape[-2:]):
            raise ValueError('ATT-CR requires height and width divisible by 4 and at least 4 pixels; pad or crop explicitly before inference')
        # Package convention is 0..1; upstream uses 0..5 and SAR-first.
        x=optical*5 if self.optical_only else torch.cat([sar,optical*5],1)
        pred=self.model(x)/5
        return pred, {}
