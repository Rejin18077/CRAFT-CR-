"""ATT-CR-inspired blocks; these do not claim checkpoint compatibility."""
import torch
from torch import nn
import torch.nn.functional as F
from .attention import triangular_attention

class LayerNorm2d(nn.Module):
    def __init__(self, channels):
        super().__init__(); self.norm = nn.LayerNorm(channels)
    def forward(self, x):
        return self.norm(x.permute(0,2,3,1)).permute(0,3,1,2)

class MultiScaleAttention(nn.Module):
    def __init__(self, channels, heads=2, scales=(3,5), selector=True, triangular=True, single_scale_projection='legacy_v1'):
        super().__init__()
        if channels % heads or heads % 2: raise ValueError('channels must divide evenly into an even number of heads')
        if single_scale_projection not in ('legacy_v1','source_v2'): raise ValueError('single_scale_projection must be legacy_v1 or source_v2')
        self.heads = heads; self.scales = scales; self.triangular = triangular
        self.single_scale_projection = single_scale_projection
        self.query = nn.Conv2d(channels, channels, 1)
        self.kv = nn.ModuleList([nn.Sequential(nn.Conv2d(channels, 2*channels, 1, bias=False), nn.Conv2d(2*channels, 2*channels, s, padding=s//2, groups=2*channels, bias=False) if s>1 else nn.Identity()) for s in scales])
        self.selector = nn.Sequential(nn.Conv2d(channels,channels//4,1),nn.LeakyReLU(.2),nn.Conv2d(channels//4,channels//4,3,padding=1),nn.LeakyReLU(.2),nn.Conv2d(channels//4,channels,1)) if selector else None
        self.proj = nn.Identity() if len(scales)==1 and single_scale_projection=='source_v2' else nn.Conv2d(len(scales)*channels,channels,1)
        self.output = nn.Conv2d(channels,channels,1)
    def forward(self,x,valid_mask=None):
        b,c,h,w=x.shape; heads=self.heads; d=c//heads
        if valid_mask is not None:
            if valid_mask.shape!=(b,1,h,w): raise ValueError('valid_mask must have shape [B,1,H,W] matching attention features')
            valid=valid_mask.to(device=x.device,dtype=torch.bool).flatten(1)
            x=torch.where(valid_mask.to(device=x.device,dtype=torch.bool),x,torch.zeros_like(x))
        else: valid=None
        q=self.query(x).reshape(b,heads,d,h*w).transpose(2,3)
        outs=[]
        for layer in self.kv:
            k,v=layer(x).chunk(2,1)
            k=k.reshape(b,heads,d,h*w).transpose(2,3); v=v.reshape(b,heads,d,h*w).transpose(2,3)
            if self.triangular:
                a=triangular_attention(q[:,:heads//2],k[:,:heads//2],v[:,:heads//2],valid=valid)
                z=triangular_attention(q[:,heads//2:],k[:,heads//2:],v[:,heads//2:],upper=True,valid=valid)
                result=torch.cat((a,z),1)
            else:
                qpos=F.elu(q)+1; kpos=F.elu(k)+1
                if valid is not None: kpos=kpos*valid[:,None,:,None]
                kv=torch.einsum('bhnd,bhne->bhde',kpos,v)
                result=torch.einsum('bhnd,bhde->bhne',qpos,kv)/((qpos*kpos.sum(2,keepdim=True)).sum(-1,keepdim=True)+1e-6)
                if valid is not None: result=result*valid[:,None,:,None]
            outs.append(result.transpose(2,3).reshape(b,c,h,w))
        out=self.proj(torch.cat(outs,1))
        out=self.output(out * self.selector(x) if self.selector is not None else out)
        return out if valid is None else torch.where(valid_mask.to(device=x.device,dtype=torch.bool),out,torch.zeros_like(out))

class GDFN(nn.Module):
    def __init__(self,c,expansion=2.66):
        super().__init__(); hidden=int(c*expansion)
        self.inp=nn.Conv2d(c,2*hidden,1,bias=False); self.dw=nn.Conv2d(2*hidden,2*hidden,3,padding=1,groups=2*hidden,bias=False); self.out=nn.Conv2d(hidden,c,1,bias=False)
    def forward(self,x):
        a,b=self.dw(self.inp(x)).chunk(2,1); return self.out(F.gelu(a)*b)

class TransformerBlock(nn.Module):
    def __init__(self,c,heads=2,scales=(3,),selector=True,triangular=True,single_scale_projection='legacy_v1'):
        super().__init__(); self.n1=LayerNorm2d(c); self.attn=MultiScaleAttention(c,heads,scales,selector,triangular,single_scale_projection); self.n2=LayerNorm2d(c); self.ffn=GDFN(c)
    def forward(self,x,valid_mask=None):
        x=x+self.attn(self.n1(x),valid_mask); return x+self.ffn(self.n2(x))

class SARBlock(nn.Module):
    def __init__(self,c):
        super().__init__(); self.net=nn.Sequential(nn.Conv2d(c,c,3,padding=1,groups=c),nn.GELU(),nn.Conv2d(c,c,1),nn.GELU(),nn.Conv2d(c,c,3,padding=1,groups=c))
    def forward(self,x): return x+self.net(x)
