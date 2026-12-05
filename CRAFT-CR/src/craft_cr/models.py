"""Experimental two-stream model; upstream baseline is intentionally separate."""
import torch
from torch import nn
import torch.nn.functional as F
from .blocks import TransformerBlock, SARBlock
from .validity import validate_input_validity, downsample_input_validity, apply_transformer_stage

class Fusion(nn.Module):
    def __init__(self,c,mode):
        super().__init__(); self.mode=mode
        if mode=='concat': self.mix=nn.Conv2d(2*c,c,1)
        else:
            self.opt=nn.Conv2d(c,c,1); self.sar=nn.Conv2d(c,c,1)
            self.rel=nn.Sequential(nn.Conv2d(2*c+1,c,3,padding=1),nn.GELU(),nn.Conv2d(c,1,1))
            self.gate=nn.Sequential(nn.Conv2d(2*c+2,c,3,padding=1),nn.GELU(),nn.Conv2d(c,c,1))
            nn.init.constant_(self.gate[-1].bias,-1.)
    def forward(self,o,s,m):
        if self.mode=='concat':
            return self.mix(torch.cat([o,s],1)), None, None
        o=self.opt(o); s=self.sar(s)
        m=F.interpolate(m,size=o.shape[-2:],mode='bilinear',align_corners=False)
        cloud=m if self.mode in ('cloud','full') else torch.zeros_like(m)
        r=torch.sigmoid(self.rel(torch.cat([o,s,cloud],1))) if self.mode=='full' else torch.zeros_like(m)
        g=torch.sigmoid(self.gate(torch.cat([o,s,cloud,r],1)))
        return (1-g)*o+g*s,r,g

class CraftCR(nn.Module):
    def __init__(self,channels=16,blocks=(1,1,1,1,1),heads=(2,2,2,2,2),scales=(3,),mode='full',preserve=False,selector=True,triangular=True,single_scale_projection='legacy_v1'):
        super().__init__()
        if mode not in ('concat','gate','cloud','full'): raise ValueError('unknown fusion mode')
        self.preserve=preserve
        self.optical_stem=nn.Conv2d(13,channels,3,padding=1); self.sar_stem=nn.Conv2d(2,channels,3,padding=1)
        self.cloud=nn.Sequential(nn.Conv2d(13,channels,3,padding=1),nn.GELU(),nn.Conv2d(channels,1,1))
        cs=[channels,2*channels,4*channels]
        self.optical_stages=nn.ModuleList([nn.Sequential(*[TransformerBlock(c,heads[i],scales,selector,triangular,single_scale_projection) for _ in range(blocks[i])]) for i,c in enumerate(cs)])
        self.sar_stages=nn.ModuleList([SARBlock(c) for c in cs])
        self.optical_down=nn.ModuleList([nn.Conv2d(cs[i],cs[i+1],3,stride=2,padding=1) for i in range(2)])
        self.sar_down=nn.ModuleList([nn.Conv2d(cs[i],cs[i+1],3,stride=2,padding=1) for i in range(2)])
        self.fusions=nn.ModuleList([Fusion(c,mode) for c in cs])
        self.reduce2=nn.Conv2d(cs[2]+cs[1],cs[1],1); self.reduce1=nn.Conv2d(cs[1]+cs[0],cs[0],1)
        self.decoder2=nn.Sequential(*[TransformerBlock(cs[1],heads[3],scales,selector,triangular,single_scale_projection) for _ in range(blocks[3])])
        self.decoder1=nn.Sequential(*[TransformerBlock(cs[0],heads[4],scales,selector,triangular,single_scale_projection) for _ in range(blocks[4])])
        self.output=nn.Conv2d(cs[0],13,3,padding=1)
    def forward(self,optical,sar,input_valid_mask=None):
        if optical.ndim!=4 or optical.shape[1]!=13 or sar.ndim!=4 or sar.shape[1]!=2 or optical.shape[0]!=sar.shape[0] or optical.shape[-2:]!=sar.shape[-2:]: raise ValueError('expected aligned optical [B,13,H,W] and SAR [B,2,H,W]')
        mask=validate_input_validity(input_valid_mask,optical); masks=[]
        if mask is not None:
            optical=torch.where(mask,optical,torch.zeros_like(optical));sar=torch.where(mask,sar,torch.zeros_like(sar))
        m_logits=self.cloud(optical); m=torch.sigmoid(m_logits); o=self.optical_stem(optical); s=self.sar_stem(sar); fs=[]; rs=[]; gs=[]
        for i in range(3):
            masks.append(mask)
            o=apply_transformer_stage(self.optical_stages[i],o,mask); s=self.sar_stages[i](s)
            f,r,g=self.fusions[i](o,s,m); fs.append(f); rs.append(r); gs.append(g)
            if i<2: o=self.optical_down[i](o); s=self.sar_down[i](s); mask=downsample_input_validity(mask)
        d=apply_transformer_stage(self.decoder2,self.reduce2(torch.cat([F.interpolate(fs[2],size=fs[1].shape[-2:],mode='bilinear',align_corners=False),fs[1]],1)),masks[1])
        d=apply_transformer_stage(self.decoder1,self.reduce1(torch.cat([F.interpolate(d,size=fs[0].shape[-2:],mode='bilinear',align_corners=False),fs[0]],1)),masks[0])
        raw=optical+self.output(d); prediction=optical+m*(raw-optical) if self.preserve else raw
        return prediction, {'M':m,'mask_logits':m_logits,'R':rs,'G':gs,'fused':fs,'Y_raw':raw}
