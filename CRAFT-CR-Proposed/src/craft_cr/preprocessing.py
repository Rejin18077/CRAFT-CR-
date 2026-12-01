"""Optical is clipped to [0,10000] and scaled to [0,1]. SAR follows ATT-CR clipping; verify inputs are dB. ATT-CR uses /2000 for optical, so checkpoint inputs require conversion."""
import torch
BAND_NAMES=('B01','B02','B03','B04','B05','B06','B07','B08','B8A','B09','B10','B11','B12')
RGB_INDICES=(3,2,1)
def normalize_s2(x): return x.clamp(0,10000)/10000.
def normalize_s1(x):
    if x.shape[-3]!=2: raise ValueError('expected VV,VH')
    lo=x.new_tensor([-25.,-35.]).view(*([1]*(x.ndim-3)),2,1,1)
    return ((torch.maximum(torch.minimum(x,torch.zeros_like(x)),lo)-lo)/(-lo))*2
