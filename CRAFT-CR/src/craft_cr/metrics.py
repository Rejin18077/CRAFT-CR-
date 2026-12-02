"""Per-image spectral metrics. SSIM uses local Gaussian moments, all bands.

This implementation has not been verified against the official evaluator.
"""
import math
import torch
import torch.nn.functional as F
from .losses import masked_mean

def ssim(pred,target,valid,data_range=1.,size=11,sigma=1.5):
    # Only windows whose entire support is valid are counted; no edge padding.
    h,w=pred.shape[-2:]; size=min(size,h,w)
    if size%2==0: size-=1
    if size<1: return float('nan')
    t=torch.arange(size,device=pred.device,dtype=pred.dtype)-(size-1)/2; g=torch.exp(-(t*t)/(2*sigma*sigma)); g=g/g.sum(); window=(g[:,None]*g[None,:]).expand(pred.shape[1],1,size,size)
    c=pred.shape[1]; conv=lambda x:F.conv2d(x,window,groups=c)
    mu_x=conv(pred); mu_y=conv(target); vx=(conv(pred*pred)-mu_x.square()).clamp_min(0); vy=(conv(target*target)-mu_y.square()).clamp_min(0); cov=conv(pred*target)-mu_x*mu_y
    score=((2*mu_x*mu_y+(.01*data_range)**2)*(2*cov+(.03*data_range)**2))/((mu_x.square()+mu_y.square()+(.01*data_range)**2)*(vx+vy+(.03*data_range)**2))
    usable=F.conv2d(valid,torch.ones(1,1,size,size,device=valid.device,dtype=valid.dtype))>=size*size
    return masked_mean(score,usable.to(score.dtype)).item() if usable.any() else float('nan')

def ndvi(x): return (x[:,7:8]-x[:,3:4])/(x[:,7:8]+x[:,3:4]+1e-8)

def metrics(pred,target,valid,data_range=1.,evaluation_mask=None):
    if valid.sum()==0: return {k:float('nan') for k in ('mae','rmse','psnr','sam_degrees','ssim','ndvi_mae','ndvi_rmse','cloud_mae','cloud_psnr','clear_mae')}
    err=pred-target; mse=masked_mean(err.square(),valid); mae=masked_mean(err.abs(),valid)
    p=pred.clamp_min(0); t=target.clamp_min(0); pn=torch.linalg.vector_norm(p,dim=1); tn=torch.linalg.vector_norm(t,dim=1)
    ok=(pn>1e-8)&(tn>1e-8)&(valid[:,0]>0); cosine=((p*t).sum(1)/(pn*tn).clamp_min(1e-8)).clamp(-1,1)
    sam=torch.acos(cosine)[ok].mean()*180/math.pi if ok.any() else torch.tensor(float('nan'))
    ndvi_error=ndvi(p)-ndvi(t)
    result={'mae':mae.item(),'rmse':mse.sqrt().item(),'psnr':float('inf') if mse.item()==0 else (10*torch.log10(data_range**2/mse)).item(),'sam_degrees':sam.item(),'ssim':ssim(pred,target,valid,data_range),'ndvi_mae':masked_mean(ndvi_error.abs(),valid).item(),'ndvi_rmse':masked_mean(ndvi_error.square(),valid).sqrt().item(),'cloud_mae':float('nan'),'cloud_psnr':float('nan'),'clear_mae':float('nan')}
    if evaluation_mask is not None:
        for region,mask in (('cloud',valid*evaluation_mask),('clear',valid*(1-evaluation_mask))):
            if mask.sum()>0:
                result[f'{region}_mae']=masked_mean(err.abs(),mask).item()
                if region=='cloud':
                    mm=masked_mean(err.square(),mask).item(); result['cloud_psnr']=float('inf') if mm==0 else 10*math.log10(data_range**2/mm)
    return result

def attcr_reference_metrics(pred,target):
    """Match ATT-CR senms_predict.py / metrics_glf_cr.py on unmasked tensors.

    Uses its asymmetric Gaussian center, zero padding and PSNR=100 at zero MSE.
    It is not the independently published dataset site's evaluator.
    """
    if pred.shape!=target.shape or pred.ndim!=4: raise ValueError('expected equal NCHW tensors')
    size=11; channels=pred.shape[1]; coords=torch.arange(size,device=pred.device,dtype=pred.dtype)
    gaussian=torch.exp(-((coords-size/2)**2)/(2*1.5**2)); gaussian=gaussian/gaussian.sum()
    window=(gaussian[:,None]*gaussian[None,:]).expand(channels,1,size,size)
    conv=lambda x:F.conv2d(x,window,padding=size//2,groups=channels)
    a,b=conv(pred),conv(target); aa=a.square(); bb=b.square(); ab=a*b
    va=conv(pred*pred)-aa; vb=conv(target*target)-bb; cov=conv(pred*target)-ab
    ss=(((2*ab+.01**2)*(2*cov+.03**2))/((aa+bb+.01**2)*(va+vb+.03**2))).mean().item()
    mse=(pred-target).square().mean().item(); psnr=100. if mse==0 else 10*math.log10(1./mse)
    return {'ssim':ss,'psnr':psnr}

def author_reference_metrics(pred,target):
    """Match dataset-site-linked UnCRtainTS img_metrics on unmasked float32 data.

    Uses the author's zero-padded Gaussian SSIM and unclamped spectra. Zero
    spectral norms or zero error follow the author's NaN/inf behavior.
    """
    if pred.shape!=target.shape or pred.ndim!=4: raise ValueError('expected equal NCHW tensors')
    size=11; channels=pred.shape[1]; coords=torch.arange(size,device=pred.device,dtype=torch.float32)
    gaussian=torch.exp(-((coords-size//2)**2)/(2*1.5**2)); gaussian=(gaussian/gaussian.sum()).to(pred.dtype)
    window=(gaussian[:,None]*gaussian[None,:]).expand(channels,1,size,size)
    conv=lambda x:F.conv2d(x,window,padding=size//2,groups=channels)
    a,b=conv(target),conv(pred);aa=a.square();bb=b.square();ab=a*b
    va=conv(target*target)-aa;vb=conv(pred*pred)-bb;cov=conv(target*pred)-ab
    ssim=(((2*ab+.01**2)*(2*cov+.03**2))/((aa+bb+.01**2)*(va+vb+.03**2))).mean()
    rmse=torch.sqrt(torch.mean((target-pred).square()))
    sam=(target*pred).sum(1)/torch.sqrt((target*target).sum(1))/torch.sqrt((pred*pred).sum(1))
    return {'MAE':(target-pred).abs().mean().item(),'RMSE':rmse.item(),'PSNR':(20*torch.log10(1/rmse)).item(),'SAM':(torch.acos(sam.clamp(-1,1)).mean()*180/torch.pi).item(),'SSIM':ssim.item()}
