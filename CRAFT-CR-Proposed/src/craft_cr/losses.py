import torch
import torch.nn.functional as F

def masked_mean(x,mask,eps=1e-8):
    mask=mask.expand_as(x); return (x*mask).sum()/(mask.sum()+eps)
def masked_l1(pred,target,valid): return masked_mean((pred-target).abs(),valid)
def sam_loss(pred,target,valid,eps=1e-8):
    p=pred.clamp_min(0); t=target.clamp_min(0); pn=torch.linalg.vector_norm(p,dim=1); tn=torch.linalg.vector_norm(t,dim=1)
    ok=(pn>eps)&(tn>eps)&(valid[:,0]>0)
    cosine=(p*t).sum(1)/(pn*tn).clamp_min(eps)
    angle=torch.acos(cosine.clamp(-1+1e-6,1-1e-6))
    return (angle*ok).sum()/ok.sum().clamp_min(1)
def mask_loss(logits,labels,valid,eps=1e-8):
    bce=masked_mean(F.binary_cross_entropy_with_logits(logits,labels,reduction='none'),valid)
    prob=torch.sigmoid(logits)*valid; target=labels*valid
    dice=1-(2*(prob*target).sum()+eps)/(prob.sum()+target.sum()+eps)
    return bce+dice
