import torch

def ensemble_predict(models,optical,sar):
    """Empirical ensemble spread; not calibrated without independent validation."""
    with torch.no_grad(): predictions=torch.stack([m(optical,sar)[0] for m in models])
    return predictions.mean(0),predictions.var(0,unbiased=False)
