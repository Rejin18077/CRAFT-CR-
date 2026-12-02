"""Mask losses are opt-in; target-derived labels never enter model inference."""
import torch

def teacher_difference(cloudy,clear,threshold=.15):
    """Training-only pseudo-label; scene changes bias this and it is not ground truth."""
    return ((cloudy-clear).abs().mean(dim=1,keepdim=True)>threshold).to(cloudy.dtype).detach()
