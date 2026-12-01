"""Optional input-validity mask policy v1, separate from target/cloud masks."""
import torch
import torch.nn.functional as F

def validate_input_validity(mask,optical):
    if mask is None:return None
    expected=(optical.shape[0],1,*optical.shape[-2:])
    if mask.shape!=expected:raise ValueError(f'input_valid_mask must have shape {expected}')
    mask=mask.to(device=optical.device)
    if not torch.isfinite(mask).all() or not ((mask==0)|(mask==1)).all():raise ValueError('input_valid_mask must contain only finite 0/1 values')
    return mask.bool()

def downsample_input_validity(mask):
    """Valid only if all in-image positions in stride-2 convolution footprint are valid."""
    if mask is None:return None
    return F.max_pool2d((~mask).float(),kernel_size=3,stride=2,padding=1)==0

def apply_transformer_stage(stage,x,mask):
    if mask is None:return stage(x)
    for block in stage:x=block(x,mask)
    return x
