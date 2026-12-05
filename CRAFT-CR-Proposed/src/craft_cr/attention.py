"""Inclusive triangular linear attention for the proposed model.

This is a standalone formulation, not a checkpoint-compatible ATT-CR module.
It uses one ELU+1 feature map. The official attention module applies ELU+1
before a causal attention layer whose configured feature map is identity.
"""
import torch
import torch.nn.functional as F


def triangular_attention(q, k, v, *, upper=False, valid=None, eps=1e-6, chunk_size=128):
    """Return attention on tensors [batch, heads, tokens, channels].

    ``valid`` is an optional boolean [batch, tokens] key/query mask. Chunking
    bounds forward temporary storage, though autograd may retain intermediates
    proportional to sequence length. Accumulation uses float32 for low precision.
    """
    if q.ndim != 4 or q.shape != k.shape or v.shape[:3] != q.shape[:3]:
        raise ValueError('Expected q and k [B,H,N,D], v [B,H,N,Dv]')
    if chunk_size <= 0 or eps <= 0:
        raise ValueError('chunk_size and eps must be positive')
    b, h, n, d = q.shape
    if valid is not None and valid.shape != (b, n):
        raise ValueError('valid must have shape [B,N]')
    dtype = q.dtype
    accum_dtype = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
    if valid is not None:
        safe=valid.to(device=q.device,dtype=torch.bool)[:,None,:,None]
        q,k,v=[torch.where(safe,t,torch.zeros_like(t)) for t in (q,k,v)]
    q = F.elu(q.to(accum_dtype)) + 1
    k = F.elu(k.to(accum_dtype)) + 1
    v = v.to(accum_dtype)
    mask = None if valid is None else valid.to(device=q.device, dtype=accum_dtype)[:, None, :, None]
    if upper:
        q, k, v = (t.flip(2) for t in (q, k, v))
        if mask is not None:
            mask = mask.flip(2)
    if mask is not None:
        k = k * mask
    state_k = k.new_zeros((b, h, d))
    state_kv = k.new_zeros((b, h, d, v.shape[-1]))
    outputs = []
    for start in range(0, n, chunk_size):
        qc, kc, vc = (t[:, :, start:start + chunk_size] for t in (q, k, v))
        ks = kc.cumsum(2) + state_k.unsqueeze(2)
        kvs = (kc.unsqueeze(-1) * vc.unsqueeze(-2)).cumsum(2) + state_kv.unsqueeze(2)
        numerator = torch.einsum('bhnd,bhnde->bhne', qc, kvs)
        denominator = (qc * ks).sum(-1, keepdim=True) + eps
        out = numerator / denominator
        if mask is not None:
            out = out * mask[:, :, start:start + chunk_size]
        outputs.append(out)
        state_k, state_kv = ks[:, :, -1], kvs[:, :, -1]
    if not outputs:
        return v.to(dtype)
    result = torch.cat(outputs, dim=2)
    return (result.flip(2) if upper else result).to(dtype)
