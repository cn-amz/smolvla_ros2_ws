from __future__ import annotations
import numpy as np
import torch

def bc_accumulation_weights(is_pad):
    """Reproduce the original per-card batch loss with sequential microbatches."""
    if is_pad.ndim!=2 or is_pad.dtype!=torch.bool or not is_pad.shape[0] or not is_pad.shape[1]:
        raise ValueError('Nonempty boolean episode padding [B,T] required')
    counts=(~is_pad).sum(dim=1)
    if not (counts>0).all():raise ValueError('At least one valid timestep per microbatch required')
    return counts.to(torch.float64)/counts.sum()

def cfm_mean(errors, valid, dimensions):
    if errors.ndim != 3 or valid.shape != errors.shape[:2] or valid.dtype != torch.bool:
        raise ValueError('CFM errors [B,T,D] and boolean validity [B,T] required')
    if not 1 <= dimensions <= errors.shape[-1] or not valid.any(dim=1).all():
        raise ValueError('At least one valid timestep and valid action dimension required')
    if not torch.isfinite(errors).all(): raise ValueError('Nonfinite CFM')
    return (errors[:,:,:dimensions] * valid[:,:,None]).sum(dim=(1,2)) / (valid.sum(dim=1)*dimensions)

def fpo_loss(current, old, advantage, clip=.2):
    if current.shape != old.shape or current.shape != advantage.shape or current.ndim != 1:
        raise ValueError('Per-sample CFM and advantages required')
    if not all(torch.isfinite(v).all() for v in (current,old,advantage)) or not 0 < clip < 1:
        raise ValueError('Finite FPO inputs and clip in (0,1) required')
    log_ratio = old.detach()-current
    # Fail closed instead of silently clipping a pathological proxy to a new objective.
    if log_ratio.detach().abs().max() > 20: raise ValueError('FPO proxy log-ratio exceeded safety range')
    ratio=log_ratio.exp()
    objective=torch.minimum(ratio*advantage.detach(),ratio.clamp(1-clip,1+clip)*advantage.detach())
    return -objective.mean(), {'ratio':ratio.detach(),'log_ratio':log_ratio.detach(),
                             'clip_fraction':((ratio-1).abs()>clip).float().mean().detach()}

def mc_returns(rewards,durations,gamma=.99):
    if len(rewards)!=len(durations) or not 0<gamma<=1 or not all(type(n) is int and n>0 for n in durations):
        raise ValueError('Positive integer transition durations required')
    if not np.isfinite(rewards).all(): raise ValueError('Nonfinite rewards')
    values=[];future=0.
    for reward,n in reversed(list(zip(rewards,durations))):
        future=float(reward)+gamma**n*future;values.append(future)
    return np.array(values[::-1],np.float64)

def loo_advantages(returns,normalize=True):
    if len(returns)<2 or any(not len(v) or not np.isfinite(v).all() for v in returns):
        raise ValueError('At least two finite nonempty episodes required')
    out=[]
    for i,episode in enumerate(returns):
        row=[]
        for t,value in enumerate(episode):
            others=[v[t] for j,v in enumerate(returns) if j!=i and len(v)>t]
            row.append(float(value)-float(np.mean(others)) if others else float(value))
        out.append(np.array(row,np.float64))
    if normalize:
        scale=max(float(np.std(np.concatenate(out))),1e-8)
        out=[row/scale for row in out]
    return out

def transition_reward(old_potential,new_potential,*,success,drop,model_limit,gamma=.99):
    if not np.isfinite([old_potential,new_potential]).all(): raise ValueError('Nonfinite potential')
    terminal=bool(success or drop or model_limit)
    return float(gamma*(0. if terminal else new_potential)-old_potential
                 +(-5. if model_limit else 10. if success else -5. if drop else 0.))
