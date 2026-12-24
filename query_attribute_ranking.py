"""Observed-attribute soft relevance for query-conditioned graph embeddings.

Uses no labels, deleted edges, community size, or self-teacher predictions.
High-attribute-similarity candidates are mixed with random candidates; all
receive soft targets, not hard positive/negative community labels.
"""
import math
import torch
from torch.nn import functional as F


def query_attribute_ranking_loss(z_adv, z_rec, features, query, budget=256,
                                 seed=0, temperature=.2):
    n = features.size(0)
    q = int(query)
    if features.ndim != 2 or not 0 <= q < n or budget < 2:
        raise ValueError('Invalid query ranking inputs')
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('Ranking temperature must be positive and finite')
    if z_adv.ndim != 2 or z_rec.shape != z_adv.shape or z_adv.size(0) != n:
        raise ValueError('Both views must align with the feature matrix')
    with torch.no_grad():
        norms = features.norm(dim=-1)
        eligible = (norms > 1e-8).nonzero(as_tuple=False).flatten()
        eligible = eligible[eligible != q]
        if norms[q] <= 1e-8 or eligible.numel() < 2:
            return None, dict(status='insufficient_attributes')
        xn = F.normalize(features.detach(),dim=-1)
        attribute_scores = xn @ xn[q]
        size = min(budget,eligible.numel())
        # Stable CPU sort makes ties independent of CUDA top-k implementation.
        cpu_scores = attribute_scores.cpu().tolist()
        ranked = sorted(eligible.cpu().tolist(),key=lambda v:(-cpu_scores[v],v))
        top_count = min(max(1,size//4),size-1)
        top = ranked[:top_count]
        remaining = sorted(set(ranked)-set(top))
        rng = torch.Generator(device='cpu').manual_seed(int(seed))
        selected = torch.randperm(len(remaining),generator=rng)[:size-top_count].tolist()
        ids = torch.tensor(top+[remaining[i] for i in selected],device=features.device)
        target_scores = attribute_scores[ids]
        if float(target_scores.max()-target_scores.min()) < 1e-6:
            return None, dict(status='uninformative_attributes')
        target = F.softmax(target_scores/temperature,dim=0)
    losses=[]
    correlations=[]
    for embeddings in (z_adv,z_rec):
        # Exact scoring geometry used at search before the existing suspicion
        # multiplier. No extra projection head whose score disappears at test.
        z = F.normalize(embeddings,dim=-1)
        scores = z[ids] @ z[q]
        losses.append(F.kl_div(F.log_softmax(scores/temperature,dim=0),target,reduction='sum'))
        centered = scores.detach()-scores.detach().mean()
        tc = target_scores-target_scores.mean()
        correlations.append(float((centered*tc).sum()/(centered.norm()*tc.norm()+1e-8)))
    loss = torch.stack(losses).mean()
    return loss, dict(status='ok',candidates=len(ids),attribute_top=top_count,
        target_std=float(target_scores.std(unbiased=False)),kl=float(loss.detach()),
        correlation_adv=correlations[0],correlation_rec=correlations[1])
