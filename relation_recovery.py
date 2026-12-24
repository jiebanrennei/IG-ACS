"""Observed-relation denoising with complete-observation negative exclusion."""
import numpy as np
import torch
from torch.nn import functional as F


def recovery_batch(edges, weights, observed, budget, seed):
    # Only retained training edges are held out. Full observed adjacency is
    # used for exclusion, so sparsification omissions never become negatives.
    n = observed.shape[0]
    if observed.shape != (n, n):
        raise ValueError('Expected square observed adjacency')
    cpu = edges.detach().cpu().numpy()
    keys = np.minimum(cpu[0], cpu[1])*n + np.maximum(cpu[0], cpu[1])
    unique = np.unique(keys[cpu[0] != cpu[1]])
    rng = np.random.RandomState(seed % (2**32))
    count = min(budget, max(0, len(unique)//10))
    chosen = rng.choice(unique, count, replace=False) if count else np.array([], dtype=np.int64)
    positive, negative = [], []
    for key in chosen:
        u, v = int(key//n), int(key%n)
        if rng.rand() < .5:
            u, v = v, u
        if observed[u, v] <= 0:
            raise ValueError('Training edge is absent from full observed relation')
        # Same anchor, bounded rejection sampling; dense/complete rows skip.
        candidates = rng.randint(0, n, size=128)
        valid = candidates[(candidates != u) &
                           (np.asarray(observed[u, candidates].toarray()).ravel() == 0)]
        if len(valid):
            positive.append((u,v))
            negative.append((u,int(valid[0])))
    positive = np.asarray(positive, dtype=np.int64).reshape(-1,2)
    negative = np.asarray(negative, dtype=np.int64).reshape(-1,2)
    removed = np.minimum(positive[:,0],positive[:,1])*n + np.maximum(positive[:,0],positive[:,1])
    keep = torch.as_tensor(~np.isin(keys,removed),device=edges.device)
    return (edges[:,keep], None if weights is None else weights[keep],
            torch.as_tensor(positive.T,device=edges.device),
            torch.as_tensor(negative.T,device=edges.device))


def recovery_loss(model, generator, x, relations, weights, observed, query,
                  relation_index=0, budget=256, seed=0, margin=.1, temperature=.2):
    r = int(relation_index) % len(relations)
    edge, weight, pos, neg = recovery_batch(relations[r], weights[r], observed[r], budget, seed)
    if pos.size(1) == 0:
        return None, {'pairs':0, 'relation':r}
    modified, ws = list(relations), list(weights)
    modified[r], ws[r] = edge, weight
    # Keep training mode: HII activation checkpointing bounds memory.
    zs, fused, _ = model.encoder.encode_per_relation(x,modified,ws,generator(x[query]))
    def score(z, pairs):
        return F.cosine_similarity(z[pairs[0]],z[pairs[1]],dim=-1)
    # Both relation-specific and search (fused) representations receive signal.
    p = .5*(score(zs[r],pos)+score(fused,pos))
    m = .5*(score(zs[r],neg)+score(fused,neg))
    loss = F.softplus((m-p+margin)/temperature).mean()*temperature
    return loss, {'pairs':pos.size(1), 'relation':r, 'loss':float(loss.detach()),
                  'pair_accuracy':float((p>m).float().mean().detach()),
                  'positive_score':float(p.detach().mean()), 'negative_score':float(m.detach().mean())}


def add_bounded_auxiliary_gradients(loss, parameters, weight=.1, max_ratio=.1):
    """Cap auxiliary global norm relative to existing main-loss gradients."""
    params = [p for p in parameters if p.requires_grad]
    # Reentrant activation checkpointing in PyTorch 1.12 requires backward,
    # not autograd.grad. Preserve main gradients while collecting this task.
    main_grads = [p.grad for p in params]
    for p in params:
        p.grad = None
    try:
        loss.backward()
        grads = [p.grad for p in params]
    finally:
        for p,g in zip(params,main_grads):
            p.grad = g
    device = loss.device
    main_sq = torch.zeros((),device=device)
    aux_sq = torch.zeros((),device=device)
    dot = torch.zeros((),device=device)
    for p,g in zip(params,grads):
        if p.grad is not None:
            main_sq += p.grad.detach().square().sum()
        if g is not None:
            aux_sq += g.detach().square().sum()
            if p.grad is not None:
                dot += (g.detach()*p.grad.detach()).sum()
    main_norm, aux_norm = main_sq.sqrt(), aux_sq.sqrt()
    if not torch.isfinite(main_norm+aux_norm):
        raise FloatingPointError('Nonfinite recovery/main gradient')
    scale = min(float(weight), float(max_ratio*main_norm/(aux_norm+1e-12)))
    for p,g in zip(params,grads):
        if g is not None:
            if p.grad is None:
                p.grad = g.detach()*scale
            else:
                p.grad.add_(g.detach(),alpha=scale)
    return {'gradient_scale':scale,
            'gradient_ratio':float(scale*aux_norm/(main_norm+1e-12)),
            'gradient_cosine':float(dot/(main_norm*aux_norm+1e-12))}
