"""Query-specific attribute geometry supervision, without labels/edge truth.

This is a replacement for the all-nodes-to-one-query intent loss, not member
supervision. RMS input normalization prevents sparse L1 features being swamped
by MLP biases. Matching pairwise cosine preserves similarities rather than
treating every other node as a negative community member.
"""
import math
import torch
from torch.nn import functional as F
from ig_model import QueryIntentGenerator


class AttributeGeometryIntentGenerator(QueryIntentGenerator):
    def forward(self, x_query):
        scaled = F.normalize(x_query, dim=-1) * math.sqrt(x_query.size(-1))
        return super().forward(scaled)


def attribute_geometry_loss(generator, features, batch_size=128, seed=0):
    if features.ndim != 2 or batch_size < 2:
        raise ValueError('Geometry training requires a feature matrix and batch_size >= 2')
    valid = (features.detach().square().sum(-1) > 1e-12).nonzero(as_tuple=False).flatten()
    if valid.numel() < 2:
        return None, dict(status='insufficient_nonzero_attributes')
    rng = torch.Generator(device='cpu').manual_seed(int(seed))
    chosen = torch.randperm(valid.numel(), generator=rng)[:batch_size].to(valid.device)
    x = features[valid[chosen]].detach()
    intents = generator(x)
    normalized = F.normalize(x, dim=-1)
    target = (normalized @ normalized.t()).detach()
    predicted = intents @ intents.t()
    off = ~torch.eye(len(x), dtype=torch.bool, device=x.device)
    geometry = F.mse_loss(predicted[off], target[off])
    # A unit vector has total variance <=1. Use a modest half-isotropic floor;
    # do not enforce a uniform class/prototype distribution.
    scaled_std = (intents.var(dim=0, unbiased=False) * intents.size(1) + 1e-4).sqrt()
    spread = F.relu(.5 - scaled_std).mean()
    loss = geometry + .1 * spread
    stats = dict(status='ok', samples=len(x), geometry=float(geometry.detach()),
                 spread=float(spread.detach()), target_cosine=float(target[off].mean()),
                 intent_cosine=float(predicted[off].detach().mean()),
                 scaled_std=float(scaled_std.detach().mean()))
    return loss, stats


@torch.no_grad()
def intent_geometry_diagnostics(generator, features, limit=256):
    indices = torch.linspace(0, len(features)-1, min(limit,len(features)), device=features.device).long()
    x = features[indices]
    x = x[x.square().sum(-1) > 1e-12]
    if len(x) < 2:
        return dict(status='insufficient_nonzero_attributes')
    z = generator(x)
    t = F.normalize(x,dim=-1)
    off = ~torch.eye(len(x), dtype=torch.bool,device=x.device)
    similarities = z @ z.t()
    targets = t @ t.t()
    return dict(samples=len(x), intent_cosine=float(similarities[off].mean()),
                target_cosine=float(targets[off].mean()),
                geometry_mse=float(F.mse_loss(similarities[off],targets[off])),
                query_variance=float(z.var(dim=0,unbiased=False).mean()))
