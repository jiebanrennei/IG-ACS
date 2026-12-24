"""Query-conditioned Select/Evidence/Inject; no labels, attack truth or LLM."""
import math
import torch
from torch import nn
from torch.nn import functional as F


def corroborated_conflict(attr, model, path, query, min_support=.6, margin=.1):
    """Select under-ranked nodes only with positive attribute AND path evidence.

    No edge/support is not a negative label. A relation must support both the
    query and its pseudo seeds; another missing relation cannot veto it.
    Scores are heuristic percentiles, not probabilities.
    """
    from scipy.stats import rankdata
    population = torch.ones(len(attr), dtype=torch.bool, device=attr.device)
    population[int(query)] = False

    def ranks(v):
        out = torch.zeros_like(v)
        if population.any():
            values = rankdata(v[population].detach().cpu().numpy(), method='average')
            out[population] = torch.as_tensor(values / len(values), device=v.device, dtype=v.dtype)
        return out

    ar, mr = ranks(attr), ranks(model)
    triples = path.reshape(len(attr), -1, 3)
    relation_support = triples[:, :, :2].min(-1).values * triples[:, :, 2]
    structure = relation_support.max(-1).values
    support = torch.minimum(ar, structure)
    eligible = population & (ar > min_support) & (structure > min_support)
    gap = (support - mr - margin).clamp_min(0)
    conflict = gap * support * eligible
    return conflict, support, mr, eligible


class QueryEvidenceFeedback(nn.Module):
    def __init__(self, in_features, hidden, intent_dim, fraction=0.2, strength=0.2, path_provider=None,
                 policy='legacy', min_support=.6, margin=.1):
        super().__init__()
        if not 0 < fraction <= 1 or not 0 < strength <= 1:
            raise ValueError('feedback fraction and strength must be in (0, 1]')
        self.fraction, self.strength = fraction, strength
        self.path_provider = path_provider
        if policy not in ('legacy', 'corroborated'):
            raise ValueError('Unknown feedback policy')
        if not 0 <= min_support < 1 or not 0 <= margin < 1:
            raise ValueError('Feedback support and margin must be in [0,1)')
        if policy == 'corroborated' and path_provider is None:
            raise ValueError('Corroborated feedback requires observed path evidence')
        self.policy, self.min_support, self.margin = policy, min_support, margin
        extra = path_provider.dimension if path_provider is not None else 0
        self.attribute = nn.Linear(in_features, hidden)
        self.delta = nn.Sequential(nn.Linear(2 * hidden + intent_dim + 4 + extra, hidden),
                                   nn.ReLU(), nn.Linear(hidden, hidden))
        self.gate = nn.Linear(4 + extra + intent_dim, 1)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, -2.0)
        nn.init.xavier_uniform_(self.delta[-1].weight, gain=0.1)
        nn.init.zeros_(self.delta[-1].bias)
        self.last_stats = {}

    def forward(self, x, zs, fused, intent, query=None, scale=1.0):
        if query is None or scale <= 0:
            self.last_stats = {'selected': 0, 'gate_mean': 0., 'scale': float(scale)}
            return fused
        q = int(query)
        if not 0 <= q < x.size(0):
            raise ValueError('feedback query outside graph')
        # Selection is a diagnostic, not a differentiable target the encoder
        # can inflate to win selection. Cosines are computed within each space.
        with torch.no_grad():
            xn = F.normalize(x, dim=-1)
            attr = (xn @ xn[q]).clamp(-1, 1).add(1).mul(.5)
            rel = torch.stack([(F.normalize(z, dim=-1) @ F.normalize(z[q], dim=0))
                               .clamp(-1, 1).add(1).mul(.5) for z in zs])
            mean = rel.mean(0)
            spread = rel.max(0).values - rel.min(0).values
            gap = attr - mean
            evidence = torch.stack([attr, mean, spread, gap], dim=-1)
            conflict = gap.abs() + spread
            if self.path_provider is not None:
                path = self.path_provider.features(x, q)
                evidence = torch.cat([evidence, path],dim=-1)
                # Missing relations are missing evidence, never negative support.
                triples=path.reshape(x.size(0),-1,3)
                valid=triples[:,:,2]
                support=(triples[:,:,:2].mean(-1)*valid).sum(-1)/valid.sum(-1).clamp_min(1)
                if self.policy == 'corroborated':
                    conflict, corroboration, mr, eligible = corroborated_conflict(
                        attr, mean, path, q, self.min_support, self.margin)
                    # Feed the calibrated evidence actually used for selection
                    # into the learned gate, rather than only raw cosine gaps.
                    evidence = torch.cat([torch.stack([corroboration, mr,
                        spread, corroboration-mr],dim=-1), path],dim=-1)
                else:
                    from scipy.stats import rankdata
                    rank=lambda v: torch.as_tensor(rankdata(v.cpu().numpy(),method='average')/len(v),device=x.device,dtype=x.dtype)
                    ar, mr=rank(attr),rank(mean)
                    corroboration=.5*(ar+support)
                    conflict=(corroboration-mr).abs() * torch.maximum(corroboration,mr)
                    conflict=conflict*(valid.sum(-1)>0)
            conflict[q] = 0
            k = min(max(1, math.ceil(x.size(0) * self.fraction)), x.size(0))
            idx = torch.topk(conflict, k, sorted=False).indices
            idx = idx[conflict[idx] > 1e-6]
        if idx.numel() == 0:
            self.last_stats = {'selected': 0, 'gate_mean': 0., 'scale': float(scale)}
            if self.policy == 'corroborated':
                self.last_stats.update(policy=self.policy, support_eligible=int(eligible.sum()),
                                       conflict_candidates=0)
            return fused
        iq = intent.reshape(1, -1).expand(idx.numel(), -1)
        ev = evidence[idx]
        gate = torch.sigmoid(self.gate(torch.cat([ev, iq], dim=-1)))
        if self.policy == 'corroborated':
            gate = gate * corroboration[idx, None]
        attr_h = self.attribute(x[idx])
        delta = self.delta(torch.cat([fused[idx], attr_h, iq, ev], dim=-1))
        # Bound perturbation norm relative to each base embedding.
        delta = torch.tanh(delta) / math.sqrt(fused.size(1))
        delta = delta * fused[idx].detach().norm(dim=-1, keepdim=True).clamp_min(1e-6)
        update = float(scale) * self.strength * gate * delta
        result = fused.index_add(0, idx, update)
        self.last_stats = {'selected': int(idx.numel()),
                           'gate_mean': float(gate.detach().mean()), 'scale': float(scale),
                           'update_ratio': float((update.detach().norm(dim=-1) /
                               fused[idx].detach().norm(dim=-1).clamp_min(1e-6)).mean())}
        if self.path_provider is not None:
            self.last_stats.update(
                evidence_available=int((valid.sum(-1)>0).sum()),
                corroborated_low_model=int((corroboration[idx]>mr[idx]).sum()),
                high_model_low_evidence=int((corroboration[idx]<mr[idx]).sum()),
                conflict_mean=float(conflict[idx].mean()))
            if self.policy == 'corroborated':
                self.last_stats.update(policy=self.policy, support_eligible=int(eligible.sum()),
                    conflict_candidates=int((conflict>1e-6).sum()),
                    support_mean=float(corroboration[idx].mean()))
        return result
