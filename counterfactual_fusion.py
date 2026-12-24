"""Candidate-level residual fusion. No labels or original attack edits accepted."""
import numpy as np
import scipy.sparse as sp
import torch
from torch import nn
from torch.nn import functional as F


def edit_relation(matrix, fraction, kind, seed):
    """Independent deletion/insertion into the observed bipartite relation.

    Insertion uses the original complement; no dense adjacency allocation.
    pc insertion is an explicit stress view allowing multiple venues, not a
    claim that the synthetic graph obeys the original one-venue constraint.
    """
    if kind not in ('delete', 'insert') or not 0 < fraction < 1:
        raise ValueError('Invalid intervention')
    a = matrix.astype(np.int64).tocsr(copy=True)
    a.eliminate_zeros(); a.sort_indices()
    row, col = a.nonzero(); width = a.shape[1]
    occupied = row.astype(np.int64)*width+col
    count = max(1, int(len(occupied)*fraction))
    rng = np.random.default_rng(seed)
    if kind == 'delete':
        keep = np.ones(len(occupied), dtype=bool)
        changed = np.sort(rng.choice(len(occupied), count, replace=False))
        edits = occupied[changed]; keep[changed] = False
        codes = occupied[keep]
    else:
        available = int(a.shape[0])*width-len(occupied)
        if available < count:
            raise ValueError('Insufficient nonedges')
        ranks = np.sort(rng.choice(available, count, replace=False))
        lo, hi = ranks.copy(), ranks+len(occupied)
        while np.any(lo < hi):
            mid = (lo+hi)//2
            move = mid+1-np.searchsorted(occupied, mid, side='right') < ranks+1
            lo = np.where(move, mid+1, lo); hi = np.where(move, hi, mid)
        edits = lo; codes = np.concatenate([occupied, edits])
    out = sp.csr_matrix((np.ones(len(codes), dtype=np.int64),
                         (codes//width, codes % width)), shape=a.shape)
    return out, np.column_stack([edits//width, edits % width])


def evidence_features(scores, attribute_cosine, degree):
    """scores [V,R,N], degree [V,R,N], output [V,R,N,8].

    Response is symmetric across all observed/synthetic views, not distance
    to a presumed clean graph. No candidate labels enter the features.
    """
    if scores.ndim != 3 or degree.shape != scores.shape:
        raise ValueError('Expected matched [views,relations,nodes]')
    s = scores.clamp(-8, 8)/4
    mean = s.mean(1, keepdim=True).expand_as(s)
    attr = attribute_cosine[None, None, :].expand_as(s)
    deg = torch.log1p(degree)/torch.log1p(degree.amax(-1, keepdim=True).clamp_min(1))
    missing = (degree == 0).to(s.dtype)
    response = s-s.mean(0, keepdim=True)
    spread = s.std(0, unbiased=False, keepdim=True).expand_as(s)
    return torch.stack([s, mean, s-mean, attr, deg, missing, response, spread], -1)


class CandidateCorrection(nn.Module):
    def __init__(self, logits, mode='C', floor=.2, hidden=32, bound=.5):
        super().__init__()
        if mode not in ('A', 'A_plus', 'B', 'C', 'D') or not 0 <= floor < 1 or bound <= 0:
            raise ValueError('Invalid correction settings')
        self.mode, self.floor, self.bound = mode, float(floor), float(bound)
        self.prior = nn.Parameter(logits.detach().clone(), requires_grad=mode=='A_plus')
        if mode in ('B', 'C', 'D'):
            self.body = nn.Sequential(nn.Linear(8+len(logits), hidden), nn.Tanh(),
                                      nn.Linear(hidden, hidden), nn.Tanh())
            self.readout = nn.Linear(hidden, 1, bias=False)
            nn.init.zeros_(self.readout.weight)

    def forward(self, scores, features):
        views, relations, nodes = scores.shape
        delta = torch.zeros_like(scores)
        if self.mode in ('B', 'C', 'D'):
            f = features.clone()
            if self.mode == 'B':
                f[..., 6:] = 0  # capacity/input layout matched; no response signal
            ids = torch.eye(relations, device=scores.device, dtype=scores.dtype)
            ids = ids[None, :, None, :].expand(views, -1, nodes, -1)
            delta = self.bound*torch.tanh(self.readout(self.body(torch.cat([f, ids], -1))).squeeze(-1))
        weights = (1-self.floor)*torch.softmax(self.prior[None, :, None]+delta, dim=1)+self.floor/relations
        return (weights*scores).sum(1), weights, delta


def margin_consistency(scores, target):
    """Symmetric disagreement of positive/negative margins across views."""
    pos = torch.as_tensor(target['positive'], device=scores.device)
    neg = torch.as_tensor(target['negative'], device=scores.device)
    margins = scores[:, pos, None]-scores[:, None, neg]
    disagreement = (margins-margins.mean(0, keepdim=True)).square().mean((0, 2))
    weights = scores.new_tensor(target.get('positive_weights', [1.]*len(pos)))
    return (disagreement*weights).sum()/weights.sum().clamp_min(1e-12)


class CorrectionEvaluation(nn.Module):
    def __init__(self, cache, head, degree, device):
        super().__init__()
        self.cache, self.head, self.degree, self.device = cache, head, degree, device
        self.mode = head.mode

    def inputs(self, q):
        item = self.cache[int(q)]
        scores = item['scores'].to(self.device)
        features = evidence_features(scores, item['attribute_cosine'].to(self.device), self.degree)
        return scores, features

    def forward(self, x, edges, q):
        score, weight, _ = self.head(*self.inputs(q))
        return score[0], weight[0], []
