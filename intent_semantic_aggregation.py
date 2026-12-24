"""Fixed zero/one/two-step memberships; differentiable leave-self-out messages.
An IDBR-inspired adaptation, not a reproduction. No label or deletion inputs.
"""
import numpy as np
import scipy.sparse as sp
import torch
from idbr_distribution import observed_matrices


def build_multihop(assignments, edges):
    d = assignments.detach().cpu().numpy().astype(np.float32)
    matrices = observed_matrices(edges, len(d))
    first, second, valid, coverage = [], [], [], []
    for a in matrices:
        degree = np.asarray(a.sum(1)).ravel()
        ok = degree > 0
        t = sp.diags(np.divide(1., degree, out=np.zeros_like(degree), where=ok)) @ a
        p1 = np.asarray(t @ d)
        # No fallback rows enter the second step as fictitious neighbors.
        p2 = np.asarray(t @ p1)
        support = np.asarray(t @ ok.astype(np.float32)).ravel()
        p2 /= np.maximum(p2.sum(1, keepdims=True), 1e-12)
        first.append(p1); second.append(p2); valid.append(ok); coverage.append(support)
    return (torch.from_numpy(np.stack(first)), torch.from_numpy(np.stack(second)),
            torch.from_numpy(np.stack(valid)), torch.from_numpy(np.stack(coverage)))


def leave_self_out(h, membership, valid, eps=1e-5):
    """Apply off-diagonal row-normalized P diag(1/P.sum(0)) P.T without NxN.
    Invalid nodes neither donate nor receive. Denominator is cached-data-only.
    """
    p = membership.detach() * valid[:, None].to(membership.dtype)
    mass = p.sum(0)
    inv = torch.where(mass > 1e-12, mass.clamp_min(1e-12).reciprocal(), torch.zeros_like(mass))
    centers = (p.t() @ h) * inv[:, None]
    diagonal = (p.square() * inv).sum(1)
    remaining = p.sum(1) - diagonal
    eligible = valid & (remaining > eps)
    message = ((p @ centers) - diagonal[:, None] * h) / remaining.clamp_min(eps)[:, None]
    return torch.where(eligible[:, None], message, torch.zeros_like(message)), eligible


class IntentSemanticAggregation:
    def __init__(self, cache, edges, mode, rho=.5):
        if mode not in ('self', 'one', 'two') or not 0 <= rho <= 1:
            raise ValueError('Invalid semantic distribution mode/rho')
        self.mode, self.rho = mode, float(rho)
        self.d = cache.assignments.detach().cpu()
        self.p1, self.p2, self.valid, self.coverage = build_multihop(self.d, edges)
        self.stats = {}
        self._device_key = None
        self._tensors = None

    def apply(self, zs, strength):
        if strength == 0:
            return zs
        if not 0 <= strength <= 1:
            raise ValueError('Semantic residual strength outside [0,1]')
        key = (zs[0].device, zs[0].dtype)
        if key != self._device_key:
            self._tensors = [v.to(device=key[0], dtype=key[1]) for v in (self.d,self.p1,self.p2,self.coverage)]
            self._device_key = key
        d,p1,p2,coverage = self._tensors
        valid = self.valid.to(zs[0].device)
        outputs, ratios, eligible_rates = [], [], []
        for r,h in enumerate(zs):
            # Same donor/receiver mask for S0/S1/S2 to isolate distribution source.
            m1, ok1 = leave_self_out(h, d if self.mode == 'self' else p1[r], valid[r])
            if self.mode == 'two':
                m2, ok2 = leave_self_out(h, p2[r], valid[r] & (coverage[r] > 1e-6))
                # Fixed total budget; missing second-step support falls back to one-step.
                weight = self.rho * coverage[r].clamp(0,1) * ok2.to(h.dtype)
                message = (1-weight[:,None])*m1 + weight[:,None]*m2
                eligible = ok1 | ok2
            else:
                message, eligible = m1, ok1
            with torch.no_grad():
                hn = h.norm(dim=-1, keepdim=True)
                bound = (hn / message.norm(dim=-1, keepdim=True).clamp_min(1e-12)).clamp(max=1)
            delta = strength * bound * message
            outputs.append(h + delta)
            ratios.append(float((delta.detach().norm(dim=-1) / hn.squeeze(-1).clamp_min(1e-12)).mean()))
            eligible_rates.append(float(eligible.float().mean()))
        self.stats = dict(mode=self.mode, strength=float(strength), update_ratio=ratios, eligible=eligible_rates)
        return outputs

    def diagnostics(self):
        return dict(mode=self.mode, rho=self.rho,
            one_variance=self.p1.var(1,unbiased=False).mean(-1).tolist(),
            two_variance=self.p2.var(1,unbiased=False).mean(-1).tolist(),
            one_two_l1=(self.p1-self.p2).abs().sum(-1).mean(-1).tolist(),
            valid_fraction=self.valid.float().mean(-1).tolist(),
            two_coverage=self.coverage.mean(-1).tolist())

    def export(self):
        return dict(version=1, mode=self.mode, rho=self.rho, p1=self.p1.cpu(),
                    p2=self.p2.cpu(), valid=self.valid.cpu(), coverage=self.coverage.cpu())

    @classmethod
    def restore(cls, cache, state, mode, rho):
        if state.get('version') != 1 or state['mode'] != mode or state['rho'] != rho:
            raise ValueError('Semantic cache version/mode/rho mismatch')
        obj=cls.__new__(cls)
        obj.mode,obj.rho,obj.d=mode,float(rho),cache.assignments.detach().cpu()
        obj.p1,obj.p2,obj.valid,obj.coverage=[state[k].detach().cpu() for k in ('p1','p2','valid','coverage')]
        shape=cache.distributions.shape
        if (obj.p1.shape != shape or obj.p2.shape != shape
                or obj.valid.shape != shape[:2] or obj.coverage.shape != shape[:2]
                or obj.valid.dtype != torch.bool
                or not torch.equal(obj.valid,cache.degrees.cpu()>0)):
            raise ValueError('Semantic cache shape/validity mismatch')
        for tensor in (obj.p1,obj.p2,obj.coverage):
            if not torch.isfinite(tensor).all() or (tensor < 0).any() or (tensor > 1.00001).any():
                raise ValueError('Invalid semantic cache values')
        for p in (obj.p1,obj.p2):
            mass=p.sum(-1)
            if not torch.all((mass.abs()<1e-6)|((mass-1).abs()<1e-5)):
                raise ValueError('Invalid semantic distribution normalization')
        obj.stats={}; obj._device_key=None; obj._tensors=None
        return obj
