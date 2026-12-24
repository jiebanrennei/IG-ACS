"""Attribute-only latent intent variants. No graph, labels or deletion truth.

The original MLP and downstream RNG stream are preserved at initialization.
Prototype factors are learned representations, not labelled community classes.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from ig_model import QueryIntentGenerator


class ResidualIntentGenerator(QueryIntentGenerator):
    def __init__(self, in_features, intent_dim, variant='prototype', count=8,
                 temperature=.2, strength=.1):
        if variant not in ('prototype', 'residual_mlp'):
            raise ValueError('Expected prototype or residual_mlp')
        if count < 2 or not math.isfinite(temperature) or temperature <= 0:
            raise ValueError('At least two factors and a finite positive temperature required')
        if not math.isfinite(strength) or not 0 <= strength <= 1:
            raise ValueError('Intent residual strength must be finite and in [0, 1]')
        super().__init__(in_features, intent_dim)
        self.variant, self.count = variant, count
        self.temperature, self.strength = temperature, strength
        # CPU construction, before .to(device). Extra parameters must not change
        # initialization of the encoder / edge heads created after this object.
        with torch.random.fork_rng(devices=[]):
            if variant == 'prototype':
                self.prototypes = nn.Parameter(torch.empty(count, intent_dim))
                nn.init.normal_(self.prototypes, std=intent_dim ** -.5)
            else:
                # K=8 -> D*4+4*D = K*D, exactly the prototype parameter count.
                width = max(1, count // 2)
                self.residual = nn.Sequential(nn.Linear(intent_dim, width, bias=False),
                                              nn.Tanh(), nn.Linear(width, intent_dim, bias=False))

    def components(self, x_query):
        base = super().forward(x_query)
        if self.variant == 'prototype':
            centers = F.normalize(self.prototypes, dim=-1)
            probabilities = F.softmax((base @ centers.t()) / self.temperature, dim=-1)
            residual = probabilities @ centers
        else:
            probabilities = None
            residual = self.residual(base)
            # Match the prototype mixture's <=1 norm bound without forcing unit
            # length (which would artificially amplify tiny control residuals).
            residual = residual / residual.norm(dim=-1, keepdim=True).clamp_min(1.)
        return base, residual, probabilities

    def forward(self, x_query):
        if self.strength == 0:
            return super().forward(x_query)  # exact legacy path, no renormalization
        base, residual, _ = self.components(x_query)
        return F.normalize(base + self.strength * residual, dim=-1)

    @torch.no_grad()
    def diagnostics(self, features, limit=256):
        if features.ndim != 2 or features.size(0) == 0:
            raise ValueError('Diagnostics require a nonempty feature matrix')
        indices = torch.linspace(0, features.size(0)-1, min(limit, features.size(0)),
                                 device=features.device).long()
        base, residual, p = self.components(features[indices])
        mixed = base if self.strength == 0 else F.normalize(base + self.strength * residual, dim=-1)
        def grad_norm(parameters):
            return math.sqrt(sum(float(v.grad.detach().square().sum()) for v in parameters
                                 if v.grad is not None))
        extra = [v for name, v in self.named_parameters() if not name.startswith('mlp.')]
        stats = dict(variant=self.variant, samples=len(indices),
                     residual_ratio=float((self.strength * residual.norm(dim=-1)).mean()),
                     intent_shift=float((mixed-base).norm(dim=-1).mean()),
                     query_variance=float(mixed.var(dim=0, unbiased=False).mean()),
                     base_grad_norm=grad_norm(self.mlp.parameters()),
                     extra_grad_norm=grad_norm(extra))
        if p is not None:
            entropy = lambda t: -(t * t.clamp_min(1e-12).log()).sum(dim=-1)
            avg = p.mean(0)
            individual_entropy = entropy(p).mean()
            average_entropy = entropy(avg)
            centers = F.normalize(self.prototypes, dim=-1)
            cosines = centers @ centers.t()
            off_diag = ~torch.eye(self.count, dtype=torch.bool, device=features.device)
            stats.update(mean_node_entropy=float(individual_entropy),
                         population_entropy=float(average_entropy),
                         assignment_information=float((average_entropy-individual_entropy).clamp_min(0)),
                         effective_usage=float(average_entropy.exp()),
                         prototype_cosine_mean=float(cosines[off_diag].mean()),
                         prototype_cosine_max=float(cosines[off_diag].max()),
                         mean_probabilities=avg.cpu().tolist())
        return stats


def build_query_intent(in_features, intent_dim, variant='mlp', count=8,
                       temperature=.2, strength=.1, training='legacy'):
    if training in ('attribute_geometry', 'normalized_input'):
        if variant != 'mlp':
            raise ValueError('Attribute geometry uses the plain MLP, without prototype branches')
        from intent_geometry import AttributeGeometryIntentGenerator
        return AttributeGeometryIntentGenerator(in_features, intent_dim)
    if training != 'legacy':
        raise ValueError('Unknown intent training protocol: ' + str(training))
    if variant == 'mlp':
        return QueryIntentGenerator(in_features, intent_dim)
    return ResidualIntentGenerator(in_features, intent_dim, variant, count, temperature, strength)


def validate_intent_checkpoint(saved, current):
    """Missing metadata denotes legacy MLP; never reinterpret old weights."""
    if saved.get('no_intent_loss', False) != current.get('no_intent_loss', False):
        raise ValueError('Checkpoint no_intent_loss mismatch; use a separate training run')
    if saved.get('lambda_attribute_ranking',0.) != current.get('lambda_attribute_ranking',0.):
        raise ValueError('Checkpoint attribute-ranking objective mismatch; use a separate training run')
    if current.get('lambda_attribute_ranking',0.) > 0:
        for key, default in (('attribute_ranking_budget',256),('attribute_ranking_temperature',.2),
                             ('attribute_ranking_warmup',20),('attribute_ranking_ramp',20)):
            if saved.get(key,default) != current.get(key,default):
                raise ValueError('Checkpoint configuration mismatch: ' + key)
    if saved.get('intent_training','legacy') != current.get('intent_training','legacy'):
        raise ValueError('Checkpoint intent_training mismatch; input normalization and objective differ')
    if current.get('intent_training','legacy') == 'attribute_geometry':
        for key, default in (('intent_geometry_weight',1.), ('intent_geometry_batch',128)):
            if saved.get(key,default) != current.get(key,default):
                raise ValueError('Checkpoint configuration mismatch: ' + key)
    old = saved.get('intent_variant', 'mlp')
    new = current.get('intent_variant', 'mlp')
    if old != new:
        raise ValueError('Checkpoint intent_variant mismatch; train a separate model')
    if new != 'mlp':
        for key, default in (('intent_prototypes', 8), ('intent_temperature', .2),
                             ('intent_residual_strength', .1)):
            if saved.get(key, default) != current.get(key, default):
                raise ValueError('Checkpoint configuration mismatch: ' + key)
