"""Trainable query-conditioned attention over calibrated metapath scores."""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


def calibrated_scores(scores, query, eps=1e-6):
    """Return [R,N] z-scores and active relations; exclude anchor from moments."""
    values = np.asarray(scores, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] < 2 or not np.isfinite(values).all():
        raise ValueError('Expected finite [relations,nodes] scores')
    if not 0 <= int(query) < values.shape[1]:
        raise ValueError('Invalid query')
    bg = np.delete(values, int(query), axis=1)
    mean, std = bg.mean(1, keepdims=True), bg.std(1, keepdims=True)
    active = std[:, 0] > eps
    out = np.zeros_like(values)
    out[active] = (values[active]-mean[active])/std[active]
    return out.astype(np.float32), active


class RelationScoreAttention(nn.Module):
    """Static control and query-conditioned head share the same score interface."""
    def __init__(self, relations, feature_dim, hidden_dim, intent_dim,
                 mode='query', attention_dim=32, temperature=1.):
        super().__init__()
        if mode not in ('static', 'query') or temperature <= 0 or relations < 1:
            raise ValueError('Invalid attention configuration')
        self.mode, self.temperature = mode, float(temperature)
        self.logits = nn.Parameter(torch.zeros(relations))
        if mode == 'query':
            self.norm = nn.LayerNorm(hidden_dim)
            self.key = nn.Linear(hidden_dim, attention_dim)
            self.attribute = nn.Linear(feature_dim, attention_dim, bias=False)
            self.intent = nn.Linear(intent_dim, attention_dim, bias=False)
            self.relation = nn.Parameter(torch.empty(relations, attention_dim))
            nn.init.normal_(self.relation, std=.02)
            self.readout = nn.Linear(attention_dim, 1, bias=False)
            # Equal starting scores for both learned controls.
            nn.init.zeros_(self.readout.weight)

    def forward(self, attributes, relation_queries, intents, active):
        batch = attributes.shape[0]
        logits = self.logits.unsqueeze(0).expand(batch, -1)
        if self.mode == 'query':
            context = (self.attribute(F.normalize(attributes, dim=-1)) +
                       self.intent(F.normalize(intents, dim=-1)))
            keys = self.key(self.norm(relation_queries)) + self.relation.unsqueeze(0)
            logits = logits + self.readout(torch.tanh(keys+context.unsqueeze(1))).squeeze(-1)
        # Flat relations carry no evidence; all-flat returns finite uniform weights.
        valid = active.bool()
        valid = torch.where(valid.any(1, keepdim=True), valid, torch.ones_like(valid))
        return torch.softmax((logits/self.temperature).masked_fill(~valid, -torch.inf), dim=1)


def drop_undirected_pairs(edges, fraction, rng):
    """Drop complete undirected pairs, independently per relation/view."""
    if not 0 <= fraction < 1:
        raise ValueError('Invalid drop fraction')
    result = []
    for ei in edges:
        pair = ei[:, ei[0] < ei[1]]
        keep = rng.random_sample(pair.shape[1]) >= fraction
        idx = torch.as_tensor(np.flatnonzero(keep), device=ei.device)
        selected = pair[:, idx]
        result.append(torch.cat([selected, selected.flip(0)], dim=1))
    return result


def fit_head(head, train, valid, attributes, config, device):
    """Cross-view node identity objective. Receives no class/edit labels."""
    optimizer = torch.optim.Adam(head.parameters(), lr=config['learning_rate'],
                                 weight_decay=config['weight_decay'])
    rng = np.random.RandomState(config['seed'])
    trace, best, best_state = [], float('inf'), None

    def loss(indices, data):
        ids = torch.as_tensor(indices, dtype=torch.long)
        qids = data['query'][ids]
        weights = head(attributes[qids].to(device), data['relation_queries'][ids].to(device),
                       data['intent'][ids].to(device), data['active'][ids].to(device))
        scores = (weights.unsqueeze(-1)*data['scores'][ids].to(device)).sum(1)
        return F.cross_entropy(scores/config['score_temperature'], qids.to(device))

    for epoch in range(1, config['epochs']+1):
        head.train()
        total = 0.
        order = rng.permutation(len(train['query']))
        for start in range(0, len(order), config['batch_size']):
            ids = order[start:start+config['batch_size']]
            optimizer.zero_grad()
            value = loss(ids, train)
            if not torch.isfinite(value):
                raise ValueError('Nonfinite training loss')
            value.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 5.)
            optimizer.step()
            total += float(value.detach())*len(ids)
        head.eval()
        with torch.no_grad():
            val = sum(float(loss(np.arange(s, min(s+config['batch_size'], len(valid['query']))), valid))*
                      min(config['batch_size'], len(valid['query'])-s)
                      for s in range(0, len(valid['query']), config['batch_size']))/len(valid['query'])
        trace.append(dict(epoch=epoch, train_loss=total/len(order), validation_loss=val))
        if val < best:
            best, best_state = val, {k:v.detach().cpu().clone() for k,v in head.state_dict().items()}
        if epoch == 1 or epoch % 20 == 0 or epoch == config['epochs']:
            print('[head %s] epoch=%d train=%.5f val=%.5f' %
                  (head.mode, epoch, total/len(order), val), flush=True)
    head.load_state_dict(best_state)
    return trace, best_state
