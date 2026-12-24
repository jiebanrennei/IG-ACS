"""Self-supervised query ranking under extra relation masking. No attack truth."""
import torch
from torch.nn import functional as F


def mask_relation(edges, weights, num_nodes, rate, generator):
    """Drop unordered pairs together; preserve loops and original edge order."""
    if not 0 <= rate < 1:
        raise ValueError('mask rate must be in [0,1)')
    if edges.size(1) == 0 or rate == 0:
        return edges, weights
    lo, hi = edges.min(0).values, edges.max(0).values
    keys, inverse = torch.unique(lo * num_nodes + hi, return_inverse=True)
    nonself = keys.div(num_nodes, rounding_mode='floor') != keys.remainder(num_nodes)
    pair_ids = nonself.nonzero().flatten().cpu()
    count = int(pair_ids.numel() * rate)
    removed = pair_ids[torch.randperm(pair_ids.numel(), generator=generator)[:count]]
    keep = torch.ones(keys.numel(), dtype=torch.bool, device=edges.device)
    keep[removed.to(edges.device)] = False
    selected = keep[inverse]
    return edges[:, selected], None if weights is None else weights[selected]


def sample_candidates(scores, query, budget, generator):
    """Half high-ranked, half uniform remainder; query excluded."""
    valid = torch.arange(scores.numel(), device=scores.device)
    valid = valid[valid != int(query)]
    count = min(int(budget), valid.numel())
    if count < 2:
        return valid[:count]
    high = valid[torch.topk(scores[valid], max(1, count // 2)).indices]
    remaining = valid[~torch.isin(valid, high)]
    order = torch.randperm(remaining.numel(), generator=generator)[:count-high.numel()]
    return torch.cat([high, remaining[order.to(scores.device)]])


def ranking_kl(student_scores, teacher_scores, temperature):
    if temperature <= 0:
        raise ValueError('temperature must be positive')
    target = F.softmax(teacher_scores.detach() / temperature, dim=0)
    # Sum over candidates, no accidental extra division by candidate count.
    return F.kl_div(F.log_softmax(student_scores / temperature, dim=0),
                    target, reduction='sum') * temperature ** 2


def query_consistency_loss(model, intent_generator, x, relations, weights, query,
                           rate=.2, budget=256, temperature=.2, seed=0, relation_index=0):
    """Detached current-model reference vs masked student, both deterministic.

    This is online self-distillation, not an EMA teacher or clean-graph oracle.
    Evaluation mode disables dropout but keeps student gradients enabled.
    """
    encoder = model.encoder
    rng = torch.Generator().manual_seed(int(seed))
    modes = [(m, m.training) for root in (model, intent_generator) for m in root.modules()]
    old_query = getattr(encoder, 'feedback_query', None)
    try:
        model.eval()
        intent_generator.eval()
        if hasattr(encoder, 'set_feedback_query'):
            encoder.set_feedback_query(int(query))
        with torch.no_grad():
            ref = model(x, relations, weights, intent_generator(x[query]))
            ref = F.normalize(ref, dim=-1)
            ref_scores = ref @ ref[query]
            candidates = sample_candidates(ref_scores, query, budget, rng)
            target = ref_scores[candidates].clone()
        masked = list(relations)
        masked_weights = list(weights)
        r = int(relation_index) % len(relations)
        masked[r], masked_weights[r] = mask_relation(
            relations[r], weights[r], x.size(0), rate, rng)
        student = model(x, masked, masked_weights, intent_generator(x[query]))
        student = F.normalize(student, dim=-1)
        scores = student[candidates] @ student[query]
        loss = ranking_kl(scores, target, temperature) if candidates.numel() > 1 else student.sum()*0
        return loss, {'loss': float(loss.detach()), 'relation': r,
                      'removed_directed': relations[r].size(1)-masked[r].size(1),
                      'candidates': int(candidates.numel()),
                      'teacher_std': float(target.std(unbiased=False)) if target.numel() else 0.}
    finally:
        for module, training in modes:
            module.training = training
        if hasattr(encoder, 'set_feedback_query'):
            encoder.set_feedback_query(old_query)
