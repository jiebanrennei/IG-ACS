"""Label-free shared attribute soft clusters and equal-budget candidate retrieval."""
import numpy as np
from intent_conflict_diagnostic import fit_roles, propagate


def distribution_quality(d, queries, neighbors):
    d = np.asarray(d, dtype=np.float64)
    if d.ndim != 2 or not np.isfinite(d).all() or (d < 0).any() or not np.allclose(d.sum(1), 1):
        raise ValueError('Invalid soft distribution')
    k = d.shape[1]
    if k < 2:
        raise ValueError('At least two clusters required')
    usage = d.mean(0)
    entropy = -(d*np.log(np.maximum(d, 1e-15))).sum(1)
    query_d = d[np.asarray(queries)]
    issues = []
    effective = float(np.exp(-(usage*np.log(np.maximum(usage, 1e-15))).sum()))
    if effective < 1.5:
        issues.append('collapsed_cluster_usage')
    if float(np.mean(np.abs(d-1/k))) < 1e-5:
        issues.append('uniform_assignments')
    if len(query_d) > 1 and float(query_d.var(0).mean()) < 1e-10:
        issues.append('indistinguishable_query_distributions')
    return dict(effective_clusters=effective, cluster_mass=usage.tolist(),
        hard_cluster_sizes=np.bincount(d.argmax(1), minlength=k).tolist(),
        mean_normalized_entropy=float(entropy.mean()/np.log(k)),
        mean_max_membership=float(d.max(1).mean()),
        query_variance=float(query_d.var(0).mean()),
        node_variance=float(d.var(0).mean()),
        relations=[dict(valid_nodes=int((p.sum(1)>0).sum()),
            variance=float(p[p.sum(1)>0].var(0).mean()) if (p.sum(1)>0).any() else None)
            for p in neighbors], blocking_issues=issues)


def build_shared_distribution(attributes, matrices, queries, clusters=16, dim=32, seed=314159):
    # Only attributes enter clustering; no labels, queries, or edges are fit targets.
    ds, fit = fit_roles([attributes], clusters, dim, seed)
    d = ds[0]
    neighbors, degree = propagate(np.repeat(d[None], len(matrices), axis=0), matrices)
    quality = distribution_quality(d, queries, neighbors)
    quality['fit'] = fit[0]
    return d, neighbors, degree, quality


def ranked_ids(scores, query, tie_priority):
    scores = np.asarray(scores)
    if scores.ndim != 1 or not np.isfinite(scores).all():
        raise ValueError('Scores must be a finite vector')
    if not 0 <= query < len(scores) or np.shape(tie_priority) != scores.shape:
        raise ValueError('Invalid query or tie priorities')
    ids = np.arange(len(scores))
    ids = ids[ids != query]
    return ids[np.lexsort((np.asarray(tie_priority)[ids], -scores[ids]))]


def mix_candidates(structural, scores, query, budget, structural_fraction, tie_priority):
    """Identical retained prefix for every retrieval variant; exact unique budget."""
    structural = np.asarray(structural, dtype=np.int64)
    if not 0 <= structural_fraction <= 1 or not 1 <= budget <= len(scores)-1:
        raise ValueError('Invalid budget or structural fraction')
    if len(np.unique(structural)) != len(structural) or query in structural:
        raise ValueError('Structural candidates must be unique and exclude query')
    if len(structural) < budget or (structural < 0).any() or (structural >= len(scores)).any():
        raise ValueError('Structural pool cannot supply matched budget')
    retain = int(np.floor(budget*structural_fraction))
    core = structural[:retain]
    order = ranked_ids(scores, query, tie_priority)
    supplement = order[~np.isin(order, core)][:budget-retain]
    return np.concatenate([core, supplement])


def candidate_metrics(candidates, baseline, labels, query, base_scores, tie_priority):
    """Evaluation only. No labels are accepted by any retrieval routine."""
    candidates, baseline = np.asarray(candidates), np.asarray(baseline)
    labels = np.asarray(labels)
    if labels[query] < 0 or np.any(labels < 0):
        raise ValueError('This ACM diagnostic requires complete class labels')
    if query in candidates or len(np.unique(candidates)) != len(candidates) or len(candidates) != len(baseline):
        raise ValueError('Candidate budget/uniqueness violation')
    true_ids = np.flatnonzero((labels == labels[query]) & (np.arange(len(labels)) != query))
    if not len(true_ids):
        raise ValueError('Query has no positive members')
    new = np.setdiff1d(candidates, baseline)
    lost = np.setdiff1d(baseline, candidates)
    hits = int(np.isin(candidates, true_ids).sum())
    new_hits = int(np.isin(new, true_ids).sum())
    lost_hits = int(np.isin(lost, true_ids).sum())
    order = candidates[np.lexsort((np.asarray(tie_priority)[candidates], -np.asarray(base_scores)[candidates]))]
    result = dict(candidate_count=len(candidates), hits=hits, candidate_recall=hits/len(true_ids),
        candidate_precision=hits/len(candidates), new_count=len(new), new_hits=new_hits,
        new_precision=new_hits/len(new) if len(new) else None, lost_hits=lost_hits,
        net_hits=new_hits-lost_hits, delta_recall=(new_hits-lost_hits)/len(true_ids))
    for k in (10, 20, 50):
        result['rerank_P%d'%k] = float(np.isin(order[:k], true_ids).mean())
    return result
