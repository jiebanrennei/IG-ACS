"""Evaluation-only metrics. No dependency from training or candidate generation."""
import numpy as np
from sklearn.metrics import average_precision_score


def canonical_codes(pairs, n):
    pairs = np.asarray(pairs, dtype=np.int64)
    if pairs.size == 0:
        return np.empty(0, dtype=np.int64)
    if pairs.ndim != 2 or pairs.shape[1] != 2:
        raise ValueError('Expected node pairs of shape (m, 2)')
    if np.any(pairs < 0) or np.any(pairs >= n) or np.any(pairs[:, 0] == pairs[:, 1]):
        raise ValueError('Invalid non-self target-node pairs')
    return np.unique(np.min(pairs, axis=1) * n + np.max(pairs, axis=1))


def edge_recovery_metrics(candidates, weights, missing, budgets=(100, 500, 1000)):
    """Fractions, not percentages. Missing = deleted *projected* edges.

    AP is conditional on this candidate pool. Recall uses ALL missing relation
    edges, not only covered positives. Top-B is a diagnostic of soft weights,
    not a hard edge-selection policy used during inference.
    """
    codes = np.asarray(candidates, dtype=np.int64)
    w = np.asarray(weights, dtype=np.float64)
    missing = np.unique(np.asarray(missing, dtype=np.int64))
    if codes.ndim != 1 or w.shape != codes.shape or len(np.unique(codes)) != len(codes):
        raise ValueError('Expected unique candidates and aligned weights')
    if not np.isfinite(w).all() or (w < 0).any():
        raise ValueError('Weights must be finite and nonnegative')
    if any(int(b) != b or b < 1 for b in budgets):
        raise ValueError('Budgets must be positive integers')
    truth = np.isin(codes, missing)
    positives = int(truth.sum()); count = len(codes); total = len(missing)
    prevalence = positives / count if count else None
    mass = float(w.sum()); hit_mass = float(w[truth].sum())
    precision_mass = hit_mass / mass if mass > 0 else None
    # Tied scores receive normal threshold-group AP, not node-ID ranking AP.
    ap = float(average_precision_score(truth, w)) if positives else None
    result = dict(missing_edges=total, candidate_edges=count, covered_missing_edges=positives,
        candidate_recall=positives / total if total else None,
        candidate_precision=prevalence, candidate_AP=ap,
        candidate_AP_lift=ap / prevalence if positives else None,
        added_weight_mass=mass, recovered_weight_mass=hit_mass,
        weight_precision=precision_mass,
        weight_precision_lift=precision_mass / prevalence if positives and mass > 0 else None,
        weight_recall=hit_mass / total if total else None,
        distinct_weight_values=int(len(np.unique(w))), top_budget=[])
    order = np.lexsort((codes, -w))
    for budget in budgets:
        k = min(int(budget), count); hits = int(truth[order[:k]].sum())
        result['top_budget'].append(dict(requested=int(budget), actual=k, hits=hits,
            precision=hits / k if k else None, recall=hits / total if total else None,
            conditional_recall=hits / positives if positives else None,
            random_expected_hits=k * prevalence if count else None,
            precision_lift=(hits / k) / prevalence if k and positives else None))
    return result


def community_metrics(nodes, truth):
    nodes, truth = set(nodes), set(truth)
    hits = len(nodes & truth)
    p = hits / max(len(nodes), 1); r = hits / max(len(truth), 1)
    return dict(P=100 * p, R=100 * r, F1=200 * p * r / max(p + r, 1e-30),
        size_excluding_query=len(nodes), true_positive=hits,
        false_positive=len(nodes - truth), false_negative=len(truth - nodes))


def distribution_stats(query, prior):
    p, q = np.asarray(query, dtype=float), np.asarray(prior, dtype=float)
    if p.shape != q.shape or p.ndim != 1 or (p < 0).any() or (q < 0).any():
        raise ValueError('Invalid distributions')
    if not np.isclose(p.sum(), 1, atol=1e-5) or not np.isclose(q.sum(), 1, atol=1e-5):
        raise ValueError('Distributions must sum to one')
    p = np.maximum(p, 1e-12); q = np.maximum(q, 1e-12); m = .5 * (p + q)
    entropy = float(-np.sum(p * np.log(p)))
    return dict(entropy=entropy, normalized_entropy=entropy / np.log(len(p)),
        effective_prototypes=float(np.exp(entropy)),
        prior_JS=float(.5 * np.sum(p * np.log(p / m) + q * np.log(q / m))),
        dominant_prototype=int(p.argmax()), dominant_probability=float(p.max()))
