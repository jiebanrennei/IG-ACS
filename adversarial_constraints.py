"""Budgeted deletions on projected encoding graphs, not raw typed edges."""
import numpy as np
import torch


def constrained_deletion_weights(scores, edges, n, fraction, node_fraction):
    """Greedy score ordering under edge and endpoint budgets.

    Forward is discrete and may underfill the budget. The backward sigmoid is
    a biased straight-through surrogate, not a derivative of constrained top-k.
    Degree counts refer to the actual sparse encoding graph.
    """
    if not 0 < fraction < 1 or not 0 < node_fraction < 1:
        raise ValueError('Deletion fractions must be in (0, 1)')
    a = edges.detach().cpu().numpy()
    if a.shape != (2, len(scores)) or np.any(a < 0) or np.any(a >= n):
        raise ValueError('Invalid encoding edges')
    u, v = np.minimum(a[0], a[1]), np.maximum(a[0], a[1])
    codes = u.astype(np.int64) * n + v
    if np.any(u == v) or len(np.unique(codes)) != len(codes):
        raise ValueError('Expected unique undirected non-self encoding edges')
    priorities = scores.detach().cpu().numpy()
    if not np.isfinite(priorities).all():
        raise ValueError('Nonfinite edge priority')
    degree = np.bincount(np.concatenate([u, v]), minlength=n)
    caps = np.floor(degree * node_fraction).astype(np.int64)
    deleted = np.zeros(n, dtype=np.int64)
    budget = int(np.floor(len(scores) * fraction))
    selected = []
    # Canonical endpoint tie-break is invariant to input edge order/orientation.
    for index in np.lexsort((codes, -priorities)):
        if len(selected) == budget:
            break
        i, j = u[index], v[index]
        if deleted[i] < caps[i] and deleted[j] < caps[j]:
            selected.append(index)
            deleted[i] += 1
            deleted[j] += 1
    selected = np.asarray(selected, dtype=np.int64)
    hard = torch.zeros_like(scores)
    hard[torch.as_tensor(selected, device=scores.device)] = 1
    eligible = (caps[u] > 0) & (caps[v] > 0)
    if len(selected):
        threshold = scores.detach()[int(selected[-1])]
        soft = torch.sigmoid((scores - threshold) / .1)
        soft = soft * scores.new_tensor(eligible)
    else:
        # No fictitious attack gradients when no legal deletion exists.
        soft = scores * 0
    removed = hard + (soft - soft.detach())
    ratios = np.divide(deleted, degree, out=np.zeros(n, dtype=float), where=degree > 0)
    audit = dict(encoding_edges=len(scores), requested_deletions=budget,
                 actual_deletions=len(selected), budget_shortfall=budget-len(selected),
                 actual_fraction=len(selected)/max(1, len(scores)),
                 node_max_fraction=float(node_fraction),
                 max_node_deleted_fraction=float(ratios.max()) if n else 0.,
                 newly_isolated_nodes=int(np.sum((degree > 0) & (degree == deleted))),
                 nodes_at_cap=int(np.sum((caps > 0) & (deleted == caps))),
                 eligible_edges=int(eligible.sum()))
    return 1-removed, selected, audit


def cross_relation_audit(upper, hidden, n):
    """Overlap of projected node pairs; no claim about raw-edge provenance."""
    codes = []
    for edge in upper:
        a = edge.detach().cpu().numpy()
        codes.append(np.unique(np.minimum(a[0], a[1]).astype(np.int64)*n + np.maximum(a[0], a[1])))
    observed = np.unique(np.concatenate(codes)) if codes else np.empty(0, dtype=np.int64)
    deletions = np.concatenate(hidden) if hidden else np.empty(0, dtype=np.int64)
    unique, counts = np.unique(deletions, return_counts=True)
    surviving = np.unique(np.concatenate([np.setdiff1d(c, d) for c, d in zip(codes, hidden)])) if codes else observed
    union_lost = np.setdiff1d(observed, surviving)
    degree = np.bincount(np.concatenate([observed//n, observed % n]), minlength=n)
    lost_degree = np.bincount(np.concatenate([union_lost//n, union_lost % n]), minlength=n)
    incidence = np.bincount(np.concatenate([deletions//n, deletions % n]), minlength=n)
    affected_relations = np.zeros(n, dtype=np.int64)
    for d in hidden:
        affected_relations[np.unique(np.concatenate([d//n, d % n]))] += 1
    ratios = np.divide(lost_degree, degree, out=np.zeros(n, dtype=float), where=degree > 0)
    return dict(scope='projected encoding node pairs; raw typed edge provenance unavailable',
                relation_edge_deletions=int(len(deletions)), unique_deleted_pairs=int(len(unique)),
                pairs_deleted_in_multiple_relations=int(np.sum(counts > 1)),
                duplicate_deletion_occurrences=int(len(deletions)-len(unique)),
                union_edges=int(len(observed)), union_edges_lost=int(len(union_lost)),
                union_loss_fraction=len(union_lost)/max(1, len(observed)),
                union_newly_isolated_nodes=int(np.sum((degree > 0) & (degree == lost_degree))),
                max_union_node_deleted_fraction=float(ratios.max()) if n else 0.,
                max_deleted_relation_edge_incidence=int(incidence.max()) if n else 0,
                nodes_affected_in_multiple_relations=int(np.sum(affected_relations > 1)))
