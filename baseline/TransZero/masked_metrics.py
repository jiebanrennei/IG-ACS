"""EDA-GCL community_search.py compatible metrics (MDR is an endpoint proxy)."""
import numpy as np


def evaluate_masked(predictions, truths, deleted_edges):
    pred = np.asarray(predictions, dtype=bool)
    true = np.asarray(truths, dtype=bool)
    if pred.ndim != 2 or pred.shape != true.shape or pred.shape[0] == 0:
        raise ValueError('Predictions and truths must have identical nonempty [queries, nodes] shapes')
    edges = np.asarray(deleted_edges)
    if edges.size == 0:
        edges = np.empty((0, 2), dtype=np.int64)
    if edges.ndim != 2 or edges.shape[1] != 2:
        raise ValueError('edges_deleted.npy must have shape [edges, 2]')
    if not np.issubdtype(edges.dtype, np.number) or not np.isfinite(edges).all():
        raise ValueError('Deleted edge indices must be finite numbers')
    if not np.equal(edges, np.floor(edges)).all() or np.any(edges < 0) or np.any(edges >= pred.shape[1]):
        raise ValueError('Deleted edge indices must be integers within the node range')
    edges = edges.astype(np.int64)
    # Match EDA exactly: unique ordered pairs in numerator, original row count in denominator.
    unique_edges = np.unique(edges, axis=0)
    masked_nodes = np.zeros(pred.shape[1], dtype=bool)
    masked_nodes[edges.ravel()] = True
    rows = []
    for p, t in zip(pred, true):
        hits = int(np.count_nonzero(p & t))
        psize, tsize = int(p.sum()), int(t.sum())
        precision = hits / psize if psize else 0.0
        recall = hits / tsize if tsize else 0.0
        f1 = 2 * hits / (psize + tsize) if psize + tsize else 0.0
        union = int(np.count_nonzero(p | t))
        jaccard = hits / union if union else 0.0
        hidden = t & masked_nodes
        arr = float(np.count_nonzero(p & hidden) / hidden.sum()) if hidden.any() else 0.0
        mdr = float(np.count_nonzero(p[unique_edges[:, 0]] & p[unique_edges[:, 1]]) / len(edges)) if len(edges) else 0.0
        # EDA's implementation returns all three masking metrics as zero when no edges were deleted.
        acs = 0.4 * f1 + 0.4 * arr if len(edges) else 0.0
        rows.append(dict(Precision=precision, Recall=recall, F1=f1, Jaccard=jaccard,
                         ARR=arr, MDR=mdr, ACS=acs))
    summary = {key: {'mean': float(np.mean([r[key] for r in rows])),
                     'std': float(np.std([r[key] for r in rows]))} for key in rows[0]}
    return rows, summary
