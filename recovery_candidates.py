"""Label-free candidate prototypes for masked encoding-graph diagnostics.

Only the visible graph enters this module. Hidden edge IDs are evaluator-only.
Historical training defaults remain attribute-only.
"""
import numpy as np
import scipy.sparse as sp
import hashlib
from collections import OrderedDict
from time import perf_counter


def visible_adjacency(codes, n):
    codes = np.asarray(codes, dtype=np.int64)
    u, v = codes // n, codes % n
    graph = sp.csr_matrix((np.ones(len(codes), dtype=np.float32), (u, v)), shape=(n, n))
    graph = graph.maximum(graph.T)
    graph.setdiag(0)
    graph.eliminate_zeros()
    return graph


def evidence_candidates(x, visible_codes, budget, k=5, block_size=64, structural_codes=None):
    """Return equal-size attribute-only and attribute/structure candidate sets.

    Structure evidence is cosine similarity of binary visible neighborhoods.
    Per-node top-2k nonedges from each source are ranked independently; reciprocal
    ranks 1/(k+rank) are averaged with equal source weights. An absent source
    contributes zero, including isolated nodes. Symmetric pairs use the maximum
    endpoint score. Global truncation enforces the requested exact pair budget.
    All ties use node IDs; ties and degree skew must be inspected in the audit.
    """
    x = np.asarray(x, dtype=np.float32)
    n = len(x)
    if x.ndim != 2 or not np.isfinite(x).all() or not 1 <= k < n or block_size < 1:
        raise ValueError('Invalid features, k or block size')
    if budget < 0 or int(budget) != budget:
        raise ValueError('Budget must be a nonnegative integer')
    visible = visible_adjacency(visible_codes, n)
    if structural_codes is not None:
        if len(np.setdiff1d(structural_codes, visible_codes)):
            raise ValueError('Structure evidence must be a subset of the visible graph')
        structure = visible_adjacency(structural_codes, n)
    else:
        structure = visible
    x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    degree = np.asarray(structure.sum(1)).ravel()
    neighbors = sp.diags(1 / np.sqrt(np.maximum(degree, 1))) @ structure
    attr_pool, mixed_pool = {}, {}
    tied_rows = 0
    width = min(2*k, n-1)
    for start in range(0, n, block_size):
        similarity = x[start:start+block_size] @ x.T
        structural = (neighbors[start:start+block_size] @ neighbors.T).tocsr()
        for offset, row in enumerate(similarity):
            u = start + offset
            forbidden = visible.indices[visible.indptr[u]:visible.indptr[u+1]]
            row[forbidden] = -np.inf
            row[u] = -np.inf
            order = np.lexsort((np.arange(n), -row))
            ids = order[np.isfinite(row[order])][:width]
            if len(ids) > 1 and row[ids[0]] == row[ids[-1]]:
                tied_rows += 1
            ar = {int(v): 1.0/(k+rank) for rank, v in enumerate(ids, 1)}
            srow = structural.getrow(offset)
            keep = (srow.indices != u) & ~np.isin(srow.indices, forbidden) & (srow.data > 0)
            si, sv = srow.indices[keep], srow.data[keep]
            si = si[np.lexsort((si, -sv))[:width]]
            sr = {int(v): 1.0/(k+rank) for rank, v in enumerate(si, 1)}
            for v, value in ar.items():
                code = min(u, v)*n + max(u, v)
                attr_pool[code] = max(attr_pool.get(code, 0.), value)
            for v in ar.keys() | sr.keys():
                code = min(u, v)*n + max(u, v)
                value = .5*(ar.get(v, 0.) + sr.get(v, 0.))
                mixed_pool[code] = max(mixed_pool.get(code, 0.), value)
    def select(pool):
        if len(pool) < budget:
            raise ValueError('Candidate pool smaller than matched budget; do not silently resize')
        codes = np.asarray(sorted(pool), dtype=np.int64)
        scores = np.asarray([pool[int(c)] for c in codes])
        return np.sort(codes[np.lexsort((codes, -scores))[:int(budget)]])
    return {'attribute_nonedge': select(attr_pool), 'attribute_structure': select(mixed_pool)}, {
        'attribute_pool_size': len(attr_pool), 'mixed_pool_size': len(mixed_pool),
        'attribute_top_scores_all_tied_rows': tied_rows,
        'visible_isolated_nodes': int((np.asarray(visible.sum(1)).ravel() == 0).sum()),
        'structure_isolated_nodes': int((degree == 0).sum()),
        'structure': 'visible encoding neighborhoods' if structural_codes is not None else 'visible full neighborhoods',
    }


def array_digest(array):
    a = np.ascontiguousarray(array)
    h = hashlib.sha256()
    h.update(str((a.shape, a.dtype.str)).encode())
    h.update(a.tobytes())
    return h.hexdigest()


class VisibleCandidateCache:
    """Bounded CPU cache of deterministic candidates, never trainable outputs.

    Hash all generator inputs, including features and the visible sparse graph.
    A new mask cannot hit an old entry unless it gives identical visible inputs.
    Only candidate arrays/diagnostics are retained, not dense similarity matrices.
    """
    def __init__(self, capacity=8):
        if capacity < 1:
            raise ValueError('Cache capacity must be positive')
        self.capacity = capacity
        self.entries = OrderedDict()
        self.hits = self.misses = 0

    def get(self, x, visible, structural, budget, k):
        started = perf_counter()
        key = (array_digest(x), array_digest(visible), array_digest(structural), int(budget), int(k))
        hit = key in self.entries
        if hit:
            self.hits += 1
            codes, diagnostics = self.entries.pop(key)
        else:
            self.misses += 1
            pools, diagnostics = evidence_candidates(x, visible, budget, k=k, structural_codes=structural)
            codes = pools['attribute_structure']
            codes.setflags(write=False)
        self.entries[key] = (codes, diagnostics)
        while len(self.entries) > self.capacity:
            self.entries.popitem(last=False)
        return codes, dict(diagnostics, cache_hit=hit, seconds=perf_counter()-started,
                           visible_sha256=key[1], encoding_sha256=key[2], feature_sha256=key[0])
