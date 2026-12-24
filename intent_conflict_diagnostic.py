"""Frozen, label-free query/structure evidence. IDBR-inspired, not IDBR reproduction.

Roles are fitted separately per relation. No role index is compared across
relations. A query's existing MLP intent selects role prototypes; D @ g is
semantic support and rownorm(A D) @ g is observed-neighborhood support.
Neither a low support nor their difference is an attack label.
"""
import numpy as np
from scipy.stats import rankdata


def normalize_rows(x):
    x = np.asarray(x, dtype=np.float64)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def percentile(x):
    x = np.asarray(x, dtype=np.float64)
    if not np.isfinite(x).all() or x.ndim != 1:
        raise ValueError('Expected finite score vector')
    return (rankdata(x, method='average') - 1) / max(len(x) - 1, 1)


def propagate(d, matrices):
    """Isolates have zero observed support, with validity tracked separately."""
    d = np.asarray(d, dtype=np.float64)
    if d.ndim != 3 or len(d) != len(matrices) or not np.isfinite(d).all():
        raise ValueError('Expected R x N x K assignments')
    if (d < 0).any() or not np.allclose(d.sum(-1), 1):
        raise ValueError('Assignments must be probability distributions')
    ps, ds = [], []
    for a, dr in zip(matrices, d):
        if a.shape != (d.shape[1], d.shape[1]) or (a.data < 0).any():
            raise ValueError('Invalid observed adjacency')
        deg = np.asarray(a.sum(1)).ravel()
        ps.append((a @ dr) / np.maximum(deg[:, None], 1))
        ds.append(deg)
    return np.stack(ps), np.stack(ds)


def fit_roles(relation_embeddings, clusters=16, pca_dim=32, seed=314159):
    from sklearn.decomposition import PCA
    from sklearn.mixture import GaussianMixture
    from threadpoolctl import threadpool_limits
    ds, diagnostics = [], []
    with threadpool_limits(limits=1):
        for r, z in enumerate(relation_embeddings):
            z = normalize_rows(z)
            if not 2 <= clusters < len(z):
                raise ValueError('clusters must be in [2, nodes)')
            dim = min(pca_dim, z.shape[1], len(z)-1)
            reduced = PCA(n_components=dim, svd_solver='randomized',
                          random_state=seed+r).fit_transform(z)
            gmm = GaussianMixture(n_components=clusters, covariance_type='diag',
                reg_covar=1e-5, max_iter=200, n_init=1, random_state=seed+r)
            d = gmm.fit(reduced).predict_proba(reduced)
            if not gmm.converged_:
                raise RuntimeError('Role GMM did not converge for relation %d' % r)
            usage = d.mean(0)
            diagnostics.append(dict(effective_roles=float(np.exp(
                -np.sum(usage*np.log(np.maximum(usage, 1e-12))))),
                iterations=int(gmm.n_iter_), mean_assignment=usage.tolist()))
            ds.append(d)
    return np.stack(ds), diagnostics


class QueryConflictEvidence:
    def __init__(self, assignments, matrices, node_intents, temperature=.2, support=5.):
        self.d = np.asarray(assignments, dtype=np.float64)
        self.p, self.degree = propagate(self.d, matrices)
        self.intents = normalize_rows(node_intents)
        if self.intents.ndim != 2 or len(self.intents) != self.d.shape[1]:
            raise ValueError('Intents and nodes must align')
        if not np.isfinite(self.intents).all() or temperature <= 0 or support <= 0:
            raise ValueError('Invalid intent evidence configuration')
        self.temperature, self.support = float(temperature), float(support)
        self.prototype_sum = np.einsum('rnk,ni->rki', self.d, self.intents)
        self.mass = self.d.sum(1)

    def score(self, query, intent_query=None):
        q = int(query)
        iq = q if intent_query is None else int(intent_query)
        if not (0 <= q < len(self.intents) and 0 <= iq < len(self.intents)):
            raise ValueError('Query outside node range')
        # Leave both anchors out of role prototypes (including mismatch control).
        excluded = np.unique([q, iq])
        sums = self.prototype_sum - np.einsum(
            'rnk,ni->rki', self.d[:, excluded], self.intents[excluded])
        mass = self.mass - self.d[:, excluded].sum(1)
        prototype = normalize_rows(sums)
        logits = np.einsum('rki,i->rk', prototype, self.intents[iq]) / self.temperature
        logits[mass <= 1e-10] = -np.inf
        if not np.isfinite(logits).any(axis=1).all():
            raise ValueError('No supported role after excluding query')
        g = np.exp(logits - logits.max(1, keepdims=True))
        g /= g.sum(1, keepdims=True)
        semantic = np.einsum('rnk,rk->rn', self.d, g)
        observed = np.einsum('rnk,rk->rn', self.p, g)
        confidence = self.degree / (self.degree + self.support)
        # An isolate is unknown, never automatic evidence of a removed edge.
        recovery = np.maximum(semantic-observed, 0) * confidence
        camouflage = np.maximum(observed-semantic, 0) * confidence
        return dict(semantic=semantic, observed=observed, recovery=recovery,
                    camouflage=camouflage, preference=g, confidence=confidence)


def combine_evidence(evidence, alpha, swap=False):
    """Swap scalar relation evidence, never independent GMM coordinates."""
    alpha = np.asarray(alpha, dtype=np.float64)
    if alpha.shape != evidence['semantic'].shape or not np.allclose(alpha.sum(0), 1):
        raise ValueError('Expected normalized R x N relation attention')
    keys = ('semantic', 'observed', 'recovery', 'camouflage')
    result = {key: np.sum(alpha * (evidence[key][::-1] if swap else evidence[key]), axis=0)
              for key in keys}
    result['relation_spread'] = np.ptp(evidence['semantic'], axis=0)
    return result


def probe_scores(base, evidence, query, weight=.1):
    """Fixed diagnostic rank blends, not changes to the production search."""
    if not 0 <= weight <= 1:
        raise ValueError('Probe weight must be in [0,1]')
    mask = np.arange(len(base)) != query
    b = percentile(np.asarray(base)[mask])
    result = {}
    for key in ('semantic', 'observed', 'recovery'):
        scores = np.full(len(base), -np.inf)
        scores[mask] = (1-weight)*b + weight*percentile(evidence[key][mask])
        result[key] = scores
    return result


def ranking_metrics(scores, labels, query, subset=None):
    """Labels enter only here, after all scores have been constructed."""
    from sklearn.metrics import average_precision_score
    y = np.asarray(labels)
    if y[query] < 0:
        raise ValueError('Query label unavailable for evaluation')
    ids = np.arange(len(y)) if subset is None else np.asarray(subset)
    ids = ids[(ids != query) & (y[ids] >= 0)]
    truth = y[ids] == y[query]
    if not len(ids) or not truth.any():
        return {}
    order = np.lexsort((ids, -np.asarray(scores)[ids]))
    out = {'AP': float(average_precision_score(truth, np.asarray(scores)[ids]))}
    for k in (10, 20, 50):
        out['P%d' % k] = float(truth[order[:k]].mean())
    return out
