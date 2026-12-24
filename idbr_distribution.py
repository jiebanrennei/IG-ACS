"""Fixed observed-neighborhood distributions inspired by IDBR (not a reproduction).
No labels, deletion truth, reconstructed edges, or query-list targets are inputs.
Kept outside nn.Module state_dict to preserve old checkpoint compatibility.
"""
import hashlib
import json
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F


DEFAULTS = dict(idbr_fusion=False, idbr_clusters=16, idbr_pca_dim=32,
                idbr_warmup=40, idbr_ramp=20, idbr_strength=0.5,
                idbr_support=5.0)


def validate_config(saved, current):
    if current.get('idbr_semantic_loss',False):
        for key,default in (('idbr_semantic_loss',False),('idbr_semantic_weight',.1),
                            ('idbr_semantic_pairs',256),('idbr_semantic_candidates',128),
                            ('idbr_semantic_temperature',.2)):
            if saved.get(key,default)!=current.get(key,default):
                raise ValueError('Checkpoint IDBR semantic-loss configuration mismatch: '+key)
    for key, default in (('semantic_mode','off'), ('semantic_strength',.1), ('semantic_rho',.5)):
        if (key == 'semantic_mode' or current.get('semantic_mode','off') != 'off') and saved.get(key,default) != current.get(key,default):
            raise ValueError('Checkpoint semantic configuration mismatch: ' + key)
    keys = DEFAULTS if (current.get('idbr_fusion', False)
        or current.get('semantic_mode','off') != 'off'
        or current.get('idbr_semantic_loss',False)) else ['idbr_fusion']
    for key in keys:
        if saved.get(key, DEFAULTS[key]) != current.get(key, DEFAULTS[key]):
            raise ValueError('Checkpoint IDBR configuration mismatch: ' + key)


def observed_matrices(edges, n):
    matrices = []
    for edge in edges:
        ei = edge.detach().cpu().numpy()
        if ei.ndim != 2 or ei.shape[0] != 2 or (ei.size and (ei.min() < 0 or ei.max() >= n)):
            raise ValueError('Invalid IDBR observed edge indices')
        ei = ei[:, ei[0] != ei[1]]
        a = sp.csr_matrix((np.ones(ei.shape[1], dtype=np.float32), (ei[0], ei[1])), shape=(n, n))
        a.eliminate_zeros()
        a.data[:] = 1  # binary observed support, duplicates do not inflate evidence
        a.sort_indices()
        matrices.append(a)
    return matrices


def graph_identity(x, matrices, names):
    digest = hashlib.sha256()
    digest.update(json.dumps(list(names)).encode())
    array = x.detach().cpu().contiguous().numpy()
    digest.update(str((array.shape, array.dtype)).encode())
    digest.update(array.tobytes())
    for a in matrices:
        digest.update(str(a.shape).encode())
        for b in (a.indptr, a.indices, a.data):
            digest.update(b.tobytes())
    return digest.hexdigest()


def parameter_identity(*modules):
    digest = hashlib.sha256()
    for module in modules:
        for name, value in module.state_dict().items():
            digest.update(name.encode())
            digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def neighborhood_distributions(assignments, matrices):
    d = np.asarray(assignments, dtype=np.float32)
    if d.ndim != 2 or not np.isfinite(d).all() or (d < 0).any() or not np.allclose(d.sum(1), 1, atol=1e-5):
        raise ValueError('Invalid IDBR soft assignments')
    distributions, degrees = [], []
    for a in matrices:
        degree = np.asarray(a.sum(1)).ravel()
        p = np.asarray(a @ d) / np.maximum(degree[:, None], 1)
        p[degree == 0] = d[degree == 0]
        p /= np.maximum(p.sum(1, keepdims=True), 1e-12)
        distributions.append(p)
        degrees.append(degree)
    return torch.from_numpy(np.stack(distributions)), torch.from_numpy(np.stack(degrees))


class FixedIntentDistribution:
    def __init__(self, assignments, distributions, degrees, metadata):
        self.assignments = assignments.detach()
        self.distributions = distributions.detach()
        self.degrees = degrees.detach()
        self.metadata = metadata
        self._query = None
        self._bias = None

    def query_bias(self, query, device, dtype, support):
        if not 0 <= int(query) < self.distributions.shape[1]:
            raise ValueError('IDBR query outside node index range')
        key = (int(query), str(device), dtype, float(support))
        if key != self._query:
            p = self.distributions.to(device=device, dtype=dtype)
            degree = self.degrees.to(device=device, dtype=dtype)
            root = p.clamp_min(0).sqrt()
            matches = (root * root[:, int(query):int(query)+1]).sum(-1).clamp(0, 1)
            centered = matches - matches.mean(1, keepdim=True)
            evidence = degree / (degree + support)
            confidence = (evidence * evidence[:, int(query):int(query)+1]).sqrt()
            self._bias = (centered * confidence).detach()
            self._query = key
        return self._bias

    def export(self):
        return dict(assignments=self.assignments.cpu(), distributions=self.distributions.cpu(),
                    degrees=self.degrees.cpu(), metadata=self.metadata)

    @classmethod
    def restore(cls, state, identity):
        if state['metadata']['graph_identity'] != identity:
            raise ValueError('IDBR cache graph/features/relation order mismatch')
        d, p, degree = state['assignments'], state['distributions'], state['degrees']
        if (p.ndim != 3 or d.shape != p.shape[1:] or degree.shape != p.shape[:2]
                or not all(torch.isfinite(t).all() for t in (d, p, degree))
                or any((t < 0).any() for t in (d, p, degree))
                or not torch.allclose(p.sum(-1), torch.ones_like(degree), atol=1e-5)
                or not torch.allclose(d.sum(-1), torch.ones_like(d[:, 0]), atol=1e-5)):
            raise ValueError('Invalid saved IDBR cache')
        return cls(d, p, degree, state['metadata'])

    def diagnostics(self):
        p = self.distributions
        usage = self.assignments.mean(0).clamp_min(1e-12)
        return dict(**self.metadata, effective_clusters=float((-(usage * usage.log()).sum()).exp()),
                    relation_variance=p.var(1, unbiased=False).mean(-1).tolist(),
                    zero_degree=(self.degrees == 0).sum(-1).tolist())


@torch.no_grad()
def build_cache(encoder, generator, x, edges, weights, names, clusters, pca_dim, seed, epoch):
    from sklearn.decomposition import PCA
    from sklearn.mixture import GaussianMixture
    from threadpoolctl import threadpool_limits
    if not 2 <= clusters < len(x):
        raise ValueError('IDBR clusters must be >=2 and smaller than node count')
    modes = [(module, module.training) for root in (encoder, generator) for module in root.modules()]
    query = encoder.distribution_query
    numpy_state = np.random.get_state()
    try:
        # Preserve all torch streams even if a future encoder uses stochastic operations in eval.
        with torch.random.fork_rng():
            encoder.eval()
            generator.eval()
            encoder.set_distribution_query(None)
            intent = generator(x.mean(0))
            zs, _, _ = encoder.encode_per_relation(x, edges, weights, intent)
            features = torch.cat([F.normalize(z, dim=-1) for z in zs], dim=-1).cpu().numpy()
            if not np.isfinite(features).all():
                raise ValueError('Nonfinite IDBR reference embeddings')
            reference_identity = parameter_identity(encoder, generator)
            with threadpool_limits(limits=1):
                dimension = min(pca_dim, features.shape[1], len(features)-1)
                reduced = PCA(n_components=dimension, svd_solver='randomized',
                              random_state=int(seed)).fit_transform(features)
                gmm = GaussianMixture(n_components=clusters, covariance_type='diag',
                    reg_covar=1e-5, max_iter=200, n_init=1, random_state=int(seed))
                assignments = gmm.fit(reduced).predict_proba(reduced).astype(np.float32)
            if not gmm.converged_:
                raise RuntimeError('IDBR GMM did not converge; cache was not installed')
            matrices = observed_matrices(edges, len(x))
            distributions, degrees = neighborhood_distributions(assignments, matrices)
            metadata = dict(version=1, epoch=int(epoch), seed=int(seed), clusters=int(clusters),
                pca_dim=int(dimension), relations=list(names), gmm_iterations=int(gmm.n_iter_),
                graph_identity=graph_identity(x, matrices, names), reference_identity=reference_identity)
            return FixedIntentDistribution(torch.from_numpy(assignments), distributions, degrees, metadata)
    finally:
        np.random.set_state(numpy_state)
        encoder.set_distribution_query(query)
        for module, training in modes:
            module.training = training
