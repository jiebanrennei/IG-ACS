"""Load the existing meta-path-only masking protocol without changing CLUHCS views."""
import hashlib
import json
import pickle
from pathlib import Path

import dgl
import numpy as np
import scipy.sparse as sp
import torch

ROOT = Path(__file__).resolve().parents[3]
CONFIG = {
    'ACM': dict(base='acm', features=['p_feat.npz', 'a_feat.npz', None],
                paths=['pap.npz', 'psp.npz'], lr=.0007, patience=30, u=.4, hops=4, wd=0.),
    'DBLP': dict(base='dblp', features=['a_feat.npz', 'p_feat.npz', 't_feat.npz', None],
                 paths=['apa.npz', 'apcpa.npz', 'aptpa.npz'], lr=.0006, patience=35, u=.1, hops=2, wd=0.),
    'IMDB': dict(base='imdb_new', features=['m_feat.npz', None, None],
                 paths=['mam.npz', 'mdm.npz'], lr=.0001, patience=15, u=.8, hops=2, wd=.001),
}


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read_matrix(path):
    # The original DBLP t_feat.npz is actually an npy file.
    try:
        matrix = sp.load_npz(path)
    except (TypeError, ValueError, AttributeError):
        array = np.load(path, allow_pickle=False)
        if not isinstance(array, np.ndarray):
            array.close()
            raise ValueError(f'Unsupported feature format: {path}')
        matrix = sp.csr_matrix(array)
    matrix = matrix.astype(np.float32).tocsr()
    if not np.isfinite(matrix.data).all():
        raise ValueError(f'Nonfinite values: {path}')
    return matrix


def integer_labels(path):
    labels = np.load(path, allow_pickle=False)
    if labels.ndim != 1 or not np.issubdtype(labels.dtype, np.number):
        raise ValueError(f'Expected one dimensional numeric labels: {path}')
    if (not np.isfinite(labels).all() or not np.equal(labels, np.floor(labels)).all()
            or np.any(labels < -(2 ** 63)) or np.any(labels >= 2 ** 63)):
        raise ValueError(f'Expected finite int64 label values: {path}')
    labels = labels.astype(np.int64)
    if not np.any(labels >= 0):
        raise ValueError('No labeled target nodes')
    return labels


def generate_queries(labels, count=150, seed=42):
    if count < 1:
        raise ValueError('num_queries must be positive')
    rng = np.random.RandomState(seed)
    classes = np.unique(labels[labels >= 0])
    members = {label: np.flatnonzero(labels == label) for label in classes}
    return np.array([int(rng.choice(members[rng.choice(classes)])) for _ in range(count)], dtype=np.int64)


def load_inputs(dataset, mask, masked_dir=None, base_dir=None):
    cfg = CONFIG[dataset]
    source = Path(masked_dir).resolve() if masked_dir else ROOT / 'data' / (dataset + '_masked') / mask
    base = Path(base_dir).resolve() if base_dir else ROOT / 'datasets' / cfg['base']
    labels = integer_labels(source / 'labels.npy')
    if not np.array_equal(labels, integer_labels(base / 'labels.npy')):
        raise ValueError(f'Target labels do not match base data: {base}')
    node_types = np.load(base / 'node_types.npy', allow_pickle=False)
    types, counts = np.unique(node_types, return_counts=True)
    if not np.array_equal(types, np.arange(len(cfg['features']))):
        raise ValueError('Unexpected node types')
    if not np.array_equal(node_types, np.repeat(types, counts)) or counts[0] != len(labels):
        raise ValueError('Node types must be contiguous with target nodes first')
    tracked = [source / 'labels.npy', base / 'labels.npy', base / 'node_types.npy']
    features = []
    for i, filename in enumerate(cfg['features']):
        if filename is None:
            features.append(None)  # Original CLUHCS uses identity features for these types.
            continue
        base_feature = read_matrix(base / filename)
        path = source / filename if (source / filename).exists() else base / filename
        if i == 0 and not (source / filename).is_file():
            raise FileNotFoundError(source / filename)
        feature = read_matrix(path)
        if feature.shape[0] != counts[i] or feature.shape != base_feature.shape or (feature != base_feature).nnz:
            raise ValueError(f'Features/node ordering do not match base data: {path}')
        # Native load_dblp leaves term features unnormalized.
        if filename != 't_feat.npz':
            sums = np.asarray(feature.sum(axis=1)).ravel()
            inverse = np.divide(1., sums, out=np.zeros_like(sums), where=sums != 0)
            feature = sp.diags(inverse).dot(feature).tocsr()
        features.append(feature)
        tracked.extend([path, base / filename])
    adjs, original_diagonals = [], []
    search_adj = sp.csr_matrix((len(labels), len(labels)), dtype=np.uint8)
    for filename in cfg['paths']:
        adj = read_matrix(source / filename)
        if adj.shape != (len(labels), len(labels)) or np.any(adj.data < 0) or (adj != adj.T).nnz:
            raise ValueError(f'Expected nonnegative symmetric target meta path: {filename}')
        original = read_matrix(base / filename)
        if original.shape != adj.shape:
            raise ValueError(f'Base meta-path shape mismatch: {filename}')
        adjs.append(adj)
        original_diagonals.append(original.diagonal())
        search_adj = search_adj.maximum((adj > 0).astype(np.uint8))
        tracked.extend([source / filename, base / filename])
    search_adj.setdiag(0)
    search_adj.eliminate_zeros()
    adj = read_matrix(base / 'adj.npz')
    if adj.shape != (len(node_types), len(node_types)):
        raise ValueError('Full graph and node type count mismatch')
    adj = (adj.maximum(adj.T) > 0).astype(np.uint8).tocsr()
    adj.setdiag(1)
    with (base / 'edge2type.pickle').open('rb') as stream:
        mapping = pickle.load(stream)
    coo = adj.tocoo()
    try:
        raw_etypes = np.array([mapping[(int(u), int(v))] for u, v in zip(coo.row, coo.col)])
    except KeyError as error:
        raise ValueError(f'Full graph edge missing type mapping: {error}') from error
    _, etypes = np.unique(raw_etypes, return_inverse=True)
    deleted = np.load(source / 'edges_deleted.npy', allow_pickle=False)
    if deleted.size == 0:
        deleted = np.empty((0, 2), dtype=np.int64)
    if (deleted.ndim != 2 or deleted.shape[1] != 2 or not np.isfinite(deleted).all()
            or not np.equal(deleted, np.floor(deleted)).all()
            or np.any(deleted < 0) or np.any(deleted >= len(labels))):
        raise ValueError('Invalid deleted edge endpoints')
    tracked += [base / 'adj.npz', base / 'edge2type.pickle', source / 'edges_deleted.npy']
    for name in ['edges_added.npy', 'mask_info.json']:
        if (source / name).exists():
            tracked.append(source / name)
    manifest = dict(dataset=dataset, mask=mask, source=str(source), base=str(base),
                    protocol='meta-path-only masking; original full heterogeneous relation view retained',
                    target_nodes=len(labels), type_counts=counts.tolist(),
                    relation_edges=int(adj.nnz), search_edges=int(search_adj.nnz // 2),
                    meta_paths=cfg['paths'], meta_path_nnz=[int(a.nnz) for a in adjs],
                    pathsim_zero_diagonal='positive original self-count when available; otherwise unit fallback, only for similarity denominator',
                    source_sha256={str(p.resolve()): file_hash(p) for p in sorted(set(tracked))})
    return dict(labels=labels, features=features, counts=counts, adjs=adjs,
                original_diagonals=original_diagonals, search_adj=search_adj,
                relation_adj=adj, etypes=etypes, deleted=deleted.astype(np.int64), manifest=manifest)


def safe_pathsim(adjs, original_diagonals, threshold):
    # Same PathSim and mean across paths as the original implementation.
    # Masked matrices can lack self-counts; use base self-counts only in the denominator.
    combined = sp.csr_matrix(adjs[0].shape, dtype=np.float64)
    repairs = []
    for adj, original_diag in zip(adjs, original_diagonals):
        diagonal = adj.diagonal().astype(np.float64)
        missing = diagonal <= 0
        fallback = np.where(original_diag > 0, original_diag, 1.)
        diagonal[missing] = fallback[missing]
        coo = adj.tocoo()
        values = 2. * coo.data.astype(np.float64) / (diagonal[coo.row] + diagonal[coo.col])
        combined = combined + sp.csr_matrix((values, (coo.row, coo.col)), shape=adj.shape)
        repairs.append(int(missing.sum()))
    combined /= len(adjs)
    combined.data = (combined.data >= threshold).astype(np.int32)
    combined.setdiag(0)
    combined.eliminate_zeros()
    return combined.tocoo(), repairs


def normalized_adj(adj, device):
    # Original CLUHCS normalization, without its implicit default-GPU selection.
    degree = np.asarray(adj.sum(1)).ravel()
    inv = np.zeros_like(degree)
    np.power(degree, -.5, out=inv, where=degree > 0)
    norm = sp.diags(inv).dot(adj).dot(sp.diags(inv))
    return torch.from_numpy(norm.toarray().astype(np.float32)).to(device)


def model_inputs(data, device):
    features = [torch.eye(int(data['counts'][i]), device=device) if feature is None else
                torch.from_numpy(feature.toarray().astype(np.float32)).to(device)
                for i, feature in enumerate(data['features'])]
    coo = data['relation_adj'].tocoo()
    graph = dgl.graph((coo.row.astype(np.int64), coo.col.astype(np.int64)), num_nodes=coo.shape[0]).to(device)
    etypes = torch.as_tensor(data['etypes'], dtype=torch.long, device=device)
    return features, graph, etypes, [normalized_adj(a, device) for a in data['adjs']]
