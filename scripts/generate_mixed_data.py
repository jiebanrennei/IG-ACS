"""Generate versioned random 5% deletion + 5% insertion on primary metapaths.
Run from the project: python scripts/generate_mixed_data.py
Labels are copied for evaluation, never used to choose perturbations.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
DATASETS = {
    'ACM': ('acm', 'pap', ('pap', 'psp'), 'p_feat.npz'),
    'DBLP': ('dblp', 'apa', ('apa', 'apcpa', 'aptpa'), 'a_feat.npz'),
    'IMDB': ('imdb_new', 'mam', ('mam', 'mdm'), 'm_feat.npz'),
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def binary_graph(matrix):
    if matrix.shape[0] != matrix.shape[1]:
        raise ValueError('Expected square metapath adjacency')
    if not np.isfinite(matrix.data).all() or (matrix.data < 0).any():
        raise ValueError('Invalid adjacency values')
    matrix = (matrix > 0).astype(np.uint8).tocsr()
    matrix = matrix.maximum(matrix.T)
    matrix.setdiag(0)
    matrix.eliminate_zeros()
    matrix.sort_indices()
    return matrix


def sample_nonedges(original, count, rng):
    """Uniform sampling without replacement from ORIGINAL nonedges.

    Map sampled complement ranks into upper-triangle ranks by binary search.
    No dense NxN matrix, rejection loop or enumeration of all nonedges.
    """
    n = original.shape[0]
    upper = sp.triu(original, k=1, format='coo')
    occupied = np.sort(upper.row.astype(np.int64) * (2*n-upper.row-1) // 2
                       + upper.col - upper.row - 1)
    total = n * (n-1) // 2
    if count > total - len(occupied):
        raise ValueError('Not enough original nonedges for the insertion budget')
    ranks = np.sort(rng.choice(total-len(occupied), size=count, replace=False))
    low, high = ranks.copy(), ranks + len(occupied)
    while np.any(low < high):
        mid = (low + high) // 2
        missing = mid + 1 - np.searchsorted(occupied, mid, side='right')
        move = missing < ranks + 1
        low = np.where(move, mid+1, low)
        high = np.where(move, high, mid)
    nodes = np.arange(n, dtype=np.int64)
    starts = nodes * (2*n-nodes-1) // 2
    row = np.searchsorted(starts, low, side='right') - 1
    col = row + 1 + low - starts[row]
    return np.column_stack((row, col)).astype(np.int64).reshape(-1, 2)


def perturb(matrix, seed):
    original = binary_graph(matrix)
    upper = sp.triu(original, k=1, format='coo')
    order = np.lexsort((upper.col, upper.row))
    edges = np.column_stack((upper.row[order], upper.col[order])).astype(np.int64)
    count = len(edges) // 20  # floor(5% M), exact integer arithmetic
    if count == 0:
        raise ValueError('Fewer than 20 edges: a 5% integer budget would be zero')
    rng = np.random.default_rng(seed)
    selected = np.sort(rng.choice(len(edges), count, replace=False))
    deleted = edges[selected]
    added = sample_nonedges(original, count, rng)
    keep = np.ones(len(edges), dtype=bool)
    keep[selected] = False
    final = np.concatenate((edges[keep], added))
    output = sp.csr_matrix((np.ones(len(final), dtype=np.uint8),
                            (final[:, 0], final[:, 1])), shape=original.shape)
    output = output.maximum(output.T)
    validate(original, output, deleted, added)
    return original, output, deleted, added


def validate(original, output, deleted, added):
    if output.shape != original.shape or (output != output.T).nnz or output.diagonal().any():
        raise ValueError('Invalid output shape, symmetry or self loops')
    for edges in (deleted, added):
        if edges.ndim != 2 or edges.shape[1] != 2 or not (edges[:, 0] < edges[:, 1]).all():
            raise ValueError('Expected canonical undirected edge pairs')
        if len(np.unique(edges, axis=0)) != len(edges):
            raise ValueError('Duplicate perturbation pairs')
    delta = (output.astype(np.int16) - original.astype(np.int16)).tocoo()
    actual_deleted = set(zip(delta.row[delta.data < 0], delta.col[delta.data < 0]))
    actual_added = set(zip(delta.row[delta.data > 0], delta.col[delta.data > 0]))
    for expected, actual in ((deleted, actual_deleted), (added, actual_added)):
        pairs = set(map(tuple, expected))
        pairs |= {(v, u) for u, v in pairs}
        if pairs != actual:
            raise ValueError('Edge records differ from actual adjacency changes')


def generate(name, source, output, seed, dry_run):
    _, primary, relations, _ = DATASETS[name]
    original, modified, deleted, added = perturb(sp.load_npz(source/(primary+'.npz')), seed)
    m = original.nnz // 2
    others = sp.csr_matrix(original.shape, dtype=np.uint8)
    for relation in relations:
        if relation != primary:
            other = binary_graph(sp.load_npz(source/(relation+'.npz')))
            if other.shape != original.shape:
                raise ValueError('Relation shapes differ')
            others = others.maximum(other)
    union_deleted = int(np.count_nonzero(np.asarray(others[deleted[:,0], deleted[:,1]]).ravel() == 0))
    union_added = int(np.count_nonzero(np.asarray(others[added[:,0], added[:,1]]).ravel() == 0))
    print('[%s] relation=%s nodes=%d original=%d delete=%d add=%d final=%d union_delete=%d union_add=%d' %
          (name, primary, len(original.indptr)-1, m, len(deleted), len(added), modified.nnz//2, union_deleted, union_added), flush=True)
    print('  output: '+str(output), flush=True)
    if dry_run:
        return
    output.mkdir(parents=True, exist_ok=False)
    sources = sorted(set(source.glob('*_feat.npz')) | {source/'labels.npy'} |
                     {source/(r+'.npz') for r in relations})
    fingerprints = {p.name: sha256(p) for p in sources}
    for path in sources:
        if path.name != primary+'.npz':
            shutil.copy2(path, output/path.name)
    sp.save_npz(output/(primary+'.npz'), modified)
    sp.save_npz(output/'meta_adj.npz', modified)
    np.save(output/'edges_deleted.npy', deleted)
    np.save(output/'edges_added.npy', added)
    # Read back the exact files consumed by the existing training loader.
    validate(original, sp.load_npz(output/(primary+'.npz')),
             np.load(output/'edges_deleted.npy'), np.load(output/'edges_added.npy'))
    if (sp.load_npz(output/'meta_adj.npz') != modified).nnz:
        raise ValueError('meta_adj differs from perturbed relation')
    for path in sources:
        if path.name != primary+'.npz' and sha256(output/path.name) != fingerprints[path.name]:
            raise ValueError('Copied source changed: '+path.name)
    info = dict(schema='random-mixed-v2', dataset=name, mask_name='mixed_del05_add05',
        seed=seed, numpy_version=np.__version__, num_nodes=original.shape[0],
        perturbed_relations=[primary], unchanged_relations=[r for r in relations if r != primary],
        num_edges_original=m, num_edges_masked=modified.nnz//2,
        num_edges_deleted=len(deleted), num_edges_added=len(added),
        requested_delete_ratio=.05, requested_add_ratio=.05,
        actual_delete_ratio=len(deleted)/m, actual_add_ratio=len(added)/m,
        budget_denominator='primary relation: binary symmetric unique non-self undirected edges',
        rounding='floor(M/20) independently for deletion and insertion',
        sampling='uniform original edges / uniform original nonedges, without replacement; no labels',
        perturbation_level='metapath projection, not original heterogeneous incidence edges',
        union_edges_deleted=union_deleted, union_edges_added=union_added,
        S_plus=None, S_plus_size=0, source_directory=str(source), source_sha256=fingerprints,
        generator_sha256=sha256(__file__), validated=True)
    info['output_sha256'] = {p.name:sha256(p) for p in sorted(output.iterdir()) if p.is_file()}
    (output/'mask_info.json').write_text(json.dumps(info, indent=2), encoding='utf-8')
    print('  [verified] saved and checked', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=['all', *DATASETS], default='all')
    parser.add_argument('--data-dir', type=Path, default=ROOT/'datasets')
    parser.add_argument('--output-dir', type=Path, default=ROOT/'data'/'mixed_v2')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--dry-run', action='store_true', help='Calculate and validate counts without writing datasets')
    args = parser.parse_args()
    if args.seed < 0:
        parser.error('Seed must be nonnegative')
    names = list(DATASETS) if args.dataset == 'all' else [args.dataset]
    jobs = []
    # Preflight every dataset before writing any output.
    for name in names:
        directory, _, relations, feature = DATASETS[name]
        source = (args.data_dir/directory).resolve()
        output = (args.output_dir/name/('seed_'+str(args.seed))).resolve()
        for filename in [feature, 'labels.npy'] + [r+'.npz' for r in relations]:
            if not (source/filename).is_file():
                raise FileNotFoundError(source/filename)
        if output.exists() and not args.dry_run:
            raise FileExistsError('Refusing to overwrite: '+str(output))
        if source == output or source in output.parents:
            raise ValueError('Output must not be inside raw source directory')
        jobs.append((name, source, output))
    for name, source, output in jobs:
        generate(name, source, output, args.seed, args.dry_run)
    print('[done] '+('preview only; no datasets written' if args.dry_run else str(args.output_dir.resolve())))


if __name__ == '__main__':
    main()
