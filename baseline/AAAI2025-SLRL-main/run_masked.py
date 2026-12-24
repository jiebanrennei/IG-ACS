"""SLRL masked benchmark: supervised leave-query-community-out evaluation."""
import argparse
import gc
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch

from component.graph import Graph
from utils import seed_all
from eval_masking import adversarial_recovery_rate, adversarial_community_score

ROOT = Path(__file__).resolve().parents[2]
PATHS = {'ACM': ['pap.npz', 'psp.npz'], 'DBLP': ['apa.npz', 'apcpa.npz', 'aptpa.npz'],
         'IMDB': ['mam.npz', 'mdm.npz']}


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def load_data(dataset, mask, directory=None):
    source = Path(directory).resolve() if directory else ROOT / 'data' / (dataset + '_masked') / mask
    labels = np.load(source / 'labels.npy', allow_pickle=False)
    if (labels.ndim != 1 or not np.issubdtype(labels.dtype, np.number)
            or not np.isfinite(labels).all() or not np.equal(labels, np.floor(labels)).all()):
        raise ValueError('Labels must be a one-dimensional array of finite integer values')
    labels = labels.astype(np.int64)
    classes = np.unique(labels[labels >= 0])
    if len(classes) < 3:
        raise ValueError('This SLRL protocol needs at least 3 communities (2 train, 1 test)')
    adj = sp.csr_matrix((len(labels), len(labels)), dtype=np.uint8)
    files = [source / 'labels.npy', source / 'edges_deleted.npy']
    for name in PATHS[dataset]:
        path = source / name
        matrix = sp.load_npz(path).tocsr()
        if matrix.shape != adj.shape or not np.isfinite(matrix.data).all() or np.any(matrix.data < 0):
            raise ValueError(f'Invalid meta-path matrix: {path}')
        adj = adj.maximum((matrix > 0).astype(np.uint8))
        files.append(path)
    adj = adj.maximum(adj.T).tocsr()
    adj.setdiag(0)
    adj.eliminate_zeros()
    deleted = np.load(source / 'edges_deleted.npy', allow_pickle=False)
    if not deleted.size:
        deleted = np.empty((0, 2), dtype=np.int64)
    if (deleted.ndim != 2 or deleted.shape[1] != 2 or not np.isfinite(deleted).all()
            or not np.equal(deleted, np.floor(deleted)).all()
            or np.any(deleted < 0) or np.any(deleted >= len(labels))):
        raise ValueError('Invalid deleted edge endpoints')
    for name in ['edges_added.npy', 'mask_info.json']:
        if (source / name).exists():
            files.append(source / name)
    manifest = dict(dataset=dataset, mask=mask, source=str(source), nodes=len(labels),
                    undirected_edges=int(adj.nnz // 2), classes=classes.tolist(),
                    protocol='supervised leave-query-community-out; binary union of masked meta paths; no extra sparsification; original node ids retained',
                    source_sha256={str(p): file_hash(p) for p in files})
    return adj, labels, deleted.astype(np.int64), manifest


def queries_and_communities(labels, count=150, seed=42):
    classes = np.unique(labels[labels >= 0])
    communities = {int(label): np.flatnonzero(labels == label).tolist() for label in classes}
    rng = np.random.RandomState(seed)
    queries = [int(rng.choice(communities[int(rng.choice(classes))])) for _ in range(count)]
    return queries, communities


def training_communities(communities, heldout):
    return [nodes for label, nodes in communities.items() if label != heldout]


def metrics(prediction, truth, deleted):
    pred, true = set(prediction), set(truth)
    hits = len(pred & true)
    f1 = 2 * hits / (len(pred) + len(true)) if pred or true else 0.
    masked = set(deleted.ravel().tolist())
    arr = adversarial_recovery_rate(pred, true, masked)
    coverage = sum(u in pred and v in pred for u, v in set(map(tuple, deleted.tolist()))) / len(deleted) if len(deleted) else 0.
    return dict(Precision=hits / len(pred) if pred else 0., Recall=hits / len(true) if true else 0.,
                F1=f1, Jaccard=hits / len(pred | true) if pred or true else 0., ARR=arr,
                DECR=coverage, ACS=adversarial_community_score(f1, arr, 0.) if len(deleted) else 0.)


def summarize(rows, expected):
    keys = ['Precision', 'Recall', 'F1', 'Jaccard', 'ARR', 'DECR', 'ACS']
    return dict(completed_queries=len(rows), expected_queries=expected, complete=len(rows) == expected,
                protocol='supervised leave-query-community-out',
                DECR_definition='deleted-edge endpoint coverage; numerically same as previous EDA/TransZero/CLUHCS MDR proxy; not edge detection',
                ACS_definition='0.4*F1+0.4*ARR; intent alignment=0; zero when no deleted edges',
                std_definition='population standard deviation across queries, not training seeds',
                summary={key: dict(mean=float(np.mean([r['metrics'][key] for r in rows])),
                                   std=float(np.std([r['metrics'][key] for r in rows]))) for key in keys})


def write_json(path, data):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True, choices=PATHS)
    parser.add_argument('--mask', required=True, choices=['random', 'degree', 'dice', 'marginal'])
    parser.add_argument('--perturbed_data', default=None)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--query_seed', type=int, default=42)
    parser.add_argument('--num_queries', type=int, default=150)
    parser.add_argument('--epochs', type=int, default=100, help='Epochs per round, 2 rounds PER QUERY')
    parser.add_argument('--g_batch_size', type=int, default=32)
    parser.add_argument('--hidden_size', type=int, default=64)
    parser.add_argument('--g_lr', type=float, default=.01)
    parser.add_argument('--k_ego_subG', type=int, default=3)
    parser.add_argument('--k', type=int, default=2)
    parser.add_argument('--output_root', default=str(Path(__file__).resolve().parent / 'results_masked'))
    parser.add_argument('--stage', choices=['check', 'run', 'evaluate'], default='run')
    parser.add_argument('--resume', action='store_true', help='Resume completed query records with identical data/config')
    args = parser.parse_args()
    if min(args.num_queries, args.epochs, args.g_batch_size, args.hidden_size) < 1 or args.g_lr <= 0 or args.k_ego_subG < 0:
        parser.error('Counts/rate must be positive and k_ego_subG nonnegative')
    if args.k != 2:
        parser.error('This 3/4-class adaptation uses k=2 for the native community selection')
    return args


def main():
    args = parse_args()
    adj, labels, deleted, manifest = load_data(args.dataset, args.mask, args.perturbed_data)
    queries, communities = queries_and_communities(labels, args.num_queries, args.query_seed)
    print('Input check OK:', args.dataset, args.mask, manifest['nodes'], 'nodes,', manifest['undirected_edges'], 'edges', flush=True)
    print('Protocol: supervised leave-query-community-out; training communities per query:', len(communities) - 1, flush=True)
    print('Queries:', len(queries), '; each query has 2 training rounds x', args.epochs, 'epochs', flush=True)
    if args.stage == 'check':
        from component.detector import Detector
        print('SLRL dependencies import OK; no training executed.')
        return
    output = Path(args.output_root).resolve() / f'{args.dataset.lower()}_{args.mask}' / f'seed{args.seed}'
    config = {key: value for key, value in vars(args).items() if key not in ['stage', 'resume']}
    config['implementation_version'] = 'streaming-reward-teacher-v4'
    # Query-index-specific seeds make a resumed run independent of skipped queries.
    manifest['training_seed_rule'] = 'seed + query_index'
    manifest['queries'] = queries
    if output.exists() and any(output.iterdir()):
        if not args.resume and args.stage != 'evaluate':
            raise FileExistsError(f'{output} exists. Use --resume or another --output_root')
        old_manifest = json.loads((output / 'manifest.json').read_text(encoding='utf-8'))
        old_config = json.loads((output / 'config.json').read_text(encoding='utf-8'))
        if manifest != old_manifest or config != old_config:
            raise ValueError('Data/config changed; use another output_root, do not mix runs')
    elif args.stage == 'evaluate':
        raise FileNotFoundError(f'No saved predictions: {output}')
    else:
        output.mkdir(parents=True, exist_ok=True)
        write_json(output / 'manifest.json', manifest)
        write_json(output / 'config.json', config)
    rows = []
    for i, query in enumerate(queries):
        path = output / f'query_{i:03d}.json'
        if path.exists():
            row = json.loads(path.read_text(encoding='utf-8'))
            if row['query'] != query or row['query_index'] != i:
                raise ValueError('Saved query identity mismatch')
            row['metrics'] = metrics(row['prediction'], communities[int(labels[query])], deleted)
            rows.append(row)
        elif args.stage == 'evaluate':
            continue
        else:
            # Large adjacency/neighbor sets are constructed only for real training.
            break
    if args.stage == 'run' and len(rows) < len(queries):
        from component.detector import Detector
        device = torch.device(args.device)
        if device.type == 'cuda':
            if not torch.cuda.is_available():
                raise RuntimeError('CUDA unavailable; use the pyt2 environment or --device cpu')
            torch.cuda.set_device(device)
        coo = sp.triu(adj, k=1).tocoo()
        graph = Graph(np.column_stack((coo.row, coo.col)), num_nodes=len(labels))
        for i in range(len(rows), len(queries)):
            query = queries[i]
            heldout = int(labels[query])
            known = training_communities(communities, heldout)
            assert all(not set(c) & set(communities[heldout]) for c in known)
            seed_all(args.seed + i)
            detector_args = argparse.Namespace(**vars(args))
            detector_args.train_size = len(known)
            detector_args.resfileName = 'sp_cluster'
            detector_args.ablation = 0
            detector_args.root = ''
            started = time.perf_counter()
            print(f'Query {i + 1}/{len(queries)}: node={query}, held-out class={heldout}', flush=True)
            detector = Detector(detector_args, query, heldout, loaded_data=(graph, known))
            initialization_seconds = time.perf_counter() - started
            print(f'Detector initialization: {initialization_seconds:.2f}s', flush=True)
            _, _, prediction = detector.detect()
            prediction = sorted(set(map(int, prediction)))
            row = dict(query_index=i, query=query, heldout_class=heldout,
                       training_classes=[c for c in communities if c != heldout],
                       training_seed=args.seed + i, prediction=prediction,
                       seconds=time.perf_counter() - started,
                       initialization_seconds=initialization_seconds,
                       stage_times=getattr(detector, 'stage_times', []),
                       metrics=metrics(prediction, communities[heldout], deleted))
            write_json(output / f'query_{i:03d}.json', row)
            rows.append(row)
            write_json(output / 'metrics.json', summarize(rows, len(queries)))
            print(row['metrics'], flush=True)
            del detector, detector_args
            gc.collect()
            if device.type == 'cuda':
                torch.cuda.empty_cache()
    if not rows:
        raise ValueError('No completed query results')
    result = summarize(rows, len(queries))
    write_json(output / 'metrics.json', result)
    print(f'Completed queries: {len(rows)}/{len(queries)}; complete={result["complete"]}')
    for key, value in result['summary'].items():
        print('{}: {:.4f} ± {:.4f}'.format(key, value['mean'], value['std']))
    print('DECR=删除边端点覆盖率（与此前 MDR 代理同数值）；ACS 意图项=0。')
    print('Results:', output)


if __name__ == '__main__':
    main()
