"""Budget-matched candidate audit on synthetically masked encoding edges.

Uses observed features and metapath graphs only, without reading labels or real
attack edit lists. This is not raw typed-edge recovery or a performance benchmark.
"""
import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import scipy.sparse as sp
import torch
from learned_dual_view import attribute_proposals
from recovery_candidates import evidence_candidates
from shared.raw_baseline_protocol import SPECS, digest
from utils import _sparsify_topk, _binarize_symmetric


def codes_from_graph(graph):
    upper = sp.triu(graph, k=1).tocoo()
    return np.sort(upper.row.astype(np.int64)*graph.shape[0]+upper.col)


def metrics(candidates, hidden, n):
    hits = len(np.intersect1d(candidates, hidden))
    degrees = np.bincount(np.concatenate([candidates//n, candidates % n]), minlength=n)
    return dict(candidate_count=len(candidates), hidden_hits=hits, hidden_count=len(hidden),
                hidden_coverage=hits/len(hidden) if len(hidden) else None,
                hidden_fraction=hits/len(candidates) if len(candidates) else None,
                nodes_without_candidates=int((degrees == 0).sum()),
                candidate_degree_quantiles=np.quantile(degrees, [0, .5, .95, 1]).tolist())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--datasets', nargs='+', choices=list(SPECS), default=list(SPECS))
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--mask-fraction', type=float, default=.05)
    p.add_argument('--candidate-topk', type=int, default=5)
    p.add_argument('--structure-source',choices=['full','encoding'],default='full')
    p.add_argument('--timeout-minutes', type=float, default=15.)
    args = p.parse_args()
    if not 0 < args.mask_fraction < 1 or args.candidate_topk < 1 or args.seed < 0:
        p.error('Invalid mask, candidate budget or seed')
    if not np.isfinite(args.timeout_minutes) or args.timeout_minutes <= 0:
        p.error('Timeout must be finite and positive')
    if len(set(args.datasets)) != len(args.datasets):
        p.error('Duplicate datasets')
    out = ROOT/'records'/('candidate_audit_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir()
    report = dict(complete=False, arguments=vars(args),
        scope='synthetic uniform encoding-edge masking on observed random-mixed metapaths',
        limitations=['Not raw typed-edge masking', 'No community quality measurement',
                     'Hidden observed edges are weak positives, not clean truth',
                     'One synthetic mask seed; not learned-adversary coverage'],
        code_sha256={f: digest(ROOT/f) for f in ['recovery_candidates.py',
            'scripts/audit_recovery_candidates.py', 'learned_dual_view.py', 'utils.py']}, rows=[])
    def save():
        (out/'results.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    save()
    started = time.monotonic()
    def deadline():
        if time.monotonic()-started > args.timeout_minutes*60:
            raise TimeoutError('Candidate audit exceeded timeout')
    print('[output]', out, flush=True)
    for dataset in args.datasets:
        source = ROOT/'data/raw_mixed_v2'/dataset/'seed_42'
        manifest_path = source/'perturbation_manifest.json'
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        if not manifest.get('validated') or manifest['dataset'] != dataset:
            raise ValueError('Invalid observed data manifest')
        feature, paths = SPECS[dataset]
        for name in [feature, *[name+'.npz' for name in paths]]:
            if digest(source/name) != manifest['output_sha256'][name]:
                raise ValueError('Changed observed input '+name)
        x = sp.load_npz(source/feature).toarray().astype(np.float32)
        x = x/np.maximum(x.sum(1, keepdims=True), 1.)
        t = time.monotonic()
        historical = attribute_proposals(torch.from_numpy(x), args.candidate_topk)
        attr_seconds = time.monotonic()-t
        config_path = ROOT/'configs'/(dataset.lower()+'_raw_mixed.json')
        config = json.loads(config_path.read_text(encoding='utf-8'))
        topk = int(config['train']['sparsify_topk'])
        for r, name in enumerate(paths):
            deadline()
            raw = sp.load_npz(source/(name+'.npz')).tocsr()
            full = codes_from_graph(raw)
            encoding = _sparsify_topk(raw, topk) if raw.nnz/len(x) > topk else _binarize_symmetric(raw)
            encoded = codes_from_graph(encoding)
            rng = np.random.default_rng(np.random.SeedSequence([args.seed, r]))
            count = min(len(encoded), max(1, int(len(encoded)*args.mask_fraction)))
            hidden = np.sort(rng.choice(encoded, count, replace=False))
            visible = np.setdiff1d(full, hidden, assume_unique=True)
            legacy = np.setdiff1d(historical, visible, assume_unique=True)
            t = time.monotonic()
            structural = np.setdiff1d(encoded, hidden, assume_unique=True) if args.structure_source=='encoding' else None
            pools, info = evidence_candidates(x, visible, len(legacy), k=args.candidate_topk,structural_codes=structural)
            elapsed = time.monotonic()-t
            pools['legacy_attribute'] = legacy
            result = {key: metrics(codes, hidden, len(x)) for key, codes in pools.items()}
            for codes in pools.values():
                if len(codes) != len(legacy) or len(np.intersect1d(codes, visible)):
                    raise AssertionError('Budget or visible-edge exclusion violated')
            np.savez_compressed(out/(dataset+'_'+name+'_candidates.npz'),
                                hidden=hidden, visible=visible, **pools)
            report['rows'].append(dict(dataset=dataset, relation=name, metrics=result, diagnostics=info,
                seconds=dict(legacy_pool_shared=attr_seconds, paired_prototypes=elapsed),
                manifest_sha256=digest(manifest_path), config_sha256=digest(config_path)))
            save()
            print('[%s/%s] budget=%d coverage=%s %.1fs' % (dataset, name, len(legacy),
                {k: round(v['hidden_coverage'], 4) if v['hidden_coverage'] is not None else None
                 for k, v in result.items()}, elapsed), flush=True)
            deadline()
    report['complete'] = True
    report['elapsed_seconds'] = time.monotonic()-started
    save()
    print('[done]', out, flush=True)


if __name__ == '__main__':
    main()
