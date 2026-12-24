"""Read-only inventory of dual-view protocols and upstream training evidence.

No fitting, dataset label access or best-score selection. Results describe local
artifacts; completion metadata is not a revalidation of every stored checksum.
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def inventory(root):
    runs = root / 'runs'
    result = {'scope': 'local artifact inventory; no accuracy or checksum revalidation',
              'dual_view': [], 'upstream': [], 'errors': []}
    for path in sorted(runs.glob('learned_dual_view_*/aggregate.json')):
        try:
            agg = read(path)
            for condition, metrics in agg.get('conditions', {}).items():
                folder = path.parent / condition
                manifest = read(folder / 'manifest.json')
                args = manifest['arguments']
                done_path = folder / 'complete.json'
                done = read(done_path) if done_path.exists() else {}
                result['dual_view'].append({
                    'run': path.parent.name, 'condition': condition,
                    'dataset': args.get('dataset', 'DBLP'), 'seed': args['seed'],
                    'edge_head': args.get('edge_head', 'legacy'),
                    'fusion': args.get('fusion', 'fixed'),
                    'attack_policy': args.get('attack_policy', 'learned'),
                    'repair_policy': args.get('repair_policy', 'learned'),
                    'smoke': args.get('smoke', False), 'steps': args['steps'],
                    'queries': done.get('evaluated_queries', 0),
                    'complete': bool(agg.get('complete') and done.get('strict_roundtrip')),
                    'baseline': metrics.get('baseline_label', 'static1000'),
                    'train_queries': len(manifest['train_queries']),
                    'validation_queries': len(manifest['validation_queries']),
                })
        except (KeyError, ValueError, OSError) as exc:
            result['errors'].append({'path': str(path), 'error': str(exc)})
    for path in sorted(runs.glob('joint_relation_*/*/manifest.json')):
        try:
            manifest = read(path); args = manifest['arguments']
            for completed in sorted(path.parent.glob('*/complete.json')):
                done = read(completed)
                result['upstream'].append({
                    'run': path.parent.parent.name, 'condition': path.parent.name,
                    'dataset': args['dataset'], 'seed': args['seed'],
                    'variant': completed.parent.name, 'mode': args['mode'],
                    'steps': args['epochs'], 'queries': done.get('evaluated_queries', 0),
                    'train_queries': len(manifest['train_queries']),
                    'validation_queries': len(manifest['validation_queries']),
                    'strict_roundtrip': done.get('strict_roundtrip', False),
                })
        except (KeyError, ValueError, OSError) as exc:
            result['errors'].append({'path': str(path), 'error': str(exc)})
    configs = {d: read(root / 'configs' / (d.lower() + '_raw_mixed.json'))['train']
               for d in ('ACM', 'DBLP', 'IMDB')}
    excluded = {'dataset', 'perturbed_data', 'query_file'}
    keys = set.union(*(set(c) for c in configs.values())) - excluded
    result['raw_config_non_schema_differences'] = {
        k: {d: c.get(k) for d, c in configs.items()} for k in sorted(keys)
        if len({json.dumps(c.get(k), sort_keys=True) for c in configs.values()}) > 1}
    result['full_dual_view_evidence'] = {d: [r for r in result['dual_view']
        if r['dataset'] == d and r['complete'] and not r['smoke'] and r['queries'] == 150]
        for d in configs}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = inventory(ROOT)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    for dataset, rows in result['full_dual_view_evidence'].items():
        print(dataset, 'complete full-evaluation condition records:', len(rows),
              'seeds:', sorted({r['seed'] for r in rows}),
              'heads:', sorted({r['edge_head'] for r in rows}))
    print('Config differences outside schema:', result['raw_config_non_schema_differences'])
    print('Inventory errors:', len(result['errors']))
    print('Output:', args.output)


if __name__ == '__main__':
    main()
