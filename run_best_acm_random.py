"""Evaluate the pinned pre-feedback ACM/random reference (F1 74.73)."""
from pathlib import Path
import subprocess
import sys


def command():
    return [sys.executable, '-u', 'train_ig.py',
        '--dataset', 'ACM', '--perturbed_data', './data/ACM_masked/random',
        '--meta_path', 'all', '--encoder', 'hii', '--intent_source', 'dynamic',
        '--relation_fusion', 'icra', '--sparsify_topk', '50', '--cs_full_graph',
        '--num_hidden', '128', '--num_proj_hidden', '64', '--num_edge_hidden', '16',
        '--num_layers', '2', '--hii_heads', '4', '--icra_heads', '4', '--icra_dim', '128',
        '--activation', 'prelu', '--intent_dim', '256', '--num_epochs', '200', '--seed', '0',
        '--cs_num_queries', '150', '--query_file', './acm_masked_random.query',
        '--cs_topk', '10,20,50', '--cs_w_list', '0.0,0.1,0.2,0.3,0.5,0.7,1.0',
        '--lambda_query_consistency', '0', '--lambda_relation_recovery', '0',
        '--minmax_mode', 'legacy', '--importance_degree_mode', 'legacy',
        '--suspicious_boost_mode', 'legacy', '--suspicious_boost', '1.5',
        '--ckpt_path', './checkpoints/ckpt_acm_random_best_recorded_7473.pt',
        '--model_name', 'acm_random_best_recorded_7473', '--eval_only']


if __name__ == '__main__':
    if len(sys.argv) > 1:
        raise SystemExit('This pinned evaluation entry accepts no overrides.')
    root = Path(__file__).resolve().parent
    for path in ('checkpoints/ckpt_acm_random_best_recorded_7473.pt', 'acm_masked_random.query'):
        if not (root / path).is_file():
            raise SystemExit('Missing: ' + str(root / path))
    print('Pinned pre-feedback HII+ICRA (historical F1=74.73); legacy boost/training protocol; no feedback, auxiliary losses, ranking adapter or search refinement. Query excluded as in original run.', flush=True)
    raise SystemExit(subprocess.call(command(), cwd=str(root)))
