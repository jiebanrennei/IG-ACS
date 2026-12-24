"""Diagnose a saved prototype run using projected-edge truth only in evaluation."""
import argparse
import csv
from datetime import datetime
from pathlib import Path

from compare_prototype_checkpoints import ROOT, load_model, read
import numpy as np
import scipy.sparse as sp
import torch
from sklearn.metrics import average_precision_score

from eval import _build_adj_list
from evaluation_runtime import resolve_device
from experiment_runtime import configure_runtime, write_json
from learned_dual_view import pair_codes
from query_prototype_distribution import distribution_guided_search
from reconstruction_diagnostics import (
    canonical_codes, community_metrics, distribution_stats, edge_recovery_metrics,
)
from shared.raw_baseline_protocol import SPECS, digest, load_inputs
from utils import _binarize_symmetric, _sparse_to_edge_index, _sparsify_topk


def mean_valid(rows, key):
    values = [row[key] for row in rows if row[key] is not None]
    return float(np.mean(values)) if values else None


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize_edges(rows):
    summary = {}
    for relation in dict.fromkeys(row['relation'] for row in rows):
        group = [row for row in rows if row['relation'] == relation]
        metrics = ('candidate_recall', 'attribute_candidate_recall', 'candidate_precision',
                   'candidate_AP', 'candidate_AP_lift', 'weight_precision',
                   'weight_precision_lift', 'weight_recall', 'added_weight_mass')
        summary[relation] = dict(queries=len(group), missing_edges=group[0]['missing_edges'],
            queries_with_covered_edges=sum(row['covered_missing_edges'] > 0 for row in group),
            **{key: mean_valid(group, key) for key in metrics})
        summary[relation]['top_budget'] = [dict(requested=rows_at_budget[0]['requested'],
            **{key: mean_valid(rows_at_budget, key) for key in
               ('actual', 'hits', 'precision', 'recall', 'conditional_recall', 'random_expected_hits')})
            for rows_at_budget in zip(*(row['top_budget'] for row in group))]
    return summary


def plot_cases(dest, cases, partial=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(cases), 2, figsize=(10, 3 * len(cases)), squeeze=False,
                            constrained_layout=True)
    if partial:
        fig.suptitle('PARTIAL diagnostic: case percentiles refer only to evaluated queries', fontsize=11)
    for case, (left, right) in zip(cases, axes):
        x = np.arange(len(case['query_distribution']))
        left.bar(x - .19, case['prior_distribution'], .38, label='Prior')
        left.bar(x + .19, case['query_distribution'], .38, label='Learned')
        left.set(xticks=x, xticklabels=[f'P{i}' for i in x], ylim=(0, 1), ylabel='Probability',
                 title=f"Query {case['query']} ({case['selection']})")
        left.tick_params(axis='x', labelrotation=45, labelsize=8)
        left.legend(frameon=False)
        keys = ('true_positive', 'false_positive', 'false_negative')
        xx = np.arange(len(keys))
        for offset, variant, label in ((-.19, 'observed', 'Observed'), (.19, 'reconstructed', 'Reconstructed')):
            right.bar(xx + offset, [case[variant][key] for key in keys], .38, label=label)
        right.set(xticks=xx, xticklabels=['True members found', 'False inclusions', 'Missed members'],
                  ylabel='Nodes', title=f"F1 change from repair: {case['delta_F1']:+.2f} pp")
        right.tick_params(axis='x', labelsize=8)
        right.legend(frameon=False)
    fig.savefig(dest / 'intent_community_cases.png', dpi=180)
    fig.savefig(dest / 'intent_community_cases.pdf')
    plt.close(fig)


def diagnose(run, dest, device, max_queries, w, budgets):
    manifest = read(run / 'manifest.json'); args = manifest['arguments']
    dataset = args['dataset']; attack = run.name
    if args.get('search_mode') != 'prototype':
        raise ValueError('Expected a prototype run')
    checkpoint_path = run / 'best.pt'
    checkpoint_hash = digest(checkpoint_path)
    if checkpoint_hash != read(run / 'complete.json')['best_sha256']:
        raise ValueError('Best checkpoint checksum mismatch')
    checkpoint = torch.load(checkpoint_path, map_location=device)
    if checkpoint['arguments'] != args:
        raise ValueError('Checkpoint arguments differ from manifest')
    model = load_model(checkpoint, device)
    full, x, labels, canonical, observed, provenance = load_inputs(dataset, attack)
    if provenance != manifest['provenance']:
        raise ValueError('Input provenance mismatch')
    queries = manifest['eval_queries'][:max_queries or None]
    if not queries or not set(queries).issubset(set(canonical)):
        raise ValueError('Invalid evaluation queries')
    n = len(x); relations = SPECS[dataset][1]
    adj = _build_adj_list(_sparse_to_edge_index(full), n)
    topk = int(read(ROOT / 'configs' / (dataset.lower() + '_raw_mixed.json'))['train']['sparsify_topk'])
    upper, codes, missing, truth_hashes = [], [], [], {}
    for relation in relations:
        raw = sp.load_npz(observed / (relation + '.npz')).tocsr()
        edges = _sparse_to_edge_index(raw)
        codes.append(pair_codes(edges[:, edges[0] != edges[1]], n))
        sparse = _sparsify_topk(raw, topk) if raw.nnz / n > topk else _binarize_symmetric(raw)
        edges = _sparse_to_edge_index(sparse)
        upper.append(edges[:, edges[0] < edges[1]].to(device))
        truth_path = observed / 'evaluation' / (relation + '_changes.npz')
        truth_hashes[relation] = digest(truth_path)
        with np.load(truth_path, allow_pickle=False) as changes:
            deleted = canonical_codes(changes['deleted'], n)
        if np.intersect1d(deleted, codes[-1], assume_unique=True).size:
            raise ValueError(f'{relation}: deleted projected edge still observed')
        missing.append(deleted)

    proposal_path = run / 'proposal_codes.npy'
    if digest(proposal_path) != manifest['proposal_sha256']:
        raise ValueError('Attribute proposal checksum mismatch')
    proposals = np.load(proposal_path, allow_pickle=False)
    attribute_metrics = [edge_recovery_metrics(pool, np.ones(len(pool)), truth, ())
        for visible, truth in zip(codes, missing)
        for pool in [np.setdiff1d(proposals, visible, assume_unique=True)]]
    x = x.to(device)
    empty = [np.empty(0, dtype=np.int64) for _ in relations]
    base_weights = [x.new_ones(edge.shape[1]) for edge in upper]
    with np.load(run / 'scores.npz', allow_pickle=False) as stored:
        saved_scores = {int(q): score for q, score in zip(stored['queries'], stored['scores'])}
    saved_communities = {}
    with (run / 'communities.jsonl').open(encoding='utf-8') as stream:
        import json
        for line in stream:
            row = json.loads(line)
            if row['w'] == w:
                saved_communities[row['query']] = set(row['nodes'])

    edges_rows, query_rows, details = [], [], {}
    with torch.no_grad():
        for index, q in enumerate(queries):
            # Truth arrays and labels enter only after the graph has been constructed.
            inputs = model.repair_inputs(x, upper, codes, proposals, empty, q=q)
            repaired, weights, _ = model.repair_graph(x, q, inputs)
            score, _, dist = model.encode(x, repaired, weights, q, return_distribution=True)
            rec_score = score.cpu().numpy()
            np.testing.assert_allclose(rec_score, saved_scores[q], atol=2e-5, rtol=2e-5)
            obs_score = model.encode(x, upper, base_weights, q)[0].cpu().numpy()
            rec_nodes = distribution_guided_search(q, rec_score, adj, w) - {q}
            obs_nodes = distribution_guided_search(q, obs_score, adj, w) - {q}
            if rec_nodes != saved_communities[q]:
                raise AssertionError(f'Saved reconstruction community differs for query {q}')

            truth = set(np.flatnonzero(labels == labels[q]).tolist()) - {q}
            keep = np.arange(n) != q; relevance = labels[keep] == labels[q]
            rec = community_metrics(rec_nodes, truth); obs = community_metrics(obs_nodes, truth)
            rec['AP'] = 100 * float(average_precision_score(relevance, rec_score[keep]))
            obs['AP'] = 100 * float(average_precision_score(relevance, obs_score[keep]))
            pi = dist['query'].cpu().numpy(); prior = dist['prior'].cpu().numpy()
            stats = distribution_stats(pi, prior)
            query_rows.append(dict(query=q, label=int(labels[q]), truth_size=len(truth), **stats,
                **{f'{variant}_{key}': value for variant, metrics in
                   (('observed', obs), ('reconstructed', rec)) for key, value in metrics.items()},
                delta_F1=rec['F1']-obs['F1'], delta_AP=rec['AP']-obs['AP']))

            group_stats = {}
            match = dist['match'].cpu().numpy(); node_dist = dist['nodes'].cpu().numpy()
            for name, nodes in (('found_members', rec_nodes & truth),
                                ('false_inclusions', rec_nodes - truth), ('missed_members', truth - rec_nodes)):
                ids = sorted(nodes)
                group_stats[name] = dict(count=len(ids), nodes=ids,
                    mean_match=float(match[ids].mean()) if ids else None,
                    mean_node_distribution=node_dist[ids].mean(0).tolist() if ids else None)
            details[q] = dict(query=q, label=int(labels[q]), prior_distribution=prior.tolist(),
                query_distribution=pi.tolist(), observed=obs, reconstructed=rec,
                observed_members=sorted(obs_nodes), reconstructed_members=sorted(rec_nodes),
                delta_F1=rec['F1']-obs['F1'], delta_AP=rec['AP']-obs['AP'], groups=group_stats, **stats)

            for r, (relation, item, weight, target) in enumerate(zip(relations, inputs, weights, missing)):
                candidate_codes = item['codes']
                if np.intersect1d(candidate_codes, codes[r], assume_unique=True).size:
                    raise AssertionError('A reconstruction candidate is already observed')
                metrics = edge_recovery_metrics(candidate_codes, weight[item['base'].shape[1]:].cpu().numpy(), target, budgets)
                edges_rows.append(dict(query=q, relation=relation,
                    attribute_candidate_recall=attribute_metrics[r]['candidate_recall'], **metrics))
            if (index + 1) % 10 == 0 or index + 1 == len(queries):
                print(f'[diagnose {dataset} {attack}] {index + 1}/{len(queries)}', flush=True)

    # Select cases by a stated rule, including failures; never use them to tune the model.
    ordered = sorted(query_rows, key=lambda row: (row['delta_F1'], row['query']))
    cases = []
    used = set()
    for fraction, name in ((.1, '10th percentile'), (.5, 'median'), (.9, '90th percentile')):
        q = ordered[round(fraction * (len(ordered) - 1))]['query']
        if q not in used:
            cases.append(dict(selection=name, **details[q])); used.add(q)
    write_csv(dest / 'per_query_community.csv', query_rows)
    write_csv(dest / 'per_query_relation_edges.csv', [dict(
        **{key: value for key, value in row.items() if key != 'top_budget'},
        **{f'top{entry["requested"]}_{key}': value for entry in row['top_budget']
           for key, value in entry.items() if key != 'requested'}) for row in edges_rows])
    write_json(dest / 'intent_community_cases.json', cases)
    write_json(dest / 'all_query_distributions.json', [dict(query=q,
        query_distribution=details[q]['query_distribution'],
        prior_distribution=details[q]['prior_distribution']) for q in queries])
    plot_cases(dest, cases, partial=len(queries) < len(manifest['eval_queries']) or manifest.get('smoke', False))
    result = dict(dataset=dataset, attack=attack, checkpoint_sha256=checkpoint_hash,
        checkpoint_step=checkpoint['step'], provenance=provenance, projected_truth_sha256=truth_hashes,
        code_sha256={name: digest(ROOT / name) for name in
                     ('reconstruction_diagnostics.py', 'scripts/diagnose_intent_reconstruction.py',
                      'learned_dual_view.py', 'idbr_reconstruction.py', 'query_prototype_distribution.py')},
        queries=queries, partial=len(queries) < len(manifest['eval_queries']) or manifest.get('smoke', False),
        search_w=w, stored_score_and_community_parity=True,
        edge_metric_scale='fraction; averaged over queries within each metapath',
        community_metric_scale='percent; excluding query node',
        relations=summarize_edges(edges_rows),
        query_summary={key: mean_valid(query_rows, key) for key in
                       ('normalized_entropy', 'prior_JS', 'delta_F1', 'delta_AP')},
        case_selection='10th, 50th and 90th percentiles of paired reconstruction minus observed F1',
        case_queries=[case['query'] for case in cases])
    write_json(dest / 'summary.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--max-queries', type=int, default=0)
    parser.add_argument('--w', type=float, choices=[0., .1, .3, .5], default=.3)
    parser.add_argument('--budgets', type=int, nargs='+', default=[100, 500, 1000])
    options = parser.parse_args()
    if options.max_queries < 0 or min(options.budgets) < 1:
        parser.error('Expected nonnegative --max-queries and positive --budgets')
    configure_runtime(0); torch.use_deterministic_algorithms(True)
    device = resolve_device(options.device)
    out = ROOT / 'records' / ('intent_reconstruction_diagnostic_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(); print('[output]', out, flush=True)
    for attack in read(options.run / 'aggregate.json')['conditions']:
        dest = out / attack; dest.mkdir()
        result = diagnose(options.run / attack, dest, device, options.max_queries, options.w, options.budgets)
        print('[community]', result['query_summary'], flush=True)
        for name, row in result['relations'].items():
            print(f'[edges {name}] candidate_recall={row["candidate_recall"]} '
                  f'attribute_recall={row["attribute_candidate_recall"]} '
                  f'candidate_AP={row["candidate_AP"]} weight_precision={row["weight_precision"]}', flush=True)
    print('[done]', out, flush=True)


if __name__ == '__main__':
    main()
