"""CLUHCS entry point for the project's existing meta-path masking datasets."""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import dgl
import numpy as np
import torch

from masked_data import CONFIG, ROOT, generate_queries, load_inputs, model_inputs, safe_pathsim, file_hash
from module.meow import MEOW
from module.communitySearch import optimized_community_search

sys.path.insert(0, str(ROOT))
from eval_masking import adversarial_recovery_rate, adversarial_community_score


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True, choices=CONFIG)
    parser.add_argument('--mask', required=True, choices=['random', 'degree', 'dice', 'marginal'])
    parser.add_argument('--stage', choices=['check', 'run', 'train', 'evaluate'], default='run')
    parser.add_argument('--perturbed_data', default=None, help='Optional masked directory override')
    parser.add_argument('--base_data', default=None, help='Matching full heterogeneous dataset override')
    parser.add_argument('--output_root', default=str(Path(__file__).resolve().parent / 'embeds_masked'))
    parser.add_argument('--device', default='cuda:0', help='cuda:0 or cpu')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--num_queries', type=int, default=150)
    parser.add_argument('--query_seed', type=int, default=42)
    parser.add_argument('--epochs', type=int, default=1000, help='Maximum epochs; original main.py uses 10000')
    parser.add_argument('--patience', type=int, default=None)
    parser.add_argument('--lr', type=float, default=None)
    parser.add_argument('--weight_decay', type=float, default=None)
    parser.add_argument('--hidden_dim', type=int, default=64)
    parser.add_argument('--dropout', type=float, default=.2)
    parser.add_argument('--tau', type=float, default=1.)
    parser.add_argument('--u', type=float, default=None)
    parser.add_argument('--t_hops', type=int, default=None)
    parser.add_argument('--t_n_layers', type=int, default=4)
    parser.add_argument('--w', type=float, default=.2, help='Native search density exponent, matching main.py')
    args = parser.parse_args()
    cfg = CONFIG[args.dataset]
    for key, fallback in [('lr', cfg['lr']), ('patience', cfg['patience']),
                          ('weight_decay', cfg['wd']), ('u', cfg['u']), ('t_hops', cfg['hops'])]:
        if getattr(args, key) is None:
            setattr(args, key, fallback)
    if args.epochs < 1 or args.patience < 1 or args.t_hops < 1 or args.t_n_layers < 1:
        parser.error('epochs, patience, t_hops and t_n_layers must be positive')
    if args.hidden_dim < 8 or args.hidden_dim % 8:
        parser.error('hidden_dim must be a positive multiple of 8')
    if args.u <= 0 or not np.isfinite(args.u) or args.tau <= 0 or not 0 <= args.dropout < 1:
        parser.error('u and tau must be positive; dropout must be in [0,1)')
    return args


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def make_model(data, args, device, positive):
    features, graph, etypes, adjs = model_inputs(data, device)
    model = MEOW(
        feats_dim_list=[f.shape[1] for f in features], sub_num=len(adjs),
        hidden_dim=args.hidden_dim, embed_dim=args.hidden_dim, tau=args.tau, tau2=1.,
        adjs=adjs, lam_proto=.3, dropout=args.dropout, dataset=CONFIG[args.dataset]['base'],
        pos_adj=positive, g=graph, e_feat=etypes, num_layers=2, heads=8,
        edge_dim=8, num_etypes=int(etypes.max().item()) + 1, use_batchnorm=True,
        t_hops=args.t_hops, t_num_heads=8, t_n_layers=args.t_n_layers).to(device)
    return model, features, adjs


def train(data, args, output, device):
    positive, repairs = safe_pathsim(data['adjs'], data['original_diagonals'], args.u)
    print('PathSim positive pairs:', positive.nnz, 'denominator repairs per path:', repairs, flush=True)
    if not positive.nnz:
        raise ValueError('No positive pairs at this u; inspect data/threshold before training')
    data['manifest']['pathsim_denominator_repairs'] = repairs
    data['manifest']['positive_pairs'] = int(positive.nnz)
    write_json(output / 'manifest.json', data['manifest'])
    model, features, adjs = make_model(data, args, device, positive)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best, waiting = float('inf'), 0
    started = time.perf_counter()
    with (output / 'train.jsonl').open('w', encoding='utf-8') as log:
        for epoch in range(args.epochs):
            model.train()
            optimizer.zero_grad()
            loss = model(features, adjs)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite loss at epoch {epoch + 1}')
            loss.backward()
            optimizer.step()
            value = float(loss.detach().cpu())
            # Preserve main.py stopping rule; save final weights, not a validation-selected model.
            if value < best:
                best, waiting = value, 0
            else:
                waiting += 1
            record = dict(epoch=epoch + 1, loss=value, best_loss=best, waiting=waiting)
            log.write(json.dumps(record) + chr(10))
            log.flush()
            print(f'Epoch {epoch + 1}: loss={value:.6f}, wait={waiting}/{args.patience}', flush=True)
            if waiting >= args.patience:
                break
    torch.save(model.state_dict(), output / 'model.pth')
    # main.py cached the previous training forward's dropout embedding; refresh after final update.
    model.eval()
    with torch.no_grad():
        model(features, adjs)
        embeddings = model.get_embeds().cpu().numpy()
    if not np.isfinite(embeddings).all():
        raise FloatingPointError('Nonfinite embeddings')
    np.save(output / 'PreEmb.npy', embeddings)
    state = dict(epochs_completed=epoch + 1, final_loss=value, best_training_loss=best,
                 training_seconds=time.perf_counter() - started,
                 embedding_sha256=file_hash(output / 'PreEmb.npy'),
                 inference='eval mode after final optimizer update')
    write_json(output / 'training_summary.json', state)


def evaluate(data, args, output, device):
    embeddings = np.load(output / 'PreEmb.npy', allow_pickle=False)
    labels = data['labels']
    if embeddings.ndim != 2 or len(embeddings) != len(labels) or not np.isfinite(embeddings).all():
        raise ValueError('Embedding shape/values do not match target nodes')
    queries = generate_queries(labels, args.num_queries, args.query_seed)
    if not np.array_equal(queries, np.load(output / 'queries.npy', allow_pickle=False)):
        raise ValueError('Query ids do not match the saved run')
    coo = data['search_adj'].tocoo()
    graph = dgl.graph((coo.row.astype(np.int64), coo.col.astype(np.int64)), num_nodes=len(labels))
    deleted = data['deleted']
    masked_nodes = set(map(int, deleted.ravel()))
    deleted_pairs = set(map(tuple, deleted.tolist()))
    truths = {label: set(np.flatnonzero(labels == label).tolist()) for label in np.unique(labels[labels >= 0])}
    results = []
    for i, query in enumerate(queries):
        started = time.perf_counter()
        selected, _ = optimized_community_search(int(query), embeddings, graph, w=args.w, device=str(device))
        pred, true = set(map(int, selected)), truths[labels[query]]
        hits = len(pred & true)
        precision = hits / len(pred) if pred else 0.
        recall = hits / len(true) if true else 0.
        f1 = 2 * hits / (len(pred) + len(true)) if pred or true else 0.
        union = len(pred | true)
        arr = adversarial_recovery_rate(pred, true, masked_nodes)
        mdr = sum(u in pred and v in pred for u, v in deleted_pairs) / len(deleted) if len(deleted) else 0.
        acs = adversarial_community_score(f1, arr, 0.) if len(deleted) else 0.
        results.append(dict(query=int(query), Precision=precision, Recall=recall, F1=f1,
                            Jaccard=hits / union if union else 0., ARR=arr, MDR=mdr, ACS=acs,
                            community_size=len(pred), seconds=time.perf_counter() - started))
        print(f'Query {i + 1}/{len(queries)}: F1={f1:.4f}', flush=True)
    keys = ['Precision', 'Recall', 'F1', 'Jaccard', 'ARR', 'MDR', 'ACS']
    summary = {key: dict(mean=float(np.mean([row[key] for row in results])),
                         std=float(np.std([row[key] for row in results]))) for key in keys}
    payload = dict(dataset=args.dataset, mask=args.mask, seed=args.seed, w=args.w,
                   protocol=data['manifest']['protocol'],
                   MDR_definition='EDA endpoint coverage proxy; unique deleted pairs with both endpoints predicted / deleted row count; added edges excluded',
                   ACS_definition='0.4*F1+0.4*ARR; intent alignment=0; all masking metrics zero if no deleted edges',
                   std_definition='population standard deviation across queries, not training seeds',
                   embedding_sha256=file_hash(output / 'PreEmb.npy'), summary=summary, per_query=results)
    write_json(output / 'metrics.json', payload)
    print('\nPrecision / Recall / F1 / Jaccard / 遮蔽恢复指标:')
    for key in keys:
        print('{}: {:.4f} ± {:.4f}'.format(key, summary[key]['mean'], summary[key]['std']))
    print('MDR 为 EDA 端点覆盖代理；ACS 意图对齐度=0。')
    print('Saved:', output / 'metrics.json')


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    data = load_inputs(args.dataset, args.mask, args.perturbed_data, args.base_data)
    queries = generate_queries(data['labels'], args.num_queries, args.query_seed)
    print('Input check OK:', args.dataset, args.mask, 'target nodes:', len(data['labels']),
          'type counts:', data['counts'].tolist(), 'queries:', len(queries), flush=True)
    print('Protocol: meta-path-only masking; full heterogeneous relation view retained.', flush=True)
    if args.stage == 'check':
        return
    device = torch.device(args.device)
    if device.type == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable; activate pyt2 or explicitly use --device cpu')
        torch.cuda.set_device(device)
    output = Path(args.output_root).resolve() / f'{args.dataset.lower()}_{args.mask}' / f'seed{args.seed}'
    if args.stage in ('run', 'train'):
        if output.exists() and any(output.iterdir()):
            raise FileExistsError(f'Run directory nonempty: {output}; use --stage evaluate or another --output_root')
        output.mkdir(parents=True, exist_ok=True)
        write_json(output / 'config.json', vars(args))
        write_json(output / 'manifest.json', data['manifest'])
        np.save(output / 'queries.npy', queries)
        np.save(output / 'labels.npy', data['labels'])
        train(data, args, output, device)
    else:
        saved = json.loads((output / 'manifest.json').read_text(encoding='utf-8'))
        if saved['source_sha256'] != data['manifest']['source_sha256']:
            raise ValueError('Source files changed since training; do not mix dataset versions')
        config = json.loads((output / 'config.json').read_text(encoding='utf-8'))
        if (config['num_queries'], config['query_seed']) != (args.num_queries, args.query_seed):
            raise ValueError('Use the saved training run query count and query_seed')
        state = json.loads((output / 'training_summary.json').read_text(encoding='utf-8'))
        if state['embedding_sha256'] != file_hash(output / 'PreEmb.npy'):
            raise ValueError('Embedding file changed since training')
    if args.stage in ('run', 'evaluate'):
        evaluate(data, args, output, device)


if __name__ == '__main__':
    main()
