"""Frozen-backbone query-ranking recovery; no labels or attack truth."""
import hashlib
import inspect
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from query_consistency import mask_relation, sample_candidates


def query_scores(z, q):
    z = F.normalize(z, dim=-1)
    return z @ z[int(q)]


def fuse(zs, alpha):
    r, n, heads = alpha.shape
    z = torch.stack(zs).reshape(r, n, heads, -1)
    return (z * alpha.unsqueeze(-1)).sum(0).reshape(n, -1)


def observed_features(x, zs, alpha, edges, query):
    """R x N x 5; features come strictly from the supplied student graph."""
    with torch.no_grad():
        q = int(query)
        attr = query_scores(x, q)
        base = query_scores(fuse(zs, alpha), q)
        features = []
        for r, (z, ei) in enumerate(zip(zs, edges)):
            degree = torch.bincount(ei[0], minlength=len(x)).to(x.dtype).log1p()
            degree = degree / degree.max().clamp_min(1)
            features.append(torch.stack([attr, query_scores(z, q), base, degree,
                                         alpha[r].mean(-1)], dim=-1))
        return torch.stack(features).detach()


class RelationRankingAdapter(nn.Module):
    def __init__(self, heads, bound=.25):
        super().__init__()
        if not 0 < bound <= 1:
            raise ValueError('adapter bound must be in (0,1]')
        self.bound = bound
        self.net = nn.Sequential(nn.Linear(5, 32), nn.ReLU(), nn.Linear(32, heads))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, zs, alpha, features, query):
        bias = self.bound * torch.tanh(self.net(features))
        mask = torch.ones_like(bias)
        mask[:, int(query)] = 0  # Preserve the query anchor.
        weights = alpha * torch.exp(bias * mask)
        weights = weights / weights.sum(0, keepdim=True).clamp_min(1e-12)
        return fuse(zs, weights), weights


def stable_pairs(teacher, weak, ids, min_gap=.02):
    pairs = torch.triu_indices(len(ids), len(ids), offset=1, device=ids.device)
    a, b = ids[pairs[0]], ids[pairs[1]]
    d, w = teacher[a]-teacher[b], weak[a]-weak[b]
    stable = (d.abs()>min_gap) & (w.abs()>min_gap) & (d*w>0)
    return a[stable], b[stable], d[stable].detach()


def pair_loss(scores, pairs, temperature=.2):
    a, b, target = pairs
    if not len(a):
        return scores.sum()*0
    prob = torch.sigmoid(target/temperature)
    entropy = -(prob*prob.clamp_min(1e-8).log() +
                (1-prob)*(1-prob).clamp_min(1e-8).log())
    return (F.binary_cross_entropy_with_logits(
        (scores[a]-scores[b])/temperature, prob, reduction='none')-entropy).mean()


def load_file(path):
    opts = {'weights_only': False} if 'weights_only' in inspect.signature(torch.load).parameters else {}
    return torch.load(path, map_location='cpu', **opts)


def source_config(path):
    config = load_file(path).get('config')
    if config is not None:
        return config
    # Historical immutable checkpoint predates configuration serialization.
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if digest != '093be153ce492f2468bbf67b9ee95387691588d9efcc836f029e5889aaa9a398':
        raise ValueError('Source checkpoint has no verifiable configuration')
    return dict(dataset='ACM', meta_path='all', sparsify_topk=50,
                relation_fusion='icra', perturbed_data='./data/ACM_masked/random')


def binding(source, x, edges, query_file):
    def digest(t):
        return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
    return dict(source_sha256=hashlib.sha256(Path(source).read_bytes()).hexdigest(),
                features=digest(x), edges=[digest(e) for e in edges],
                queries_sha256=hashlib.sha256(Path(query_file).read_bytes()).hexdigest())


def split_queries(n, excluded, seed, train_count, val_count):
    pool = np.setdiff1d(np.arange(n), np.asarray(excluded, dtype=np.int64))
    if train_count<1 or val_count<1 or len(pool)<train_count+val_count:
        raise ValueError('Insufficient distinct non-test queries for adapter train/validation')
    pool = np.random.RandomState(seed).permutation(pool)
    return pool[:train_count].tolist(), pool[train_count:train_count+val_count].tolist()


def run_ranking_stage(model, generator, x, edges, weights, source, query_file, output,
                      steps=200, seed=0, train_count=32, val_count=8, rate=.2, lr=.001,
                      bound=.25, load_only=False):
    """Teacher is frozen Gobs encoding, NOT a clean graph oracle.
    Select adapter using separate queries and synthetic ranking validation only.
    """
    enc = model.encoder
    if enc.feedback is not None or enc.relation_fusion!='icra':
        raise ValueError('Ranking stage requires ICRA without legacy evidence feedback')
    if not 0<rate<1 or steps<1 or lr<=0:
        raise ValueError('Invalid ranking-stage options')
    if not Path(query_file).is_file():
        raise ValueError('A pre-existing root query file is required')
    if not load_only and Path(output).exists():
        raise FileExistsError('Adapter output exists; choose new --rank_adapter_path or load it')
    if Path(output).resolve()==Path(source).resolve():
        raise ValueError('Adapter output must not overwrite source checkpoint')
    manifest = binding(source, x, edges, query_file)
    device = x.device
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        adapter = RelationRankingAdapter(enc.fusion.heads, bound).to(device)
    config = dict(steps=steps, seed=seed, train_count=train_count, val_count=val_count,
                  rate=rate, lr=lr, bound=bound, temperature=.2, min_gap=.02, clean_weight=.1)
    if load_only:
        saved = load_file(output)
        if saved['binding']!=manifest or saved['config']!=config:
            raise ValueError('Adapter source/data/query/config mismatch')
        adapter.load_state_dict(saved['adapter'])
        if saved['accepted']:
            enc.rank_adapter = adapter.eval()
        print('[rank-adapter] loaded', saved['metrics'], 'accepted=', saved['accepted'], flush=True)
        return saved['metrics']
    model.eval(); generator.eval()
    for p in model.parameters(): p.requires_grad_(False)
    for p in generator.parameters(): p.requires_grad_(False)
    excluded = np.loadtxt(query_file, dtype=np.int64, ndmin=1).reshape(-1)
    if np.any(excluded<0) or np.any(excluded>=len(x)):
        raise ValueError('Test query IDs are outside the observed graph')
    train_q, val_q = split_queries(len(x), excluded, seed, train_count, val_count)
    print(f'[rank-adapter] frozen source; train={len(train_q)} validation={len(val_q)}; '
          f'excluded test queries={len(set(excluded.tolist()))}', flush=True)

    def make_task(q, index):
        rng = torch.Generator().manual_seed(seed+100003+index)
        r = index % len(edges)
        masked, mw, weak, ww = list(edges), list(weights), list(edges), list(weights)
        masked[r], mw[r] = mask_relation(edges[r], weights[r], len(x), rate, rng)
        weak[r], ww[r] = mask_relation(edges[r], weights[r], len(x), min(rate/4,.05), rng)
        with torch.no_grad():
            intent = generator(x[q])
            tz, t, ta = enc.encode_per_relation(x, edges, weights, intent)
            _, w, _ = enc.encode_per_relation(x, weak, ww, intent)
            sz, _, sa = enc.encode_per_relation(x, masked, mw, intent)
            target = query_scores(t,q)
            ids = sample_candidates(target,q,128,rng)
            pairs = stable_pairs(target,query_scores(w,q),ids)
            sf = observed_features(x,sz,sa,masked,q)
            tf = observed_features(x,tz,ta,edges,q)
            return dict(q=q,z=[z.cpu() for z in sz],alpha=sa.cpu(),features=sf.cpu(),
                        clean_z=[z.cpu() for z in tz],clean_alpha=ta.cpu(),clean_features=tf.cpu(),
                        clean_scores=target.cpu(),pairs=tuple(v.cpu() for v in pairs))

    tasks = []
    for i,q in enumerate(train_q+val_q):
        tasks.append(make_task(q,i))
        count = len(tasks[-1]['pairs'][0])
        print(f'[rank-adapter] cached {i+1}/{len(train_q)+len(val_q)} q={q} stable_pairs={count}', flush=True)
    training = [t for t in tasks[:len(train_q)] if len(t['pairs'][0])]
    validation = [t for t in tasks[len(train_q):] if len(t['pairs'][0])]
    if not training or not validation:
        raise ValueError('No stable reference pairs; ranking correction is not identifiable')
    print(f'[rank-adapter] usable train={len(training)} validation={len(validation)}', flush=True)

    def evaluate_task(task, use_adapter):
        def move(v):
            if isinstance(v,(list,tuple)): return [move(a) for a in v]
            return v.to(device)
        zs, alpha, features = move(task['z']), move(task['alpha']), move(task['features'])
        q = task['q']
        z = adapter(zs,alpha,features,q)[0] if use_adapter else fuse(zs,alpha)
        recovery = pair_loss(query_scores(z,q),move(task['pairs']))
        cz, ca, cf = move(task['clean_z']), move(task['clean_alpha']), move(task['clean_features'])
        clean = adapter(cz,ca,cf,q)[0] if use_adapter else fuse(cz,ca)
        preservation = F.mse_loss(query_scores(clean,q),move(task['clean_scores']))
        return recovery,preservation

    def validate(use_adapter):
        with torch.no_grad():
            values = [tuple(float(v) for v in evaluate_task(t,use_adapter)) for t in validation]
        return np.asarray(values).mean(0).tolist()

    baseline = validate(False)
    opt = torch.optim.Adam(adapter.parameters(),lr=lr)
    best, accepted = baseline[0], False
    best_state = {k:v.detach().cpu().clone() for k,v in adapter.state_dict().items()}
    best_metrics = baseline
    for step in range(1,steps+1):
        opt.zero_grad()
        recovery,preservation = evaluate_task(training[(step-1)%len(training)],True)
        (recovery+.1*preservation).backward()
        torch.nn.utils.clip_grad_norm_(adapter.parameters(),1.)
        opt.step()
        if step%20==0 or step==steps:
            metrics = validate(True)
            objective = metrics[0]+.1*metrics[1]
            print(f'[rank-adapter] step={step} validation_KL={metrics[0]:.6g} '
                  f'clean_drift={metrics[1]:.6g} baseline_KL={baseline[0]:.6g}', flush=True)
            if objective<best-1e-8:
                best, accepted, best_metrics = objective, True, metrics
                best_state = {k:v.detach().cpu().clone() for k,v in adapter.state_dict().items()}
    adapter.load_state_dict(best_state)
    metrics = dict(baseline_KL=baseline[0], adapter_KL=best_metrics[0],
                   clean_score_mse=best_metrics[1], accepted=accepted)
    Path(output).parent.mkdir(parents=True,exist_ok=True)
    torch.save(dict(adapter=best_state,binding=manifest,config=config,accepted=accepted,
                    metrics=metrics,train_queries=train_q,val_queries=val_q),output)
    if accepted: enc.rank_adapter = adapter.eval()
    print('[rank-adapter]',metrics,'saved:',output,flush=True)
    return metrics
