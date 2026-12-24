
import os
import torch
import torch.nn.functional as F
import functools
import numpy as np
from abc import ABC, abstractmethod
from collections import deque
from torch import nn
from torch.optim import Adam
from tqdm import tqdm
from sklearn.metrics import f1_score
from evaluation_runtime import validate_search_inputs


def _deleted_endpoint_arr(pred, truth, mask_info):
    """Recall of deleted-edge endpoints within the true community (0..1).

    Matches the masked EDA baseline: duplicate edges/endpoints count once;
    added edges and S_plus do not define the recovery target.
    """
    deleted = mask_info.get('edges_deleted', [])
    endpoints = {int(node) for edge in deleted for node in edge}
    target = set(truth) & endpoints
    if not target:
        return None if _raw_mixed_metrics(mask_info) else 0.0
    return len(set(pred) & target) / len(target)


def _raw_mixed_metrics(mask_info):
    return bool(mask_info and (mask_info.get('mask_name') == 'raw_multi_mixed_del05_add05'
                              or mask_info.get('metric_protocol') == 'raw_union_v1'))


def _append_mask_metrics(accum, arr, f1, mask_info):
    if arr is not None:
        accum['ARR'].append(arr)
    if not _raw_mixed_metrics(mask_info):
        accum['MDR'].append(0.0)
        accum['ACS'].append(.4*f1 + .4*arr)


def _finish_mask_metrics(result, accum, mask_info):
    if _raw_mixed_metrics(mask_info):
        result.pop('mdr', None)
        result.pop('acs', None)
        result['arr'] = float(np.mean(accum['ARR']))*100 if accum['ARR'] else None
        result['arr_valid_queries'] = len(accum['ARR'])
        result['evaluated_queries'] = len(accum['F'])
        result['arr_scope'] = 'recall of true members incident to deleted union edges'


def format_mask_metrics(result, mask_info):
    if mask_info is None:
        return ''
    if _raw_mixed_metrics(mask_info):
        value = result.get('arr')
        text = 'N/A' if value is None else '%.2f' % value
        return ' ARR_union=%s(valid=%d/%d)' % (text, result['arr_valid_queries'], result['evaluated_queries'])
    return ' ARR=%.2f ACS=%.2f' % (result.get('arr',0.),result.get('acs',0.))


def _set_feedback_query(encoder_fn, query):
    encoder = getattr(encoder_fn, 'encoder', encoder_fn)
    if hasattr(encoder, 'set_distribution_query'):
        encoder.set_distribution_query(int(query))
    if hasattr(encoder, 'set_feedback_query'):
        encoder.set_feedback_query(int(query))


class AdversarialCommunityGenerator(object):
    """对抗社区生成器 (创新点四): 以可疑节点为种子, 在重构/对抗双视图下显式生成对抗社区候选。

    重构视图: 从 query + top-K 可疑节点出发做 radius-hop 扩展, 收集拓扑邻域候选。
    对抗视图: 在候选打分中显式加入异常先验 node_prior (来自四维异常打分), 使得
              拓扑可疑但语义/意图对齐的节点被优先纳入, 而不是被纯相似度 greedy 丢弃。

    输入: 查询节点 q, 可疑节点集合 suspicious_idx, 异常先验 node_prior, 邻接 adj, sims_q。
    输出: (community_set, score)。
    """

    def __init__(self, seed_topk=5, rec_radius=2, anomaly_boost=0.5, score_topk_ratio=1.5):
        self.seed_topk = max(1, int(seed_topk))
        self.rec_radius = max(1, int(rec_radius))
        self.anomaly_boost = max(0.0, float(anomaly_boost))
        self.score_topk_ratio = max(1.0, float(score_topk_ratio))

    def _select_suspicious_seeds(self, suspicious_idx, node_prior):
        suspicious_idx = np.asarray(suspicious_idx, dtype=np.int64).reshape(-1)
        if suspicious_idx.size == 0:
            return suspicious_idx
        if node_prior is not None:
            prior = np.asarray(node_prior, dtype=np.float64).reshape(-1)
            if prior.size >= suspicious_idx.size:
                sus_prior = prior[suspicious_idx]
                order = np.argsort(-sus_prior)
                k = min(self.seed_topk, suspicious_idx.size)
                return suspicious_idx[order[:k]]
        return suspicious_idx[:self.seed_topk]

    def _radius_expand(self, seeds, adj, exclude, radius):
        candidates = set()
        frontier = [int(s) for s in seeds]
        for _ in range(int(radius)):
            nxt = []
            for u in frontier:
                u = int(u)
                if u < 0 or u >= len(adj):
                    continue
                for v in adj[u]:
                    v = int(v)
                    if v not in candidates and v not in exclude:
                        candidates.add(v)
                        nxt.append(v)
            frontier = nxt
        return candidates

    def generate(self, q, suspicious_idx, node_prior, adj, sims_q):
        """生成对抗社区候选, 返回 (community_set, score)。"""
        q = int(q)
        if suspicious_idx is None or len(suspicious_idx) == 0:
            return set(), 0.0

        prior = None
        if node_prior is not None:
            prior = np.asarray(node_prior, dtype=np.float64).reshape(-1)
            if prior.size == 0:
                prior = None

        seeds = self._select_suspicious_seeds(suspicious_idx, prior)
        if seeds.size == 0:
            return set(), 0.0

        # 重构视图: 从 query + 可疑种子做 radius-hop 扩展
        rec_candidates = self._radius_expand([q] + seeds.tolist(), adj, {q}, self.rec_radius)
        rec_candidates.discard(q)
        if not rec_candidates:
            return set(), 0.0

        # 对抗视图: 用 sim + anomaly_boost * prior 联合打分, 让可疑但对齐的节点优先入选
        sims_q = np.asarray(sims_q, dtype=np.float64).reshape(-1)
        candidate_scores = {}
        for v in rec_candidates:
            v = int(v)
            sim_score = float(sims_q[v]) if v < sims_q.size else 0.0
            anomaly_score = float(prior[v]) if prior is not None and v < prior.size else 0.0
            candidate_scores[v] = sim_score + self.anomaly_boost * anomaly_score

        if not candidate_scores:
            return set(), 0.0
        items = sorted(candidate_scores.items(), key=lambda kv: -kv[1])
        topk = max(1, int(round(len(items) * min(1.0, self.score_topk_ratio))))
        topk = min(len(items), max(1, topk))
        community = set(int(v) for v, _ in items[:topk])
        community.add(q)
        score = float(sum(s for _, s in items[:topk]))
        return community, score


def get_split(num_samples: int, train_ratio: float = 0.1, test_ratio: float = 0.8):
    assert train_ratio + test_ratio < 1
    train_size = int(num_samples * train_ratio)
    test_size = int(num_samples * test_ratio)
    indices = torch.randperm(num_samples)
    return {
        'train': indices[:train_size],
        'valid': indices[train_size: num_samples - test_size],
        'test': indices[num_samples - test_size:]
    }


class LogisticRegression(nn.Module):
    def __init__(self, num_features, num_classes):
        super(LogisticRegression, self).__init__()
        self.fc = nn.Linear(num_features, num_classes)
        torch.nn.init.xavier_uniform_(self.fc.weight.data)

    def forward(self, x):
        z = self.fc(x)
        return z


class BaseEvaluator(ABC):
    @abstractmethod
    def evaluate(self, x: torch.FloatTensor, y: torch.LongTensor, split: dict) -> dict:
        pass

    def __call__(self, x: torch.FloatTensor, y: torch.LongTensor, split: dict) -> dict:
        for key in ['train', 'test', 'valid']:
            assert key in split

        result = self.evaluate(x, y, split)
        return result


class LREvaluator(BaseEvaluator):
    def __init__(self, num_epochs: int = 5000, learning_rate: float = 0.01,
                 weight_decay: float = 0.0, test_interval: int = 20):
        self.num_epochs = num_epochs
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.test_interval = test_interval

    def evaluate(self, x: torch.FloatTensor, y: torch.LongTensor, split: dict):
        device = x.device
        x = x.detach().to(device)
        input_dim = x.size()[1]
        y = y.to(device)
        num_classes = y.max().item() + 1
        classifier = LogisticRegression(input_dim, num_classes).to(device)
        optimizer = Adam(classifier.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)
        output_fn = nn.LogSoftmax(dim=-1)
        criterion = nn.NLLLoss()

        best_val_acc = 0
        best_test_acc = 0
        best_test_micro = 0
        best_test_macro = 0
        best_epoch = 0

        with tqdm(total=self.num_epochs, desc='(LR)',
                  bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}{postfix}]') as pbar:
            for epoch in range(self.num_epochs):
                classifier.train()
                optimizer.zero_grad()

                output = classifier(x[split['train']])
                loss = criterion(output_fn(output), y[split['train']])

                loss.backward()
                optimizer.step()

                if (epoch + 1) % self.test_interval == 0:
                    classifier.eval()
                    y_test = y[split['test']].detach().cpu().numpy()
                    y_pred = classifier(x[split['test']]).argmax(-1).detach().cpu().numpy()
                    test_micro = f1_score(y_test, y_pred, average='micro')
                    test_macro = f1_score(y_test, y_pred, average='macro')
                    test_acc = (y_test == y_pred).mean()

                    y_val = y[split['valid']].detach().cpu().numpy()
                    y_pred = classifier(x[split['valid']]).argmax(-1).detach().cpu().numpy()
                    val_acc = (y_val == y_pred).mean()

                    if val_acc > best_val_acc:
                        best_val_acc = val_acc
                        best_test_acc = test_acc
                        best_test_micro = test_micro
                        best_test_macro = test_macro
                        best_epoch = epoch

                    pbar.set_postfix({'best test ACC': best_test_acc, 'F1Mi': best_test_micro, 'F1Ma': best_test_macro})
                    pbar.update(self.test_interval)

        return {
            'micro_f1': best_test_micro,
            'macro_f1': best_test_macro,
            'acc': best_test_acc,
        }

def repeat(n_times):
    def decorator(f):
        @functools.wraps(f)
        def wrapper(*args, **kwargs):
            results = [f(*args, **kwargs) for _ in range(n_times)]
            statistics = {}
            for key in results[0].keys():
                values = [r[key] for r in results]
                statistics[key] = {
                    'mean': np.mean(values),
                    'std': np.std(values)}
            print_statistics(statistics, f.__name__)
            return statistics
        return wrapper
    return decorator

def prob_to_one_hot(y_pred):
    ret = np.zeros(y_pred.shape, bool)
    indices = np.argmax(y_pred, axis=1)
    for i in range(y_pred.shape[0]):
        ret[i][indices[i]] = True
    return ret

def print_statistics(statistics, function_name):
    print(f'(E) | {function_name}:', end=' ')
    for i, key in enumerate(statistics.keys()):
        mean = statistics[key]['mean']
        std = statistics[key]['std']
        print(f'{key}={mean:.4f}+-{std:.4f}', end='')
        if i != len(statistics.keys()) - 1:
            print(',', end=' ')
        else:
            print()
            
def label_classification(embeddings, data, dataset_name, ratio = 0.1, test_repeat = 10):
    y = data.y

    # 过滤掉标签为 -1 的节点（不属于任何社区）
    valid_mask = y >= 0
    valid_indices = torch.where(valid_mask)[0]
    num_valid = valid_indices.size(0)

    if num_valid == 0:
        print("Warning: No valid labels found, skipping node classification")
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

    # 只使用有效标签的节点
    y_valid = y[valid_indices]
    embeddings_valid = embeddings[valid_indices]

    micro_f1 = torch.zeros(test_repeat)
    macro_f1 = torch.zeros(test_repeat)
    acc= torch.zeros(test_repeat)
    for num in range(test_repeat):
        split = get_split(num_valid, train_ratio = 0.1, test_ratio = 0.8)
        logreg = LREvaluator(num_epochs=20000)
        result = logreg.evaluate(embeddings_valid, y_valid, split)
        micro_f1[num]= result['micro_f1']
        macro_f1[num]= result['macro_f1']
        acc[num]= result['acc']
    print('micro_f1:', micro_f1.mean().item(),'std:', micro_f1.std().item())
    print('macro_f1:', macro_f1.mean().item(),'std:', macro_f1.std().item())
    print('accuracy:', acc.mean().item(),'std:', acc.std().item())
    print(f'(Used {num_valid} valid nodes out of {y.size(0)} total)')
    return micro_f1.mean().item()*100, micro_f1.std().item()*100, macro_f1.mean().item()*100, macro_f1.std().item()*100, acc.mean().item()*100, acc.std().item()*100


def _boost_multiplier(node_boost, boost_factor, N):
    """把可疑分 [0,1] 转成相似度乘子: 满分节点 ×boost_factor, 零分 ×1。"""
    if node_boost is None:
        return None
    nb = node_boost.detach().cpu().numpy() if hasattr(node_boost, 'detach') \
        else np.asarray(node_boost)
    nb = nb.astype(np.float64)
    rng = nb.max() - nb.min()
    nb = (nb - nb.min()) / (rng + 1e-8)
    return 1.0 + (boost_factor - 1.0) * nb


def _apply_query_boost(scores, multiplier, query, mode='legacy'):
    """Optional query-relative gate; uses scores only, never labels/mask truth.

    The upper half of positive similarities may receive a boost. The query
    score is the anchor, bounding the bonus by remaining similarity headroom.
    This is a ranking heuristic, not a calibrated membership probability.
    """
    if mode not in ('legacy', 'query_gate'):
        raise ValueError('Unknown suspicious boost mode: ' + str(mode))
    if multiplier is None:
        return scores
    if mode == 'legacy':
        return scores * multiplier
    s = np.asarray(scores, dtype=np.float64)
    m = np.asarray(multiplier, dtype=np.float64)
    if s.ndim != 1 or m.shape != s.shape:
        raise ValueError('Query scores and boost multipliers must be aligned vectors')
    if not np.isfinite(s).all() or not np.isfinite(m).all():
        raise ValueError('Query scores and boost multipliers must be finite')
    if np.any(m < 1.):
        raise ValueError('query_gate requires suspicious_boost >= 1')
    q = int(query)
    if not 0 <= q < len(s):
        raise ValueError('Query index out of range')
    if len(s) < 2:
        return s.copy()
    background = np.delete(s, q)
    floor = max(0., float(np.median(background)))
    anchor = float(s[q])
    if anchor <= floor + 1e-8:
        return s.copy()
    gate = np.clip((s - floor) / (anchor - floor), 0., 1.)
    headroom = np.maximum(anchor - s, 0.)
    bonus = np.maximum(s, 0.) * (m - 1.) * gate
    # Smooth bound avoids making many candidates tie exactly with the query.
    bonus = headroom * bonus / (headroom + bonus + 1e-12)
    out = s + bonus
    out[q] = s[q]
    return out


def _prepare_node_prior(node_prior, N):
    if node_prior is None:
        return None
    prior = node_prior.detach().cpu().numpy() if hasattr(node_prior, 'detach') \
        else np.asarray(node_prior)
    prior = prior.astype(np.float64).reshape(-1)
    if prior.size != N:
        return None
    return _minmax_norm(prior)


def build_fixed_queries(data, num_queries=40, seed=0, query_file=None):
    """构建/加载一组固定查询节点, 用于跨配置(GCN vs HII)可复现对比 (对齐 CLUHCS 40 查询协议)。

    优先从 query_file 读取(每行一个节点 id); 文件不存在时按类别分层采样
    num_queries 个节点并写入 query_file, 之后所有配置都复用同一组查询。
    """
    y = data.y.detach().cpu().numpy()
    N = len(y)
    a =1
    if query_file is not None and os.path.exists(query_file):
        with open(query_file) as f:
            q = [int(line.strip()) for line in f if line.strip()]
        print(f"[query] 载入固定查询 {len(q)} 个 <- {query_file}")
        return np.array(q)

    rng = np.random.default_rng(seed)
    labels = np.unique(y)
    per = max(1, num_queries // len(labels))
    chosen = []
    for lb in labels:
        idx = np.where(y == lb)[0]
        take = min(per, len(idx))
        chosen.extend(rng.choice(idx, size=take, replace=False).tolist())
    if len(chosen) < num_queries:
        remaining = np.setdiff1d(np.arange(N), np.array(chosen))
        extra = rng.choice(remaining,
                           size=min(num_queries - len(chosen), len(remaining)),
                           replace=False)
        chosen.extend(extra.tolist())
    chosen = np.array(chosen[:num_queries])

    if query_file is not None:
        os.makedirs(os.path.dirname(query_file) or '.', exist_ok=True)
        with open(query_file, 'w') as f:
            for q in chosen:
                f.write(f"{int(q)}\n")
        print(f"[query] 生成固定查询 {len(chosen)} 个 (分层采样) -> {query_file}")
    return chosen


def community_search(embeddings, data, topk=(10, 20, 50), num_queries=None, seed=0,
                     node_boost=None, boost_factor=1.5, queries=None):
    """
    基于嵌入的社区搜索评估 (Precision / Recall / F1 / Jaccard)。

    协议: 对每个查询节点 q, 按嵌入余弦相似度取 top-k 节点作为预测社区 Cq,
    与 q 同标签的节点集合作为真实社区 Ct, 比较两个集合。

    topk 中可包含字符串 'oracle', 表示 k = |Ct| (每个查询自适应)。

    Args:
        embeddings: [N, D] 节点嵌入
        data: 含 data.y 标签
        topk: 评估的 k 值列表, 支持整数或 'oracle'
        num_queries: 采样的查询节点数; None 表示用全部节点作为查询
        seed: 查询采样随机种子
    Returns:
        dict: {k: {'precision','recall','f1','jaccard'}} (百分比)
    """
    y = data.y.detach().cpu().numpy()
    emb = F.normalize(embeddings.detach().cpu(), dim=-1)
    N = emb.shape[0]

    if queries is not None:
        queries = np.asarray(queries)
    elif num_queries is None or num_queries >= N:
        queries = np.arange(N)
    else:
        rng = np.random.default_rng(seed)
        queries = rng.choice(N, size=num_queries, replace=False)

    sims = (emb @ emb.t()).numpy()

    mult = _boost_multiplier(node_boost, boost_factor, N)
    if mult is not None:
        sims = sims * mult[None, :]      # 对可疑候选节点的相似度加权

    # 预计算每个标签的节点集合 (避免每次查询重复 np.where)
    label_sets = {}
    for label in np.unique(y):
        label_sets[label] = set(np.where(y == label)[0].tolist())

    adv_nodes = _extract_adversarial_nodes(data)

    results = {}
    for k in topk:
        P, R, Fm, J = [], [], [], []
        AP, AR, AF, AJ, AE = [], [], [], [], []
        for q in queries:
            truth = label_sets[y[q]].copy()
            truth.discard(int(q))
            if len(truth) == 0:
                continue

            actual_k = len(truth) if k == 'oracle' else k

            order = np.argsort(-sims[q])
            order = order[order != q][:actual_k]
            pred = set(order.tolist())

            inter = len(pred & truth)
            union = len(pred | truth)
            p = inter / len(pred) if len(pred) > 0 else 0.0
            r = inter / len(truth)
            f = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
            j = inter / union if union > 0 else 0.0
            P.append(p); R.append(r); Fm.append(f); J.append(j)

            adv = _adversarial_metrics(pred, adv_nodes, N)
            if adv is not None:
                AP.append(adv['precision'])
                AR.append(adv['recall'])
                AF.append(adv['f1'])
                AJ.append(adv['jaccard'])
                AE.append(adv['enrichment'])

        k_label = 'oracle' if k == 'oracle' else str(k)
        results[k] = {
            'precision': float(np.mean(P)) * 100,
            'recall': float(np.mean(R)) * 100,
            'f1': float(np.mean(Fm)) * 100,
            'jaccard': float(np.mean(J)) * 100,
            'adv_precision': float(np.mean(AP)) * 100 if AP else 0.0,
            'adv_recall': float(np.mean(AR)) * 100 if AR else 0.0,
            'adv_f1': float(np.mean(AF)) * 100 if AF else 0.0,
            'adv_jaccard': float(np.mean(AJ)) * 100 if AJ else 0.0,
            'adv_enrichment': float(np.mean(AE)) if AE else 0.0,
        }
        adv_extra = ''
        if AP:
            adv_extra = (f" AdvP={results[k]['adv_precision']:.2f}"
                         f" AdvR={results[k]['adv_recall']:.2f}"
                         f" AdvF={results[k]['adv_f1']:.2f}"
                         f" AdvEn={results[k]['adv_enrichment']:.2f}")
        print(f'[CS] k={k_label:<7s} '
              f"P={results[k]['precision']:.2f} "
              f"R={results[k]['recall']:.2f} "
              f"F1={results[k]['f1']:.2f} "
              f"Jaccard={results[k]['jaccard']:.2f}{adv_extra}")
    return results


def _cs_edge_index(data):
    """社区搜索用的邻接来源: 优先全量合并图 cs_edge_index (含 PSP 等稠密路径),
    退化到 data.edge_index。让贪婪/AC 扩展能走到同主题社区, 而非只走默认稀疏路径。"""
    return getattr(data, 'cs_edge_index', None) if getattr(
        data, 'cs_edge_index', None) is not None else data.edge_index


def _build_adj_list(edge_index, num_nodes):
    """从 edge_index(评估时为双向边)构建邻接表 list[set[int]],去自环。"""
    adj = [set() for _ in range(num_nodes)]
    ei = edge_index.detach().cpu().numpy()
    for s, d in zip(ei[0].tolist(), ei[1].tolist()):
        if s != d:
            adj[s].add(d)
            adj[d].add(s)
    return adj


def _extract_adversarial_nodes(data):
    """从扰动数据中提取被攻击/扰动的节点集合。"""
    info = getattr(data, 'pert_info', None)
    if not isinstance(info, dict):
        return None
    pert_nodes = info.get('pert_nodes', None)
    if pert_nodes is None:
        pert_nodes = getattr(data, 'perturbed_nodes', None)
    if pert_nodes is None:
        pert_nodes = getattr(data, 'adv_nodes', None)
    if pert_nodes is None:
        return None
    pert_nodes = np.asarray(pert_nodes, dtype=np.int64).reshape(-1)
    if pert_nodes.size == 0:
        return None
    pert_nodes = np.unique(pert_nodes)
    return set(int(x) for x in pert_nodes.tolist())


def _adversarial_metrics(pred, adv_nodes, num_nodes):
    """计算对抗信息挖掘指标。"""
    if adv_nodes is None or len(adv_nodes) == 0:
        return None
    pred = set(int(x) for x in pred)
    adv_nodes = set(int(x) for x in adv_nodes)
    inter = len(pred & adv_nodes)
    union = len(pred | adv_nodes)
    p = inter / len(pred) if len(pred) > 0 else 0.0
    r = inter / len(adv_nodes) if len(adv_nodes) > 0 else 0.0
    f = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    j = inter / union if union > 0 else 0.0
    enrich = 0.0
    if num_nodes > 0 and len(pred) > 0 and len(adv_nodes) > 0:
        base = len(adv_nodes) / float(num_nodes)
        enrich = (p / base) if base > 0 else 0.0
    return {
        'precision': p * 100.0,
        'recall': r * 100.0,
        'f1': f * 100.0,
        'jaccard': j * 100.0,
        'enrichment': enrich,
    }


def _merge_metric_lists(accum, metrics, prefix='A'):
    if metrics is None:
        return
    accum[f'{prefix}P'].append(metrics['precision'])
    accum[f'{prefix}R'].append(metrics['recall'])
    accum[f'{prefix}F'].append(metrics['f1'])
    accum[f'{prefix}J'].append(metrics['jaccard'])
    accum[f'{prefix}E'].append(metrics['enrichment'])


def _limit_hse_pool(cand_arr, scores, pool_size):
    pool_size = int(pool_size)
    if pool_size <= 0 or cand_arr.size <= pool_size:
        return cand_arr, scores
    top_idx = np.argpartition(-scores, pool_size - 1)[:pool_size]
    top_idx = top_idx[np.argsort(-scores[top_idx])]
    return cand_arr[top_idx], scores[top_idx]


def _adaptive_greedy_max_size(q, sims_q, adj, greedy_max_size,
                              greedy_adaptive_cap_alpha=0.0,
                              greedy_adaptive_cap_floor=0,
                              greedy_init_seed_size=1):
    base_cap = max(0, int(greedy_max_size))
    if base_cap <= 0:
        return 0
    alpha = max(0.0, float(greedy_adaptive_cap_alpha))
    floor = max(0, int(greedy_adaptive_cap_floor))
    if alpha <= 0:
        return base_cap
    sims = np.asarray(sims_q, dtype=np.float64)
    if sims.size == 0:
        return max(1, min(base_cap, max(floor, int(greedy_init_seed_size))))
    avg = float(sims.mean())
    std = float(sims.std())
    if std <= 1e-12:
        support_hits = int(np.count_nonzero(sims >= avg))
    else:
        support_hits = int(np.count_nonzero(sims >= avg + 0.5 * std))
    q_deg = len(adj[int(q)]) if adj is not None and 0 <= int(q) < len(adj) else 0
    support = support_hits + int(np.ceil(np.log1p(max(1, q_deg))))
    dynamic_cap = int(round(floor + alpha * support))
    dynamic_cap = max(floor, dynamic_cap, int(greedy_init_seed_size))
    return min(base_cap, dynamic_cap)


def _minmax_norm(values):
    values = values.astype(np.float64, copy=False)
    span = float(values.max() - values.min()) if values.size > 0 else 0.0
    if span <= 1e-12:
        return np.zeros_like(values, dtype=np.float64)
    return (values - values.min()) / span


def _hse_candidate_scores(q, cand_arr, visited, adj, community_halo,
                          high_order_beta=0.0, comm_cohesion_beta=0.0,
                          boundary_gamma=0.0, comm_direct_beta=0.0,
                          normalize=False):
    if (high_order_beta <= 0 and comm_cohesion_beta <= 0
            and boundary_gamma <= 0 and comm_direct_beta <= 0):
        return None
    q_nbrs = adj[int(q)]
    q_deg = max(1, len(q_nbrs))
    visited_set = visited if isinstance(visited, set) else set(visited)
    reach_vals = np.zeros(cand_arr.size, dtype=np.float64)
    direct_vals = np.zeros(cand_arr.size, dtype=np.float64)
    cohesion_vals = np.zeros(cand_arr.size, dtype=np.float64)
    boundary_vals = np.zeros(cand_arr.size, dtype=np.float64)
    for i, c in enumerate(cand_arr):
        c = int(c)
        c_nbrs = adj[c]
        c_deg = max(1, len(c_nbrs))
        if high_order_beta > 0:
            reach_vals[i] = len(q_nbrs & c_nbrs) / np.sqrt(q_deg * c_deg)
        if comm_direct_beta > 0:
            direct_vals[i] = len(c_nbrs & visited_set) / c_deg
        if comm_cohesion_beta > 0:
            cohesion_vals[i] = len(c_nbrs & community_halo) / c_deg
        if boundary_gamma > 0:
            boundary_vals[i] = len(c_nbrs - community_halo - visited_set) / c_deg
    if normalize:
        if high_order_beta > 0:
            reach_vals = _minmax_norm(reach_vals)
        if comm_direct_beta > 0:
            direct_vals = _minmax_norm(direct_vals)
        if comm_cohesion_beta > 0:
            cohesion_vals = _minmax_norm(cohesion_vals)
        if boundary_gamma > 0:
            boundary_vals = _minmax_norm(boundary_vals)
    scores = np.zeros(cand_arr.size, dtype=np.float64)
    scores += high_order_beta * reach_vals
    scores += comm_direct_beta * direct_vals
    scores += comm_cohesion_beta * cohesion_vals
    scores -= boundary_gamma * boundary_vals
    return scores


def _recall_expand_community(q, comm, sims_q, adj, max_add=0, pool_size=0,
                             min_sim=None, high_order_beta=0.0,
                             comm_direct_beta=0.0, comm_cohesion_beta=0.0,
                             boundary_gamma=0.0, hse_normalize=False,
                             node_prior=None, anomaly_alpha=0.0,
                             max_size=0):
    max_add = max(0, int(max_add))
    max_size = max(0, int(max_size))
    anomaly_alpha = max(0.0, float(anomaly_alpha))
    if node_prior is not None:
        node_prior = node_prior.detach().cpu().numpy() if hasattr(node_prior, 'detach') else np.asarray(node_prior)
        node_prior = np.asarray(node_prior, dtype=np.float64).reshape(-1)

    if max_add <= 0 or not comm:
        return comm
    comm = set(int(v) for v in comm)
    if max_size > 0 and len(comm) >= max_size:
        return comm
    frontier = set()
    for v in comm:
        frontier.update(adj[v])
    frontier.difference_update(comm)
    if not frontier:
        return comm
    cand_arr = np.array(list(frontier), dtype=np.int64)
    scores = sims_q[cand_arr].astype(np.float64, copy=True)
    if min_sim is not None:
        keep = scores >= float(min_sim)
        cand_arr = cand_arr[keep]
        scores = scores[keep]
        if cand_arr.size == 0:
            return comm
    cand_arr, scores = _limit_hse_pool(cand_arr, scores, pool_size)
    community_halo = set(comm)
    for v in comm:
        community_halo.update(adj[v])
    hse_scores = _hse_candidate_scores(
        q, cand_arr, comm, adj, community_halo,
        high_order_beta, comm_cohesion_beta, boundary_gamma,
        comm_direct_beta, normalize=hse_normalize)
    if hse_scores is not None:
        scores = scores + hse_scores
    if node_prior is not None and anomaly_alpha > 0:
        scores = scores + anomaly_alpha * node_prior[cand_arr]
    score_floor = float(min_sim) if min_sim is not None else float('-inf')
    if scores.size > 0:
        score_floor = max(score_floor, float(scores.mean() + 0.25 * scores.std()))
        keep = scores >= score_floor
        cand_arr = cand_arr[keep]
        scores = scores[keep]
        if cand_arr.size == 0:
            return comm
    remaining = max_add if max_size <= 0 else max(0, max_size - len(comm))
    take = min(max_add, remaining, cand_arr.size)
    if take <= 0:
        return comm
    chosen_idx = np.argpartition(-scores, take - 1)[:take]
    chosen_idx = chosen_idx[np.argsort(-scores[chosen_idx])]
    comm.update(int(cand_arr[i]) for i in chosen_idx)
    return comm


def _search_objective(score_sum, size, avg, w, balance_alpha=0.,
                      size_penalty=0., prior_sum=0., anomaly_alpha=0.):
    """Shared scalar/vector objective for trace selection and pruning."""
    return ((score_sum - size * avg) / (size ** w)
            + max(0., float(balance_alpha)) * (score_sum / size)
            - size_penalty * size + anomaly_alpha * (prior_sum / size))


def _query_connected(nodes, adj, query):
    """Connectivity includes the anchor even when evaluation excludes it."""
    if query not in nodes:
        return False
    seen, stack = {query}, [query]
    while stack:
        new = (adj[stack.pop()] & nodes) - seen
        seen.update(new)
        stack.extend(new)
        if len(seen) == len(nodes):
            return True
    return len(seen) == len(nodes)


def _prune_community_edges(q, comm, sims_q, adj, avg, w,
                           max_remove=2, prune_pool_size=32,
                           min_size=1, min_gain_tol=0.0,
                           size_penalty=0.0, node_prior=None,
                           anomaly_alpha=0.0, max_size=0,
                           balance_alpha=0.0, preserve_connected=False):
    """轻量后处理: 只删掉最边缘、最不划算的少量节点。"""
    comm = set(int(v) for v in comm)
    q = int(q)
    max_remove = max(0, int(max_remove))
    prune_pool_size = max(0, int(prune_pool_size))
    min_size = max(1, int(min_size))
    min_gain_tol = max(0.0, float(min_gain_tol))
    size_penalty = max(0.0, float(size_penalty))
    max_size = max(0, int(max_size))
    anomaly_alpha = max(0.0, float(anomaly_alpha))
    if node_prior is not None:
        node_prior = node_prior.detach().cpu().numpy() if hasattr(node_prior, 'detach') else np.asarray(node_prior)
        node_prior = np.asarray(node_prior, dtype=np.float64).reshape(-1)
    if max_size > 0:
        min_size = min(min_size, max_size)
    if max_remove <= 0 or len(comm) <= min_size:
        return comm
    if preserve_connected and not _query_connected(comm, adj, q):
        raise ValueError('Connected pruning requires a connected community containing the query')

    for _ in range(max_remove):
        if len(comm) <= min_size:
            break
        base_sum = float(sum(float(sims_q[v]) for v in comm))
        base_n = len(comm)
        base_density = (base_sum - base_n * float(avg)) / (base_n ** float(w))
        base_prior_sum = 0.0
        if node_prior is not None and anomaly_alpha > 0:
            base_prior_sum = float(sum(float(node_prior[v]) for v in comm))
        base_score = base_density + anomaly_alpha * (base_prior_sum / base_n if base_n > 0 else 0.0) - size_penalty * base_n
        if preserve_connected:
            base_score = _search_objective(base_sum, base_n, avg, w,
                balance_alpha, size_penalty, base_prior_sum, anomaly_alpha)
        force_shrink = max_size > 0 and len(comm) > max_size

        cand_nodes = [v for v in comm if v != q]
        if not cand_nodes:
            break

        if prune_pool_size > 0 and len(cand_nodes) > prune_pool_size:
            support = []
            for v in cand_nodes:
                deg = max(1, len(adj[v]))
                inside = len(adj[v] & comm)
                support.append((inside / deg, float(sims_q[v]), v))
            support.sort(key=lambda x: (x[0], x[1]))
            cand_nodes = [v for _, _, v in support[:prune_pool_size]]

        best_node = None
        best_score = base_score
        forced_node = None
        forced_score = -np.inf
        ranked_removals = []
        for v in cand_nodes:
            new_n = base_n - 1
            if new_n < min_size:
                continue
            new_sum = base_sum - float(sims_q[v])
            new_density = (new_sum - new_n * float(avg)) / (new_n ** float(w))
            new_prior = base_prior_sum - float(node_prior[v]) if node_prior is not None and anomaly_alpha > 0 else 0.0
            new_score = new_density + anomaly_alpha * (new_prior / new_n if new_n > 0 else 0.0) - size_penalty * new_n
            if preserve_connected:
                new_score = _search_objective(new_sum, new_n, avg, w,
                    balance_alpha, size_penalty, new_prior, anomaly_alpha)
                if new_score > base_score + min_gain_tol:
                    ranked_removals.append((float(new_score), int(v)))
                continue
            if new_score > best_score + min_gain_tol:
                best_score = new_score
                best_node = v
            if force_shrink and new_score > forced_score:
                forced_score = new_score
                forced_node = v

        if preserve_connected:
            # Check only improving candidates, best first; stop at first valid
            # removal. Avoid a full graph traversal for every pool member.
            for _, v in sorted(ranked_removals, key=lambda item: (-item[0], item[1])):
                if _query_connected(comm - {v}, adj, q):
                    best_node = v
                    break
            if best_node is None:
                break
        if best_node is None:
            if not force_shrink or forced_node is None:
                break
            best_node = forced_node

        comm.remove(best_node)

    return comm


def _bfs_farthest(start, node_set, adj):
    """从 start 出发在 node_set 诱导子图上 BFS,返回 (最远节点, 最远距离)。"""
    dist = {start: 0}
    q = deque([start])
    farthest, max_d = start, 0
    while q:
        u = q.popleft()
        for nb in adj[u]:
            if nb in node_set and nb not in dist:
                dist[nb] = dist[u] + 1
                q.append(nb)
                if dist[nb] > max_d:
                    max_d = dist[nb]
                    farthest = nb
    return farthest, max_d


def _community_density(comm, sims_q):
    """社区内部平均相似度: 成员对 query 的 sims 均值。"""
    if not comm:
        return 0.0
    total = 0.0
    n = 0
    for v in comm:
        v = int(v)
        if 0 <= v < len(sims_q):
            total += float(sims_q[v])
            n += 1
    return total / max(1, n)


def _structure_metrics(nodes, adj, total_vol):
    """社区结构质量: density / conductance / diameter(纯 Python,无外部依赖)。"""
    node_set = set(int(v) for v in nodes)
    n = len(node_set)
    if n <= 1:
        return 0.0, 0.0, 0.0

    internal_ends = 0
    boundary = 0
    vol_in = 0
    for v in node_set:
        vol_in += len(adj[v])
        for nb in adj[v]:
            if nb in node_set:
                internal_ends += 1
            else:
                boundary += 1
    m = internal_ends // 2
    density = 2.0 * m / (n * (n - 1))

    vol_out = total_vol - vol_in
    denom = min(vol_in, vol_out)
    conductance = boundary / denom if denom > 0 else 0.0

    # 双向 BFS 近似直径: 任取一点 → BFS 找最远点 u → 从 u 再 BFS 找最远距离
    seed = next(iter(node_set))
    u, _ = _bfs_farthest(seed, node_set, adj)
    _, diameter = _bfs_farthest(u, node_set, adj)

    return density, conductance, float(diameter)


def _greedy_one(q, sims_q, avg, adj, w, max_iter):
    """对单个查询节点做贪心 frontier 扩展,密度峰值停止,返回社区节点 set。"""
    q = int(q)
    visited = {q}
    frontier = set(adj[q]) - visited
    cur_sum = float(sims_q[q])

    best_density = -np.inf
    best_comm = set(visited)

    for _ in range(max_iter):
        if not frontier:
            break
        cand_arr = np.array(list(frontier))
        scores = sims_q[cand_arr]
        best_node = int(cand_arr[np.argmax(scores)])

        visited.add(best_node)
        frontier.discard(best_node)
        cur_sum += float(sims_q[best_node])
        frontier.update(adj[best_node] - visited)

        c = len(visited)
        density = (cur_sum - c * avg) / (c ** w)
        if density > best_density:
            best_density = density
            best_comm = set(visited)
        else:
            break
    return best_comm


def _greedy_expand_trace(q, sims_q, adj, max_iter,
                         frontier_batch_size=1, connectivity_boost=0.0,
                         init_seed_size=1, init_seed_hops=1,
                         init_seed_conn_beta=0.3,
                         init_seed_min_sim=None,
                         hse_high_order_beta=0.0,
                         hse_comm_cohesion_beta=0.0,
                         hse_boundary_gamma=0.0,
                         hse_pool_size=0,
                         hse_comm_direct_beta=0.0,
                         hse_normalize=False,
                         hse_density=False,
                         early_stop_w=None,
                         early_stop_avg=None,
                         early_stop_patience=0,
                         early_stop_min_gain_tol=0.0,
                         early_stop_min_size=1,
                         size_penalty=0.0,
                         balance_alpha=0.0,
                         node_prior=None,
                         anomaly_alpha=0.0,
                         max_size=0):
    """
    单次贪心扩展: 从 frontier 中按相似度/结构连接度选择节点, 记录累计 sim 和。
    HSE: 高阶可达 + 社区凝聚 + 边界惩罚 可选加入候选排序。
    """
    q = int(q)
    frontier_batch_size = max(1, int(frontier_batch_size))
    connectivity_boost = max(0.0, float(connectivity_boost))
    init_seed_size = max(1, int(init_seed_size))
    init_seed_hops = max(1, int(init_seed_hops))
    init_seed_conn_beta = max(0.0, float(init_seed_conn_beta))
    hse_high_order_beta = max(0.0, float(hse_high_order_beta))
    hse_comm_cohesion_beta = max(0.0, float(hse_comm_cohesion_beta))
    hse_boundary_gamma = max(0.0, float(hse_boundary_gamma))
    hse_pool_size = max(0, int(hse_pool_size))
    hse_comm_direct_beta = max(0.0, float(hse_comm_direct_beta))
    hse_normalize = bool(hse_normalize)
    hse_density = bool(hse_density)
    balance_alpha = max(0.0, float(balance_alpha))
    size_penalty = max(0.0, float(size_penalty))
    max_size = max(0, int(max_size))
    anomaly_alpha = max(0.0, float(anomaly_alpha))
    if node_prior is not None:
        node_prior = node_prior.detach().cpu().numpy() if hasattr(node_prior, 'detach') else np.asarray(node_prior)
        node_prior = np.asarray(node_prior, dtype=np.float64).reshape(-1)
    use_hse = (hse_high_order_beta > 0 or hse_comm_cohesion_beta > 0
               or hse_boundary_gamma > 0 or hse_comm_direct_beta > 0)
    visited = {q}
    frontier = set(adj[q]) - visited
    cur_sum = float(sims_q[q])

    node_order = [q]
    cum_sims = [cur_sum]
    added = 0
    community_halo = set(adj[q]) | {q} if use_hse else None
    use_early_stop = early_stop_w is not None and early_stop_avg is not None
    early_stop_patience = max(0, int(early_stop_patience))
    early_stop_min_gain_tol = max(0.0, float(early_stop_min_gain_tol))
    early_stop_min_size = max(1, int(early_stop_min_size))
    if max_size > 0:
        early_stop_min_size = min(early_stop_min_size, max_size)
    early_best_score = None
    early_bad_steps = 0

    def _utility_map(cand_arr, scores):
        if not hse_density:
            return {}
        raw_scores = sims_q[cand_arr].astype(np.float64, copy=False)
        adjust = scores.astype(np.float64, copy=False) - raw_scores
        adjust = adjust - float(adjust.mean()) if adjust.size > 0 else adjust
        utilities = raw_scores + adjust
        return {int(c): float(u) for c, u in zip(cand_arr.tolist(), utilities.tolist())}

    def _node_utility(node, utilities):
        if not hse_density:
            return float(sims_q[node])
        return float(utilities.get(int(node), sims_q[node]))

    def _should_stop_trace():
        nonlocal early_best_score, early_bad_steps
        if not use_early_stop or len(cum_sims) < early_stop_min_size:
            return False
        size = float(len(cum_sims))
        score = _search_objective(float(cum_sims[-1]), size,
            float(early_stop_avg), float(early_stop_w), balance_alpha, size_penalty)
        if early_best_score is None or score > early_best_score:
            early_best_score = score
            early_bad_steps = 0
            return False
        gain_tol = float(early_stop_min_gain_tol)
        patience = int(early_stop_patience)
        if max_size > 0 and len(cum_sims) >= max(early_stop_min_size, int(0.75 * max_size)):
            gain_tol = 0.0
            patience = max(0, patience - 1)
        if gain_tol > 0 and early_best_score - score <= gain_tol:
            return False
        early_bad_steps += 1
        return early_bad_steps > patience

    if init_seed_size > 1:
        seed_target = min(init_seed_size - 1, max_iter)
        if max_size > 0:
            seed_target = min(seed_target, max(0, max_size - len(node_order)))
        for _ in range(init_seed_hops):
            if added >= seed_target or not frontier:
                break
            cand_arr = np.array(list(frontier))
            scores = sims_q[cand_arr].astype(np.float64, copy=True)
            if init_seed_min_sim is not None:
                keep = scores >= float(init_seed_min_sim)
                cand_arr = cand_arr[keep]
                scores = scores[keep]
                if cand_arr.size == 0:
                    break
            if init_seed_conn_beta > 0:
                conn = np.array([
                    len(adj[int(c)] & visited) / max(1, len(adj[int(c)]))
                    for c in cand_arr
                ], dtype=np.float64)
                scores = scores + init_seed_conn_beta * conn
            if use_hse:
                cand_arr, scores = _limit_hse_pool(cand_arr, scores, hse_pool_size)
                hse_scores = _hse_candidate_scores(
                    q, cand_arr, visited, adj, community_halo,
                    hse_high_order_beta, hse_comm_cohesion_beta,
                    hse_boundary_gamma, hse_comm_direct_beta,
                    normalize=hse_normalize)
                scores = scores + hse_scores
            if node_prior is not None and anomaly_alpha > 0:
                scores = scores + anomaly_alpha * node_prior[cand_arr]
            selected_utilities = _utility_map(cand_arr, scores)
            take = min(seed_target - added, cand_arr.size)
            if take <= 0:
                break
            if take == 1:
                chosen = [int(cand_arr[np.argmax(scores)])]
            else:
                chosen_idx = np.argpartition(-scores, take - 1)[:take]
                chosen_idx = chosen_idx[np.argsort(-scores[chosen_idx])]
                chosen = [int(cand_arr[i]) for i in chosen_idx]
            new_nodes = []
            for node in chosen:
                if node in visited:
                    continue
                if max_size > 0 and len(node_order) >= max_size:
                    break
                visited.add(node)
                frontier.discard(node)
                cur_sum += _node_utility(node, selected_utilities)
                node_order.append(node)
                cum_sims.append(cur_sum)
                added += 1
                new_nodes.append(node)
                if added >= seed_target or (max_size > 0 and len(node_order) >= max_size):
                    break
            for node in new_nodes:
                frontier.update(adj[node] - visited)
                if use_hse:
                    community_halo.update(adj[node])
                    community_halo.add(node)

    while added < max_iter and frontier:
        if max_size > 0 and len(node_order) >= max_size:
            break
        cand_arr = np.array(list(frontier))
        scores = sims_q[cand_arr].astype(np.float64, copy=True)

        if connectivity_boost > 0:
            conn = np.array([
                len(adj[int(c)] & visited) / max(1, len(adj[int(c)]))
                for c in cand_arr
            ], dtype=np.float64)
            span = float(conn.max() - conn.min()) if conn.size > 0 else 0.0
            if span > 1e-12:
                conn = (conn - conn.min()) / span
            scores = scores + connectivity_boost * conn

        if use_hse:
            cand_arr, scores = _limit_hse_pool(cand_arr, scores, hse_pool_size)
            hse_scores = _hse_candidate_scores(
                q, cand_arr, visited, adj, community_halo,
                hse_high_order_beta, hse_comm_cohesion_beta,
                hse_boundary_gamma, hse_comm_direct_beta,
                normalize=hse_normalize)
            scores = scores + hse_scores
        selected_utilities = _utility_map(cand_arr, scores)

        take = min(frontier_batch_size, len(cand_arr), max_iter - added)
        if max_size > 0:
            take = min(take, max(0, max_size - len(node_order)))
        if take <= 0:
            break
        if take == 1:
            chosen = [int(cand_arr[np.argmax(scores)])]
        else:
            chosen_idx = np.argpartition(-scores, take - 1)[:take]
            chosen_idx = chosen_idx[np.argsort(-scores[chosen_idx])]
            chosen = [int(cand_arr[i]) for i in chosen_idx]

        stop_trace = False
        for node in chosen:
            if node in visited:
                continue
            visited.add(node)
            frontier.discard(node)
            cur_sum += _node_utility(node, selected_utilities)
            frontier.update(adj[node] - visited)
            if use_hse:
                community_halo.update(adj[node])
                community_halo.add(node)
            node_order.append(node)
            cum_sims.append(cur_sum)
            added += 1
            if _should_stop_trace():
                stop_trace = True
                break
            if added >= max_iter:
                break
        if stop_trace:
            break

    return node_order, np.array(cum_sims, dtype=np.float64)


def _best_community_for_w(node_order, cum_sims, avg, w,
                          patience=0, min_gain_tol=0.0,
                          select_mode='first_drop', min_size=1,
                          size_penalty=0.0, balance_alpha=0.0,
                          node_prior=None, anomaly_alpha=0.0,
                          max_size=0):
    """在一条扩展轨迹上, 对给定 w 找密度峰值, 返回对应社区 set。"""
    sizes = np.arange(1, len(cum_sims) + 1, dtype=np.float64)
    scores = _search_objective(cum_sims, sizes, avg, w, balance_alpha, size_penalty)
    if node_prior is not None and anomaly_alpha > 0:
        prior = np.asarray(node_prior, dtype=np.float64).reshape(-1)
        prior = prior[np.asarray(node_order, dtype=np.int64)]
        scores = scores + anomaly_alpha * (np.cumsum(prior) / sizes)
    usable_len = len(scores)
    if max_size and max_size > 0:
        usable_len = min(usable_len, max(1, int(max_size)))
    scores = scores[:usable_len]
    node_order = node_order[:usable_len]
    select_mode = str(select_mode).lower()
    min_idx = min(max(0, int(min_size) - 1), len(scores) - 1)
    if select_mode == 'global':
        rel_best = int(np.argmax(scores[min_idx:]))
        best_idx = min_idx + rel_best
        return set(node_order[:best_idx + 1])

    patience = max(0, int(patience))
    min_gain_tol = max(0.0, float(min_gain_tol))
    best_idx = min_idx
    best_d = scores[min_idx]
    bad_steps = 0
    for i in range(min_idx + 1, len(scores)):
        d = scores[i]
        if d > best_d:
            best_d = d
            best_idx = i
            bad_steps = 0
        elif min_gain_tol > 0 and best_d - d <= min_gain_tol:
            continue
        else:
            bad_steps += 1
            if bad_steps > patience:
                break
    return set(node_order[:best_idx + 1])


def select_and_prune_community(q, trace, sims_q, adj, avg, w, *,
                               patience=0, min_gain_tol=0., select_mode='first_drop',
                               min_size=1, size_penalty=0., balance_alpha=0.,
                               node_prior=None, anomaly_alpha=0., max_size=0,
                               consistent_pruning=False):
    """Shared final selection for static, dynamic and frozen baseline search.

    Legacy pruning intentionally omits the balance term and connectivity check.
    Keep this distinction explicit so refactoring cannot change old results.
    """
    node_order, cum_sims = trace
    comm = _best_community_for_w(
        node_order, cum_sims, avg, w, patience=patience,
        min_gain_tol=min_gain_tol, select_mode=select_mode, min_size=min_size,
        size_penalty=size_penalty, balance_alpha=balance_alpha,
        node_prior=node_prior, anomaly_alpha=anomaly_alpha, max_size=max_size)
    return _prune_community_edges(
        q, comm, sims_q, adj, avg, w, max_remove=5, prune_pool_size=64,
        min_size=min_size, min_gain_tol=min_gain_tol, size_penalty=size_penalty,
        node_prior=node_prior, anomaly_alpha=anomaly_alpha, max_size=max_size,
        balance_alpha=balance_alpha if consistent_pruning else 0.,
        preserve_connected=consistent_pruning)


def community_search_greedy(embeddings, data, w_list=(0.0, 0.1, 0.2, 0.3, 0.5),
                            num_queries=None, seed=0, max_iter=10000,
                            compute_structure=False,
                            node_boost=None, boost_factor=1.5, queries=None,
                            node_prior=None, anomaly_alpha=0.0,
                            greedy_patience=0, greedy_min_gain_tol=0.0,
                            greedy_size_penalty=0.0, balance_alpha=0.15, greedy_max_size=0,
                            greedy_adaptive_cap_alpha=0.0,
                            greedy_adaptive_cap_floor=0,
                            greedy_trace_cap_ratio=1.5,
                            frontier_batch_size=1, include_query_in_pred=False,
                            greedy_connectivity_boost=0.0,
                            greedy_select_mode='first_drop',
                            trace_early_stop_w=None,
                            greedy_init_seed_size=1,
                            greedy_init_seed_hops=1,
                            greedy_init_seed_conn_beta=0.3,
                            greedy_init_seed_min_sim=None,
                            hse_high_order_beta=0.0,
                            hse_comm_cohesion_beta=0.0,
                            hse_boundary_gamma=0.0,
                            hse_pool_size=0,
                            hse_comm_direct_beta=0.0,
                            hse_normalize=False,
                            hse_density=False,
                            recall_expand_size=0,
                            recall_expand_min_sim_delta=0.0,
                            suspicious_idx=None,
                            acs_seed_topk=0,
                            acs_rec_radius=0,
                            acs_anomaly_boost=0.0,
                            mask_info=None):
    """
    贪心 + 密度自适应的社区搜索评估。

    优化: 默认情况下尽量复用 trace; 当 first_drop 且 w>1 时, 为每个 w 单独保留更长 trace,
    再在同一 query 上各自找 prefix, 避免所有 w 被共享停止点锁死。
    compute_structure=False(默认)跳过 density/conductance/diameter, 大幅提速。

    Returns:
        dict: {w: {'precision','recall','f1','jaccard','avg_size', ...}}
    """
    y = data.y.detach().cpu().numpy()
    emb = F.normalize(embeddings.detach().cpu(), dim=-1)
    N = emb.shape[0]

    if queries is not None:
        queries = np.asarray(queries)
    elif num_queries is None or num_queries >= N:
        queries = np.arange(N)
    else:
        rng = np.random.default_rng(seed)
        queries = rng.choice(N, size=num_queries, replace=False)

    sims = (emb @ emb.t()).numpy()

    mult = _boost_multiplier(node_boost, boost_factor, N)
    prior = _prepare_node_prior(node_prior, N)
    if mult is not None:
        sims = sims * mult[None, :]

    adj = _build_adj_list(_cs_edge_index(data), N)
    total_vol = sum(len(a) for a in adj) if compute_structure else 0

    label_sets = {}
    for label in np.unique(y):
        label_sets[label] = set(np.where(y == label)[0].tolist())

    adv_nodes = _extract_adversarial_nodes(data)

    # 对抗社区生成器 (创新点四)
    acs_gen = None
    acs_susp_arr = None
    if int(acs_seed_topk) > 0 and suspicious_idx is not None and len(suspicious_idx) > 0:
        acs_gen = AdversarialCommunityGenerator(
            seed_topk=acs_seed_topk,
            rec_radius=acs_rec_radius if int(acs_rec_radius) > 0 else 2,
            anomaly_boost=acs_anomaly_boost,
        )
        acs_susp_arr = np.asarray(suspicious_idx, dtype=np.int64).reshape(-1)

    # 初始化每个 w 的累加器
    accum = {w: {'P': [], 'R': [], 'F': [], 'J': [], 'sizes': [],
                 'Den': [], 'Con': [], 'Dia': [], 'Cap': [],
                 'AP': [], 'AR': [], 'AF': [], 'AJ': [], 'AE': [],
                 'ARR': [], 'MDR': [], 'ACS': []} for w in w_list}

    for q in queries:
        truth = label_sets[y[q]].copy()
        if not include_query_in_pred:
            truth.discard(int(q))
        if len(truth) == 0:
            continue

        sims_q = sims[q]
        avg = float(sims_q.mean())
        density_avg = avg
        max_size = _adaptive_greedy_max_size(
            q, sims_q, adj, greedy_max_size,
            greedy_adaptive_cap_alpha=greedy_adaptive_cap_alpha,
            greedy_adaptive_cap_floor=greedy_adaptive_cap_floor,
            greedy_init_seed_size=greedy_init_seed_size)
        trace_max_size = max_size
        if max_size > 0 and str(greedy_select_mode).lower() == 'first_drop' and len(w_list) > 1:
            trace_max_size = max(max_size, int(round(max_size * float(greedy_trace_cap_ratio))))
        trace_max_size = max(0, int(trace_max_size))
        effective_min_size = greedy_init_seed_size if trace_max_size <= 0 else min(greedy_init_seed_size, trace_max_size)
        trace_early_w = (
            trace_early_stop_w
            if trace_early_stop_w is not None
            else (float(np.min(w_list)) if w_list and str(greedy_select_mode).lower() == 'first_drop'
                  else None)
        )

        shared_trace = _greedy_expand_trace(
            q, sims_q, adj, max_iter,
            frontier_batch_size=frontier_batch_size,
            connectivity_boost=greedy_connectivity_boost,
            init_seed_size=greedy_init_seed_size,
            init_seed_hops=greedy_init_seed_hops,
            init_seed_conn_beta=greedy_init_seed_conn_beta,
            init_seed_min_sim=greedy_init_seed_min_sim,
            hse_high_order_beta=hse_high_order_beta,
            hse_comm_cohesion_beta=hse_comm_cohesion_beta,
            hse_boundary_gamma=hse_boundary_gamma,
            hse_pool_size=hse_pool_size,
            hse_comm_direct_beta=hse_comm_direct_beta,
            hse_normalize=hse_normalize,
            hse_density=hse_density,
            early_stop_w=trace_early_w,
            early_stop_avg=density_avg,
            early_stop_patience=greedy_patience,
            early_stop_min_gain_tol=greedy_min_gain_tol,
            early_stop_min_size=effective_min_size,
            size_penalty=greedy_size_penalty,
            balance_alpha=balance_alpha,
            node_prior=prior,
            anomaly_alpha=anomaly_alpha,
            max_size=trace_max_size)

        # 对抗社区候选 (创新点四): 每个 query 只生成一次, 供各 w 竞争
        acs_comm = None
        if acs_gen is not None and acs_susp_arr is not None:
            acs_comm, _acs_score = acs_gen.generate(
                int(q), acs_susp_arr, prior, adj, sims_q)

        for w in w_list:
            comm = select_and_prune_community(
                q, shared_trace, sims_q, adj, density_avg, w,
                patience=greedy_patience,
                min_gain_tol=greedy_min_gain_tol,
                select_mode=greedy_select_mode,
                min_size=effective_min_size,
                size_penalty=greedy_size_penalty,
                balance_alpha=balance_alpha,
                node_prior=prior,
                anomaly_alpha=anomaly_alpha,
                max_size=max_size)
            if recall_expand_size > 0:
                comm = _recall_expand_community(
                    q, comm, sims_q, adj,
                    max_add=recall_expand_size,
                    pool_size=hse_pool_size,
                    min_sim=avg + float(recall_expand_min_sim_delta),
                    high_order_beta=hse_high_order_beta,
                    comm_direct_beta=hse_comm_direct_beta,
                    comm_cohesion_beta=hse_comm_cohesion_beta,
                    boundary_gamma=hse_boundary_gamma,
                    hse_normalize=hse_normalize,
                    node_prior=prior,
                    anomaly_alpha=anomaly_alpha,
                    max_size=max_size)
            # 对抗社区竞争 (创新点四): 若 ACS 候选密度更高则替换 greedy 结果
            if acs_comm is not None and len(acs_comm) > 1:
                acs_density = _community_density(acs_comm, sims_q)
                greedy_density = _community_density(comm, sims_q)
                if acs_density > greedy_density:
                    comm = acs_comm
            pred = set(comm)
            if not include_query_in_pred:
                pred.discard(int(q))

            inter = len(pred & truth)
            union = len(pred | truth)
            p = inter / len(pred) if len(pred) > 0 else 0.0
            r = inter / len(truth)
            f = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
            j = inter / union if union > 0 else 0.0

            a = accum[w]
            a['P'].append(p); a['R'].append(r); a['F'].append(f); a['J'].append(j)
            a['sizes'].append(len(comm)); a['Cap'].append(float(max_size))

            adv = _adversarial_metrics(pred, adv_nodes, N)
            if adv is not None:
                a['AP'].append(adv['precision'])
                a['AR'].append(adv['recall'])
                a['AF'].append(adv['f1'])
                a['AJ'].append(adv['jaccard'])
                a['AE'].append(adv['enrichment'])

            # 遮蔽恢复指标 (ARR, MDR, ACS)
            if mask_info is not None:
                arr = _deleted_endpoint_arr(pred, truth, mask_info)
                _append_mask_metrics(a, arr, f, mask_info)

            if compute_structure:
                den, con, dia = _structure_metrics(comm, adj, total_vol)
                a['Den'].append(den); a['Con'].append(con); a['Dia'].append(dia)

    results = {}
    for w in w_list:
        a = accum[w]
        results[w] = {
            'precision': float(np.mean(a['P'])) * 100 if a['P'] else 0.0,
            'recall': float(np.mean(a['R'])) * 100 if a['R'] else 0.0,
            'f1': float(np.mean(a['F'])) * 100 if a['F'] else 0.0,
            'jaccard': float(np.mean(a['J'])) * 100 if a['J'] else 0.0,
            'avg_size': float(np.mean(a['sizes'])) if a['sizes'] else 0.0,
            'cap': float(np.mean(a['Cap'])) if a['Cap'] else 0.0,
            'density': float(np.mean(a['Den'])) if a['Den'] else 0.0,
            'conductance': float(np.mean(a['Con'])) if a['Con'] else 0.0,
            'diameter': float(np.mean(a['Dia'])) if a['Dia'] else 0.0,
            'adv_precision': float(np.mean(a['AP'])) * 100 if a['AP'] else 0.0,
            'adv_recall': float(np.mean(a['AR'])) * 100 if a['AR'] else 0.0,
            'adv_f1': float(np.mean(a['AF'])) * 100 if a['AF'] else 0.0,
            'adv_jaccard': float(np.mean(a['AJ'])) * 100 if a['AJ'] else 0.0,
            'adv_enrichment': float(np.mean(a['AE'])) if a['AE'] else 0.0,
            'arr': float(np.mean(a['ARR'])) * 100 if a['ARR'] else 0.0,
            'mdr': float(np.mean(a['MDR'])) * 100 if a['MDR'] else 0.0,
            'acs': float(np.mean(a['ACS'])) * 100 if a['ACS'] else 0.0,
        }
        extra = ''
        if compute_structure:
            extra = (f" den={results[w]['density']:.3f}"
                     f" cond={results[w]['conductance']:.3f}"
                     f" diam={results[w]['diameter']:.2f}")
        cap_str = f" cap={results[w]['cap']:.1f}" if results[w]['cap'] > 0 else ""
        _finish_mask_metrics(results[w], a, mask_info)
        adv_extra = ''
        if a['AP']:
            adv_extra = (f" AdvP={results[w]['adv_precision']:.2f}"
                         f" AdvR={results[w]['adv_recall']:.2f}"
                         f" AdvF={results[w]['adv_f1']:.2f}"
                         f" AdvEn={results[w]['adv_enrichment']:.2f}")
        mask_extra = ''
        if mask_info is not None:
            mask_extra = format_mask_metrics(results[w], mask_info)
        print(f'[CS-greedy] w={w:<4} '
              f"P={results[w]['precision']:.2f} "
              f"R={results[w]['recall']:.2f} "
              f"F1={results[w]['f1']:.2f} "
              f"Jaccard={results[w]['jaccard']:.2f} "
              f"size={results[w]['avg_size']:.1f}{cap_str}{extra}{adv_extra}{mask_extra}")
    return results


def community_search_rl(builder, embeddings, data, queries,
                        node_boost=None, intent=None, max_sizes=None,
                        oracle_size=False):
    """
    Actor-Critic 社区搜索评测 (§7.2 Step4)。
    对每个查询, 用训练好的 builder 从查询节点扩展出社区集合, 再与真值标签比对。
    标签仅用于计算 P/R/F1 (评测), 社区生成过程本身自监督、不看标签。

    max_sizes=None: 单 size 评测(用 builder.max_size), 返回扁平 dict。
    max_sizes=[...]: 一次扫多个 max_size(P-R 曲线), 每个查询只展开一次到最大 cap、
        前缀切片还原各 size, 返回 {size: dict}。

    Returns:
        dict: {'precision','recall','f1','jaccard','avg_size'} 或 {size: 同结构}
    """
    y = data.y.detach().cpu().numpy()
    N = embeddings.size(0)
    adj = _build_adj_list(_cs_edge_index(data), N)

    label_sets = {}
    for label in np.unique(y):
        label_sets[label] = set(np.where(y == label)[0].tolist())

    adv_nodes = _extract_adversarial_nodes(data)

    queries = np.asarray(queries)

    def _oracle_eval():
        """oracle-size 对照线: 每个查询扩展到其真值社区大小 |truth| 并截断。
        隔离 '排序质量'(embedding 能否把同社区节点排前) 与 '停止准则'
        (贪婪/AC 何时停)。oracle F1 高而实际 F1 低 => 瓶颈在扩展/停止, 非表示。"""
        caps = {int(q): len(label_sets[y[q]]) for q in queries}
        global_cap = max(caps.values()) if caps else 0
        orders_o = {int(q): builder.build_sequence(
                        embeddings, adj, int(q), intent,
                        node_boost=node_boost, max_size=global_cap)
                    for q in queries}
        P, R, Fm, J, sizes = [], [], [], [], []
        AP, AR, AF, AJ, AE = [], [], [], [], []
        for q in queries:
            truth = label_sets[y[q]].copy()
            truth.discard(int(q))
            if len(truth) == 0:
                continue
            # 序列首元素为 q; 取 |truth|+1 个 => 去掉 q 后恰好 |truth| 个候选
            seq = orders_o[int(q)][:len(truth) + 1]
            pred = set(seq)
            pred.discard(int(q))
            inter = len(pred & truth)
            union = len(pred | truth)
            p = inter / len(pred) if len(pred) > 0 else 0.0
            r = inter / len(truth)
            f = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
            j = inter / union if union > 0 else 0.0
            P.append(p); R.append(r); Fm.append(f); J.append(j)

            adv = _adversarial_metrics(pred, adv_nodes, N)
            if adv is not None:
                AP.append(adv['precision'])
                AR.append(adv['recall'])
                AF.append(adv['f1'])
                AJ.append(adv['jaccard'])
                AE.append(adv['enrichment'])
            sizes.append(len(pred))
        res = {
            'precision': float(np.mean(P)) * 100 if P else 0.0,
            'recall': float(np.mean(R)) * 100 if R else 0.0,
            'f1': float(np.mean(Fm)) * 100 if Fm else 0.0,
            'jaccard': float(np.mean(J)) * 100 if J else 0.0,
            'avg_size': float(np.mean(sizes)) if sizes else 0.0,
            'adv_precision': float(np.mean(AP)) * 100 if AP else 0.0,
            'adv_recall': float(np.mean(AR)) * 100 if AR else 0.0,
            'adv_f1': float(np.mean(AF)) * 100 if AF else 0.0,
            'adv_jaccard': float(np.mean(AJ)) * 100 if AJ else 0.0,
            'adv_enrichment': float(np.mean(AE)) if AE else 0.0,
        }
        adv_extra = ''
        if AP:
            adv_extra = (f" AdvP={res['adv_precision']:.2f}"
                         f" AdvR={res['adv_recall']:.2f}"
                         f" AdvF={res['adv_f1']:.2f}"
                         f" AdvEn={res['adv_enrichment']:.2f}")
        print(f"[CS-rl] oracle-size  P={res['precision']:.2f} "
              f"R={res['recall']:.2f} F1={res['f1']:.2f} "
              f"Jaccard={res['jaccard']:.2f} size={res['avg_size']:.1f}{adv_extra}")
        return res

    # ---- 扫多个 max_size: 每个查询只展开一次到最大 cap, 前缀切片还原各 size ----
    if max_sizes is not None:
        max_cap = max(max_sizes)
        orders = {int(q): builder.build_sequence(
                      embeddings, adj, int(q), intent,
                      node_boost=node_boost, max_size=max_cap)
                  for q in queries}
        sweep = {}
        for ms in sorted(max_sizes):
            P, R, Fm, J, sizes = [], [], [], [], []
            AP, AR, AF, AJ, AE = [], [], [], [], []
            for q in queries:
                truth = label_sets[y[q]].copy()
                truth.discard(int(q))
                if len(truth) == 0:
                    continue
                seq = orders[int(q)][:ms]
                pred = set(seq)
                pred.discard(int(q))
                inter = len(pred & truth)
                union = len(pred | truth)
                p = inter / len(pred) if len(pred) > 0 else 0.0
                r = inter / len(truth)
                f = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
                j = inter / union if union > 0 else 0.0
                P.append(p); R.append(r); Fm.append(f); J.append(j)
                sizes.append(len(seq))

                adv = _adversarial_metrics(pred, adv_nodes, N)
                if adv is not None:
                    AP.append(adv['precision'])
                    AR.append(adv['recall'])
                    AF.append(adv['f1'])
                    AJ.append(adv['jaccard'])
                    AE.append(adv['enrichment'])
            res = {
                'precision': float(np.mean(P)) * 100 if P else 0.0,
                'recall': float(np.mean(R)) * 100 if R else 0.0,
                'f1': float(np.mean(Fm)) * 100 if Fm else 0.0,
                'jaccard': float(np.mean(J)) * 100 if J else 0.0,
                'avg_size': float(np.mean(sizes)) if sizes else 0.0,
                'adv_precision': float(np.mean(AP)) * 100 if AP else 0.0,
                'adv_recall': float(np.mean(AR)) * 100 if AR else 0.0,
                'adv_f1': float(np.mean(AF)) * 100 if AF else 0.0,
                'adv_jaccard': float(np.mean(AJ)) * 100 if AJ else 0.0,
                'adv_enrichment': float(np.mean(AE)) if AE else 0.0,
            }
            sweep[ms] = res
            adv_extra = ''
            if AP:
                adv_extra = (f" AdvP={res['adv_precision']:.2f}"
                             f" AdvR={res['adv_recall']:.2f}"
                             f" AdvF={res['adv_f1']:.2f}"
                             f" AdvEn={res['adv_enrichment']:.2f}")
            print(f"[CS-rl] max_size={ms:5d}  P={res['precision']:.2f} "
                  f"R={res['recall']:.2f} F1={res['f1']:.2f} "
                  f"Jaccard={res['jaccard']:.2f} size={res['avg_size']:.1f}{adv_extra}")
        if oracle_size:
            sweep['oracle'] = _oracle_eval()
        return sweep

    P, R, Fm, J, sizes = [], [], [], [], []
    AP, AR, AF, AJ, AE = [], [], [], [], []

    for q in queries:
        truth = label_sets[y[q]].copy()
        truth.discard(int(q))
        if len(truth) == 0:
            continue
        comm = builder.build(embeddings, adj, int(q), intent,
                             node_boost=node_boost, greedy=True)
        pred = set(comm)
        pred.discard(int(q))

        inter = len(pred & truth)
        union = len(pred | truth)
        p = inter / len(pred) if len(pred) > 0 else 0.0
        r = inter / len(truth)
        f = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        j = inter / union if union > 0 else 0.0
        P.append(p); R.append(r); Fm.append(f); J.append(j)
        sizes.append(len(comm))

        adv = _adversarial_metrics(pred, adv_nodes, N)
        if adv is not None:
            AP.append(adv['precision'])
            AR.append(adv['recall'])
            AF.append(adv['f1'])
            AJ.append(adv['jaccard'])
            AE.append(adv['enrichment'])

    results = {
        'precision': float(np.mean(P)) * 100 if P else 0.0,
        'recall': float(np.mean(R)) * 100 if R else 0.0,
        'f1': float(np.mean(Fm)) * 100 if Fm else 0.0,
        'jaccard': float(np.mean(J)) * 100 if J else 0.0,
        'avg_size': float(np.mean(sizes)) if sizes else 0.0,
        'adv_precision': float(np.mean(AP)) * 100 if AP else 0.0,
        'adv_recall': float(np.mean(AR)) * 100 if AR else 0.0,
        'adv_f1': float(np.mean(AF)) * 100 if AF else 0.0,
        'adv_jaccard': float(np.mean(AJ)) * 100 if AJ else 0.0,
        'adv_enrichment': float(np.mean(AE)) if AE else 0.0,
    }
    adv_extra = ''
    if AP:
        adv_extra = (f" AdvP={results['adv_precision']:.2f}"
                     f" AdvR={results['adv_recall']:.2f}"
                     f" AdvF={results['adv_f1']:.2f}"
                     f" AdvEn={results['adv_enrichment']:.2f}")
    print(f"[CS-rl] P={results['precision']:.2f} "
          f"R={results['recall']:.2f} "
          f"F1={results['f1']:.2f} "
          f"Jaccard={results['jaccard']:.2f} "
          f"size={results['avg_size']:.1f}{adv_extra}")
    if oracle_size:
        results['oracle'] = _oracle_eval()
    return results


def community_search_dynamic(encoder_fn, intent_generator, data, edge_weight,
                              topk=(10, 20, 50, 'oracle'), num_queries=200, seed=0,
                              node_boost=None, boost_factor=1.5, queries=None,
                              edge_index=None,
                              intent_proj_fn=None, intent_rerank_alpha=0.0,
                              mask_info=None, suspicious_boost_mode='legacy'):
    """
    动态意图社区搜索: 每个查询节点根据自己的特征生成意图,
    用该意图重新编码全图, 再按余弦相似度排序。

    比静态版慢 (每查询一次 forward), 但意图真正按查询适配。
    """
    y = data.y.detach().cpu().numpy()
    N = data.x.size(0)

    if queries is not None:
        queries = np.asarray(queries)
    elif num_queries is None or num_queries >= N:
        queries = np.arange(N)
    else:
        rng_np = np.random.default_rng(seed)
        queries = rng_np.choice(N, size=num_queries, replace=False)

    queries = validate_search_inputs(data.x,
        data.edge_index if edge_index is None else edge_index, edge_weight, queries)
    label_sets = {}
    for label in np.unique(y):
        label_sets[label] = set(np.where(y == label)[0].tolist())

    adv_nodes = _extract_adversarial_nodes(data)

    mult = _boost_multiplier(node_boost, boost_factor, N)

    per_k = {k: {'P': [], 'R': [], 'F': [], 'J': [], 'AP': [], 'AR': [], 'AF': [], 'AJ': [], 'AE': [],
                 'ARR': [], 'MDR': [], 'ACS': []} for k in topk}

    for q in queries:
        truth = label_sets[y[q]].copy()
        truth.discard(int(q))
        if len(truth) == 0:
            continue

        with torch.no_grad():
            _set_feedback_query(encoder_fn, q)
            intent = intent_generator(data.x[q])
            ei = data.edge_index if edge_index is None else edge_index
            emb = encoder_fn(data.x, ei, edge_weight, intent)
            emb_norm = F.normalize(emb, dim=-1)
            sims_q = (emb_norm[q] @ emb_norm.t()).cpu().numpy()
            if intent_rerank_alpha > 0 and intent_proj_fn is not None:
                z_proj = F.normalize(intent_proj_fn(emb), dim=-1)
                iq_norm = F.normalize(intent.unsqueeze(0), dim=-1)
                intent_align = (z_proj @ iq_norm.t()).squeeze(-1).cpu().numpy()
                sims_q = sims_q + intent_rerank_alpha * intent_align

        sims_q = _apply_query_boost(sims_q, mult, q, suspicious_boost_mode)

        order = np.argsort(-sims_q)
        order = order[order != q]

        for k in topk:
            actual_k = len(truth) if k == 'oracle' else k
            pred = set(order[:actual_k].tolist())

            inter = len(pred & truth)
            union = len(pred | truth)
            p = inter / len(pred) if len(pred) > 0 else 0.0
            r = inter / len(truth)
            f = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
            j = inter / union if union > 0 else 0.0
            per_k[k]['P'].append(p); per_k[k]['R'].append(r)
            per_k[k]['F'].append(f); per_k[k]['J'].append(j)

            adv = _adversarial_metrics(pred, adv_nodes, N)
            if adv is not None:
                per_k[k]['AP'].append(adv['precision'])
                per_k[k]['AR'].append(adv['recall'])
                per_k[k]['AF'].append(adv['f1'])
                per_k[k]['AJ'].append(adv['jaccard'])
                per_k[k]['AE'].append(adv['enrichment'])

            # 遮蔽恢复指标 (ARR, MDR, ACS)
            if mask_info is not None:
                arr = _deleted_endpoint_arr(pred, truth, mask_info)
                _append_mask_metrics(per_k[k], arr, f, mask_info)

    results = {}
    for k in topk:
        a = per_k[k]
        k_label = 'oracle' if k == 'oracle' else str(k)
        results[k] = {
            'precision': float(np.mean(a['P'])) * 100,
            'recall': float(np.mean(a['R'])) * 100,
            'f1': float(np.mean(a['F'])) * 100,
            'jaccard': float(np.mean(a['J'])) * 100,
            'adv_precision': float(np.mean(a['AP'])) * 100 if a['AP'] else 0.0,
            'adv_recall': float(np.mean(a['AR'])) * 100 if a['AR'] else 0.0,
            'adv_f1': float(np.mean(a['AF'])) * 100 if a['AF'] else 0.0,
            'adv_jaccard': float(np.mean(a['AJ'])) * 100 if a['AJ'] else 0.0,
            'adv_enrichment': float(np.mean(a['AE'])) if a['AE'] else 0.0,
            'arr': float(np.mean(a['ARR'])) * 100 if a['ARR'] else 0.0,
            'mdr': float(np.mean(a['MDR'])) * 100 if a['MDR'] else 0.0,
            'acs': float(np.mean(a['ACS'])) * 100 if a['ACS'] else 0.0,
        }
        _finish_mask_metrics(results[k], a, mask_info)
        adv_extra = ''
        if a['AP']:
            adv_extra = (f" AdvP={results[k]['adv_precision']:.2f}"
                         f" AdvR={results[k]['adv_recall']:.2f}"
                         f" AdvF={results[k]['adv_f1']:.2f}"
                         f" AdvEn={results[k]['adv_enrichment']:.2f}")
        mask_extra = ''
        if mask_info is not None:
            mask_extra = format_mask_metrics(results[k], mask_info)
        print(f'[CS-dyn] k={k_label:<7s} '
              f"P={results[k]['precision']:.2f} "
              f"R={results[k]['recall']:.2f} "
              f"F1={results[k]['f1']:.2f} "
              f"Jaccard={results[k]['jaccard']:.2f}{adv_extra}{mask_extra}")
    return results


def community_search_greedy_dynamic(encoder_fn, intent_generator, data, edge_weight,
                                     w_list=(0.0, 0.1, 0.2, 0.3, 0.5),
                                     num_queries=200, seed=0, max_iter=10000,
                                     compute_structure=False,
                                     node_boost=None, boost_factor=1.5, queries=None,
                                     edge_index=None,
                                     intent_proj_fn=None, intent_rerank_alpha=0.0,
                                     node_prior=None, anomaly_alpha=0.0,
                                     greedy_patience=0, greedy_min_gain_tol=0.0,
                                     greedy_size_penalty=0.0, balance_alpha=0.15, greedy_max_size=0,
                                     greedy_adaptive_cap_alpha=0.0,
                                     greedy_adaptive_cap_floor=0,
                                     greedy_trace_cap_ratio=1.5,
                                     frontier_batch_size=1, include_query_in_pred=False,
                                     greedy_connectivity_boost=0.0,
                                     greedy_select_mode='first_drop',
                                     trace_early_stop_w=None,
                                     greedy_init_seed_size=1,
                                     greedy_init_seed_hops=1,
                                     greedy_init_seed_conn_beta=0.3,
                                     greedy_init_seed_min_sim=None,
                                     hse_high_order_beta=0.0,
                                     hse_comm_cohesion_beta=0.0,
                                     hse_boundary_gamma=0.0,
                                     hse_pool_size=0,
                                     hse_comm_direct_beta=0.0,
                                     hse_normalize=False,
                                     hse_density=False,
                                     recall_expand_size=0,
                                     recall_expand_min_sim_delta=0.0,
                                     suspicious_idx=None,
                                     acs_seed_topk=0,
                                     acs_rec_radius=0,
                                     acs_anomaly_boost=0.0,
                                     mask_info=None, search_refine=None,
                                     suspicious_boost_mode='legacy',
                                     consistent_pruning=False, predictions_output=None):
    """
    动态意图 + 贪心扩展社区搜索。
    每个查询节点生成意图→重新编码→贪心扩展。
    """
    prediction_records = [] if predictions_output else None
    if predictions_output and os.path.exists(predictions_output):
        raise FileExistsError(predictions_output)
    if consistent_pruning:
        if (search_refine is not None or recall_expand_size > 0 or acs_seed_topk > 0
                or greedy_max_size > 0 or greedy_adaptive_cap_alpha > 0
                or anomaly_alpha > 0 or greedy_init_seed_size != 1):
            raise ValueError('Consistent pruning requires single-query seed, no caps, anomaly objective or extra search stages')
        print('[search-prune] consistent objective; query-connected; max_remove=5; pool=64')
    refinement_records = []
    if search_refine is not None:
        from search_refinement import evidence_scores, refine_community, search_metrics
        deleted_endpoints = {int(v) for e in (mask_info or {}).get('edges_deleted', []) for v in e}
        refinement_metrics = {w: [] for w in w_list}
    y = data.y.detach().cpu().numpy()
    N = data.x.size(0)

    if queries is not None:
        queries = np.asarray(queries)
    elif num_queries is None or num_queries >= N:
        queries = np.arange(N)
    else:
        rng_np = np.random.default_rng(seed)
        queries = rng_np.choice(N, size=num_queries, replace=False)

    queries = validate_search_inputs(data.x,
        data.edge_index if edge_index is None else edge_index, edge_weight, queries)
    adj = _build_adj_list(_cs_edge_index(data), N)
    total_vol = sum(len(a) for a in adj) if compute_structure else 0

    label_sets = {}
    for label in np.unique(y):
        label_sets[label] = set(np.where(y == label)[0].tolist())

    adv_nodes = _extract_adversarial_nodes(data)

    mult = _boost_multiplier(node_boost, boost_factor, N)
    prior = _prepare_node_prior(node_prior, N)

    # 对抗社区生成器 (创新点四)
    acs_gen = None
    acs_susp_arr = None
    if int(acs_seed_topk) > 0 and suspicious_idx is not None and len(suspicious_idx) > 0:
        acs_gen = AdversarialCommunityGenerator(
            seed_topk=acs_seed_topk,
            rec_radius=acs_rec_radius if int(acs_rec_radius) > 0 else 2,
            anomaly_boost=acs_anomaly_boost,
        )
        acs_susp_arr = np.asarray(suspicious_idx, dtype=np.int64).reshape(-1)

    accum = {w: {'P': [], 'R': [], 'F': [], 'J': [], 'sizes': [],
                 'Den': [], 'Con': [], 'Dia': [], 'Cap': [],
                 'AP': [], 'AR': [], 'AF': [], 'AJ': [], 'AE': [],
                 'ARR': [], 'MDR': [], 'ACS': []} for w in w_list}

    for q in queries:
        truth = label_sets[y[q]].copy()
        if not include_query_in_pred:
            truth.discard(int(q))
        if len(truth) == 0:
            continue

        with torch.no_grad():
            _set_feedback_query(encoder_fn, q)
            intent = intent_generator(data.x[q])
            ei = data.edge_index if edge_index is None else edge_index
            if search_refine is not None:
                zs, emb, _ = encoder_fn.encoder.encode_per_relation(data.x, ei, edge_weight, intent)
                relation_scores = [(F.normalize(z, dim=-1) @ F.normalize(z[q], dim=0)).cpu().numpy() for z in zs]
                xn = F.normalize(data.x, dim=-1)
                attribute_scores = (xn @ xn[q]).cpu().numpy()
            else:
                emb = encoder_fn(data.x, ei, edge_weight, intent)
            emb_norm = F.normalize(emb, dim=-1)
            sims_q = (emb_norm[q] @ emb_norm.t()).cpu().numpy()
            if intent_rerank_alpha > 0 and intent_proj_fn is not None:
                z_proj = F.normalize(intent_proj_fn(emb), dim=-1)
                iq_norm = F.normalize(intent.unsqueeze(0), dim=-1)
                intent_align = (z_proj @ iq_norm.t()).squeeze(-1).cpu().numpy()
                sims_q = sims_q + intent_rerank_alpha * intent_align

        sims_q = _apply_query_boost(sims_q, mult, q, suspicious_boost_mode)

        if search_refine is not None:
            refine_scores = evidence_scores(sims_q, attribute_scores, relation_scores, search_refine['weight'])
            if search_refine.get('mode') == 'prototype':
                from prototype_search import prototype_scores, connected_order
                proto_scores, proto_seeds = prototype_scores(
                    int(q), sims_q, emb, data.x, adj[int(q)],
                    seeds=search_refine['prototype_seeds'], weight=search_refine['prototype_weight'])
                proto_order = connected_order(int(q), proto_scores, adj, N)
        avg = float(sims_q.mean())
        density_avg = avg
        max_size = _adaptive_greedy_max_size(
            q, sims_q, adj, greedy_max_size,
            greedy_adaptive_cap_alpha=greedy_adaptive_cap_alpha,
            greedy_adaptive_cap_floor=greedy_adaptive_cap_floor,
            greedy_init_seed_size=greedy_init_seed_size)
        trace_max_size = max_size
        if max_size > 0 and str(greedy_select_mode).lower() == 'first_drop' and len(w_list) > 1:
            trace_max_size = max(max_size, int(round(max_size * float(greedy_trace_cap_ratio))))
        trace_max_size = max(0, int(trace_max_size))
        effective_min_size = greedy_init_seed_size if trace_max_size <= 0 else min(greedy_init_seed_size, trace_max_size)
        trace_early_w = (
            trace_early_stop_w
            if trace_early_stop_w is not None
            else (float(np.min(w_list)) if w_list and str(greedy_select_mode).lower() == 'first_drop'
                  else None)
        )

        shared_trace = _greedy_expand_trace(
            q, sims_q, adj, max_iter,
            frontier_batch_size=frontier_batch_size,
            connectivity_boost=greedy_connectivity_boost,
            init_seed_size=greedy_init_seed_size,
            init_seed_hops=greedy_init_seed_hops,
            init_seed_conn_beta=greedy_init_seed_conn_beta,
            init_seed_min_sim=greedy_init_seed_min_sim,
            hse_high_order_beta=hse_high_order_beta,
            hse_comm_cohesion_beta=hse_comm_cohesion_beta,
            hse_boundary_gamma=hse_boundary_gamma,
            hse_pool_size=hse_pool_size,
            hse_comm_direct_beta=hse_comm_direct_beta,
            hse_normalize=hse_normalize,
            hse_density=hse_density,
            early_stop_w=trace_early_w,
            early_stop_avg=density_avg,
            early_stop_patience=greedy_patience,
            early_stop_min_gain_tol=greedy_min_gain_tol,
            early_stop_min_size=effective_min_size,
            size_penalty=greedy_size_penalty,
            balance_alpha=balance_alpha,
            node_prior=prior,
            anomaly_alpha=anomaly_alpha,
            max_size=trace_max_size)

        # 对抗社区候选 (创新点四): 每个 query 只生成一次, 供各 w 竞争
        acs_comm = None
        if acs_gen is not None and acs_susp_arr is not None:
            acs_comm, _acs_score = acs_gen.generate(
                int(q), acs_susp_arr, prior, adj, sims_q)

        for w in w_list:
            comm = select_and_prune_community(
                q, shared_trace, sims_q, adj, density_avg, w,
                patience=greedy_patience,
                min_gain_tol=greedy_min_gain_tol,
                select_mode=greedy_select_mode,
                min_size=effective_min_size,
                size_penalty=greedy_size_penalty,
                balance_alpha=balance_alpha,
                node_prior=prior,
                anomaly_alpha=anomaly_alpha,
                max_size=max_size, consistent_pruning=consistent_pruning)
            if recall_expand_size > 0:
                comm = _recall_expand_community(
                    q, comm, sims_q, adj,
                    max_add=recall_expand_size,
                    pool_size=hse_pool_size,
                    min_sim=avg + float(recall_expand_min_sim_delta),
                    high_order_beta=hse_high_order_beta,
                    comm_direct_beta=hse_comm_direct_beta,
                    comm_cohesion_beta=hse_comm_cohesion_beta,
                    boundary_gamma=hse_boundary_gamma,
                    hse_normalize=hse_normalize,
                    node_prior=prior,
                    anomaly_alpha=anomaly_alpha,
                    max_size=max_size)
            # 对抗社区竞争 (创新点四): 若 ACS 候选密度更高则替换 greedy 结果
            if acs_comm is not None and len(acs_comm) > 1:
                acs_density = _community_density(acs_comm, sims_q)
                greedy_density = _community_density(comm, sims_q)
                if acs_density > greedy_density:
                    comm = acs_comm
            pred = set(comm)
            if not include_query_in_pred:
                pred.discard(int(q))

            if prediction_records is not None:
                prediction_records.append(dict(query=int(q), w=float(w),
                                               nodes=sorted(map(int, pred))))
            if search_refine is not None:
                if search_refine.get('mode') == 'prototype':
                    # Original prediction size, never label/oracle size.
                    refined = set(proto_order[:len(comm)])
                    info = dict(status='ok', mode='prototype', seeds=proto_seeds,
                                replaced=len(set(comm)-refined))
                    if len(refined) != len(comm):
                        refined = set(comm)
                        info['status'] = 'skipped_component_size'
                else:
                    refined, info = refine_community(int(q), comm, adj, refine_scores,
                        swaps=search_refine['swaps'], pool=search_refine['pool'], min_gain=search_refine['min_gain'])
                refined_pred = set(refined)
                if not include_query_in_pred:
                    refined_pred.discard(int(q))
                before = search_metrics(pred, truth, deleted_endpoints)
                after = search_metrics(refined_pred, truth, deleted_endpoints)
                refinement_metrics[w].append(after)
                refinement_records.append(dict(query=int(q), w=float(w), before=before, after=after,
                    original=sorted(pred), refined=sorted(refined_pred), **info))

            inter = len(pred & truth)
            union = len(pred | truth)
            p = inter / len(pred) if len(pred) > 0 else 0.0
            r = inter / len(truth)
            f = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
            j = inter / union if union > 0 else 0.0
            if prediction_records is not None:
                prediction_records[-1]['metrics'] = dict(
                    precision=p, recall=r, f1=f, jaccard=j,
                    prediction_size=len(pred), search_size=len(comm))

            a = accum[w]
            a['P'].append(p); a['R'].append(r); a['F'].append(f); a['J'].append(j)
            a['sizes'].append(len(comm)); a['Cap'].append(float(max_size))

            adv = _adversarial_metrics(pred, adv_nodes, N)
            if adv is not None:
                a['AP'].append(adv['precision'])
                a['AR'].append(adv['recall'])
                a['AF'].append(adv['f1'])
                a['AJ'].append(adv['jaccard'])
                a['AE'].append(adv['enrichment'])

            # 遮蔽恢复指标 (ARR, MDR, ACS)
            if mask_info is not None:
                arr = _deleted_endpoint_arr(pred, truth, mask_info)
                _append_mask_metrics(a, arr, f, mask_info)
                if prediction_records is not None:
                    prediction_records[-1]['metrics']['arr'] = arr
                    if not _raw_mixed_metrics(mask_info):
                        prediction_records[-1]['metrics']['acs'] = .4*f + .4*arr

            if compute_structure:
                den, con, dia = _structure_metrics(comm, adj, total_vol)
                a['Den'].append(den); a['Con'].append(con); a['Dia'].append(dia)

    results = {}
    for w in w_list:
        a = accum[w]
        results[w] = {
            'precision': float(np.mean(a['P'])) * 100 if a['P'] else 0.0,
            'recall': float(np.mean(a['R'])) * 100 if a['R'] else 0.0,
            'f1': float(np.mean(a['F'])) * 100 if a['F'] else 0.0,
            'jaccard': float(np.mean(a['J'])) * 100 if a['J'] else 0.0,
            'avg_size': float(np.mean(a['sizes'])) if a['sizes'] else 0.0,
            'cap': float(np.mean(a['Cap'])) if a['Cap'] else 0.0,
            'density': float(np.mean(a['Den'])) if a['Den'] else 0.0,
            'conductance': float(np.mean(a['Con'])) if a['Con'] else 0.0,
            'diameter': float(np.mean(a['Dia'])) if a['Dia'] else 0.0,
            'adv_precision': float(np.mean(a['AP'])) * 100 if a['AP'] else 0.0,
            'adv_recall': float(np.mean(a['AR'])) * 100 if a['AR'] else 0.0,
            'adv_f1': float(np.mean(a['AF'])) * 100 if a['AF'] else 0.0,
            'adv_jaccard': float(np.mean(a['AJ'])) * 100 if a['AJ'] else 0.0,
            'adv_enrichment': float(np.mean(a['AE'])) if a['AE'] else 0.0,
            'arr': float(np.mean(a['ARR'])) * 100 if a['ARR'] else 0.0,
            'mdr': float(np.mean(a['MDR'])) * 100 if a['MDR'] else 0.0,
            'acs': float(np.mean(a['ACS'])) * 100 if a['ACS'] else 0.0,
        }
        extra = ''
        if compute_structure:
            extra = (f" den={results[w]['density']:.3f}"
                     f" cond={results[w]['conductance']:.3f}"
                     f" diam={results[w]['diameter']:.2f}")
        cap_str = f" cap={results[w]['cap']:.1f}" if results[w]['cap'] > 0 else ""
        _finish_mask_metrics(results[w], a, mask_info)
        adv_extra = ''
        if a['AP']:
            adv_extra = (f" AdvP={results[w]['adv_precision']:.2f}"
                         f" AdvR={results[w]['adv_recall']:.2f}"
                         f" AdvF={results[w]['adv_f1']:.2f}"
                         f" AdvEn={results[w]['adv_enrichment']:.2f}")
        mask_extra = ''
        if mask_info is not None:
            mask_extra = format_mask_metrics(results[w], mask_info)
        print(f'[CS-greedy-dyn] w={w:<4} '
              f"P={results[w]['precision']:.2f} "
              f"R={results[w]['recall']:.2f} "
              f"F1={results[w]['f1']:.2f} "
              f"Jaccard={results[w]['jaccard']:.2f} "
              f"size={results[w]['avg_size']:.1f}{cap_str}{extra}{adv_extra}{mask_extra}")
    if predictions_output:
        import json
        with open(predictions_output, 'x', encoding='utf-8') as stream:
            json.dump(dict(include_query=include_query_in_pred,
                           per_query_metric_scale='fraction', summary_metric_scale='percent', results=results,
                           predictions=prediction_records), stream, ensure_ascii=False)
        print('[search-predictions]', predictions_output)
    if search_refine is not None:
        import json
        summary = {}
        for w, rows in refinement_metrics.items():
            metrics = {key: float(np.mean([r[key] for r in rows])) if rows else 0.
                       for key in ('precision','recall','f1','jaccard','arr')}
            summary[str(w)] = metrics
            tag = 'CS-prototype' if search_refine.get('mode') == 'prototype' else 'CS-refined'
            print(f'[{tag}] w=', w, metrics)
        with open(search_refine['output'], 'x', encoding='utf-8') as stream:
            json.dump(dict(config=search_refine, summary=summary, queries=refinement_records),
                      stream, ensure_ascii=False, indent=2)
        print('[search-refine] paired results:', search_refine['output'])
    return results

