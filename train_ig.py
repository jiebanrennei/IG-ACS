"""
意图引导的对抗-重构双视图对比学习 训练脚本

创新点一 (IG-ESAA): 意图向量注入边权重学习
创新点二 (AR-DVCL): 互补的对抗视图(减边)与重构视图(加边/恢复)

沿用 EDA-GCL 的节点分类台架 (cora_lcc 等) 验证机制能否跑通、不掉点。
意图向量可插拔: --intent_source encoder 用真实意图编码器,
否则回退为固定随机向量,保证开箱即跑。
"""

import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
# 缓解 Windows 上双份 OpenMP 运行时(libiomp5md.dll)在重度 MKL 矩阵运算时的 segfault。
# 必须在 import numpy/torch 之前设置; 外部已指定则尊重外部值。
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
# 显存碎片化缓解 (PyTorch >= 2.1 才支持 expandable_segments)
try:
    if torch.__version__ >= '2.1':
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
except Exception:
    pass

import argparse
import math
import os.path as osp
import random
import sys
from datetime import datetime
from time import perf_counter as t

from utils import set_everything, get_dataset, get_cs_dataset, CS_DATASETS

# 大图 mini-batch 训练支持
try:
    from torch_geometric.loader import NeighborLoader
    HAS_NEIGHBOR_LOADER = True
except ImportError:
    HAS_NEIGHBOR_LOADER = False

import numpy as np
import torch
import torch.nn.functional as F
import torch.nn as nn
from torch_geometric.nn import GCNConv, GATConv, SAGEConv, Node2Vec
from torch_geometric.data import Data
from torch_geometric.utils import to_undirected


# ===== CPU offload 开关 (默认关闭, 仅在 <=11GB GPU 上启用) =====
# 在 24GB+ 机器上跑时, 保持 IGACS_CPU_OFFLOAD_GCNC=0 (默认), 避免 CPU 传播的速度损失。
# 在 10-12GB 小 GPU 上跑 ACM 等大图时, 设置 IGACS_CPU_OFFLOAD_GCNC=1 启用 CPU 传播兜底。
_CPU_OFFLOAD_GCNC = os.environ.get("IGACS_CPU_OFFLOAD_GCNC", "0") == "1"

from model import Encoder, FrozenEmbeddingEncoder
from hii_gnn import HierarchicalIntentInjectedGNN
from multi_relation_fusion import MultiRelationEncoder
from edge_importance import SuspiciousNodeIdentifier
from ig_model import IntentGuidedAdversarialModel, IntentContrastiveModel, QueryIntentGenerator
from intent_prototypes import build_query_intent, validate_intent_checkpoint
from evaluation_runtime import resolve_device
from eval import (label_classification, community_search, community_search_greedy,
                  community_search_dynamic, community_search_greedy_dynamic,
                  community_search_rl, build_fixed_queries, _build_adj_list,
                  _cs_edge_index, format_mask_metrics)
from actor_critic import ActorCriticCommunityBuilder, train_actor_critic

torch.use_deterministic_algorithms(True)
torch.backends.cudnn.deterministic = True
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"


class _Tee:
    """把写入同时分发到多个流(控制台 + 日志文件),实现 tee 效果。"""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)
            s.flush()

    def flush(self):
        for s in self.streams:
            s.flush()


def build_reconstruction_edges(edge_index, observed_weight, candidate_edges, candidate_weight):
    """Append bidirectional candidate edges in the same order as their weights.

    Observed weights describe the upper half of the symmetric input graph.
    Concatenation preserves autograd for both observed and candidate weights.
    """
    weights = torch.cat([observed_weight, observed_weight], dim=0)
    if candidate_weight.numel() == 0:
        return edge_index, weights
    candidates = torch.cat([candidate_edges, candidate_edges.flip(0)], dim=1)
    candidate_weights = torch.cat([candidate_weight, candidate_weight], dim=0)
    return (torch.cat([edge_index, candidates], dim=1),
            torch.cat([weights, candidate_weights], dim=0))


def generate_ar_edge_weight(edge_info, temperature=1.0, bias=0.0001):
    """
    生成对抗视图(减边)与重构视图(加边/恢复)的互补边权重。

    对抗视图: 在现有边上做稀疏化(减边)。
    重构视图: 现有边互补子集 + 候选新边(加边),两部分合并。
    """
    device = edge_info['upper_edge_logits'].device
    logits_shape = edge_info['upper_edge_logits'].size()

    # ---- 对抗视图权重 (上三角 logits) ----
    eps_adv = (bias - (1 - bias)) * torch.rand(logits_shape) + (1 - bias)
    gate_adv = (torch.log(eps_adv) - torch.log(1 - eps_adv)).to(device)
    adv_edge_weight = torch.sigmoid(
        (gate_adv + edge_info['upper_edge_logits']) / temperature
    ).squeeze()

    # ---- 重构视图权重 (下三角 logits, 现有边部分) ----
    eps_rec = (bias - (1 - bias)) * torch.rand(logits_shape) + (1 - bias)
    gate_rec = (torch.log(eps_rec) - torch.log(1 - eps_rec)).to(device)
    rec_edge_weight = torch.sigmoid(
        (gate_rec + edge_info['lower_edge_logits']) / temperature
    ).squeeze()

    # ---- 对抗正则化: 鼓励/控制两视图差异 ----
    reg = F.l1_loss(adv_edge_weight, rec_edge_weight)

    # ---- 互补硬阈值: 每条现有边只归属一个视图 ----
    noise = torch.randn_like(adv_edge_weight) * 1e-7
    mask = (adv_edge_weight + noise) > (rec_edge_weight + noise)
    adv_edge_weight = torch.where(mask, adv_edge_weight, torch.tensor(0.).to(device))
    rec_edge_weight = torch.where(~mask, rec_edge_weight, torch.tensor(0.).to(device))

    # ---- 候选新边权重 (加边) ----
    cand_logits = edge_info['cand_edge_logits']
    if cand_logits.numel() > 0:
        cand_shape = cand_logits.size()
        eps_c = (bias - (1 - bias)) * torch.rand(cand_shape) + (1 - bias)
        gate_c = (torch.log(eps_c) - torch.log(1 - eps_c)).to(device)
        cand_edge_weight = torch.sigmoid(
            (gate_c + cand_logits) / temperature
        ).squeeze(-1)
        if cand_edge_weight.dim() == 0:
            cand_edge_weight = cand_edge_weight.unsqueeze(0)
    else:
        cand_edge_weight = torch.zeros(0, device=device)

    return adv_edge_weight, rec_edge_weight, reg, cand_edge_weight


def build_intent_vector(source, query, intent_dim, device, seed,
                        encoder_name='paraphrase-multilingual-MiniLM-L12-v2',
                        library_path=None):
    """构建意图向量。encoder 不可用时回退为固定随机向量。"""
    if source == 'encoder':
        try:
            from adversarial_intent_encoder import SimpleIntentEncoder
            enc = SimpleIntentEncoder(intent_dim=intent_dim,
                                      library_path=library_path,
                                      encoder_name=encoder_name)
            with torch.no_grad():
                iv, _ = enc(query, top_k_patterns=5)
            iv = iv.squeeze(0).float().to(device)
            print(f"[intent] source=encoder ({encoder_name}), dim={intent_dim}")
            return F.normalize(iv, dim=-1)
        except Exception as e:
            print(f"[intent] 编码器不可用 ({e}); 回退为随机意图向量")

    g = torch.Generator().manual_seed(seed)
    iv = torch.randn(intent_dim, generator=g)
    return F.normalize(iv, dim=-1).to(device)


def extract_node_time(data):
    for name in ('node_time', 'timestamps', 'time'):
        value = getattr(data, name, None)
        if value is None:
            continue
        if not torch.is_tensor(value):
            value = torch.as_tensor(value)
        return value.to(data.x.device)
    return None


def filter_upper_edges(edges):
    u, v = edges[0], edges[1]
    mask = u < v
    return torch.stack([u[mask], v[mask]], dim=0)


def parse_topk_arg(value):
    parsed = []
    for item in value.split(','):
        item = item.strip()
        if not item:
            continue
        parsed.append('oracle' if item.lower() == 'oracle' else int(item))
    return tuple(parsed)


def parse_float_list_arg(value):
    return tuple(float(item.strip()) for item in value.split(',') if item.strip())


def perturb_edge_index(edge_index, num_nodes, mode='none', rate=0.0, seed=0):
    if mode == 'none' or rate <= 0:
        return edge_index

    device = edge_index.device
    upper = filter_upper_edges(edge_index)
    num_edges = upper.size(1)
    if num_edges == 0:
        return edge_index

    g = torch.Generator(device='cpu').manual_seed(seed)
    keep = torch.ones(num_edges, dtype=torch.bool)
    num_change = min(num_edges, max(1, int(num_edges * rate)))

    if mode in ('drop', 'rewire'):
        drop_idx = torch.randperm(num_edges, generator=g)[:num_change]
        keep[drop_idx] = False
    kept = upper[:, keep].cpu()

    add_edges = []
    if mode in ('add', 'rewire'):
        existing = set((int(a), int(b)) for a, b in zip(upper[0].cpu(), upper[1].cpu()))
        attempts = 0
        max_attempts = max(1000, num_change * 50)
        while len(add_edges) < num_change and attempts < max_attempts:
            attempts += 1
            u = int(torch.randint(0, num_nodes, (1,), generator=g).item())
            v = int(torch.randint(0, num_nodes, (1,), generator=g).item())
            if u == v:
                continue
            a, b = (u, v) if u < v else (v, u)
            if (a, b) in existing:
                continue
            existing.add((a, b))
            add_edges.append((a, b))

    if add_edges:
        add_t = torch.tensor(add_edges, dtype=torch.long).t()
        kept = torch.cat([kept, add_t], dim=1)
    if kept.numel() == 0:
        kept = upper.cpu()

    rev = kept.flip(0)
    return torch.cat([kept, rev], dim=1).to(device)


def build_ic_spnm_args(z_rec, data, q_epoch, intent_vector, intent_generator,
                       contrastive_model, qc_adj, node_score, args, rng_q):
    if qc_adj is None or args.lambda_ic_spnm <= 0:
        return None, None

    N = data.num_nodes
    dev = data.x.device
    B = max(1, int(args.ic_spnm_num_queries))
    m = max(1, int(args.ic_spnm_pos))
    n = max(1, int(args.ic_spnm_neg))
    hard_pool = max(n, int(args.ic_spnm_hard_pool))
    pos_mode = getattr(args, 'ic_spnm_pos_mode', 'neighbor')
    frontier_hops = max(1, int(getattr(args, 'ic_spnm_frontier_hops', 2)))
    frontier_ratio = min(1.0, max(0.0, float(getattr(args, 'ic_spnm_frontier_ratio', 0.5))))
    frontier_pool = max(1, int(getattr(args, 'ic_spnm_frontier_pool', 128)))
    frontier_conn_beta = max(0.0, float(getattr(args, 'ic_spnm_frontier_conn_beta', 0.2)))
    frontier_min_align = float(getattr(args, 'ic_spnm_frontier_min_align', -1.0))

    with torch.no_grad():
        z_norm = F.normalize(z_rec.detach(), dim=-1)
        z_align = F.normalize(contrastive_model.intent_proj(z_rec.detach()), dim=-1)
        susp = None
        if (node_score is not None and args.ic_spnm_suspicious_alpha > 0
                and not args.no_ic_spnm_suspicious):
            susp = node_score.detach().float()
            susp = (susp - susp.min()) / (susp.max() - susp.min() + 1e-8)

    def _score_nodes(cands, iq_n, visited=None, frontier_weight=False):
        if not cands:
            return [], [], [], []
        cand_list = list(dict.fromkeys(int(c) for c in cands))
        cand_t = torch.tensor(cand_list, device=dev)
        align_t = z_align[cand_t] @ iq_n
        conn_vals = []
        if visited is None:
            conn_vals = [0.0] * len(cand_list)
        else:
            for cand in cand_list:
                c_nbrs = qc_adj[int(cand)]
                conn_vals.append(len(c_nbrs & visited) / max(1, len(c_nbrs)))
        conn_t = torch.tensor(conn_vals, dtype=torch.float, device=dev)
        if frontier_weight:
            score_t = 0.5 * align_t + frontier_conn_beta * conn_t
        else:
            score_t = align_t.clone()
        if susp is not None:
            score_t = score_t + args.ic_spnm_suspicious_alpha * susp[cand_t]
        return cand_list, align_t, conn_t, score_t

    def _top_neighbor_positives(nbrs, iq_n, k):
        cand_list, align_t, conn_t, score_t = _score_nodes(nbrs, iq_n)
        if not cand_list or k <= 0:
            return []
        top_k = min(k, len(cand_list))
        rank = torch.topk(score_t, top_k).indices.cpu().tolist()
        items = []
        for idx in rank:
            items.append({
                'node': cand_list[idx],
                'align': float(align_t[idx].item()),
                'conn': float(conn_t[idx].item()),
                'score': float(score_t[idx].item()),
                'hop': 1,
            })
        return items

    def _frontier_positives(qi, iq_n):
        visited = {int(qi)}
        frontier = set(qc_adj[int(qi)])
        selected = []
        per_step = max(1, int(np.ceil(frontier_pool / frontier_hops)))
        for hop in range(1, frontier_hops + 1):
            cand = [c for c in frontier if c not in visited and c != qi]
            if len(cand) > frontier_pool:
                cand = np.random.choice(np.array(cand, dtype=np.int64),
                                        size=frontier_pool, replace=False).tolist()
            cand_list, align_t, conn_t, score_t = _score_nodes(
                cand, iq_n, visited=visited, frontier_weight=True)
            if not cand_list:
                break
            keep = (align_t >= frontier_min_align).nonzero(as_tuple=False).view(-1)
            if keep.numel() == 0:
                break
            top_k = min(per_step, int(keep.numel()))
            local_rank = torch.topk(score_t[keep], top_k).indices
            rank = keep[local_rank].cpu().tolist()
            new_nodes = []
            for idx in rank:
                node = cand_list[idx]
                selected.append({
                    'node': node,
                    'align': float(align_t[idx].item()),
                    'conn': float(conn_t[idx].item()),
                    'score': float(score_t[idx].item()),
                    'hop': hop,
                })
                new_nodes.append(node)
            visited.update(new_nodes)
            next_frontier = set()
            for node in new_nodes:
                next_frontier.update(qc_adj[int(node)])
            frontier = (frontier | next_frontier) - visited
        return selected[:frontier_pool]

    q_first = int(q_epoch) if intent_generator is not None else int(
        torch.randint(0, N, (1,), generator=rng_q).item())
    extra = torch.randint(0, N, (max(0, B - 1),), generator=rng_q).tolist()
    q_list = [q_first] + extra

    pos_rows, neg_rows, pos_weight_rows, neg_weight_rows = [], [], [], []
    valid_q, intent_list = [], []
    pos_align_stats, pos_align_std_stats, neg_sim_stats = [], [], []
    neg_intent_stats, neg_struct_stats = [], []
    frontier_frac_stats, pos_hop_stats, pos_unique_stats = [], [], []

    for qi in q_list:
        qi = int(qi)
        nbrs = list(qc_adj[qi])
        nbr_set = set(nbrs)
        if len(nbrs) == 0:
            continue

        if intent_generator is not None:
            iq = intent_generator(data.x[qi])
        else:
            iq = intent_vector
        with torch.no_grad():
            iq_n = F.normalize(iq.detach(), dim=-1)
            if pos_mode == 'neighbor':
                pos_items = _top_neighbor_positives(nbrs, iq_n, m)
            else:
                frontier_items = _frontier_positives(qi, iq_n)
                boundary_items = [item for item in frontier_items if item['node'] not in nbr_set]
                first_hop_items = [item for item in frontier_items if item['node'] in nbr_set]
                if pos_mode == 'mix':
                    frontier_k = int(round(m * frontier_ratio))
                    neighbor_k = max(0, m - frontier_k)
                    pos_items = _top_neighbor_positives(nbrs, iq_n, neighbor_k)
                    pos_items.extend(boundary_items[:frontier_k])
                    pos_items.extend(first_hop_items[:max(0, m - len(pos_items))])
                else:
                    pos_items = boundary_items[:m]
                    pos_items.extend(first_hop_items[:max(0, m - len(pos_items))])
                if len(pos_items) == 0:
                    pos_items = _top_neighbor_positives(nbrs, iq_n, m)

            dedup, seen = [], set()
            for item in pos_items:
                node = int(item['node'])
                if node == qi or node in seen:
                    continue
                seen.add(node)
                dedup.append(item)
                if len(dedup) >= m:
                    break
            if len(dedup) == 0:
                continue
            unique_count = len(dedup)
            if len(dedup) < m:
                pad_idx = torch.randint(0, len(dedup), (m - len(dedup),), generator=rng_q).tolist()
                dedup.extend([dedup[i].copy() for i in pad_idx])

            pos_ids = [int(item['node']) for item in dedup[:m]]
            pos_align = torch.tensor([item['align'] for item in dedup[:m]],
                                     dtype=torch.float, device=dev)
            pos_hops = torch.tensor([item['hop'] for item in dedup[:m]],
                                    dtype=torch.float, device=dev)
            if pos_mode == 'neighbor':
                pos_weight_score = torch.tensor([item['score'] for item in dedup[:m]],
                                                dtype=torch.float, device=dev)
                pos_weight = torch.softmax(pos_weight_score / args.ic_spnm_tau_gate, dim=0)
            else:
                pos_weight_score = torch.tensor([
                    0.5 * item['align'] + frontier_conn_beta * item['conn']
                    + (args.ic_spnm_suspicious_alpha * float(susp[item['node']].item())
                       if susp is not None else 0.0)
                    for item in dedup[:m]
                ], dtype=torch.float, device=dev)
                pos_weight = torch.softmax(
                    pos_weight_score / max(float(args.ic_spnm_tau_gate), 0.5), dim=0)
            pos_sel = torch.tensor(pos_ids, device=dev)

            excluded = set(nbrs)
            excluded.update(pos_ids)
            excluded.add(qi)
            allowed = np.array([i for i in range(N) if i not in excluded], dtype=np.int64)
            if allowed.size == 0:
                continue
            pool_size = min(hard_pool, allowed.size)
            pool_np = np.random.choice(allowed, size=pool_size, replace=False)
            pool_t = torch.tensor(pool_np, device=dev)

            emb_sim = z_norm[pool_t] @ z_norm[qi]
            neg_intent = z_align[pool_t] @ iq_n
            q_nbrs = qc_adj[qi]
            cn_scores = []
            q_den = len(q_nbrs) + 1
            for cand in pool_np.tolist():
                c_nbrs = qc_adj[int(cand)]
                cn = len(q_nbrs & c_nbrs) / np.sqrt(q_den * (len(c_nbrs) + 1))
                cn_scores.append(cn)
            cn_t = torch.tensor(cn_scores, dtype=torch.float, device=dev)

            neg_score = (emb_sim
                         - args.ic_spnm_intent_beta * neg_intent
                         - args.ic_spnm_struct_beta * cn_t)
            k_neg = min(n, pool_size)
            neg_rank = torch.topk(neg_score, k_neg).indices
            neg_sel = pool_t[neg_rank]
            neg_w = torch.ones(k_neg, device=dev)
            if k_neg < n:
                pad_idx = torch.randint(0, k_neg, (n - k_neg,), generator=rng_q).to(dev)
                neg_sel = torch.cat([neg_sel, neg_sel[pad_idx]], dim=0)
                neg_w = torch.cat([neg_w, neg_w[pad_idx]], dim=0)

        pos_rows.append(pos_sel.cpu().numpy())
        neg_rows.append(neg_sel.cpu().numpy())
        pos_weight_rows.append(pos_weight.detach())
        neg_weight_rows.append(neg_w.detach())
        valid_q.append(qi)
        intent_list.append(iq)
        pos_align_stats.append(float(pos_align.mean().item()))
        pos_align_std_stats.append(float(pos_align.std(unbiased=False).item()))
        neg_sim_stats.append(float(emb_sim[neg_rank].mean().item()))
        neg_intent_stats.append(float(neg_intent[neg_rank].mean().item()))
        neg_struct_stats.append(float(cn_t[neg_rank].mean().item()))
        frontier_frac_stats.append(float(np.mean([node not in nbr_set for node in pos_ids])))
        pos_hop_stats.append(float(pos_hops.mean().item()))
        pos_unique_stats.append(float(unique_count))

    if not valid_q:
        return None, None

    ic_spnm_args = dict(
        z=z_rec,
        q_idx=torch.tensor(valid_q, device=dev),
        intent_batch=torch.stack(intent_list),
        pos_idx=torch.tensor(np.stack(pos_rows), device=dev),
        neg_idx=torch.tensor(np.stack(neg_rows), device=dev),
        pos_weight=torch.stack(pos_weight_rows).to(dev),
        neg_weight=torch.stack(neg_weight_rows).to(dev),
        tau_gate=args.ic_spnm_tau_gate,
    )
    stats = {
        'valid_q': len(valid_q),
        'pos_align': float(np.mean(pos_align_stats)),
        'pos_align_std': float(np.mean(pos_align_std_stats)),
        'neg_sim': float(np.mean(neg_sim_stats)),
        'neg_intent': float(np.mean(neg_intent_stats)),
        'neg_struct': float(np.mean(neg_struct_stats)),
        'frontier_frac': float(np.mean(frontier_frac_stats)),
        'pos_hop': float(np.mean(pos_hop_stats)),
        'pos_unique': float(np.mean(pos_unique_stats)),
    }
    return ic_spnm_args, stats


def effective_ilssc_lambda(args, epoch):
    base = float(args.lambda_ilssc)
    if base <= 0:
        return 0.0
    warmup = max(0, int(args.ilssc_warmup_epochs))
    ramp = max(0, int(args.ilssc_ramp_epochs))
    if epoch <= warmup:
        return 0.0
    if ramp > 0:
        progress = min(1.0, max(0.0, (epoch - warmup) / float(ramp)))
        return base * progress
    return base


class IntentDistributionMemory:
    def __init__(self, args, device):
        self.args = args
        self.device = device
        self.proto = None
        self.dist_norm = None
        self.confidence = None
        self.last_update_epoch = -1
        self.updated_this_epoch = False

    def _candidate_index(self, N, node_score, rng_q):
        pool = int(getattr(self.args, 'intent_dist_anchor_pool', 0))
        mode = getattr(self.args, 'intent_dist_proto_mode', 'random')
        if pool <= 0 or pool >= N:
            return torch.arange(N, device=self.device)
        pool = max(2, pool)
        if mode == 'score' and node_score is not None:
            return torch.topk(node_score.detach().float(), min(pool, N)).indices.to(self.device)
        return torch.randperm(N, generator=rng_q)[:pool].to(self.device)

    def _sample_prototypes(self, z_norm, node_score, rng_q):
        N = z_norm.size(0)
        K = min(N, max(2, int(getattr(self.args, 'intent_dist_k', 16))))
        cand_idx = self._candidate_index(N, node_score, rng_q)
        cand_z = z_norm[cand_idx]
        if cand_idx.numel() <= K:
            return F.normalize(cand_z[:K], dim=-1)

        mode = getattr(self.args, 'intent_dist_proto_mode', 'random')
        if mode == 'score' and node_score is not None:
            first = int(torch.argmax(node_score.detach().float()[cand_idx]).item())
        else:
            first = int(torch.randint(0, cand_idx.numel(), (1,), generator=rng_q).item())
        selected = [first]
        selected_mask = torch.zeros(cand_idx.numel(), dtype=torch.bool, device=self.device)
        selected_mask[first] = True
        min_dist = 1.0 - (cand_z @ cand_z[first])
        min_dist = min_dist.masked_fill(selected_mask, float('-inf'))
        for _ in range(1, K):
            next_idx = int(torch.argmax(min_dist).item())
            selected.append(next_idx)
            selected_mask[next_idx] = True
            dist = 1.0 - (cand_z @ cand_z[next_idx])
            min_dist = torch.minimum(min_dist, dist).masked_fill(selected_mask, float('-inf'))
        return F.normalize(cand_z[torch.tensor(selected, device=self.device)], dim=-1)

    def maybe_update(self, epoch, z_rec, node_score, rng_q):
        self.updated_this_epoch = False
        warmup = max(0, int(getattr(self.args, 'intent_dist_memory_warmup', 0)))
        if epoch <= warmup:
            return False
        interval = max(1, int(getattr(self.args, 'intent_dist_update_interval', 10)))
        if self.proto is not None and (epoch - self.last_update_epoch) < interval:
            with torch.no_grad():
                z_norm = F.normalize(z_rec.detach(), dim=-1)
                tau = max(1e-6, float(getattr(self.args, 'intent_dist_tau', 0.2)))
                dist = torch.softmax((z_norm @ self.proto.t()) / tau, dim=-1)
                self.dist_norm = F.normalize(dist, dim=-1).detach()
                top2 = torch.topk(dist, min(2, dist.size(1)), dim=-1).values
                if top2.size(1) == 1:
                    self.confidence = top2[:, 0].detach()
                else:
                    self.confidence = (top2[:, 0] - top2[:, 1]).detach()
            return False

        with torch.no_grad():
            z_norm = F.normalize(z_rec.detach(), dim=-1)
            new_proto = self._sample_prototypes(z_norm, node_score, rng_q)
            if self.proto is not None and self.proto.shape == new_proto.shape:
                ema = min(0.999, max(0.0, float(getattr(self.args, 'intent_dist_ema', 0.7))))
                new_proto = F.normalize(ema * self.proto + (1.0 - ema) * new_proto, dim=-1)
            tau = max(1e-6, float(getattr(self.args, 'intent_dist_tau', 0.2)))
            dist = torch.softmax((z_norm @ new_proto.t()) / tau, dim=-1)
            self.proto = new_proto.detach()
            self.dist_norm = F.normalize(dist, dim=-1).detach()
            top2 = torch.topk(dist, min(2, dist.size(1)), dim=-1).values
            if top2.size(1) == 1:
                self.confidence = top2[:, 0].detach()
            else:
                self.confidence = (top2[:, 0] - top2[:, 1]).detach()
            self.last_update_epoch = int(epoch)
            self.updated_this_epoch = True
        return True


def _build_intent_dist_context(z_norm, node_score, args, rng_q, dev):
    if not getattr(args, 'ilssc_use_intent_dist', False):
        return None
    N = z_norm.size(0)
    K = min(N, max(2, int(args.intent_dist_k)))
    tau = max(1e-6, float(args.intent_dist_tau))
    if getattr(args, 'intent_dist_proto_mode', 'random') == 'score' and node_score is not None:
        proto_idx = torch.topk(node_score.detach().float(), K).indices.to(dev)
    else:
        proto_idx = torch.randperm(N, generator=rng_q)[:K].to(dev)
    proto = F.normalize(z_norm[proto_idx], dim=-1)
    dist = torch.softmax((z_norm @ proto.t()) / tau, dim=-1)
    dist_norm = F.normalize(dist, dim=-1)
    return dist_norm


def build_ilssc_args(z_rec, data, q_epoch, intent_vector, intent_generator,
                     contrastive_model, qc_adj, node_score, args, rng_q,
                     intent_dist_memory=None):
    if qc_adj is None or args.lambda_ilssc <= 0:
        return None, None

    N = data.num_nodes
    dev = data.x.device
    B = max(1, int(args.ilssc_num_queries))
    S = max(1, int(args.ilssc_seed_size))
    K = max(1, int(args.ilssc_neg))
    hops = max(1, int(args.ilssc_hops))
    frontier_pool = max(1, int(args.ilssc_frontier_pool))
    hard_pool = max(K, int(args.ilssc_hard_pool))
    min_align = float(args.ilssc_min_align)
    tau_gate = max(1e-6, float(args.ilssc_tau_gate))

    with torch.no_grad():
        z_norm = F.normalize(z_rec.detach(), dim=-1)
        z_align = F.normalize(contrastive_model.intent_proj(z_rec.detach()), dim=-1)
        if intent_dist_memory is not None and intent_dist_memory.dist_norm is not None:
            intent_dist = intent_dist_memory.dist_norm
            intent_conf = intent_dist_memory.confidence
        else:
            intent_dist = _build_intent_dist_context(z_norm, node_score, args, rng_q, dev)
            intent_conf = None
    dist_beta = float(getattr(args, 'intent_dist_beta', 0.0))
    high_beta = float(getattr(args, 'ilssc_high_order_beta', 0.0))
    conf_tau = max(1e-6, float(getattr(args, 'intent_dist_conf_tau', 0.05)))
    min_conf = float(getattr(args, 'intent_dist_min_conf', 0.0))

    def _confidence_gate(qi, node_t):
        if intent_conf is None:
            return torch.ones(node_t.size(0), dtype=torch.float, device=dev)
        conf_q = intent_conf[int(qi)]
        conf_t = intent_conf[node_t]
        return torch.sigmoid((conf_q * conf_t - min_conf) / conf_tau)

    def _high_order_scores(qi, cand_list):
        if high_beta <= 0:
            return torch.zeros(len(cand_list), dtype=torch.float, device=dev)
        q_nbrs = qc_adj[int(qi)]
        q_deg = max(1, len(q_nbrs))
        vals = []
        for cand in cand_list:
            c_nbrs = qc_adj[int(cand)]
            vals.append(len(q_nbrs & c_nbrs) / math.sqrt(q_deg * max(1, len(c_nbrs))))
        return torch.tensor(vals, dtype=torch.float, device=dev)

    def _score_seed_candidates(cands, qi, iq_n, visited):
        cand_list = list(dict.fromkeys(int(c) for c in cands
                                       if int(c) != int(qi) and int(c) not in visited))
        if not cand_list:
            return [], None, None, None, None, None, None, None
        cand_t = torch.tensor(cand_list, device=dev)
        align_t = z_align[cand_t] @ iq_n
        sim_t = z_norm[cand_t] @ z_norm[int(qi)]
        if intent_dist is not None:
            dist_t = intent_dist[cand_t] @ intent_dist[int(qi)]
            gate_t = _confidence_gate(qi, cand_t)
        else:
            dist_t = torch.zeros_like(sim_t)
            gate_t = torch.ones_like(sim_t)
        if intent_conf is not None:
            conf_t = intent_conf[cand_t]
        else:
            conf_t = torch.zeros_like(sim_t)
        high_t = _high_order_scores(qi, cand_list)
        conn_vals = []
        for cand in cand_list:
            c_nbrs = qc_adj[int(cand)]
            conn_vals.append(len(c_nbrs & visited) / max(1, len(c_nbrs)))
        conn_t = torch.tensor(conn_vals, dtype=torch.float, device=dev)
        score_t = (align_t
                   + args.ilssc_sim_beta * sim_t
                   + args.ilssc_conn_beta * conn_t
                   + high_beta * high_t
                   + dist_beta * gate_t * dist_t)
        return cand_list, align_t, sim_t, conn_t, dist_t, gate_t, conf_t, high_t, score_t

    def _mine_seed(qi, iq_n):
        visited = {int(qi)}
        frontier = set(qc_adj[int(qi)])
        selected = []
        for hop in range(1, hops + 1):
            if len(selected) >= S or not frontier:
                break
            cand = [c for c in frontier if c not in visited and c != qi]
            if len(cand) > frontier_pool:
                cand = np.random.choice(np.array(cand, dtype=np.int64),
                                        size=frontier_pool, replace=False).tolist()
            cand_list, align_t, sim_t, conn_t, dist_t, gate_t, conf_t, high_t, score_t = _score_seed_candidates(
                cand, qi, iq_n, visited)
            if not cand_list:
                break
            keep = (align_t >= min_align).nonzero(as_tuple=False).view(-1)
            if keep.numel() == 0:
                break
            take = min(S - len(selected), int(keep.numel()))
            rank = keep[torch.topk(score_t[keep], take).indices].cpu().tolist()
            new_nodes = []
            for idx in rank:
                node = int(cand_list[idx])
                selected.append({
                    'node': node,
                    'align': float(align_t[idx].item()),
                    'sim': float(sim_t[idx].item()),
                    'conn': float(conn_t[idx].item()),
                    'dist': float(dist_t[idx].item()),
                    'gate': float(gate_t[idx].item()),
                    'conf': float(conf_t[idx].item()),
                    'high': float(high_t[idx].item()),
                    'score': float(score_t[idx].item()),
                    'hop': hop,
                })
                new_nodes.append(node)
            visited.update(new_nodes)
            next_frontier = set()
            for node in new_nodes:
                next_frontier.update(qc_adj[int(node)])
            frontier = (frontier | next_frontier) - visited
        return selected

    q_first = int(q_epoch) if intent_generator is not None else int(
        torch.randint(0, N, (1,), generator=rng_q).item())
    extra = torch.randint(0, N, (max(0, B - 1),), generator=rng_q).tolist()
    q_list = [q_first] + extra

    seed_rows, neg_rows, seed_weight_rows = [], [], []
    valid_q, intent_list = [], []
    seed_align_stats, seed_sim_stats, seed_conn_stats, seed_dist_stats = [], [], [], []
    seed_high_stats = []
    seed_conf_stats, seed_gate_stats, q_conf_stats = [], [], []
    seed_unique_stats, neg_sim_stats, neg_dist_stats = [], [], []
    neg_high_stats = []
    neg_conf_stats, neg_gate_stats = [], []

    for qi in q_list:
        qi = int(qi)
        if len(qc_adj[qi]) == 0:
            continue
        if intent_generator is not None:
            iq = intent_generator(data.x[qi])
        else:
            iq = intent_vector

        with torch.no_grad():
            iq_n = F.normalize(iq.detach(), dim=-1)
            seed_items = _mine_seed(qi, iq_n)
            if len(seed_items) == 0:
                cand_list, align_t, sim_t, conn_t, dist_t, gate_t, conf_t, high_t, score_t = _score_seed_candidates(
                    qc_adj[qi], qi, iq_n, {qi})
                if not cand_list:
                    continue
                take = min(S, len(cand_list))
                rank = torch.topk(score_t, take).indices.cpu().tolist()
                seed_items = [{
                    'node': int(cand_list[idx]),
                    'align': float(align_t[idx].item()),
                    'sim': float(sim_t[idx].item()),
                    'conn': float(conn_t[idx].item()),
                    'dist': float(dist_t[idx].item()),
                    'gate': float(gate_t[idx].item()),
                    'conf': float(conf_t[idx].item()),
                    'high': float(high_t[idx].item()),
                    'score': float(score_t[idx].item()),
                    'hop': 1,
                } for idx in rank]
            if len(seed_items) == 0:
                continue
            unique_count = len({int(item['node']) for item in seed_items})
            if len(seed_items) < S:
                pad_idx = torch.randint(0, len(seed_items), (S - len(seed_items),),
                                        generator=rng_q).tolist()
                seed_items.extend([seed_items[i].copy() for i in pad_idx])
            seed_items = seed_items[:S]
            seed_ids = [int(item['node']) for item in seed_items]
            seed_score = torch.tensor([item['score'] for item in seed_items],
                                      dtype=torch.float, device=dev)
            seed_weight = torch.softmax(seed_score / tau_gate, dim=0)

            excluded = set(seed_ids)
            excluded.update(qc_adj[qi])
            excluded.add(qi)
            allowed = np.array([i for i in range(N) if i not in excluded], dtype=np.int64)
            if allowed.size == 0:
                allowed = np.array([i for i in range(N) if i != qi and i not in set(seed_ids)],
                                   dtype=np.int64)
            if allowed.size == 0:
                continue
            pool_size = min(hard_pool, allowed.size)
            pool_np = np.random.choice(allowed, size=pool_size, replace=False)
            pool_t = torch.tensor(pool_np, device=dev)
            emb_sim = z_norm[pool_t] @ z_norm[qi]
            neg_intent = z_align[pool_t] @ iq_n
            seed_set = set(seed_ids)
            struct_scores = []
            for cand in pool_np.tolist():
                c_nbrs = qc_adj[int(cand)]
                struct_scores.append(len(c_nbrs & seed_set) / max(1, len(c_nbrs)))
            struct_t = torch.tensor(struct_scores, dtype=torch.float, device=dev)
            neg_high = _high_order_scores(qi, pool_np.tolist())
            if intent_dist is not None:
                neg_dist = intent_dist[pool_t] @ intent_dist[qi]
                neg_gate = _confidence_gate(qi, pool_t)
            else:
                neg_dist = torch.zeros_like(emb_sim)
                neg_gate = torch.ones_like(emb_sim)
            if intent_conf is not None:
                neg_conf = intent_conf[pool_t]
                q_conf = intent_conf[qi]
            else:
                neg_conf = torch.zeros_like(emb_sim)
                q_conf = torch.tensor(0.0, device=dev)
            neg_score = emb_sim - args.ilssc_struct_beta * struct_t - high_beta * neg_high
            if args.ilssc_neg_mode == 'hard':
                neg_score = neg_score + args.ilssc_intent_beta * neg_intent + dist_beta * neg_gate * neg_dist
            else:
                neg_score = neg_score - args.ilssc_intent_beta * neg_intent - dist_beta * neg_gate * neg_dist

            k_neg = min(K, pool_size)
            neg_rank = torch.topk(neg_score, k_neg).indices
            neg_sel = pool_t[neg_rank]
            if k_neg < K:
                pad_idx = torch.randint(0, k_neg, (K - k_neg,), generator=rng_q).to(dev)
                neg_sel = torch.cat([neg_sel, neg_sel[pad_idx]], dim=0)

        seed_rows.append(np.array(seed_ids, dtype=np.int64))
        neg_rows.append(neg_sel.cpu().numpy())
        seed_weight_rows.append(seed_weight.detach())
        valid_q.append(qi)
        intent_list.append(iq)
        seed_align_stats.append(float(np.mean([item['align'] for item in seed_items])))
        seed_sim_stats.append(float(np.mean([item['sim'] for item in seed_items])))
        seed_conn_stats.append(float(np.mean([item['conn'] for item in seed_items])))
        seed_dist_stats.append(float(np.mean([item['dist'] for item in seed_items])))
        seed_high_stats.append(float(np.mean([item['high'] for item in seed_items])))
        seed_conf_stats.append(float(np.mean([item['conf'] for item in seed_items])))
        seed_gate_stats.append(float(np.mean([item['gate'] for item in seed_items])))
        q_conf_stats.append(float(q_conf.item()))
        seed_unique_stats.append(float(unique_count))
        neg_sim_stats.append(float(emb_sim[neg_rank].mean().item()))
        neg_dist_stats.append(float(neg_dist[neg_rank].mean().item()))
        neg_high_stats.append(float(neg_high[neg_rank].mean().item()))
        neg_conf_stats.append(float(neg_conf[neg_rank].mean().item()))
        neg_gate_stats.append(float(neg_gate[neg_rank].mean().item()))

    if not valid_q:
        return None, None

    ilssc_args = dict(
        z=z_rec,
        q_idx=torch.tensor(valid_q, device=dev),
        intent_batch=torch.stack(intent_list),
        seed_idx=torch.tensor(np.stack(seed_rows), device=dev),
        neg_idx=torch.tensor(np.stack(neg_rows), device=dev),
        seed_weight=torch.stack(seed_weight_rows).to(dev),
        proto_alpha=args.ilssc_proto_alpha,
        tau_gate=args.ilssc_tau_gate,
        gate_mode=args.ilssc_gate_mode,
    )
    stats = {
        'valid_q': len(valid_q),
        'seed_align': float(np.mean(seed_align_stats)),
        'seed_sim': float(np.mean(seed_sim_stats)),
        'seed_conn': float(np.mean(seed_conn_stats)),
        'seed_dist': float(np.mean(seed_dist_stats)),
        'seed_high': float(np.mean(seed_high_stats)),
        'seed_conf': float(np.mean(seed_conf_stats)),
        'seed_gate': float(np.mean(seed_gate_stats)),
        'q_conf': float(np.mean(q_conf_stats)),
        'seed_unique': float(np.mean(seed_unique_stats)),
        'neg_sim': float(np.mean(neg_sim_stats)),
        'neg_dist': float(np.mean(neg_dist_stats)),
        'neg_high': float(np.mean(neg_high_stats)),
        'neg_conf': float(np.mean(neg_conf_stats)),
        'neg_gate': float(np.mean(neg_gate_stats)),
        'id_updated': int(bool(intent_dist_memory is not None and intent_dist_memory.updated_this_epoch)),
    }
    return ilssc_args, stats


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='cora_lcc')
    parser.add_argument('--perturbed_data', type=str, default=None,
                        help='Path to perturbed dataset file (e.g., data/ACM_pert_combined_medium_seed0.pt). '
                             'If None, use original dataset.')
    parser.add_argument('--seed', type=int, default=123)
    parser.add_argument('--learning_rate_train', type=float, default=0.001)
    parser.add_argument('--learning_rate_adv', type=float, default=0.0005)
    parser.add_argument('--num_hidden', type=int, default=1024)
    parser.add_argument('--num_proj_hidden', type=int, default=1024)
    parser.add_argument('--num_edge_hidden', type=int, default=64)
    parser.add_argument('--activation', type=str, default='prelu')
    parser.add_argument('--base_model', type=str, default='GCNConv',
                        choices=['GCNConv', 'GATConv', 'SAGEConv'],
                        help='GNN conv layer for vanilla encoder (gcn/hii ignores this)')
    parser.add_argument('--num_layers', type=int, default=2)
    parser.add_argument('--tau', type=float, default=0.4)
    parser.add_argument('--num_epochs', type=int, default=200)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto',
                        help='Execution device; CPU is also supported for checkpoint evaluation')
    parser.add_argument('--cpu_threads', type=int, default=4,
                        help='PyTorch CPU worker threads when executing on CPU')
    parser.add_argument('--skip_classification', action='store_true',
                        help='Skip auxiliary linear classification; still evaluate all community queries')
    parser.add_argument('--wd_train', type=float, default=1e-5)
    parser.add_argument('--wd_adv', type=float, default=1e-5)
    parser.add_argument('--reg_lambda', type=float, default=0.5)
    parser.add_argument('--adv_lambda', type=float, default=1.0)
    # 意图相关
    parser.add_argument('--intent_dim', type=int, default=256)
    parser.add_argument('--lambda_intent', type=float, default=0.3)
    parser.add_argument('--intent_variant', choices=['mlp', 'prototype', 'residual_mlp'], default='mlp')
    parser.add_argument('--intent_training', choices=['legacy', 'normalized_input', 'attribute_geometry'], default='legacy')
    parser.add_argument('--intent_geometry_weight', type=float, default=1.0)
    parser.add_argument('--intent_geometry_batch', type=int, default=128)
    parser.add_argument('--lambda_attribute_ranking', type=float, default=0.0)
    parser.add_argument('--attribute_ranking_budget', type=int, default=256)
    parser.add_argument('--attribute_ranking_temperature', type=float, default=0.2)
    parser.add_argument('--attribute_ranking_warmup', type=int, default=20)
    parser.add_argument('--attribute_ranking_ramp', type=int, default=20)
    parser.add_argument('--intent_prototypes', type=int, default=8)
    parser.add_argument('--intent_temperature', type=float, default=0.2)
    parser.add_argument('--intent_residual_strength', type=float, default=0.1)
    parser.add_argument('--intent_experiment', action='store_true',
                        help='Save input/code fingerprints and per-query communities; protect existing checkpoint')
    parser.add_argument('--intent_source', type=str, default='random',
                        choices=['random', 'encoder', 'dynamic'],
                        help='random/encoder=全图固定意图; dynamic=按查询节点动态生成意图')
    parser.add_argument('--intent_num_queries', type=int, default=100,
                        help='动态意图社区搜索时采样的查询数 (每个查询重编码一次)')
    # 大图 mini-batch 训练
    parser.add_argument('--minibatch', action='store_true',
                        help='Enable mini-batch training for large graphs (>100K nodes)')
    parser.add_argument('--minibatch_size', type=int, default=4096,
                        help='Number of nodes per mini-batch')
    parser.add_argument('--minibatch_num_neighbors', type=int, default=10,
                        help='Number of neighbors to sample per layer')
    parser.add_argument('--minibatch_num_batches', type=int, default=10,
                        help='Number of mini-batches per epoch (for large graphs)')
    parser.add_argument('--query', type=str,
                        default='找出在社交网络上通过隐蔽连接协同的群体')
    parser.add_argument('--intent_encoder_name', type=str,
                        default='paraphrase-multilingual-MiniLM-L12-v2',
                        help='Text encoder for --intent_source encoder; no LLM is called')
    parser.add_argument('--intent_library_path', type=str, default=None,
                        help='Adversarial pattern library JSON path; None=default bundled library')
    parser.add_argument('--adv_temp', type=float, default=1.0)
    parser.add_argument('--bias', type=float, default=0.0001)
    parser.add_argument('--meta_path', type=str, default=None,
                        help='For ACM/DBLP/IMDB: single meta-path file (e.g. pap.npz). None=merge all.')
    parser.add_argument('--num_cand_per_node', type=int, default=5,
                        help='Final candidate reconstruction edges per node')
    parser.add_argument('--cand_sources', type=str, default='embed',
                        help='Comma-separated candidate sources: embed,twohop,semantic,common,intent,dist')
    parser.add_argument('--cand_source_topk', type=int, default=None,
                        help='Per-source candidate top-k before merging; None=derived from num_cand_per_node')
    parser.add_argument('--cand_intent_dist_k', type=int, default=16,
                        help='Prototype count for dist/intent_dist candidate-edge source')
    parser.add_argument('--cand_intent_dist_tau', type=float, default=0.2,
                        help='Temperature for dist/intent_dist candidate-edge assignments')
    parser.add_argument('--cand_label_mode', type=str, default='soft',
                        choices=['soft', 'hard', 'consensus'],
                        help='Pseudo-label mode for candidate reconstruction BCE')
    parser.add_argument('--cand_hard_threshold', type=float, default=0.5,
                        help='Threshold used by hard candidate pseudo labels')
    parser.add_argument('--lambda_cand_bce', type=float, default=0.0,
                        help='Candidate-edge reconstruction BCE loss weight')
    parser.add_argument('--disable_candidate_edges', action='store_true',
                        help='Disable reconstruction candidate edges')
    parser.add_argument('--cand_refresh_interval', type=int, default=20,
                        help='Refresh candidate edges every N epochs (0=only once)')
    # 创新点三/四
    parser.add_argument('--encoder', type=str, default='gcn',
                        choices=['gcn', 'hii', 'node2vec'],
                        help='gcn=vanilla GCN baseline; hii=层次化意图注入GNN; '
                             'node2vec=预计算Node2Vec嵌入(基线对照)')
    parser.add_argument('--n2v_walk_length', type=int, default=20,
                        help='Node2Vec random walk length')
    parser.add_argument('--n2v_context_size', type=int, default=10,
                        help='Node2Vec context window size')
    parser.add_argument('--n2v_walks_per_node', type=int, default=10,
                        help='Node2Vec walks per node')
    parser.add_argument('--n2v_p', type=float, default=1.0,
                        help='Node2Vec return parameter (1/BFS-DFS ratio)')
    parser.add_argument('--n2v_q', type=float, default=1.0,
                        help='Node2Vec in-out parameter')
    parser.add_argument('--n2v_epochs', type=int, default=5,
                        help='Node2Vec SkipGram training epochs')
    parser.add_argument('--hii_heads', type=int, default=4,
                        help='HII-GNN 注意力头数')
    parser.add_argument('--lambda_rec', type=float, default=0.1,
                        help='对抗特征保持(重构)损失权重')
    parser.add_argument('--top_k_suspicious', type=int, default=50,
                        help='可疑节点 Top-K')
    parser.add_argument('--suspicious_boost', type=float, default=1.5,
                        help='社区搜索时可疑节点相似度加权倍数')
    parser.add_argument('--suspicious_boost_mode', choices=['legacy', 'query_gate'],
                        default='legacy', help='Dynamic search: global multiplier or query-relative bounded boost')
    parser.add_argument('--cs_num_queries', type=int, default=40,
                        help='社区搜索固定查询数 (对齐 CLUHCS 40 查询协议)')
    parser.add_argument('--query_file', type=str, default=None,
                        help='固定查询节点文件(每行一个节点id); None 则自动生成并保存')
    parser.add_argument('--use_actor_critic', action='store_true',
                        help='启用 Actor-Critic 对抗图生成器(§7.2 Step4); 默认关闭')
    parser.add_argument('--ac_epochs', type=int, default=100,
                        help='Actor-Critic 自监督训练轮数')
    parser.add_argument('--ac_lr', type=float, default=1e-3,
                        help='Actor-Critic 学习率')
    parser.add_argument('--ac_max_size', type=int, default=200,
                        help='Actor-Critic 生成社区的最大规模')
    parser.add_argument('--ac_size_sweep', type=str, default=None,
                        help='逗号分隔 max_size 列表(如 200,400,600,800,1000,1200,1400); '
                             '设置后一次评测扫出整条 P-R 曲线')
    # 断点续训 (checkpoint / resume)
    parser.add_argument('--resume', action='store_true',
                        help='存在检查点则从中断处继续训练')
    parser.add_argument('--eval_only', action='store_true',
                        help='Load ckpt_path and skip training; useful for sweeping CS/search params')
    parser.add_argument('--model_name', type=str, default=None,
                        help='Name used in default checkpoint path; separates reusable trained models')
    parser.add_argument('--ckpt_path', type=str, default=None,
                        help='检查点路径; None=checkpoints/ckpt_{model_name}_{dataset}_{encoder}.pt or ckpt_{dataset}_{encoder}.pt')
    parser.add_argument('--ckpt_interval', type=int, default=1,
                        help='每 N 轮保存一次最新检查点(覆盖旧的); 0=不保存')
    # 多关系 + ICRA 融合 (创新点: 意图条件化关系注意力)
    parser.add_argument('--icra_heads', type=int, default=4,
                        help='ICRA 关系注意力头数')
    parser.add_argument('--icra_dim', type=int, default=128,
                        help='ICRA 注意力投影维度')
    parser.add_argument('--relation_fusion', type=str, default='icra',
                        choices=['icra', 'transformer'],
                        help='多关系 meta-path 融合方式: icra 或 transformer')
    parser.add_argument('--cs_relations', type=str, default=None,
                        help='逗号分隔 meta-path 名(如 pap,psp); None=全部关系')
    parser.add_argument('--lambda_rel_entropy', type=float, default=0.0,
                        help='ICRA 关系熵正则权重(0=关; >0 防止塌缩到单一关系)')
    parser.add_argument('--sparsify_topk', type=int, default=None,
                        help='稠密 meta-path top-k 稀疏化(每节点保留k个最强邻居); '
                             'None=不稀疏。ACM-PSP/DBLP-APCPA 等超稠密关系必需(否则OOM)')
    parser.add_argument('--cs_full_graph', action='store_true', default=True,
                        help='社区搜索在全量合并 meta-path 图上扩展(补齐 PSP 等稠密'
                             '主题社区); 默认开。编码器仍用稀疏图, 互不影响')
    parser.add_argument('--no_cs_full_graph', dest='cs_full_graph',
                        action='store_false',
                        help='关闭全量图, CS 退回默认稀疏 edge_index(旧行为)')
    # 阶段B: 意图引导查询中心对比 (IGQC), 抬高 oracle 表示天花板
    parser.add_argument('--lambda_igqc', type=float, default=0.0,
                        help='IGQC 损失权重; 0=关(默认, 向后兼容), 实验设 0.5')
    parser.add_argument('--igqc_pos', type=int, default=20,
                        help='每个查询采样的全量图正邻居数')
    parser.add_argument('--igqc_neg', type=int, default=512,
                        help='每个查询采样的随机非邻居负样本数')
    parser.add_argument('--igqc_num_queries', type=int, default=8,
                        help='每轮采样的查询节点数(单q信号太稀疏)')
    parser.add_argument('--igqc_intent_gate', dest='igqc_intent_gate',
                        action='store_true', default=True,
                        help='IGQC 正样本按意图对齐度门控加权(默认开)')
    parser.add_argument('--no_igqc_intent_gate', dest='igqc_intent_gate',
                        action='store_false',
                        help='关意图门控=纯结构查询对比(消融对照)')
    parser.add_argument('--lambda_ic_spnm', type=float, default=0.0,
                        help='IC-SPNM loss weight; 0=off by default')
    parser.add_argument('--ic_spnm_pos', type=int, default=20,
                        help='IC-SPNM positives per query from CS graph neighbors')
    parser.add_argument('--ic_spnm_neg', type=int, default=256,
                        help='IC-SPNM hard negatives per query')
    parser.add_argument('--ic_spnm_num_queries', type=int, default=8,
                        help='IC-SPNM sampled query nodes per epoch')
    parser.add_argument('--ic_spnm_hard_pool', type=int, default=2048,
                        help='Candidate pool size for hard-negative mining')
    parser.add_argument('--ic_spnm_tau_gate', type=float, default=0.2,
                        help='Temperature for IC-SPNM positive weighting')
    parser.add_argument('--ic_spnm_intent_beta', type=float, default=1.0,
                        help='Penalty for intent-aligned hard negatives')
    parser.add_argument('--ic_spnm_struct_beta', type=float, default=0.5,
                        help='Penalty for structurally aligned hard negatives')
    parser.add_argument('--ic_spnm_suspicious_alpha', type=float, default=0.0,
                        help='Positive score boost from suspicious node score; 0 disables')
    parser.add_argument('--no_ic_spnm_suspicious', action='store_true',
                        help='Disable suspicious-score term in IC-SPNM positive mining')
    parser.add_argument('--ic_spnm_pos_mode', type=str, default='neighbor',
                        choices=['neighbor', 'frontier', 'mix'],
                        help='IC-SPNM positive mining mode: old neighbors, frontier positives, or mixed')
    parser.add_argument('--ic_spnm_frontier_hops', type=int, default=2,
                        help='Expansion steps for frontier-aware IC-SPNM positives')
    parser.add_argument('--ic_spnm_frontier_ratio', type=float, default=0.5,
                        help='Fraction of positives reserved for frontier nodes in mix mode')
    parser.add_argument('--ic_spnm_frontier_pool', type=int, default=128,
                        help='Max frontier candidates kept per query during IC-SPNM mining')
    parser.add_argument('--ic_spnm_frontier_conn_beta', type=float, default=0.2,
                        help='Connectivity reward for frontier-aware IC-SPNM positives')
    parser.add_argument('--ic_spnm_frontier_min_align', type=float, default=-1.0,
                        help='Minimum intent alignment for frontier-aware IC-SPNM positives')
    parser.add_argument('--lambda_ilssc', type=float, default=0.0,
                        help='ILSSC loss weight; 0=off by default')
    parser.add_argument('--ilssc_seed_size', type=int, default=8,
                        help='ILSSC connected local seed nodes per query')
    parser.add_argument('--ilssc_neg', type=int, default=256,
                        help='ILSSC hard negatives per query')
    parser.add_argument('--ilssc_hard_pool', type=int, default=2048,
                        help='Candidate pool size for ILSSC hard-negative mining')
    parser.add_argument('--ilssc_num_queries', type=int, default=8,
                        help='ILSSC sampled query nodes per epoch')
    parser.add_argument('--ilssc_hops', type=int, default=2,
                        help='ILSSC local seed expansion hops')
    parser.add_argument('--ilssc_frontier_pool', type=int, default=128,
                        help='Max frontier candidates scored during ILSSC seed mining')
    parser.add_argument('--ilssc_conn_beta', type=float, default=0.3,
                        help='Connectivity reward for ILSSC seed mining')
    parser.add_argument('--ilssc_sim_beta', type=float, default=0.5,
                        help='Embedding similarity reward for ILSSC seed mining')
    parser.add_argument('--ilssc_intent_beta', type=float, default=1.0,
                        help='Penalty for intent-aligned ILSSC hard negatives')
    parser.add_argument('--ilssc_struct_beta', type=float, default=0.5,
                        help='Penalty for structurally close ILSSC hard negatives')
    parser.add_argument('--ilssc_high_order_beta', type=float, default=0.0,
                        help='IDBR-inspired sparse high-order common-neighbor prior for ILSSC mining')
    parser.add_argument('--ilssc_proto_alpha', type=float, default=0.5,
                        help='Weight of ILSSC seed-prototype contrast term')
    parser.add_argument('--ilssc_tau_gate', type=float, default=0.2,
                        help='Temperature for ILSSC seed weighting')
    parser.add_argument('--ilssc_gate_mode', type=str, default='prior',
                        choices=['prior', 'intent', 'mix'],
                        help='ILSSC seed weighting in loss: prior=v1 stable, intent=differentiable, mix=both')
    parser.add_argument('--ilssc_neg_mode', type=str, default='conservative',
                        choices=['conservative', 'hard'],
                        help='ILSSC negative mining: conservative avoids intent-aligned false negatives; hard mines intent-similar negatives')
    parser.add_argument('--ilssc_warmup_epochs', type=int, default=0,
                        help='Disable ILSSC for first N epochs')
    parser.add_argument('--ilssc_ramp_epochs', type=int, default=0,
                        help='Linearly ramp ILSSC weight after warmup for N epochs')
    parser.add_argument('--ilssc_min_align', type=float, default=-1.0,
                        help='Minimum intent alignment for ILSSC seed candidates')
    parser.add_argument('--ilssc_use_intent_dist', action='store_true',
                        help='Enable ID-ILSSC: intent-distribution-aware seed and negative mining')
    parser.add_argument('--intent_dist_k', type=int, default=16,
                        help='Number of online intent distribution prototypes for ID-ILSSC')
    parser.add_argument('--intent_dist_tau', type=float, default=0.2,
                        help='Temperature for assigning nodes to intent distribution prototypes')
    parser.add_argument('--intent_dist_beta', type=float, default=0.5,
                        help='Weight of intent distribution similarity in ID-ILSSC mining')
    parser.add_argument('--intent_dist_proto_mode', type=str, default='random',
                        choices=['random', 'score'],
                        help='Prototype node selection for ID-ILSSC: random or suspicious-score top nodes')
    parser.add_argument('--intent_dist_stable', action='store_true',
                        help='Enable stable EMA prototype memory and confidence gate for SCID-ILSSC')
    parser.add_argument('--intent_dist_update_interval', type=int, default=10,
                        help='Update interval of stable intent distribution memory')
    parser.add_argument('--intent_dist_memory_warmup', type=int, default=0,
                        help='Disable stable intent distribution memory updates for first N epochs')
    parser.add_argument('--intent_dist_ema', type=float, default=0.7,
                        help='EMA coefficient for stable intent distribution prototypes')
    parser.add_argument('--intent_dist_anchor_pool', type=int, default=0,
                        help='Candidate anchor pool size for farthest-point prototype sampling; 0=all nodes')
    parser.add_argument('--intent_dist_conf_tau', type=float, default=0.05,
                        help='Temperature for confidence-gated intent distribution similarity')
    parser.add_argument('--intent_dist_min_conf', type=float, default=0.0,
                        help='Minimum confidence product before intent distribution similarity is trusted')
    parser.add_argument('--intent_rerank_alpha', type=float, default=0.0,
                        help='推理阶段意图 rerank 系数; 0=关(默认), 实验设 0.1~0.3')
    parser.add_argument('--no_intent_loss', action='store_true',
                        help='Ablation: disable intent consistency loss')
    parser.add_argument('--no_suspicious_kl', action='store_true',
                        help='Ablation: disable suspicious-node KL reconstruction loss')
    parser.add_argument('--no_suspicious_boost', action='store_true',
                        help='Ablation: disable suspicious-node boost during community search')
    parser.add_argument('--no_edge_feature_loss', action='store_true',
                        help='Ablation: disable edge feature consistency loss')
    parser.add_argument('--cs_topk', type=str, default='10,20,50,oracle',
                        help='Comma-separated community-search top-k values')
    parser.add_argument('--cs_w_list', type=str,
                        default='0.0,0.1,0.2,0.3,0.5,0.7,1.0,1.5,2.0',
                        help='Comma-separated greedy community-search w values')
    parser.add_argument('--compute_structure_metrics', action='store_true',
                        help='Compute density/conductance/diameter in greedy CS')
    parser.add_argument('--greedy_patience', type=int, default=0,
                        help='Greedy CS density-stop patience; 0 keeps old first-drop behavior')
    parser.add_argument('--greedy_min_gain_tol', type=float, default=0.0,
                        help='Greedy CS density-drop tolerance; 0 keeps old behavior')
    parser.add_argument('--greedy_size_penalty', type=float, default=0.0,
                        help='Penalty for oversized greedy communities; 0 keeps old behavior')
    parser.add_argument('--greedy_anomaly_alpha', type=float, default=0.0,
                        help='Node-anomaly prior weight for greedy community search')
    parser.add_argument('--greedy_balance_alpha', type=float, default=0.15,
                        help='Mean-similarity support bonus for greedy trace stop and prefix selection')
    parser.add_argument('--greedy_max_size', type=int, default=0,
                        help='Hard cap on greedy community size; 0 disables the cap')
    parser.add_argument('--greedy_adaptive_cap_alpha', type=float, default=0.0,
                        help='Recall-biased adaptive greedy cap scaling factor; 0 disables adaptation')
    parser.add_argument('--greedy_adaptive_cap_floor', type=int, default=0,
                        help='Minimum adaptive greedy cap before scaling')
    parser.add_argument('--greedy_trace_cap_ratio', type=float, default=1.5,
                        help='Trace exploration budget as a multiple of the final greedy cap when multiple w values are evaluated')
    parser.add_argument('--frontier_batch_size', type=int, default=1,
                        help='Greedy CS top-b frontier expansion size; 1 keeps old behavior')
    parser.add_argument('--greedy_connectivity_boost', type=float, default=0.0,
                        help='Optional frontier connectivity boost during greedy expansion; 0 disables')
    parser.add_argument('--greedy_select_mode', type=str, default='first_drop',
                        choices=['first_drop', 'global'],
                        help='Greedy CS density selection mode')
    parser.add_argument('--greedy_init_seed_size', type=int, default=1,
                        help='Initial connected seed size for greedy CS; 1 keeps old behavior')
    parser.add_argument('--greedy_init_seed_hops', type=int, default=1,
                        help='Max hops used to form initial greedy seed')
    parser.add_argument('--greedy_init_seed_conn_beta', type=float, default=0.3,
                        help='Connectivity reward for initial greedy seed')
    parser.add_argument('--greedy_init_seed_min_sim', type=float, default=None,
                        help='Minimum similarity for initial greedy seed candidates')
    parser.add_argument('--greedy_high_order_beta', type=float, default=0.0,
                        help='HSE-Greedy query-candidate high-order reachability weight')
    parser.add_argument('--greedy_comm_cohesion_beta', type=float, default=0.0,
                        help='HSE-Greedy candidate-to-community high-order cohesion weight')
    parser.add_argument('--greedy_comm_direct_beta', type=float, default=0.0,
                        help='HSE-Greedy candidate-to-current-community direct cohesion weight')
    parser.add_argument('--greedy_boundary_gamma', type=float, default=0.0,
                        help='HSE-Greedy boundary expansion penalty weight')
    parser.add_argument('--greedy_hse_pool_size', type=int, default=0,
                        help='Top-K frontier candidates scored by HSE; 0 uses the full frontier')
    parser.add_argument('--greedy_hse_normalize', action='store_true',
                        help='Normalize each HSE structural term inside the current candidate pool')
    parser.add_argument('--greedy_hse_density', action='store_true',
                        help='Use HSE-adjusted selected utility for greedy density selection and early stop')
    parser.add_argument('--greedy_recall_expand_size', type=int, default=0,
                        help='Add up to N high-order frontier nodes after HSE core community selection')
    parser.add_argument('--greedy_recall_min_sim_delta', type=float, default=0.0,
                        help='Minimum fallback candidate similarity as avg_sim + delta')
    parser.add_argument('--acs_seed_topk', type=int, default=0,
                        help='Adversarial community generator: top-K suspicious seeds; 0 disables ACS')
    parser.add_argument('--acs_rec_radius', type=int, default=2,
                        help='Adversarial community generator: reconstruction-view radius expansion')
    parser.add_argument('--acs_anomaly_boost', type=float, default=0.0,
                        help='Adversarial community generator: weight on anomaly prior in candidate scoring')
    parser.add_argument('--include_query_in_pred', action='store_true',
                        help='Include query node in both predicted and truth communities during greedy CS evaluation')
    parser.add_argument('--eval_perturb_mode', type=str, default='none',
                        choices=['none', 'drop', 'add', 'rewire'],
                        help='Evaluation-only graph perturbation mode')
    parser.add_argument('--eval_perturb_rate', type=float, default=0.0,
                        help='Ratio of edges to perturb during evaluation')
    parser.add_argument('--eval_perturb_seed', type=int, default=123,
                        help='Seed for evaluation-only graph perturbation')
    parser.add_argument('--evidence_feedback', action='store_true',
                        help='Train query-conditioned evidence selection and gated injection (no LLM)')
    parser.add_argument('--feedback_fraction', type=float, default=0.2)
    parser.add_argument('--feedback_strength', type=float, default=0.2)
    parser.add_argument('--feedback_warmup', type=int, default=20)
    parser.add_argument('--feedback_ramp', type=int, default=20)
    parser.add_argument('--pathsim_feedback', action='store_true')
    parser.add_argument('--pathsim_fallback', choices=['unavailable','observed_cosine'],default='unavailable')
    parser.add_argument('--pathsim_seeds',type=int,default=8)
    parser.add_argument('--minmax_mode', choices=['legacy','strict'], default='legacy',
                        help='strict separates generator/encoder optimizer ownership and freezes inactive parameters')
    parser.add_argument('--importance_degree_mode', choices=['legacy','global'], default='legacy',
                        help='global uses full-graph degree independent of edge chunking')
    parser.add_argument('--rank_adapter', action='store_true', help='Frozen ICRA ranking-recovery stage after checkpoint loading')
    parser.add_argument('--rank_adapter_load', action='store_true')
    parser.add_argument('--rank_adapter_path', type=str, default=None)
    parser.add_argument('--rank_adapter_steps', type=int, default=200)
    parser.add_argument('--rank_train_queries', type=int, default=32)
    parser.add_argument('--rank_val_queries', type=int, default=8)
    parser.add_argument('--feedback_policy', choices=['legacy','corroborated'], default='legacy')
    parser.add_argument('--feedback_min_support', type=float, default=.6)
    parser.add_argument('--feedback_margin', type=float, default=.1)
    parser.add_argument('--lambda_query_consistency', type=float, default=0.0,
                        help='Online query-ranking distillation under extra observed-relation masking')
    parser.add_argument('--query_consistency_drop', type=float, default=0.2)
    parser.add_argument('--query_consistency_budget', type=int, default=256)
    parser.add_argument('--query_consistency_temperature', type=float, default=0.2)
    parser.add_argument('--query_consistency_warmup', type=int, default=20)
    parser.add_argument('--query_consistency_ramp', type=int, default=20)
    parser.add_argument('--lambda_relation_recovery', type=float, default=0.0,
                        help='Observed-relation pairwise denoising; excludes all observed edges from negatives')
    parser.add_argument('--recovery_budget', type=int, default=256)
    parser.add_argument('--recovery_grad_ratio', type=float, default=0.1)
    parser.add_argument('--recovery_warmup', type=int, default=20)
    parser.add_argument('--recovery_ramp', type=int, default=20)
    parser.add_argument('--consistent_pruning', action='store_true',
                        help='Dynamic search: use selection objective for pruning and preserve query connectivity')
    parser.add_argument('--search_refine', action='store_true')
    parser.add_argument('--search_refine_weight', type=float, default=0.2)
    parser.add_argument('--search_refine_swaps', type=int, default=20)
    parser.add_argument('--search_refine_pool', type=int, default=32)
    parser.add_argument('--search_refine_min_gain', type=float, default=0.02)
    parser.add_argument('--search_refine_output', type=str, default=None)
    parser.add_argument('--search_prototype', action='store_true',
                        help='Connected prototype ranking with same-size paired comparison')
    parser.add_argument('--prototype_seeds', type=int, default=8)
    parser.add_argument('--prototype_weight', type=float, default=0.3)
    parser.add_argument('--deterministic_graph', action='store_true', help='Strict deterministic small-graph aggregation (max 6000 nodes)')
    parser.add_argument('--idbr_fusion', action='store_true', help='Fixed observed-neighborhood distribution bias in ICRA')
    parser.add_argument('--idbr_clusters', type=int, default=16)
    parser.add_argument('--idbr_pca_dim', type=int, default=32)
    parser.add_argument('--idbr_warmup', type=int, default=40)
    parser.add_argument('--idbr_ramp', type=int, default=20)
    parser.add_argument('--idbr_strength', type=float, default=0.5)
    parser.add_argument('--idbr_support', type=float, default=5.0)
    parser.add_argument('--semantic_mode', choices=['off','self','one','two'], default='off')
    parser.add_argument('--semantic_strength', type=float, default=0.1)
    parser.add_argument('--semantic_rho', type=float, default=0.5)
    parser.add_argument('--idbr_semantic_loss', action='store_true',
                        help='Train relation-specific embeddings against sampled IDBR distribution-similarity targets')
    parser.add_argument('--idbr_semantic_weight', type=float, default=0.1)
    parser.add_argument('--idbr_semantic_pairs', type=int, default=256)
    parser.add_argument('--idbr_semantic_candidates', type=int, default=128)
    parser.add_argument('--idbr_semantic_temperature', type=float, default=0.2)
    args = parser.parse_args()
    distribution_enabled = args.idbr_fusion or args.semantic_mode != 'off' or args.idbr_semantic_loss
    if args.idbr_semantic_loss:
        if (args.semantic_mode != 'off' or args.idbr_fusion or not args.deterministic_graph
                or args.encoder != 'hii' or args.intent_source != 'dynamic'
                or args.relation_fusion != 'icra' or args.intent_variant != 'mlp'
                or args.intent_training != 'legacy' or not args.no_intent_loss
                or args.minmax_mode != 'legacy' or args.importance_degree_mode != 'legacy'
                or args.suspicious_boost_mode != 'legacy'):
            parser.error('IDBR semantic loss requires the unchanged E protocol; do not combine with aggregation/bias')
        if (not 0 <= args.idbr_semantic_weight <= 1 or args.idbr_semantic_pairs < 2
                or args.idbr_semantic_candidates < 4 or args.idbr_semantic_temperature <= 0):
            parser.error('Invalid IDBR semantic loss weight/sampling parameters')
        if (args.search_refine or args.search_prototype or args.consistent_pruning
                or args.evidence_feedback or args.pathsim_feedback or args.rank_adapter
                or args.lambda_query_consistency > 0 or args.lambda_relation_recovery > 0
                or args.lambda_igqc > 0 or args.lambda_ic_spnm > 0 or args.lambda_ilssc > 0
                or args.lambda_attribute_ranking > 0 or args.use_actor_critic):
            parser.error('IDBR semantic loss ablation cannot combine with other experimental modules')
        args.intent_experiment = True
    if args.semantic_mode != 'off':
        if args.idbr_fusion or not args.deterministic_graph:
            parser.error('Semantic aggregation requires deterministic_graph and disables old idbr_fusion')
        if (not np.isfinite(args.semantic_strength) or not 0 <= args.semantic_strength <= 1
                or not np.isfinite(args.semantic_rho) or not 0 <= args.semantic_rho <= 1):
            parser.error('Semantic strength/rho must be finite and in [0,1]')
    if distribution_enabled:
        if (args.encoder != 'hii' or args.intent_source != 'dynamic'
                or args.relation_fusion != 'icra' or args.intent_variant != 'mlp'
                or args.intent_training != 'legacy' or not args.no_intent_loss
                or args.minmax_mode != 'legacy' or args.importance_degree_mode != 'legacy'
                or args.suspicious_boost_mode != 'legacy'):
            parser.error('IDBR v1 requires E: dynamic HII/ICRA, legacy MLP, no_intent_loss, legacy training/boost')
        if (args.evidence_feedback or args.pathsim_feedback or args.rank_adapter
                or args.search_refine or args.search_prototype or args.consistent_pruning
                or args.lambda_query_consistency > 0 or args.lambda_relation_recovery > 0
                or args.lambda_igqc > 0 or args.lambda_ic_spnm > 0 or args.lambda_ilssc > 0
                or args.lambda_attribute_ranking > 0 or args.use_actor_critic):
            parser.error('IDBR v1 must run without other experimental modules')
        if (args.idbr_clusters < 2 or args.idbr_pca_dim < 1 or args.idbr_ramp < 1
                or not 1 <= args.idbr_warmup < args.num_epochs
                or not np.isfinite(args.idbr_strength) or not 0 <= args.idbr_strength <= 1
                or not np.isfinite(args.idbr_support) or args.idbr_support <= 0
                or not np.isfinite(args.idbr_semantic_weight) or not 0 <= args.idbr_semantic_weight <= 1
                or args.idbr_semantic_pairs < 2 or args.idbr_semantic_candidates < 4
                or not np.isfinite(args.idbr_semantic_temperature) or args.idbr_semantic_temperature <= 0):
            parser.error('Invalid IDBR dimensions, schedule, strength (0..1), or support')
        args.intent_experiment = True
    if not np.isfinite(args.lambda_attribute_ranking) or args.lambda_attribute_ranking < 0:
        parser.error('lambda_attribute_ranking must be finite and nonnegative')
    if args.lambda_attribute_ranking > 0:
        if args.intent_training != 'attribute_geometry':
            parser.error('Attribute ranking requires the attribute_geometry training protocol')
        if (args.attribute_ranking_budget < 2 or args.attribute_ranking_warmup < 0
                or args.attribute_ranking_ramp < 1 or not np.isfinite(args.attribute_ranking_temperature)
                or args.attribute_ranking_temperature <= 0):
            parser.error('Invalid attribute ranking budget, temperature or schedule')
    if args.intent_training in ('normalized_input', 'attribute_geometry'):
        if args.intent_variant != 'mlp' or args.intent_source != 'dynamic' or args.encoder != 'hii':
            parser.error('attribute_geometry requires dynamic HII with intent_variant=mlp')
        if not np.isfinite(args.intent_geometry_weight) or args.intent_geometry_weight <= 0 or args.intent_geometry_batch < 2:
            parser.error('Invalid intent geometry weight/batch')
        if (args.evidence_feedback or args.pathsim_feedback or args.rank_adapter
                or args.search_refine or args.search_prototype or args.consistent_pruning
                or args.suspicious_boost_mode != 'legacy' or args.minmax_mode != 'legacy'
                or args.importance_degree_mode != 'legacy'
                or args.lambda_query_consistency > 0 or args.lambda_relation_recovery > 0
                or args.lambda_igqc > 0 or args.lambda_ic_spnm > 0 or args.lambda_ilssc > 0):
            parser.error('attribute_geometry must run without other experimental changes')
        args.intent_experiment = True
    if args.cpu_threads < 1:
        parser.error('cpu_threads must be positive')
    if args.eval_only:
        requested_ckpt = args.ckpt_path or osp.join('checkpoints',
            f'ckpt_{args.model_name}_{args.dataset}_{args.encoder}.pt' if args.model_name
            else f'ckpt_{args.dataset}_{args.encoder}.pt')
        if not osp.isfile(requested_ckpt):
            parser.error(f'Checkpoint not found: {osp.abspath(requested_ckpt)}; '
                         'provide its existing location with --ckpt_path. Evaluation cannot recover deleted weights.')
    if args.intent_experiment and (not args.model_name or not args.query_file or not osp.isfile(args.query_file)):
        parser.error('intent_experiment requires a separate model_name and existing query_file')
    if args.intent_variant != 'mlp':
        if args.intent_source != 'dynamic' or args.encoder != 'hii':
            parser.error('Intent variants require dynamic HII')
        if (args.intent_prototypes < 2 or not np.isfinite(args.intent_temperature)
                or args.intent_temperature <= 0 or not np.isfinite(args.intent_residual_strength)
                or not 0 <= args.intent_residual_strength <= 1):
            parser.error('Invalid intent prototype count, temperature or residual strength')
        if (args.evidence_feedback or args.pathsim_feedback or args.rank_adapter
                or args.search_refine or args.search_prototype or args.consistent_pruning
                or args.suspicious_boost_mode != 'legacy'
                or args.lambda_query_consistency > 0 or args.lambda_relation_recovery > 0):
            parser.error('Stage-1 intent variants require feedback, adapters and extra search/loss experiments disabled')
        if not args.model_name or not args.query_file or not osp.isfile(args.query_file):
            parser.error('Intent experiments require a separate model_name and existing fixed query_file')
    if args.consistent_pruning:
        if args.intent_source != 'dynamic' or args.encoder != 'hii':
            parser.error('consistent_pruning requires dynamic HII search')
        if (args.search_refine or args.search_prototype or args.greedy_recall_expand_size > 0
                or args.acs_seed_topk > 0 or args.greedy_max_size > 0
                or args.greedy_adaptive_cap_alpha > 0 or args.greedy_anomaly_alpha > 0
                or args.greedy_init_seed_size != 1):
            parser.error('consistent_pruning requires single-query seed, no size caps, anomaly objective or extra search stages')
    if args.suspicious_boost_mode == 'query_gate':
        if args.intent_source != 'dynamic' or args.encoder != 'hii':
            parser.error('query_gate requires dynamic intent with HII search')
        if args.suspicious_boost < 1:
            parser.error('query_gate requires suspicious_boost >= 1')
    if args.rank_adapter_load and not args.rank_adapter:
        parser.error('rank_adapter_load requires rank_adapter')
    if args.rank_adapter:
        if not args.eval_only or not args.ckpt_path or not args.rank_adapter_path:
            parser.error('Ranking stage requires eval_only, existing ckpt_path and separate rank_adapter_path')
        if not args.query_file or not osp.isfile(args.query_file):
            parser.error('Ranking stage requires existing fixed query_file')
        if (args.encoder != 'hii' or args.intent_source != 'dynamic' or args.relation_fusion != 'icra'
                or args.evidence_feedback or args.pathsim_feedback or args.search_refine
                or args.search_prototype or args.eval_perturb_mode != 'none' or args.use_actor_critic):
            parser.error('Ranking stage requires dynamic ICRA without feedback, extra search or perturbation modules')
        if min(args.rank_adapter_steps,args.rank_train_queries,args.rank_val_queries)<1:
            parser.error('Ranking stage counts must be positive')
        if osp.abspath(args.rank_adapter_path)==osp.abspath(args.ckpt_path):
            parser.error('Adapter output must differ from source checkpoint')
    if args.feedback_policy == 'corroborated' and not args.pathsim_feedback:
        parser.error('corroborated feedback requires --pathsim_feedback')
    if not 0 <= args.feedback_min_support < 1 or not 0 <= args.feedback_margin < 1:
        parser.error('feedback_min_support and feedback_margin must be in [0,1)')
    if args.pathsim_feedback:
        if not args.evidence_feedback or not args.perturbed_data or not os.path.isdir(args.perturbed_data):
            parser.error('Path evidence requires evidence_feedback and raw observed perturbed_data directory')
        if args.pathsim_seeds < 1:
            parser.error('pathsim_seeds must be positive')
        if args.lambda_query_consistency > 0 or args.lambda_relation_recovery > 0 or args.eval_perturb_mode != 'none':
            parser.error('Fixed observed PathSim evidence cannot be combined with extra holdout/perturbation tasks')
    if args.search_prototype:
        if args.search_refine_output and osp.exists(args.search_refine_output):
            parser.error('Search output already exists; choose a new path')
        if args.search_refine:
            parser.error('Choose search_prototype or search_refine, not both')
        if args.prototype_seeds < 1 or not 0 <= args.prototype_weight <= 1:
            parser.error('Invalid prototype parameters')
        if args.encoder != 'hii' or args.intent_source != 'dynamic':
            parser.error('Prototype search requires dynamic HII')
    if args.search_refine:
        if args.encoder != 'hii' or args.intent_source != 'dynamic':
            parser.error('Search refinement requires dynamic HII')
        if not 0 <= args.search_refine_weight <= 1 or args.search_refine_swaps < 0 or args.search_refine_pool < 1 or args.search_refine_min_gain < 0:
            parser.error('Invalid search refinement parameters')
        if args.search_refine_output and osp.exists(args.search_refine_output):
            parser.error('Refinement output already exists; choose a new path')
    if args.lambda_relation_recovery < 0:
        parser.error('lambda_relation_recovery must be nonnegative')
    if args.lambda_relation_recovery > 0:
        if args.encoder != 'hii' or args.intent_source != 'dynamic':
            parser.error('Relation recovery requires dynamic HII')
        if not args.perturbed_data or not os.path.isdir(args.perturbed_data):
            parser.error('Relation recovery requires raw observed --perturbed_data directory')
        if args.lambda_query_consistency > 0:
            parser.error('Evaluate relation recovery separately; disable query consistency')
        if args.recovery_budget < 1 or not 0 < args.recovery_grad_ratio <= 1:
            parser.error('recovery_budget >= 1, recovery_grad_ratio in (0,1] required')
        if args.recovery_warmup < 0 or args.recovery_ramp < 1:
            parser.error('Invalid recovery schedule')
    if args.lambda_query_consistency < 0:
        parser.error('lambda_query_consistency must be nonnegative')
    if args.lambda_query_consistency > 0:
        if args.encoder != 'hii' or args.intent_source != 'dynamic':
            parser.error('Query consistency requires dynamic HII')
        if not 0 < args.query_consistency_drop < 1 or args.query_consistency_budget < 2:
            parser.error('Consistency drop must be in (0,1); budget >= 2')
        if args.query_consistency_temperature <= 0 or args.query_consistency_warmup < 0 or args.query_consistency_ramp < 1:
            parser.error('Invalid query-consistency temperature or schedule')
    if args.evidence_feedback:
        if args.encoder != 'hii' or args.intent_source != 'dynamic':
            parser.error('--evidence_feedback requires --encoder hii --intent_source dynamic')
        if not 0 < args.feedback_fraction <= 1 or not 0 < args.feedback_strength <= 1:
            parser.error('feedback_fraction and feedback_strength must be in (0,1]')
        if args.feedback_warmup < 0 or args.feedback_ramp < 1:
            parser.error('feedback_warmup >= 0 and feedback_ramp >= 1 required')
        if any(v > 0 for v in (args.lambda_igqc, args.lambda_ic_spnm, args.lambda_ilssc)):
            parser.error('First feedback version requires auxiliary multi-query losses disabled')
    cs_topk = parse_topk_arg(args.cs_topk)
    cs_w_list = parse_float_list_arg(args.cs_w_list)
    trace_early_stop_w = (
        float(np.median(cs_w_list))
        if cs_w_list and str(args.greedy_select_mode).lower() == 'first_drop' and len(cs_w_list) == 1
        else None
    )
    effective_num_cand_per_node = 0 if args.disable_candidate_edges else args.num_cand_per_node
    effective_lambda_intent = (0.0 if args.no_intent_loss or args.intent_training == 'attribute_geometry'
                               else args.lambda_intent)
    effective_adv_lambda = 0.0 if args.no_edge_feature_loss else args.adv_lambda
    effective_lambda_rec = 0.0 if args.no_suspicious_kl else args.lambda_rec
    effective_lambda_cand_bce = 0.0 if args.disable_candidate_edges else args.lambda_cand_bce

    # ========== 运行日志: 全部 print/stderr 同时写入文件 (tee) ==========
    os.makedirs("log", exist_ok=True)
    run_log_path = osp.join(
        "log", f"run_{args.dataset}_{datetime.now():%Y%m%d_%H%M%S}.log")
    _run_log_fh = open(run_log_path, "a", encoding="utf-8")
    sys.stdout = _Tee(sys.__stdout__, _run_log_fh)
    sys.stderr = _Tee(sys.__stderr__, _run_log_fh)
    print(f"[log] 运行日志写入: {run_log_path}")
    print(f"[config] cand_sources={args.cand_sources} "
          f"num_cand_per_node={effective_num_cand_per_node} "
          f"cand_label_mode={args.cand_label_mode} "
          f"cand_dist_k={args.cand_intent_dist_k} "
          f"cand_dist_tau={args.cand_intent_dist_tau} "
          f"lambda_cand_bce={effective_lambda_cand_bce} "
          f"lambda_ic_spnm={args.lambda_ic_spnm} "
          f"ic_spnm_pos={args.ic_spnm_pos} "
          f"ic_spnm_neg={args.ic_spnm_neg} "
          f"ic_spnm_hard_pool={args.ic_spnm_hard_pool} "
          f"ic_spnm_pos_mode={args.ic_spnm_pos_mode} "
          f"ic_spnm_frontier_ratio={args.ic_spnm_frontier_ratio} "
          f"ic_spnm_frontier_hops={args.ic_spnm_frontier_hops} "
          f"lambda_ilssc={args.lambda_ilssc} "
          f"ilssc_seed_size={args.ilssc_seed_size} "
          f"ilssc_neg={args.ilssc_neg} "
          f"ilssc_hard_pool={args.ilssc_hard_pool} "
          f"ilssc_hops={args.ilssc_hops} "
          f"ilssc_neg_mode={args.ilssc_neg_mode} "
          f"ilssc_gate_mode={args.ilssc_gate_mode} "
          f"ilssc_high_order_beta={args.ilssc_high_order_beta} "
          f"ilssc_warmup={args.ilssc_warmup_epochs} "
          f"ilssc_ramp={args.ilssc_ramp_epochs} "
          f"ilssc_use_intent_dist={args.ilssc_use_intent_dist} "
          f"intent_dist_k={args.intent_dist_k} "
          f"intent_dist_tau={args.intent_dist_tau} "
          f"intent_dist_beta={args.intent_dist_beta} "
          f"intent_dist_proto_mode={args.intent_dist_proto_mode} "
          f"intent_dist_stable={args.intent_dist_stable} "
          f"intent_dist_update_interval={args.intent_dist_update_interval} "
          f"intent_dist_ema={args.intent_dist_ema} "
          f"intent_dist_anchor_pool={args.intent_dist_anchor_pool} "
          f"intent_dist_conf_tau={args.intent_dist_conf_tau} "
          f"intent_dist_min_conf={args.intent_dist_min_conf} "
          f"relation_fusion={args.relation_fusion} "
          f"cs_topk={cs_topk} cs_w_list={cs_w_list} "
          f"greedy_patience={args.greedy_patience} "
          f"greedy_min_gain_tol={args.greedy_min_gain_tol} "
          f"greedy_size_penalty={args.greedy_size_penalty} "
          f"greedy_balance_alpha={args.greedy_balance_alpha} "
          f"greedy_max_size={args.greedy_max_size} "
          f"greedy_adaptive_cap_alpha={args.greedy_adaptive_cap_alpha} "
          f"greedy_adaptive_cap_floor={args.greedy_adaptive_cap_floor} "
          f"greedy_trace_cap_ratio={args.greedy_trace_cap_ratio} "
          f"trace_early_stop_w={trace_early_stop_w} "
          f"frontier_batch_size={args.frontier_batch_size} "
          f"greedy_connectivity_boost={args.greedy_connectivity_boost} "
          f"greedy_select_mode={args.greedy_select_mode} "
          f"greedy_init_seed_size={args.greedy_init_seed_size} "
          f"greedy_init_seed_hops={args.greedy_init_seed_hops} "
          f"greedy_init_seed_conn_beta={args.greedy_init_seed_conn_beta} "
          f"greedy_high_order_beta={args.greedy_high_order_beta} "
          f"greedy_comm_cohesion_beta={args.greedy_comm_cohesion_beta} "
          f"greedy_comm_direct_beta={args.greedy_comm_direct_beta} "
          f"greedy_boundary_gamma={args.greedy_boundary_gamma} "
          f"greedy_hse_pool_size={args.greedy_hse_pool_size} "
          f"greedy_hse_normalize={args.greedy_hse_normalize} "
          f"greedy_hse_density={args.greedy_hse_density} "
          f"greedy_recall_expand_size={args.greedy_recall_expand_size} "
          f"greedy_recall_min_sim_delta={args.greedy_recall_min_sim_delta} "
          f"acs_seed_topk={args.acs_seed_topk} "
          f"acs_rec_radius={args.acs_rec_radius} "
          f"acs_anomaly_boost={args.acs_anomaly_boost} "
          f"include_query_in_pred={args.include_query_in_pred} "
          f"eval_perturb={args.eval_perturb_mode}:{args.eval_perturb_rate} "
          f"model_name={args.model_name} "
          f"seed={args.seed}")

    print("Using CPU")
    program_start = t()  # 总运行时间起点 (含数据加载/建模/训练/评估)
    set_everything(args.seed)
    if args.deterministic_graph:
        if args.encoder != 'hii' or args.importance_degree_mode != 'legacy':
            raise ValueError('deterministic_graph currently supports HII and legacy degree only')
        torch.use_deterministic_algorithms(True, warn_only=False)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        print('[deterministic-graph] strict mode; dense GCN sums; CPU auxiliary reductions')

    # ========== 同构图自动优化 ==========
    homogeneous_datasets = ['com-amazon', 'com-dblp', 'com-youtube', 'com-twitter', 'com-livejournal']
    is_homogeneous = args.dataset.lower() in homogeneous_datasets

    if is_homogeneous:
        print(f"\n{'='*60}")
        print(f"检测到同构图数据集: {args.dataset}")
        print(f"应用同构图特定优化配置...")
        print(f"{'='*60}")

        # 保存原始参数用于对比
        original_tau = args.tau
        original_num_cand = args.num_cand_per_node
        original_cand_sources = args.cand_sources
        original_lambda_cand = args.lambda_cand_bce

        # 优化 1: 降低对比学习温度（增强区分度）
        if args.tau == 0.4:  # 只在使用默认值时优化
            args.tau = 0.25
            print(f"  [优化] tau: {original_tau} → {args.tau} (增强对比学习区分度)")

        # 优化 2: 增加候选边数量和来源
        if args.num_cand_per_node == 5:  # 只在使用默认值时优化
            args.num_cand_per_node = 10
            print(f"  [优化] num_cand_per_node: {original_num_cand} → {args.num_cand_per_node}")

        if args.cand_sources == 'embed':  # 只在使用默认值时优化
            args.cand_sources = 'embed,twohop,common'
            print(f"  [优化] cand_sources: {original_cand_sources} → {args.cand_sources}")

        # 优化 3: 调整损失权重
        if args.lambda_cand_bce == 0.0:  # 只在使用默认值时优化
            args.lambda_cand_bce = 0.1
            print(f"  [优化] lambda_cand_bce: {original_lambda_cand} → {args.lambda_cand_bce}")

        if args.lambda_rec == 0.1:  # 只在使用默认值时优化
            args.lambda_rec = 0.05
            print(f"  [优化] lambda_rec: 0.1 → {args.lambda_rec}")

        if args.adv_lambda == 1.0:  # 只在使用默认值时优化
            args.adv_lambda = 1.2
            print(f"  [优化] adv_lambda: 1.0 → {args.adv_lambda}")

        # 优化 4: 边权重生成优化
        if args.adv_temp == 1.0:  # 只在使用默认值时优化
            args.adv_temp = 0.8
            print(f"  [优化] adv_temp: 1.0 → {args.adv_temp}")

        if args.bias == 0.0001:  # 只在使用默认值时优化
            args.bias = 0.001
            print(f"  [优化] bias: 0.0001 → {args.bias}")

        # 针对特定数据集的微调
        if args.dataset == 'com-amazon':
            if args.num_hidden == 1024:
                args.num_hidden = 256
                args.num_proj_hidden = 128
                args.num_edge_hidden = 32
                print(f"  [优化] 隐藏层维度: 1024 → 256 (适配 Amazon 数据集)")
            if args.num_cand_per_node == 10:
                args.num_cand_per_node = 15
                print(f"  [优化] num_cand_per_node: 10 → 15 (Amazon 社区较大)")

        elif args.dataset in ['com-youtube', 'com-twitter', 'com-livejournal']:
            # 大数据集使用更小的隐藏层维度
            if args.num_hidden == 1024 or args.num_hidden == 256:
                args.num_hidden = 128
                args.num_proj_hidden = 64
                args.num_edge_hidden = 16
                print(f"  [优化] 隐藏层维度: → 128 (避免 OOM)")

        print(f"{'='*60}\n")

        # 更新有效参数
        effective_num_cand_per_node = 0 if args.disable_candidate_edges else args.num_cand_per_node
        effective_lambda_cand_bce = 0.0 if args.disable_candidate_edges else args.lambda_cand_bce

    activation = ({
        'relu': F.relu,
        'prelu': nn.PReLU(),
        'rrelu': nn.RReLU(),
        'leakyrelu': nn.LeakyReLU(),
        'gelu': nn.GELU()
    })[args.activation]
    base_model = ({
        'GCNConv': GCNConv,
        'GATConv': GATConv,
        'SAGEConv': SAGEConv,
    })[args.base_model]

    device = resolve_device(args.device)
    if device.type == 'cpu':
        torch.set_num_threads(args.cpu_threads)
        print(f'Using CPU: {args.cpu_threads} threads')
    if device.type == 'cuda':
        try:
            print(f"Using GPU: {torch.cuda.get_device_name(0)}")
        except Exception:
            print("Using GPU (name unavailable)")
    else:
        print("Using CPU")

    # ========== 数据 ==========
    cs_rel_list = args.cs_relations.split(',') if args.cs_relations else None
    if args.perturbed_data is None:
        mask_info = None
        if args.dataset in CS_DATASETS:
            dataset = get_cs_dataset('./datasets/', args.dataset,
                                     meta_path=args.meta_path,
                                     multi_relation=(args.encoder == 'hii'),
                                     cs_relations=cs_rel_list,
                                     sparsify_topk=args.sparsify_topk,
                                     cs_full_graph=args.cs_full_graph)
        else:
            dataset = get_dataset('./datasets/', args.dataset)
        data = dataset[0]
    if args.perturbed_data is not None:
        import os
        import json

        mask_info = None  # 遮蔽信息，用于计算 ARR/MDR/ACS

        print(f"\n{'='*60}")
        print(f"Loading perturbed dataset: {args.perturbed_data}")
        print(f"{'='*60}")

        # 检查是目录还是文件
        if os.path.isdir(args.perturbed_data):
            info_file = os.path.join(args.perturbed_data, 'pert_info.json')
            data_file = os.path.join(args.perturbed_data, 'data.pt')

            # 加载扰动信息
            if os.path.exists(info_file):
                with open(info_file, 'r') as f:
                    pert_info = json.load(f)
                print(f"Perturbation info:")
                print(f"  Type: {pert_info.get('type', 'unknown')}")
                print(f"  Edge injection ratio: {pert_info.get('edge_noise_ratio', 0):.4f}")
                print(f"  Edge dropout ratio: {pert_info.get('edge_drop_ratio', 0):.4f}")
                print(f"  Feature noise std: {pert_info.get('feature_noise_std', 0):.4f}")
                print(f"  Seed: {pert_info.get('seed', 'N/A')}")
                perturbed_dataset_name = pert_info.get('dataset', args.dataset)
            else:
                perturbed_dataset_name = args.dataset

            cfg = CS_DATASETS[perturbed_dataset_name]
            if os.path.exists(data_file):
                # 旧格式：单个 data.pt 文件。若目录同时包含新格式文件，优先使用新格式。
                raw_format_files = [cfg_file for cfg_file in (
                    'pap.npz', 'psp.npz', 'mam.npz', 'mdm.npz'
                ) if os.path.exists(os.path.join(args.perturbed_data, cfg_file))]
                has_raw_format = (
                    os.path.exists(os.path.join(args.perturbed_data, cfg['feat']))
                    and len(raw_format_files) >= len(cfg['meta_paths'])
                    and os.path.exists(os.path.join(args.perturbed_data, 'labels.npy'))
                )
                if not has_raw_format:
                    data = torch.load(data_file)
                    print(f"\nLoaded from data.pt")
                else:
                    data = None
            else:
                data = None

            if data is None:
                # 新格式：目录包含与原始 datasets/ 相同格式的文件
                # 直接用 get_cs_dataset 的逻辑加载
                import scipy.sparse as sp
                from utils import (CS_DATASETS, _binarize_symmetric,
                                   _sparse_to_edge_index, _sparsify_topk,
                                   _validate_sparsify_topk)

                cfg = CS_DATASETS[perturbed_dataset_name]
                pert_dir = args.perturbed_data

                # 加载特征
                feat_sp = sp.load_npz(os.path.join(pert_dir, cfg['feat']))
                x = torch.from_numpy(feat_sp.toarray()).float()
                row_sum = x.sum(dim=1, keepdim=True).clamp(min=1.0)
                x = x / row_sum

                # 加载标签
                labels = np.load(os.path.join(pert_dir, 'labels.npy'))
                y = torch.from_numpy(labels.astype(np.int64))

                # 加载默认元路径 → edge_index（尊重 --meta_path 参数）
                if args.meta_path and args.meta_path != 'all':
                    paths_to_merge = [args.meta_path]
                elif args.meta_path == 'all':
                    paths_to_merge = cfg['meta_paths']
                else:
                    paths_to_merge = cfg['default']
                adj = None
                for mp in paths_to_merge:
                    m = sp.load_npz(os.path.join(pert_dir, mp))
                    m = (m > 0).astype(np.float64)
                    adj = m if adj is None else adj + m
                adj = _binarize_symmetric(adj)
                edge_index = _sparse_to_edge_index(adj)

                data = Data(x=x, edge_index=edge_index, y=y)

                # 生成 train/val/test mask（60/20/20 划分）
                num_nodes = x.size(0)
                labeled_indices = torch.where(y >= 0)[0]
                n_labeled = labeled_indices.size(0)
                perm = torch.randperm(n_labeled)
                n_train = int(0.6 * n_labeled)
                n_val = int(0.2 * n_labeled)
                data.train_mask = torch.zeros(num_nodes, dtype=torch.bool)
                data.val_mask = torch.zeros(num_nodes, dtype=torch.bool)
                data.test_mask = torch.zeros(num_nodes, dtype=torch.bool)
                data.train_mask[labeled_indices[perm[:n_train]]] = True
                data.val_mask[labeled_indices[perm[n_train:n_train + n_val]]] = True
                data.test_mask[labeled_indices[perm[n_train + n_val:]]] = True

                # cs_edge_index: 合并元路径（尊重 --meta_path 参数）
                if args.meta_path and args.meta_path != 'all':
                    cs_paths = [args.meta_path]
                elif args.meta_path == 'all':
                    cs_paths = cfg['meta_paths']
                else:
                    cs_paths = cfg['default']
                cs_adj = None
                for mp in cs_paths:
                    m = sp.load_npz(os.path.join(pert_dir, mp))
                    m = (m > 0).astype(np.float64)
                    cs_adj = m if cs_adj is None else cs_adj + m
                cs_adj = _binarize_symmetric(cs_adj)
                data.cs_edge_index = _sparse_to_edge_index(cs_adj)
                print(f"  [cs_full_graph] merged {cs_paths} -> "
                      f"{data.cs_edge_index.size(1)} directed edges")

                # 多关系: edge_index_list（尊重 --meta_path 参数）
                if args.meta_path and args.meta_path != 'all':
                    multi_paths = [args.meta_path]
                elif args.meta_path == 'all':
                    multi_paths = cfg['meta_paths']
                else:
                    multi_paths = cfg['default']
                edge_index_list = []
                relation_names = []
                training_adj = None
                if args.sparsify_topk is not None:
                    _validate_sparsify_topk(args.sparsify_topk)
                for mp in multi_paths:
                    m_raw = sp.load_npz(os.path.join(pert_dir, mp))
                    if (args.sparsify_topk is not None
                            and m_raw.nnz / max(m_raw.shape[0], 1) > args.sparsify_topk):
                        m = _sparsify_topk(m_raw, args.sparsify_topk)
                        print(f"  [sparsify] {mp}: {m_raw.nnz} -> {m.nnz} edges "
                              f"(top-k={args.sparsify_topk})")
                    else:
                        m = _binarize_symmetric(m_raw)
                    training_adj = m if training_adj is None else training_adj.maximum(m)
                    edge_index_list.append(_sparse_to_edge_index(m))
                    relation_names.append(mp.replace('.npz', ''))
                data.edge_index_list = edge_index_list
                data.num_relations = len(edge_index_list)
                data.relation_names = relation_names
                # Keep every selected relation in the training union, but avoid
                # passing the dense search graph to auxiliary training steps.
                if args.sparsify_topk is not None:
                    data.edge_index = _sparse_to_edge_index(
                        _binarize_symmetric(training_adj))
                if not args.cs_full_graph:
                    data.cs_edge_index = data.edge_index

                print(f"\nLoaded from perturbed directory files")

                # ---- 加载遮蔽信息 (mask_info.json) ----
                mask_info_file = os.path.join(pert_dir, 'mask_info.json')
                if os.path.exists(mask_info_file):
                    with open(mask_info_file, 'r') as mf:
                        mask_info = json.load(mf)
                    # 加载被删除/添加的边
                    edges_del_file = os.path.join(pert_dir, 'edges_deleted.npy')
                    edges_add_file = os.path.join(pert_dir, 'edges_added.npy')
                    if os.path.exists(edges_del_file):
                        mask_info['edges_deleted'] = [tuple(e) for e in np.load(edges_del_file, allow_pickle=True).tolist()]
                    else:
                        mask_info['edges_deleted'] = []
                    if os.path.exists(edges_add_file):
                        mask_info['edges_added'] = [tuple(e) for e in np.load(edges_add_file, allow_pickle=True).tolist()]
                    else:
                        mask_info['edges_added'] = []
                    # S+ 节点集合
                    if mask_info.get('S_plus') is not None:
                        mask_info['S_plus_set'] = set(mask_info['S_plus'])
                    else:
                        mask_info['S_plus_set'] = set()
                    print(f"  [mask_info] type={mask_info.get('mask_name', 'unknown')}, "
                          f"S+ size={mask_info.get('S_plus_size', 0)}, "
                          f"deleted={len(mask_info['edges_deleted'])}, "
                          f"added={len(mask_info['edges_added'])}")
                else:
                    mask_info = None

            print(f"Number of nodes: {data.num_nodes}")
            print(f"Number of edges: {data.edge_index.size(1)}")
            print(f"Number of features: {data.num_features}")
            if hasattr(data, 'y') and data.y is not None:
                print(f"Number of classes: {int(data.y.max().item()) + 1}")
        else:
            # 旧格式：单个 .pt 文件
            from data_perturbation import load_perturbed_data
            data = load_perturbed_data(args.perturbed_data)
            print(f"Perturbed data loaded successfully!")
            print(f"Number of nodes: {data.num_nodes}")
            print(f"Number of edges: {data.edge_index.size(1)}")

        print(f"{'='*60}\n")

    if mask_info and (mask_info.get('mask_name') == 'raw_multi_mixed_del05_add05'
                      or mask_info.get('metric_protocol') == 'raw_union_v1'):
        if args.meta_path != 'all' or not args.cs_full_graph or args.eval_perturb_mode != 'none':
            raise ValueError('Raw mixed union metrics require meta_path=all, cs_full_graph and eval_perturb_mode=none')
        print('[metrics] query-macro P/R/F1/Jaccard; ARR_union excludes empty targets; MDR/ACS disabled')

    # 兼容: 没有 edge_index_list 的数据集补齐
    if not hasattr(data, 'edge_index_list'):
        data.edge_index_list = None
        data.num_relations = 1
    use_multi = (args.encoder == 'hii') and getattr(data, 'num_relations', 1) > 1
    if args.rank_adapter and not use_multi:
        raise ValueError('Ranking adapter requires multiple relations')
    if args.evidence_feedback and not use_multi:
        raise ValueError('Evidence feedback requires multiple relations; use --meta_path all')
    if args.lambda_query_consistency > 0 and not use_multi:
        raise ValueError('Query consistency requires multiple relations; use --meta_path all')
    if (args.search_refine or args.search_prototype) and not use_multi:
        raise ValueError('Search refinement requires multiple relations')
    recovery_observed = None
    if args.lambda_relation_recovery > 0:
        if not use_multi:
            raise ValueError('Relation recovery requires multiple relations')
        import scipy.sparse as sp
        recovery_observed = []
        for name in data.relation_names:
            observed = sp.load_npz(osp.join(args.perturbed_data, name + '.npz')).tocsr()
            if observed.shape != (data.num_nodes, data.num_nodes):
                raise ValueError('Observed relation/node shape mismatch')
            observed = (observed.maximum(observed.T) > 0).astype(np.uint8)
            recovery_observed.append(observed)
        print('[relation-recovery] negative exclusion uses full observed relations, no attack truth')

    data.edge_index = to_undirected(data.edge_index)
    num_features = data.x.shape[1]

    upper_edges = filter_upper_edges(data.edge_index)
    lower_edges = torch.stack([upper_edges[1], upper_edges[0]], dim=0)
    data.edge_index = torch.cat([upper_edges, lower_edges], dim=1)

    # 多关系: 逐关系做同样的 filter_upper + 双向拼接
    if use_multi:
        new_list = []
        for ei in data.edge_index_list:
            ei = to_undirected(ei)
            up = filter_upper_edges(ei)
            lo = torch.stack([up[1], up[0]], dim=0)
            new_list.append(torch.cat([up, lo], dim=1))
        data.edge_index_list = new_list
        ones_list = [torch.ones(ei.size(1)).to(device) for ei in data.edge_index_list]
        rel_info = ', '.join(f"{n}({ei.size(1)} edges)"
                             for n, ei in zip(data.relation_names, data.edge_index_list))
        print(f"[data] 多关系 R={data.num_relations}: {rel_info}")

    data = data.to(device)

    # ========== 图规模检测与子图采样 ==========
    num_nodes = data.num_nodes
    num_edges = data.edge_index.size(1)
    print(f"[data] Graph size: {num_nodes} nodes, {num_edges} edges")

    # 检测 GPU 显存, 动态调整采样阈值
    gpu_memory_gb = 0
    if device.type == 'cuda':
        gpu_memory_gb = torch.cuda.get_device_properties(device).total_memory / 1e9
        print(f"[data] GPU memory: {gpu_memory_gb:.1f} GB")

    # 根据显存调整阈值: 全图 GCN 显存占用 = O(E × hidden_dim)
    if gpu_memory_gb >= 20:
        # 24GB GPU: 节点 >80K 或 边 >500K 就采样 (保守)
        node_threshold = 80000
        edge_threshold = 5000000
        target_nodes = 60000
        print(f"[data] Using high-memory thresholds (80K nodes, 5M edges)")
    elif gpu_memory_gb >= 16:
        # 16GB GPU: 节点 >50K 或 边 >5M 采样
        node_threshold = 50000
        edge_threshold = 5000000
        target_nodes = 40000
        print(f"[data] Using medium-memory thresholds (50K nodes, 5M edges)")
    else:
        # 12GB GPU: 节点 >50K 或 边 >300K 采样
        node_threshold = 50000
        edge_threshold = 300000
        target_nodes = 40000
        print(f"[data] Using standard-memory thresholds (50K nodes, 300K edges)")

    # 大图自动子图采样
    should_sample = (num_nodes > node_threshold) or (num_edges > edge_threshold)
    if args.eval_only and should_sample:
        # Evaluation must keep the training graph and original query IDs.
        # Switching devices must never silently change the evaluated dataset.
        print('[eval] automatic subgraph sampling disabled; preserving node IDs and full input graph')
        should_sample = False
    if should_sample:
        if distribution_enabled:
            raise ValueError('IDBR v1 requires original node IDs; automatic subgraph sampling is unsupported')
        if args.rank_adapter:
            raise ValueError('Ranking stage requires original node ids; automatic subgraph sampling is unsupported')
        if args.pathsim_feedback:
            raise ValueError('Path evidence requires original node ids; disable automatic node relabeling')
        if args.lambda_relation_recovery > 0:
            raise ValueError('Relation recovery cannot use automatic node relabeling; lower training edge count explicitly')
        target_nodes = min(target_nodes, num_nodes // 2)
        print(f"[WARNING] 大图检测 ({num_nodes} nodes, {num_edges} edges). 超出阈值, 启用子图采样.")
        print(f"  [AUTO] 采样到 {target_nodes} 个节点及其邻域")

        # 随机选择种子节点
        seed_nodes = torch.randperm(num_nodes)[:target_nodes]

        # 提取 k-hop 邻域 (简单实现: 只取 1-hop)
        from torch_geometric.utils import k_hop_subgraph
        subset, edge_index, mapping, edge_mask = k_hop_subgraph(
            seed_nodes, num_hops=1, edge_index=data.edge_index,
            relabel_nodes=True, num_nodes=num_nodes
        )

        # 更新 data 为子图
        data.x = data.x[subset]
        data.edge_index = edge_index
        if data.y is not None:
            data.y = data.y[subset]
        if hasattr(data, 'train_mask') and data.train_mask is not None:
            data.train_mask = data.train_mask[subset]
            data.val_mask = data.val_mask[subset]
            data.test_mask = data.test_mask[subset]
        data.num_nodes = subset.size(0)

        print(f"  [AUTO] 子图: {data.num_nodes} nodes, {data.edge_index.size(1)} edges")
        print(f"  [AUTO] 训练集: {data.train_mask.sum().item()}, "
              f"验证集: {data.val_mask.sum().item()}, "
              f"测试集: {data.test_mask.sum().item()}")

        # 强制降低 hidden dim 以进一步节省显存
        if args.num_hidden > 128:
            old_hidden = args.num_hidden
            args.num_hidden = 128
            print(f"  [AUTO] 自动降低 num_hidden: {old_hidden} → 128")

    num_features = data.x.shape[1]

    # ========== 意图 ==========
    rng_q = torch.Generator().manual_seed(args.seed)  # 动态意图采样查询节点用
    if args.intent_source == 'dynamic':
        intent_generator = build_query_intent(num_features, args.intent_dim,
            args.intent_variant, args.intent_prototypes, args.intent_temperature,
            args.intent_residual_strength, training=args.intent_training).to(device)
        intent_vector = None  # 训练循环中每轮动态生成
        print(f"[intent] dynamic query-based, dim={args.intent_dim}")
        print(f'[intent-config] variant={args.intent_variant} '
              f'parameters={sum(p.numel() for p in intent_generator.parameters())} '
              f'K={args.intent_prototypes} tau={args.intent_temperature} '
              f'strength={args.intent_residual_strength}')
        if args.intent_training == 'normalized_input':
            print(f'[intent-training] normalized_input: RMS-scaled attributes; geometry loss disabled; '
                  f'global intent loss weight={effective_lambda_intent}')
        if args.intent_training == 'attribute_geometry':
            print('[intent-training] attribute_geometry: RMS-scaled attributes; '
                  'global intent loss disabled; batch geometry + variance floor on main optimizer')
    else:
        intent_generator = None
        intent_vector = build_intent_vector(
            args.intent_source, args.query, args.intent_dim, device, args.seed,
            encoder_name=args.intent_encoder_name,
            library_path=args.intent_library_path
        )
        print(f"[intent] source={args.intent_source}, dim={intent_vector.shape[0]}")

    # ========== 模型 (共享 encoder, 可切换 GCN / HII-GNN / Node2Vec / 多关系) ==========
    if args.encoder == 'node2vec':
        # Node2Vec 基线: 预计算嵌入 → 冻结编码器
        print(f"\n{'='*60}")
        print(f"Pre-computing Node2Vec embeddings...")
        print(f"  walk_length={args.n2v_walk_length}, context_size={args.n2v_context_size}")
        print(f"  walks_per_node={args.n2v_walks_per_node}, p={args.n2v_p}, q={args.n2v_q}")
        print(f"  embedding_dim={args.num_hidden}, epochs={args.n2v_epochs}")
        print(f"{'='*60}")
        n2v = Node2Vec(
            data.edge_index,
            embedding_dim=args.num_hidden,
            walk_length=args.n2v_walk_length,
            context_size=args.n2v_context_size,
            walks_per_node=args.n2v_walks_per_node,
            p=args.n2v_p,
            q=args.n2v_q,
            num_negative_samples=1,
            sparse=True,
        ).to(device)
        n2v_loader = n2v.loader(batch_size=128, shuffle=True, num_workers=0)
        n2v_optimizer = torch.optim.SparseAdam(n2v.parameters(), lr=0.01)
        n2v.train()
        for epoch in range(1, args.n2v_epochs + 1):
            total_loss = 0
            for pos_rw, neg_rw in n2v_loader:
                n2v_optimizer.zero_grad()
                loss = n2v.loss(pos_rw.to(device), neg_rw.to(device))
                loss.backward()
                n2v_optimizer.step()
                total_loss += loss.item()
            if epoch % max(1, args.n2v_epochs // 5) == 0 or epoch == 1:
                print(f"  [Node2Vec] epoch {epoch}/{args.n2v_epochs}  loss={total_loss/len(n2v_loader):.4f}")
        n2v.eval()
        with torch.no_grad():
            n2v_emb = n2v.embedding.weight.detach().clone()
        print(f"  Node2Vec embeddings shape: {n2v_emb.shape}")
        print(f"{'='*60}\n")
        encoder = FrozenEmbeddingEncoder(n2v_emb).to(device)
        print(f"[encoder] Node2Vec (frozen, pre-computed)")
    elif use_multi:
        path_provider = None
        if args.pathsim_feedback:
            from pathsim_evidence import ObservedPathEvidence
            path_provider = ObservedPathEvidence(args.perturbed_data,data.relation_names,data.num_nodes,
                fallback=args.pathsim_fallback,seeds=args.pathsim_seeds)
            print(f'[path-evidence] {path_provider.manifest}')
            print(f'[feedback-policy] policy={args.feedback_policy} '
                  f'min_support={args.feedback_min_support} margin={args.feedback_margin}')
            if all(kind=='unavailable' for kind in path_provider.kinds):
                raise ValueError('No valid path-count evidence. Explicitly select observed_cosine proxy or supply valid observed counts.')
        encoder = MultiRelationEncoder(
            num_features, args.num_hidden, activation, args.intent_dim,
            num_relations=data.num_relations, num_layers=args.num_layers,
            heads=args.hii_heads, icra_heads=args.icra_heads,
            icra_dim=args.icra_dim, relation_fusion=args.relation_fusion,
            evidence_feedback=args.evidence_feedback,
            feedback_fraction=args.feedback_fraction, feedback_strength=args.feedback_strength,
            path_provider=path_provider, feedback_policy=args.feedback_policy,
            feedback_min_support=args.feedback_min_support, feedback_margin=args.feedback_margin
        ).to(device)
        print(f"[encoder] MultiRelation+{args.relation_fusion.upper()}  R={data.num_relations} "
              f"hii_heads={args.hii_heads} icra_heads={args.icra_heads} "
              f"icra_dim={args.icra_dim}")
    elif args.encoder == 'hii':
        encoder = HierarchicalIntentInjectedGNN(
            num_features, args.num_hidden, activation, args.intent_dim,
            num_layers=args.num_layers, heads=args.hii_heads
        ).to(device)
        print(f"[encoder] HII-GNN  layers={args.num_layers} heads={args.hii_heads}")
    else:
        encoder = Encoder(
            num_features, args.num_hidden, activation,
            base_model=base_model, num_layers=args.num_layers
        ).to(device)
        print(f"[encoder] vanilla {args.base_model}")

    contrastive_model = IntentContrastiveModel(
        encoder, args.num_hidden, args.num_proj_hidden, args.intent_dim,
        tau=args.tau, lambda_intent=effective_lambda_intent
    ).to(device)

    # 创新点四: 可疑节点识别器 (随主模型一起优化)
    suspicious_identifier = SuspiciousNodeIdentifier(
        args.num_hidden, args.intent_dim, top_k=args.top_k_suspicious,
        degree_mode=args.importance_degree_mode
    ).to(device)

    if args.deterministic_graph:
        if data.num_nodes > 6000:
            raise ValueError('deterministic_graph is limited to 6000 nodes')
        from deterministic_graph import enable_deterministic_graph
        enable_deterministic_graph(encoder, suspicious_identifier)
    train_params = (list(contrastive_model.parameters())
                    + list(suspicious_identifier.parameters()))
    if intent_generator is not None:
        train_params += list(intent_generator.parameters())
    optimizer_train = torch.optim.Adam(
        train_params,
        lr=args.learning_rate_train, weight_decay=args.wd_train
    )

    adv_model = IntentGuidedAdversarialModel(
        encoder, args.num_hidden, args.intent_dim, args.num_edge_hidden,
        num_cand_per_node=effective_num_cand_per_node,
        num_relations=(data.num_relations if use_multi else 1),
        cand_sources=args.cand_sources,
        cand_source_topk=args.cand_source_topk,
        cand_label_mode=args.cand_label_mode,
        cand_hard_threshold=args.cand_hard_threshold,
        cand_intent_dist_k=args.cand_intent_dist_k,
        cand_intent_dist_tau=args.cand_intent_dist_tau
    ).to(device)
    from minmax_roles import adversary_parameters, MinMaxRoles
    attack_params = adversary_parameters(adv_model, strict=args.minmax_mode=='strict')
    if intent_generator is not None:
        intent_ids = {id(p) for p in intent_generator.parameters()}
        if intent_ids & {id(p) for p in attack_params} or not intent_ids <= {id(p) for p in train_params}:
            raise RuntimeError('Intent parameters must belong only to the main optimizer')
    optimizer_adv = torch.optim.Adam(
        attack_params, lr=args.learning_rate_adv,
        weight_decay=args.wd_adv
    )
    minmax_roles = (MinMaxRoles(contrastive_model,adv_model,suspicious_identifier,intent_generator)
                    if args.minmax_mode=='strict' else None)
    overlap = len({id(p) for p in train_params} & {id(p) for p in attack_params})
    if args.deterministic_graph:
        from idbr_distribution import parameter_identity
        print('[repeatability-init]', parameter_identity(encoder, intent_generator, suspicious_identifier, adv_model), flush=True)
    print(f'[training-protocol] minmax={args.minmax_mode} optimizer_overlap={overlap} '
          f'importance_degree={args.importance_degree_mode}',flush=True)

    # ========== 断点续训 (checkpoint / resume) ==========
    if distribution_enabled:
        if not use_multi or data.num_relations < 2:
            raise ValueError('IDBR v1 requires at least two observed relations')
        if args.idbr_clusters >= data.num_nodes:
            raise ValueError('IDBR clusters must be smaller than node count')
        encoder.distribution_support = args.idbr_support
    # 每轮把最新状态原子写入单个文件(覆盖旧的); 崩溃后 --resume 从中断处继续。
    ckpt_name = (f'ckpt_{args.model_name}_{args.dataset}_{args.encoder}.pt'
                 if args.model_name else f'ckpt_{args.dataset}_{args.encoder}.pt')
    ckpt_path = args.ckpt_path or osp.join('checkpoints', ckpt_name)
    if (args.intent_experiment or args.intent_variant != 'mlp') and not args.eval_only and not args.resume and osp.exists(ckpt_path):
        raise FileExistsError(f'Intent experiment checkpoint exists: {ckpt_path}; use a new model_name or --resume')
    os.makedirs(osp.dirname(ckpt_path) or '.', exist_ok=True)

    def _save_ckpt(path, epoch, train_elapsed):
        ckpt = {
            'config': vars(args),
            'idbr_cache': (encoder.intent_distribution.export()
                if (args.idbr_fusion or getattr(args, 'semantic_mode', 'off') != 'off') and encoder.intent_distribution is not None else None),
            'semantic_scale': getattr(encoder, 'semantic_scale', 0.0),
            'semantic_cache': (encoder.semantic_aggregation.export()
                if getattr(encoder, 'semantic_aggregation', None) is not None else None),
            'idbr_semantic_targets': (getattr(encoder, 'idbr_semantic_targets', None).export()
                if getattr(encoder, 'idbr_semantic_targets', None) is not None else None),
            'idbr_semantic_loss_scale': getattr(encoder, 'idbr_semantic_loss_scale', 0.0),
            'idbr_semantic_intent': getattr(encoder, 'idbr_semantic_intent', None),
            'idbr_scale': getattr(encoder, 'distribution_scale', 0.0),
            'feedback_scale': getattr(encoder, 'feedback_scale', 1.0),
            'path_evidence_manifest': (encoder.feedback.path_provider.manifest
                if args.pathsim_feedback else None),
            'epoch': epoch,
            'train_elapsed': train_elapsed,
            'contrastive_model': contrastive_model.state_dict(),
            'suspicious_identifier': suspicious_identifier.state_dict(),
            'adv_model': adv_model.state_dict(),
            'optimizer_train': optimizer_train.state_dict(),
            'optimizer_adv': optimizer_adv.state_dict(),
            'intent_generator': (intent_generator.state_dict()
                                 if intent_generator is not None else None),
            'rng_q': rng_q.get_state(),
            'torch_rng': torch.get_rng_state(),
            'cuda_rng': (torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None),
            'numpy_rng': np.random.get_state(),
            'python_rng': random.getstate(),
        }
        tmp = path + '.tmp'
        torch.save(ckpt, tmp)
        os.replace(tmp, path)   # 原子替换: 即使写盘时崩溃也不损坏旧存档

    def _load_ckpt(path):
        import inspect
        load_options = {'weights_only': False} if 'weights_only' in inspect.signature(torch.load).parameters else {}
        ckpt = torch.load(path, map_location='cpu', **load_options)
        saved_cfg = ckpt.get('config', {})
        if saved_cfg.get('deterministic_graph', False) != getattr(args, 'deterministic_graph', False):
            raise ValueError('Checkpoint deterministic_graph protocol mismatch; use a new training run')
        from idbr_distribution import validate_config
        validate_config(saved_cfg, vars(args))
        validate_intent_checkpoint(saved_cfg, vars(args))
        for key in ('minmax_mode','importance_degree_mode'):
            if saved_cfg.get(key,'legacy') != getattr(args,key):
                raise ValueError(f'Checkpoint configuration mismatch: {key}; start a separate training run')
        # Pre-policy checkpoints implement legacy selection. Never silently
        # reinterpret a trained checkpoint using a different evidence rule.
        for key, default in (('feedback_policy','legacy'),
                             ('feedback_min_support',.6), ('feedback_margin',.1)):
            if saved_cfg.get(key, default) != getattr(args,key):
                raise ValueError(f'Checkpoint configuration mismatch: {key}')
        for key in ('evidence_feedback', 'feedback_fraction', 'feedback_strength',
                    'pathsim_feedback','pathsim_fallback','pathsim_seeds'):
            if key in saved_cfg and saved_cfg[key] != getattr(args, key):
                raise ValueError(f'Checkpoint configuration mismatch: {key}')
        if args.pathsim_feedback and ckpt.get('path_evidence_manifest') != encoder.feedback.path_provider.manifest:
            raise ValueError('Observed path evidence differs from checkpoint manifest')
        if args.evidence_feedback:
            encoder.feedback_scale = ckpt.get('feedback_scale', 1.0)
        contrastive_model.load_state_dict(ckpt['contrastive_model'])
        suspicious_identifier.load_state_dict(ckpt['suspicious_identifier'])
        adv_model.load_state_dict(ckpt['adv_model'])
        if args.idbr_fusion or getattr(args, 'semantic_mode', 'off') != 'off':
            from idbr_distribution import FixedIntentDistribution, graph_identity, observed_matrices
            cache_state = ckpt.get('idbr_cache')
            if cache_state is None and ckpt['epoch'] >= args.idbr_warmup:
                raise ValueError('IDBR checkpoint is missing the trained distribution cache')
            if args.eval_only and cache_state is None:
                raise ValueError('IDBR evaluation requires a post-warmup checkpoint')
            if cache_state is not None:
                identity = graph_identity(data.x, observed_matrices(data.edge_index_list, data.num_nodes), data.relation_names)
                encoder.intent_distribution = FixedIntentDistribution.restore(cache_state, identity)
                if (cache_state['metadata']['epoch'] != args.idbr_warmup
                        or cache_state['metadata']['clusters'] != args.idbr_clusters
                        or tuple(cache_state['distributions'].shape[:2]) != (data.num_relations, data.num_nodes)):
                    raise ValueError('IDBR checkpoint cache metadata/shape mismatch')
                encoder.distribution_scale = ckpt['idbr_scale']
                if getattr(args, 'semantic_mode', 'off') != 'off':
                    from intent_semantic_aggregation import IntentSemanticAggregation
                    if ckpt.get('semantic_cache') is None:
                        raise ValueError('Semantic checkpoint is missing multihop distributions')
                    encoder.semantic_aggregation = IntentSemanticAggregation.restore(encoder.intent_distribution,
                        ckpt['semantic_cache'], args.semantic_mode, args.semantic_rho)
                    encoder.semantic_scale = ckpt['semantic_scale']
                print('[idbr-cache] restored', encoder.intent_distribution.diagnostics(), flush=True)
        if getattr(args, 'idbr_semantic_loss', False) and ckpt.get('idbr_semantic_targets') is not None:
            from idbr_semantic_loss import RelationSemanticTargets
            encoder.idbr_semantic_targets = RelationSemanticTargets.restore(
                ckpt['idbr_semantic_targets'], data.relation_names, args.idbr_semantic_temperature,
                data.x,data.edge_index_list)
            encoder.idbr_semantic_loss_scale = ckpt.get('idbr_semantic_loss_scale', 0.0)
            encoder.idbr_semantic_intent = ckpt.get('idbr_semantic_intent')
            if encoder.idbr_semantic_intent is None:
                raise ValueError('Checkpoint missing fixed semantic reference intent')
        elif getattr(args,'idbr_semantic_loss',False) and ckpt['epoch'] >= args.idbr_warmup:
            raise ValueError('Checkpoint is missing IDBR semantic targets; use a fresh model_name')
        if not args.eval_only:
            optimizer_train.load_state_dict(ckpt['optimizer_train'])
            optimizer_adv.load_state_dict(ckpt['optimizer_adv'])
        if intent_generator is not None and ckpt.get('intent_generator'):
            intent_generator.load_state_dict(ckpt['intent_generator'])
        rng_q.set_state(ckpt['rng_q'])
        torch.set_rng_state(ckpt['torch_rng'])
        if ckpt.get('cuda_rng') is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(ckpt['cuda_rng'])
        if ckpt.get('numpy_rng') is not None:
            np.random.set_state(ckpt['numpy_rng'])
        if ckpt.get('python_rng') is not None:
            random.setstate(ckpt['python_rng'])
        return ckpt['epoch'] + 1, ckpt.get('train_elapsed', 0.0)

    start_epoch, train_elapsed_prev = 1, 0.0
    if args.eval_only:
        if not osp.exists(ckpt_path):
            raise FileNotFoundError(f'--eval_only 需要已有检查点: {ckpt_path}')
        loaded_next_epoch, train_elapsed_prev = _load_ckpt(ckpt_path)
        start_epoch = args.num_epochs + 1
        print(f'[ckpt] eval-only 从 {ckpt_path} 加载, '
              f'检查点已完成 {loaded_next_epoch - 1} 轮, 跳过训练')
    elif args.resume and osp.exists(ckpt_path):
        start_epoch, train_elapsed_prev = _load_ckpt(ckpt_path)
        print(f'[ckpt] 从 {ckpt_path} 恢复, 已完成 {start_epoch - 1} 轮, '
              f'从第 {start_epoch} 轮继续')
    elif args.resume:
        print(f'[ckpt] 未找到存档 {ckpt_path}, 从头开始训练')

    if args.intent_experiment or args.intent_variant != 'mlp':
        from intent_experiment import save_manifest
        save_manifest(run_log_path + '.intent_manifest.json', vars(args), ckpt_path,
                      intent_generator, data.relation_names if use_multi else [])

    # ========== 日志 ==========
    log_dir = "log"
    os.makedirs(log_dir, exist_ok=True)
    log_file = osp.join(log_dir, "run_ig_results.txt")
    with open(log_file, "a") as f:
        f.write("########################################\n")
        f.write(str(vars(args)) + "\n")

    ones = torch.ones(data.num_edges).to(device)

    def _build_views_single(adv_m, cont_m, intent):
        """单关系模式: 原有逻辑——合并图上一次扰动。返回 (z_adv, z_rec, reg, fea_up, fea_lo, edge_info)。"""
        info = adv_m(data.x, data.edge_index, ones, intent)
        aw, rw, rg, cw = generate_ar_edge_weight(info, args.adv_temp, args.bias)
        aw2 = torch.cat([aw, aw], dim=0)
        za = cont_m(data.x, data.edge_index, aw2, intent)
        rei, rew = build_reconstruction_edges(data.edge_index, rw, info['cand_edges'], cw)
        zr = cont_m(data.x, rei, rew, intent)
        if effective_lambda_cand_bce > 0:
            cand_logits = info['cand_edge_logits']
            cand_targets = info['cand_edge_targets']
            num_cand = info['cand_edges'].size(1)
        else:
            cand_logits = None
            cand_targets = None
            num_cand = 0
        edge_aux = {
            'alpha': None,
            'cand_logits': cand_logits,
            'cand_targets': cand_targets,
            'num_cand': num_cand,
        }
        return za, zr, rg, info['upper_edge_fea'], info['lower_edge_fea'], edge_aux

    def _build_views_multi(adv_m, cont_m, intent):
        """多关系模式: per-relation 扰动 → 各用各的 adv/rec 边 → ICRA 融合。"""
        infos = adv_m.forward_multi(data.x, data.edge_index_list, ones_list, intent)
        adv_ws, rec_ei_list, rec_ew_list = [], [], []
        regs, fea_ups, fea_los = [], [], []
        cand_logits, cand_targets = [], []
        num_cand = 0
        for r, info in enumerate(infos):
            aw, rw, rg, cw = generate_ar_edge_weight(info, args.adv_temp, args.bias)
            adv_ws.append(torch.cat([aw, aw], dim=0))
            rei, rew = build_reconstruction_edges(
                data.edge_index_list[r], rw, info['cand_edges'], cw)
            rec_ei_list.append(rei)
            rec_ew_list.append(rew)
            regs.append(rg)
            fea_ups.append(info['upper_edge_fea'])
            fea_los.append(info['lower_edge_fea'])
            if effective_lambda_cand_bce > 0:
                cand_logits.append(info['cand_edge_logits'])
                cand_targets.append(info['cand_edge_targets'])
                num_cand += info['cand_edges'].size(1)
        za = cont_m(data.x, data.edge_index_list, adv_ws, intent)
        raw_zs, zr, alpha = cont_m.encoder.encode_per_relation(
            data.x, rec_ei_list, rec_ew_list, intent)
        reg_mean = torch.stack(regs).mean()
        if effective_lambda_cand_bce > 0:
            cand_logits = torch.cat(cand_logits, 0)
            cand_targets = torch.cat(cand_targets, 0)
        else:
            cand_logits = None
            cand_targets = None
            num_cand = 0
        edge_aux = {
            'alpha': alpha,
            'relation_raw': raw_zs,
            'cand_logits': cand_logits,
            'cand_targets': cand_targets,
            'num_cand': num_cand,
        }
        return (za, zr, reg_mean, torch.cat(fea_ups, 0),
                torch.cat(fea_los, 0), edge_aux)

    build_views = _build_views_multi if use_multi else _build_views_single

    # ========== 训练 (Min-Max) ==========
    start = t() - train_elapsed_prev    # 续训时把已训耗时算进总时间
    # 阶段B: query-centric 结构采样使用与 CS 评测一致的完整图
    qc_adj = None
    if args.lambda_igqc > 0 or args.lambda_ic_spnm > 0 or args.lambda_ilssc > 0:
        qc_adj = _build_adj_list(_cs_edge_index(data), data.num_nodes)
    if args.lambda_igqc > 0:
        print(f"[IGQC] 全量图邻接表就绪, lambda={args.lambda_igqc}, "
              f"pos={args.igqc_pos} neg={args.igqc_neg} "
              f"B={args.igqc_num_queries} gate={args.igqc_intent_gate}")
    if args.lambda_ic_spnm > 0:
        print(f"[IC-SPNM] 全量图邻接表就绪, lambda={args.lambda_ic_spnm}, "
              f"pos={args.ic_spnm_pos} neg={args.ic_spnm_neg} "
              f"B={args.ic_spnm_num_queries} pool={args.ic_spnm_hard_pool} "
              f"pos_mode={args.ic_spnm_pos_mode} "
              f"frontier_ratio={args.ic_spnm_frontier_ratio} "
              f"frontier_hops={args.ic_spnm_frontier_hops} "
              f"frontier_pool={args.ic_spnm_frontier_pool} "
              f"intent_beta={args.ic_spnm_intent_beta} "
              f"struct_beta={args.ic_spnm_struct_beta} "
              f"susp_alpha={args.ic_spnm_suspicious_alpha}")
    if args.lambda_ilssc > 0:
        print(f"[ILSSC] 全量图邻接表就绪, lambda={args.lambda_ilssc}, "
              f"seed={args.ilssc_seed_size} neg={args.ilssc_neg} "
              f"B={args.ilssc_num_queries} pool={args.ilssc_hard_pool} "
              f"hops={args.ilssc_hops} "
              f"frontier_pool={args.ilssc_frontier_pool} "
              f"conn_beta={args.ilssc_conn_beta} "
              f"sim_beta={args.ilssc_sim_beta} "
              f"high_order_beta={args.ilssc_high_order_beta} "
              f"proto_alpha={args.ilssc_proto_alpha} "
              f"use_intent_dist={args.ilssc_use_intent_dist} "
              f"dist_k={args.intent_dist_k} "
              f"dist_tau={args.intent_dist_tau} "
              f"dist_beta={args.intent_dist_beta} "
              f"dist_proto_mode={args.intent_dist_proto_mode} "
              f"dist_stable={args.intent_dist_stable} "
              f"dist_update_interval={args.intent_dist_update_interval} "
              f"dist_ema={args.intent_dist_ema} "
              f"dist_conf_tau={args.intent_dist_conf_tau} "
              f"dist_min_conf={args.intent_dist_min_conf}")
    intent_dist_memory = None
    if args.ilssc_use_intent_dist and args.intent_dist_stable:
        intent_dist_memory = IntentDistributionMemory(args, device)
        print(f"[SCID-ILSSC] stable intent distribution memory enabled, "
              f"K={args.intent_dist_k}, interval={args.intent_dist_update_interval}, "
              f"ema={args.intent_dist_ema}, anchor_pool={args.intent_dist_anchor_pool}")

    prev = t()
    epoch = start_epoch - 1             # 续训跳过循环时兜底: 最后已完成的轮次
    for epoch in range(start_epoch, args.num_epochs + 1):
        if args.idbr_semantic_loss:
            encoder.idbr_semantic_loss_scale = min(1., max(0.,
                (epoch-args.idbr_warmup)/args.idbr_ramp))
        if args.semantic_mode != 'off':
            encoder.semantic_scale = args.semantic_strength * min(1., max(0.,
                (epoch-args.idbr_warmup)/args.idbr_ramp))
        if args.idbr_fusion:
            encoder.distribution_scale = args.idbr_strength * min(1.0, max(0.0,
                (epoch - args.idbr_warmup) / args.idbr_ramp))
        if args.evidence_feedback:
            encoder.feedback_scale = min(1.0, max(0.0,
                (epoch - args.feedback_warmup) / args.feedback_ramp))
        # 动态意图: 每轮采样一个查询节点, 由其特征生成意图(端到端训练生成器)
        if intent_generator is not None:
            q_epoch = torch.randint(0, data.num_nodes, (1,),
                                    generator=rng_q).item()
            intent_vector = intent_generator(data.x[q_epoch])
            if args.idbr_fusion:
                encoder.set_distribution_query(q_epoch)
            if args.evidence_feedback:
                encoder.set_feedback_query(q_epoch)
        # Phase1 把意图当固定输入(detach), 仅 Phase2 训练意图生成器
        intent_p1 = intent_vector.detach()

        # 周期性刷新候选新边(用当前嵌入重选, 第 1 轮在 forward 内部自动生成)
        if args.cand_refresh_interval > 0 and epoch > 1 and (epoch - 1) % args.cand_refresh_interval == 0:
            with torch.no_grad():
                if use_multi:
                    adv_model.refresh_candidate_edges_multi(
                        data.x, data.edge_index_list, ones_list, intent_p1)
                else:
                    adv_model.refresh_candidate_edges(
                        data.x, data.edge_index, ones, intent_p1)

        # ----- Phase 1: 对抗生成器最大化损失 -----
        adv_model.train()
        adv_model.zero_grad()
        contrastive_model.eval()

        if minmax_roles is not None:
            minmax_roles.activate(attack=True)

        z_adv, z_rec, reg, fea_up, fea_lo, _ = build_views(
            adv_model, contrastive_model, intent_p1)

        loss, _ = contrastive_model.total_loss(
            z_adv, z_rec, intent_p1, reg,
            reg_lambda=args.reg_lambda, adv_lambda=effective_adv_lambda,
            edge_fea_adv=fea_up, edge_fea_rec=fea_lo
        )
        (-loss).backward()
        optimizer_adv.step()

        # 显式释放 Phase 1 张量, 避免与 Phase 2 叠加导致 OOM
        del z_adv, z_rec, reg, fea_up, fea_lo, loss
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # ----- Phase 2: 主模型(+意图生成器)最小化损失 -----
        contrastive_model.train()
        optimizer_train.zero_grad()
        adv_model.eval()

        if minmax_roles is not None:
            minmax_roles.activate(attack=False)

        # 动态模式: 重新从同一个查询节点生成意图(这次保留梯度, 训练生成器)
        if intent_generator is not None:
            intent_vector = intent_generator(data.x[q_epoch])

        z_adv, z_rec, reg, fea_up, fea_lo, aux = build_views(
            adv_model, contrastive_model, intent_vector)
        alpha = aux.get('alpha') if aux is not None else None

        # 创新点四: 识别可疑节点(用重构视图表示)
        # 关键显存优化: 传入 detach 后的 z_rec 和 intent_vector, 避免 edge_importance
        # 在 E 条边 (ACM ~4.3M) 上分块 forward 的梯度图把所有 chunk 中间量一直
        # 持有到 backward, 造成 O(N·chunk·hidden) 的显存堆积 (~16GB on ACM).
        # 识别器自身的 MLP 参数仍从 l_susp 获得梯度, 只是编码器不通过 l_susp
        # 回传 (编码器由对比损失训练, 语义上更合理).
        susp_idx, node_score = suspicious_identifier(
            z_rec.detach(), data.edge_index, intent_vector.detach(),
            node_time=extract_node_time(data)
        )
        # 训练识别器: 可疑分对齐两视图发散度(被篡改节点发散更大)
        with torch.no_grad():
            divergence = 1.0 - F.cosine_similarity(z_adv, z_rec, dim=-1)
            divergence = divergence / (divergence.max() + 1e-8)
        l_susp = F.mse_loss(node_score, divergence)

        # 阶段B IGQC: 采样查询批, 意图对齐 top-k 正邻居 + 随机负样本, 逐q生成意图
        igqc_args = None
        if qc_adj is not None and args.lambda_igqc > 0:
            B, m, n = args.igqc_num_queries, args.igqc_pos, args.igqc_neg
            N = data.num_nodes
            dev = data.x.device
            # 采样阶段用于筛正样本的意图对齐空间(detach, 不回传到筛选)
            with torch.no_grad():
                z_align = F.normalize(
                    contrastive_model.intent_proj(z_rec), dim=-1)
            q_first = q_epoch if intent_generator is not None else int(
                torch.randint(0, N, (1,), generator=rng_q).item())
            q_list = [q_first] + torch.randint(
                0, N, (B - 1,), generator=rng_q).tolist()
            pos_rows, neg_rows, valid_q, intent_list = [], [], [], []
            for qi in q_list:
                nbrs = list(qc_adj[qi])
                if len(nbrs) == 0:
                    continue
                # 逐q意图(保留梯度以端到端训练生成器)
                if intent_generator is not None:
                    iq = intent_generator(data.x[qi])
                else:
                    iq = intent_vector
                # 意图对齐 top-m: 门控开且邻居够多时按对齐度筛掉跨类邻居
                if args.igqc_intent_gate and len(nbrs) > m:
                    nbr_t = torch.tensor(nbrs, device=dev)
                    with torch.no_grad():
                        iq_n = F.normalize(iq.detach(), dim=-1)
                        align = z_align[nbr_t] @ iq_n
                        top = torch.topk(align, m).indices
                    pos_rows.append(nbr_t[top].cpu().numpy())
                else:
                    pos_rows.append(np.random.choice(
                        nbrs, size=m, replace=len(nbrs) < m))
                neg_rows.append(np.random.randint(0, N, size=n))
                valid_q.append(qi)
                intent_list.append(iq)
            if valid_q:
                intent_batch = torch.stack(intent_list)
                igqc_args = dict(
                    z=z_rec,
                    q_idx=torch.tensor(valid_q, device=dev),
                    intent_batch=intent_batch,
                    pos_idx=torch.tensor(np.stack(pos_rows), device=dev),
                    neg_idx=torch.tensor(np.stack(neg_rows), device=dev),
                    gate=args.igqc_intent_gate,
                )

        ic_spnm_args = None
        ic_spnm_stats = None
        if qc_adj is not None and args.lambda_ic_spnm > 0:
            ic_spnm_args, ic_spnm_stats = build_ic_spnm_args(
                z_rec=z_rec,
                data=data,
                q_epoch=(q_epoch if intent_generator is not None else 0),
                intent_vector=intent_vector,
                intent_generator=intent_generator,
                contrastive_model=contrastive_model,
                qc_adj=qc_adj,
                node_score=node_score,
                args=args,
                rng_q=rng_q,
            )

        ilssc_args = None
        ilssc_stats = None
        eff_lambda_ilssc = effective_ilssc_lambda(args, epoch)
        if qc_adj is not None and eff_lambda_ilssc > 0:
            if intent_dist_memory is not None:
                intent_dist_memory.maybe_update(epoch, z_rec, node_score, rng_q)
            ilssc_args, ilssc_stats = build_ilssc_args(
                z_rec=z_rec,
                data=data,
                q_epoch=(q_epoch if intent_generator is not None else 0),
                intent_vector=intent_vector,
                intent_generator=intent_generator,
                contrastive_model=contrastive_model,
                qc_adj=qc_adj,
                node_score=node_score,
                args=args,
                rng_q=rng_q,
                intent_dist_memory=intent_dist_memory,
            )

        cand_rec_args = None
        if aux is not None:
            cand_rec_args = {
                'logits': aux.get('cand_logits'),
                'targets': aux.get('cand_targets'),
            }

        model_loss, loss_info = contrastive_model.total_loss(
            z_adv, z_rec, intent_vector, reg,
            reg_lambda=args.reg_lambda, adv_lambda=effective_adv_lambda,
            edge_fea_adv=fea_up, edge_fea_rec=fea_lo,
            suspicious_idx=(None if args.no_suspicious_kl else susp_idx),
            lambda_rec=effective_lambda_rec,
            igqc_args=igqc_args, lambda_igqc=args.lambda_igqc,
            ic_spnm_args=ic_spnm_args,
            lambda_ic_spnm=args.lambda_ic_spnm,
            ilssc_args=ilssc_args,
            lambda_ilssc=eff_lambda_ilssc,
            cand_rec_args=cand_rec_args,
            lambda_cand_bce=effective_lambda_cand_bce
        )
        model_loss = model_loss + effective_lambda_rec * l_susp
        idbr_sem_stats = dict(status='disabled')
        if args.idbr_semantic_loss and encoder.idbr_semantic_targets is not None:
            # Distill clean observed relation embeddings under exactly the
            # same fixed reference intent used to create the IDBR targets.
            # Do not use the augmented reconstruction graph or random q intent.
            semantic_zs = encoder.encode_raw_relations(
                data.x, data.edge_index_list, ones_list, encoder.idbr_semantic_intent)
            idbr_sem_loss, idbr_sem_stats = encoder.idbr_semantic_targets.loss(semantic_zs)
            idbr_sem_weight = args.idbr_semantic_weight * encoder.idbr_semantic_loss_scale
            model_loss = model_loss + idbr_sem_weight * idbr_sem_loss
            idbr_sem_stats['weight'] = idbr_sem_weight
            idbr_sem_stats['loss'] = float(idbr_sem_loss.detach())
        # Use the already computed query-conditioned graph views. Attribute
        # targets are independent of current graph predictions and ground truth.
        if args.lambda_attribute_ranking > 0:
            from query_attribute_ranking import query_attribute_ranking_loss
            ranking_scale = min(1., max(0.,
                (epoch-args.attribute_ranking_warmup)/args.attribute_ranking_ramp))
            ranking_stats = dict(status='warmup')
            if ranking_scale > 0:
                attribute_rank_loss, ranking_stats = query_attribute_ranking_loss(
                    z_adv, z_rec, data.x, q_epoch, args.attribute_ranking_budget,
                    seed=args.seed+2000003*epoch, temperature=args.attribute_ranking_temperature)
                if attribute_rank_loss is not None:
                    model_loss = model_loss + args.lambda_attribute_ranking * ranking_scale * attribute_rank_loss
                del attribute_rank_loss
            if epoch == 1 or epoch % 10 == 0:
                print(f'[attribute-ranking] epoch={epoch} weight={args.lambda_attribute_ranking*ranking_scale:.4f} '
                      f'{ranking_stats}', flush=True)

        # ICRA 关系熵正则: 最大化关系权重熵, 防止融合塌缩到单一 meta-path
        if use_multi and args.lambda_rel_entropy > 0 and alpha is not None:
            ent = -(alpha * (alpha + 1e-9).log()).sum(dim=0).mean()
            model_loss = model_loss - args.lambda_rel_entropy * ent

        model_loss.backward()
        if args.intent_training == 'attribute_geometry':
            from intent_geometry import attribute_geometry_loss
            geometry_loss, geometry_stats = attribute_geometry_loss(
                intent_generator, data.x, args.intent_geometry_batch, args.seed + 1000003*epoch)
            if geometry_loss is not None:
                (args.intent_geometry_weight * geometry_loss).backward()
            if epoch == 1 or epoch % 10 == 0:
                print(f'[intent-geometry] epoch={epoch} weight={args.intent_geometry_weight} {geometry_stats}', flush=True)
            del geometry_loss
        # Backward separately after the main graph is freed: do not retain
        # two complete training graphs simultaneously. One optimizer step.
        if args.lambda_query_consistency > 0:
            qc_scale = min(1.0, max(0.0,
                (epoch - args.query_consistency_warmup) / args.query_consistency_ramp))
            if qc_scale > 0:
                from query_consistency import query_consistency_loss
                qc_loss, qc_stats = query_consistency_loss(
                    contrastive_model, intent_generator, data.x,
                    data.edge_index_list, ones_list, q_epoch,
                    rate=args.query_consistency_drop, budget=args.query_consistency_budget,
                    temperature=args.query_consistency_temperature,
                    seed=args.seed + 1000003 * epoch, relation_index=(epoch - 1) % data.num_relations)
                qc_weight = args.lambda_query_consistency * qc_scale
                (qc_weight * qc_loss).backward()
                print(f'[query-consistency] {qc_stats} weight={qc_weight:.4f}', flush=True)
                del qc_loss
        if args.lambda_relation_recovery > 0:
            rr_scale = min(1.0, max(0.0,
                (epoch - args.recovery_warmup) / args.recovery_ramp))
            if rr_scale > 0:
                from relation_recovery import recovery_loss, add_bounded_auxiliary_gradients
                rr_loss, rr_stats = recovery_loss(
                    contrastive_model, intent_generator, data.x,
                    data.edge_index_list, ones_list, recovery_observed, q_epoch,
                    relation_index=(epoch-1) % data.num_relations,
                    budget=args.recovery_budget, seed=args.seed + 1000003*epoch)
                if rr_loss is not None:
                    rr_stats.update(add_bounded_auxiliary_gradients(
                        rr_loss, train_params,
                        weight=args.lambda_relation_recovery*rr_scale,
                        max_ratio=args.recovery_grad_ratio))
                print(f'[relation-recovery] {rr_stats}', flush=True)
                del rr_loss
        optimizer_train.step()
        if minmax_roles is not None:
            minmax_roles.restore()

        now = t()
        msg = (
            f'(T) | Epoch={epoch:03d}, loss={model_loss:.4f}, '
            f'con={loss_info["contrastive"]:.4f}, '
            f'intent={loss_info["intent"]:.4f}, '
            f'rec={loss_info["reconstruction"]:.4f}, '
            + (f'idbr_sem={idbr_sem_stats.get("loss", 0.):.4f}, '
               f'idbr_w={idbr_sem_stats.get("weight", 0.):.4f}, '
               if args.idbr_semantic_loss else '')
            + (f'cand_bce={loss_info["cand_bce"]:.4f}, '
               f'n_cand={loss_info["num_cand_edges"]}, '
               if effective_lambda_cand_bce > 0 else '')
            + (f'igqc={loss_info["igqc"]:.4f}, ' if args.lambda_igqc > 0 else '')
            + (f'ic_spnm={loss_info["ic_spnm"]:.4f}, '
               if args.lambda_ic_spnm > 0 else '')
            + (f'ic_q={ic_spnm_stats["valid_q"]}, '
               f'ic_pos={ic_spnm_stats["pos_align"]:.3f}, '
               f'ic_neg={ic_spnm_stats["neg_sim"]:.3f}, '
               f'ic_frontier={ic_spnm_stats["frontier_frac"]:.2f}, '
               f'ic_hop={ic_spnm_stats["pos_hop"]:.2f}, '
               f'ic_pos_std={ic_spnm_stats["pos_align_std"]:.3f}, '
               f'ic_uniq={ic_spnm_stats["pos_unique"]:.1f}, '
               if args.lambda_ic_spnm > 0 and ic_spnm_stats is not None else '')
            + (f'ilssc={loss_info["ilssc"]:.4f}, '
               f'il_lam={eff_lambda_ilssc:.4f}, '
               if args.lambda_ilssc > 0 else '')
            + (f'il_q={ilssc_stats["valid_q"]}, '
               f'il_seed={ilssc_stats["seed_align"]:.3f}, '
               f'il_sim={ilssc_stats["seed_sim"]:.3f}, '
               f'il_conn={ilssc_stats["seed_conn"]:.3f}, '
               f'il_dist={ilssc_stats["seed_dist"]:.3f}, '
               f'il_high={ilssc_stats["seed_high"]:.3f}, '
               f'il_conf_q={ilssc_stats["q_conf"]:.3f}, '
               f'il_conf_seed={ilssc_stats["seed_conf"]:.3f}, '
               f'il_gate_seed={ilssc_stats["seed_gate"]:.3f}, '
               f'il_uniq={ilssc_stats["seed_unique"]:.1f}, '
               f'il_neg={ilssc_stats["neg_sim"]:.3f}, '
               f'il_neg_dist={ilssc_stats["neg_dist"]:.3f}, '
               f'il_neg_high={ilssc_stats["neg_high"]:.3f}, '
               f'il_conf_neg={ilssc_stats["neg_conf"]:.3f}, '
               f'il_gate_neg={ilssc_stats["neg_gate"]:.3f}, '
               f'id_upd={ilssc_stats["id_updated"]}, '
               if args.lambda_ilssc > 0 and ilssc_stats is not None else '')
            + f'this epoch {now - prev:.4f}, total {now - start:.4f}'
        )
        # 多关系: 周期性打印 ICRA 各关系平均权重, 监控是否塌缩
        if use_multi and alpha is not None and (epoch % 10 == 0 or epoch == 1):
            with torch.no_grad():
                rel_w = alpha.mean(dim=(1, 2))
            msg += '  alpha=[' + ', '.join(
                f'{n}:{w:.3f}' for n, w in
                zip(data.relation_names, rel_w.tolist())) + ']'
        print(msg)
        if args.intent_training == 'attribute_geometry' and (epoch == 1 or epoch % 10 == 0):
            from intent_geometry import intent_geometry_diagnostics
            print(f'[intent-geometry-check] {intent_geometry_diagnostics(intent_generator,data.x)}', flush=True)
        if hasattr(intent_generator, 'diagnostics') and (epoch == 1 or epoch % 10 == 0):
            print(f'[intent-diagnostics] epoch={epoch} {intent_generator.diagnostics(data.x)}', flush=True)
        if args.evidence_feedback:
            print(f'[feedback] {encoder.feedback.last_stats}', flush=True)
        if args.idbr_fusion and (epoch == 1 or epoch % 10 == 0):
            idbr_status = ('disabled_zero_strength' if args.idbr_strength == 0 else
                           'warmup' if encoder.intent_distribution is None else 'inactive')
            print('[idbr-fusion]', encoder.distribution_stats or
                  dict(status=idbr_status, scale=encoder.distribution_scale), flush=True)
        if args.semantic_mode != 'off' and (epoch == 1 or epoch % 10 == 0):
            print('[semantic-aggregation]', encoder.semantic_aggregation.stats
                if encoder.semantic_aggregation is not None and encoder.semantic_scale > 0
                else dict(status='zero_strength' if args.semantic_strength == 0 else 'warmup'), flush=True)
        prev = now

        # 显式释放 Phase 2 张量, 避免累积到下一 epoch (日志打印完毕后再释放)
        del z_adv, z_rec, reg, fea_up, fea_lo, model_loss
        try:
            del aux, susp_idx, node_score, divergence, l_susp
        except NameError:
            pass
        if 'igqc_args' in locals():
            del igqc_args
        if 'ic_spnm_args' in locals():
            del ic_spnm_args
        if 'ilssc_args' in locals():
            del ilssc_args
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if (args.idbr_fusion or args.semantic_mode != 'off') and epoch == args.idbr_warmup and encoder.intent_distribution is None:
            if args.deterministic_graph:
                from idbr_distribution import parameter_identity
                print('[repeatability-warmup]', parameter_identity(encoder, intent_generator, suspicious_identifier, adv_model), flush=True)
            from idbr_distribution import build_cache
            cache_start = t()
            print('[idbr-cache] building fixed reference distributions...', flush=True)
            encoder.intent_distribution = build_cache(encoder, intent_generator, data.x,
                data.edge_index_list, ones_list, data.relation_names, args.idbr_clusters,
                args.idbr_pca_dim, args.seed + 314159, epoch)
            print('[idbr-cache]', encoder.intent_distribution.diagnostics(), flush=True)
            if args.semantic_mode != 'off':
                from intent_semantic_aggregation import IntentSemanticAggregation
                encoder.semantic_aggregation = IntentSemanticAggregation(encoder.intent_distribution,
                    data.edge_index_list, args.semantic_mode, args.semantic_rho)
                print('[semantic-cache]', encoder.semantic_aggregation.diagnostics(), flush=True)
            print(f'[idbr-cache] build_seconds={t()-cache_start:.2f}', flush=True)
        if args.idbr_semantic_loss and epoch == args.idbr_warmup and getattr(encoder, 'idbr_semantic_targets', None) is None:
            from idbr_semantic_loss import RelationSemanticTargets
            sem_start=t()
            encoder.idbr_semantic_intent=intent_generator(data.x.mean(0)).detach()
            encoder.idbr_semantic_targets=RelationSemanticTargets.build_from_encoder(
                encoder,intent_generator,data.x,data.edge_index_list,ones_list,data.relation_names,
                clusters=args.idbr_clusters,pca_dim=args.idbr_pca_dim,
                anchors=args.idbr_semantic_pairs,candidates=args.idbr_semantic_candidates,
                temperature=args.idbr_semantic_temperature,seed=args.seed+271828,
                reference_intent=encoder.idbr_semantic_intent)
            print('[idbr-semantic-targets]',encoder.idbr_semantic_targets.metadata,
                  'build_seconds=%.2f'%(t()-sem_start),flush=True)
        if args.idbr_semantic_loss and (epoch == 1 or epoch % 10 == 0):
            print('[idbr-semantic-loss]',idbr_sem_stats,flush=True)

        # 每轮保存最新检查点(覆盖旧的), 供中断后 --resume 续训
        if args.ckpt_interval > 0 and epoch % args.ckpt_interval == 0:
            _save_ckpt(ckpt_path, epoch, now - start)

    if not args.eval_only and epoch >= start_epoch:
        _save_ckpt(ckpt_path, epoch, t() - start)
        print(f'[ckpt] final checkpoint saved -> {ckpt_path}')

    train_time = t() - start            # 训练总耗时
    if args.intent_training == 'attribute_geometry':
        from intent_geometry import intent_geometry_diagnostics
        print(f'[intent-geometry-final] {intent_geometry_diagnostics(intent_generator,data.x)}', flush=True)
    if hasattr(intent_generator, 'diagnostics'):
        print(f'[intent-final] {intent_generator.diagnostics(data.x)}', flush=True)
    eval_start = t()                    # 评估(测试)起点
    if args.rank_adapter:
        from ranking_feedback import run_ranking_stage, source_config as ranking_source_config
        source_config = ranking_source_config(ckpt_path)
        for key in ('dataset','meta_path','sparsify_topk','relation_fusion'):
            if source_config.get(key) != getattr(args,key):
                raise ValueError(f'Ranking source configuration mismatch: {key}')
        if osp.abspath(source_config.get('perturbed_data') or '') != osp.abspath(args.perturbed_data or ''):
            raise ValueError('Ranking source observed dataset differs')
        stage_start = t()
        run_ranking_stage(contrastive_model,intent_generator,data.x,data.edge_index_list,
            ones_list,ckpt_path,args.query_file,args.rank_adapter_path,
            steps=args.rank_adapter_steps,seed=args.seed,train_count=args.rank_train_queries,
            val_count=args.rank_val_queries,load_only=args.rank_adapter_load)
        encoder.set_feedback_query(None)
        print(f'[rank-adapter timing] stage={t()-stage_start:.2f}s (included in evaluation wall time)')

    # ========== 评估 (节点分类台架) ==========
    if args.idbr_fusion:
        encoder.set_distribution_query(None)
    if args.evidence_feedback:
        encoder.set_feedback_query(None)  # Classification has no query condition.
    # 节点分类用 "平均意图" 编码一次 (非查询驱动任务)
    contrastive_model.eval()
    suspicious_identifier.eval()
    if intent_generator is not None:
        intent_generator.eval()
    with torch.no_grad():
        if intent_generator is not None:
            avg_intent = intent_generator(data.x.mean(dim=0))
        else:
            avg_intent = intent_vector
        if use_multi:
            emb = contrastive_model(data.x, data.edge_index_list, ones_list,
                                    avg_intent)
        else:
            emb = contrastive_model(data.x, data.edge_index, ones, avg_intent)
        susp_idx_eval, node_score = suspicious_identifier(
            emb, data.edge_index, avg_intent, node_time=extract_node_time(data)
        )
    node_boost_eval = None if args.no_suspicious_boost else node_score
    node_prior_eval = node_boost_eval
    susp_idx_eval_np = susp_idx_eval.detach().cpu().numpy() if susp_idx_eval is not None else None

    # ========== Actor-Critic 对抗图生成器 (§7.2 Step4, 自监督) ==========
    # 主编码器收敛后单独训练, 用冻结的 emb; 不动上面的 Min-Max 主循环。
    builder = None
    if args.use_actor_critic:
        # AC 训练与评测用同一张图(全量合并 meta-path), 避免 train/eval 图不一致
        ac_adj = _build_adj_list(_cs_edge_index(data), data.x.size(0))
        builder = ActorCriticCommunityBuilder(
            emb.size(1), avg_intent.size(0), max_size=args.ac_max_size
        ).to(device)
        print(f'[AC] 训练 Actor-Critic 对抗图生成器 ({args.ac_epochs} 轮)...')
        train_actor_critic(
            builder, emb.detach(), ac_adj, avg_intent.detach(),
            node_boost=node_boost_eval, epochs=args.ac_epochs, lr=args.ac_lr,
            seed=args.seed
        )

    if args.skip_classification:
        formatted_result = '[classification] skipped by request; no classification metrics computed'
    else:
        micro_f1_mean, micro_f1_std, macro_f1_mean, macro_f1_std, acc_mean, acc_std = \
            label_classification(emb, data, args.dataset, ratio=0.1)
        formatted_result = (
            f"micro_f1: {micro_f1_mean:.2f}±{micro_f1_std:.2f}, "
            f"macro_f1: {macro_f1_mean:.2f}±{macro_f1_std:.2f}, "
            f"acc: {acc_mean:.2f}±{acc_std:.2f}"
        )
    print(formatted_result)

    # ========== 评估 (社区搜索指标) ==========
    # 构建/加载固定查询节点 (对齐 CLUHCS 40 查询协议)
    qf = args.query_file
    if qf is None:
        qf = osp.join(log_dir, f"queries_{args.dataset}_{args.cs_num_queries}.txt")
    fixed_queries = build_fixed_queries(
        data, num_queries=args.cs_num_queries, seed=args.seed, query_file=qf
    )

    cs_eval_edge_index = _cs_edge_index(data)
    if args.eval_perturb_mode != 'none' and args.eval_perturb_rate > 0:
        cs_eval_edge_index = perturb_edge_index(
            cs_eval_edge_index, data.num_nodes,
            mode=args.eval_perturb_mode,
            rate=args.eval_perturb_rate,
            seed=args.eval_perturb_seed
        )
        data.cs_edge_index = cs_eval_edge_index
        print(f"[eval-perturb] mode={args.eval_perturb_mode} "
              f"rate={args.eval_perturb_rate} seed={args.eval_perturb_seed} "
              f"edges={cs_eval_edge_index.size(1)}")

    if intent_generator is not None and args.encoder == 'hii':
        print(f'[search-boost] mode={args.suspicious_boost_mode} '
              f'factor={args.suspicious_boost} disabled={args.no_suspicious_boost}')
        contrastive_model.eval()
        intent_generator.eval()
        # 多关系: 编码器吃 edge_index_list + ones_list; 单图扰动评估时吃扰动后的合并图
        if use_multi:
            ew_arg = ones_list
            ei_arg = data.edge_index_list
        elif args.eval_perturb_mode != 'none' and args.eval_perturb_rate > 0:
            ew_arg = torch.ones(cs_eval_edge_index.size(1), device=device)
            ei_arg = cs_eval_edge_index
        else:
            ew_arg = ones
            ei_arg = None
        cs_results = community_search_dynamic(
            contrastive_model, intent_generator, data, ew_arg,
            topk=cs_topk,
            num_queries=args.cs_num_queries, seed=args.seed,
            node_boost=node_boost_eval, boost_factor=args.suspicious_boost,
            suspicious_boost_mode=args.suspicious_boost_mode,
            queries=fixed_queries, edge_index=ei_arg,
            intent_proj_fn=contrastive_model.intent_proj,
            intent_rerank_alpha=args.intent_rerank_alpha,
            mask_info=mask_info
        )
        refine_config = None
        if args.search_refine or args.search_prototype:
            refine_output = args.search_refine_output or (run_log_path + '.refinement.json')
            os.makedirs(osp.dirname(refine_output) or '.', exist_ok=True)
            refine_config = dict(weight=args.search_refine_weight, swaps=args.search_refine_swaps,
                                 pool=args.search_refine_pool, min_gain=args.search_refine_min_gain,
                                 output=refine_output, checkpoint=osp.abspath(ckpt_path),
                                 query_file=qf, dataset=args.dataset, source=args.perturbed_data,
                                 include_query=args.include_query_in_pred, seed=args.seed,
                                 sparsify_topk=args.sparsify_topk)
            refine_config.update(mode='prototype' if args.search_prototype else 'swap',
                                 prototype_seeds=args.prototype_seeds, prototype_weight=args.prototype_weight)
        cs_greedy = community_search_greedy_dynamic(
            contrastive_model, intent_generator, data, ew_arg,
            w_list=cs_w_list,
            search_refine=refine_config,
            consistent_pruning=args.consistent_pruning,
            predictions_output=(run_log_path + '.communities.json'
                if args.intent_experiment or args.intent_variant != 'mlp' else None),
            num_queries=args.cs_num_queries, seed=args.seed,
            compute_structure=args.compute_structure_metrics,
            node_boost=node_boost_eval, boost_factor=args.suspicious_boost,
            suspicious_boost_mode=args.suspicious_boost_mode,
            queries=fixed_queries, edge_index=ei_arg,
            intent_proj_fn=contrastive_model.intent_proj,
            intent_rerank_alpha=args.intent_rerank_alpha,
            node_prior=node_prior_eval,
            anomaly_alpha=args.greedy_anomaly_alpha,
            greedy_patience=args.greedy_patience,
            greedy_min_gain_tol=args.greedy_min_gain_tol,
            greedy_size_penalty=args.greedy_size_penalty,
            balance_alpha=args.greedy_balance_alpha,
            greedy_max_size=args.greedy_max_size,
            greedy_adaptive_cap_alpha=args.greedy_adaptive_cap_alpha,
            greedy_adaptive_cap_floor=args.greedy_adaptive_cap_floor,
            greedy_trace_cap_ratio=args.greedy_trace_cap_ratio,
            frontier_batch_size=args.frontier_batch_size,
            include_query_in_pred=args.include_query_in_pred,
            greedy_connectivity_boost=args.greedy_connectivity_boost,
            greedy_select_mode=args.greedy_select_mode,
            trace_early_stop_w=trace_early_stop_w,
            greedy_init_seed_size=args.greedy_init_seed_size,
            greedy_init_seed_hops=args.greedy_init_seed_hops,
            greedy_init_seed_conn_beta=args.greedy_init_seed_conn_beta,
            greedy_init_seed_min_sim=args.greedy_init_seed_min_sim,
            hse_high_order_beta=args.greedy_high_order_beta,
            hse_comm_cohesion_beta=args.greedy_comm_cohesion_beta,
            hse_boundary_gamma=args.greedy_boundary_gamma,
            hse_pool_size=args.greedy_hse_pool_size,
            hse_comm_direct_beta=args.greedy_comm_direct_beta,
            hse_normalize=args.greedy_hse_normalize,
            hse_density=args.greedy_hse_density,
            recall_expand_size=args.greedy_recall_expand_size,
            recall_expand_min_sim_delta=args.greedy_recall_min_sim_delta,
            suspicious_idx=susp_idx_eval_np,
            acs_seed_topk=args.acs_seed_topk,
            acs_rec_radius=args.acs_rec_radius,
            acs_anomaly_boost=args.acs_anomaly_boost,
            mask_info=mask_info,
        )
    else:
        cs_results = community_search(emb, data, topk=cs_topk,
                                      node_boost=node_boost_eval,
                                      boost_factor=args.suspicious_boost,
                                      queries=fixed_queries)
        cs_greedy = community_search_greedy(emb, data,
                                            w_list=cs_w_list,
                                            seed=args.seed,
                                            compute_structure=args.compute_structure_metrics,
                                            node_boost=node_boost_eval,
                                            boost_factor=args.suspicious_boost,
                                            queries=fixed_queries,
                                            greedy_patience=args.greedy_patience,
                                            greedy_min_gain_tol=args.greedy_min_gain_tol,
                                            greedy_size_penalty=args.greedy_size_penalty,
                                            balance_alpha=args.greedy_balance_alpha,
                                            greedy_max_size=args.greedy_max_size,
                                            greedy_adaptive_cap_alpha=args.greedy_adaptive_cap_alpha,
                                            greedy_adaptive_cap_floor=args.greedy_adaptive_cap_floor,
                                            greedy_trace_cap_ratio=args.greedy_trace_cap_ratio,
                                            frontier_batch_size=args.frontier_batch_size,
                                            include_query_in_pred=args.include_query_in_pred,
                                            greedy_connectivity_boost=args.greedy_connectivity_boost,
                                            greedy_select_mode=args.greedy_select_mode,
                                            trace_early_stop_w=trace_early_stop_w,
                                            greedy_init_seed_size=args.greedy_init_seed_size,
                                            greedy_init_seed_hops=args.greedy_init_seed_hops,
                                            greedy_init_seed_conn_beta=args.greedy_init_seed_conn_beta,
                                            greedy_init_seed_min_sim=args.greedy_init_seed_min_sim,
                                            hse_high_order_beta=args.greedy_high_order_beta,
                                            hse_comm_cohesion_beta=args.greedy_comm_cohesion_beta,
                                            hse_boundary_gamma=args.greedy_boundary_gamma,
                                            hse_pool_size=args.greedy_hse_pool_size,
                                            hse_comm_direct_beta=args.greedy_comm_direct_beta,
                                            hse_normalize=args.greedy_hse_normalize,
                                            hse_density=args.greedy_hse_density,
                                            node_prior=node_prior_eval,
                                            anomaly_alpha=args.greedy_anomaly_alpha,
                                            recall_expand_size=args.greedy_recall_expand_size,
                                            recall_expand_min_sim_delta=args.greedy_recall_min_sim_delta,
                                            suspicious_idx=susp_idx_eval_np,
                                            acs_seed_topk=args.acs_seed_topk,
                                            acs_rec_radius=args.acs_rec_radius,
                                            acs_anomaly_boost=args.acs_anomaly_boost,
                                            mask_info=mask_info)

    # Actor-Critic 社区搜索评测 (启用时)
    cs_rl = None
    if args.use_actor_critic and builder is not None:
        sweep_sizes = None
        if args.ac_size_sweep:
            sweep_sizes = [int(s) for s in args.ac_size_sweep.split(',')]
        cs_rl = community_search_rl(
            builder, emb, data, fixed_queries,
            node_boost=node_boost_eval, intent=avg_intent, max_sizes=sweep_sizes,
            oracle_size=True
        )

    eval_time = t() - eval_start        # 评估(测试)总耗时
    total_time = t() - program_start    # 总运行时间

    timing_result = (
        f"[timing] 训练时间={train_time:.2f}s, "
        f"测试时间={eval_time:.2f}s, "
        f"总运行时间={total_time:.2f}s "
        f"(每轮均值={train_time / max(1, args.num_epochs):.3f}s)"
    )
    print(timing_result)

    with open(log_file, 'a') as f:
        f.write('epoch: ' + str(epoch) + '\n')
        f.write(formatted_result + '\n')
        for k, metrics in cs_results.items():
            f.write(f"  CS@{k}: P={metrics['precision']:.2f} "
                    f"R={metrics['recall']:.2f} "
                    f"F1={metrics['f1']:.2f} "
                    f"Jaccard={metrics['jaccard']:.2f}")
            # 输出遮蔽恢复指标
            if mask_info is not None:
                f.write(format_mask_metrics(metrics, mask_info))
            f.write('\n')
        for w, metrics in cs_greedy.items():
            line = (f"  CS-greedy@w={w}: P={metrics['precision']:.2f} "
                    f"R={metrics['recall']:.2f} "
                    f"F1={metrics['f1']:.2f} "
                    f"Jaccard={metrics['jaccard']:.2f} "
                    f"size={metrics['avg_size']:.1f}")
            if mask_info is not None:
                line += format_mask_metrics(metrics, mask_info)
            if metrics.get('density', 0) > 0:
                line += (f" den={metrics['density']:.3f}"
                         f" cond={metrics['conductance']:.3f}"
                         f" diam={metrics['diameter']:.2f}")
            f.write(line + '\n')
        if cs_rl is not None:
            oracle_m = cs_rl.pop('oracle', None)          # oracle-size 对照线
            if 'precision' in cs_rl:                     # 单 size: 扁平 dict
                f.write(f"  CS-rl: P={cs_rl['precision']:.2f} "
                        f"R={cs_rl['recall']:.2f} "
                        f"F1={cs_rl['f1']:.2f} "
                        f"Jaccard={cs_rl['jaccard']:.2f} "
                        f"size={cs_rl['avg_size']:.1f}\n")
            else:                                         # 扫描: {size: dict}
                for ms in sorted(cs_rl):
                    m = cs_rl[ms]
                    f.write(f"  CS-rl@max_size={ms}: P={m['precision']:.2f} "
                            f"R={m['recall']:.2f} "
                            f"F1={m['f1']:.2f} "
                            f"Jaccard={m['jaccard']:.2f} "
                            f"size={m['avg_size']:.1f}\n")
            if oracle_m is not None:
                f.write(f"  CS-rl@oracle-size: P={oracle_m['precision']:.2f} "
                        f"R={oracle_m['recall']:.2f} "
                        f"F1={oracle_m['f1']:.2f} "
                        f"Jaccard={oracle_m['jaccard']:.2f} "
                        f"size={oracle_m['avg_size']:.1f}\n")
        f.write(timing_result + '\n')
    print('-----------------')
