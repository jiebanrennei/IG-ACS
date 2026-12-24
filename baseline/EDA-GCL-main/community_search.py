"""
基于 EDA-GCL 嵌入的社区搜索
使用相似度扩展算法
"""

import torch
import numpy as np
import os
import json
from torch_geometric.data import Data
from sklearn.metrics import precision_score, recall_score, f1_score, jaccard_score
import argparse

# 导入遮蔽恢复指标
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from eval_masking import (
    adversarial_recovery_rate,
    masking_detection_rate,
    adversarial_community_score,
    intent_alignment
)


def load_data(dataset_name, perturbed_data=None):
    """加载数据集（支持遮蔽数据）"""
    if perturbed_data is not None:
        # 加载遮蔽数据
        import scipy.sparse as sp

        print(f"加载遮蔽数据: {perturbed_data}")

        # 加载特征（根据数据集选择不同的特征文件）
        if dataset_name == 'DBLP':
            feat_file = os.path.join(perturbed_data, 'a_feat.npz')
        elif dataset_name == 'IMDB':
            feat_file = os.path.join(perturbed_data, 'm_feat.npz')
        else:  # ACM
            feat_file = os.path.join(perturbed_data, 'p_feat.npz')

        feat_sp = sp.load_npz(feat_file)
        x = torch.from_numpy(feat_sp.toarray()).float()

        # 加载标签
        labels_file = os.path.join(perturbed_data, 'labels.npy')
        y = torch.from_numpy(np.load(labels_file)).long()

        # 加载边（根据数据集选择所有 meta-path 并合并）
        if dataset_name == 'DBLP':
            adj_files = ['apa.npz', 'apcpa.npz', 'aptpa.npz']
        elif dataset_name == 'IMDB':
            adj_files = ['mam.npz', 'mdm.npz']
        else:  # ACM
            adj_files = ['pap.npz', 'psp.npz']

        # 合并所有 meta-path 邻接矩阵
        adj = None
        for adj_file in adj_files:
            full_path = os.path.join(perturbed_data, adj_file)
            if os.path.exists(full_path):
                m = (sp.load_npz(full_path) > 0).astype(np.uint8)
                adj = m if adj is None else adj.maximum(m)
                print(f"  Loaded meta-path: {adj_file}")
            else:
                print(f"  Warning: Meta-path {adj_file} not found, skipping")

        if adj is None:
            # 如果所有 meta-path 都不存在，使用 meta_adj.npz
            adj_file = os.path.join(perturbed_data, 'meta_adj.npz')
            print(f"  Warning: Using meta_adj.npz as fallback")
            adj = (sp.load_npz(adj_file) > 0).astype(np.uint8)

        # 确保对称
        adj = adj.maximum(adj.T)
        edge_index = torch.from_numpy(np.array(adj.nonzero())).long()

        # 加载遮蔽信息
        edges_deleted_file = os.path.join(perturbed_data, 'edges_deleted.npy')
        edges_added_file = os.path.join(perturbed_data, 'edges_added.npy')

        edges_deleted = []
        edges_added = []

        if os.path.exists(edges_deleted_file):
            edges_deleted = np.load(edges_deleted_file).tolist()
            print(f"  被删除的边: {len(edges_deleted)}")

        if os.path.exists(edges_added_file):
            edges_added = np.load(edges_added_file).tolist()
            print(f"  被添加的边: {len(edges_added)}")

        data = Data(x=x, edge_index=edge_index, y=y)
        data.edges_deleted = edges_deleted
        data.edges_added = edges_added

        # 加载扰动信息
        info_file = os.path.join(perturbed_data, 'pert_info.json')
        if os.path.exists(info_file):
            with open(info_file, 'r') as f:
                pert_info = json.load(f)
            data.S_plus = pert_info.get('S_plus', [])

        return data
    else:
        # 加载原始数据集
        data_path = f'./dataset/{dataset_name.lower()}/{dataset_name.lower()}_pyg.pt'
        data = torch.load(data_path)
        data.edges_deleted = []
        data.edges_added = []
        return data


def load_embeddings(dataset_name):
    """加载嵌入"""
    emb_path = f'./embeddings/{dataset_name}_emb.pt'
    embeddings = torch.load(emb_path)
    return embeddings


def generate_queries(data, num_queries=150, seed=42):
    """生成查询节点和真实社区"""
    np.random.seed(seed)

    # 只从有标签的节点中选择
    valid_mask = data.y >= 0
    valid_indices = torch.where(valid_mask)[0]

    # 按类别分组
    labels = data.y[valid_indices].numpy()
    unique_labels = np.unique(labels)

    queries = []
    ground_truths = []

    for _ in range(num_queries):
        # 随机选择一个类别
        label = np.random.choice(unique_labels)
        # 从该类别中随机选择一个查询节点
        candidates = valid_indices[labels == label]
        query_node = np.random.choice(candidates).item()

        # 真实社区是该类别的所有节点
        community = valid_indices[labels == label].numpy().tolist()

        queries.append([query_node])
        ground_truths.append(community)

    return queries, ground_truths


def community_search(query_nodes, embeddings, data, topk_ratio=0.1):
    """
    基于嵌入相似度的社区搜索

    Args:
        query_nodes: 查询节点列表
        embeddings: 节点嵌入 [num_nodes, dim]
        data: 图数据
        topk_ratio: 返回前 topk_ratio * num_nodes 个节点

    Returns:
        predicted_community: 预测的社区节点列表
    """
    num_nodes = embeddings.shape[0]
    topk = int(num_nodes * topk_ratio)

    # 计算查询节点的平均嵌入
    query_embs = embeddings[query_nodes]
    query_center = query_embs.mean(dim=0, keepdim=True)

    # 计算所有节点与查询中心的相似度
    similarities = torch.cosine_similarity(embeddings, query_center)

    # 选择相似度最高的 topk 个节点
    _, top_indices = torch.topk(similarities, topk)

    return top_indices.numpy().tolist()


def evaluate(pred_community, true_community, num_nodes, data=None, query_node=None):
    """评估社区搜索指标（包括遮蔽恢复指标）"""
    # 转换为二值向量
    y_true = np.zeros(num_nodes, dtype=int)
    y_pred = np.zeros(num_nodes, dtype=int)

    y_true[true_community] = 1
    y_pred[pred_community] = 1

    # 计算基础指标
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    # Jaccard
    intersection = np.sum((y_true == 1) & (y_pred == 1))
    union = np.sum((y_true == 1) | (y_pred == 1))
    jaccard = intersection / union if union > 0 else 0

    # 遮蔽恢复指标
    arr = 0.0
    mdr = 0.0
    acs = 0.0

    if data is not None and hasattr(data, 'edges_deleted') and len(data.edges_deleted) > 0:
        # 计算被遮蔽的节点
        masked_nodes = set()
        for u, v in data.edges_deleted:
            masked_nodes.add(int(u))
            masked_nodes.add(int(v))

        # ARR: 对抗恢复率
        pred_set = set(pred_community)
        true_set = set(true_community)
        arr = adversarial_recovery_rate(pred_set, true_set, masked_nodes)

        # MDR: 遮蔽检测率（基于社区预测推断边检测）
        # 启发式规则：如果两个节点都被预测为社区成员，但原始图中没有边，
        # 则推断这条边可能被删除了
        pred_edges_detected = set()

        # 获取原始图的边（遮蔽后的）
        original_edges = set()
        edge_index = data.edge_index.numpy()
        for i in range(edge_index.shape[1]):
            u, v = int(edge_index[0, i]), int(edge_index[1, i])
            if u < v:  # 只看上三角
                original_edges.add((u, v))

        # 检查被删除的边中，哪些可以通过社区预测推断出来
        for u, v in data.edges_deleted:
            u, v = int(u), int(v)
            # 如果两个节点都被预测为社区成员，我们"发现"了这条边
            if u in pred_set and v in pred_set:
                pred_edges_detected.add((u, v))

        # 计算 MDR
        if len(data.edges_deleted) > 0:
            mdr = len(pred_edges_detected) / len(data.edges_deleted)

        # ACS: 对抗社区得分
        # 假设意图对齐度为0（EDA-GCL没有意图向量）
        intent_align = 0.0
        acs = adversarial_community_score(f1, arr, intent_align)

    return precision, recall, f1, jaccard, arr, mdr, acs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='IMDB', choices=['ACM', 'DBLP', 'IMDB'])
    parser.add_argument('--topk_ratio', type=float, default=0.1, help='返回节点比例')
    parser.add_argument('--num_queries', type=int, default=150, help='查询数量')
    parser.add_argument('--perturbed_data', type=str, default=None,
                        help='Path to perturbed data directory (e.g., ../../data/ACM_masked/marginal)')
    args = parser.parse_args()

    print(f"\n{'='*60}")
    print(f"数据集: {args.dataset}")
    if args.perturbed_data:
        print(f"遮蔽数据: {args.perturbed_data}")
    print(f"{'='*60}\n")

    # 加载数据
    print("[1/4] 加载数据...")
    data = load_data(args.dataset, args.perturbed_data)
    print(f"  节点数: {data.num_nodes}")
    print(f"  边数: {data.num_edges}")

    # 加载嵌入
    print("[2/4] 加载嵌入...")
    embeddings = load_embeddings(args.dataset)
    print(f"  嵌入形状: {embeddings.shape}")

    # 生成查询
    print("[3/4] 生成查询...")
    queries, ground_truths = generate_queries(data, args.num_queries)
    print(f"  查询数: {len(queries)}")

    # 社区搜索和评估
    print("[4/4] 社区搜索和评估...")
    precisions = []
    recalls = []
    f1s = []
    jaccards = []
    arrs = []
    mdrs = []
    acss = []

    for i, (query, gt) in enumerate(zip(queries, ground_truths)):
        pred = community_search(query, embeddings, data, args.topk_ratio)
        p, r, f1, jac, arr, mdr, acs = evaluate(pred, gt, data.num_nodes, data, query[0])

        precisions.append(p)
        recalls.append(r)
        f1s.append(f1)
        jaccards.append(jac)
        arrs.append(arr)
        mdrs.append(mdr)
        acss.append(acs)

        if (i + 1) % 30 == 0:
            print(f"  已处理 {i+1}/{len(queries)} 个查询")

    # 输出结果
    print(f"\n{'='*60}")
    print("社区搜索结果:")
    print(f"{'='*60}")
    print(f"Precision: {np.mean(precisions):.4f} ± {np.std(precisions):.4f}")
    print(f"Recall:    {np.mean(recalls):.4f} ± {np.std(recalls):.4f}")
    print(f"F1:        {np.mean(f1s):.4f} ± {np.std(f1s):.4f}")
    print(f"Jaccard:   {np.mean(jaccards):.4f} ± {np.std(jaccards):.4f}")

    if args.perturbed_data:
        print(f"\n遮蔽恢复指标:")
        print(f"ARR (对抗恢复率):  {np.mean(arrs):.4f} ± {np.std(arrs):.4f}")
        print(f"MDR (遮蔽检测率):  {np.mean(mdrs):.4f} ± {np.std(mdrs):.4f}")
        print(f"ACS (对抗社区得分): {np.mean(acss):.4f} ± {np.std(acss):.4f}")

    print(f"{'='*60}\n")

    # 保存结果
    result_file = f'./results/{args.dataset}_community_search.txt'
    os.makedirs('./results', exist_ok=True)
    with open(result_file, 'w') as f:
        f.write(f"Dataset: {args.dataset}\n")
        f.write(f"Top-k ratio: {args.topk_ratio}\n")
        f.write(f"Num queries: {args.num_queries}\n")
        if args.perturbed_data:
            f.write(f"Perturbed data: {args.perturbed_data}\n")
        f.write(f"\n")
        f.write(f"Precision: {np.mean(precisions):.4f} ± {np.std(precisions):.4f}\n")
        f.write(f"Recall:    {np.mean(recalls):.4f} ± {np.std(recalls):.4f}\n")
        f.write(f"F1:        {np.mean(f1s):.4f} ± {np.std(f1s):.4f}\n")
        f.write(f"Jaccard:   {np.mean(jaccards):.4f} ± {np.std(jaccards):.4f}\n")
        if args.perturbed_data:
            f.write(f"\n遮蔽恢复指标:\n")
            f.write(f"ARR: {np.mean(arrs):.4f} ± {np.std(arrs):.4f}\n")
            f.write(f"MDR: {np.mean(mdrs):.4f} ± {np.std(mdrs):.4f}\n")
            f.write(f"ACS: {np.mean(acss):.4f} ± {np.std(acss):.4f}\n")
    print(f"结果已保存到: {result_file}\n")


if __name__ == '__main__':
    main()
