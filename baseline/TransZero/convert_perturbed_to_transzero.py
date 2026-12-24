"""
将 IG-ACS 的遮蔽数据集转换为 TransZero 格式
支持: ACM, DBLP, IMDB_NEW 的各种遮蔽方法 (random, degree, dice, marginal)
"""

import os
import hashlib
import json
import shutil
import torch
import numpy as np
import scipy.sparse as sp
from pathlib import Path

# 数据集配置
CS_DATASETS = {
    'ACM': {
        'dir': 'acm',
        'feat': 'p_feat.npz',
        'feature_norm': 'row_sum',
        'meta_paths': ['pap.npz', 'psp.npz'],
    },
    'DBLP': {
        'dir': 'dblp',
        'feat': 'a_feat.npz',
        'feature_norm': 'row_sum',
        'meta_paths': ['apa.npz', 'apcpa.npz', 'aptpa.npz'],
    },
    'IMDB': {
        'dir': 'imdb_new',
        'feat': 'm_feat.npz',
        'feature_norm': 'l2',
        'meta_paths': ['mam.npz', 'mdm.npz'],
    },
}


def _normalize_cs_features(x, mode):
    """归一化特征"""
    if mode == 'row_sum':
        denom = x.sum(dim=1, keepdim=True).clamp_min(1e-12)
    elif mode == 'l2':
        denom = x.norm(p=2, dim=1, keepdim=True).clamp_min(1e-12)
    else:
        raise ValueError(f"Unknown normalization: {mode}")
    return x / denom


def _binarize_symmetric(adj_sp):
    """二值化 + 对称化 + 去自环"""
    a = (adj_sp > 0).astype(np.uint8).tocsr()
    a = a.maximum(a.T).tocsr()
    a.setdiag(0)
    a.eliminate_zeros()
    return a


def convert_perturbed_to_transzero_format(dataset_name, perturbed_data, output_dir, sparsify_topk=0,
                                         num_queries=150, query_seed=42, feature_norm='none'):
    """
    转换遮蔽数据集到 TransZero 格式

    Args:
        dataset_name: 数据集名称 (ACM, DBLP, IMDB_NEW)
        perturbed_data: 遮蔽数据目录
        output_dir: 输出目录
        sparsify_topk: 0 表示不额外删边；遮蔽对比实验只允许 0
    """
    print(f"\n{'='*60}")
    print(f"转换 {dataset_name} 遮蔽数据集到 TransZero 格式")
    print(f"遮蔽数据: {perturbed_data}")
    print(f"{'='*60}\n")

    dataset_name = 'IMDB' if dataset_name == 'IMDB_NEW' else dataset_name
    if sparsify_topk not in (None, 0):
        raise ValueError('遮蔽实验不应额外删边，请使用 --sparsify_topk 0')
    sparsify_topk = None
    if num_queries < 1:
        raise ValueError('num_queries must be positive')
    if dataset_name not in CS_DATASETS:
        raise ValueError(f"Unknown dataset: {dataset_name}. Available: {list(CS_DATASETS.keys())}")

    cfg = CS_DATASETS[dataset_name]

    # 1. 加载特征
    print(f"[1/4] 加载特征...")
    feat_path = os.path.join(perturbed_data, cfg['feat'])
    if not os.path.exists(feat_path):
        raise FileNotFoundError(f'缺少节点特征，不能用邻接矩阵代替: {feat_path}')
    feat_sp = sp.load_npz(feat_path)
    x = torch.from_numpy(feat_sp.toarray()).float()
    if feature_norm == 'legacy':
        x = _normalize_cs_features(x, cfg['feature_norm'])
    elif feature_norm != 'none':
        raise ValueError(f'Unknown feature_norm: {feature_norm}')
    if not torch.isfinite(x).all():
        raise ValueError('Features contain NaN or infinity')
    print(f"  特征形状: {x.shape}")

    # 2. 加载标签
    print(f"[2/4] 加载标签...")
    labels_path = os.path.join(perturbed_data, 'labels.npy')
    labels = np.load(labels_path)
    if labels.ndim != 1 or len(labels) != x.shape[0]:
        raise ValueError('标签必须是一维，并且与特征节点数一致')
    # ACM 的标签以 float64 保存（0.0/1.0/2.0），允许无损转换，拒绝小数与非有限值。
    if not (np.issubdtype(labels.dtype, np.integer) or
            np.issubdtype(labels.dtype, np.floating)):
        raise ValueError('标签必须是数值类型')
    if not np.isfinite(labels).all() or not np.equal(labels, np.floor(labels)).all():
        raise ValueError('标签必须是有限的整数值，不能包含小数、NaN 或无穷大')
    if np.any(labels < -(2 ** 63)) or np.any(labels >= 2 ** 63):
        raise ValueError('标签超出 int64 范围')
    labels = labels.astype(np.int64)
    if not np.any(labels >= 0):
        raise ValueError('标签至少需要包含一个有效类别')
    y = torch.from_numpy(labels.astype(np.int64))
    print(f"  节点数: {len(labels)}")
    print(f"  类别数: {len(np.unique(labels))}")

    # 3. 合并所有 meta-path（应用 top-k 稀疏化）
    print(f"[3/4] 合并 meta-paths: {cfg['meta_paths']}...")
    adj = None
    for mp in cfg['meta_paths']:
        mp_path = os.path.join(perturbed_data, mp)
        if not os.path.exists(mp_path):
            raise FileNotFoundError(f'缺少关系文件，停止以避免悄悄改变实验图: {mp_path}')

        print(f"  加载 {mp}...")
        m_raw = sp.load_npz(mp_path)
        if m_raw.shape != (len(labels), len(labels)):
            raise ValueError(f'关系矩阵与标签节点数不一致: {mp_path}')
        n = m_raw.shape[0]
        nnz = m_raw.nnz
        avg_deg = nnz / max(n, 1)

        # 如果平均度数超过 sparsify_topk，做 top-k 稀疏化
        if sparsify_topk is not None and avg_deg > sparsify_topk:
            # 快速 top-k 稀疏化
            m_csr = m_raw.tocsr()
            indptr = m_csr.indptr
            indices = m_csr.indices

            # 预分配输出数组
            total_keep = sum(min(indptr[i+1] - indptr[i], sparsify_topk) for i in range(n))
            out_rows = np.empty(total_keep, dtype=np.int64)
            out_cols = np.empty(total_keep, dtype=np.int64)

            out_idx = 0
            for i in range(n):
                start, end = indptr[i], indptr[i+1]
                k = min(end - start, sparsify_topk)
                if k > 0:
                    out_rows[out_idx:out_idx+k] = i
                    out_cols[out_idx:out_idx+k] = indices[start:start+k]
                    out_idx += k

            out_vals = np.ones(total_keep, dtype=np.float32)
            m = sp.csr_matrix((out_vals, (out_rows, out_cols)), shape=(n, n))
            m = m.maximum(m.T)  # 对称化
            print(f"    原始边数: {nnz}, 稀疏化后: {m.nnz} (top-{sparsify_topk})")
        else:
            m = (m_raw > 0).astype(np.uint8)
            print(f"    边数: {m.nnz}")

        adj = m if adj is None else adj.maximum(m)

    adj = _binarize_symmetric(adj)
    num_edges = adj.nnz
    print(f"  合并后边数: {num_edges}")

    # 转换为 edge_index
    coo = adj.tocoo()
    row = torch.from_numpy(coo.row.astype(np.int64))
    col = torch.from_numpy(coo.col.astype(np.int64))
    edge_index = torch.stack([row, col], dim=0)

    num_nodes = len(labels)

    # 4. 创建输出目录并保存
    print(f"[4/4] 保存到 TransZero 格式...")

    # 生成输出目录名（包含遮蔽方法信息）
    mask_method = Path(perturbed_data).name
    dataset_id = f"{dataset_name.lower()}_masked_{mask_method}"
    output_path = Path(output_dir) / dataset_id
    # 防止重新转换覆盖已有实验使用的数据。需要重做时指定新的 output_dir。
    if output_path.exists() and any(output_path.iterdir()):
        raise FileExistsError(f'输出目录非空，请使用新的 --output_dir: {output_path}')
    output_path.mkdir(parents=True, exist_ok=True)
    sp.save_npz(output_path / 'final_meta_path.npz', adj.astype(np.float32))
    sp.save_npz(output_path / 'feat.npz', sp.csr_matrix(x.numpy()))
    np.save(output_path / 'labels.npy', labels)
    source_files = [cfg['feat'], 'labels.npy'] + cfg['meta_paths']
    for filename in ['edges_deleted.npy', 'edges_added.npy', 'mask_info.json']:
        source = Path(perturbed_data) / filename
        if source.exists():
            shutil.copy2(source, output_path / filename)
            source_files.append(filename)
    hashes = {}
    for filename in source_files:
        digest = hashlib.sha256()
        with open(Path(perturbed_data) / filename, 'rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(block)
        hashes[filename] = digest.hexdigest()
    manifest = dict(dataset=dataset_id, source=str(Path(perturbed_data).resolve()),
                    source_sha256=hashes, nodes=len(labels), undirected_edges=adj.nnz // 2,
                    graph='binary symmetric union of all meta paths, no self loops',
                    sparsify_topk=0, feature_norm=feature_norm,
                    num_queries=num_queries, query_seed=query_seed)

    # 保存 .pt 文件 (邻接矩阵 + 特征 + 标签)
    print(f"  保存 .pt 文件...")
    values = torch.ones(edge_index.size(1), dtype=torch.float32)
    adj_sparse = torch.sparse_coo_tensor(
        edge_index,
        values,
        (num_nodes, num_nodes)
    ).coalesce()

    pt_data = [adj_sparse, x, y]
    pt_file = output_path / f"{dataset_id}.pt"
    torch.save(pt_data, pt_file)
    print(f"    保存到: {pt_file}")

    # 保存 .edges 文件
    print(f"  保存 .edges 文件...")
    edges_file = output_path / f"{dataset_id}.edges"
    with open(edges_file, 'w') as f:
        for i in range(edge_index.size(1)):
            src = edge_index[0, i].item()
            dst = edge_index[1, i].item()
            f.write(f"{src} {dst}\n")
    print(f"    保存到: {edges_file}")

    # 生成查询节点和真实社区
    print(f"  生成查询和真实社区...")
    communities = {}
    for node_id, label in enumerate(labels):
        if label >= 0:  # 过滤掉 -1 标签
            if label not in communities:
                communities[label] = []
            communities[label].append(node_id)

    print(f"    社区数量: {len(communities)}")

    # 生成 150 个查询
    rng = np.random.RandomState(query_seed)
    classes = np.unique(labels[labels >= 0])

    selected_queries = []
    ground_truth = []

    for i in range(num_queries):
        selected_class = rng.choice(classes)
        community_members = communities[selected_class]
        query_nodes = [int(rng.choice(community_members))]
        selected_queries.append(query_nodes)
        ground_truth.append(community_members)

    # 保存 .query 和 .gt 文件
    query_file = output_path / f"{dataset_id}.query"
    gt_file = output_path / f"{dataset_id}.gt"

    with open(query_file, 'w') as f:
        for query_nodes in selected_queries:
            f.write(' '.join(map(str, query_nodes)) + '\n')
    print(f"    保存到: {query_file}")

    with open(gt_file, 'w') as f:
        for community in ground_truth:
            f.write(' '.join(map(str, community)) + '\n')
    print(f"    保存到: {gt_file}")
    with open(output_path / 'conversion_manifest.json', 'w', encoding='utf-8') as stream:
        json.dump(manifest, stream, ensure_ascii=False, indent=2)

    print(f"\n✅ {dataset_name} 遮蔽数据集转换完成!")
    print(f"输出目录: {output_path}")
    print(f"\n文件列表:")
    for file in output_path.iterdir():
        print(f"  - {file.name}")


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='转换遮蔽数据集到 TransZero 格式')
    parser.add_argument('--dataset', type=str, default='all',
                       choices=['ACM', 'DBLP', 'IMDB', 'IMDB_NEW', 'all'],
                       help='要转换的数据集')
    parser.add_argument('--perturbed_dir', type=str, default='../../data',
                       help='遮蔽数据根目录')
    parser.add_argument('--output_dir', type=str, default='dataset',
                       help='输出目录')
    parser.add_argument('--sparsify_topk', type=int, choices=[0], default=0,
                       help='遮蔽实验固定为 0，不额外删边')
    parser.add_argument('--mask', choices=['all', 'random', 'degree', 'dice', 'marginal'], default='all')
    parser.add_argument('--num_queries', type=int, default=150)
    parser.add_argument('--query_seed', type=int, default=42)
    parser.add_argument('--feature_norm', choices=['none', 'legacy'], default='none',
                       help='默认保留原始特征，与 EDA-GCL 遮蔽数据加载口径一致')

    args = parser.parse_args()

    if args.dataset == 'all':
        datasets = ['ACM', 'DBLP', 'IMDB']
    else:
        datasets = ['IMDB' if args.dataset == 'IMDB_NEW' else args.dataset]

    # 遮蔽方法
    mask_methods = ['random', 'degree', 'dice', 'marginal'] if args.mask == 'all' else [args.mask]

    for dataset_name in datasets:
        for mask_method in mask_methods:
            perturbed_data = os.path.join(args.perturbed_dir, f"{dataset_name}_masked", mask_method)
            if os.path.exists(perturbed_data):
                print(f"\n{'='*60}")
                print(f"处理 {dataset_name} - {mask_method}")
                print(f"{'='*60}")
                convert_perturbed_to_transzero_format(
                    dataset_name,
                    perturbed_data,
                    args.output_dir,
                    args.sparsify_topk, args.num_queries, args.query_seed, args.feature_norm
                )
            else:
                raise FileNotFoundError(f'遮蔽数据目录不存在: {perturbed_data}')

    print(f"\n{'='*60}")
    print("所有遮蔽数据集转换完成!")
    print(f"{'='*60}\n")
