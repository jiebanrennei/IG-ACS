import numpy as np
import torch
import dgl
import scipy.sparse as sp
from collections import defaultdict, deque
import time
import json
import igraph as ig
from typing import Tuple
import os.path as osp

# def read_dgl_graph(path):
#         # ----------------------
#     # 1. 图结构加载
#     # ----------------------
#     # 读取邻接矩阵(双向)，表示图的结构
#     adj = sp.load_npz(osp.join(path, 'adj.npz'))
#     # 构建图
#     g = dgl.DGLGraph(adj + (adj.T))  # 保证无向图  adj csr
#     g = dgl.remove_self_loop(g)  # 去除自环
#     return g

def dgl_to_igraph(g: dgl.DGLGraph) -> ig.Graph:
    """
    将 DGL 无向图转换为 igraph 图
    """
    src, dst = g.edges()
    edges = list(zip(src.numpy(), dst.numpy()))
    n_nodes = g.num_nodes()
    ig_g = ig.Graph()
    ig_g.add_vertices(n_nodes)
    ig_g.add_edges(edges)
    ig_g = ig_g.as_undirected()
    return ig_g

def community_metrics(g_dgl: dgl.DGLGraph, community_nodes: np.ndarray) -> Tuple[float, int, float]:
    """
    计算社区的密度、直径和传导性

    参数:
        g_dgl: DGLGraph（无向图）
        community_nodes: np.ndarray[int]，表示社区的节点编号

    返回:
        (density, diameter, conductance)
    """
    # 检查社区节点数组格式
    if community_nodes.ndim != 1:
        raise ValueError("community_nodes must be a 1D ndarray of integers.")

    community_nodes_list = community_nodes.tolist()
    node_set = set(community_nodes_list)

    # 转换为 igraph 图
    ig_g = dgl_to_igraph(g_dgl)

    # 子图
    subgraph = ig_g.subgraph(community_nodes_list)

    # 1. 密度
    n = len(community_nodes_list)
    m = subgraph.ecount()
    density = 0 if n <= 1 else 2 * m / (n * (n - 1))

    # 2. 直径
    diameter = 0 if n == 0 or m == 0 else subgraph.diameter(directed=False, unconn=True)

    # 3. 传导性
    boundary_edges = 0
    vol_in = 0
    vol_out = 0
    for v in range(ig_g.vcount()):
        deg = ig_g.degree(v)
        if v in node_set:
            vol_in += deg
            for nbr in ig_g.neighbors(v):
                if nbr not in node_set:
                    boundary_edges += 1
        else:
            vol_out += deg
    conductance = boundary_edges / min(vol_in, vol_out) if min(vol_in, vol_out) > 0 else 0

    return density, diameter, conductance

def batch_compute_similarity(embeddings, query_idx):
    """
    批量计算所有节点与查询节点的余弦相似度（向量化实现）
    参数：
        embeddings: Tensor[float32], 形状[N, D], N为节点数，D为嵌入维度
        query_idx: int, 查询节点的索引
    返回：
        Tensor[float32], 形状[N], 每个节点与查询节点的相似度得分
    """
    query_emb = embeddings[query_idx]  # 形状[D]

    # 矩阵乘法计算点积（形状[N]）
    dot_product = torch.matmul(embeddings, query_emb)

    # 计算L2范数（形状均为标量扩展为[N]）
    norm_emb = torch.norm(embeddings, dim=1)  # 形状[N]
    norm_query = torch.norm(query_emb)  # 标量
    norms = norm_emb * norm_query + 1e-8  # 加平滑项防除零

    return dot_product / norms  # 形状[N]


def optimized_community_search(query_node, embeddings, graph, w=0.5, device='cuda', max_iter=10000):
    """
    GPU加速的启发式社区搜索算法（核心优化部分）
    参数：
        query_node: int, 查询节点索引
        embeddings: ndarray[float32], 形状[N, D], 节点嵌入矩阵
        graph: dgl.DGLGraph, 输入图结构
        w: float, 密度计算权重参数（默认0.5）
        device: str, 计算设备（'cuda'或'cpu'）
        max_iter: int, 最大迭代次数（防无限循环）
    返回：
        ndarray[int], 预测的社区节点索引数组
    """
    # 设备配置（自动检测GPU可用性）
    device = torch.device(device if torch.cuda.is_available() else 'cpu')

    # 数据转换到设备（重要优化点：减少CPU-GPU数据传输）
    emb_tensor = torch.tensor(embeddings, dtype=torch.float32).to(device)
    graph = graph.to(device)

    # 批量计算相似度得分（形状[N]）
    sim_scores = batch_compute_similarity(emb_tensor, query_node)
    avg_score = torch.mean(sim_scores)  # 平均得分用于密度计算

    # 初始化数据结构（使用布尔掩码代替集合操作）
    visited = torch.zeros(graph.num_nodes(), dtype=torch.bool, device=device)
    visited[query_node] = True  # 初始包含查询节点

    # 邻居节点管理（使用张量代替集合提升性能）
    neighbors = graph.successors(query_node).unique()  # 形状[S], S为邻居数

    # 最佳社区追踪
    best_density = -torch.inf
    best_mask = visited.clone()

    # 贪心扩展循环
    for _ in range(max_iter):
        # 筛选未访问的有效邻居（形状[K], K <= S）
        valid_mask = ~visited[neighbors]
        valid_neighbors = neighbors[valid_mask]

        if valid_neighbors.numel() == 0:
            break  # 无有效邻居时终止

        # 选择最高得分节点（O(1)复杂度）
        neighbor_scores = sim_scores[valid_neighbors]  # 形状[K]
        best_idx = torch.argmax(neighbor_scores)
        best_node = valid_neighbors[best_idx]

        # 更新访问状态（原地操作减少内存分配）
        visited[best_node] = True

        # 扩展新邻居（批量操作提升性能）
        new_neighbors = graph.successors(best_node).unique()
        neighbors = torch.cat([neighbors, new_neighbors]).unique()

        # 动态密度计算（关键公式实现）
        current_nodes = visited.nonzero().squeeze()
        current_scores = sim_scores[current_nodes]
        current_density = (current_scores.sum() - len(current_scores) * avg_score) / (len(current_scores) ** w)

        # 更新最佳社区
        if current_density > best_density:
            best_density = current_density
            best_mask = visited.clone()
        else:
            break  # 密度不再增加时提前终止

    # 结果转换回CPU（避免设备不一致问题）
    result_nodes = best_mask.nonzero().squeeze().cpu().numpy()
    print(f"搜索出的社区大小={len(result_nodes)}\n")
    return result_nodes, len(result_nodes)


def vectorized_evaluation(pred_nodes, gt_nodes, total_nodes):
    """
    向量化评估指标计算（比集合操作快10倍以上）
    参数：
        pred_nodes: ndarray[int], 预测节点索引数组
        gt_nodes: ndarray[int], 真实标签节点索引数组
        total_nodes: int, 图的总节点数
    返回：
        tuple: (precision, recall, f1, iou) 四个评估指标
    """
    # 转换为布尔掩码（形状[N]）
    pred_mask = torch.zeros(total_nodes, dtype=torch.bool)
    pred_mask[pred_nodes] = True
    gt_mask = torch.zeros(total_nodes, dtype=torch.bool)
    gt_mask[gt_nodes] = True

    # 集合运算的向量化实现
    intersection = torch.logical_and(pred_mask, gt_mask).sum().item()
    union = torch.logical_or(pred_mask, gt_mask).sum().item()

    # 指标计算
    precision = intersection / max(pred_mask.sum().item(), 1e-8)
    recall = intersection / max(gt_mask.sum().item(), 1e-8)
    f1 = 2 * precision * recall / max(precision + recall, 1e-8)
    iou = intersection / max(union, 1e-8)

    return (precision, recall, f1, iou)


def search_com_optimized(path, g, w=0.1):
    """
    优化后的主流程函数（保持与原接口兼容）
    参数：
        path: str, 数据目录路径
        w: float, 密度计算权重参数
    返回：
        tuple: 包含所有评估指标的字典和结果文件路径
    """
    # 数据加载 --------------------------------------------------
    # 标签数据（形状[N]）
    # labels = np.load(f"{path}/labels.npy")
    # 加载社区数据
    with open(f"{path}/rel_communities.json", 'r') as f:
        community_data = json.load(f)

    # 创建快速查找结构（节点到社区的映射）
    node_to_community = {
        int(node): list(map(int, members))
        for node, members in community_data["communities"].items()
    }

    # 节点嵌入（形状[N, D]）
    embeddings = np.load(f"{path}/PreEmb.npy")
    print("embeddings shape:", embeddings.shape)
    # 查询节点列表（形状[Q]）
    query_nodes = np.loadtxt(f"{path}/query4.txt", dtype=int)

    # 验证查询节点存在性
    missing_nodes = [n for n in query_nodes if n not in node_to_community]
    # if missing_nodes:
    #     raise ValueError(f"查询节点 {missing_nodes} 在社区文件中不存在")
    # 输出缺失的节点
    if missing_nodes:
        print(f"以下查询节点在社区文件中不存在，已移除: {missing_nodes}")

    # 移除不存在的查询节点
    query_nodes = [n for n in query_nodes if n in node_to_community]

    # 图构建 ----------------------------------------------------
    graph = g

    # # 预处理真实标签（创建快速查找结构）
    # label_to_nodes = defaultdict(list)
    # for idx, label in enumerate(labels):
    #     label_to_nodes[label].append(idx)

    # 评估结果存储
    # metrics = {
    #     'precision': [],
    #     'recall': [],
    #     'f1': [],
    #     'iou': [],
    #     'time': [],
    #     'density': [],
    #     'diameter': [],
    #     'conductance': []
    # }
    # 评估结果存储
    metrics = {
        'precision': [],
        'recall': [],
        'f1': [],
        'iou': [],
        'time': []
    }

    query_com_len = 0
    # 主查询循环 -------------------------------------------------
    for q_node in query_nodes:
        start_time = time.time()

        # 执行优化后的社区搜索
        community, com_len = optimized_community_search(
            query_node=q_node,
            embeddings=embeddings,
            graph=graph,
            w=w
        )
        query_com_len += com_len
        # 获取真实标签节点
        # gt_nodes = label_to_nodes[labels[q_node]]
        gt_nodes = node_to_community[q_node]

        # 计算评估指标
        precision, recall, f1, iou = vectorized_evaluation(
            pred_nodes=community,
            gt_nodes=gt_nodes,
            total_nodes=graph.num_nodes()
        )
        # density1, diameter1, conductance1 = community_metrics(graph, community)


        # 记录结果
        metrics['precision'].append(precision)
        metrics['recall'].append(recall)
        metrics['f1'].append(f1)
        metrics['iou'].append(iou)
        # metrics['density'].append(density1)
        # metrics['diameter'].append(diameter1)
        # metrics['conductance'].append(conductance1)
        # 时间单位/s
        metrics['time'].append(time.time() - start_time)



    print(f"搜索出的社区的平均大小={query_com_len / len(query_nodes)}\n")

    # 结果保存 --------------------------------------------------
    result_file = f"{path}/result.txt"
    with open(result_file, 'w') as f:
        # 写入表头
        f.write("Precision\tRecall\tF1\tIoU\tTime(ms)\n")
        # 逐行写入数据
        for p, r, f1, i, t in zip(metrics['precision'], metrics['recall'],
                                  metrics['f1'], metrics['iou'], metrics['time']):
            f.write(f"{p:.4f}\t{r:.4f}\t{f1:.4f}\t{i:.4f}\t{t * 1000:.2f}\n")

        # 计算并写入平均值
        avg_p = np.mean(metrics['precision'])
        avg_r = np.mean(metrics['recall'])
        avg_f1 = np.mean(metrics['f1'])
        avg_iou = np.mean(metrics['iou'])
        avg_time = np.mean(metrics['time'])
        # avg_density = np.mean(metrics['density'])
        # avg_diameter = np.mean(metrics['diameter'])
        # avg_conductance = np.mean(metrics['conductance'])
        f.write(f"\nAverages:\n{avg_p:.4f}\t{avg_r:.4f}\t{avg_f1:.4f}\t{avg_iou:.4f}\t{avg_time * 1000:.2f}")
        # f.write(f"\tdensity{avg_density:.4f}\t{avg_diameter:.4f}\t{avg_conductance:.4f}\n")

    return metrics


# 兼容原接口
def search_com4(path, w, g):
    g = g.to('cpu')
    # adj = g.adj_sparse('csr')  # 或 'coo' 格式
    # print(adj.shape)
    return search_com_optimized(path, g, w)

# if __name__ == '__main__':
#     dataset = 'self_imdb'
#     adj_path = '../data/' + dataset
#     w = 0.1
#     g = read_dgl_graph(adj_path)
#     path = "./embeds/" + dataset
#     search_com4(path, w, g)
