import argparse
import os.path as osp
import random
from time import perf_counter as t
import os
import numpy as np

from utils import set_everything, get_dataset

import torch
import torch_geometric.transforms as T
import torch.nn.functional as F
import torch.nn as nn
from torch_geometric.nn import GCNConv
from torch_geometric.utils import to_undirected
from torch_geometric.data import Data

from model import Encoder, TrainModel, AdversarialModel
from eval import label_classification

import math

# Set deterministic algorithms for reproducibility (warn_only=True to avoid scatter_add errors)
torch.use_deterministic_algorithms(True, warn_only=True)
torch.backends.cudnn.deterministic = True
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"


def generate_aug_edge_weight(edge_info, temperature=1.0, bias=0.0001):
    """
    Generate augmented edge weights for adversarial views.
    
    Args:
        edge_info: Dictionary containing edge logits and features
        temperature: Temperature parameter for sigmoid scaling
        bias: Bias parameter for epsilon sampling
    
    Returns:
        upper_edge_weight: Weights for upper edges
        lower_edge_weight: Weights for lower edges
        reg: Adversarial regularization loss
    """
    device = edge_info['upper_edge_logits'].device
    logits_shape = edge_info['upper_edge_logits'].size()

    # ========== Upper Edge Weight ==========
    eps_upper = (bias - (1 - bias)) * torch.rand(logits_shape) + (1 - bias)
    gate_upper = torch.log(eps_upper) - torch.log(1 - eps_upper)
    gate_upper = gate_upper.to(device)
    upper_gate_inputs = (gate_upper + edge_info['upper_edge_logits']) / temperature
    upper_edge_weight = torch.sigmoid(upper_gate_inputs).squeeze()

    # ========== Lower Edge Weight ==========
    eps_lower = (bias - (1 - bias)) * torch.rand(logits_shape) + (1 - bias)
    gate_lower = torch.log(eps_lower) - torch.log(1 - eps_lower)
    gate_lower = gate_lower.to(device)
    lower_gate_inputs = (gate_lower + edge_info['lower_edge_logits']) / temperature
    lower_edge_weight = torch.sigmoid(lower_gate_inputs).squeeze()
    
    # ========== Adversarial Regularization ==========
    reg = F.l1_loss(upper_edge_weight, lower_edge_weight)

    # ========== Edge Thresholding ==========
    noise = torch.randn_like(upper_edge_weight) * 1e-7  
    upper_edge_weight_with_noise = upper_edge_weight + noise
    lower_edge_weight_with_noise = lower_edge_weight + noise
    
    mask = upper_edge_weight_with_noise > lower_edge_weight_with_noise
    upper_edge_weight = torch.where(mask, upper_edge_weight, torch.tensor(0.).to(device))
    lower_edge_weight = torch.where(~mask, lower_edge_weight, torch.tensor(0.).to(device))

    return upper_edge_weight, lower_edge_weight, reg


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='cora_lcc')
    parser.add_argument('--gpu_id', type=int, default=1)
    parser.add_argument('--seed', type=int, default=123)
    parser.add_argument('--learning_rate_train', type=float, default=0.001)
    parser.add_argument('--learning_rate_adv', type=float, default=0.0005)
    parser.add_argument('--num_hidden', type=int, default=1024)
    parser.add_argument('--num_proj_hidden', type=int, default=1024)
    parser.add_argument('--num_edge_hidden', type=int, default=64)
    parser.add_argument('--activation', type=str, default='prelu')
    parser.add_argument('--base_model', type=str, default='GCNConv', choices=['GCNConv'])
    parser.add_argument('--num_layers', type=int, default=2)
    parser.add_argument('--tau', type=float, default=0.4)
    parser.add_argument('--num_epochs', type=int, default=200)
    parser.add_argument('--wd_train', type=float, default=1e-5)
    parser.add_argument('--wd_adv', type=float, default=1e-5)
    parser.add_argument('--reg_lambda', type=float, default=0.5)
    parser.add_argument('--adv_lambda', type=float, default=1.0)
    # 遮蔽数据支持
    parser.add_argument('--perturbed_data', type=str, default=None,
                        help='Path to perturbed data directory (e.g., ./data/ACM_masked/marginal)')
    # 稠密 meta-path 稀疏化
    parser.add_argument('--sparsify_topk', type=int, default=None,
                        help='Dense meta-path top-k sparsification (keep top-k neighbors per node); '
                             'None=no sparsify. Required for ACM-PSP/DBLP-APCPA (otherwise OOM)')
    args = parser.parse_args()

    assert args.gpu_id in range(0, 8)
    torch.cuda.set_device(args.gpu_id)
    set_everything(args.seed)

    # ========== Hyperparameters ==========
    lr_train = args.learning_rate_train
    lr_adv = args.learning_rate_adv
    num_hidden = args.num_hidden
    num_proj_hidden = args.num_proj_hidden
    num_edge_hidden = args.num_edge_hidden
    
    activation = ({
        'relu': F.relu, 
        'prelu': nn.PReLU(), 
        'rrelu': nn.RReLU(), 
        'leakyrelu': nn.LeakyReLU(), 
        'gelu': nn.GELU()
    })[args.activation]
    
    base_model = ({'GCNConv': GCNConv})[args.base_model]
    num_layers = args.num_layers
    tau = args.tau
    num_epochs = args.num_epochs
    wd_train = args.wd_train
    wd_adv = args.wd_adv
    reg_lambda = args.reg_lambda
    adv_lambda = args.adv_lambda

    # ========== Helper Functions ==========
    def filter_upper_edges(edges):
        """Filter edges to keep only upper triangular (u < v)."""
        u, v = edges[0], edges[1]
        mask = u < v
        filtered_u, filtered_v = u[mask], v[mask]
        result = torch.stack([filtered_u, filtered_v], dim=0)
        return result
    
    # ========== Dataset Loading ==========
    if args.perturbed_data is not None:
        # 加载遮蔽数据
        import os
        import json
        import scipy.sparse as sp

        print(f"\n{'='*60}")
        print(f"Loading perturbed dataset: {args.perturbed_data}")
        print(f"{'='*60}\n")

        pert_dir = args.perturbed_data

        # 加载扰动信息
        info_file = os.path.join(pert_dir, 'pert_info.json')
        if os.path.exists(info_file):
            with open(info_file, 'r') as f:
                pert_info = json.load(f)
            print(f"Perturbation info:")
            print(f"  Type: {pert_info.get('type', 'unknown')}")
            print(f"  Edges deleted: {pert_info.get('num_edges_deleted', 'N/A')}")

        # 加载特征（根据数据集选择不同的特征文件）
        if args.dataset == 'DBLP':
            feat_file = os.path.join(pert_dir, 'a_feat.npz')
        elif args.dataset == 'IMDB':
            feat_file = os.path.join(pert_dir, 'm_feat.npz')
        else:  # ACM
            feat_file = os.path.join(pert_dir, 'p_feat.npz')

        if not os.path.exists(feat_file):
            # 如果特定特征文件不存在，尝试使用 meta_adj.npz 作为后备
            feat_file = os.path.join(pert_dir, 'meta_adj.npz')
            print(f"Warning: Using meta_adj.npz as feature file")

        feat_sp = sp.load_npz(feat_file)
        x = torch.from_numpy(feat_sp.toarray()).float()

        # 加载标签
        labels_file = os.path.join(pert_dir, 'labels.npy')
        y = torch.from_numpy(np.load(labels_file)).long()

        # 加载边（根据数据集选择所有 meta-path 并合并，与 IG-ACS 保持一致）
        # ACM: pap.npz + psp.npz
        # DBLP: apa.npz + apcpa.npz + aptpa.npz
        # IMDB: mam.npz + mdm.npz

        if args.dataset == 'DBLP':
            adj_files = ['apa.npz', 'apcpa.npz', 'aptpa.npz']
        elif args.dataset == 'IMDB':
            adj_files = ['mam.npz', 'mdm.npz']
        else:  # ACM
            adj_files = ['pap.npz', 'psp.npz']

        # 合并所有 meta-path 邻接矩阵（应用 top-k 稀疏化避免 OOM）
        adj = None
        for adj_file in adj_files:
            full_path = os.path.join(pert_dir, adj_file)
            if os.path.exists(full_path):
                m_raw = sp.load_npz(full_path)
                n = m_raw.shape[0]
                nnz = m_raw.nnz
                avg_deg = nnz / max(n, 1)

                # 如果平均度数超过 sparsify_topk，做 top-k 稀疏化
                if args.sparsify_topk is not None and avg_deg > args.sparsify_topk:
                    # 转换为 CSR 格式进行高效的行切片
                    m_csr = m_raw.tocsr()
                    new_rows = []
                    new_cols = []
                    new_vals = []

                    for i in range(n):
                        # 获取第 i 行的非零元素
                        row_start = m_csr.indptr[i]
                        row_end = m_csr.indptr[i + 1]
                        cols = m_csr.indices[row_start:row_end]
                        vals = m_csr.data[row_start:row_end]

                        if len(cols) > args.sparsify_topk:
                            # 按权重排序，保留 top-k
                            top_k_idx = np.argsort(vals)[-args.sparsify_topk:]
                            cols = cols[top_k_idx]
                            vals = vals[top_k_idx]

                        # 收集所有保留的元素
                        new_rows.extend([i] * len(cols))
                        new_cols.extend(cols.tolist())
                        new_vals.extend(vals.tolist())

                    # 构建新的稀疏矩阵
                    m = sp.csr_matrix((new_vals, (new_rows, new_cols)), shape=(n, n))
                    # 二值化并对称化
                    m = (m > 0).astype(np.uint8)
                    m = m.maximum(m.T)
                    print(f"  Loaded meta-path: {adj_file} (sparse top-{args.sparsify_topk}: {nnz} -> {m.nnz} edges)")
                else:
                    m = (m_raw > 0).astype(np.uint8)
                    print(f"  Loaded meta-path: {adj_file} ({nnz} edges)")

                adj = m if adj is None else adj.maximum(m)
            else:
                print(f"  Warning: Meta-path {adj_file} not found, skipping")

        if adj is None:
            # 如果所有 meta-path 都不存在，使用 meta_adj.npz
            adj_file = os.path.join(pert_dir, 'meta_adj.npz')
            print(f"  Warning: Using meta_adj.npz as fallback")
            adj = (sp.load_npz(adj_file) > 0).astype(np.uint8)

        # 确保对称
        adj = adj.maximum(adj.T)
        edge_index = torch.from_numpy(np.array(adj.nonzero())).long()

        # 构建数据对象
        data = Data(x=x, edge_index=edge_index, y=y)
        print(f"Loaded perturbed data: {data.num_nodes} nodes, {data.num_edges} edges")
    else:
        # 加载原始数据集
        dataset = get_dataset('./datasets/', args.dataset)
        data = dataset[0]

    data.edge_index = to_undirected(data.edge_index)
    num_features = data.x.shape[1]
    
    upper_edges = filter_upper_edges(data.edge_index)
    lower_edges = torch.stack([upper_edges[1], upper_edges[0]], dim=0)
    data.edge_index = torch.cat([upper_edges, lower_edges], dim=1)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data = data.to(device)

    # ========== Model Initialization ==========
    encoder = Encoder(
        num_features, num_hidden, activation,
        base_model=base_model, 
        num_layers=num_layers
    ).to(device)
    
    # Train model for minimizing loss
    train_model = TrainModel(
        encoder, num_hidden, num_proj_hidden, tau
    ).to(device)
    optimizer_train = torch.optim.Adam(
        train_model.parameters(), 
        lr=lr_train, 
        weight_decay=wd_train
    )
    
    # Adversarial model for maximizing loss
    adv_model = AdversarialModel(
        encoder, num_hidden, num_proj_hidden, num_edge_hidden, tau
    ).to(device)
    optimizer_adv = torch.optim.Adam(
        adv_model.parameters(), 
        lr=lr_adv, 
        weight_decay=wd_adv
    )

    # ========== Logging Setup ==========
    log_dir = "log"
    os.makedirs(log_dir, exist_ok=True)
    log_file = osp.join(log_dir, f"run_homo_results.txt")

    with open(log_file, "a") as f:
        f.write("########################################\n")
        f.write(str(vars(args)) + "\n")    

    # ========== Training Loop ==========
    start = t()
    prev = start
    
    # Contrastive learning between two undirected adversarial graphs
    for epoch in range(1, num_epochs + 1):
        
        # ----- Adversarial View Generation -----
        adv_model.train()
        adv_model.zero_grad()
        train_model.eval()
        
        egde_info_adv = adv_model(
            data.x, 
            data.edge_index, 
            torch.ones(data.num_edges).to(device)
        )
        
        upper_edge_weight, lower_edge_weight, reg = generate_aug_edge_weight(egde_info_adv)
        
        z_1 = train_model(
            data.x, 
            data.edge_index, 
            torch.cat([upper_edge_weight, upper_edge_weight], dim=0)
        )  # Attacked view 1
        
        z_2 = train_model(
            data.x, 
            data.edge_index, 
            torch.cat([lower_edge_weight, lower_edge_weight], dim=0)
        )  # Attacked view 2
        
        view_loss = train_model.loss(z_1, z_2)
        edge_loss = F.mse_loss(
            egde_info_adv['upper_edge_fea'], 
            egde_info_adv['lower_edge_fea']
        )
        loss = view_loss + adv_lambda * edge_loss - reg_lambda * reg
        
        (-loss).backward()
        optimizer_adv.step()
        
        # ----- Train Model Optimization -----
        train_model.train()
        train_model.zero_grad()
        adv_model.eval()
        
        egde_info_train = adv_model(
            data.x, 
            data.edge_index, 
            torch.ones(data.num_edges).to(device)
        )
        
        upper_edge_weight, lower_edge_weight, _ = generate_aug_edge_weight(egde_info_train)

        z_1 = train_model(
            data.x, 
            data.edge_index, 
            torch.cat([upper_edge_weight, upper_edge_weight], dim=0)
        )  # Attacked view 1
        
        z_2 = train_model(
            data.x, 
            data.edge_index, 
            torch.cat([lower_edge_weight, lower_edge_weight], dim=0)
        )  # Attacked view 2
        
        model_loss = train_model.loss(z_1, z_2)
        model_loss.backward()
        optimizer_train.step()

        now = t()
        print(
            f'(T) | Epoch={epoch:03d}, loss={model_loss:.4f}, '
            f'this epoch {now - prev:.4f}, total {now - start:.4f}'
        )
        prev = now

    # ========== Evaluation ==========
    with torch.no_grad():
        emb = train_model(
            data.x,
            data.edge_index,
            torch.ones(data.num_edges).to(device)
        )

    # 保存嵌入用于社区搜索
    emb_save_path = f'./embeddings/{args.dataset}_emb.pt'
    os.makedirs('./embeddings', exist_ok=True)
    torch.save(emb.cpu(), emb_save_path)
    print(f"嵌入已保存到: {emb_save_path}")

    micro_f1_mean, micro_f1_std, macro_f1_mean, macro_f1_std, acc_mean, acc_std = \
        label_classification(emb, data, args.dataset, ratio=0.1)

    formatted_result = (
        f"micro_f1: {micro_f1_mean:.2f}±{micro_f1_std:.2f}, "
        f"macro_f1: {macro_f1_mean:.2f}±{macro_f1_std:.2f}, "
        f"acc: {acc_mean:.2f}±{acc_std:.2f}"
    )

    with open(log_file, 'a') as f:
        f.write('epoch: ' + str(epoch) + '\n')
        f.write(formatted_result + '\n')

    print('-----------------')