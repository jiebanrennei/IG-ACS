import numpy as np
import scipy.sparse as sp
import torch as th
import dgl
import os.path as osp

from dgl import DGLGraph
from sklearn.preprocessing import OneHotEncoder
import pickle
from typing import List, Tuple, Dict, Union
import json

# 将稀疏矩阵转换成PyTorch 稀疏张量
def sp_to_spt(mat):
    coo = mat.tocoo()                           # 将稀疏矩阵转换为 COO 格式（坐标格式）
    values = coo.data                           # 提取 COO 格式中的数据值
    indices = np.vstack((coo.row, coo.col))     # 创建一个二维数组，包含行索引和列索引

    i = th.LongTensor(indices)               # 将 NumPy 数组的索引转换为 PyTorch LongTensor 类型
    v = th.FloatTensor(values)               # 将数据值转换为 PyTorch FloatTensor 类型
    shape = coo.shape                           # 获取稀疏矩阵的形状
    # 创建并返回一个 PyTorch 稀疏张量，指定索引、值和形状
    return th.sparse.FloatTensor(i, v, th.Size(shape))

# 根据输入的矩阵类型（numpy 数组或稀疏矩阵）转换为 PyTorch 支持的张量类型（密集张量或稀疏张量）。
def mat2tensor(mat):
    if type(mat) is np.ndarray:                                 # 检查输入的类型是否为 numpy 数组
        return th.from_numpy(mat).type(th.FloatTensor)    # 如果是 numpy 数组，将其转换为 PyTorch 的张量类型 (FloatTensor)
    return sp_to_spt(mat)       # 如果输入不是 numpy 数组，假设它是稀疏矩阵，也将其转成PyTorch 稀疏张量


def encode_onehot(labels):
    """
        将整型类别标签转换为one-hot编码格式

        :param labels: numpy.ndarray - 原始标签数组，形状为(N,)的整数数组
                      示例: 输入 [0, 1, 0] 表示3个样本分别属于类别0、1、0

        :return: numpy.ndarray - one-hot编码后的矩阵，形状为(N, num_classes)
                 示例: 输入[0,1,0]返回[[1,0],[0,1],[1,0]]（当有2个类别时）
    """
    labels = labels.reshape(-1, 1)          # 将一维标签数组重塑为二维结构（N,1），适配OneHotEncoder的输入格式要求
    enc = OneHotEncoder()
    enc.fit(labels)
    labels_onehot = enc.transform(labels).toarray()
    return labels_onehot

def preprocess_features(features):
    """
    对特征矩阵进行行归一化处理，并将结果转换为密集矩阵格式

    :param features: scipy.sparse矩阵 - 输入特征矩阵，形状为(N, D)
                     N为样本数，D为特征维度（通常为稀疏矩阵格式如csr/csc）

    :return: numpy.ndarray - 归一化后的密集矩阵，形状保持(N, D)
             每行元素和为1（零和行除外）
    """
    rowsum = np.array(features.sum(1))
    r_inv = np.power(rowsum, -1).flatten()
    r_inv[np.isinf(r_inv)] = 0.
    r_mat_inv = sp.diags(r_inv)
    features = r_mat_inv.dot(features)
    return features.todense()

def sparse_mx_to_torch_sparse_tensor(sparse_mx):
    """
    将scipy稀疏矩阵转换为PyTorch稀疏张量
    :param sparse_mx: scipy.sparse矩阵 - 输入稀疏矩阵，支持coo/csr/csc等格式
    :return: torch.Tensor - 输出的稀疏张量，使用COO(坐标)格式存储
    """
    # 转换为COO格式（Coordinate List），获取行列坐标和数据值
    sparse_mx = sparse_mx.tocoo().astype(np.float32)
    indices = th.from_numpy(
        np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
    values = th.from_numpy(sparse_mx.data)
    shape = th.Size(sparse_mx.shape)
    return th.sparse.FloatTensor(indices, values, shape)


def load_acm(type_num, device):
    path = "../data/acm/"

    # ----------------------
    # 1. 图结构加载
    # ----------------------
    # 读取邻接矩阵(双向)，表示图的结构
    adj = sp.load_npz(osp.join(path, 'adj.npz'))
    # 构建图
    g = dgl.DGLGraph(adj + (adj.T))  # 保证无向图  adj csr
    g = dgl.remove_self_loop(g)  # 去除自环
    g = dgl.add_self_loop(g)  # 添加自环
    g = g.to(device)  # 将图结构移至指定设备

    # ----------------------
    # 2. 节点特征加载
    # ----------------------
    feat_p = sp.load_npz(osp.join(path, "p_feat.npz")).astype("float32")
    feat_p = th.FloatTensor(preprocess_features(feat_p)).to(device)
    feat_a = sp.load_npz(osp.join(path, "a_feat.npz")).astype("float32")
    feat_a = th.FloatTensor(preprocess_features(feat_a)).to(device)
    feat_s = th.eye(type_num[2], dtype=th.float32, device=device)
    # 特征矩阵列表 (按类型顺序存储)
    features_list = [feat_p, feat_a, feat_s]

    # ----------------------
    # 3. 元路径关系加载
    # ----------------------
    # 加载元路径内容邻接矩阵 (scipy csr_matrix -> torch sparse tensor)
    pap = sp.load_npz(path + "pap.npz")
    psp = sp.load_npz(path + "psp.npz")
    meta_path_list = [pap, psp]

    # 存储每种节点特征的维数
    in_dims = [features.shape[1] for features in features_list]

    # 加载边类型的映射，edge2type 是一个字典，映射每条边到一个类型(1,2) -> 类型1
    with open(osp.join(path, 'edge2type.pickle'), 'rb') as f:
        edge2type = pickle.load(f)

    print("边的数量1:" + str(len(edge2type)))
    print("边的数量2:" + str(g.number_of_edges()))
    # 确保边的类型映射字典中的条目数量等于图中边的数量
    assert len(edge2type) == g.number_of_edges()

    e_feat = []
    # 构建边的特征列表，每条边的特征由 edge2type 提供
    for u, v in zip(*g.edges()):
        u = u.item()  # 转换为 Python 标量
        v = v.item()
        e_feat.append(edge2type[(u, v)])

    # 将边特征转换为 PyTorch 张量，并将其传递到指定的设备
    e_feat = th.tensor(e_feat, dtype=th.long).to(device)
    # 加载节点类型的数组，每个节点都有一个类型
    node_types = np.load(osp.join(path, 'node_types.npy'))
    # 节点id到节点type的映射
    id2type = {i: val for i, val in enumerate(node_types)}

    return features_list, meta_path_list, g, in_dims, edge2type, e_feat, id2type



def load_dblp(type_num: List[int], device: th.device) -> Tuple[
    List[th.Tensor],          # 元路径内容邻接关系列表 (torch sparse tensors)
    List[th.Tensor],          # 特征矩阵列表 (dense tensors)
    List[sp.csr_matrix],      # 元路径矩阵列表 (scipy sparse matrices)
    DGLGraph,                 # DGL图对象
    List[int],                # 各节点类型输入维度
    Dict[Tuple[int, int], int],  # 边类型映射字典
    th.Tensor,                # 边类型特征张量
    Dict[int, int]            # 节点id到类型映射
]:
    """加载DBLP异构学术网络数据集

    参数:
        type_num (List[int]): 各类型节点数量 [作者数, 论文数, 术语数, 会议数]
        device (th.device): 数据存储设备 (CPU/GPU)

    返回:
        Tuple包含:
        1. 元路径邻接关系列表: 5个预定义的边类型邻接矩阵 (torch sparse tensor)
        2. 特征矩阵列表: [作者, 论文, 术语, 会议]特征 (torch dense tensor)
        3. 元路径矩阵列表: 3种元路径的邻接矩阵 (scipy csr_matrix)
        4. DGL图对象: 包含节点特征和边类型的图结构
        5. 输入维度列表: 各节点类型的特征维度 [作者dim, 论文dim, 术语dim, 会议dim]
        6. 边类型映射: 边(u,v)到类型ID的字典
        7. 边类型特征: 所有边的类型ID张量 (shape: [num_edges])
        8. 节点类型映射: 节点ID到类型ID的字典
    """

    path = "../data/dblp/"

    # ----------------------
    # 1. 图结构加载
    # ----------------------
    # 读取邻接矩阵(双向)，表示图的结构
    adj = sp.load_npz(osp.join(path, 'adj.npz'))
    # 构建图
    g = dgl.DGLGraph(adj + (adj.T))  # 保证无向图  adj csr
    g = dgl.remove_self_loop(g)  # 去除自环
    g = dgl.add_self_loop(g)  # 添加自环
    g = g.to(device)  # 将图结构移至指定设备

    # ----------------------
    # 2. 节点特征加载
    # ----------------------
    # 作者特征 (scipy csr_matrix -> torch dense tensor)
    feat_a = sp.load_npz(osp.join(path, "a_feat.npz")).astype("float32")
    feat_a = th.FloatTensor(preprocess_features(feat_a)).to(device)  # shape: [num_authors, feat_dim]

    # 论文特征 (scipy csr_matrix -> torch dense tensor)
    feat_p = sp.load_npz(osp.join(path, "p_feat.npz")).astype("float32")
    feat_p = th.FloatTensor(preprocess_features(feat_p)).to(device)  # shape: [num_papers, feat_dim]

    # 会议特征 (单位矩阵 -> torch dense tensor)
    feat_c = th.eye(type_num[3], dtype=th.float32, device=device)  # shape: [num_confs, num_confs]

    # 术语特征 (numpy数组 -> torch dense tensor)
    feat_t = np.load(path+"t_feat.npz")
    feat_t = th.FloatTensor(feat_t).to(device)  # shape: [num_terms, feat_dim]

    # 特征矩阵列表 (按类型顺序存储)
    features_list = [feat_a, feat_p, feat_t, feat_c]


    # ----------------------
    # 3. 元路径关系加载
    # ----------------------
    # 加载元路径内容邻接矩阵 (scipy csr_matrix -> torch sparse tensor)
    # 加载元路径矩阵 (保持scipy格式，用于后续分析)
    apa = sp.load_npz(osp.join(path, "apa.npz"))  # shape: [num_authors, num_authors]
    apcpa = sp.load_npz(osp.join(path, "apcpa.npz"))  # shape: [num_authors, num_authors]
    aptpa = sp.load_npz(osp.join(path, "aptpa.npz"))  # shape: [num_authors, num_authors]
    meta_path_list = [apa, apcpa, aptpa]


    # 存储每种节点特征的维数
    in_dims = [features.shape[1] for features in features_list]

    # 加载边类型的映射，edge2type 是一个字典，映射每条边到一个类型(1,2) -> 类型1
    with open(osp.join(path, 'edge2type.pickle'), 'rb') as f:
        edge2type = pickle.load(f)

    print("边的数量1:" + str(len(edge2type)))
    print("边的数量2:" + str(g.number_of_edges()))
    # 确保边的类型映射字典中的条目数量等于图中边的数量
    assert len(edge2type) == g.number_of_edges()

    e_feat = []
    # 构建边的特征列表，每条边的特征由 edge2type 提供
    for u, v in zip(*g.edges()):
        u = u.item()  # 转换为 Python 标量
        v = v.item()
        e_feat.append(edge2type[(u, v)])

    # 将边特征转换为 PyTorch 张量，并将其传递到指定的设备
    e_feat = th.tensor(e_feat, dtype=th.long).to(device)
    # 加载节点类型的数组，每个节点都有一个类型
    node_types = np.load(osp.join(path, 'node_types.npy'))
    # 节点id到节点type的映射
    id2type = {i: val for i, val in enumerate(node_types)}


    return features_list, meta_path_list, g, in_dims, edge2type, e_feat, id2type



def load_imdb(type_num, device):
    # m a d k
    # 4275 5432 2083 7313
    path = "../data/imdb/"
    # ----------------------
    # 1. 图结构加载
    # ----------------------
    # 读取邻接矩阵(双向)，表示图的结构
    adj = sp.load_npz(osp.join(path, 'adj.npz'))
    # 构建图
    g = dgl.DGLGraph(adj + (adj.T))  # 保证无向图  adj csr
    g = dgl.remove_self_loop(g)  # 去除自环
    g = dgl.add_self_loop(g)  # 添加自环
    g = g.to(device)  # 将图结构移至指定设备

    # ----------------------
    # 2. 节点特征加载
    # ----------------------
    feat_m = sp.load_npz(osp.join(path, "m_feat.npz")).astype("float32")
    feat_m = th.FloatTensor(preprocess_features(feat_m)).to(device)
    feat_a = th.eye(type_num[1], dtype=th.float32, device=device)
    feat_d = th.eye(type_num[2], dtype=th.float32, device=device)
    feat_k = th.eye(type_num[3], dtype=th.float32, device=device)
    # 特征矩阵列表 (按类型顺序存储)
    features_list = [feat_m, feat_a, feat_d, feat_k]

    # ----------------------
    # 3. 元路径关系加载
    # ----------------------
    # 加载元路径内容邻接矩阵 (scipy csr_matrix -> torch sparse tensor)

    mam = sp.load_npz(path + 'mam.npz')
    mdm = sp.load_npz(path + 'mdm.npz')
    mkm = sp.load_npz(path + 'mkm.npz')
    meta_path_list = [mam, mdm, mkm]

    # 存储每种节点特征的维数
    in_dims = [features.shape[1] for features in features_list]

    # 加载边类型的映射，edge2type 是一个字典，映射每条边到一个类型(1,2) -> 类型1
    with open(osp.join(path, 'edge2type.pickle'), 'rb') as f:
        edge2type = pickle.load(f)

    print("边的数量1:" + str(len(edge2type)))
    print("边的数量2:" + str(g.number_of_edges()))
    # 确保边的类型映射字典中的条目数量等于图中边的数量
    assert len(edge2type) == g.number_of_edges()

    e_feat = []
    # 构建边的特征列表，每条边的特征由 edge2type 提供
    for u, v in zip(*g.edges()):
        u = u.item()  # 转换为 Python 标量
        v = v.item()
        e_feat.append(edge2type[(u, v)])

    # 将边特征转换为 PyTorch 张量，并将其传递到指定的设备
    e_feat = th.tensor(e_feat, dtype=th.long).to(device)
    # 加载节点类型的数组，每个节点都有一个类型
    node_types = np.load(osp.join(path, 'node_types.npy'))
    # 节点id到节点type的映射
    id2type = {i: val for i, val in enumerate(node_types)}

    return features_list, meta_path_list, g, in_dims, edge2type, e_feat, id2type


def load_self_imdb(type_num, device):
    # m a d k
    # 4275 5432 2083 7313
    path = "../data/self_imdb/"
    # ----------------------
    # 1. 图结构加载
    # ----------------------
    # 读取邻接矩阵(双向)，表示图的结构
    adj = sp.load_npz(osp.join(path, 'adj.npz'))
    # 构建图
    g = dgl.DGLGraph(adj + (adj.T))  # 保证无向图  adj csr
    g = dgl.remove_self_loop(g)  # 去除自环
    g = dgl.add_self_loop(g)  # 添加自环
    g = g.to(device)  # 将图结构移至指定设备

    # ----------------------
    # 2. 节点特征加载
    # ----------------------
    feat_m = sp.load_npz(osp.join(path, "m_feat.npz")).astype("float32")
    feat_m = th.FloatTensor(preprocess_features(feat_m)).to(device)
    feat_a = th.eye(type_num[1], dtype=th.float32, device=device)
    feat_d = th.eye(type_num[2], dtype=th.float32, device=device)
    # 特征矩阵列表 (按类型顺序存储)
    features_list = [feat_m, feat_a, feat_d]

    # ----------------------
    # 3. 元路径关系加载
    # ----------------------
    # 加载元路径内容邻接矩阵 (scipy csr_matrix -> torch sparse tensor)

    mam = sp.load_npz(path + 'mam.npz')
    mdm = sp.load_npz(path + 'mdm.npz')
    meta_path_list = [mam, mdm]

    # 存储每种节点特征的维数
    in_dims = [features.shape[1] for features in features_list]

    # 加载边类型的映射，edge2type 是一个字典，映射每条边到一个类型(1,2) -> 类型1
    with open(osp.join(path, 'edge2type.pickle'), 'rb') as f:
        edge2type = pickle.load(f)

    print("边的数量1:" + str(len(edge2type)))
    print("边的数量2:" + str(g.number_of_edges()))
    # 确保边的类型映射字典中的条目数量等于图中边的数量
    assert len(edge2type) == g.number_of_edges()

    e_feat = []
    # 构建边的特征列表，每条边的特征由 edge2type 提供
    for u, v in zip(*g.edges()):
        u = u.item()  # 转换为 Python 标量
        v = v.item()
        e_feat.append(edge2type[(u, v)])

    # 将边特征转换为 PyTorch 张量，并将其传递到指定的设备
    e_feat = th.tensor(e_feat, dtype=th.long).to(device)
    # 加载节点类型的数组，每个节点都有一个类型
    node_types = np.load(osp.join(path, 'node_types.npy'))
    # 节点id到节点type的映射
    id2type = {i: val for i, val in enumerate(node_types)}

    return features_list, meta_path_list, g, in_dims, edge2type, e_feat, id2type

def load_freebase(type_num, device):
    # m a d w
    # 3492, 33401, 2502, 4459
    path = "../data/freebase/"
    # ----------------------
    # 1. 图结构加载
    # ----------------------
    # 读取邻接矩阵(双向)，表示图的结构
    adj = sp.load_npz(osp.join(path, 'adj.npz'))
    # 构建图
    g = dgl.DGLGraph(adj + (adj.T))  # 保证无向图  adj csr
    g = dgl.remove_self_loop(g)  # 去除自环
    g = dgl.add_self_loop(g)  # 添加自环
    g = g.to(device)  # 将图结构移至指定设备

    # ----------------------
    # 2. 节点特征加载
    # ----------------------
    feat_m = th.eye(type_num[0], dtype=th.float32, device=device)
    feat_a = th.eye(type_num[1], dtype=th.float32, device=device)
    feat_d = th.eye(type_num[2], dtype=th.float32, device=device)
    feat_w = th.eye(type_num[3], dtype=th.float32, device=device)
    # 特征矩阵列表 (按类型顺序存储)
    features_list = [feat_m, feat_a, feat_d, feat_w]

    # ----------------------
    # 3. 元路径关系加载
    # ----------------------
    # 加载元路径内容邻接矩阵 (scipy csr_matrix -> torch sparse tensor)

    mam = sp.load_npz(path + 'mam.npz')
    mdm = sp.load_npz(path + 'mdm.npz')
    mwm = sp.load_npz(path + 'mwm.npz')
    meta_path_list = [mam, mdm, mwm]

    # 存储每种节点特征的维数
    in_dims = [features.shape[1] for features in features_list]

    # 加载边类型的映射，edge2type 是一个字典，映射每条边到一个类型(1,2) -> 类型1
    with open(osp.join(path, 'edge2type.pickle'), 'rb') as f:
        edge2type = pickle.load(f)

    print("边的数量1:" + str(len(edge2type)))
    print("边的数量2:" + str(g.number_of_edges()))
    # 确保边的类型映射字典中的条目数量等于图中边的数量
    assert len(edge2type) == g.number_of_edges()

    e_feat = []
    # 构建边的特征列表，每条边的特征由 edge2type 提供
    for u, v in zip(*g.edges()):
        u = u.item()  # 转换为 Python 标量
        v = v.item()
        e_feat.append(edge2type[(u, v)])

    # 将边特征转换为 PyTorch 张量，并将其传递到指定的设备
    e_feat = th.tensor(e_feat, dtype=th.long).to(device)
    # 加载节点类型的数组，每个节点都有一个类型
    node_types = np.load(osp.join(path, 'node_types.npy'))
    # 节点id到节点type的映射
    id2type = {i: val for i, val in enumerate(node_types)}

    return features_list, meta_path_list, g, in_dims, edge2type, e_feat, id2type

def load_data(dataset, type_num, device):
    """
        :param dataset: str - 数据集名，可选["acm", "dblp", "aminer", "imdb"]
        :param ratio: list[int] - 数据划分比例，如[20,30,50]表示训练20%/验证30%/测试50%
        :param type_num: list[int] - 各类型节点数量，需与数据集结构严格对应
    """
    if dataset == "acm":
        feats, adjs, g, in_dims, edge2type, e_feat, id2type = load_acm(type_num, device)
    elif dataset == "dblp":
        feats, adjs, g, in_dims, edge2type, e_feat, id2type = load_dblp(type_num, device)
    elif dataset == "imdb":
        feats, adjs, g, in_dims, edge2type, e_feat, id2type = load_imdb(type_num, device)
    elif dataset == "self_imdb":
        feats, adjs, g, in_dims, edge2type, e_feat, id2type = load_self_imdb(type_num, device)
    elif dataset == "freebase":
        feats, adjs, g, in_dims, edge2type, e_feat, id2type = load_freebase(type_num, device)

    return feats, adjs, g, in_dims, edge2type, e_feat, id2type
