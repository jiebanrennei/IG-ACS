# -*- coding: utf-8 -*-

import torch
import torch.nn as nn
import torch.nn.functional as F
import pickle
from typing import List, Optional, Tuple, Union
from .preprocess import *
from .encoder import *
from .contrast import *
from .conv import *
import dgl
from dgl import DGLGraph
from .transformer_model import TransformerModel

def re_featuresv2(adj, features, K):
    """
    基于邻接矩阵对特征进行扩展，生成从 0-hop 到 K-hop 的特征组合。

    参数：
    adj : torch.Tensor
        邻接矩阵，形状为 (N, N)，表示节点之间的连接关系。
    features : torch.Tensor
        节点特征矩阵，形状为 (N, d)，每一行是一个节点的特征向量。
    K : int
        最大的 hop 数。函数会计算从 0-hop 到 K-hop 的特征。

    返回：
    torch.Tensor
        扩展后的特征张量，形状为 (N, K+1, d)。
    """
    N, d = features.shape
    # 初始化特征存储张量，形状为 (N, 1, K+1, d)
    nodes_features = torch.empty((N, 1, K + 1, d), device=features.device)

    # 存储 0-hop 特征（原始特征）
    nodes_features[:, 0, 0, :] = features

    # 复制特征矩阵用于迭代计算
    x = features.clone()

    # 计算 1-hop 到 K-hop 的特征
    for i in range(K):
        x = torch.matmul(adj, x)  # 矩阵乘法传播特征
        nodes_features[:, 0, i + 1, :] = x  # 存储当前 hop 的特征

    # 去除维度为 1 的轴，最终形状为 (N, K+1, d)
    return nodes_features.squeeze(1)


# class Attentionl(nn.Module):
#     """
#     注意力机制模块（用于融合多路径表示）
#     实现过程：
#     1. 通过全连接层计算各路径的重要性权重
#     2. 使用Softmax归一化权重
#     3. 加权求和得到最终表示
#     """
#
#     def __init__(self, sub_num, hidden_dim, attn_drop):
#         # sub_num 是元路径数量
#         super(Attentionl, self).__init__()
#
#         # 全连接层：将每个元路径的嵌入映射到同一空间
#         self.fc = nn.Linear(hidden_dim, hidden_dim, bias=True)
#         nn.init.xavier_normal_(self.fc.weight, gain=1.414)  # Xavier初始化
#
#         # 激活函数与注意力参数
#         self.tanh = nn.Tanh()
#         self.att = nn.Parameter(torch.empty(1, hidden_dim))  # 可学习的注意力向量
#         nn.init.xavier_normal_(self.att.data, gain=1.414)  # 初始化
#
#         # 归一化与Dropout
#         self.softmax = nn.Softmax(dim=-1)
#         self.attn_drop = nn.Dropout(attn_drop) if attn_drop else nn.Identity()
#
#     def forward(self, embeds):
#         beta = []
#         attn_curr = self.attn_drop(self.att)  # [1, hidden_dim]
#
#         # 步骤1：计算各路径的重要性得分
#         for embed in embeds:
#             # 全连接 + Tanh激活
#             transformed = self.fc(embed)  # [N, hidden_dim] → [N, hidden_dim]
#             activated = self.tanh(transformed)  # [N, hidden_dim]
#
#             # 平均池化：路径级表示 (全局重要性)
#             sp = activated.mean(dim=0)  # [N, hidden_dim] → [hidden_dim]
#
#             # 计算相似度得分
#             score = attn_curr.matmul(sp.t())  # [1, hidden_dim] × [hidden_dim, 1] → [1, 1]
#             beta.append(score)  # 列表长度P，每个元素形状[1,1]
#
#         beta = torch.cat(beta, dim=-1).view(-1)
#         beta = self.softmax(beta)
#         # print("mp ", beta.data.cpu().numpy())  # semantic attention
#         z_mp = 0
#         for i in range(len(embeds)):
#             z_mp += embeds[i] * beta[i]
#         return z_mp

class Attentionl(nn.Module):
    def __init__(self, sub_num: int, hidden_dim: int, attn_drop: float = 0.5):
        """
        多语义元路径融合层
        :param hidden_dim: 节点特征维度 d
        :param sub_num: 元路径数量 P
        :param attn_drop: 注意力dropout率
        """
        super().__init__()
        self.d = hidden_dim
        self.P = sub_num

        # 为每个元路径初始化特征变换器
        self.path_transforms = nn.ModuleList([
            nn.Sequential(
                nn.Linear(self.d, self.d),  # W_phi
                nn.Tanh()  # 激活函数
            ) for _ in range(self.P)
        ])

        # 每个元路径的重要性参数 δ_phi
        self.deltas = nn.ParameterList([
            nn.Parameter(torch.randn(self.d)) for _ in range(self.P)
        ])

        # 正则化组件
        self.dropout = nn.Dropout(attn_drop)

    def forward(self, embeds: list):
        """
        :param embeds: 元路径特征列表，每个元素形状为 (n, d)
        :return: 融合后的节点表示 (n, d)
        """
        assert len(embeds) == self.P, "输入元路径数量与sub_num不匹配"
        n_nodes = embeds[0].shape[0]

        # 阶段1：计算各路径重要性得分
        scores = []
        for i in range(self.P):
            # 特征变换: W_phi(z_phi) → (n, d)
            transformed = self.path_transforms[i](embeds[i])

            # 计算得分: δ_phi^T * tanh(W_phi z_phi)
            score = transformed @ self.deltas[i]  # (n, d) × (d,) → (n,)
            scores.append(score.unsqueeze(1))  # 转为列向量 (n, 1)

        # 拼接得分矩阵 → (n, P)
        score_matrix = torch.cat(scores, dim=1)
        score_matrix = self.dropout(score_matrix)

        # Softmax归一化 → (n, P)
        alpha = F.softmax(score_matrix, dim=1)

        # 阶段2：加权融合
        fused = sum(embeds[i] * alpha[:, i].unsqueeze(1) for i in range(self.P))
        return fused


class MEOW(nn.Module):
    def __init__(
            self,
            feats_dim_list: List[int],  # 各节点类型的特征维度列表 [作者dim, 论文dim, ...]
            sub_num: int,  # 元路径数量
            hidden_dim: int,  # 特征映射后的统一维度
            embed_dim: int,  # 最终节点嵌入维度
            tau: float,  # 对比损失温度系数（主）
            tau2: float,  # 对比损失温度系数（辅助）
            adjs: List[torch.Tensor],  # 元路径邻接矩阵列表（已归一化，形状为[N,N]）
            lam_proto: float,  # 原型对比损失权重
            dropout: float,  # Dropout概率（0表示禁用）
            dataset: str,  # 数据集名称（'dblp'或其他）
            pos_adj: 'scipy.sparse.coo_matrix',  # 正样本邻接矩阵（Scipy COO格式）
            g: DGLGraph,        # DGL图G，里面有邻接矩阵
            # 图编码器新增参数（需从外部传入）
            e_feat: torch.Tensor, # 一维边特征
            num_layers: int,  # 图编码器层数
            heads: int,  # 注意力头数
            edge_dim: int,  # 边特征维度
            num_etypes: int,  # 边类型总数
            feat_drop: float = 0.0,  # 特征Dropout概率
            attn_drop: float = 0.0,  # 注意力Dropout概率
            negative_slope: float = 0.2,  # LeakyReLU负斜率
            alpha: float = 0.2,  # GAT计算中的alpha参数
            use_batchnorm: bool = False,  # 是否使用BatchNorm
            # Transformer新增参数（需从外部传入）
            t_hops: int = 2,        # 处理的最大跳数
            t_num_heads: int = 8,   # Transformer中多头自主注意力的层数
            t_n_layers: int = 4     # Transformer的层数
    ):
        """MEOW模型：集成多源图编码的异构图对比学习框架

        核心结构：
        1. 特征映射层：将异构特征映射到统一空间
        2. 多路聚合器：基于元路径的内容/结构信息聚合
        3. 图编码器：带边类型感知的GAT编码层
        4. 对比学习模块：跨视图节点对比与原型对比
        """
        super(MEOW, self).__init__()
        self.sub_num = sub_num
        self.dataset = dataset
        self.tau = tau
        self.tau2 = tau2
        self.lam_proto = lam_proto
        self.pos_adj = pos_adj
        self.num_layers = num_layers
        self.e_feat = e_feat
        self.g = g
        self.heads = heads
        self.t_hops = t_hops
        self.t_num_heads = t_num_heads
        self.t_n_layers = t_n_layers
        self.hidden_dim = hidden_dim

        # 每层编码器的层数
        # num_heads = [heads] * num_layers  # 设置每一层的多头注意力头数，长度为 num_layers，每层头数为 heads

        # ----------------------
        # 图结构数据处理
        # ----------------------
        # 多图融合：平均多个元路径邻接矩阵（基础拓扑）
        self.adj = torch.stack(adjs).mean(axis=0)  # shape: [N, N]

        # ----------------------
        # 正则化配置
        # ----------------------
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        # ----------------------
        # 特征转换模块
        # ----------------------
        # 动态聚合器数量配置
        agg_num = 7 if dataset == 'dblp' else sub_num

        # 特征映射层（各类型节点独立MLP）
        self.fc_list = nn.ModuleList([
            nn.Linear(in_dim, hidden_dim, bias=True)
            for in_dim in feats_dim_list  # 输入维度对应各节点类型
        ])  # 输出维度统一为hidden_dim

        # ----------------------
        # 信息聚合模块
        # ----------------------
        # 多路线性聚合器（元路径级别）
        self.agg = nn.ModuleList([
            nn.Linear(hidden_dim, hidden_dim, bias=False)
            for _ in range(agg_num)
        ])

        # ----------------------
        # 编码与注意力模块
        # ----------------------
        # self.Encoder = GCN(
        #     input_dim =hidden_dim,
        #     hidden_dim=embed_dim,
        #     output_dim=embed_dim,
        #     dropout=dropout
        # )
        # self.att = Attention(
        #     hidden_dim=embed_dim,
        #     attn_drop=dropout
        # )
        self.project = nn.Linear(embed_dim, embed_dim)  # 投影到对比空间

        # 多跳Transformer编码模块 ========================================
        # 每个元路径对应一个Transformer编码器
        self.transformer_list = nn.ModuleList([
            TransformerModel(
                hops=t_hops,  # 处理的最大跳数
                input_dim=hidden_dim,  # 输入特征维度，现在的t_input_dim指的是目标类型的输入时的最初维度
                n_layers=t_n_layers,  # Transformer层数           # 基本5左右
                num_heads=t_num_heads,  # 多头注意力头数
                hidden_dim=self.hidden_dim,  # 隐藏层维度
                dropout_rate=dropout,  # Dropout率
                attention_dropout_rate=dropout
            ) for _ in range(sub_num)  # sub_num个元路径对应sub_num个Transformer
        ])

        # 注意力投影层（调整Transformer输出的维度）
        # self.att_embeddings_proj = nn.Linear(int(self.hidden_dim / 2), self.hidden_dim)
        # nn.init.xavier_normal_(self.att_embeddings_proj.weight, gain=1.414)

        # 语义注意力层（融合不同元路径的表示）
        self.sematic_attention = Attentionl(
            sub_num=sub_num,
            hidden_dim=self.hidden_dim,
            attn_drop=dropout
        )


        # ----------------------
        # 图编码器（GAT with Edge Features）
        # ----------------------
        self.graph_gat_layers = nn.ModuleList()
        self.activation = F.elu  # 激活函数

        # for layer in range(0, num_layers):
        #     self.graph_gat_layers.append(
        #         myGATConv(
        #             edge_feats=edge_dim,
        #             num_etypes=num_etypes,
        #             in_feats=hidden_dim,  # 多头拼接
        #             out_feats=hidden_dim // self.heads,
        #             num_heads=self.heads,
        #             feat_drop=feat_drop,
        #             attn_drop=attn_drop,
        #             negative_slope=negative_slope,
        #             residual=False,  # 隐藏层启用残差
        #             activation=self.activation,
        #             alpha=alpha,
        #             use_batchnorm=use_batchnorm
        #         )
        #     )

        for layer in range(0, num_layers):
            self.graph_gat_layers.append(
                myGATConv(
                    in_feats=hidden_dim,
                    out_feats=hidden_dim,
                    num_heads=self.heads,
                    num_etypes=num_etypes,
                    feat_drop=feat_drop,
                    attn_drop=attn_drop,
                    alpha=alpha
                )
            )
        
    def forward(self, feats, adjs_norm):
        """
        前向传播过程，计算对比学习损失与原型损失

        :param feats: list[tensor] - 各类型节点的原始特征矩阵列表
        :param adjs_norm: list[tensor] - 归一化后的元路径邻接矩阵列表，元路径邻接矩阵进行GCN式的归一化 A' = D^{-1/2} (A) D^{-1/2}

        :return: tensor - 总损失值（对比损失 + 原型损失）
        """


        # 投影
        projection_feat_list = self.projection(feats)

        # K-hop传播后的特征 每个张量的形状是(N, K+1, d)
        multi_hop_features = [re_featuresv2(adj_n, projection_feat_list[0], self.t_hops) for adj_n in adjs_norm]


        # 新增多跳Transformer编码 =========================================
        z_mp_list = []
        for i in range(len(multi_hop_features)):  # 遍历每个元路径
            # 通过对应Transformer并调整维度
            trans_out = self.transformer_list[i](multi_hop_features[i])
            # proj_out = self.att_embeddings_proj(trans_out)
            z_mp_list.append(trans_out)


        # 语义注意力融合（加权平均不同元路径的表示）
        z_transformer = self.sematic_attention(z_mp_list)


        # 新增的图编码器的代码
        x = torch.cat(projection_feat_list, 0)  # 拼接    所有类型节点的数量 * 隐藏层维度
        node_sum = x.size(0)        # 节点数量
        for l in range(self.num_layers):
            x = self.graph_gat_layers[l](self.g, x, self.e_feat)
            z = x.view(node_sum, -1)    # 图编码器的最终嵌入
            x = self.dropout(z)

        z1 = z[:feats[0].shape[0], :]           # 主节点特征
        # 与第四章比较时做出的修改
        # self.z_pos = z

        # 计算损失
        loss = self.contrast_loss(z1, z_transformer)
        print('total loss: %f' % loss)
        return loss

    def contrast_loss(self, z1, z_transformer):

        # 投影到对比空间
        z2 = F.tanh(self.project(z1))
        # L2归一化（用于余弦相似度计算）
        z2 = F.normalize(z2, dim=1)

        # 投影到对比空间
        z_transformer_2 = F.tanh(self.project(z_transformer))
        # L2归一化（用于余弦相似度计算）
        z_transformer_2 = F.normalize(z_transformer_2, dim=1)

        # 总损失函数
        loss = total_loss(z2, z_transformer_2, self.pos_adj, self.tau)
        # 与第四章比较时需要做出的修改
        self.z_pos = z_transformer

        # 消融元路径视图
        # loss = xiaorong_total_loss(z1, self.pos_adj, self.tau)
        # self.z_pos = z1

        # 消融关系视图
        # loss = xiaorong_total_loss(z_transformer_2, self.pos_adj, self.tau)
        # self.z_pos = z_transformer


        return loss



    def projection(self, feats):
        # 投影
        # 投影后的特征矩阵列表
        projection_feat_list = []

        for i in range(0,len(feats)):
            h_zzz = F.elu(self.dropout(self.fc_list[i](feats[i])))
            projection_feat_list.append(h_zzz)

        return projection_feat_list


    def get_embeds(self):

        # # 元路径邻接矩阵存储
        # A = self.original_metaPath_adjs.numpy()  # 将PyTorch张量转回numpy数组
        # A = np.where(A > 0, 1, 0)  # 二值化处理（根据实际需求调整阈值）
        # x, y = np.nonzero(A)
        # value = np.ones(len(x))  # 直接生成全1数组，避免循环
        # metapath_matrix = sp.coo_matrix((value, (x, y)), shape=A.shape)
        # sp.save_npz("../data/" + self.dataset + "/final_meta_path.npz", metapath_matrix)
        return self.z_pos.detach()
