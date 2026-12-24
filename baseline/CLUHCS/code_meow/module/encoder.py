# -*- coding: utf-8 -*-
"""
Created on Wed Feb 23 20:49:35 2022

@author: JasonYu
"""
import math
import torch
import torch.nn as nn


class GraphConv(nn.Module):
    """实现基本的图卷积层（类似GCN）

    数学表达式：H^{(l+1)} = σ(A · H^{(l)} · W)
    其中A为归一化的邻接矩阵，σ为激活函数，W为可学习参数

    Attributes:
        weight (nn.Parameter): 可学习的权重矩阵 (input_dim, output_dim)
        gc_drop (nn.Module):   Dropout层（若启用）
        act (nn.Module):       激活函数（默认PReLU）
    """
    def __init__(self, input_dim, output_dim, gc_drop):
        """
        :param input_dim:  输入特征维度
        :param output_dim: 输出特征维度
        :param gc_drop:    Dropout概率（0表示禁用）
        """
        super(GraphConv, self).__init__()

        # 初始化可学习权重矩阵
        weight = nn.Parameter(torch.FloatTensor(input_dim, output_dim))
        self.weight = self.reset_parameters(weight)

        # 配置Dropout层
        if gc_drop:
            self.gc_drop = nn.Dropout(gc_drop)
        else:
            self.gc_drop = lambda x: x

        # 使用PReLU作为默认激活函数（可被forward参数覆盖）
        self.act = nn.PReLU()

    def reset_parameters(self, weight):
        """Xavier风格的均匀分布初始化"""
        stdv = 1. / math.sqrt(weight.size(1))
        weight.data.uniform_(-stdv, stdv)
        return weight

    def forward(self, x, adj, activation=None):
        """
        前向传播过程

        :param x:      输入节点特征矩阵 (num_nodes, input_dim)
        :param adj:    稀疏邻接矩阵 (num_nodes, num_nodes)
        :param activation: 自定义激活函数（可选）

        :return:       输出节点嵌入 (num_nodes, output_dim)

        计算步骤：
        1. 特征变换：x_hidden = x · W
        2. 邻居聚合：x = A · x_hidden
        3. 激活函数：output = σ(x)
        """

        # 特征线性变换 + Dropout
        x_hidden = self.gc_drop(torch.mm(x, self.weight))       # (n, input_dim) -> (n, output_dim)

        # 稀疏矩阵乘法实现邻居聚合（等价于邻接矩阵乘以特征矩阵）
        # 此处adj应为归一化的稀疏矩阵（如对称归一化的邻接矩阵）
        x = torch.spmm(adj, x_hidden)           # (n, n) * (n, output_dim) -> (n, output_dim)

        # 应用激活函数（允许外部指定）
        if activation is None:
            outputs = self.act(x)
        else:
            outputs = activation(x)
        return outputs


class GCN(nn.Module):
    """
    两层图卷积网络（GCN）模型
    数学表达式：
    Z = GCN(X, A) = LayerNorm(
        GConv2( ReLU(GConv1(X, A)), A )
    )

    Attributes:
        gc1 (GraphConv): 第一层图卷积（含激活函数）
        gc2 (GraphConv): 第二层图卷积（无激活函数）
    """
    def __init__(self, input_dim, hidden_dim, output_dim, dropout=0.2):
        """
        :param input_dim:  输入特征维度
        :param hidden_dim: 隐藏层维度
        :param output_dim: 输出层维度
        :param dropout:    Dropout概率（默认0.2）
        """
        super(GCN, self).__init__()
        # 构建两层图卷积网络
        self.gc1 = GraphConv(input_dim, hidden_dim, dropout)        # 含激活函数
        self.gc2 = GraphConv(hidden_dim, output_dim, dropout)       # 无激活函数

    def forward(self, feat, adj):
        """
        前向传播过程

        :param feat: 输入节点特征矩阵 (num_nodes, input_dim)
        :param adj:  稀疏邻接矩阵 (num_nodes, num_nodes)

        :return: 标准化后的节点嵌入 (num_nodes, output_dim)

        计算步骤：
        1. 第一层GConv：hidden = σ(A · (X·W1))
        2. 第二层GConv：Z = A · (hidden·W2)
        3. LayerNorm标准化
        """

        # 第一层图卷积（含激活函数）
        hidden = self.gc1(feat, adj)

        # 第二层图卷积（禁用激活函数，通过lambda返回原始输出）
        Z = self.gc2(hidden, adj, activation=lambda x: x)           # (n, hidden_dim) -> (n, output_dim)

        # 应用无参数LayerNorm（不包含可学习的缩放/平移参数）
        layernorm = nn.LayerNorm(Z.size(), eps=1e-05, elementwise_affine=False)
        outputs = layernorm(Z)
        return outputs

class Attention(nn.Module):
    """多头注意力聚合层（用于多视图/多跳特征融合）

    输入多个特征嵌入，计算注意力权重后加权求和。
    数学表达式：
        beta_i = softmax(att · tanh(W·h_i).mean())
        output = Σ (beta_i * h_i)

    Attributes:
        fc (nn.Linear):    特征变换层
        att (nn.Parameter): 可学习的注意力向量
        softmax (nn.Module): 归一化权重
    """
    def __init__(self, hidden_dim, attn_drop=0):
        """
         :param hidden_dim: 输入特征维度（所有嵌入需同维度）
         :param attn_drop: 注意力权重Dropout概率（默认0禁用）
         """
        super(Attention, self).__init__()
        # 特征变换层（将输入映射到注意力空间）
        self.fc = nn.Linear(hidden_dim, hidden_dim, bias=True)
        nn.init.xavier_normal_(self.fc.weight, gain=1.414)      # 适配Tanh的权值初始化

        self.tanh = nn.Tanh()                                   # 非线性激活

        # 可学习的注意力向量（用于计算各嵌入的权重）
        self.att = nn.Parameter(torch.empty(
            size=(1, hidden_dim)), requires_grad=True)
        nn.init.xavier_normal_(self.att.data, gain=1.414)

        # 权重归一化层（需注意未指定dim可能导致的问题）
        self.softmax = nn.Softmax()

        # 注意力权重Dropout
        if attn_drop:
            self.attn_drop = nn.Dropout(attn_drop)
        else:
            self.attn_drop = lambda x: x

    def forward(self, embeds):
        """
        :param embeds: 多个嵌入的列表 [h1, h2, ...], 每个h_i形状：(N, hidden_dim)
        :return: 加权聚合后的嵌入 (N, hidden_dim)
        """
        beta = []
        # 应用Dropout到注意力向量（每次forward随机丢弃部分维度）
        attn_curr = self.attn_drop(self.att)  # (1, hidden_dim)

        # 计算每个嵌入的注意力得分
        for embed in embeds:
            # MLP + 平均池化
            sp = self.tanh(self.fc(embed)).mean(dim=0)      # (N, hidden_dim) -> (hidden_dim,)
            # 标量列表    计算得分：(1, hidden_dim) @ (hidden_dim, 1) -> 标量
            beta.append(attn_curr.matmul(sp.t()))

        # 拼接所有得分并归一化
        beta = torch.cat(beta, dim=-1).view(-1)     # (K,) K为嵌入数量，即元路径数量
        beta = self.softmax(beta)                   # 权重归一化（建议显式dim=0）

        # 加权求和聚合
        z_mp = 0
        for i in range(len(embeds)):
            z_mp += embeds[i]*beta[i]
        return z_mp