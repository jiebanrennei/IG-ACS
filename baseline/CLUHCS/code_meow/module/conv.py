"""Torch modules for graph attention networks(GAT)."""
# pylint: disable= no-member, arguments-differ, invalid-name
import torch as th
from torch import nn

from dgl import function as fn
from dgl.nn.pytorch import edge_softmax
import torch.nn.functional as F
from dgl._ffi.base import DGLError
from dgl.nn.pytorch.utils import Identity
from dgl.utils import expand_as_pair


class myGATConv(nn.Module):
    """严格符合论文公式的语义注意力GAT层"""

    def __init__(self,
                 in_feats,          # 输入维度
                 out_feats,         # 输出维度
                 num_heads,         # 头数
                 num_etypes,        # 边类型数
                 feat_drop=0.,
                 attn_drop=0.,
                 alpha=0.2,
                 residual=True):
        super().__init__()
        # 维度注释初始化
        self.num_heads = num_heads  # 注意力头数 H
        self.out_feats = out_feats // num_heads  # 每头特征维度 d = out_feats / H

        # 节点特征投影 (公式中的W)
        self.fc = nn.Linear(in_feats, num_heads * self.out_feats)  # 输入: (N, in_feats) → 输出: (N, H*d)

        # 边类型处理 (公式中的W_e)
        self.fc_edge = nn.Embedding(num_etypes, num_heads * self.out_feats)  # 输入: (E,) → 输出: (E, H*d)

        # 注意力参数 (公式中的a^T)
        self.attn = nn.Parameter(th.FloatTensor(1, num_heads, 3 * self.out_feats))  # 形状: (1, H, 3d)

        # 残差连接
        self.res_fc = nn.Linear(in_feats,
                                num_heads * self.out_feats) if residual else None  # 输入: (N, in_feats) → 输出: (N, H*d)

        # Dropout层
        self.feat_drop = nn.Dropout(feat_drop)
        self.attn_drop = nn.Dropout(attn_drop)

        # 激活函数
        self.leaky_relu = nn.LeakyReLU(alpha)
        self.reset_parameters()

    def reset_parameters(self):
        """参数初始化"""
        gain = nn.init.calculate_gain('leaky_relu')
        nn.init.xavier_normal_(self.fc.weight, gain=gain)
        nn.init.xavier_normal_(self.fc_edge.weight, gain=gain)
        nn.init.xavier_normal_(self.attn, gain=gain)
        if self.res_fc is not None:
            nn.init.xavier_normal_(self.res_fc.weight, gain=gain)

    def concat_features(self, edges):
        """将源节点、目标节点和边特征拼接"""
        return {
            'concat': th.cat([
                edges.src['h_src'],  # 源节点特征 (E, H, d)
                edges.dst['h_dst'],  # 目标节点特征 (E, H, d)
                edges.data['e']  # 边特征 (E, H, d)
            ], dim=-1)  # 拼接后维度 (E, H, 3d)
        }

    def forward(self, graph, feat, etype_ids):
        with graph.local_scope():
            #######################################
            # 1. 节点特征处理
            #######################################
            # 输入特征: (N, in_feats)
            feat = self.feat_drop(feat)  # 维度保持不变

            # 节点特征投影 → (N, H*d)
            h = self.fc(feat)

            # 重塑为多头格式 → (N, H, d)
            h = h.view(-1, self.num_heads, self.out_feats)

            #######################################
            # 2. 边特征处理
            #######################################
            # 输入边类型索引: (E,)
            e = self.fc_edge(etype_ids)  # 边类型嵌入 → (E, H*d)

            # 重塑为多头格式 → (E, H, d)
            e = e.view(-1, self.num_heads, self.out_feats)

            #######################################
            # 3. 特征拼接（公式中的[Wh_i || Wh_j || W_e e_ij]）
            #######################################
            # 将节点特征存入图结构
            graph.srcdata['h_src'] = h  # 源节点特征 (N, H, d)
            graph.dstdata['h_dst'] = h  # 目标节点特征 (N, H, d)
            graph.edata['e'] = e  # 边特征 (E, H, d)

            # 拼接源节点和目标节点特征 → (E, H, 2d)
            # 使用 lambda 函数手动拼接源节点和目标节点特征
            graph.apply_edges(self.concat_features)
            concat_features = graph.edata['concat']  # 直接获取拼接后的特征
            # graph.apply_edges(fn.u_concat_v('h_src', 'h_dst', 'concat'))

            # 拼接边特征 → 最终维度 (E, H, 3d)
            # concat_features = th.cat([
            #     graph.edata['concat'],  # (E, H, 2d)
            #     graph.edata['e']  # (E, H, d)
            # ], dim=-1)

            #######################################
            # 4. 注意力计算（公式3）
            #######################################
            # 计算注意力得分 → (E, H)
            attn_score = (concat_features * self.attn).sum(dim=-1)

            # 应用LeakyReLU → 维度保持 (E, H)
            attn_score = self.leaky_relu(attn_score)

            # 注意力归一化 → (E, H)
            attn_weights = edge_softmax(graph, attn_score)
            attn_weights = self.attn_drop(attn_weights)

            #######################################
            # 5. 消息传递（公式4）
            #######################################
            # 调整注意力权重维度 → (E, H, 1)
            graph.edata['attn'] = attn_weights.unsqueeze(-1)

            # 消息生成与聚合
            graph.update_all(
                # 消息生成：源节点特征 × 注意力权重
                # 输入: h_src (N, H, d), attn (E, H, 1)
                # 输出: m (E, H, d)
                fn.u_mul_e('h_src', 'attn', 'm'),

                # 消息聚合：按目标节点求和
                # 输入: m (E, H, d)
                # 输出: h (N, H, d)
                fn.sum('m', 'h')
            )

            # 重塑输出维度 → (N, H*d)
            h = graph.dstdata['h'].view(-1, self.num_heads * self.out_feats)

            #######################################
            # 6. 残差连接
            #######################################
            if self.res_fc is not None:
                # 残差投影 → (N, H*d)
                res = self.res_fc(feat)
                # 残差相加 → (N, H*d)
                h = h + res
            h = F.elu(h)  # 维度保持 [N, H*d]
            return h

# # pylint: enable=W0235
# class myGATConv(nn.Module):
#     """
#     Adapted from
#     https://docs.dgl.ai/_modules/dgl/nn/pytorch/conv/gatconv.html#GATConv
#     """
#     def __init__(self,
#                  edge_feats,        # 边特征维度
#                  num_etypes,        # 边的类型数量
#                  in_feats,          # 输入特征的维度
#                  out_feats,         # 输出特征的维度
#                  num_heads,         # 注意力头的数量
#                  feat_drop=0.,      # 特征dropout比例
#                  attn_drop=0.,      # 注意力dropout比例
#                  negative_slope=0.2,    # Leaky ReLU的负斜率
#                  residual=False,        # 是否使用残差连接
#                  activation=None,       # 激活函数
#                  allow_zero_in_degree=False,    # 是否允许零入度节点
#                  bias=True,                     # 是否使用偏置
#                  alpha=0.,
#                  use_batchnorm=False,  # TODO: cgx
#                  ):
#         super(myGATConv, self).__init__()
#         self._edge_feats = edge_feats
#         self._num_heads = num_heads
#         self._in_src_feats, self._in_dst_feats = expand_as_pair(in_feats)   # 输入特征维度
#         self._out_feats = out_feats
#         self._allow_zero_in_degree = allow_zero_in_degree
#         # 初始化BatchNorm层
#         self.use_batchnorm = use_batchnorm  # TODO: cgx
#         self.edge_emb = nn.Embedding(num_etypes, edge_feats)    # 边类型嵌入
#
#         # 根据输入特征维度是否为元组来选择不同的线性变换
#         if isinstance(in_feats, tuple):
#             self.fc_src = nn.Linear(
#                 self._in_src_feats, out_feats * num_heads, bias=False)
#             self.fc_dst = nn.Linear(
#                 self._in_dst_feats, out_feats * num_heads, bias=False)
#         else:
#             self.fc = nn.Linear(
#                 self._in_src_feats, out_feats * num_heads, bias=False)
#
#         # 边特征的线性变换
#         self.fc_e = nn.Linear(edge_feats, edge_feats * num_heads, bias=False)         # 边的特征维度8 ->  边的特征维度8 * 注意力头数8
#
#         # 初始化注意力权重
#         self.attn_l = nn.Parameter(th.FloatTensor(size=(1, num_heads, out_feats)))
#         self.attn_r = nn.Parameter(th.FloatTensor(size=(1, num_heads, out_feats)))
#         self.attn_e = nn.Parameter(th.FloatTensor(size=(1, num_heads, edge_feats))) # 边特征的注意力权重
#         # Dropout 层
#         self.feat_drop = nn.Dropout(feat_drop)
#         self.attn_drop = nn.Dropout(attn_drop)
#         # Leaky ReLU 激活函数
#         self.leaky_relu = nn.LeakyReLU(negative_slope)
#
#         # 残差连接
#         if residual:
#             if self._in_dst_feats != out_feats:     # 如果输入输出特征维度不相同，则需要线性变换
#                 self.res_fc = nn.Linear(
#                     self._in_dst_feats, num_heads * out_feats, bias=False)
#             else:
#                 self.res_fc = Identity()            # 如果维度相同，使用Identity作为残差
#         else:
#             self.register_buffer('res_fc', None)    # 不使用残差时注册空的缓冲区
#
#         self.reset_parameters()                 # 重置参数
#         self.activation = activation            # 设置激活函数
#         self.bias = bias                        # 偏置标志
#         if bias:
#             self.bias_param = nn.Parameter(th.zeros((1, num_heads, out_feats)))     # 偏置参数
#         self.alpha = alpha
#         # 如果启用批归一化，则初始化BatchNorm层
#         if use_batchnorm:  # TODO: cgx
#             self.batch_norm_layer = nn.BatchNorm1d(self._num_heads)
#             # self.batch_norm_layer = nn.ModuleList([nn.BatchNorm1d(self._out_feats) for _ in range(self._num_heads)])
#
#     def reset_parameters(self):
#         gain = nn.init.calculate_gain('relu')
#         if hasattr(self, 'fc'):
#             nn.init.xavier_normal_(self.fc.weight, gain=gain)
#         else:
#             nn.init.xavier_normal_(self.fc_src.weight, gain=gain)
#             nn.init.xavier_normal_(self.fc_dst.weight, gain=gain)
#         nn.init.xavier_normal_(self.attn_l, gain=gain)
#         nn.init.xavier_normal_(self.attn_r, gain=gain)
#         nn.init.xavier_normal_(self.attn_e, gain=gain)
#         if isinstance(self.res_fc, nn.Linear):
#             nn.init.xavier_normal_(self.res_fc.weight, gain=gain)
#         nn.init.xavier_normal_(self.fc_e.weight, gain=gain)
#
#     def set_allow_zero_in_degree(self, set_value):
#         self._allow_zero_in_degree = set_value
#
#     def forward(self, graph, feat, e_feat, res_attn=None):
#         # feat 节点特征
#         # e_feat 一维边特征，其实是边的类别
#         with graph.local_scope():       # 使用局部作用域来管理图数据，避免图的永久修改
#             # 检查图中是否有零入度的节点
#             if not self._allow_zero_in_degree:
#                 if (graph.in_degrees() == 0).any():
#                     raise DGLError('There are 0-in-degree nodes in the graph, '
#                                    'output for those nodes will be invalid. '
#                                    'This is harmful for some applications, '
#                                    'causing silent performance regression. '
#                                    'Adding self-loop on the input graph by '
#                                    'calling `g = dgl.add_self_loop(g)` will resolve '
#                                    'the issue. Setting ``allow_zero_in_degree`` '
#                                    'to be `True` when constructing this module will '
#                                    'suppress the check and let the code run.')
#
#             # 如果输入特征是元组，表示源节点和目标节点的特征不同
#             if isinstance(feat, tuple):
#                 h_src = self.feat_drop(feat[0])
#                 h_dst = self.feat_drop(feat[1])
#                 if not hasattr(self, 'fc_src'):
#                     self.fc_src, self.fc_dst = self.fc, self.fc
#                 feat_src = self.fc_src(h_src).view(-1, self._num_heads, self._out_feats)
#                 feat_dst = self.fc_dst(h_dst).view(-1, self._num_heads, self._out_feats)
#             else:
#                 h_src = h_dst = self.feat_drop(feat)
#                 feat_src = feat_dst = self.fc(h_src).view(
#                     -1, self._num_heads, self._out_feats)
#                 # feat_src: (n, _num_heads, _out_feats)
#                 # feat_dst: (n, _num_heads, _out_feats)
#
#                 if graph.is_block:       # 如果是块图（用于图神经网络中的Mini-batch），对目标节点特征进行调整
#                     feat_dst = feat_src[:graph.number_of_dst_nodes()]       # feat_dst: (n_dst, _num_heads, _out_feats)
#
#             # 对边特征进行嵌入和转换
#             e_feat = self.edge_emb(e_feat)
#             e_feat = self.fc_e(e_feat).view(-1, self._num_heads, self._edge_feats)
#             # e_feat: (num_edges, _num_heads, _edge_feats)
#
#
#             ee = (e_feat * self.attn_e).sum(dim=-1).unsqueeze(-1)   # 计算边特征和注意力权重的乘积 ee: (num_edges, _num_heads, 1)
#             el = (feat_src * self.attn_l).sum(dim=-1).unsqueeze(-1) # el: (n_src, _num_heads, 1)
#             er = (feat_dst * self.attn_r).sum(dim=-1).unsqueeze(-1)
#
#             # 将计算得到的特征更新到图的节点和边数据中
#             graph.srcdata.update({'ft': feat_src, 'el': el})
#             graph.dstdata.update({'er': er})
#             graph.edata.update({'ee': ee})
#
#             # 计算边的加权值，并应用加法操作
#             graph.apply_edges(fn.u_add_v('el', 'er', 'e'))       # e: (num_edges, _num_heads, 1)
#             # 使用LeakyReLU激活函数处理边的加权结果
#             e = self.leaky_relu(graph.edata.pop('e')+graph.edata.pop('ee'))
#
#             # compute softmax       # 对边的加权结果应用softmax操作，计算注意力权重        # a: (num_edges, _num_heads)
#             graph.edata['a'] = self.attn_drop(edge_softmax(graph, e))
#
#             # 如果传入了残差注意力，则将其与当前的注意力值结合
#             if res_attn is not None:
#                 graph.edata['a'] = graph.edata['a'] * (1-self.alpha) + res_attn * self.alpha
#
#             # message passing    # 图的消息传递过程，计算每个节点的新特征
#             graph.update_all(fn.u_mul_e('ft', 'a', 'm'),            # 将节点特征和注意力权重相乘，作为消息
#                              fn.sum('m', 'ft'))                     # 对消息进行求和，得到目标节点的特征
#             rst = graph.dstdata['ft']
#             # rst: (n_dst, _num_heads, _out_feats)
#
#             # residual      # 如果存在残差连接，将源节点特征加到结果上
#             if self.res_fc is not None:
#                 resval = self.res_fc(h_dst).view(h_dst.shape[0], -1, self._out_feats)       # 残差连接的全连接层
#                 rst = rst + resval                                                          # 将残差值加到目标节点特征上
#             # bias  # 如果存在偏置项，将其加到结果中
#             if self.bias:
#                 rst = rst + self.bias_param
#
#             # 使用BatchNorm层（如果启用）
#             if self.use_batchnorm:          # 如果启用了BatchNorm层，则对结果应用BatchNorm
#                 rst = self.batch_norm_layer(rst)            # rst: (n_dst, _num_heads, _out_feats)
#                 # rst = self.batch_norm_layer(rst.view(-1, self._out_feats)).view(-1, self._num_heads, self._out_feats)
#                 # for i in range(self._num_heads):
#                 #     # reshape data to [num_nodes, feature_dim] for each attention head
#                 #     rst[:, i, :] = self.batch_norm_layer[i](rst[:, i, :])
#
#             # activation    # 如果启用了激活函数，则对结果应用激活函数
#             if self.activation:
#                 rst = self.activation(rst)
#             return rst, graph.edata.pop('a').detach()            # 返回最终的节点特征和边的注意力权重（将其detach避免梯度传播）
#
