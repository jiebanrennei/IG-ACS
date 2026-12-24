# 基础数学运算和深度学习框架
import torch
import torch.nn.functional as F  # 包含激活函数和相似度计算

# 稀疏矩阵处理（用于pos_adj参数）
from scipy.sparse import coo_matrix

# 高效张量散射操作（处理节点分组计算）
from torch_scatter import scatter_mean

# 类型标注支持（可选但推荐）
from typing import Optional, Tuple
# from .cluster import *

# def InfoNce(z_tar, z, cluster_result, num_clusters, tau):
#     """改进的InfoNCE对比损失，结合聚类结构抑制假阴性样本
#
#     数学形式：L = 1/(|V|) ∑_(x_i∈V) L_i^con
#     特点：通过聚类信息降低同簇样本作为负对的惩罚（类似ProtoNCE）
#
#     :param z_tar: 锚点特征矩阵 (N, D) 目标视图特征
#     :param z: 对比特征矩阵 (N, D) 源视图特征
#     :param cluster_result: 包含多尺度聚类结果的字典
#     :param num_clusters: 各尺度聚类数量列表（如[100,200]）
#     :param tau: 温度系数，控制分布平滑度
#     :return: 改进后的对比损失值
#
#     核心思想：若两个样本属于同簇（任意尺度），降低其作为负对的贡献
#     """
#
#     # ========== 计算全量样本相似度矩阵 ========== #
#     # 计算锚点特征与对比特征间的余弦相似度（缩放后取指数）
#     dots = torch.exp(torch.mm(z_tar, z.t()) / tau)      # (N, N)
#     # 提取对角线元素（正样本对的相似度）
#     z_min = torch.diag(dots)                            # (N,)
#
#     # ========== 构建聚类感知的权重矩阵 ========== #
#     # 获取多尺度聚类分配结果（假设cluster_result包含多个尺度的聚类）
#     im2cluster = cluster_result['im2cluster']       # [尺度1的分配, （n,）...] 各个节点所属聚类的ID
#     im2cluster = torch.stack(im2cluster)            # (K_scale, N) K_scale为聚类尺度数
#
#
#     k_times = len(num_clusters)         # 聚类尺度数量
#     N = z_tar.size(0)                   # 节点数量
#
#     # 构建一个(N,N)的权值矩阵，值是聚类尺度数量
#     weight = torch.ones([N,N]).cuda() * k_times
#
#     # 遍历每个聚类尺度
#     for i in range(k_times):
#         node_idx = torch.range(0,N-1).long().cuda()         # 样本索引 [0,1,...,N-1]
#         cluster_idx = im2cluster[i]      # 当前尺度的簇分配结果       (N,) 每个节点的簇ID
#
#         # 构建节点-簇的稀疏关联矩阵（One-Hot编码）
#         idx = torch.stack((node_idx, cluster_idx),0)            # (2, N) COO格式坐标
#         data = torch.ones(N).cuda()                             # (N,) 值是1
#         coo_i = torch.sparse_coo_tensor(idx, data, [N,num_clusters[i]])     # 构建稀疏矩阵        形状(N, 聚类数量)
#         # 计算同簇次数。same_cluster_mask = torch.mm(coo_i, coo_i.to_dense().t())计算同簇样本掩码矩阵：若样本i,j在同簇则mask[i,j]=1     (N,N)
#         # 更新权重矩阵：若样本对在同簇，权重减1（不同尺度叠加）
#         weight = weight - torch.mm(coo_i, coo_i.to_dense().t())     # 最终权重=尺度数 - 同簇次数
#
#     # ========== 应用权重调整相似度矩阵 ========== #
#     # 调整后的相似度：同簇样本对的相似度会被抑制
#     dots = torch.mul(dots,weight)   # (N, N) 元素级乘法，加上权值
#
#     # ========== 损失计算 ========== #
#     nominator = z_min                           # 分子：正样本对相似度 (N,)
#     denominator = dots.mean(axis=1) * N         # 分母：加权负样本相似度之和的近似
#     # 计算对比损失（带权重调整的InfoNCE）
#     loss = ((-1) * (torch.log(nominator / denominator))).mean()
#     return loss


# def HEATSLoss(z1, z2, M, tau) -> torch.Tensor:
#     """
#     对称对比损失函数
#
#     参数类型说明:
#     :param z1: 增强视图1特征, 形状 (N, D), dtype=float32
#     :param z2: 增强视图2特征, 形状 (N, D), dtype=float32
#     :param M: 亲和矩阵, 形状 (N, N)
#     :param tau: 温度系数, 标量值, dtype=float
#
#     返回:
#     :return: 标量损失值, dtype=float32
#     """
#     M_tensor = torch.from_numpy(M).type(torch.float32).to(z1.device)
#
#     # 双向计算损失（交换视图，转置亲和矩阵保持语义一致）
#     loss_forward = compute_single_loss(z1, z2, M_tensor, tau)
#     loss_backward = compute_single_loss(z2, z1, M_tensor.T, tau)  # M转置处理反向计算
#     return (loss_forward + loss_backward) / 2
#
# def compute_single_loss(z_tar: torch.Tensor,
#                         z_src: torch.Tensor,
#                         M: torch.Tensor,
#                         tau: float) -> torch.Tensor:
#     """
#     计算单方向HEATS对比损失 (严格对应图片公式)
#
#     参数类型说明:
#     :param z_tar: 目标视图特征矩阵, 形状 (N, D), dtype=float32
#     :param z_src: 源视图特征矩阵, 形状 (N, D), dtype=float32
#     :param M: 亲和矩阵, 形状 (N, N), 非负值, dtype=float32
#     :param tau: 温度系数, 标量值, dtype=float
#
#     返回:
#     :return: 标量损失值, dtype=float32
#     """
#     N = z_tar.size(0)
#
#     # ===== 关键修正点 ===== #
#     # 原代码错误：负样本第二项误用 m_{v,t} 作为权重（图片公式无此权重）
#     # 现严格按图片公式实现：exp(h_v·h̃_t/τ) + exp(h_v·h_t/τ)
#
#     # ========== 计算相似度矩阵 ========== #
#     sim_orig = torch.mm(z_tar, z_src.t()) / tau  # (N, N) 原始视图间相似度
#     sim_aug = torch.mm(z_tar, z_tar.t()) / tau  # (N, N) 增强视图自相似度
#
#     # ========== 正样本计算 (与图片公式一致无需修改) ========== #
#     pos_self = torch.exp(torch.diag(sim_orig))  # 对角线元素 exp(h_v·h̃_v/τ)
#     mask_pos = (M > 0)  # 正样本掩码
#     pos_M = (M * torch.exp(sim_orig)) * mask_pos  # 带权正样本 ∑m_{v,u}exp(h_v·h_u/τ)
#     po_v = pos_self + pos_M.sum(dim=1)  # (N,)
#
#     # ========== 负样本计算 (关键修正部分) ========== #
#     # 负样本掩码：t ∈ N_v^M = V \ (P_v^M ∪ {v})
#     mask_neg = (M == 0) & (~torch.eye(N, dtype=bool, device=M.device))
#
#     # 第一项：∑ exp(h_v·h̃_t/τ) （使用增强表示）
#     neg_aug = torch.exp(sim_aug) * mask_neg  # 对应图片公式第一求和项
#     neg_aug_sum = neg_aug.sum(dim=1)  # (N,)
#
#     # 第二项：∑ exp(h_v·h_t/τ) （原始表示，无权重！）
#     neg_orig = torch.exp(sim_orig) * mask_neg  # 修正点：移除 M 的权重
#     neg_orig_sum = neg_orig.sum(dim=1)  # (N,)
#
#     ne_v = neg_aug_sum + neg_orig_sum  # 严格对应图片公式
#
#     # ========== 损失计算 ========== #
#     loss = (-torch.log(po_v / (po_v + ne_v))).mean()
#     return loss

def total_loss(z1: torch.Tensor,
               z2: torch.Tensor,
               pos_adj: coo_matrix,
               tau: float = 0.8,
               lambda_: float = 1,
               alpha: float = 1) -> torch.Tensor:
    # 转换正样本索引到PyTorch张量
    rows = torch.tensor(pos_adj.row, dtype=torch.long, device=z1.device)
    cols = torch.tensor(pos_adj.col, dtype=torch.long, device=z1.device)
    N = z1.size(0)

    # ========== 视图内对比损失 ========== #
    def intra_view_loss(z_src: torch.Tensor, z_tar: torch.Tensor) -> torch.Tensor:
        """计算视图内对比损失，对应公式(3-16)/(3-17)"""
        # 相似度矩阵 [N, N]
        sim = torch.mm(z_src, z_tar.t()) / tau
        # 分母对数项 log(Σ_t exp(sim[i][t])) [N]
        log_denominator = torch.logsumexp(sim, dim=1)
        # 分子项 sim[i][j] [num_edges]
        nume = sim[rows, cols]
        # 单个损失项 log_denominator[i] - nume[i][j] [num_edges]
        losses = -(nume - log_denominator[rows])
        # 按节点i分组求均值后求和 [N] → 标量
        return scatter_mean(losses, rows, dim_size=N).mean()

    # 关系视图内和元路径视图内损失
    L_intra_sv = intra_view_loss(z1, z1)
    L_intra_hv = intra_view_loss(z2, z2)
    L_intra = 0.5 * (L_intra_sv + L_intra_hv)

    # ========== 视图间对比损失 ========== #
    def inter_view_loss(z_src: torch.Tensor, z_tar: torch.Tensor) -> torch.Tensor:
        """计算视图间对比损失，对应公式(3-19)/(3-20)"""
        # 与intra_view_loss逻辑一致，但z_src和z_tar为不同视图
        sim = torch.mm(z_src, z_tar.t()) / tau
        log_denominator = torch.logsumexp(sim, dim=1)
        nume = sim[rows, cols]
        losses = -(nume - log_denominator[rows])
        return scatter_mean(losses, rows, dim_size=N).mean()

    # 跨视图双向损失
    L_inter_sv_hv = inter_view_loss(z1, z2)
    L_inter_hv_sv = inter_view_loss(z2, z1)
    L_inter = 0.5 * (L_inter_sv_hv + L_inter_hv_sv)

    # ========== 无监督对比损失 ========== #
    def unsupervised_loss(z_src: torch.Tensor, z_tar: torch.Tensor) -> torch.Tensor:
        """计算跨视图自身对比损失，对应公式(3-22)"""
        sim = torch.mm(z_src, z_tar.t()) / tau
        log_denominator = torch.logsumexp(sim, dim=1)
        # 对角线元素即 sim(z_i^{sv}, z_i^{hv})
        diag = torch.diag(sim)
        # 损失项 log_denominator[i] - diag[i]
        losses = log_denominator - diag
        return losses.mean()

    # 自身对比双向损失
    L_u_sv_hv = unsupervised_loss(z1, z2)
    L_u_hv_sv = unsupervised_loss(z2, z1)
    L_u = 0.5 * (L_u_sv_hv + L_u_hv_sv)

    # ========== 总损失合成 ========== #
    L_s = L_intra + lambda_ * L_inter
    return L_s + alpha * L_u

# def ProtoNCE(z, cluster_result):
#     """计算多尺度原型对比损失（ProtoNCE）
#
#     数学表达式：L = -log[ exp(s_pos/φ) / (exp(s_pos/φ) + ∑_{neg} exp(s_neg/φ')) ]
#     特点：通过簇密度φ调整相似度权重，优化原型分布
#
#     :param z: 输入粗粒度特征矩阵 (N, D) 节点嵌入
#     :param cluster_result: 包含多尺度聚类结果的字典，键包括：
#         - 'im2cluster': 各尺度的样本-簇分配列表 [[尺度1分配], [尺度2分配]...]
#         - 'centroids': 各尺度的原型向量列表 [[尺度1原型], [尺度2原型]...]
#         - 'density': 各尺度的簇密度列表 [[尺度1密度], [尺度2密度]...]
#     :return: 多尺度平均的原型对比损失值
#
#     计算流程：
#     1. 遍历每个聚类尺度（如100簇和200簇两种粒度）
#     2. 计算样本与所属原型的相似度（正样本）
#     3. 计算样本与其他原型的相似度（负样本）
#     4. 结合密度调整相似度权重，计算对比损失
#     """
#     # 初始化损失张量（支持梯度计算）
#     loss = torch.tensor(0.0, requires_grad=True).cuda()
#
#     # 遍历每个聚类尺度（
#     for _, (im2cluster,prototypes,density) in enumerate(zip(cluster_result['im2cluster'],\
#         cluster_result['centroids'],cluster_result['density'])):
#
#         # ========== 正样本对计算 ========== #
#         # 获取每个样本对应的簇中心坐标 (N, D)
#         node_prototypes = prototypes[im2cluster]
#         # 获取每个样本所属簇的密度值 (N,)
#         phi = density[im2cluster]
#
#         # 计算正样本相似度：样本与其所属原型的余弦相似度，按密度缩放
#         pos_prototypes = torch.exp(torch.mul(z, node_prototypes).sum(axis=1) / phi)
#
#         # ========== 负样本对计算 ========== #
#         neg_prototypes = torch.exp(torch.mm(z, prototypes.t()) / density).mean(axis=1) * z.size(0)  # (N,)
#
#         # ========== 损失累加 ========== #
#         # 计算当前尺度的对比损失并累加（InfoNCE形式）
#         loss = loss + ((-1) * (torch.log(pos_prototypes / neg_prototypes))).mean()
#
#     # 多尺度损失平均
#     loss = loss / len(cluster_result['im2cluster'])
#     return loss
#
# def Info_and_Proto(z_anchor, z, num_clusters, tau):
#     """层次化对比损失计算（信息最大化+原型对齐）
#
#     融合InfoNCE和ProtoNCE两种损失，适用于：
#     - 无监督/自监督的表示学习
#     - 多粒度特征对齐任务
#
#     :param z_anchor:     锚点特征矩阵 (N, D) 通常来自稳定视图（如动量编码器）
#     :param z:            对比特征矩阵 (N, D) 通常来自增强视图
#     :param num_clusters: 聚类数量列表
#     :param tau:          温度系数，控制对比分布尖锐程度
#     :return: (info_loss, proto_loss)
#
#     流程说明：
#     1. 通过k-means生成原型聚类中心
#     2. 计算样本间对比损失（InfoNCE）
#     3. 计算原型对齐损失（ProtoNCE）
#     """
#
#     # ========= 初始化聚类结果容器 =========#
#     cluster_result = {
#         'im2cluster': [],  # 各样本所属簇ID [K个(N,)张量]（K为聚类次数）
#         'centroids': [],  # 聚类中心坐标 [K个(类别数, 嵌入维度)张量]
#         'density': []  # 簇密度估计 [K个(num_clusters,)张量]
#     }
#
#     # 预分配内存（实际实现可能需要根据具体kmeans算法调整）
#     # 注：当前逻辑假设num_clusters为列表，支持多尺度聚类，但传参时可能存在问题
#     for num_cluster in num_clusters:
#         # 初始化样本聚类标签
#         cluster_result['im2cluster'].append(torch.zeros(z_anchor.size(0),dtype=torch.long).cuda())
#         # 初始化聚类中心
#         cluster_result['centroids'].append(torch.zeros(num_cluster,z_anchor.size(1)).cuda())
#         # 初始化簇密度（如每个簇的样本数）
#         cluster_result['density'].append(torch.zeros(num_cluster).cuda())
#
#     # ========= 执行k-means聚类 =========#
#     # 假设run_kmeans返回更新后的cluster_result
#     cluster_result = run_kmeans(z, num_clusters, tau)
#
#     #========= 信息对比损失 =========#
#     # 基于样本级对比（最大化锚点与增强视图的相似性）
#     loss_info = InfoNce(z_anchor, z, cluster_result, num_clusters, tau)
#
#     #========= 原型对比损失 =========#
#     # 基于簇中心对齐（鼓励相似样本靠近同一原型）
#     loss_proto = ProtoNCE(z_anchor, cluster_result)
#
#     # 新增亲和度损失
#
#     return loss_info, loss_proto


def xiaorong_total_loss(z1: torch.Tensor,
               pos_adj: coo_matrix,
               tau: float = 0.8) -> torch.Tensor:
    """
    仅保留视图内对比损失的简化版本
    :param z1: torch.Tensor - 单视图节点嵌入矩阵 [N, D]
    :param pos_adj: coo_matrix - 正样本邻接矩阵
    :param tau: float - 温度系数
    :return: torch.Tensor - 总损失值
    """
    # 转换正样本索引到PyTorch张量
    rows = torch.tensor(pos_adj.row, dtype=torch.long, device=z1.device)
    cols = torch.tensor(pos_adj.col, dtype=torch.long, device=z1.device)
    N = z1.size(0)

    # ========== 视图内对比损失 ========== #
    def intra_view_loss(z_src: torch.Tensor, z_tar: torch.Tensor) -> torch.Tensor:
        """计算视图内对比损失"""
        # 相似度矩阵 [N, N]
        sim = torch.mm(z_src, z_tar.t()) / tau
        # 分母对数项 log(Σ_t exp(sim[i][t])) [N]
        log_denominator = torch.logsumexp(sim, dim=1)
        # 分子项 sim[i][j] [num_edges]
        nume = sim[rows, cols]
        # 单个损失项 log_denominator[i] - nume[i][j] [num_edges]
        losses = -(nume - log_denominator[rows])
        # 按节点i分组求均值后求和 [N] → 标量
        return scatter_mean(losses, rows, dim_size=N).mean()

    # 仅计算单视图的视图内损失
    L_intra = intra_view_loss(z1, z1)

    return L_intra