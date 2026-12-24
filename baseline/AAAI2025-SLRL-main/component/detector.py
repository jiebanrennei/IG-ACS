import copy

import networkx as nx
import numpy as np
import torch
import time
import random
import os
import scipy.sparse as sp

from openpyxl import Workbook

from component.agent import Agent
from torch import optim
from grakel import Graph as gGraph
from grakel.kernels import ShortestPath
from sklearn.cluster import SpectralClustering
from component.expander import Expander
from component.graph import Graph
from utils import wr_file
from sklearn.cluster import KMeans
from sklearn_extra.cluster import KMedoids
from scipy.spatial.distance import squareform, pdist
from sklearn.mixture import GaussianMixture
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform



class Detector:

    def __init__(self, args, seed, com_index, perturbed_data=None, loaded_data=None):
        self.args = args
        self.perturbed_data = perturbed_data
        # 获取图、已知社区、种子节点
        if loaded_data is not None:
            # Caller supplies only permitted training communities, never the query truth.
            self.graph, self.coms = loaded_data
        elif perturbed_data is not None:
            self.graph, self.coms = self.loadPerturbedDataset(args.root, args.dataset, perturbed_data)
        else:
            self.graph, self.coms = self.loadDataset(args.root, args.dataset)
        self.oldKnowcoms = self.coms[-args.train_size:]   # 后100
        if not self.oldKnowcoms or any(not community for community in self.oldKnowcoms):
            raise ValueError('SLRL requires nonempty known training communities')
        self.oldSeed = seed

        if args.dataset == "twitter":
            fileedge = f"datasets/{self.args.dataset}/{self.args.dataset}-1.90.ungraph.txt"
            G = self.networkx(fileedge)
            self.oldKnowcoms = self.remove_disconnected_communities(self.oldKnowcoms, G)
            print("len(communities_copy):", len(self.oldKnowcoms))

        # 获取子图（种子节点的k-ego以及已知社区的k层邻居），给所有节点重新编号，记录映射关系
        knowcomSeed_nodes = set([node for com in self.coms[-args.train_size:] for node in com] + [seed])   # 后100
        self.knowcomSeedGraph, self.old_to_new_node_mapping = self.graph.get_k_layer_subgraph_and_mapping(knowcomSeed_nodes, args.k_ego_subG)
        self.knowcomSeedGraph.setParentGraph(self.graph)
        # 反转映射以创建新节点ID映射到旧节点ID的字典
        self.new_to_old_node_mapping = {new_id: old_id for old_id, new_id in self.old_to_new_node_mapping.items()}
        self.args.old_to_new_node_mapping = self.old_to_new_node_mapping
        self.args.new_to_old_node_mapping = self.new_to_old_node_mapping

        # 给节点重新编号，获取新编号后的种子节点，已知社区
        self.knowcoms = [[self.old_to_new_node_mapping[node] for node in coms] for coms in self.oldKnowcoms]
        self.args.max_size = max(len(x) for x in self.knowcoms)
        self.train_comms = self.knowcoms
        self.seed = self.old_to_new_node_mapping[seed]
        self.com_index = com_index
        # self.computeSimiAndWrite()

        # 初始化expander
        self.device = torch.device(getattr(args, 'device', 'cuda:0'))
        self.expander = self.init_expander()

    def is_connected_graph(self, graph):
        return nx.is_connected(graph)

    def remove_disconnected_communities(self, communities, G):
        connected_communities = []
        for community in communities:
            community_graph = G.subgraph(community)
            if self.is_connected_graph(community_graph):
                connected_communities.append(community)
        return connected_communities

    def networkx(self, filename):
        """--------------------------------------------------------------------------------
                     function:       把一个含有边的txt数据集表示成networkx
                     Parameters:     filename：文件名称 .txt格式
                     Returns：       G：表示成networkx的图
                    ---------------------------------------------------------------------------------"""
        fin = open(filename, 'r')
        G = nx.Graph()
        for line in fin:
            data = line.split()
            if data[0] != '#':
                G.add_edge(int(data[0]), int(data[1]))
        return G

    def loadDataset(self, root, dataset):
        '''
        加载数据集
        @param root: 根目录
        @param dataset: 数据集名称
        '''
        with open(f'{root}/{dataset}/{dataset}-1.90.ungraph.txt') as fh:
            edges = fh.read().strip().split('\n')
            edges = np.array([[int(i) for i in x.split()] for x in edges])
        with open(f'{root}/{dataset}/{dataset}-1.90.cmty.txt') as fh:
            comms = fh.read().strip().split('\n')
            comms = [[int(i) for i in x.split()] for x in comms]
        graph = Graph(edges)
        return graph, comms

    def loadPerturbedDataset(self, root, dataset, perturbed_data):
        '''
        加载遮蔽数据集
        @param root: 根目录
        @param dataset: 数据集名称
        @param perturbed_data: 遮蔽数据目录
        '''
        print(f"Loading perturbed dataset: {perturbed_data}")

        # 根据数据集选择所有 meta-path 并合并
        dataset_lower = dataset.lower()
        if dataset_lower == 'dblp':
            adj_files = ['apa.npz', 'apcpa.npz', 'aptpa.npz']
        elif dataset_lower in ['imdb', 'imdb_new']:
            adj_files = ['mam.npz', 'mdm.npz']
        else:  # acm
            adj_files = ['pap.npz', 'psp.npz']

        # 合并所有 meta-path 邻接矩阵（应用 top-k 稀疏化避免 OOM）
        adj = None
        sparsify_topk = getattr(self.args, 'sparsify_topk', None)

        for adj_file in adj_files:
            full_path = os.path.join(perturbed_data, adj_file)
            if os.path.exists(full_path):
                m_raw = sp.load_npz(full_path)
                n = m_raw.shape[0]
                nnz = m_raw.nnz
                avg_deg = nnz / max(n, 1)

                # 如果平均度数超过 sparsify_topk，做 top-k 稀疏化
                if sparsify_topk is not None and avg_deg > sparsify_topk:
                    # 完全向量化的 top-k 稀疏化
                    m_csr = m_raw.tocsr()
                    indptr = m_csr.indptr
                    indices = m_csr.indices

                    # 先计算实际需要多少空间
                    total_keep = 0
                    for i in range(n):
                        row_nnz = indptr[i+1] - indptr[i]
                        total_keep += min(row_nnz, sparsify_topk)

                    # 预分配输出数组
                    out_rows = np.empty(total_keep, dtype=np.int64)
                    out_cols = np.empty(total_keep, dtype=np.int64)

                    out_idx = 0
                    for i in range(n):
                        start, end = indptr[i], indptr[i+1]
                        row_nnz = end - start
                        if row_nnz > 0:
                            k = min(row_nnz, sparsify_topk)
                            out_rows[out_idx:out_idx+k] = i
                            out_cols[out_idx:out_idx+k] = indices[start:start+k]
                            out_idx += k

                    out_vals = np.ones(total_keep, dtype=np.float32)
                    m = sp.csr_matrix((out_vals, (out_rows, out_cols)), shape=(n, n))
                    m = m.maximum(m.T)
                    print(f"  Loaded meta-path: {adj_file} (sparse top-{sparsify_topk}: {nnz} -> {m.nnz} edges)")
                else:
                    m = (m_raw > 0).astype(np.uint8)
                    print(f"  Loaded meta-path: {adj_file} ({nnz} edges)")

                adj = m if adj is None else adj.maximum(m)
            else:
                print(f"  Warning: Meta-path {adj_file} not found, skipping")

        if adj is None:
            # 如果所有 meta-path 都不存在，使用 meta_adj.npz
            adj_file = os.path.join(perturbed_data, 'meta_adj.npz')
            print(f"  Warning: Using meta_adj.npz as fallback")
            adj = (sp.load_npz(adj_file) > 0).astype(np.uint8)

        # 确保对称
        adj = adj.maximum(adj.T)

        # 转换为边列表
        edges = np.array(adj.nonzero()).T
        print(f"  Total edges before filtering: {len(edges)}")

        # 过滤自环
        edges = edges[edges[:, 0] != edges[:, 1]]
        print(f"  Total edges after removing self-loops: {len(edges)}")

        # 加载标签作为社区
        labels_file = os.path.join(perturbed_data, 'labels.npy')
        labels = np.load(labels_file)

        # 构建社区列表（每个标签对应的节点集合）
        comms = []
        unique_labels = np.unique(labels)
        for label in unique_labels:
            if label >= 0:  # 过滤掉 -1 标签
                comm = np.where(labels == label)[0].tolist()
                if len(comm) > 0:
                    comms.append(comm)

        print(f"  Total communities: {len(comms)}")
        print(f"  Total nodes: {len(labels)}")

        # 检查节点是否连续（从0到n-1）
        unique_nodes = np.unique(edges.flatten())
        num_unique = len(unique_nodes)
        print(f"  Unique nodes in edges: {num_unique}")
        print(f"  Max node ID: {unique_nodes.max()}, Min node ID: {unique_nodes.min()}")

        # 如果节点不连续，需要重新编号
        if num_unique != unique_nodes.max() + 1:
            print("  Warning: Nodes are not continuous, re-labeling...")
            # 使用 numpy 向量化操作加速
            # 创建节点映射（使用查找表）
            max_node = unique_nodes.max() + 1
            mapping = np.full(max_node, -1, dtype=np.int64)
            mapping[unique_nodes] = np.arange(num_unique)

            # 重新编号边（向量化）
            edges = mapping[edges]

            # 重新编号社区（使用列表推导式）
            comms = [[int(mapping[node]) for node in comm if mapping[node] >= 0] for comm in comms]
            comms = [comm for comm in comms if len(comm) > 0]  # 过滤空社区
            print(f"  Re-labeled nodes: {num_unique}")

        graph = Graph(edges)
        return graph, comms

    def init_expander(self):
        '''
        初始化expander
        '''
        args = self.args
        device = self.device
        expander_model = Agent(args.hidden_size).to(device)
        expander_optimizer = optim.Adam(expander_model.parameters(), lr=args.g_lr)
        expander = Expander(args, self.knowcomSeedGraph, expander_model, expander_optimizer, device,
                      max_size=args.max_size)
        return expander

    def detect(self):
        '''
        检测社区
        '''

        if not self.graph.neighbors[self.oldSeed]:
            return [self.oldSeed, self.com_index, [self.oldSeed]]
        res = []
        pred_com = [[self.seed]]
        tic = time.time()
        self.stage_times = []
        for iter_num in range(2):
            if iter_num != 0:
                phase_start = time.perf_counter()
                print('Selecting training communities (shortest-path kernel)...', flush=True)
                self.updateTraincom(pred_com[0])
                elapsed = time.perf_counter() - phase_start
                self.stage_times.append(dict(stage='community_selection', seconds=elapsed))
                print(f'Community selection: {elapsed:.2f}s', flush=True)
            for epoch in range(self.args.epochs):
                print(f'Round {iter_num + 1}/2 epoch {epoch + 1}/{self.args.epochs} starting', flush=True)
                timing = self.train_expander()
                self.stage_times.append(dict(stage='train', round=iter_num + 1, epoch=epoch + 1, **timing))
                print('  reward={reward:.2f}s teacher_sampling={sampling:.2f}s teacher={teacher:.2f}s'.format(**timing), flush=True)
            print('=' * 50)
            print(f'迭代{iter_num}[Test]')
            if iter_num == 1:
                pred_com = [[self.seed]]
            phase_start = time.perf_counter()
            pred_com = self.expander.generateCommunity(pred_com)
            elapsed = time.perf_counter() - phase_start
            self.stage_times.append(dict(stage='search', round=iter_num + 1, seconds=elapsed))
            print(f'Search: {elapsed:.2f}s', flush=True)
            pred_com = [x[:-1] if x[-1] == 'EOS' else x for x in pred_com]
            oldID_pred_com = [self.new_to_old_node_mapping[node] for node in pred_com[0]]
            if iter_num == 0:
                if self.args.ablation == 1:
                    # 消融实验
                    wr_file(self.oldSeed, self.com_index, oldID_pred_com, self.args)
                continue
            res = [self.oldSeed, self.com_index, oldID_pred_com]
        toc = time.time()
        print(f'Elapsed Time: {(toc - tic) // 60} min {(toc - tic) % 60}s')
        return res

    def select_lists(self, matrix, n):
        '''
        从训练集中随机选择n个社区
        @param matrix: 训练集
        @param n: batch
        @return:
        '''
        num_lists = list(range(len(matrix)))
        while len(num_lists) < n:
            num_lists = num_lists + num_lists
        random_indices = np.random.choice(num_lists, size=n, replace=True)
        selected_lists = [matrix[i] for i in random_indices]
        return selected_lists

    def train_expander(self):
        '''
        训练expander
        '''
        seeds = []
        true_coms = self.select_lists(self.train_comms, self.args.g_batch_size)
        for com in true_coms:
            seeds.append(random.choice(com))

        # Reinforcement Learning
        phase_start = time.perf_counter()
        self.expander.trainReward(seeds, true_coms)
        reward_time = time.perf_counter() - phase_start

        # Teacher Forcing
        phase_start = time.perf_counter()
        true_comms = random.choices(self.train_comms, k=self.args.g_batch_size)
        true_comms = [self.knowcomSeedGraph.sample_expansion_from_community(x) for x in true_comms]
        sampling_time = time.perf_counter() - phase_start
        phase_start = time.perf_counter()
        self.expander.train_from_sets(true_comms)
        return dict(reward=reward_time, sampling=sampling_time, teacher=time.perf_counter() - phase_start)


    def computeSimiAndWrite(self):
        communities_copy = copy.deepcopy(self.knowcoms)
        sp_graph = self.com_trans_graph(communities_copy)  # Ckv是一个二维数组，每一行代表一个已知社区（节点的标号），共10个
        sp = ShortestPath(normalize=True, with_labels=False)
        similarity = sp.fit_transform(sp_graph)
        simi = np.nan_to_num(similarity)
        spectral_clustering = SpectralClustering(n_clusters=2, affinity='precomputed')
        labels = spectral_clustering.fit_predict(simi)
        a,b = 0, 0
        for i in range(0, len(labels)):
            if labels[i] == 0:
                a +=1
            else:
                b +=1
        print("a:",a)
        print("b:",b)

        data = simi
        workbook = Workbook()
        # 激活默认工作表
        sheet = workbook.active

        # 遍历二维列表，并将数据写入工作表
        for row_idx, row in enumerate(data):
            for col_idx, value in enumerate(row):
                sheet.cell(row=row_idx + 1, column=col_idx + 1, value=value)

        # 保存工作簿到指定文件
        workbook.save(f"AAAi/{self.args.dataset}_simi.xls")

    def updateTraincom(self, com):
        '''
        更新训练集
        @param com: 包含给定节点的局部结构
        '''
        communities_copy = copy.deepcopy(self.knowcoms)
        communities_copy.insert(0, com)
        sp_graph = self.com_trans_graph(communities_copy)  # Ckv是一个二维数组，每一行代表一个已知社区（节点的标号），共10个
        sp = ShortestPath(normalize=True, with_labels=False)
        similarity = sp.fit_transform(sp_graph)
        simi = np.nan_to_num(similarity)
        traincom = []
        k = self.args.k
        # traincom = self.UsingScSelectCom(simi, communities_copy, 2)
        if self.args.resfileName == "sp_cluster":
            traincom = self.UsingScSelectCom(simi, communities_copy, k)
        elif self.args.resfileName == "KMedoids":
            traincom = self.UsingKMedoidsSelectCom(simi, communities_copy, k)
        elif self.args.resfileName == "Gmm":
            traincom = self.UsingGmmSelectCom(simi, communities_copy, k)
        elif self.args.resfileName == "CengCi":
            traincom = self.UsingCengCiSelectCom(simi, communities_copy, k)
        if len(traincom) != 0:
            self.train_comms = traincom
        else:
            print("0000000")

    def com_trans_graph(self, knowcom):
        """--------------------------------------------------------------------------------
                     function:       将一组已知社区转换为最短路径形式表示的图
                     Parameters:     knowcom：给定的已知社区
                                     file_edge:网络图
                     Returns：       shortest_graph: 已知社区的最短路径图
                     ---------------------------------------------------------------------------------"""

        shortest_graph = []
        for com in knowcom:
            nodes = list(dict.fromkeys(com))
            adj = self.knowcomSeedGraph.adj_mat[nodes][:, nodes].toarray()
            shortest_graph.append(gGraph(adj))
        return shortest_graph

    def UsingScSelectCom(self, simi, communities, K=2):
        '''
        聚类，并选择包含局部结构的簇
        @param simi: 相似性矩阵
        @param communities: 已知社区+局部结构
        @param K: 聚类系数
        '''
        # 选在其中的一类
        spectral_clustering = SpectralClustering(n_clusters=K, affinity='precomputed')
        labels = spectral_clustering.fit_predict(simi)
        # 输出聚类结果
        simis, traincom = [], []
        # print(labels)
        # a = []
        # b = []
        #
        # for i in range(0, len(labels)):
        #     if labels[i] == 0:
        #         a.append(communities[i])
        #     else:
        #         b.append(communities[i])
        # print(f"a:{a}")
        # print(f"b:{b}")
        # a = [len(line) for line in a]
        # b = [len(line) for line in b]
        # print("a:", sum(a)/len(a), len(a))
        # print("b:", sum(b) / len(b), len(b))
        for i in range(1, len(labels)):
            if labels[i] == labels[0]:
                simis.append(simi[0][i])
                traincom.append(communities[i])
        return traincom


    def UsingKMedoidsSelectCom(self, simi, communities, K=2):
        '''
        聚类，并选择包含局部结构的簇
        @param simi: 相似性矩阵
        @param communities: 已知社区+局部结构
        @param K: 聚类系数
        '''
        # 将相似性矩阵转换为距离矩阵
        distance_matrix = 1 - simi
        # 初始化K-Medoids模型
        kmedoids = KMedoids(n_clusters=K, metric='precomputed', random_state=0)

        # 训练模型
        kmedoids.fit(distance_matrix)

        # 获取聚类标签
        labels = kmedoids.labels_
        print("Cluster labels:", labels)

        # 输出聚类结果
        traincom = []
        # print(labels)
        for i in range(1, len(labels)):
            if labels[i] == labels[0]:
                traincom.append(communities[i])
        return traincom


    def UsingGmmSelectCom(self, simi, communities, K=2):
        '''
        聚类，并选择包含局部结构的簇
        @param simi: 相似性矩阵
        @param communities: 已知社区+局部结构
        @param K: 聚类系数
        '''
        # 将相似性矩阵转换为距离矩阵
        distance_matrix = squareform(pdist(simi, 'euclidean'))

        # 进行高斯混合模型聚类
        gmm = GaussianMixture(n_components=K, covariance_type='full', random_state=0)
        gmm.fit(distance_matrix)
        labels = gmm.predict(distance_matrix)
        print("Cluster labels:", labels)

        # 输出聚类结果
        traincom = []
        # print(labels)
        for i in range(1, len(labels)):
            if labels[i] == labels[0]:
                traincom.append(communities[i])
        return traincom


    def UsingCengCiSelectCom(self, simi, communities, K=2):
        '''
        聚类，并选择包含局部结构的簇
        @param simi: 相似性矩阵
        @param communities: 已知社区+局部结构
        @param K: 聚类系数
        '''
        # 将相似性矩阵转换为距离矩阵
        # dist_matrix = squareform(pdist(simi, 'euclidean'))
        dist_matrix = 1 - simi
        # print(dist_matrix)
        np.fill_diagonal(dist_matrix, 0)

        linked = linkage(squareform(dist_matrix), 'complete')

        # 使用K指定聚类数量
        labels = fcluster(linked, K, criterion='maxclust')
        print("Cluster labels:", labels)

        # 输出聚类结果
        traincom = []
        # print(labels)
        for i in range(1, len(labels)):
            if labels[i] == labels[0]:
                traincom.append(communities[i])

        return traincom


