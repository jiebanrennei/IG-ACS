# EDA-GCL 基线数据集适配说明

## 📊 数据集文件结构

### 原始数据集路径

| 数据集 | 路径 | 特征文件 | 邻接矩阵 | 标签文件 |
|--------|------|---------|---------|---------|
| **ACM** | `datasets/acm/` | `p_feat.npz` (论文特征) | `pap.npz` (PAP关系) | `labels.npy` |
| **DBLP** | `datasets/dblp/` | `a_feat.npz` (作者特征) | `apa.npz` (APA关系) | `labels.npy` |
| **IMDB** | `datasets/imdb_new/` | `m_feat.npz` (电影特征) | `mam.npz` (MAM关系) | `labels.npy` |

### 遮蔽数据集路径

| 数据集 | 路径 | 特征文件 | 邻接矩阵 | 标签文件 |
|--------|------|---------|---------|---------|
| **ACM** | `data/ACM_masked/{method}/` | `p_feat.npz` | `pap.npz` | `labels.npy` |
| **DBLP** | `data/DBLP_masked/{method}/` | `a_feat.npz` | `apa.npz` | `labels.npy` |
| **IMDB** | `data/IMDB_masked/{method}/` | `m_feat.npz` | `mam.npz` | `labels.npy` |

其中 `{method}` 为遮蔽方法：`random`, `degree`, `dice`, `marginal`

---

## 🔧 代码适配

### `train_homo.py` 数据加载逻辑

```python
# 特征文件选择
if args.dataset == 'DBLP':
    feat_file = os.path.join(pert_dir, 'a_feat.npz')
elif args.dataset == 'IMDB':
    feat_file = os.path.join(pert_dir, 'm_feat.npz')
else:  # ACM
    feat_file = os.path.join(pert_dir, 'p_feat.npz')

# 邻接矩阵选择
if args.dataset == 'DBLP':
    adj_file = os.path.join(pert_dir, 'apa.npz')
elif args.dataset == 'IMDB':
    adj_file = os.path.join(pert_dir, 'mam.npz')
else:  # ACM
    adj_file = os.path.join(pert_dir, 'pap.npz')
```

### 后备机制

如果特定文件不存在，使用 `meta_adj.npz` 作为后备：
```python
if not os.path.exists(feat_file):
    feat_file = os.path.join(pert_dir, 'meta_adj.npz')
    print(f"Warning: Using meta_adj.npz as feature file")
```

---

## 📁 遮蔽数据生成文件

每个遮蔽数据集目录包含以下文件：

```
data/{DATASET}_masked/{method}/
├── {feat}.npz           # 节点特征
├── {adj}.npz            # 遮蔽后的邻接矩阵
├── labels.npy           # 节点标签
├── edges_deleted.npy    # 被删除的边列表
├── edges_added.npy      # 被添加的边列表
├── mask_info.json       # 遮蔽元信息
└── meta_adj.npz         # 元路径邻接矩阵（后备）
```

---

## 🚀 运行命令

### 生成遮蔽数据
```bash
cd D:\binZhao\IG-ACS

# ACM
python community_masking.py --dataset ACM --mask_type random --rho_delete 0.3 --rho_add 0.1
python community_masking.py --dataset ACM --mask_type degree --rho_delete 0.3
python community_masking.py --dataset ACM --mask_type dice --budget 0.2
python community_masking.py --dataset ACM --mask_type marginal --budget 0.3

# DBLP
python community_masking.py --dataset DBLP --mask_type random --rho_delete 0.3 --rho_add 0.1
python community_masking.py --dataset DBLP --mask_type degree --rho_delete 0.3
python community_masking.py --dataset DBLP --mask_type dice --budget 0.2
python community_masking.py --dataset DBLP --mask_type marginal --budget 0.3

# IMDB
python community_masking.py --dataset IMDB --mask_type random --rho_delete 0.3 --rho_add 0.1
python community_masking.py --dataset IMDB --mask_type degree --rho_delete 0.3
python community_masking.py --dataset IMDB --mask_type dice --budget 0.2
python community_masking.py --dataset IMDB --mask_type marginal --budget 0.3
```

### 运行基线实验
```bash
cd D:\binZhao\IG-ACS\baseline\EDA-GCL-main

# 单个实验
python train_homo.py --dataset ACM --gpu_id 0 --num_hidden 256 --num_epochs 200 --perturbed_data ../../data/ACM_masked/marginal
python community_search.py --dataset ACM --topk_ratio 0.2 --num_queries 150 --perturbed_data ../../data/ACM_masked/marginal

# 批量运行所有实验
run_all_baselines.bat
```

---

## 📈 数据集统计

### ACM
- 节点数: 4,019 (论文)
- 特征维度: 1,918
- 类别数: 3
- 原始边数 (PAP): 5,386

### DBLP
- 节点数: 4,057 (作者)
- 特征维度: 334
- 类别数: 4
- 原始边数 (APA): 17,366

### IMDB
- 节点数: 4,439 (电影)
- 特征维度: 3,066
- 类别数: 3
- 原始边数 (MAM): 13,786

---

## 🔍 遮蔽方法说明

| 方法 | 说明 | 参数 |
|------|------|------|
| **random** | 随机删除边并添加噪声边 | `rho_delete=0.3`, `rho_add=0.1` |
| **degree** | 基于度中心性删除高度节点的边 | `rho_delete=0.3` |
| **dice** | DICE攻击：删除类内边，添加类间边 | `budget=0.2` |
| **marginal** | 边缘节点遮蔽：删除社区边缘节点的边 | `budget=0.3` |

---

## 📝 注意事项

1. **特征文件维度**：不同数据集的特征维度不同，模型会自动适配
2. **邻接矩阵对称化**：代码会自动对邻接矩阵做对称化处理
3. **标签对齐**：确保遮蔽后的标签文件与原始数据一致
4. **边索引格式**：使用 COO 格式存储边索引

---

## 📊 实验结果记录

运行完实验后，结果会保存在：
- 日志文件: `zhebi/logs/{DATASET}_{method}_train.log` 和 `{DATASET}_{method}_search.log`
- 嵌入文件: `embeddings/{DATASET}_emb.pt`
- 搜索结果: `results/{DATASET}_community_search.txt`

可以使用 `summarize_results.bat` 汇总所有结果。
