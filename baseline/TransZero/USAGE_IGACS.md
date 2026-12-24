# 使用 TransZero 基线方法

## 当前 raw mixed / raw attacks 数据入口

从 IG-ACS 项目根目录、pyt2 环境执行，无需转换或复制数据：

```bat
python baseline/TransZero/run_raw.py --dataset all --attack all
```

依次运行 ACM、DBLP、IMDB 的 clean、random-mixed、degree-mixed、metapath-dice，共 12 次独立训练及搜索。
单个数据集全部条件：`python baseline/TransZero/run_raw.py --dataset ACM --attack all`。
单次：`python baseline/TransZero/run_raw.py --dataset ACM --attack random-mixed`。
只验证全部输入：`python baseline/TransZero/run_raw.py --dataset all --attack all --check`。
每次创建 `runs/transzero_<dataset>_<attack>_<timestamp>/`，保存 state.json、run.log、model.pt、
embeddings.npy、training.json、communities.json。已有结果不覆盖；批量命令重新执行会新建实验，
不会自动跳过以前的训练。`--seed 1` 改训练种子；数据扰动种子固定 42，查询不变。

输入为全部观测元路径的二值、无向、无自环并集，保持所有目标节点（含孤立节点）。
同构 TransZero 不使用元路径类型；IG-ACS 使用多关系编码，二者的输入表示能力有区别。
节点属性与 train_ig.py 目录加载器保持一致：每行除以 max(行和,1)。
读取与 IG-ACS 相同的 150 个固定查询，数据文件哈希与 manifest 绑定。
攻击增删真值只在训练结束后的评估读取；社区标签不传入预训练函数或搜索算法。

保留仓库 PretrainModel、contrastive_link_loss、EarlyStopping.simple_check、GlobalSearch。
采用 README 起始超参：100轮上限、hidden=512、hops=5、PE=3、8头、1层、dropout=0.1、
peak_lr=0.01、weight_decay=1e-5、整图一个批次。其余延用原 parser 默认值，
包括 alpha=0.1、warmup_updates=400、tot_updates=1000、patience=50。
因此默认100轮整图训练仍处于400步warmup，实际学习率记录在training.json；
这是仓库 README 配置的复现起点，尚非针对新数据调优的最优配置。
可用 `--epochs`、`--batch-size`、`--device cpu`；改变batch-size会改变链接损失配对范围，不是纯显存优化。

兼容修正：模型保留批次维度，损失目标张量支持 CPU；位置编码用对称 eigsh、固定起始向量和符号；
多跳传播向量化、conductance_hop 在设备上稠密计算，保持原公式。
GlobalSearch 保留原来的0.5指数、半图上限及内部查询处理，没有替换为IG-ACS greedy，
也没有暗中修改原算法中查询节点可能重复参与候选评分的行为。

评估对预测集合去重，预测和同标签真社区都排除查询节点，逐查询计算后宏平均。
结果摘要单位百分数，逐查询单位0到1。只报告P/R/F1/Jaccard、平均社区大小、ARR_union及有效查询数。
clean的ARR_union为null（无恢复目标）；不报告旧版MDR/ACS。
当前固定查询属于开发评估，最终论文需要独立测试及多种子复验。IMDB原始特征中的genre标签代理限制仍然存在。

以下为历史数据转换流程，不用于本轮 raw 数据：

## 概述

TransZero 是 VLDB 2024 论文 "Efficient Unsupervised Community Search with Pre-trained Graph Transformer" 的代码实现。

**论文**: Efficient Unsupervised Community Search with Pre-trained Graph Transformer  
**发表**: VLDB 2024

## 快速开始

### 1. 转换数据集

首先将 IG-ACS 的数据集转换为 TransZero 格式：

```bash
cd baseline/TransZero

# 转换所有数据集 (ACM, DBLP, IMDB_NEW)
python convert_igacs_to_transzero.py --dataset all --output_dir dataset

# 或只转换单个数据集
python convert_igacs_to_transzero.py --dataset ACM --output_dir dataset
python convert_igacs_to_transzero.py --dataset DBLP --output_dir dataset
python convert_igacs_to_transzero.py --dataset IMDB_NEW --output_dir dataset
```

转换后会生成：
- `dataset/acm/acm.pt` - 图数据（邻接矩阵 + 特征 + 标签）
- `dataset/acm/acm.edges` - 边列表
- `dataset/acm/acm.query` - 查询节点（150个）
- `dataset/acm/acm.gt` - 真实社区

### 2. 预训练模型

```bash
# ACM
python link_pretrain.py --dataset acm --batch_size 4019 --dropout 0.1 --hidden_dim 512 --hops 5 --n_heads 8 --n_layers 1 --pe_dim 3 --peak_lr 0.01 --weight_decay=1e-05 --epochs 100

# DBLP
python link_pretrain.py --dataset dblp --batch_size 4057 --dropout 0.1 --hidden_dim 512 --hops 5 --n_heads 8 --n_layers 1 --pe_dim 3 --peak_lr 0.01 --weight_decay=1e-05 --epochs 100

# IMDB_NEW
python link_pretrain.py --dataset imdb_new --batch_size 4019 --dropout 0.1 --hidden_dim 512 --hops 5 --n_heads 8 --n_layers 1 --pe_dim 3 --peak_lr 0.01 --weight_decay=1e-05 --epochs 100
```

**注意**: `--batch_size` 需要设置为对应数据集的节点数

### 3. 测试（社区搜索）

```bash
# 全局搜索（二分查找）
python accuracy_globalsearch.py

# 局部搜索
python accuracy_localsearch.py
```

### 4. 批量运行

```bash
# 训练所有数据集
bash ./training_all.sh

# 测试所有数据集
bash ./test_all_global.sh >> ./logs/test_all_global.txt 2>&1 &
bash ./test_all_local.sh >> ./logs/test_all_local.txt 2>&1 &
```

## 数据集说明

| 数据集 | 节点数 | 边数 | 类别数 | 说明 |
|--------|--------|------|--------|------|
| ACM | 4019 | ~4.3M | 3 | 异构图合并（PAP+PSP） |
| DBLP | 4057 | ~5M | 4 | 异构图合并（APA+APCPA） |
| IMDB_NEW | 4780 | ~162K | 3 | 异构图合并（MAM+MDM） |

**注意**: 由于原始数据集是异构图，转换时会合并所有 meta-path 为同构图。这可能会导致边数增加。

## 参数调优

如果效果不好，可以尝试调整：

- `--hops`: 邻居采样跳数（默认 5）
- `--hidden_dim`: 隐藏层维度（默认 512）
- `--n_heads`: 注意力头数（默认 8）
- `--n_layers`: Transformer 层数（默认 1）
- `--epochs`: 训练轮数（默认 100）

## 预期结果

TransZero 在同构图上效果较好。对于你的异构图数据：

**优点**:
- Graph Transformer 能捕捉长距离依赖
- 无监督预训练，不需要标签

**缺点**:
- 合并 meta-path 可能丢失异构信息
- 计算复杂度高（Transformer 是 O(n²)）

## 对比实验建议

1. 在 ACM/DBLP/IMDB 上运行 TransZero
2. 记录 F1、Jaccard、Precision、Recall
3. 与你的方法（HII-GNN）对比
4. 分析 TransZero 在异构图上的表现

## 常见问题

**Q: 为什么边数这么多？**
A: 因为合并了所有 meta-path。例如 ACM 的 PSP 有 430 万条边。

**Q: 可以只用部分 meta-path 吗？**
A: 可以修改 `convert_igacs_to_transzero.py` 中的 `meta_path='all'` 参数。

**Q: OOM 怎么办？**
A: 减小 `--batch_size` 或 `--hidden_dim`，或使用 `--hops 3`。

## 参考

```bibtex
@article{wang2024efficient,
  title={Efficient Unsupervised Community Search with Pre-trained Graph Transformer},
  author={Wang, Jianwei and Wang, Kai and Lin, Xuemin and Zhang, Wenjie and Zhang, Ying},
  journal={arXiv preprint arXiv:2403.18869},
  year={2024}
}
```
