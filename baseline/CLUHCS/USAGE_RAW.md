# CLUHCS 原始多关系扰动实验

在 IG-ACS 根目录、pyt2 环境执行：

```bat
python baseline/CLUHCS/run_raw.py --dataset all --attack all
```

或者单个数据集四组条件：

```bat
python baseline/CLUHCS/run_raw.py --dataset ACM --attack all
python baseline/CLUHCS/run_raw.py --dataset DBLP --attack all
python baseline/CLUHCS/run_raw.py --dataset IMDB --attack all
```

attack 可选 clean、random-mixed、degree-mixed、metapath-dice、all。默认 ACM/random-mixed。
`--check` 仅验证输入与PathSim正样本，不训练。`--seed 1` 更换训练种子，数据种子仍为42。
每次新建 `runs/cluhcs_<dataset>_<attack>_<timestamp>/`，不覆盖、也不自动跳过以前训练。
保存 state.json、manifest.json、run.log、model.pth、PreEmb.npy、train.jsonl、
training_summary.json、communities.json。

## 关键适配

- 原始关系图 adj.npz、edge2type.pickle 和各元路径全部读取当前条件目录。
  旧 run_masked.py 的加载器会保留干净关系视图，新入口不使用该加载器。
- 保留目标节点及辅助类型的原编号；目标属性按与IG-ACS相同的行和clamp(min=1)归一化。
  辅助节点属性延用CLUHCS既有处理：非term属性行归一化，term保持原值，缺少属性的类型用单位特征。
  所有已有属性从当前数据目录读取，不回退到干净数据目录。
- PathSim使用观测计数；IMDB的MAM/MDM对角线被数据协议删除，
  从当前MA/MD原始关系的行度数恢复分母用的对角计数，不恢复到训练邻接中。
  孤立节点分母回退1；没有正路径时不会因此产生正样本。
- 使用完整观测元路径，无Top-k稀疏化；模型保留MEOW、元路径Transformer、
  原始关系GAT、跨视图损失、PathSim正样本、训练损失早停。
- 复用 run_masked.py 的训练函数，最终更新后eval模式重新前向提取嵌入，
  不使用旧main.py缓存的上一步dropout嵌入。
- 搜索保留 optimized_community_search，默认 w=0.2，完整观测元路径并集。

## 初始配置

默认最多1000轮（沿用已有遮蔽适配入口，原main.py上限10000），hidden/embed=64、
dropout=0.2、tau=1、Transformer四层八头、关系GAT两层八头。

| 数据集 | lr | patience | PathSim u | hops | weight decay |
|---|---:|---:|---:|---:|---:|
| ACM | 0.0007 | 30 | 0.4 | 4 | 0 |
| DBLP | 0.0006 | 35 | 0.1 | 2 | 0 |
| IMDB | 0.0001 | 15 | 0.8 | 2 | 0.001 |

这是既有配置的起始对照，不是新数据调优后的最优配置。
预检中IMDB在u=0.8下非对角正样本有向计数：clean=202、random=128、degree=176、dice=130，
数量较少，应作为开发诊断记录；不要暗中降低阈值后混报结果。
可用 `--epochs` 或 `--w` 显式设置轮数上限/搜索参数；正式对比在开发集固定参数。
不保证GPU逐位确定性，需多训练种子复验。

## 评价

使用 configs/queries 下同一组150个不重复查询。标签不传入训练或搜索；
增删真值只在训练结束后读取供评估。P/R/F1/Jaccard排除查询节点，逐查询宏平均。
摘要为百分数，逐查询0到1，size包括查询节点。
ARR_union评估真社区内删除并集边端点的召回，空目标跳过，clean为N/A。
不输出旧MDR/ACS；保留每个查询的预测节点，支持独立复算。
当前固定查询用于开发，最终论文仍需独立测试及多种子结果。
IMDB属性含genre标签代理的已知限制保持不变。
