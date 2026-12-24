# SLRL 遮蔽数据适配

## 强化学习显存修复 streaming-reward-teacher-v4

强化学习先在 no_grad 下按原策略采样，再保持参数不变重放相同动作，逐步重算 log probability 并反向传播。沿用原 reward 计算和求和损失，仅在批末更新一次参数；教师训练仍使用 v3 的逐步梯度累积。当前 Agent 没有 dropout、BatchNorm 或循环隐状态，重放无需重新采样动作。若以后添加随机层，需要重新验证此重放方案。

九项测试通过，新增多个随机种子的强化学习旧版/重放版梯度和参数更新对照。未实测正式图峰值显存，不保证所有配置均不会 OOM。重放多一次策略前向，主要解决显存随轨迹长度累积，不承诺训练更快。

全量执行（新版本使用新目录）：

```bat
python -u run_masked.py --dataset ACM --mask random --device cuda:0 --seed 0 --num_queries 150 --epochs 100 --g_batch_size 32 --output_root ./results_masked_v4
```

v3 在第一个查询的第 9 epoch 失败时还没有完成一个查询，原入口只按查询保存，无法从这个 epoch 恢复；v4 会从该查询第一轮开始。按已观察到每 epoch 教师训练 50–60 秒粗估，150 查询 × 2 轮 × 100 epoch 仅教师部分约 17–21 天，不能将显存修复理解为解决全部耗时。

## 显存修复版本 streaming-teacher-v3

教师强制训练原先保留所有扩展步骤的计算图直到批末反向传播，长社区和 batch=32 会导致显存随轨迹长度累积。新版每一步立即反向传播未归一化的损失和，最后按全批有效动作总数缩放梯度，只执行一次 optimizer.step。保留 batch、轨迹选择、损失定义及参数更新频率；小图对照验证梯度与更新在数值容差内一致。强化学习轨迹的计算图仍沿用原实现，未承诺所有阶段在任意规模下均无 OOM。

该版配置记录 implementation_version=streaming-teacher-v3。使用新输出目录启动全量实验，避免与旧版结果混合：

```bat
python -u run_masked.py --dataset ACM --mask random --device cuda:0 --seed 0 --num_queries 150 --epochs 100 --g_batch_size 32 --output_root ./results_masked_v3
```

同版本中断后以相同命令加 `--resume` 继续。已通过原 7 项测试及新增整段/逐步反向传播梯度对照测试，未运行真实数据集训练或测量真实图的峰值显存。

## 性能优化版本 cached-propagation-v2

针对稠密图增加单节点图传播缓存（每个查询上限 128 MiB，图扩展时失效重算）、增量社区边界维护，完整子图时跳过重复 k-ego 扩展。最短路径核直接从 CSR 切出诱导子图，避免构建整张 NetworkX 图，并只调用一次 fit_transform。保留原传播公式、社区筛选核、两轮训练、奖励和教师机制，不删边或减少查询。浮点运算路径改变可能使随机训练轨迹略有差异，不承诺逐位一致。

每个 epoch 打印强化学习、教师轨迹采样、教师训练的耗时，另打印初始化、社区筛选及搜索耗时；逐查询 JSON 中保存 stage_times。

优化版配置记录 implementation_version，旧结果目录与新版不混用。用独立目录进行小规模耗时对照：

```bat
python -u run_masked.py --dataset ACM --mask random --device cuda:0 --seed 0 --num_queries 1 --epochs 1 --g_batch_size 2 --output_root ./results_masked_smoke_fast
```

正式运行使用新的 `--output_root ./results_masked_fast`，中断后使用同一路径加 `--resume`。小规模对照不作为正式结果。

验证：7 项小图测试通过，包括缓存与原传播数值对照、缓存失效、增量边界、最短路径核等价、两轮训练。实际 ACM 图两个 one-hot 列重复传播 10 次测得原实现 0.104 秒、缓存命中 0.0022 秒；首次计算 0.015 秒。仅为局部计时，不是端到端训练加速倍数，未运行正式数据集训练。

使用新入口 `run_masked.py`，直接读取项目根目录 `data/{ACM,DBLP,IMDB}_masked/{random,degree,dice,marginal}`。不需要转换数据。旧 `mainSLRL.py` 的遮蔽流程把全部类别社区用于训练，且最多生成类别数个查询；不要用旧入口生成本轮正式对比结果。`zhebi/dataset_adapter.md` 实际写的是 EDA-GCL，不能作为 SLRL 说明。

## 训练与测试协议

SLRL 使用已知社区进行奖励训练和教师强制训练，属于有监督方法。采用 **按查询所属社区留出**：

- 以 query_seed=42 生成 150 个查询，与 EDA-GCL/TransZero/CLUHCS 的类别均匀采样、类内采样顺序一致，允许重复。
- 每个查询所属标签的完整社区仅作测试，其余标签社区提供给 SLRL。ACM、IMDB 每个查询有 2 个训练社区，DBLP 有 3 个。
- 这些数据只有 3/4 个标签社区，不能宣称按原方法的 100 个已知社区设置复现。这里是 SLRL 在这些数据上的按社区留出适配。标签社区可能不连通，教师扩展沿用原代码可达节点采样。
- 查询标签用于基准划分和评估，不传给策略模型或用于奖励；查询真实社区不参与 max_size、训练社区筛选或教师轨迹。完整遮蔽图结构在训练中可见，这是传导式监督评估。
- 每个查询重新初始化模型，执行原有两轮训练、搜索和最短路径核社区筛选；每轮默认 100 epochs、batch=32。150 查询意味着最多 30000 次训练轮次，不能按普通单模型 100 epochs 估算时间。
- 训练随机种子为 `seed + query_index`，便于中断后恢复；查询随机种子独立。

加载所有遮蔽元路径的二值对称并集，去自环，不做额外 top-k 删边，保留孤立节点和原始编号。SLRL 原策略使用图结构及查询/已选节点编码，不读取节点属性特征。

## 运行

```bat
conda activate pyt2
cd /d D:\binZhao\IG-ACS\baseline\AAAI2025-SLRL-main
```

每条命令完成一组训练、搜索和指标计算：

```bat
python -u run_masked.py --dataset ACM --mask random --device cuda:0 --seed 0
python -u run_masked.py --dataset ACM --mask degree --device cuda:0 --seed 0
python -u run_masked.py --dataset ACM --mask dice --device cuda:0 --seed 0
python -u run_masked.py --dataset ACM --mask marginal --device cuda:0 --seed 0

python -u run_masked.py --dataset DBLP --mask random --device cuda:0 --seed 0
python -u run_masked.py --dataset DBLP --mask degree --device cuda:0 --seed 0
python -u run_masked.py --dataset DBLP --mask dice --device cuda:0 --seed 0
python -u run_masked.py --dataset DBLP --mask marginal --device cuda:0 --seed 0

python -u run_masked.py --dataset IMDB --mask random --device cuda:0 --seed 0
python -u run_masked.py --dataset IMDB --mask degree --device cuda:0 --seed 0
python -u run_masked.py --dataset IMDB --mask dice --device cuda:0 --seed 0
python -u run_masked.py --dataset IMDB --mask marginal --device cuda:0 --seed 0
```

只检查实际输入与依赖：

```bat
python run_masked.py --dataset ACM --mask random --stage check
```

中断后使用完全相同参数加 `--resume`，跳过已完成查询，未完成的当前查询重新训练：

```bat
python -u run_masked.py --dataset ACM --mask random --device cuda:0 --seed 0 --resume
```

只从已保存预测重新汇总：

```bat
python run_masked.py --dataset ACM --mask random --device cuda:0 --seed 0 --stage evaluate
```

实际配置不同时需带上原配置参数。源文件指纹或配置变化会拒绝混用，重跑可指定新的 `--output_root ./results_masked_rerun`。

## 输出与指标

每组保存在 `results_masked/<dataset>_<mask>/seed0/`：

- `config.json`、`manifest.json`：参数、数据指纹、查询及监督协议。
- `query_000.json` 等：原始节点编号下的预测社区、留出类别、训练类别、时间和各项指标；每完成一个查询写一次。
- `metrics.json`：已完成查询的均值、查询间总体标准差、完成数和 complete 标志。只有 complete=true 才是全部 150 查询的正式结果。

输出 Precision、Recall、F1、Jaccard、ARR、DECR、ACS。DECR 是删除边端点覆盖率，数值对应此前前三个基线代码中的 MDR 端点覆盖代理。不要将它解释为独立的遮蔽边检测能力；不要与 `eval_masking.py` 中包括新增边的严格 MDR 混用。ACS 沿用 0.4*F1+0.4*ARR（意图项为 0），无删除边时按原 EDA 约定三个遮蔽指标为 0。

本入口按查询保存预测，不保存 150 份模型或节点嵌入。孤立查询按邻域扩展算法返回其自身，不丢弃该查询。原 SLRL 的 GPU 固定、稀疏图转 NetworkX、终止状态及空轨迹兼容问题已修正。

已在 pyt2 环境完成 12 组数据的只读加载检查，以及小图两轮训练/搜索、孤立节点、查询和监督隔离、指标手算测试。未启动真实数据集训练，不代表正式结果已完成；真实稠密图的资源占用和总耗时尚未测量。
