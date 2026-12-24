# 底层多关系联合混合扰动数据 v2

## 新增对照与攻击版本 v3

在同一项目根目录、pyt2 环境中，一次生成三个数据集的 clean、degree-mixed、metapath-dice：

```bat
python scripts/generate_raw_mixed_data.py --strategy new
```

已有部分版本时，校验并跳过已完成数据，继续生成缺失版本：

```bat
python scripts/generate_raw_mixed_data.py --strategy new --skip-existing
```

跳过前检查策略、数据集、种子、DICE 候选池参数、源文件和输出文件哈希。
缺少完整清单或文件已变动时仍报错，不删除或覆盖。

不重复生成已有 random-mixed。输出为 `data/raw_attacks_v3/<策略>/<数据集>/seed_42/`。
每个版本独立从干净原始关系构建，已有输出拒绝覆盖。若中断，已完成版本保留，
后续用 `--dataset` 和 `--strategy` 单独生成缺失版本；不完整目录也拒绝覆盖，需先检查并移走该目录。

单独生成示例：

```bat
python scripts/generate_raw_mixed_data.py --strategy clean --dataset ACM
python scripts/generate_raw_mixed_data.py --strategy degree-mixed --dataset ACM
python scripts/generate_raw_mixed_data.py --strategy metapath-dice --dataset ACM
```

- clean：零修改，重建与源图一致的加载格式；ARR_union 无目标时输出 N/A。
- degree-mixed：按干净原始二部关系两端度数乘积降序删边，同分随机；新增从原始合法非边均匀抽取。PS/PC 对选中论文随机替换唯一关联。
- metapath-dice：使用目标节点标签，在干净图上计算单项删除、插入造成的元路径二值联系变化。奖励同社区联系消失与跨社区联系出现，惩罚反向变化。每条路径除以干净图无向非自环边数，再对全部路径等权平均。PS/PC 的替换整体评分。
- DICE 删除候选从原始边随机采样；新增候选从原始合法非边随机采样。默认各候选池为预算的 2 倍，受可用候选数上限约束。替换候选每个源论文随机选择一个新目的节点。`--pool-factor` 可改变池大小，必须对比时固定并报告。
- DICE 为静态候选排序近似：所有关系均在干净图上评分，选定后联合应用；不声称是逐步重评分最优攻击或标准 DICE。为达到精确预算可能选入零分或负分修改，不偷偷随机回退。manifest 记录候选数、正分选中数、分数和，以及联合修改后每条路径实际同类/异类联系增删与净评分。
- 两种攻击每种原始关系各删除/新增 floor(M_r/20)，属性不变，PS/PC 保持每论文一个关联。
- 标签仅供 DICE 生成器及评价读取，不产生供模型使用的攻击分数、攻击标签或新增特征。生成时使用完整目标标签，属于标签知情的攻击者假设，论文必须说明。
- 每种版本保存与 v2 相同的原始关系和元路径修改记录，并验证关系重建、元路径计数、差分、属性哈希；v3 manifest 为 raw-relations-strategies-v3。

生成完成后训练示例（ACM 默认；其他数据集追加 `--dataset DBLP` 或 `--dataset IMDB`）：

```bat
python run.py train --data mixed --attack clean
python run.py train --data mixed --attack degree-mixed
python run.py train --data mixed --attack metapath-dice
```

使用同一组固定查询和 E 对照参数，模型输出到不同的新 run 目录。已有随机组仍用 `python run.py train --data mixed`。
本次不包含重新定义的 marginal 策略，旧 marginal 脚本也未迁移；不能将旧版删边数据混入相同预算的 v3 比较。

## 原随机版本（保持原命令与输出路径）

在 pyt2 环境、项目根目录执行：

```bat
python scripts/generate_raw_mixed_data.py
```

默认生成 ACM、DBLP、IMDB，seed=42，输出 `data/raw_mixed_v2/数据集/seed_42/`。
已有目录拒绝覆盖。`--dry-run` 只预检不写数据；`--dataset ACM` 只生成ACM；
`--seed 43` 生成独立随机扰动版本。不要与投影扰动脚本 generate_mixed_data.py 混用。

## 协议

- ACM: PA删670/加670；PS删200/加200；统一重算PAP/PSP。
- DBLP: PA删982/加982；PC删716/加716；PT删4290/加4290；统一重算APA/APCPA/APTPA。
- IMDB: MA删900/加900；MD删243/加243；统一重算MAM/MDM。
- 以上为当前源数据的预检值。每种关系分别采用 floor(该关系原边数/20) 的删、加预算。
- PA/PT/MA/MD采用均匀删边与从原始合法非边均匀插入。
- PS/PC选择5%的论文，将其唯一关联替换为不同的目的节点，保留每篇论文一条关联；
  这是关联标签噪声式的关系替换，不是独立的删边和加边抽样。
- 每个数据集、每种关系采用由种子和关系名称确定的独立随机流，不依赖循环顺序。
- 不读取社区标签选边，不重复、不恢复刚删除的关系。
- 保留节点及其编号；除PS/PC的每论文一条约束外，不保证度数或连通性保持。
- 保留原元路径计数，ACM/DBLP保留计数对角线，IMDB去掉对角线，匹配干净数据原协议。
- 属性和标签原样复制，不重新训练文本编码器；这是固定观测属性条件下的结构扰动。
- 本协议不保证投影图增删相等或投影扰动恰好为10%。不是标签定向的伪装攻击。

## 记录

`evaluation/raw_<关系>_changes.npz`：逐关系保存底层新增/删除，键为 added/deleted，
例如 raw_pa_changes.npz、raw_ps_changes.npz。左右端点是各自类型的局部编号，
类型、随机流、采样策略和实际数量在manifest的 raw_relations 中分别记录。

`evaluation/<元路径>_changes.npz`：每条元路径出现/消失的无向非自环节点对。
`evaluation/<元路径>_count_delta.npz`：稀疏有符号矩阵，满足
干净路径计数 + delta = 新路径计数，包含存续连接和对角线的计数变化。
干净矩阵位置及哈希记录在manifest，需保留源数据以重建前后值。

`evaluation/union_changes.npz`：多关系并集出现/消失的目标节点对。
根目录 edges_deleted.npy / edges_added.npy 是同一份并集记录，供当前训练器评估ARR；
**不是底层关系边，也不是某一条元路径的增删边。** 与旧版主元路径ARR口径不同，勿直接混比。
若搜索仅使用单元路径，应显式采用对应元路径记录重新评价，不能沿用并集ARR。

`perturbation_manifest.json`：预算、实际数量、映射约定、源文件和输出哈希及验证结果。
`mask_info.json` / `pert_info.json`：兼容当前训练器的数据集信息。
新增数据中 adj.npz、edge2type.pickle、关系txt和全部元路径互相一致。
不复制原目录中可能过时的 final_meta_path.npz 或缓存 data.pt。

增删真值仅用于评价，不能给编码器、意图提取或搜索打分使用。
程序会校验干净图重建、写入后关系及路径重建、权重差分、源数据未改动和属性复制一致。

## 训练

生成程序不启动训练。现有 `python run.py all` 仍使用旧数据配置。
新实验需要将训练参数的 perturbed_data 设置为对应新目录，并使用新模型名重新训练。
现有 train_ig.py 的目录格式加载器可读取此输出；三个数据集的该加载路径已有小图测试。

seed=42预检的并集实际改变：ACM删203742/加11611，DBLP删313705/加510076，
IMDB删7755/加2672。投影变化会被关系分布和路径组合放大，增删数量不必相等。
报告中应同时给出底层与投影预算。v1单关系数据若已生成仍予保留；当前脚本默认v2联合协议。
