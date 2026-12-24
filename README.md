# IG-ACS：基于意图引导的对抗性社区搜索

当前统一配对实验入口为 `scripts/run_general_dual_view.py`：默认同时运行 ACM/DBLP/IMDB
的random-mixed条件，共用属性/结构伪样本构造规则、equal预训练及200轮预算，比较固定/动态关系融合。
两个可学习视图保持为对抗删除和重构补边。完整命令为
`python scripts/run_general_dual_view.py --seed 0`；运行成本为3次预训练和6次双视图训练。
日常优化选择同时包含删边和加边的random-mixed；其他条件在方法稳定后用`--conditions`补测。
三数据集clean短检查可用 `python scripts/run_general_dual_view.py --smoke --conditions clean`。
实现与验证见 [统一双视图实验说明](records/general_dual_view_20261207.md)。尚无完整效果结论。

底层入口 `scripts/train_learned_dual_view.py` 与历史 `run.py → train_ig.py` 不同，
支持 `--fusion adaptive` 的共享查询条件关系打分器，没有调用旧 ICRA。为兼容旧结果，
底层默认仍为fixed，DBLP无source-map时仍接static1000；统一新实验应使用上方配对入口。
完整静态环节、入口差异和下一步统一实验协议见
[流程与跨数据集审查](records/project_generalization_audit_20261207.md)。

当前原始多关系扰动实验（激活 `pyt2` 后，在项目根目录执行）：

```bat
python run.py train --data mixed
python run.py train --data mixed --dataset DBLP
python run.py train --data mixed --dataset IMDB
```

第一条默认为 ACM。配置分别位于 `configs/{acm,dblp,imdb}_raw_mixed.json`。
使用已生成的 `data/raw_mixed_v2/<数据集>/seed_42`：每种原始关系删除约 5%、插入约 5%，随后重建元路径；
元路径边的变化比例不等于 10%。ACM 使用 PAP/PSP，DBLP 使用 APA/APCPA/APTPA，IMDB 使用 MAM/MDM。
本轮保留已有 E 对照的训练设置：动态 MLP 查询意图、HII/ICRA、200 轮，关闭旧意图损失和新增语义聚合。
这是切换数据后的基准实验，尚不证明任何新增模块有效。训练结束自动运行 Top-k 和 greedy 社区搜索。
新数据仅开放 `train`，旧的候选召回/边界实验尚未适配；不要用旧 `all` 命令代替上述命令。

每次启动检查数据清单及文件哈希，保存配置、数据清单哈希和查询哈希到 `runs/<数据集>_rawmix_时间戳/state.json`，
模型为同目录 `model.pt`；训练日志及逐查询预测保存在 `log/`，具体路径由终端打印。
数据扰动种子固定 42；训练种子默认为 0，追加 `--seed 1` 或 `--seed 2` 可做重复实验。
三个数据集各固定 150 个分层抽样、不重复的查询，位于 `configs/queries/`，不随训练种子变化。
旧 ACM 查询有 150 行但仅 146 个唯一节点，新查询已纠正；新旧成绩不构成只改变数据的配对比较。
这些查询用于当前开发评估；论文最终测试需独立留出，不能反复按测试分数选配置。

评估口径：

- 真社区由查询节点所属标签定义，预测和真值均排除查询节点；P/R/F1/Jaccard 先逐查询计算再平均，终端单位为百分数。逐查询 JSON 指标为 0 到 1。
- 平均 F1 不等于平均 P、R 的调和平均数。`size` 包含查询节点，预测 JSON 的 `prediction_size` 不包含。
- 新数据的 `ARR_union` 是真社区中“与被删除的元路径并集边关联的节点”的召回率；无此类节点的查询不计入 ARR 平均，输出有效查询数，无有效查询时为 N/A。它不是原始关系边恢复率或攻击识别率。
- 停止报告新数据的 MDR 和 ACS：历史 MDR 为零占位，ACS 只计算了部分加权项，不适合作为本轮结果。
- 对照固定查看 greedy `w=0.3`；完整 w 曲线仅供开发诊断。正式比较需验证集选 w，再固定用于测试，不能挑测试最优点。
- 插入扰动的影响先用社区 P/R/F1/Jaccard 对照评价。尚未实现独立的新增边识别指标，不能据此宣称具备攻击检测能力。

IMDB 原始特征构造中包含 genre 信息，而标签也由 genre 派生；此版本可做结构扰动对照，但不能声称排除了标签代理信息。
论文若要求严格无标签代理的属性，需要另建去 genre 特征版本并重新训练。

以下为保留的历史 ACM 实验入口：

当前 ACM/random 实验统一入口（先激活 `pyt2`）：

```bat
python run.py all
```

自动依次执行 **E对照训练 → 候选召回对照 → 边界修正实验**，各阶段失败就停止。
固定参数集中在 [configs/acm_boundary.json](configs/acm_boundary.json)，无需复制长命令。
每次新实验创建 `runs/acm_时间戳/`，模型、候选与修正结果放在同一目录；现有日志仍由训练器写入 `log/`。
这是实验流程入口，边界修正仍需验证，不能把历史最好分数当作新流程的保证。

| 操作 | 命令 |
|---|---|
| 一次跑完 | `python run.py all` |
| 只训练 | `python run.py train` |
| 已训练的实验继续跑完 | `python run.py all --run acm_时间戳` |
| 单独生成候选对照 | `python run.py retrieve --run acm_时间戳` |
| 单独运行边界实验 | `python run.py boundary --run acm_时间戳` |
| 查看集中配置 | `python run.py show` |
| 预览命令，不执行 | `python run.py all --dry-run` |
| 运行单元测试 | `python run.py test` |

`--run` 使用终端打印的实际实验ID。已完成且文件哈希一致的阶段会跳过；
失败阶段若已写入部分输出会保留并拒绝覆盖，需检查后另建新实验。
新实验可用 `--seed 1` 或 `--device cpu`，已有实验保留自己的配置快照。

目录职责：`tests/` 放单元测试；`configs/` 放当前运行参数；`runs/` 放新实验产物；
`records/` 保留历史实验记录及兼容入口；`scripts/legacy/` 保留失效旧脚本。
测试不参与正常训练。第三方baseline及数据脚本保持各自目录。

公共逻辑现在集中维护：

- `train_ig.py::build_reconstruction_edges`：单关系与多关系训练共用重构边拼接，保留边权梯度和边顺序。
- `eval.py::select_and_prune_community`：静态搜索、动态搜索及边界实验共用社区选择与剪枝；旧版剪枝和一致性剪枝仍由原开关区分。
- `experiment_runtime.py`：三个冻结模型实验共用模型恢复、运行环境设置；候选与边界实验共用完整观测图加载和基线配置检查。实验入口不再相互导入。

这次重构不调整训练损失、意图定义、搜索评分或默认实验参数。编码器的 Top-k 图与搜索使用的完整观测图仍明确区分。
`train_ig.py` 中的历史实验分支仍然保留，尚未完成整个训练入口的模块化。

已有实验可单独比较边界规则，不重新训练：

```bat
python records/run_boundary_repair.py --run acm_20261130_154303_807926 --policy evidence
```

将 run ID 换成实际实验目录名。新结果写入该实验下独立的 `boundary_evidence_时间戳/`，不会覆盖旧结果。
`evidence` 仅去掉原分数与核心连接数的硬性否决，保留原候选池、证据公式、分位数门槛、核心保护、连通性检查和十次修改预算；默认 `legacy` 规则不变。
输出包含旧规则、无加权、真实分布、打乱分布与错配查询对照，以及逐级拒绝计数。这是开发集诊断，不能以产生修改或单次 F1 提升代替意图有效性的验证。

历史74.73%模型评估入口仍为 `python run_best_acm_random.py`，需要对应旧checkpoint，
不等同于当前E对照。详见 [回退记录](records/stable_acm_random.md)。

本项目是在 EDA-GCL 图对比学习框架基础上的研究扩展，面向网络中的隐蔽协同群体、对抗社区和潜在异常关系发现。

给定观测图、查询节点和自然语言查询，模型学习与查询意图相关的节点表示，模拟观测边的删减，并重构可能被隐藏的连接，最终搜索出与查询目标相关的对抗性社区。

> 当前仓库同时保留了原始 EDA-GCL 基线、IG-ACS 扩展、数据扰动脚本、实验日志和论文材料。根目录的 `train_ig.py` 是 IG-ACS 的主要实验入口。

## 研究内容

IG-ACS 的整体流程如下：

```text
图数据、节点特征、查询节点、查询文本
                  │
                  ▼
          查询意图向量生成
                  │
                  ▼
       HII-GNN 意图感知节点编码
                  │
                  ▼
       意图引导的边权重学习
             │            │
             ▼            ▼
       对抗视图 G_adv   重构视图 G_rec
             │            │
             └──────┬─────┘
                    ▼
             双视图图对比学习
                    │
                    ▼
          可疑节点识别与社区搜索
                    │
                    ▼
       可选 Actor-Critic 社区构建器
```

### 核心模块

- **IG-ESAA**：将查询意图注入边权重模型，使边的删减和保留具有目标导向性。
- **AR-DVCL**：构造互补的对抗视图和重构视图。前者模拟删边或稀疏化，后者从候选缺失边中恢复潜在连接。
- **HII-GNN**：在局部边级、邻域聚合和全局融合三个层次注入意图信息。
- **边重要性学习**：综合拓扑、语义和意图相关性识别重要边及可疑节点。
- **社区搜索**：支持相似度搜索、贪心搜索、动态查询搜索和 Actor-Critic 社区扩展。

## 目录结构

```text
train_ig.py                    IG-ACS 主训练与评估入口
ig_model.py                   意图引导边模型、双视图模型和意图生成模块
hii_gnn.py                    层次化意图注入 GNN
edge_importance.py            可疑节点与边重要性计算
actor_critic.py               Actor-Critic 社区构建器
multi_relation_fusion.py      多关系/多元路径融合编码器
adversarial_intent_encoder.py 可选的文本意图编码器
eval.py                       节点分类、社区搜索和评估指标
utils.py                      数据集加载、预处理和通用工具

train_homo.py                 EDA-GCL 同质图基线
train_hete.py                 EDA-GCL 异配图基线
run_batch.py                  按 JSON 配置批量运行 train_ig.py
perturb_datasets.py           数据扰动与对抗实验脚本
data/                         数据集、扰动数据和数据处理脚本
script/                       原始基线训练脚本
log/                          实验日志
article/                      论文、调研报告和方法设计材料
```

## 数据集

`utils.py` 中已注册的社区搜索数据集包括：

- `ACM`
- `DBLP`
- `IMDB`
- `IMDB_NEW`
- `com-amazon`
- `com-dblp`
- `com-youtube`

此外还保留了 EDA-GCL 使用的节点分类数据集，例如 `cora_lcc`、`citeseer_lcc`、`chameleon`、`squirrel`、`Actor`、`Texas` 和 `Wisconsin`。

社区搜索数据通常包含节点特征、节点类型、标签、边关系或基于 meta-path 的邻接矩阵。没有节点属性的数据集会使用图结构特征作为输入。

## 安装环境

推荐使用 Python 3.10，并根据本机环境安装 PyTorch、PyTorch Geometric 及其依赖。项目主要依赖包括：

- PyTorch 2.0+
- PyTorch Geometric 2.6.1
- NumPy 1.26.4
- SciPy
- scikit-learn 1.6.1
- PyYAML 6.0.2
- DeepRobust 0.2.11
- tqdm

可以使用 Docker 构建 CPU 环境：

```bash
docker build -t ig-acs .
docker run --rm ig-acs
```

也可以直接安装依赖：

```bash
pip install -r requirements.txt
```

注意：当前 `requirements.txt` 中存在几个拼写错误，直接安装前请将以下包名修正：

```text
torc        -> torch
PyYAM       -> PyYAML
scikit-lear -> scikit-learn
```

不同 CUDA、PyTorch 和 PyTorch Geometric 版本可能导致安装命令不同，建议先按 PyTorch 版本选择对应的 PyG 依赖。

## 运行 IG-ACS

最小训练示例：

```bash
python train_ig.py \
    --dataset ACM \
    --encoder hii \
    --intent_source random \
    --num_hidden 256 \
    --num_epochs 200
```

使用查询文本编码意图时：

```bash
python train_ig.py \
    --dataset ACM \
    --encoder hii \
    --intent_source encoder \
    --query "找出与查询目标相关的隐蔽协同群体" \
    --num_hidden 256 \
    --num_epochs 200
```

`--intent_source encoder` 需要额外安装并配置文本编码器；如果编码器不可用，训练脚本会回退到固定随机意图向量。默认的 `random` 模式不依赖文本模型，适合先验证训练流程。

启用 Actor-Critic 社区搜索：

```bash
python train_ig.py \
    --dataset ACM \
    --encoder hii \
    --intent_source random \
    --use_actor_critic \
    --ac_epochs 100
```

使用扰动数据进行鲁棒性实验：

```bash
python train_ig.py \
    --dataset ACM \
    --perturbed_data <path-to-perturbed-data> \
    --encoder hii
```

实际可用参数较多，可通过以下命令查看：

```bash
python train_ig.py --help
```

## 批量实验

`run_batch.py` 根据 JSON 配置批量调用 `train_ig.py`，支持选择数据集、实验 profile、参数覆盖和独立日志目录：

```bash
python run_batch.py --config batch_datasets.json --dry_run
python run_batch.py --config batch_datasets.json
python run_batch.py --config batch_datasets.json --datasets ACM,DBLP
```

如果只需要复现原始 EDA-GCL 基线，可运行：

```bash
sh script/train_homo.sh
sh script/train_hete.sh
```

Windows 环境没有原生 `sh` 时，可以直接按照脚本中的参数运行对应的 Python 文件，或使用 Git Bash/WSL。

## 训练输出

训练过程会输出节点表示学习和社区搜索结果，常见指标包括：

- 节点分类 Micro-F1、Macro-F1；
- 社区搜索 Precision、Recall、F1 和 Jaccard；
- 可疑节点 Precision@K、Recall@K；
- 被删边恢复和伪装边识别的 AUC/AP；
- 查询意图与搜索社区的相关性。

训练日志默认保存在 `log/` 或批量实验生成的输出目录中，模型检查点保存在 `checkpoints/`。

## 方法设计文档

项目中的方法说明和实验背景主要位于：

- `article/创新点摘要.md`
- `article/意图向量获取方法.md`
- `article/对抗模式库资源汇总.md`
- `article/Edge Self-Adversarial Augmentation Enhances Graph Contrastive Learning.pdf`

## 原始工作

本项目的图对比学习基线来源于 EDA-GCL：

> C. Chen et al., “Edge Self-Adversarial Augmentation Enhances Graph Contrastive Learning Against Neighborhood Inconsistency,” Proceedings of the AAAI Conference on Artificial Intelligence, 2026.

```bibtex
@inproceedings{chen2026edge,
  title={Edge Self-Adversarial Augmentation Enhances Graph Contrastive Learning Against Neighborhood Inconsistency},
  author={Chen, Chunchun and Wei, Xing and Yang, Jiayi and Wang, Chenrun and Fu, Yiwei and Zhang, Yuxing and Sun, Xin and Fan, Rui and Ye, Wei},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  volume={40},
  number={24},
  pages={20005--20013},
  year={2026}
}
```

## 联系方式

- Email: binzhaos@163.com
