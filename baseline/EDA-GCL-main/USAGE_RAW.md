# 新原始关系扰动数据的 EDA-GCL 对照

在项目根目录、pyt2 环境运行，无需转换或复制数据：

```bat
python baseline/EDA-GCL-main/run_raw.py --dataset all --attack all
```

单个数据集的四组条件：

```bat
python baseline/EDA-GCL-main/run_raw.py --dataset ACM --attack all
python baseline/EDA-GCL-main/run_raw.py --dataset DBLP --attack all
python baseline/EDA-GCL-main/run_raw.py --dataset IMDB --attack all
```

`--attack` 可取 clean、random-mixed、degree-mixed、metapath-dice 或 all。默认 ACM/random-mixed。
`--check` 只验证数据/固定查询并构建训练图，不训练、不保存实验。
数据扰动种子固定42，训练种子默认0，可用 `--seed 1`。每次调用新建 run，不跳过历史训练。

输出 `runs/edagcl_<数据集>_<条件>_<时间戳>/`：state.json、run.log、model.pt、embeddings.pt、
training.json、communities.json。失败状态也保留；不覆盖旧 embeddings 或日志，不跑节点分类。

## 训练协议

使用本仓库 model.py 的 Encoder、TrainModel 和 AdversarialModel。沿用 train_homo.py 的
两阶段对抗优化：共享编码器、两个优化器参数重叠、门控采样、对称边权、对比损失、边特征MSE和门控L1。
没有增加IG-ACS意图或反馈模块，也没有擅自改成参数分离的minmax版本。

默认200轮、hidden=256（沿用仓库run_all_baselines.bat）、projection=1024、edge hidden=64、
GCN两层、PReLU、tau=0.4、训练lr=0.001、对抗lr=0.0005、两个weight decay=1e-5、
adv lambda=1、reg lambda=0.5。可显式设置 `--epochs` 和 `--hidden`。

读取与IG-ACS同一份节点属性，按每行 max(sum,1) 归一化。全部元路径先去自环；
平均度超过50的路径，按原计数每行Top-50后对称化，最后合成同构训练图。
同分按节点ID确定性选择，实际各路径边数存入state.json。`--sparsify-topk 0` 关闭稀疏化，
但可能显存不足。此设置属于显式的训练图预处理，不能宣称与TransZero完整并集训练完全相同。

边MLP按2048条分块重计算；对称边特征MSE用等价公式计算，减少中间张量。
小图测试验证输出和梯度与原模型一致；浮点累加可能有微小差异。
CUDA确定性设置为warn_only，不承诺GPU逐位复现。

## 搜索与评价

保留本仓库 community_search.py 的余弦Top-k搜索，不是IG-ACS greedy，也不是TransZero GlobalSearch。
默认返回节点数为 floor(0.2*N)，来自已有基线批处理配置，可用 `--topk-ratio` 显式修改。
这是本仓库EDA-GCL表示加Top-k搜索的对照，不声称该搜索脚本就是原论文官方社区搜索方法。
正式比较须在开发集选定比例并固定，不按测试集最优F1逐次选比例；
固定返回规模可能限制召回，需要结合P/R和规模解释结果。

三个数据集分别使用 configs/queries 下相同的150个固定查询。预测/真社区排除查询节点；
P/R/F1/Jaccard逐查询宏平均，摘要百分数、逐查询0到1。size包括查询节点。
ARR_union沿用完整观测元路径并集删除边端点的恢复定义，不使用稀疏化导致的删边作为攻击真值；
clean时N/A，无目标查询不计入ARR平均，不输出MDR/ACS。
增删真值仅在训练后评估读取，标签不传入训练函数或搜索规则。
输入/查询哈希绑定在state.json。当前查询用于开发评估；论文需独立测试、多种子重复。
IMDB属性中的genre标签代理限制与其他方法相同，未在本适配中解决。
