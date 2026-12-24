# 随机混合扰动数据 v2

在项目目录和 pyt2 环境执行：

```bat
python scripts/generate_mixed_data.py
```

默认从 datasets/acm、datasets/dblp、datasets/imdb_new 读取干净数据，
依次生成 data/mixed_v2/{ACM,DBLP,IMDB}/seed_42。已有目录拒绝覆盖。
仅预检：`python scripts/generate_mixed_data.py --dry-run`。
单独生成：`python scripts/generate_mixed_data.py --dataset ACM`。
独立扰动种子：`python scripts/generate_mixed_data.py --seed 43`。

默认沿用历史实验的单关系扰动范围：ACM/PAP、DBLP/APA、IMDB/MAM。
其他元路径、特征和标签原样复制。每个被扰动关系先二值化、对称化、去自环，
以其原始无向边数 M 为分母，分别删除 floor(M/20) 条和新增 floor(M/20) 条。
新增边从原始非边均匀采样，不重复，不允许把本轮删除的边重新加回。
不使用标签选边；这是随机噪声实验，不是定向跨社区伪装攻击。

程序验证最终邻接与增删记录完全一致，并保存源文件和输出文件 SHA256、
实际预算、多关系并集中真正新增/删除的连接数量到 mask_info.json。
因整数取整，实际比例略低于5%。原始权重和自环不计入扰动预算。
原始异构关联图没有被修改，不能将投影边扰动称为原始异构边扰动。

seed=42 预检（无向边）：

| 数据集 | 主关系原边数 | 删除 | 新增 | 并集实际删除 | 并集实际新增 |
|---|---:|---:|---:|---:|---:|
| ACM | 26917 | 1345 | 1345 | 623 | 989 |
| DBLP | 3528 | 176 | 176 | 0 | 91 |
| IMDB | 71561 | 3578 | 3578 | 3519 | 3577 |

DBLP其他元路径保留了本轮全部被删节点对的连接，这是单关系受损、多关系证据保留的设置。
若研究多关系联合受损，需要另行设计协议，不能把此数据解释成并集10%扰动。

生成程序不修改训练配置。现有 `python run.py all` 仍指向旧 ACM/random 数据；
使用新数据训练时需指定 `--perturbed_data ./data/mixed_v2/ACM/seed_42`
（其他数据集替换相应目录及 dataset 参数），并重新训练、独立记录成绩。
